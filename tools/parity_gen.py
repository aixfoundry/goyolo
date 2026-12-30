#!/usr/bin/env python3
"""Torch-side golden reference generator for gotorch differential parity.

Enumerates operator x shape-tier x input-view combinations, computes forward
outputs and autograd.grad references with torch (no hand-written formulas),
and writes one JSON index + one binary blob per operator family:

    parity_golden/<family>.json   -- case metadata, offsets into the blob
    parity_golden/<family>.bin    -- concatenated little-endian tensor data

All values are fp32 CPU tensors (device-independent numeric reference).
Every case is seeded from crc32(case_id), so regeneration is deterministic.

Usage:
    python3 tools/parity_gen.py --out parity_golden                # all families, all tiers
    python3 tools/parity_gen.py --families conv2d,pool --tier real
    python3 tools/parity_gen.py --selfcheck 20                     # re-verify 20 sampled cases

See tools/parity_schema.md for the golden format and the gotorch-side
runner contract.
"""

import argparse
import json
import os
import random
import sys
import zlib

import numpy as np
import torch
import torch.nn.functional as F

# Native CPU kernels are the canonical torch reference: oneDNN deconv fails
# primitive creation for several configs on this build, and native paths are
# stable across oneDNN versions.
torch.backends.mkldnn.enabled = False

FORMAT_VERSION = 1
ALIGN = 16

# ---------------------------------------------------------------------------
# Tolerance classes (rtol, atol); applied per tensor as |a-b| <= atol + rtol*|b|
# ---------------------------------------------------------------------------
TOL = {
    "bitexact": (0.0, 0.0),
    "elemwise": (2e-5, 2e-6),
    "approx": (2e-4, 2e-5),
    "reduce": (2e-4, 1e-5),
    "gemm": (2e-4, 1e-5),
    "conv": (2e-4, 1e-5),
    "norm": (2e-4, 1e-5),
}

# Self-check reruns the same torch/CPU path as generation: tighter than parity.
SELFCHECK_TOL = {
    "bitexact": (0.0, 0.0),
    "elemwise": (0.0, 1e-6),
    "approx": (1e-5, 1e-6),
    "reduce": (1e-5, 1e-6),
    "gemm": (1e-5, 1e-6),
    "conv": (1e-5, 1e-6),
    "norm": (1e-5, 1e-6),
}

TIERS = ("probe", "mid", "real")
VIEW_WEIGHT = {
    "probe": ("contig", "narrow_b", "narrow_w", "chunk_c", "transpose", "expand"),
    "mid": ("contig", "narrow_w", "transpose"),
    "real": ("contig",),
}

FAMILIES = (
    "unary", "binary", "reduce", "softmax", "batchnorm", "conv2d",
    "conv_transpose", "pool", "upsample", "matmul", "embedding", "shape",
)


# ---------------------------------------------------------------------------
# Op registry: OPS[op](tensors, scalars, attrs) -> (output, aux_dict)
# aux_dict maps name -> extra output tensor (e.g. BN running stats).
# ---------------------------------------------------------------------------
def _unary(f):
    return lambda t, s, a: (f(t["x"]), {})


OPS = {
    "relu": _unary(F.relu),
    "silu": _unary(F.silu),
    "mish": _unary(F.mish),
    "gelu": _unary(lambda x: F.gelu(x)),
    "gelu_tanh": _unary(lambda x: F.gelu(x, approximate="tanh")),
    "sigmoid": _unary(torch.sigmoid),
    "tanh": _unary(torch.tanh),
    "softplus": _unary(F.softplus),
    "exp": _unary(torch.exp),
    "log": _unary(torch.log),
    "sqrt": _unary(torch.sqrt),
    "rsqrt": _unary(torch.rsqrt),
    "neg": _unary(torch.neg),
    "abs": _unary(torch.abs),
    "clamp": lambda t, s, a: (t["x"].clamp(a["lo"], a["hi"]), {}),
    "clamp_min": lambda t, s, a: (t["x"].clamp_min(a["lo"]), {}),
    "clamp_max": lambda t, s, a: (t["x"].clamp_max(a["hi"]), {}),
    "add": lambda t, s, a: (t["x"] + t["y"], {}),
    "sub": lambda t, s, a: (t["x"] - t["y"], {}),
    "mul": lambda t, s, a: (t["x"] * t["y"], {}),
    "div": lambda t, s, a: (torch.div(t["x"], t["y"]), {}),
    "fmod": lambda t, s, a: (torch.fmod(t["x"], t["y"]), {}),
    "maximum": lambda t, s, a: (torch.maximum(t["x"], t["y"]), {}),
    "minimum": lambda t, s, a: (torch.minimum(t["x"], t["y"]), {}),
    "pow": lambda t, s, a: (torch.pow(t["x"], t["y"]), {}),
    "add_s": lambda t, s, a: (t["x"] + s["c"], {}),
    "sub_s": lambda t, s, a: (t["x"] - s["c"], {}),
    "mul_s": lambda t, s, a: (t["x"] * s["c"], {}),
    "div_s": lambda t, s, a: (t["x"] / s["c"], {}),
    "fmod_s": lambda t, s, a: (torch.fmod(t["x"], s["c"]), {}),
    "pow_s": lambda t, s, a: (torch.pow(t["x"], s["c"]), {}),
    "sum": lambda t, s, a: (t["x"].sum(dim=a["dim"], keepdim=a["keepdim"]), {}),
    "mean": lambda t, s, a: (t["x"].mean(dim=a["dim"], keepdim=a["keepdim"]), {}),
    "amax": lambda t, s, a: (t["x"].amax(dim=a["dim"], keepdim=a["keepdim"]), {}),
    "amin": lambda t, s, a: (t["x"].amin(dim=a["dim"], keepdim=a["keepdim"]), {}),
    "softmax": lambda t, s, a: (F.softmax(t["x"], dim=a["dim"]), {}),
    "log_softmax": lambda t, s, a: (F.log_softmax(t["x"], dim=a["dim"]), {}),
    "mm": lambda t, s, a: (torch.matmul(t["x"], t["y"]), {}),
    "bmm": lambda t, s, a: (torch.matmul(t["x"], t["y"]), {}),
    "mm_bcast": lambda t, s, a: (torch.matmul(t["x"], t["y"]), {}),
    "maxpool2d": lambda t, s, a: (
        F.max_pool2d(t["x"], a["k"], a["s"], a["p"], a["d"]), {}),
    "avgpool2d": lambda t, s, a: (
        F.avg_pool2d(t["x"], a["k"], a["s"], a["p"], False, a["cip"]), {}),
    "adaptive_avgpool2d": lambda t, s, a: (
        F.adaptive_avg_pool2d(t["x"], a["out"]), {}),
    "upsample_nearest2d": lambda t, s, a: (
        F.interpolate(t["x"], size=tuple(a["out"]), mode="nearest"), {}),
    "conv2d": lambda t, s, a: (
        F.conv2d(t["x"], t["w"], t.get("b"), a["s"], a["p"], a["d"], a["g"]), {}),
    "conv_transpose2d": lambda t, s, a: (
        F.conv_transpose2d(t["x"], t["w"], t.get("b"), a["s"], a["p"],
                           a["op"], a["g"], a["d"]), {}),
    "batch_norm": lambda t, s, a: (
        F.batch_norm(t["x"], t["rm"], t["rv"], t.get("w"), t.get("b"),
                     a["training"], 0.1, 1e-5),
        {"running_mean": t["rm"].detach().clone(),
         "running_var": t["rv"].detach().clone()}),
    "embedding": lambda t, s, a: (
        F.embedding(t["idx"], t["w"],
                    padding_idx=a["pad"] if a["pad"] >= 0 else None), {}),
    "index_select": lambda t, s, a: (t["x"].index_select(a["dim"], t["idx"]), {}),
    "view": lambda t, s, a: (t["x"].contiguous().view(a["shape"]), {}),
    "reshape": lambda t, s, a: (t["x"].reshape(a["shape"]), {}),
    "permute": lambda t, s, a: (t["x"].permute(*a["dims"]), {}),
    "transpose": lambda t, s, a: (t["x"].transpose(a["d0"], a["d1"]), {}),
    "narrow": lambda t, s, a: (t["x"].narrow(a["dim"], a["start"], a["len"]), {}),
    "chunk_cat": lambda t, s, a: (
        torch.cat(torch.chunk(t["x"], a["parts"], dim=a["dim"]), dim=a["dim"]), {}),
    "cat": lambda t, s, a: (
        torch.cat([t[n] for n in a["inputs"]], dim=a["dim"]), {}),
    "expand": lambda t, s, a: (t["x"].expand(a["shape"]), {}),
    "flatten": lambda t, s, a: (torch.flatten(t["x"], a["start"], a["end"]), {}),
}

UNARY_TOL = {
    "relu": "elemwise", "silu": "approx", "mish": "approx", "gelu": "approx",
    "gelu_tanh": "approx", "sigmoid": "approx", "tanh": "approx",
    "softplus": "approx", "exp": "approx", "log": "approx", "sqrt": "approx",
    "rsqrt": "approx", "neg": "bitexact", "abs": "bitexact",
    "clamp": "bitexact", "clamp_min": "bitexact", "clamp_max": "bitexact",
}
BINARY_TOL = {
    "add": "elemwise", "sub": "elemwise", "mul": "elemwise", "div": "elemwise",
    "fmod": "elemwise", "maximum": "bitexact", "minimum": "bitexact",
    "pow": "approx", "add_s": "elemwise", "sub_s": "elemwise",
    "mul_s": "elemwise", "div_s": "elemwise", "fmod_s": "elemwise",
    "pow_s": "approx",
}
SCALARS = {"add_s": 1.5, "sub_s": -0.75, "mul_s": 2.0, "div_s": 2.5,
           "fmod_s": 2.25, "pow_s": 2.0}


# ---------------------------------------------------------------------------
# View recipes: build (base_shape, steps) so the logical shape is produced
# from a base leaf through differentiable narrow/chunk/transpose/expand views.
# ---------------------------------------------------------------------------
def make_view(view, shape):
    """Return (base_shape, steps, ok) producing `shape` from the base leaf."""
    nd = len(shape)
    if view == "contig":
        return tuple(shape), [], True
    if view == "narrow_b":
        if shape[0] < 2:
            return tuple(shape), [], False
        return (shape[0] + 1,) + tuple(shape[1:]), [
            ("narrow", 0, 1, shape[0])], True
    if view == "narrow_w":
        return tuple(shape[:-1]) + (shape[-1] + 4,), [
            ("narrow", nd - 1, 2, shape[-1])], True
    if view == "chunk_c":
        if nd < 2 or shape[1] % 2 != 0:
            return tuple(shape), [], False
        return (shape[0], shape[1] * 2) + tuple(shape[2:]), [
            ("chunk", 1, 2, 1)], True
    if view == "transpose":
        # Base is stored with the swapped dims so the transposed VIEW has the
        # logical shape with non-contiguous strides.
        if nd == 4:
            return (shape[0], shape[2], shape[1], shape[3]), [
                ("transpose", 1, 2)], True
        if nd == 2:
            return (shape[1], shape[0]), [("transpose", 0, 1)], True
        return tuple(shape), [], False
    if view == "expand":
        if nd == 4:
            return (shape[0], 1) + tuple(shape[2:]), [("expand", list(shape))], True
        if nd == 2:
            return (1, shape[1]), [("expand", list(shape))], True
        return tuple(shape), [], False
    raise ValueError(view)


def apply_recipe(base, steps):
    x = base
    for st in steps:
        kind = st[0]
        if kind == "narrow":
            x = x.narrow(st[1], st[2], st[3])
        elif kind == "chunk":
            x = torch.chunk(x, st[2], dim=st[1])[st[3]]
        elif kind == "transpose":
            x = x.transpose(st[1], st[2])
        elif kind == "expand":
            x = x.expand(st[1])
        else:
            raise ValueError(kind)
    return x


# ---------------------------------------------------------------------------
# Case assembly
# ---------------------------------------------------------------------------
CASES = []


def _new_case(family, op, tier, view, attrs, inputs, scalars=None, tol=None):
    """inputs: list of (name, logical_shape, gen, leaf).

    gen: randn | pos | shift | idx:<upper>.  The view recipe applies to the
    first input; later inputs are stored contiguous.
    """
    base_shape, steps, ok = make_view(view, inputs[0][1])
    if not ok:
        return
    cid = "%s:%s:%s:%s:%d" % (family, op, tier, view, len(CASES))
    specs = []
    for i, (name, shape, gen, leaf) in enumerate(inputs):
        hi = None
        if gen.startswith("idx:"):
            hi = int(gen.split(":")[1])
            gen = "idx"
        if i == 0:
            bshape, recipe = base_shape, steps
        else:
            bshape, recipe = tuple(shape), []
        specs.append({
            "name": name, "gen": gen, "hi": hi, "leaf": leaf,
            "dtype": "i64" if gen == "idx" else "f32",
            "shape": list(shape), "recipe": recipe,
            "blob": {"shape": list(bshape), "dtype": "i64" if gen == "idx" else "f32",
                     "off": 0, "nbytes": 0},
        })
    cls = tol or "elemwise"
    rtol, atol = TOL[cls]
    CASES.append({
        "id": cid, "family": family, "op": op, "tier": tier, "view": view,
        "attrs": attrs, "scalars": scalars or {},
        "tol": {"class": cls, "rtol": rtol, "atol": atol},
        "inputs": specs,
    })


def _unary_attrs(op):
    return {"lo": -0.5, "hi": 1.5} if op.startswith("clamp") else {}


def add_unary():
    probe, mid, real_odd = (4, 8, 64, 64), (2, 64, 128, 128), (1, 8, 641, 639)
    pos_ops = {"log", "sqrt", "rsqrt"}
    for op, cls in UNARY_TOL.items():
        gen = "pos" if op in pos_ops else "randn"
        attrs = _unary_attrs(op)
        for v in VIEW_WEIGHT["probe"]:
            _new_case("unary", op, "probe", v, attrs, [("x", probe, gen, True)],
                      tol=cls)
        for v in VIEW_WEIGHT["mid"]:
            _new_case("unary", op, "mid", v, attrs, [("x", mid, gen, True)],
                      tol=cls)
        _new_case("unary", op, "real", "contig", attrs,
                  [("x", real_odd, gen, True)], tol=cls)
    for op, shape in (("relu", (1, 32, 640, 640)), ("silu", (1, 32, 640, 640)),
                      ("exp", (1, 16, 640, 640)), ("sigmoid", (1, 16, 640, 640))):
        _new_case("unary", op, "real", "contig", _unary_attrs(op),
                  [("x", shape, "randn", True)], tol=UNARY_TOL[op])


def add_binary():
    probe, mid, real, bc_real = (4, 8, 64, 64), (2, 64, 128, 128), (1, 32, 640, 640), (1, 256, 80, 80)
    ops = ("add", "sub", "mul", "div", "fmod", "maximum", "minimum", "pow")
    for op in ops:
        cls = BINARY_TOL[op]
        gen = "pos" if op == "pow" else "randn"
        gen_y = "shift" if op in ("div", "fmod") else gen
        for v in VIEW_WEIGHT["probe"]:
            _new_case("binary", op, "probe", v, {},
                      [("x", probe, gen, True), ("y", probe, gen_y, True)], tol=cls)
            _new_case("binary", op, "probe", v, {"bcast": True},
                      [("x", probe, gen, True), ("y", (1, probe[1], 1, 1), gen_y, True)],
                      tol=cls)
        _new_case("binary", op, "mid", "contig", {},
                  [("x", mid, gen, True), ("y", mid, gen_y, True)], tol=cls)
    for op in ("add", "sub", "mul"):
        for v in VIEW_WEIGHT["mid"][1:]:
            _new_case("binary", op, "mid", v, {},
                      [("x", mid, "randn", True), ("y", mid, "randn", True)],
                      tol=BINARY_TOL[op])
    for op in ("add", "mul", "div"):
        gen_y = "shift" if op == "div" else "randn"
        _new_case("binary", op, "real", "contig", {},
                  [("x", real, "randn", True), ("y", real, gen_y, True)],
                  tol=BINARY_TOL[op])
        _new_case("binary", op, "real", "contig", {"bcast": True},
                  [("x", bc_real, "randn", True), ("y", (1, bc_real[1], 1, 1), gen_y, True)],
                  tol=BINARY_TOL[op])
    for op, s in SCALARS.items():
        cls = BINARY_TOL[op]
        gen = "shift" if op in ("div_s", "fmod_s") else ("pos" if op == "pow_s" else "randn")
        for v in VIEW_WEIGHT["probe"]:
            _new_case("binary", op, "probe", v, {}, [("x", probe, gen, True)],
                      scalars={"c": s}, tol=cls)
        _new_case("binary", op, "mid", "contig", {}, [("x", mid, gen, True)],
                  scalars={"c": s}, tol=cls)


def add_reduce():
    probe, mid, real = (4, 8, 64, 64), (2, 64, 128, 128), (1, 64, 640, 640)
    for op in ("sum", "mean", "amax", "amin"):
        for dim, keep in ((None, False), (None, True), (1, False), (3, False), (3, True)):
            attrs = {"dim": dim, "keepdim": keep}
            for v in VIEW_WEIGHT["probe"]:
                _new_case("reduce", op, "probe", v, attrs, [("x", probe, "randn", True)],
                          tol="reduce")
            _new_case("reduce", op, "mid", "contig", attrs, [("x", mid, "randn", True)],
                      tol="reduce")
    for op in ("sum", "mean"):
        for dim, keep in ((None, False), (3, False)):
            _new_case("reduce", op, "real", "contig", {"dim": dim, "keepdim": keep},
                      [("x", real, "randn", True)], tol="reduce")


def add_softmax():
    probe, mid, real = (2, 8, 64, 64), (2, 64, 128, 128), (1, 256, 80, 80)
    for op in ("softmax", "log_softmax"):
        for dim in (0, 1, 3):
            for v in VIEW_WEIGHT["probe"]:
                _new_case("softmax", op, "probe", v, {"dim": dim},
                          [("x", probe, "randn", True)], tol="reduce")
            _new_case("softmax", op, "mid", "contig", {"dim": dim},
                      [("x", mid, "randn", True)], tol="reduce")
        for dim in (1, 3):
            _new_case("softmax", op, "real", "contig", {"dim": dim},
                      [("x", real, "randn", True)], tol="reduce")


def _bn_inputs(shape, affine):
    ins = [("x", shape, "randn", True),
           ("rm", (shape[1],), "randn", False),
           ("rv", (shape[1],), "pos", False)]
    if affine:
        ins += [("w", (shape[1],), "randn", True), ("b", (shape[1],), "randn", True)]
    return ins


def add_batchnorm():
    modes = ({"training": True, "affine": True},
             {"training": True, "affine": False},
             {"training": False, "affine": True})
    probe, mid, real = (8, 16, 64, 64), (2, 128, 160, 160), (4, 256, 80, 80)
    for mode in modes:
        for v in ("contig", "narrow_w", "transpose"):
            _new_case("batchnorm", "batch_norm", "probe", v, dict(mode),
                      _bn_inputs(probe, mode["affine"]), tol="norm")
        _new_case("batchnorm", "batch_norm", "mid", "contig", dict(mode),
                  _bn_inputs(mid, mode["affine"]), tol="norm")
    _new_case("batchnorm", "batch_norm", "real", "contig",
              {"training": True, "affine": True}, _bn_inputs(real, True), tol="norm")


def _conv_attrs(k, s, p, d, g, op, bias):
    return {"k": [k, k], "s": [s, s], "p": [p, p], "d": [d, d],
            "g": g, "op": op, "bias": bias}


def _conv_inputs(xshape, ci, co, k, g, bias, transposed=False):
    wshape = (ci, co // g, k, k) if transposed else (co, ci // g, k, k)
    ins = [("x", xshape, "randn", True), ("w", wshape, "randn", True)]
    if bias:
        ins.append(("b", (co,), "randn", True))
    return ins


def add_conv2d():
    probe_params = [
        (8, 16, 3, 1, 1, 1, 1, True, (64, 64)),
        (8, 16, 3, 2, 1, 1, 1, True, (64, 64)),
        (8, 8, 3, 1, 1, 1, 8, True, (64, 64)),      # depthwise
        (8, 16, 5, 1, 2, 1, 1, True, (64, 64)),
        (4, 8, 7, 2, 3, 1, 1, True, (64, 64)),
        (8, 16, 1, 1, 0, 1, 1, True, (64, 64)),
        (8, 16, 3, 1, 2, 2, 1, True, (64, 64)),     # dilated
        (8, 16, 3, 3, 1, 1, 1, True, (64, 64)),     # stride 3
        (8, 16, 3, 1, 1, 1, 2, True, (64, 64)),     # groups 2
        (8, 16, 3, 1, 1, 1, 1, True, (65, 63)),     # odd spatial
        (8, 16, 3, 1, 1, 1, 1, False, (64, 64)),    # no bias
    ]
    for ci, co, k, s, p, d, g, bias, hw in probe_params:
        shape = (4, ci, hw[0], hw[1])
        views = VIEW_WEIGHT["probe"] if bias else ("contig",)
        for v in views:
            _new_case("conv2d", "conv2d", "probe", v,
                      _conv_attrs(k, s, p, d, g, 0, bias),
                      _conv_inputs(shape, ci, co, k, g, bias), tol="conv")
    mid_params = [
        (64, 128, 3, 1, 1, 1, 1, (128, 128), 2),
        (64, 128, 3, 2, 1, 1, 1, (128, 128), 2),
        (128, 128, 3, 1, 1, 1, 128, (128, 128), 2),  # depthwise
        (64, 128, 3, 1, 2, 2, 1, (128, 128), 2),     # dilated
        (64, 128, 5, 2, 2, 1, 1, (160, 160), 2),
        (64, 128, 7, 2, 3, 1, 1, (160, 160), 2),
    ]
    for ci, co, k, s, p, d, g, hw, bch in mid_params:
        shape = (bch, ci, hw[0], hw[1])
        views = VIEW_WEIGHT["mid"] if (ci, co, k, s) == (64, 128, 3, 1) else ("contig",)
        for v in views:
            _new_case("conv2d", "conv2d", "mid", v,
                      _conv_attrs(k, s, p, d, g, 0, True),
                      _conv_inputs(shape, ci, co, k, g, True), tol="conv")
    # Real YOLO geometry: 640 input, strided pyramid, 16..512 channels,
    # k1/k3/k5/k7, aligned and unaligned.
    real_params = [
        (3, 16, 3, 1, 1, 1, 1, (640, 640), 1),
        (16, 32, 3, 2, 1, 1, 1, (640, 640), 1),
        (32, 64, 3, 1, 1, 1, 1, (320, 320), 1),
        (64, 128, 3, 2, 1, 1, 1, (320, 320), 1),
        (128, 256, 3, 1, 1, 1, 1, (160, 160), 1),
        (256, 256, 3, 1, 1, 1, 1, (80, 80), 1),
        (256, 512, 1, 1, 0, 1, 1, (80, 80), 1),
        (512, 512, 3, 1, 1, 1, 1, (40, 40), 1),
        (512, 512, 3, 1, 1, 1, 1, (20, 20), 1),
        (256, 256, 3, 1, 1, 1, 256, (80, 80), 1),    # depthwise 256
        (128, 256, 3, 1, 2, 2, 1, (160, 160), 1),    # dilated
        (256, 128, 5, 1, 2, 1, 1, (80, 80), 1),
        (64, 128, 7, 2, 3, 1, 1, (160, 160), 1),
        (64, 64, 3, 1, 1, 1, 1, (639, 317), 1),      # odd unaligned
        (64, 64, 3, 3, 1, 1, 1, (320, 320), 1),      # stride 3
    ]
    for ci, co, k, s, p, d, g, hw, bch in real_params:
        shape = (bch, ci, hw[0], hw[1])
        _new_case("conv2d", "conv2d", "real", "contig",
                  _conv_attrs(k, s, p, d, g, 0, True),
                  _conv_inputs(shape, ci, co, k, g, True), tol="conv")


def add_conv_transpose():
    probe = (4, 8, 64, 64)
    probe_params = [
        (8, 16, 3, 2, 1, 1, 1, 0),
        (8, 16, 2, 2, 0, 1, 1, 0),
        (8, 8, 4, 2, 1, 1, 1, 0),
        (8, 16, 2, 2, 0, 1, 1, 1),   # output_padding 1
    ]
    for i, (ci, co, k, s, p, d, g, op) in enumerate(probe_params):
        # oneDNN deconv rejects broadcast (expand) input views
        views = ("contig", "narrow_b", "narrow_w", "chunk_c", "transpose") if i == 0 else ("contig",)
        for v in views:
            _new_case("conv_transpose", "conv_transpose2d", "probe", v,
                      _conv_attrs(k, s, p, d, g, op, True),
                      _conv_inputs(probe, ci, co, k, g, True, transposed=True),
                      tol="conv")
    for ci, co, k, s, p, hw, bch in ((256, 128, 2, 2, 0, (40, 40), 2),
                                     (128, 64, 2, 2, 0, (80, 80), 2)):
        shape = (bch, ci, hw[0], hw[1])
        views = VIEW_WEIGHT["mid"] if ci == 256 else ("contig",)
        for v in views:
            _new_case("conv_transpose", "conv_transpose2d", "mid", v,
                      _conv_attrs(k, s, p, 1, 1, 0, True),
                      _conv_inputs(shape, ci, co, k, 1, True, transposed=True),
                      tol="conv")
    for ci, co, k, s, p, hw, bch in ((256, 128, 2, 2, 0, (40, 40), 1),
                                     (512, 256, 2, 2, 0, (20, 20), 1)):
        shape = (bch, ci, hw[0], hw[1])
        _new_case("conv_transpose", "conv_transpose2d", "real", "contig",
                  _conv_attrs(k, s, p, 1, 1, 0, True),
                  _conv_inputs(shape, ci, co, k, 1, True, transposed=True),
                  tol="conv")


def _pool_attrs(k, s, p, d, cip):
    return {"k": [k, k], "s": [s, s], "p": p, "d": [d, d], "cip": cip}


def add_pool():
    probe, mid = (4, 16, 64, 64), (2, 128, 128, 128)
    for k, s, p, d in ((2, 2, 0, 1), (3, 2, 1, 1), (3, 1, 1, 1), (3, 1, 1, 2)):
        views = VIEW_WEIGHT["probe"] if (k, s, p, d) == (3, 2, 1, 1) else ("contig",)
        for v in views:
            _new_case("pool", "maxpool2d", "probe", v, _pool_attrs(k, s, p, d, True),
                      [("x", probe, "randn", True)], tol="bitexact")
        _new_case("pool", "maxpool2d", "mid", "contig", _pool_attrs(k, s, p, d, True),
                  [("x", mid, "randn", True)], tol="bitexact")
    for v in VIEW_WEIGHT["mid"][1:]:
        _new_case("pool", "maxpool2d", "mid", v, _pool_attrs(3, 2, 1, 1, True),
                  [("x", mid, "randn", True)], tol="bitexact")
    _new_case("pool", "maxpool2d", "real", "contig", _pool_attrs(3, 2, 1, 1, True),
              [("x", (1, 64, 640, 640), "randn", True)], tol="bitexact")
    _new_case("pool", "maxpool2d", "real", "contig", _pool_attrs(2, 2, 0, 1, True),
              [("x", (1, 256, 80, 80), "randn", True)], tol="bitexact")
    for k, s, p, cip in ((2, 2, 0, True), (3, 2, 1, True), (3, 2, 1, False)):
        views = VIEW_WEIGHT["probe"] if (cip and k == 3) else ("contig",)
        for v in views:
            _new_case("pool", "avgpool2d", "probe", v, _pool_attrs(k, s, p, 1, cip),
                      [("x", probe, "randn", True)], tol="reduce")
    _new_case("pool", "avgpool2d", "mid", "contig", _pool_attrs(3, 2, 1, 1, True),
              [("x", (2, 64, 128, 128), "randn", True)], tol="reduce")
    _new_case("pool", "avgpool2d", "real", "contig", _pool_attrs(3, 2, 1, 1, True),
              [("x", (1, 64, 640, 640), "randn", True)], tol="reduce")
    for out in ((1, 1), (7, 7), (13, 13)):
        _new_case("pool", "adaptive_avgpool2d", "probe", "contig", {"out": list(out)},
                  [("x", (4, 16, 80, 80), "randn", True)], tol="reduce")
    _new_case("pool", "adaptive_avgpool2d", "probe", "transpose", {"out": [7, 7]},
              [("x", (4, 16, 80, 80), "randn", True)], tol="reduce")
    _new_case("pool", "adaptive_avgpool2d", "real", "contig", {"out": [7, 7]},
              [("x", (1, 256, 80, 80), "randn", True)], tol="reduce")


def add_upsample():
    probe = (2, 16, 64, 64)
    for out in ((128, 128), (32, 32), (96, 96)):
        _new_case("upsample", "upsample_nearest2d", "probe", "contig",
                  {"out": list(out)}, [("x", probe, "randn", True)], tol="bitexact")
    _new_case("upsample", "upsample_nearest2d", "probe", "transpose",
              {"out": [128, 128]}, [("x", probe, "randn", True)], tol="bitexact")
    for shape, out in (((2, 128, 160, 160), (320, 320)),
                       ((2, 64, 240, 240), (160, 160))):
        _new_case("upsample", "upsample_nearest2d", "mid", "contig",
                  {"out": list(out)}, [("x", shape, "randn", True)], tol="bitexact")
    _new_case("upsample", "upsample_nearest2d", "real", "contig",
              {"out": [640, 640]}, [("x", (1, 32, 320, 320), "randn", True)],
              tol="bitexact")
    _new_case("upsample", "upsample_nearest2d", "real", "contig",
              {"out": [320, 320]}, [("x", (1, 64, 640, 640), "randn", True)],
              tol="bitexact")


def add_matmul():
    probe = (64, 64)
    for v in VIEW_WEIGHT["probe"]:
        _new_case("matmul", "mm", "probe", v, {},
                  [("x", probe, "randn", True), ("y", probe, "randn", True)], tol="gemm")
    _new_case("matmul", "mm", "probe", "transpose", {},
              [("x", (128, 64), "randn", True), ("y", (64, 256), "randn", True)],
              tol="gemm")
    _new_case("matmul", "bmm", "probe", "contig", {},
              [("x", (4, 32, 64), "randn", True), ("y", (4, 64, 32), "randn", True)],
              tol="gemm")
    _new_case("matmul", "bmm", "probe", "contig", {},
              [("x", (4, 64, 32), "randn", True), ("y", (4, 32, 128), "randn", True)],
              tol="gemm")
    _new_case("matmul", "mm_bcast", "probe", "contig", {},
              [("x", (4, 32, 64), "randn", True), ("y", (64, 32), "randn", True)],
              tol="gemm")
    _new_case("matmul", "mm", "mid", "contig", {},
              [("x", (256, 128), "randn", True), ("y", (128, 512), "randn", True)],
              tol="gemm")
    _new_case("matmul", "bmm", "mid", "contig", {},
              [("x", (8, 128, 256), "randn", True), ("y", (8, 256, 128), "randn", True)],
              tol="gemm")
    _new_case("matmul", "mm_bcast", "mid", "contig", {},
              [("x", (8, 64, 128), "randn", True), ("y", (128, 256), "randn", True)],
              tol="gemm")
    _new_case("matmul", "mm", "real", "contig", {},
              [("x", (640, 640), "randn", True), ("y", (640, 640), "randn", True)],
              tol="gemm")
    _new_case("matmul", "mm", "real", "contig", {},
              [("x", (2048, 512), "randn", True), ("y", (512, 2048), "randn", True)],
              tol="gemm")
    _new_case("matmul", "mm_bcast", "real", "contig", {},
              [("x", (1, 256, 80, 80), "randn", True), ("y", (80, 80), "randn", True)],
              tol="gemm")


def add_embedding():
    _new_case("embedding", "embedding", "probe", "contig",
              {"num": 100, "dim": 32, "pad": -1},
              [("w", (100, 32), "randn", True), ("idx", (4, 16), "idx:100", False)],
              tol="gemm")
    _new_case("embedding", "embedding", "probe", "contig",
              {"num": 100, "dim": 32, "pad": 0},
              [("w", (100, 32), "randn", True), ("idx", (4, 16), "idx:100", False)],
              tol="gemm")
    _new_case("embedding", "embedding", "mid", "contig",
              {"num": 1000, "dim": 128, "pad": -1},
              [("w", (1000, 128), "randn", True), ("idx", (8, 32), "idx:1000", False)],
              tol="gemm")
    _new_case("embedding", "embedding", "real", "contig",
              {"num": 1000, "dim": 256, "pad": -1},
              [("w", (1000, 256), "randn", True), ("idx", (8, 32), "idx:1000", False)],
              tol="gemm")
    for dim, xshape, nidx in ((0, (64, 32), 16), (1, (16, 64), 8)):
        v = "narrow_w" if dim == 1 else "narrow_b"
        for view in ("contig", v):
            _new_case("embedding", "index_select", "probe", view, {"dim": dim},
                      [("x", xshape, "randn", True), ("idx", (nidx,), "idx:%d" % xshape[dim], False)],
                      tol="elemwise")
    _new_case("embedding", "index_select", "mid", "contig", {"dim": 0},
              [("x", (128, 256), "randn", True), ("idx", (32,), "idx:128", False)],
              tol="elemwise")


def add_shape():
    for v in ("contig", "narrow_b", "chunk_c"):
        _new_case("shape", "view", "probe", v, {"shape": [16, 20]},
                  [("x", (2, 8, 4, 5), "randn", True)], tol="bitexact")
    _new_case("shape", "view", "mid", "contig", {"shape": [2, 64 * 128 * 128]},
              [("x", (2, 64, 128, 128), "randn", True)], tol="bitexact")
    _new_case("shape", "reshape", "probe", "transpose", {"shape": [2, 8, 5, 4]},
              [("x", (2, 8, 4, 5), "randn", True)], tol="bitexact")
    _new_case("shape", "reshape", "mid", "transpose", {"shape": [2, 128, 64, 128]},
              [("x", (2, 64, 128, 128), "randn", True)], tol="bitexact")
    for v in ("contig", "narrow_w"):
        _new_case("shape", "permute", "probe", v, {"dims": [0, 2, 3, 1]},
                  [("x", (2, 8, 4, 5), "randn", True)], tol="bitexact")
    _new_case("shape", "permute", "mid", "contig", {"dims": [0, 2, 3, 1]},
              [("x", (2, 64, 128, 128), "randn", True)], tol="bitexact")
    for dims in ((0, 1), (2, 3)):
        _new_case("shape", "transpose", "probe", "contig",
                  {"d0": dims[0], "d1": dims[1]},
                  [("x", (2, 8, 4, 5), "randn", True)], tol="bitexact")
    for dim, start, ln in ((1, 2, 6), (3, 1, 3)):
        _new_case("shape", "narrow", "probe", "contig",
                  {"dim": dim, "start": start, "len": ln},
                  [("x", (2, 8, 4, 5), "randn", True)], tol="bitexact")
    _new_case("shape", "narrow", "mid", "contig", {"dim": 3, "start": 7, "len": 121},
              [("x", (2, 64, 128, 128), "randn", True)], tol="bitexact")
    for parts in (2, 3):
        _new_case("shape", "chunk_cat", "probe", "contig",
                  {"parts": parts, "dim": 1},
                  [("x", (2, 8, 4, 5), "randn", True)], tol="bitexact")
    _new_case("shape", "chunk_cat", "mid", "contig", {"parts": 4, "dim": 1},
              [("x", (2, 64, 128, 128), "randn", True)], tol="bitexact")
    for dim in (0, 1, 3):
        _new_case("shape", "cat", "probe", "narrow_w" if dim == 3 else "contig",
                  {"dim": dim, "inputs": ["x", "y"]},
                  [("x", (2, 8, 4, 5), "randn", True), ("y", (2, 8, 4, 5), "randn", True)],
                  tol="bitexact")
    _new_case("shape", "cat", "mid", "contig", {"dim": 1, "inputs": ["x", "y"]},
              [("x", (2, 32, 128, 128), "randn", True), ("y", (2, 32, 128, 128), "randn", True)],
              tol="bitexact")
    _new_case("shape", "expand", "probe", "contig", {"shape": [4, 8, 4, 5]},
              [("x", (4, 1, 4, 5), "randn", True)], tol="bitexact")
    for v in ("contig", "transpose"):
        _new_case("shape", "flatten", "probe", v, {"start": 1, "end": -1},
                  [("x", (2, 8, 4, 5), "randn", True)], tol="bitexact")
    _new_case("shape", "flatten", "mid", "contig", {"start": 1, "end": -1},
              [("x", (2, 64, 128, 128), "randn", True)], tol="bitexact")


BUILDERS = {
    "unary": add_unary, "binary": add_binary, "reduce": add_reduce,
    "softmax": add_softmax, "batchnorm": add_batchnorm, "conv2d": add_conv2d,
    "conv_transpose": add_conv_transpose, "pool": add_pool,
    "upsample": add_upsample, "matmul": add_matmul,
    "embedding": add_embedding, "shape": add_shape,
}


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------
# Families whose grads are large correlated reductions: calibrated with a
# dual-order torch rerun to measure kernel-reordering self-noise; runner
# asserts with max(class_tol, noise_band). Variants flip only REDUCTION dims
# (keeps each grad's term multiset identical) so the diff is pure reordering
# noise, and un-flip grads before comparing. conv dX depends on dy (implicit
# ones), which cannot be reordered by flipping inputs -> no x band for conv.
# Families whose grads are large correlated reductions: calibrated with a
# dual-order torch rerun to measure kernel-reordering self-noise; runner
# asserts with max(class_tol, noise_band). Variants flip only REDUCTION dims
# (keeps each grad's term multiset identical) so the diff is pure reordering
# noise, and un-flip grads before comparing. conv dX depends on dy (implicit
# ones), which cannot be reordered by flipping inputs -> no x band for conv.
def seed_from_id(cid):
    return zlib.crc32(cid.encode()) & 0x7FFFFFFF


def gen_base(spec, g):
    shape, gen = spec["blob"]["shape"], spec["gen"]
    if gen == "idx":
        return torch.randint(0, spec["hi"], shape, generator=g)
    x = torch.randn(shape, generator=g, dtype=torch.float32)
    if gen == "pos":
        x = x.abs() + 0.5
    elif gen == "shift":
        x = x + 3.0
    return x


def pin_bn_grads(case, grads, tensors=None):
    """Replace torch f32 noise with analytic truths for BN gamma/beta.

    beta (b): grad_out=ones => per-channel sum = N*H*W exactly
    (f64 = f32 measured, train and eval).

    gamma (w): training normalizes by batch stats, so per-channel sums of
    xhat vanish -> exact 0 (torch f32 autograd noise ~4e-4, f64 <=3e-10).
    In eval, xhat uses running stats: gamma_c = sum g*(x-rm)/sqrt(rv+eps)
    is NOT zero; computed here in f64 closed form (torch f32 autograd is
    equally noisy there)."""
    if not grads:
        return
    xs = case["inputs"][0]["shape"]
    nhw = 1
    for d in xs[:1] + xs[2:]:
        nhw *= d
    if "b" in grads:
        grads["b"] = torch.full_like(grads["b"], float(nhw))
    if "w" not in grads:
        return
    training = case["attrs"]["training"]
    if training:
        grads["w"] = torch.zeros_like(grads["w"])
        return
    # eval: closed-form f64 gamma grad from the forward inputs
    assert tensors is not None and "rm" in tensors and "rv" in tensors
    x64 = tensors["x"].detach().double()
    rm = tensors["rm"].detach().double()
    rv = tensors["rv"].detach().double()
    xhat = (x64 - rm.view(1, -1, 1, 1)) / torch.sqrt(rv.view(1, -1, 1, 1) + 1e-5)
    grads["w"] = xhat.sum(dim=(0, 2, 3)).float()


BAND_VARIANTS = {
    # matmul family: dual-order via reduction-dim flips (pure reorder).
    # The flip is a view op in the autograd graph, so leaf grads come back
    # already un-flipped; an M/N-dim flip permutes the output, recorded in
    # outflip so the invariance gate can compare correctly.
    "mm": (((( "x", 0), ("y", 1)), (0, 1)),),
    "bmm": (((("x", 2), ("y", 1)), ()),),
    "mm_bcast": (((("x", 2), ("y", 0)), ()),),
    # binary (real-tier): the broadcast backward reduces the broadcast dim
    # (sums of 512k+ terms). Flipping the full-size operand x reorders the
    # backward reduction's term order; the forward output just permutes
    # (outflip=-1, bit-identical after flip) because the broadcast operand
    # y has size-1 dims. Autograd un-permutes the x leaf grad automatically.
    "add": (((("x", -1),), (-1,)),),
    "sub": (((("x", -1),), (-1,)),),
    "mul": (((("x", -1),), (-1,)),),
    "div": (((("x", -1),), (-1,)),),
    # reduce: flipping elements reorders the global/partial reduction;
    # forward values are permutation-invariant up to f32 noise, and the
    # backward scatters grad_out back elementwise (flip cancels in autograd).
    "sum": (((("x", -1),), ()),),
    "mean": (((("x", -1),), ()),),
    "amax": (((("x", -1),), ()),),
    "amin": (((("x", -1),), ()),),
}
# Proportional floor for noise_band: f32 mantissa is 24 bits, and cross-
# kernel-family accumulation of large correlated sums shows ~1e-6..1e-5
# relative deviation (measured 4.5e-6..7.6e-6); 2e-5 is a conservative floor
# tied to the actual grad magnitude.
FLOOR_REL = 2e-5


# The forward must be (near-)invariant under the perturbation; this threshold
# gates whether the dual run is a valid re-evaluation of the same math.
FORWARD_INVARIANCE_TOL = 1e-4


def _rerun_grads(case, perturb):
    """Rebuild the case inputs and run forward+backward under `perturb`,
    which mutates (tensors dict, attrs dict) before the OP call."""
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(seed_from_id(case["id"]))
    leaves, tensors = {}, {}
    for spec in case["inputs"]:
        base = gen_base(spec, g)
        if spec["leaf"]:
            base = base.requires_grad_(True)
            leaves[spec["name"]] = base
        tensors[spec["name"]] = apply_recipe(base, spec["recipe"])
    tensors, attrs = perturb(dict(tensors), dict(case["attrs"]))
    op = case["op"]
    if op == "conv_transpose2d" and "identity" in attrs:
        attrs = {k: v for k, v in attrs.items() if k != "identity"}
        x, w = tensors["x"], tensors["w"]
        b = tensors.get("b")
        alt = _convT_identity(x, w, b, attrs["s"], attrs["p"], attrs["d"],
                              attrs["g"], attrs["op"])
        gnames = [n for n in ("x", "w", "b") if n in leaves]
        grads2 = dict(zip(gnames, torch.autograd.grad(
            alt, [leaves[n] for n in gnames],
            grad_outputs=torch.ones_like(alt))))
        return alt, grads2
    out2, _ = OPS[op](tensors, case["scalars"], attrs)
    grads2 = dict(zip(leaves, torch.autograd.grad(
        out2, [leaves[n] for n in leaves],
        grad_outputs=torch.ones_like(out2))))
    return out2, grads2


def _convT_identity(x, w, b, s, p, d, g, op):
    """conv_transpose2d re-expressed as a strided-zero-grid conv2d:
    im2col+GEMM, the kernel family closest to gotorch's implementation."""
    s, p, d = s[0], p[0], d[0]
    n, ci, h, wd = x.shape
    k = w.shape[2]
    hout = (h - 1) * s - 2 * p + d * (k - 1) + 1 + op
    wout = (wd - 1) * s - 2 * p + d * (k - 1) + 1 + op
    w2 = w.transpose(0, 1).flip(2).flip(3)
    grid = torch.zeros(x.shape[0], x.shape[1], (h - 1) * s + 1,
                       (wd - 1) * s + 1, dtype=x.dtype)
    grid[:, :, ::s, ::s] = x
    pad = d * (k - 1) - p
    if pad < 0:
        raise ValueError("identity needs pad <= d*(k-1)")
    grid = F.pad(grid, (pad, pad + op, pad, pad + op))
    return F.conv2d(grid, w2, b, (1, 1), (0, 0), (d, d), g)


def noise_band(case, grads, out):
    """Cross-kernel-family calibration of the torch f32 reference band.

    conv2d: golden native im2col+GEMM vs oneDNN.  conv_transpose: golden
    native vs the strided-grid conv2d identity (pure im2col+GEMM).  matmul:
    two reduction orders via input flips.  band[input] = max |grad diff|;
    the runner asserts with max(class_tol, noise_band).  Perturbed runs
    failing the forward-invariance gate change the math, not the order,
    and yield no band."""
    orig_threads = torch.get_num_threads()
    orig_mkldnn = torch.backends.mkldnn.enabled
    bands = []
    try:
        if case["op"] == "conv2d":
            def perturb(tensors, attrs):
                torch.backends.mkldnn.enabled = True
                return tensors, attrs
            out2, grads2 = _rerun_grads(case, perturb)
            fwd = float((out2 - out).abs().max())
            if fwd <= FORWARD_INVARIANCE_TOL * (1.0 + float(out.detach().abs().max())):
                bands.append(grads2)
        elif case["op"] == "conv_transpose2d":
            def perturb(tensors, attrs):
                attrs = dict(attrs)
                attrs["identity"] = True
                return tensors, attrs
            out2, grads2 = _rerun_grads(case, perturb)
            fwd = float((out2 - out).abs().max())
            if fwd <= FORWARD_INVARIANCE_TOL * (1.0 + float(out.detach().abs().max())):
                bands.append(grads2)
        elif case["op"] in BAND_VARIANTS and case["tier"] == "real":
            for flips, outflip in BAND_VARIANTS[case["op"]]:
                def perturb(tensors, attrs, _f=flips):
                    for nm, d in _f:
                        if nm in tensors:
                            tensors[nm] = tensors[nm].flip(d)
                    return tensors, attrs
                out2, grads2 = _rerun_grads(case, perturb)
                if outflip:
                    out2 = out2.flip(outflip)
                fwd = float((out2 - out).abs().max())
                if fwd <= FORWARD_INVARIANCE_TOL * (1.0 + float(out.detach().abs().max())):
                    bands.append(grads2)
    finally:
        torch.set_num_threads(orig_threads)
        torch.backends.mkldnn.enabled = orig_mkldnn
    # Proportional floor: cross-order f32 accumulation error scales with the
    # sum of |terms|, which tracks max|grad| (measured relative diff 4.5e-6
    # to 7.6e-6 across families); 2e-5 keeps a safety margin. Without the
    # floor, small-magnitude grads of large sums carry unrecorded noise.
    band = {}
    for grads2 in bands:
        for n, g2 in grads2.items():
            if n in grads:
                band[n] = max(band.get(n, 0.0),
                              float((g2 - grads[n]).abs().max()))
    for n in band:
        floor = FLOOR_REL * float(grads[n].detach().abs().max())
        band[n] = max(band[n], floor)
    return band


def run_case(case):
    """Compute reference; returns (output, aux, grads{name:t}, bases{name:t})."""
    g = torch.Generator().manual_seed(seed_from_id(case["id"]))
    leaves, bases, tensors = {}, {}, {}
    for spec in case["inputs"]:
        base = gen_base(spec, g)
        bases[spec["name"]] = base
        if spec["leaf"]:
            base = base.requires_grad_(True)
            leaves[spec["name"]] = base
        tensors[spec["name"]] = apply_recipe(base, spec["recipe"])
    # BN updates rm/rv in place; the blob must keep the pre-update buffers
    # (inputs = forward inputs) while aux records the post-update values.
    if case["op"] == "batch_norm":
        for n in ("rm", "rv"):
            bases[n] = bases[n].detach().clone()
    out, aux = OPS[case["op"]](tensors, case["scalars"], case["attrs"])
    seed = torch.ones_like(out)
    grads = dict(zip(leaves, torch.autograd.grad(out, [leaves[n] for n in leaves],
                                                 grad_outputs=seed)))
    if case["op"] == "batch_norm":
        pin_bn_grads(case, grads, tensors)
    return out, aux, grads, bases


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------
def put_tensor(bf, t):
    """Append tensor to blob; return the blob record."""
    arr = t.detach().cpu().contiguous().numpy()
    if arr.dtype == np.int64:
        dt, npdt = "i64", np.int64
    else:
        dt, npdt = "f32", np.float32
    raw = arr.astype(npdt).tobytes()
    off = bf.tell()
    pad = (-off) % ALIGN
    if pad:
        bf.write(b"\0" * pad)
        off += pad
    bf.write(raw)
    return {"shape": list(arr.shape), "dtype": dt, "off": off, "nbytes": len(raw)}


def generate(families, tiers, outdir):
    os.makedirs(outdir, exist_ok=True)
    summary = {}
    for family in families:
        cases = [c for c in CASES if c["family"] == family and c["tier"] in tiers]
        if not cases:
            continue
        bin_path = os.path.join(outdir, family + ".bin")
        json_path = os.path.join(outdir, family + ".json")
        counts = {t: 0 for t in TIERS}
        out_cases = []
        with open(bin_path, "wb") as bf:
            for c in cases:
                out, aux, grads, bases = run_case(c)
                for spec in c["inputs"]:
                    spec["blob"] = put_tensor(bf, bases[spec["name"]])
                rec = dict(c)
                rec["output"] = put_tensor(bf, out)
                rec["aux"] = {k: put_tensor(bf, v) for k, v in aux.items()}
                rec["grads"] = {n: put_tensor(bf, t) for n, t in grads.items()}
                nb = noise_band(c, grads, out)
                if nb:
                    rec["noise_band"] = nb
                counts[c["tier"]] += 1
                out_cases.append(rec)
        bytes_total = os.path.getsize(bin_path)
        meta = {
            "format": FORMAT_VERSION,
            "generator": "parity_gen.py",
            "torch": torch.__version__,
            "dtype": "float32",
            "device": "cpu",
            "backend": "native (mkldnn off)",
            "seed_rule": "seed = crc32(case_id)",
            "blob": os.path.basename(bin_path),
            "bytes": bytes_total,
            "counts": counts,
        }
        tmp = json_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"meta": meta, "cases": out_cases}, f)
        os.replace(tmp, json_path)
        summary[family] = (len(out_cases), bytes_total, counts)
        print("family %-16s cases=%-5d bytes=%-12d %s" %
              (family, len(out_cases), bytes_total, counts), flush=True)
    return summary


# ---------------------------------------------------------------------------
# Self-check: reload golden files, recompute, compare
# ---------------------------------------------------------------------------
def read_tensor(outdir, blob, rec):
    path = os.path.join(outdir, blob)
    npdt = np.int64 if rec["dtype"] == "i64" else np.float32
    with open(path, "rb") as f:
        f.seek(rec["off"])
        raw = f.read(rec["nbytes"])
    return torch.from_numpy(np.frombuffer(raw, dtype=npdt).copy()).reshape(rec["shape"])


def selfcheck(n, outdir, sample_seed=42):
    all_cases = []
    for family in FAMILIES:
        jp = os.path.join(outdir, family + ".json")
        if not os.path.exists(jp):
            continue
        with open(jp) as f:
            data = json.load(f)
        for c in data["cases"]:
            c["_blob"] = data["meta"]["blob"]
            all_cases.append(c)
    picks = random.Random(sample_seed).sample(all_cases, min(n, len(all_cases)))
    fails = 0
    for c in picks:
        blob = c["_blob"]
        g = torch.Generator().manual_seed(seed_from_id(c["id"]))
        leaves, tensors = {}, {}
        for spec in c["inputs"]:
            base = read_tensor(outdir, blob, spec["blob"])
            if spec["gen"] == "idx":
                base = base.to(torch.int64)
            else:
                base = base.float().requires_grad_(spec["leaf"])
            if spec["leaf"]:
                leaves[spec["name"]] = base
            tensors[spec["name"]] = apply_recipe(base, spec["recipe"])
        out, aux = OPS[c["op"]](tensors, c["scalars"], c["attrs"])
        grads = dict(zip(leaves, torch.autograd.grad(
            out, [leaves[n] for n in leaves], grad_outputs=torch.ones_like(out))))
        rtol, atol = SELFCHECK_TOL[c["tol"]["class"]]
        ok, msg = True, []
        if c["op"] == "batch_norm":
            # analytic-truth check: f64 recomputation of gamma/beta grads
            # must match the pinned values. training: gamma 0 (batch-stats
            # normalization), beta N*H*W. eval: gamma = f64 closed form
            # sum g*(x-rm)/sqrt(rv+eps), beta N*H*W.
            t64 = {s["name"]: apply_recipe(
                read_tensor(outdir, blob, s["blob"]).double(), s["recipe"])
                for s in c["inputs"]}
            xs = c["inputs"][0]["shape"]  # logical (viewed) shape
            nhw = 1
            for d in xs[:1] + xs[2:]:
                nhw *= d
            refs = {"b": torch.full_like(grads.get("b", torch.empty(0)),
                                         float(nhw)).double()}
            if c["attrs"]["training"]:
                refs["w"] = torch.zeros_like(refs["b"])
            else:
                xh = (t64["x"] - t64["rm"].view(1, -1, 1, 1)) / \
                    torch.sqrt(t64["rv"].view(1, -1, 1, 1) + 1e-5)
                refs["w"] = xh.sum(dim=(0, 2, 3))
            names64 = [n for n in ("w", "b") if n in t64]
            if names64:
                for n in names64:
                    t64[n] = t64[n].requires_grad_(True)
                o64, _ = OPS["batch_norm"](t64, c["scalars"], c["attrs"])
                for n, gv in zip(names64, torch.autograd.grad(
                        o64, [t64[n] for n in names64],
                        grad_outputs=torch.ones_like(o64))):
                    ref = refs[n]
                    m = (gv - ref).abs().max().item()
                    if m > 1e-6 * max(1.0, float(ref.abs().max())):
                        ok = False
                        msg.append("analytic truth violated: |grad.%s-ref|=%g"
                                   % (n, m))
            for n in ("w", "b"):
                if n in grads:
                    grads[n] = refs[n].float().clone()

        def cmp(name, got, rec):
            nonlocal ok
            ref = read_tensor(outdir, blob, rec)
            if atol == 0.0 and rtol == 0.0:
                if not torch.equal(got, ref):
                    ok = False
                    msg.append("%s not bitexact (max|d|=%g)" %
                               (name, (got.float() - ref.float()).abs().max().item()))
                return
            err = (got.float() - ref.float()).abs()
            bad = (err > atol + rtol * ref.float().abs()).sum().item()
            if bad:
                ok = False
                msg.append("%s %d/%d elems over tol (max|d|=%g)" %
                           (name, bad, ref.numel(), err.max().item()))

        cmp("out", out, c["output"])
        for k, rec in c.get("aux", {}).items():
            cmp("aux." + k, aux[k], rec)
        for name, t in grads.items():
            cmp("grad." + name, t, c["grads"][name])
        print("selfcheck %-46s %s" % (c["id"], "ok" if ok else "FAIL: " + "; ".join(msg)),
              flush=True)
        if not ok:
            fails += 1
    print("selfcheck: %d/%d passed" % (len(picks) - fails, len(picks)))
    return fails == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="parity_golden")
    ap.add_argument("--families", default="all", help="comma list or 'all'")
    ap.add_argument("--tier", default="all", choices=("all",) + TIERS)
    ap.add_argument("--selfcheck", type=int, default=0,
                    help="re-verify N sampled golden cases after generation")
    args = ap.parse_args()

    fams = FAMILIES if args.families == "all" else tuple(args.families.split(","))
    for f in fams:
        if f not in FAMILIES:
            sys.exit("unknown family: %s" % f)
    tiers = TIERS if args.tier == "all" else (args.tier,)

    for f in fams:
        BUILDERS[f]()
    selected = [c for c in CASES if c["tier"] in tiers]
    print("planned %d cases across %d families (tiers=%s)" %
          (len(selected), len(fams), ",".join(tiers)), flush=True)
    summary = generate(fams, tiers, args.out)
    total = sum(s[0] for s in summary.values())
    bytes_total = sum(s[1] for s in summary.values())
    print("total: %d cases, %.1f MB" % (total, bytes_total / 1e6), flush=True)
    if args.selfcheck:
        if not selfcheck(args.selfcheck, args.out):
            sys.exit(1)


if __name__ == "__main__":
    main()
