#!/usr/bin/env python3
"""Export the YOLOv1 training-parity gate reference.

Independent PyTorch transcription of yolov1.cfg + the darknet 2016
detection loss (detection_layer.c): SSE planes, responsible box by
IoU-best, sqrt w/h. Loads the same darknet weight file as the Go v1
package, runs 3 SGD steps on a fixed batch, and writes to testdata/:
  yolov1_train_gate.safetensors  — final named params + gate_input
  yolov1_train_golden.json       — per-step (box, cls, obj) sums
  yolov1_train_grads.safetensors — step-0 parameter gradients
  yolov1_train_step0.safetensors — post-step-0 named params
  yolov1_head_grads.safetensors  — loss-only backward on the detached raw

Usage: python3 tools/export_v1_train_gate.py -w yolov1.weights
"""
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

# mirrors yolov1.cfg: (out, k, s); pools after convs 0, 1, 5, 15
CONVS = [
    (64, 7, 2), (192, 3, 1),
    (128, 1, 1), (256, 3, 1), (256, 1, 1), (512, 3, 1),
    (256, 1, 1), (512, 3, 1), (256, 1, 1), (512, 3, 1), (256, 1, 1), (512, 3, 1), (256, 1, 1), (512, 3, 1),
    (512, 1, 1), (1024, 3, 1),
    (512, 1, 1), (1024, 3, 1), (512, 1, 1), (1024, 3, 1),
    (1024, 3, 1), (1024, 3, 2), (1024, 3, 1), (1024, 3, 1),
]
POOL_AFTER = {0, 1, 5, 15}
LOCAL_LOC, LOCAL_C, LOCAL_K, LOCAL_IN = 49, 256, 3, 1024
FC_IN = 12544
S, NB, CLS = 7, 2, 20
LOCS, PER = S * S, S * S * (CLS + NB * 5)
FC_OUT = LOCS * (CLS + NB * 5)
COORD, OBJ, NOOBJ, CLS_S = 5.0, 1.0, 0.5, 1.0

out = Path(__file__).resolve().parent.parent / "testdata"


def local_layer(x, w, cur):
    nb = LOCAL_LOC * LOCAL_C
    biases = torch.from_numpy(w[cur: cur + nb].copy()).reshape(LOCAL_C, LOCAL_LOC); cur += nb
    nw = LOCAL_LOC * LOCAL_C * LOCAL_K * LOCAL_K * LOCAL_IN
    lw = torch.from_numpy(w[cur: cur + nw].copy()).reshape(LOCAL_LOC, LOCAL_C, LOCAL_K * LOCAL_K * LOCAL_IN); cur += nw
    col = F.unfold(x, LOCAL_K, padding=1)  # [B, 9216, 49]
    local = torch.einsum("bkv,vkm->bmv", col, lw.transpose(1, 2))  # [B, C, loc]
    local = local + biases.view(1, LOCAL_C, LOCAL_LOC)
    return F.leaky_relu(local.reshape(-1, LOCAL_C, 7, 7), 0.1), cur  # CHW


def load_params(w, num):
    params = {}
    cur = 0
    cin = 3
    for i, (out_c, k, s) in enumerate(CONVS):
        bias = torch.from_numpy(w[cur: cur + out_c].copy()); cur += out_c
        scales = torch.from_numpy(w[cur: cur + out_c].copy()); cur += out_c
        mean = torch.from_numpy(w[cur: cur + out_c].copy()); cur += out_c
        var = torch.from_numpy(w[cur: cur + out_c].copy()); cur += out_c
        nw = out_c * cin * k * k
        weight = torch.from_numpy(w[cur: cur + nw].copy()).reshape(out_c, cin, k, k); cur += nw
        params[f"conv{i}.weight"] = weight
        params[f"bn{i}.weight"] = scales
        params[f"bn{i}.bias"] = bias
        params[f"bn{i}.running_mean"] = mean
        params[f"bn{i}.running_var"] = var
        cin = out_c
    nb_loc = LOCAL_LOC * LOCAL_C
    params["local.bias"] = torch.from_numpy(w[cur: cur + nb_loc].copy()).reshape(LOCAL_C, LOCAL_LOC); cur += nb_loc
    params["local.weight"] = torch.from_numpy(
        w[cur: cur + LOCAL_LOC * LOCAL_C * 9 * LOCAL_IN].copy()).reshape(LOCAL_LOC, LOCAL_C, 9 * LOCAL_IN)
    cur += LOCAL_LOC * LOCAL_C * 9 * LOCAL_IN
    fc_out = LOCS * (CLS + num * 5)
    params["fc.bias"] = torch.from_numpy(w[cur: cur + fc_out].copy()); cur += fc_out
    params["fc.weight"] = torch.from_numpy(
        w[cur: cur + FC_IN * fc_out].copy()).reshape(fc_out, FC_IN)
    return params


def forward(x, p):
    y = x
    cin = 3
    for i, (out_c, k, s) in enumerate(CONVS):
        y = F.conv2d(y, p[f"conv{i}.weight"], stride=s, padding=k // 2)
        y = F.batch_norm(
            y, p[f"bn{i}.running_mean"], p[f"bn{i}.running_var"],
            p[f"bn{i}.weight"], p[f"bn{i}.bias"], training=False, eps=1e-5)
        y = F.leaky_relu(y, 0.1)
        if i in POOL_AFTER:
            y = F.max_pool2d(y, 2, 2)
    col = F.unfold(y, LOCAL_K, padding=1)  # [B, 9216, 49]
    local = torch.einsum("bkv,vkm->bmv", col, p["local.weight"].transpose(1, 2))
    local = local + p["local.bias"].view(1, LOCAL_C, LOCAL_LOC)
    local = F.leaky_relu(local.reshape(-1, LOCAL_C, 7, 7), 0.1)
    return local.flatten(1) @ p["fc.weight"].t() + p["fc.bias"]


def loss_planes(raw, batch, NB):
    PER = LOCS * (CLS + NB * 5)
    raw = raw.view(-1)
    target = torch.zeros_like(raw)
    boxw = torch.zeros_like(raw)
    clsw = torch.zeros_like(raw)
    objw = torch.zeros_like(raw)
    for b in range(2):  # no-object applies only to each image's conf segment
        base = b * PER
        objw[base + LOCS * CLS: base + LOCS * (CLS + NB)] = NOOBJ
    for b, objs in enumerate(batch):
        base = b * PER
        for o in objs:
            col = min(int(o["x"] * S), S - 1)
            row = min(int(o["y"] * S), S - 1)
            loc = row * S + col
            clsw[base + loc * CLS: base + (loc + 1) * CLS] = CLS_S
            target[base + loc * CLS + int(o["cls"])] = 1.0
            best, best_score = 0, -1e9
            any_iou = False
            for j in range(NB):
                bi = base + LOCS * (CLS + NB) + (loc * NB + j) * 4
                px = (raw[bi].item() + col) / S
                py = (raw[bi + 1].item() + row) / S
                pw = raw[bi + 2].item() ** 2
                ph = raw[bi + 3].item() ** 2
                tx, ty, tw, th = o["x"], o["y"], o["w"], o["h"]
                x1, y1 = max(px - pw / 2, tx - tw / 2), max(py - ph / 2, ty - th / 2)
                x2, y2 = min(px + pw / 2, tx + tw / 2), min(py + ph / 2, ty + th / 2)
                inter = max(x2 - x1, 0) * max(y2 - y1, 0)
                iou = inter / max(pw * ph + tw * th - inter, 1e-9)
                rmse = (px - tx) ** 2 + (py - ty) ** 2 + (pw - tw) ** 2 + (ph - th) ** 2
                score = iou if iou > 0 else -rmse
                if iou > 0:
                    any_iou = True
                if score > best_score and (iou > 0 or not any_iou):
                    best, best_score = j, score
            ci = base + LOCS * CLS + loc * NB + best
            objw[ci] = OBJ
            target[ci] = 1.0
            bi = base + LOCS * (CLS + NB) + (loc * NB + best) * 4
            boxw[bi: bi + 4] = COORD
            target[bi + 0] = o["x"] * S - col
            target[bi + 1] = o["y"] * S - row
            target[bi + 2] = math.sqrt(o["w"])
            target[bi + 3] = math.sqrt(o["h"])
    return target, boxw, clsw, objw


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("-w", required=True)
    ap.add_argument("-num", type=int, default=2)
    args = ap.parse_args()

    raw = np.fromfile(args.w, dtype=np.float32)
    major, minor = (int(v) for v in raw[:2].view(np.int32))
    skip = 5 if (major * 10 + minor >= 2 and major < 1000 and minor < 1000) else 4
    w = raw[skip:].copy()

    torch.manual_seed(0)
    x = torch.randn(2, 3, 448, 448)
    params = load_params(w, args.num)

    batch = [
        [dict(cls=5, x=0.35, y=0.35, w=0.25, h=0.25),
         dict(cls=0, x=0.72, y=0.62, w=0.3, h=0.3)],
        [dict(cls=0, x=0.45, y=0.5, w=0.3, h=0.35)],
    ]

    # head-grad reference: loss-only backward on the detached raw output
    raw0 = forward(x, params)
    rl = raw0.detach().clone().view(-1).requires_grad_(True)
    target, boxw, clsw, objw = loss_planes(rl, batch, args.num)
    diff = rl - target
    lb = (boxw * diff * diff).sum()
    lc = (clsw * diff * diff).sum()
    lo = (objw * diff * diff).sum()
    (lb + lc + lo).backward()
    save_file({"head_grad": rl.grad}, out / "yolov1_head_grads.safetensors")
    print(f"head: box {float(lb):.4f} cls {float(lc):.4f} obj {float(lo):.4f}")

    # 3 training steps
    named = {}
    for k, v in params.items():
        if "running_" in k:
            named[k] = v.clone()  # buffers: no grad (torch batch_norm refuses)
        else:
            named[k] = v.clone().requires_grad_(True)
    # v1's untrained FC outputs are large: even lr 1e-3 explodes in one step —
    # the gate pins step parity at a stable lr, not convergence
    opt = torch.optim.SGD(named.values(), lr=1e-6, momentum=0.937)
    items = []
    for step in range(3):
        rawp = forward(x, named).view(-1)
        target, boxw, clsw, objw = loss_planes(rawp, batch, args.num)
        diff = rawp - target
        lb = (boxw * diff * diff).sum()
        lc = (clsw * diff * diff).sum()
        lo = (objw * diff * diff).sum()
        total = lb + lc + lo
        total.backward()
        grads = {}
        for k, v in named.items():
            if v.grad is None:
                continue
            g = v.grad.float()
            if k == "local.weight":  # goyolo stores [loc, k, C]
                g = g.reshape(LOCAL_LOC, LOCAL_C, 9 * LOCAL_IN).permute(0, 2, 1)
            grads[f"grad_{k}"] = g.contiguous()
        if step == 0:
            save_file(grads, out / "yolov1_train_grads.safetensors")
        opt.step()
        opt.zero_grad()
        if step == 0:
            sd0 = {}
            for k, v in named.items():
                v32 = v.float()
                if k == "local.weight":  # goyolo stores [loc, k, C]
                    v32 = v32.reshape(LOCAL_LOC, LOCAL_C, 9 * LOCAL_IN).permute(0, 2, 1)
                sd0[k] = v32.contiguous()
            save_file(sd0, out / "yolov1_train_step0.safetensors")
        d = (float(lb), float(lc), float(lo))
        items.append({"box_loss": d[0], "cls_loss": d[1], "obj_loss": d[2]})
        print(f"yolov1 step {step}: {d} total={float(total):.4f}")

    sd = {"gate_input": x}
    for k, v in named.items():
        v32 = v.float()
        if k == "local.weight":  # goyolo stores [loc, k, C]
            v32 = v32.reshape(LOCAL_LOC, LOCAL_C, 9 * LOCAL_IN).permute(0, 2, 1)
        sd[k] = v32.contiguous()
    save_file(sd, out / "yolov1_train_gate.safetensors")
    json.dump({"steps": items}, open(out / "yolov1_train_golden.json", "w"), indent=1)
    print(f"{len(sd)} tensors -> testdata/yolov1_train_gate.safetensors")


if __name__ == "__main__":
    main()
