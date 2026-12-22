#!/usr/bin/env python3
"""Export the YOLOv2 training-parity gate reference.

Independent PyTorch transcription of yolov2-voc.cfg (row plan mirroring
export_v2_golden.py) + the darknet region loss (region_layer.c): SSE planes
on the activated predictions (sigmoid x/y/obj, softmax classes) evaluated
with identity gradient in the raw logits (Y = a.detach() + raw -
raw.detach()). Loads the same darknet weight file as the Go v2 package,
runs 3 SGD steps on a fixed batch (BNs in train mode — the darknet network
carries real batch norms), and writes to testdata/:
  yolov2_train_gate.safetensors  — final named params/buffers + gate_input
  yolov2_train_golden.json       — per-step (box, cls, obj) sums
  yolov2_train_grads.safetensors — step-0 parameter gradients
  yolov2_train_step0.safetensors — post-step-0 named params/buffers
  yolov2_head_grads.safetensors  — loss-only backward on the detached raw

Usage: python3 tools/export_v2_train_gate.py -w yolov2-voc_synth.weights
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

# row → (out_c, k, s, cin); rows not listed are maxpools (1, 3, 7, 11, 17),
# route (25, 28) or reorg (27).
CONVS = {
    0: (32, 3, 1, 3),
    2: (64, 3, 1, 32),
    4: (128, 3, 1, 64),
    5: (64, 1, 1, 128),
    6: (128, 3, 1, 64),
    8: (256, 3, 1, 128),
    9: (128, 1, 1, 256),
    10: (256, 3, 1, 128),
    12: (512, 3, 1, 256),
    13: (256, 1, 1, 512),
    14: (512, 3, 1, 256),
    15: (256, 1, 1, 512),
    16: (512, 3, 1, 256),
    18: (1024, 3, 1, 512),
    19: (512, 1, 1, 1024),
    20: (1024, 3, 1, 512),
    21: (512, 1, 1, 1024),
    22: (1024, 3, 1, 512),
    23: (1024, 3, 1, 1024),
    24: (1024, 3, 1, 1024),
    26: (64, 1, 1, 512),
    29: (1024, 3, 1, 1280),
    30: (125, 1, 1, 1024),
}
ROWS = 31
REORG_STRIDE = 2

NB, CLS, NV = 5, 20, 25
GW, GH = 13, 13
HW = GW * GH
NOOBJ, OBJ, COORD_S, CLS_S, THRESH = 1.0, 5.0, 1.0, 1.0, 0.6
ANCH = [1.3221, 1.73145, 3.19275, 4.00944, 5.05587, 8.09892, 9.47112, 4.84053, 11.2364, 10.0071]

out = Path(__file__).resolve().parent.parent / "testdata"

# darknet row → Go module-tree names (conv0..conv22 in convTable order, bn0..bn21)
_ROWS = sorted(CONVS)
ROW_CONV = {r: i for i, r in enumerate(_ROWS)}
ROW_BN = {}
for _i, _r in enumerate(_ROWS):
    if _r != 30:
        ROW_BN[_r] = _i - sum(1 for _x in _ROWS[:_i] if _x == 30)


def reorg(x):
    b, c, h, w = x.shape
    s_ = REORG_STRIDE
    oc = c // (s_ * s_)
    xv = x.view(b, oc, h * s_, w * s_)
    out = torch.empty(b, c, h, w)
    jj = torch.arange(h) * s_
    ii = torch.arange(w) * s_
    for off in range(s_ * s_):
        out[:, off * oc : (off + 1) * oc] = xv[:, :, jj + off // s_][:, :, :, ii + off % s_]
    n = b * (h // s_) * (w // s_) * (c * s_ * s_)
    flat = torch.cat([out.reshape(b, -1), torch.zeros(b, n - b * c * h * w)], 1)
    return flat.reshape(b, c * s_ * s_, h // s_, w // s_)


def forward(x, p, update=True):
    rows = [None] * ROWS
    y = x
    for r in range(ROWS):
        if r not in CONVS:
            if r in (1, 3, 7, 11, 17):
                y = F.max_pool2d(y, 2, 2)
            elif r == 25:
                y = rows[16]
            elif r == 28:
                y = torch.cat([rows[27], rows[24]], 1)
            rows[r] = y
            continue
        out_c, k, s, cin = CONVS[r]
        if r == 30:
            y = F.conv2d(y, p[f"conv{ROW_CONV[r]}.weight"], bias=p[f"conv{ROW_CONV[r]}.bias"], stride=s, padding=k // 2)
            rows[r] = y
            continue
        b = ROW_BN[r]
        y = F.conv2d(y, p[f"conv{ROW_CONV[r]}.weight"], stride=s, padding=k // 2)
        # manual train-mode BN: this venv's F.batch_norm(training=True) deviates
        # from the textbook batch-stat formula, so transcribe it explicitly
        # (batch-mean/biased-var normalization + torch-convention buffer update)
        mean = y.mean((0, 2, 3), keepdim=True)
        var = y.var((0, 2, 3), keepdim=True, correction=0)
        yb = (y - mean) / (var + 1e-5).sqrt()
        y = yb * p[f"bn{b}.weight"].view(1, -1, 1, 1) + p[f"bn{b}.bias"].view(1, -1, 1, 1)
        if update:
            n_ = y.shape[0] * y.shape[2] * y.shape[3]
            with torch.no_grad():
                p[f"bn{b}.running_mean"].mul_(0.9).add_(0.1 * mean.flatten())
                unb = var * (n_ / (n_ - 1))
                p[f"bn{b}.running_var"].mul_(0.9).add_(0.1 * unb.flatten())
        y = F.leaky_relu(y, 0.1)
        if r == 26:  # row 27's pass-through reorg folded into the conv row
            y = reorg(y)
        rows[r] = y
    return y


def region_boxes(rw, av, b, n, j, i):
    """decoded pred box: x/y from the activated values, w/h exp(raw logit)
    (darknet activates only the x/y/obj channels in l.output)."""
    px = (i + av[b, n * NV + 0, j, i].item()) / GW
    py = (j + av[b, n * NV + 1, j, i].item()) / GH
    pw = math.exp(rw[b, n * NV + 2, j, i].item()) * ANCH[2 * n] / GW
    ph = math.exp(rw[b, n * NV + 3, j, i].item()) * ANCH[2 * n + 1] / GH
    return px, py, pw, ph


def iou(ax, ay, aw, ah, bx, by, bw, bh):
    x1, y1 = max(ax - aw / 2, bx - bw / 2), max(ay - ah / 2, by - bh / 2)
    x2, y2 = min(ax + aw / 2, bx + bw / 2), min(ay + ah / 2, by + bh / 2)
    inter = max(x2 - x1, 0) * max(y2 - y1, 0)
    return inter / max(aw * ah + bw * bh - inter, 1e-9)


def loss_terms(raw, batch):
    """region SSE on the activated predictions with identity gradient:
    Y = a.detach() + raw − raw.detach(); returns the per-group sums and the
    tracked total (targets/weights transcribed from region_layer.c)."""
    a = torch.zeros_like(raw)
    for n in range(NB):  # sigmoid x/y/obj per anchor, softmax its classes
        a[:, n*NV+0] = raw[:, n*NV+0].sigmoid()
        a[:, n*NV+1] = raw[:, n*NV+1].sigmoid()
        a[:, n*NV+4] = raw[:, n*NV+4].sigmoid()
        a[:, n*NV+5: (n+1)*NV] = raw[:, n*NV+5: (n+1)*NV].softmax(1)
    ad = a.detach()
    target = torch.zeros_like(raw)
    boxw = torch.zeros_like(raw)
    clsw = torch.zeros_like(raw)
    objw = torch.zeros_like(raw)
    objw[:, [n * NV + 4 for n in range(NB)]] = NOOBJ  # every anchor's conf
    for b, objs in enumerate(batch):
        for j in range(GH):
            for i in range(GW):
                for n in range(NB):
                    px, py, pw, ph = region_boxes(raw, ad, b, n, j, i)
                    best = max((iou(px, py, pw, ph, o["x"], o["y"], o["w"], o["h"]) for o in objs), default=0.0)
                    if best > THRESH:
                        objw[b, n * NV + 4, j, i] = 0
        for o in objs:
            i = min(int(o["x"] * GW), GW - 1)
            j = min(int(o["y"] * GH), GH - 1)
            best_n, best_iou = 0, -1e9
            for n in range(NB):
                pw = ANCH[2 * n] / GW
                ph = ANCH[2 * n + 1] / GH
                iv = min(pw, o["w"]) * min(ph, o["h"])
                v = iv / max(pw * ph + o["w"] * o["h"] - iv, 1e-9)
                if v > best_iou:
                    best_iou, best_n = v, n
            scale = COORD_S * (2 - o["w"] * o["h"])
            for c in range(4):
                boxw[b, best_n * NV + c, j, i] = scale
            target[b, best_n * NV + 0, j, i] = o["x"] * GW - i
            target[b, best_n * NV + 1, j, i] = o["y"] * GH - j
            target[b, best_n * NV + 2, j, i] = math.log(o["w"] * GW / ANCH[2 * best_n])
            target[b, best_n * NV + 3, j, i] = math.log(o["h"] * GH / ANCH[2 * best_n + 1])
            px, py, pw, ph = region_boxes(raw, ad, b, best_n, j, i)
            objw[b, best_n * NV + 4, j, i] = OBJ
            target[b, best_n * NV + 4, j, i] = iou(px, py, pw, ph, o["x"], o["y"], o["w"], o["h"])
            for c in range(CLS):
                clsw[b, best_n * NV + 5 + c, j, i] = CLS_S
                if c == o["cls"]:
                    target[b, best_n * NV + 5 + c, j, i] = 1.0
    y = ad + raw - raw.detach()
    lb = (boxw * (target - y) ** 2).sum()
    lc = (clsw * (target - y) ** 2).sum()
    lo = (objw * (target - y) ** 2).sum()
    return lb, lc, lo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-w", required=True)
    args = ap.parse_args()

    raw = np.fromfile(args.w, dtype=np.float32)
    major, minor = (int(v) for v in raw[:2].view(np.int32))
    skip = 5 if (major * 10 + minor >= 2 and major < 1000 and minor < 1000) else 4
    w = raw[skip:].copy()

    torch.manual_seed(0)
    x = torch.randn(2, 3, 416, 416)

    # params in darknet stream order → Go module-tree names (conv0..conv22 in
    # convTable order, bn0..bn21 over the BN convs; the last conv is conv22)
    params = {}
    cur = 0
    rows = sorted(CONVS)
    bi = 0
    for go_i, r in enumerate(rows):
        out_c, k, s, cin = CONVS[r]
        if r == 30:
            params[f"conv{go_i}.bias"] = torch.from_numpy(w[cur: cur + out_c].copy()); cur += out_c  # bias precedes weight (no BN)
            nw = cin * out_c * k * k
            params[f"conv{go_i}.weight"] = torch.from_numpy(w[cur: cur + nw].copy()).reshape(out_c, cin, k, k); cur += nw
            continue
        params[f"bn{bi}.bias"] = torch.from_numpy(w[cur: cur + out_c].copy()); cur += out_c
        params[f"bn{bi}.weight"] = torch.from_numpy(w[cur: cur + out_c].copy()); cur += out_c
        params[f"bn{bi}.running_mean"] = torch.from_numpy(w[cur: cur + out_c].copy()); cur += out_c
        params[f"bn{bi}.running_var"] = torch.from_numpy(w[cur: cur + out_c].copy()); cur += out_c
        nw = cin * out_c * k * k
        params[f"conv{go_i}.weight"] = torch.from_numpy(w[cur: cur + nw].copy()).reshape(out_c, cin, k, k); cur += nw
        bi += 1

    batch = [
        [dict(cls=5, x=0.35, y=0.35, w=0.25, h=0.25),
         dict(cls=0, x=0.72, y=0.62, w=0.3, h=0.3)],
        [dict(cls=0, x=0.45, y=0.5, w=0.3, h=0.35)],
    ]

    # head-grad reference: loss-only backward on the detached raw output
    raw0 = forward(x, params, update=False)
    rl = raw0.detach().clone().requires_grad_(True)
    lb, lc, lo = loss_terms(rl, batch)
    (lb + lc + lo).backward()
    save_file({"head_grad": rl.grad.contiguous()}, out / "yolov2_head_grads.safetensors")
    print(f"head: box {float(lb):.4f} cls {float(lc):.4f} obj {float(lo):.4f}")

    named = {}
    for k, v in params.items():
        if "running_" in k:
            named[k] = v.clone()
        else:
            named[k] = v.clone().requires_grad_(True)
    opt = torch.optim.SGD([v for v in named.values() if v.requires_grad], lr=1e-6, momentum=0.937)
    items = []
    for step in range(3):
        rawp = forward(x, named)
        lb, lc, lo = loss_terms(rawp, batch)
        total = lb + lc + lo
        total.backward()
        if step == 0:
            save_file({f"grad_{k}": v.grad.contiguous() for k, v in named.items() if v.grad is not None},
                      out / "yolov2_train_grads.safetensors")
        opt.step()
        opt.zero_grad()
        if step == 0:
            save_file({k: v.detach().float().contiguous() for k, v in named.items()},
                      out / "yolov2_train_step0.safetensors")
        d = (float(lb), float(lc), float(lo))
        items.append({"box_loss": d[0], "cls_loss": d[1], "obj_loss": d[2]})
        print(f"yolov2 step {step}: {d} total={float(total):.4f}")

    sd = {"gate_input": x}
    sd.update({k: v.detach().float().contiguous() for k, v in named.items()})
    save_file(sd, out / "yolov2_train_gate.safetensors")
    json.dump({"steps": items}, open(out / "yolov2_train_golden.json", "w"), indent=1)
    print(f"{len(sd)} tensors -> testdata/yolov2_train_gate.safetensors")


if __name__ == "__main__":
    main()
