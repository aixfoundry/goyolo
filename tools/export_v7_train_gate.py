#!/usr/bin/env python3
"""Export the YOLOv7 training-parity gate reference (pinned heads).

The 640-input ELAN forward is chaotic fp32, so — as for v4 — the reference
loss/backward is computed on the Go side's own detached head outputs
(V7_DUMP=1 in the gate test writes go_v7_heads.safetensors). Transcribes
ComputeLoss (utils/loss.py:422) exactly as train/loss_v7.go does:
build_targets (anchor wh-ratio < anchor_t 4.0, 5-offset scheme with g 0.5),
lbox = mean(1 − CIoU), tobj = detached IoU at assigned cells, BCE-with-logits
objectness × balance [4, 1, 0.4], one-hot class BCE, hyp (box .05, cls .3,
obj .7) × batch.

Usage: python3 tools/export_v7_train_gate.py -heads go_v7_heads.safetensors
"""
import argparse
import math
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

out = Path(__file__).resolve().parent.parent / "testdata"

STRIDES = [8, 16, 32]
ANCHORS = [
    [[1.5, 2.0], [2.375, 4.5], [5.0, 3.5]],
    [[2.25, 4.6875], [4.75, 3.4375], [4.5, 9.125]],
    [[4.4375, 3.4375], [6.0, 7.59375], [14.34375, 12.53125]],
]
NC = 80
BOX, CLS, OBJ = 0.05, 0.3, 0.7
BALANCE = [4.0, 1.0, 0.4]
ANCHOR_T = 4.0


def iou4(ax, ay, aw, ah, bx, by, bw, bh):
    x1, y1 = max(ax - aw / 2, bx - bw / 2), max(ay - ah / 2, by - bh / 2)
    x2, y2 = min(ax + aw / 2, bx + bw / 2), min(ay + ah / 2, by + bh / 2)
    inter = max(x2 - x1, 0) * max(y2 - y1, 0)
    return inter / max(aw * ah + bw * bh - inter, 1e-9)


def build_targets(raw, batch, lvl):
    """assignments as dicts — mirrors loss_v7.go's buildTargets."""
    stride = STRIDES[lvl]
    W = raw.shape[3]
    H = raw.shape[2]
    out = []
    for b, objs in enumerate(batch):
        for o in objs:
            gx, gy = o["x"] * W, o["y"] * H
            gw, gh = o["w"] * W, o["h"] * H
            for a in range(3):
                aw, ah = ANCHORS[lvl][a]
                rw, rh = gw / aw, gh / ah
                r = max(rw, 1 / rw, rh, 1 / rh)
                if r >= ANCHOR_T:
                    continue
                fx, fy = gx % 1, gy % 1
                gxi, gyi = W - gx, H - gy
                cands = [(0, 0)]
                if fx < 0.5 and gx > 1:
                    cands.append((-0.5, 0))
                if fy < 0.5 and gy > 1:
                    cands.append((0, -0.5))
                if gxi % 1 < 0.5 and gxi > 1:
                    cands.append((0.5, 0))
                if gyi % 1 < 0.5 and gyi > 1:
                    cands.append((0, 0.5))
                for dx, dy in cands:
                    gijx, gijy = int(gx - dx), int(gy - dy)
                    out.append(dict(
                        b=b, a=a, gi=min(max(gijx, 0), W - 1), gj=min(max(gijy, 0), H - 1),
                        cls=o["cls"], cx=gx - dx - gijx, cy=gy - dy - gijy,
                        tw=gw, th=gh, aw=aw, ah=ah))
    return out


def head_terms(raw, batch, lvl):
    """ComputeLoss for one level; returns (scaled lbox, lobj, lcls, total)."""
    mask = list(range(3))
    _ = mask
    stride = STRIDES[lvl]
    B, C_, H, W = raw.shape
    chs = NC + 5
    nA = 3
    hw = H * W
    asg = build_targets(raw, batch, lvl)
    n = len(asg)

    def flat_idx(k, c):
        t = asg[k]
        return ((t["b"] * nA + t["a"]) * chs + c) * hw + t["gj"] * W + t["gi"]

    flat = raw.view(-1)
    tobj = torch.zeros(B, nA, H, W)
    box_sum = cls_sum = 0.0
    if n:
        pb = torch.stack([flat[torch.tensor([flat_idx(k, c) for k in range(n)])] for c in range(4)], 1)
        px = pb[:, 0:1].sigmoid() * 2 - 0.5
        py = pb[:, 1:2].sigmoid() * 2 - 0.5
        pw = (pb[:, 2:3].sigmoid() * 2) ** 2 * torch.tensor([t["aw"] for t in asg]).view(n, 1)
        ph = (pb[:, 3:4].sigmoid() * 2) ** 2 * torch.tensor([t["ah"] for t in asg]).view(n, 1)
        tx = torch.tensor([t["cx"] for t in asg]).view(n, 1)
        ty = torch.tensor([t["cy"] for t in asg]).view(n, 1)
        tw = torch.tensor([t["tw"] for t in asg]).view(n, 1)
        th = torch.tensor([t["th"] for t in asg]).view(n, 1)
        # yolov7 bbox_iou xywh=False, CIoU=True: eps lands on h only, the
        # atan ratio denominators get another eps, alpha under no_grad
        h1 = ph + 1e-7
        h2 = th + 1e-7
        inter = (torch.min(px + pw / 2, tx + tw / 2) - torch.max(px - pw / 2, tx - tw / 2)).clamp(0) * \
                (torch.min(py + ph / 2, ty + th / 2) - torch.max(py - ph / 2, ty - th / 2)).clamp(0)
        iou = inter / (pw * h1 + tw * h2 - inter + 1e-7)
        cw = torch.max(px + pw / 2, tx + tw / 2) - torch.min(px - pw / 2, tx - tw / 2)
        ch = torch.max(py + ph / 2, ty + th / 2) - torch.min(py - ph / 2, ty - th / 2)
        c2 = cw ** 2 + ch ** 2 + 1e-7
        rho2 = (px - tx) ** 2 + (py - ty) ** 2
        v = (torch.atan(tw / (h2 + 1e-7)) - torch.atan(pw / (h1 + 1e-7))) ** 2 * 4 / math.pi ** 2
        with torch.no_grad():
            alpha = v / (v - iou + (1 + 1e-7))
        ciou = iou - rho2 / c2 - v * alpha
        lbox = (1 - ciou).mean()
        box_sum = float(lbox)
        for k, t in enumerate(asg):
            tobj[t["b"], t["a"], t["gj"], t["gi"]] = max(iou.view(-1)[k].item(), 0)
        pc = torch.stack([flat[torch.tensor([flat_idx(k, 5 + c) for k in range(n)])] for c in range(NC)], 1)
        tcls = torch.zeros(n, NC)
        for k, t in enumerate(asg):
            tcls[k, t["cls"]] = 1
        lcls = F_binary_cross_entropy_with_logits(pc, tcls)
        cls_sum = float(lcls)
    else:
        lbox = torch.tensor(0.0)
        lcls = torch.tensor(0.0)
    obj_logits = torch.cat([raw[:, a * chs + 4].reshape(B, H, W) for a in range(nA)], 1)
    lobj = F_binary_cross_entropy_with_logits(obj_logits.reshape(-1), tobj.view(-1)) * BALANCE[lvl]
    obj_sum = float(lobj)
    total = (lbox * BOX + lcls * CLS + lobj * OBJ) * B  # torch: loss * bs
    return box_sum * BOX, obj_sum, cls_sum * CLS, total


def F_binary_cross_entropy_with_logits(input, target):
    return torch.nn.functional.binary_cross_entropy_with_logits(input, target)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-heads", required=True)
    args = ap.parse_args()

    hd0 = load_file(args.heads)
    heads = [hd0["h0"], hd0["h1"], hd0["h2"]]
    torch.manual_seed(0)
    x = torch.randn(2, 3, 640, 640)
    save_file({"gate_input": x.contiguous()}, out / "yolov7_train_gate.safetensors")
    import numpy as np
    batch = [
        [dict(cls=5, x=0.35, y=0.35, w=0.25, h=0.25),
         dict(cls=0, x=0.72, y=0.62, w=0.3, h=0.3)],
        [dict(cls=0, x=0.45, y=0.5, w=0.3, h=0.35)],
    ]
    # the Go gate carries targets as fp32 — quantize here too, or the
    # build_targets cell boundaries (0.35×40 == 14.000…4 in fp64) diverge
    batch = [[{k: (float(np.float32(v)) if isinstance(v, float) else v)
               for k, v in o.items()} for o in objs] for objs in batch]

    # fp32 mixed-dtype backward through this graph is lossy (its own
    # finite difference disagrees with the saved autograd), so run the
    # reference in float64 and store fp32 copies for the gate
    hd = [heads[i].detach().double().clone().requires_grad_(True) for i in range(3)]
    box = obj = cls = 0.0
    tot = 0
    for lvl in range(3):
        lb, lo, lc, t = head_terms(hd[lvl], batch, lvl)
        box += lb; obj += lo; cls += lc
        tot = tot + t
    tot.backward()
    save_file({f"head_grad{i}": hd[i].grad.float().contiguous() for i in range(3)},
              out / "yolov7_head_grads.safetensors")
    import json
    items = [{"box_loss": box, "obj_loss": obj, "cls_loss": cls}]
    json.dump({"steps": items}, open(out / "yolov7_train_golden.json", "w"), indent=1)
    print(f"pinned-head items: ({box}, {obj}, {cls}) total={float(tot):.4f}")


if __name__ == "__main__":
    main()
