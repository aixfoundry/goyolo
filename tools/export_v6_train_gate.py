#!/usr/bin/env python3
"""Export the YOLOv6 training-parity gate reference (pinned heads).

As for v4/v7, the fp32 640-input forward is chaotic, so the reference
loss/backward is computed in float64 on the Go side's own detached head
outputs (V6_DUMP=1 in the gate test writes go_v6_heads.safetensors with the
raw class logits and the raw reg_preds_dist logits). Transcribes ComputeLoss
(models/losses/loss.py, constructor defaults: use_dfl, reg_max 16, warmup 0
→ formal TAL assigner, iou_type 'giou') exactly as train/loss_v6.go does:
TAL topk 13 α1 β6 with plain one-hot target scores, VarifocalLoss on the
sigmoid probabilities, GIoU box loss, two-bin DFL cross entropy, each
divided by target_scores_sum when it exceeds 1, weights 2.5/0.5/1.0.

Usage: python3 tools/export_v6_train_gate.py -heads go_v6_heads.safetensors
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

out = Path(__file__).resolve().parent.parent / "testdata"

STRIDES = [8, 16, 32]
NC = 80
REG_MAX = 16
TOPK = 13
IMGW = IMGH = 640


def preprocess(batch):
    """padded pixel xyxy per image — mirrors loss.py preprocess."""
    nmax = max(max(len(o) for o in batch), 1)
    boxes, clss, valid = [], [], []
    for objs in batch:
        b = [[-1.0, 0.0, 0.0, 0.0] for _ in range(nmax)]
        c = [NC] * nmax
        v = [False] * nmax
        for j, o in enumerate(objs):
            w, h = o["w"] * IMGW, o["h"] * IMGH
            cx, cy = o["x"] * IMGW, o["y"] * IMGH
            b[j] = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
            c[j] = o["cls"]
            v[j] = True
        boxes.append(b)
        clss.append(c)
        valid.append(v)
    return boxes, clss, valid


def anchors(bs):
    pts, spd = [], []
    for lvl in range(3):
        s = STRIDES[lvl]
        w = h = 640 // s
        for j in range(h):
            for i in range(w):
                pts.append(((i + 0.5) * s, (j + 0.5) * s))
                spd.append(s)
    return torch.tensor(pts, dtype=torch.float64), torch.tensor(spd, dtype=torch.float64)


def assign(pd_scores, pd_boxes, pts, spd, batch):
    """TAL (tal_assigner.py) as plain loops — mirrors runAssignV6."""
    B, A, nc = pd_scores.shape
    gts, gcls, gok = preprocess(batch)
    nmax = len(gts[0])
    fg = []  # (b, a, g)
    for i in range(B):
        align = torch.full((nmax, A), -1.0, dtype=torch.float64)
        ovs = torch.zeros((nmax, A), dtype=torch.float64)
        ing = torch.zeros((nmax, A), dtype=torch.bool)
        istop = torch.zeros((nmax, A), dtype=torch.bool)
        for g in range(nmax):
            if not gok[i][g]:
                continue
            gb = gts[i][g]
            garea = (gb[2] - gb[0]) * (gb[3] - gb[1])
            gc = gcls[i][g]
            for a in range(A):
                pb = pd_boxes[i, a]
                iw = min(float(pb[2]), gb[2]) - max(float(pb[0]), gb[0])
                ih = min(float(pb[3]), gb[3]) - max(float(pb[1]), gb[1])
                iw = max(iw, 0.0)
                ih = max(ih, 0.0)
                inter = iw * ih
                iou = inter / (garea + float((pb[2] - pb[0]) * (pb[3] - pb[1])) - inter + 1e-9)
                ovs[g, a] = iou
                align[g, a] = float(pd_scores[i, a, gc]) * iou**6
                ax, ay = float(pts[a, 0]), float(pts[a, 1])
                d = min(ax - gb[0], gb[2] - ax, ay - gb[1], gb[3] - ay)
                ing[g, a] = d > 1e-9
            k = min(TOPK, A)
            idx = torch.topk(align[g], k, largest=True).indices
            istop[g, idx] = True
        best = {}
        for g in range(nmax):
            if not gok[i][g]:
                continue
            for a in range(A):
                if istop[g, a] and ing[g, a]:
                    if a not in best or ovs[g, a] > ovs[best[a], a]:
                        best[a] = g
        for a, g in best.items():
            fg.append((i, a, g))
    return fg, gts, gcls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-heads", default=None,
                    help="go_v6_heads dump; omitted → write the gate input only")
    args = ap.parse_args()

    torch.manual_seed(0)
    x = torch.randn(2, 3, 640, 640)
    save_file({"gate_input": x.contiguous()}, out / "yolov6n_train_gate.safetensors")
    if args.heads is None:
        print("gate input written")
        return

    hd = load_file(args.heads)
    cls_logits = hd["cls"].double().clone().requires_grad_(True)
    dist = hd["dist"].double().clone().requires_grad_(True)

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    batch = [
        [dict(cls=5, x=0.35, y=0.35, w=0.25, h=0.25),
         dict(cls=0, x=0.72, y=0.62, w=0.3, h=0.3)],
        [dict(cls=0, x=0.45, y=0.5, w=0.3, h=0.35)],
    ]
    batch = [[{k: (float(np.float32(v)) if isinstance(v, float) else v)
               for k, v in o.items()} for o in objs] for objs in batch]

    B, A, _ = cls_logits.shape
    pts, spd = anchors(B)
    ptsG = (pts / spd[:, None]).reshape(1, A, 2).expand(B, A, 2).contiguous()

    # decode (bbox_decode): softmax over bins × proj → ltrb → xyxy grid
    proj = torch.arange(REG_MAX + 1, dtype=torch.float64)
    ltrb = torch.softmax(dist.reshape(B * A, 4, REG_MAX + 1), dim=2).matmul(proj).reshape(B, A, 4)
    lt, rb = ltrb.split(2, dim=2)
    pred_boxes = torch.cat([ptsG - lt, ptsG + rb], dim=2)

    # assignment on detached pixel-space predictions (torch: ×stride_tensor)
    with torch.no_grad():
        pd_boxes = pred_boxes.detach() * spd.reshape(1, A, 1)
        pd_scores = torch.sigmoid(cls_logits.detach())
        fg, gts, gcls = assign(pd_scores, pd_boxes, pts, spd, batch)
    P = len(fg)
    print(f"fg anchors: {P}")

    target_scores = torch.zeros(B, A, NC, dtype=torch.float64)
    tb_grid = torch.zeros(B, A, 4, dtype=torch.float64)
    for (i, a, g) in fg:
        target_scores[i, a, gcls[i][g]] = 1.0
        tb_grid[i, a] = torch.tensor(gts[i][g], dtype=torch.float64) / spd[a]

    # VarifocalLoss
    probs = torch.sigmoid(cls_logits)
    labels = torch.full((B, A), NC, dtype=torch.long)
    for (i, a, g) in fg:
        labels[i, a] = gcls[i][g]
    one_hot = torch.nn.functional.one_hot(labels, NC + 1)[..., :-1].double()
    weight = 0.75 * probs**2 * (1 - one_hot) + target_scores * one_hot
    loss_cls = (torch.nn.functional.binary_cross_entropy(probs, target_scores, reduction="none") * weight).sum()
    ts = float(target_scores.sum())
    if ts > 1:
        loss_cls = loss_cls / ts

    if P > 0:
        rows = [i * A + a for (i, a, _) in fg]
        idx = torch.tensor(rows, dtype=torch.long)
        pb_pos = pred_boxes.reshape(B * A, 4)[idx]
        tb_pos = tb_grid.reshape(B * A, 4)[idx]
        w_pos = target_scores.sum(-1).reshape(B * A)[idx].reshape(P, 1)
        # GIoU (figure_iou.py xyxy, eps 1e-10)
        b1x1, b1y1, b1x2, b1y2 = pb_pos.split(1, dim=1)
        b2x1, b2y1, b2x2, b2y2 = tb_pos.split(1, dim=1)
        w1 = b1x2 - b1x1
        h1 = b1y2 - b1y1 + 1e-10
        w2 = b2x2 - b2x1
        h2 = b2y2 - b2y1 + 1e-10
        inter = (torch.min(b1x2, b2x2) - torch.max(b1x1, b2x1)).clamp(0) * \
                (torch.min(b1y2, b2y2) - torch.max(b1y1, b2y1)).clamp(0)
        union = w1 * h1 + w2 * h2 - inter + 1e-10
        iou = inter / union
        cw = torch.max(b1x2, b2x2) - torch.min(b1x1, b2x1)
        ch = torch.max(b1y2, b2y2) - torch.min(b1y1, b2y1)
        c_area = cw * ch + 1e-10
        giou = iou - (c_area - union) / c_area
        loss_iou = ((1.0 - giou) * w_pos).sum()
        if ts > 1:
            loss_iou = loss_iou / ts
        # DFL: bbox2dist(anchor_points_s, target_grid, reg_max) then two-bin CE
        pg = ptsG.reshape(B * A, 2)[idx]
        ltRb = torch.cat([pg - tb_pos[:, :2], tb_pos[:, 2:] - pg], dim=1).clamp(0, REG_MAX - 0.01)
        tl = ltRb.long()
        tr = tl + 1
        wl = tr.double() - ltRb
        wr = 1 - wl
        logp = torch.log_softmax(dist.reshape(B * A, 4, REG_MAX + 1)[idx].reshape(P * 4, REG_MAX + 1), dim=1)
        gl = logp.gather(1, tl.reshape(P * 4, 1)).reshape(P, 4)
        gr = logp.gather(1, tr.reshape(P * 4, 1)).reshape(P, 4)
        loss_dfl = (-(gl * wl + gr * wr).mean(-1, keepdim=True) * w_pos).sum()
        if ts > 1:
            loss_dfl = loss_dfl / ts
    else:
        loss_iou = dist.sum() * 0
        loss_dfl = dist.sum() * 0

    total = loss_iou * 2.5 + loss_dfl * 0.5 + loss_cls * 1.0
    total.backward()
    save_file({"cls_grad": cls_logits.grad.float().contiguous(),
               "dist_grad": dist.grad.float().contiguous()},
              out / "yolov6n_head_grads.safetensors")
    items = [{"box_loss": float(loss_iou) * 2.5, "dfl_loss": float(loss_dfl) * 0.5,
              "cls_loss": float(loss_cls)}]
    json.dump({"steps": items}, open(out / "yolov6n_train_golden.json", "w"), indent=1)
    print(f"pinned-head items: {items} total={float(total):.4f}")


if __name__ == "__main__":
    main()
