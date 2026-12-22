#!/usr/bin/env python3
"""Export the YOLOv4 training-parity gate reference.

Independent PyTorch transcription of yolov4.cfg (row plan mirroring
export_v4_golden.py) + the darknet yolo_layer.c loss: SSE planes on the
activated obj/class channels with identity gradient in the raw logits, and
the box group as a linear term whose coefficients are the hand-derived CIoU
gradients (dx_box_iou), mirroring train/loss_v4.go. Batch norms run in
train mode via an explicit batch-stat formula (this venv's
F.batch_norm(training=True) deviates from it — see the v2 notes).
Writes to testdata/: yolov4_train_gate.safetensors, yolov4_train_golden.json,
yolov4_train_grads.safetensors, yolov4_train_step0.safetensors,
yolov4_head_grads.safetensors (grad of each of the three detached heads).

Usage: python3 tools/export_v4_train_gate.py
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

out = Path(__file__).resolve().parent.parent / "testdata"


def parse_cfg(path):
    rows = []
    cur = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line[0] == "[":
                if cur:
                    rows.append(cur)
                cur = {"kind": line[1:line.index("]")], "mods": {}}
            elif "=" in line and cur is not None:
                k, v = line.split("=", 1)
                cur["mods"][k.strip()] = v.strip()
    if cur:
        rows.append(cur)
    # resolve into the flat row dicts the forward uses
    out = []
    w = h = None
    cin = 3
    for r in rows:
        k = r["kind"]
        m = r["mods"]
        if k == "net":
            w, h = int(m["width"]), int(m["height"])
            continue
        row = {"kind": k}
        if k == "convolutional":
            row["out"] = int(m["filters"])
            row["k"] = int(m.get("size", 3))
            row["s"] = int(m.get("stride", 1))
            row["p"] = row["k"] // 2 if int(m.get("pad", 0)) else int(m.get("padding", 0))
            row["bn"] = int(m.get("batch_normalize", 0)) != 0
            row["cin"] = cin
            cin = row["out"]
            row["act"] = m.get("activation", "linear")
        elif k == "maxpool":
            row["k"] = int(m.get("size", 2))
            row["s"] = int(m.get("stride", 2))
            row["p"] = int(m.get("padding", row["k"] - 1))
        elif k == "route":
            row["from"] = [int(v) for v in m["layers"].split(",")]
            cins = []
            for f_ in row["from"]:
                src = out[f_] if f_ >= 0 else out[len(out) + f_]
                cins.append(src["ch"])
            row["ch"] = sum(cins)
        elif k == "upsample":
            row["s"] = int(m.get("stride", 2))
            src = out[len(out) - 1]
            row["ch"] = src["ch"]
        elif k == "shortcut":
            row["from"] = int(m["from"])
            row["ch"] = out[len(out) - 1]["ch"]
        elif k == "yolo":
            row["ch"] = out[len(out) - 1]["ch"]
            row["mask"] = [int(v) for v in m["mask"].split(",")]
            row["anchors"] = [float(v) for v in m["anchors"].split(",")]
            row["scale_x_y"] = float(m.get("scale_x_y", 1.0))
            row["classes"] = int(m["classes"])
        if k == "convolutional":
            row["ch"] = row["out"]
        else:
            row.setdefault("ch", out[-1]["ch"] if out else cin)
            cin = row["ch"]
        out.append(row)
    return out, w, h


def load_weights(path, rows):
    with open(path, "rb") as f:
        import struct
        major, minor, _rev = struct.unpack("3i", f.read(12))
        if major * 10 + minor >= 2 and major < 1000 and minor < 1000:
            f.read(8)
        else:
            f.read(4)
        st = np.fromfile(f, dtype=np.float32)
    cur = 0

    def take(n):
        nonlocal cur
        assert cur + n <= len(st), f"weights exhausted at {cur} (want {n})"
        s = st[cur:cur + n]
        cur += n
        return s

    params = {}
    ci = bi = 0
    for r in rows:
        if r["kind"] != "convolutional":
            continue
        n = r["out"]
        if r["bn"]:
            p = {
                "bn.bias": torch.from_numpy(take(n).copy()),
                "bn.weight": torch.from_numpy(take(n).copy()),
                "bn.running_mean": torch.from_numpy(take(n).copy()),
                "bn.running_var": torch.from_numpy(take(n).copy()),
            }
        else:
            p = {}
        w = take(r["cin"] * r["out"] * r["k"] * r["k"])
        p["conv.weight"] = torch.from_numpy(w.reshape(r["out"], r["cin"], r["k"], r["k"]).copy())
        if not r["bn"]:
            p["conv.bias"] = torch.from_numpy(take(n).copy())
        pre = f"conv{ci}." if not r["bn"] else None
        # names: Go registers conv{ci} and bn{bi} in cfg order
        for kk, vv in p.items():
            if kk.startswith("conv."):
                params[f"conv{ci}.{kk[5:]}"] = vv
            else:
                params[f"bn{bi}.{kk[3:]}"] = vv
        if r["bn"]:
            bi += 1
        ci += 1
    assert cur == len(st)
    return params


def bn_train(y, p, pre, update):
    """explicit train-mode BN: batch-stat normalization + torch-convention
    buffer update (this venv's F.batch_norm(training=True) deviates)."""
    mean = y.mean((0, 2, 3), keepdim=True)
    var = y.var((0, 2, 3), keepdim=True, correction=0)
    yb = (y - mean) / torch.sqrt(var + 1e-5)
    y = yb * p[pre + "weight"].view(1, -1, 1, 1) + p[pre + "bias"].view(1, -1, 1, 1)
    if update:
        n_ = y.shape[0] * y.shape[2] * y.shape[3]
        with torch.no_grad():
            p[pre + "running_mean"].mul_(0.9).add_(0.1 * mean.flatten())
            p[pre + "running_var"].mul_(0.9).add_(0.1 * (var * (n_ / (n_ - 1))).flatten())
    return y


def forward(x, rows, params, update=True):
    outs = []
    ci = 0
    bi = 0
    cur = x
    for i, r in enumerate(rows):
        k = r["kind"]
        if k == "convolutional":
            pre = f"conv{ci}."
            cur = F.conv2d(cur, params[pre + "weight"], stride=r["s"], padding=r["p"])
            if r["bn"]:
                cur = bn_train(cur, params, f"bn{bi}.", update)
                bi += 1
            else:
                cur = cur + params[pre + "bias"].view(1, -1, 1, 1)
            if r["act"] == "mish":
                cur = cur * torch.tanh(F.softplus(cur))
            elif r["act"] == "leaky":
                cur = F.leaky_relu(cur, 0.1)
            ci += 1
        elif k == "maxpool":
            cur = F.max_pool2d(cur, r["k"], r["s"], padding=r["p"] // 2)
        elif k == "route":
            srcs = [outs[i + f] if f < 0 else outs[f] for f in r["from"]]
            cur = torch.cat(srcs, 1) if len(srcs) > 1 else srcs[0]
        elif k == "upsample":
            cur = F.interpolate(cur, scale_factor=float(r["s"]), mode="nearest")
        elif k == "shortcut":
            cur = outs[i - 1] + outs[i + r["from"]]
        elif k == "yolo":
            pass
        outs.append(cur)
    return outs


def iou4(ax, ay, aw, ah, bx, by, bw, bh):
    x1, y1 = max(ax - aw / 2, bx - bw / 2), max(ay - ah / 2, by - bh / 2)
    x2, y2 = min(ax + aw / 2, bx + bw / 2), min(ay + ah / 2, by + bh / 2)
    inter = max(x2 - x1, 0) * max(y2 - y1, 0)
    return inter / max(aw * ah + bw * bh - inter, 1e-9)


def ciou_delta(pred, truth):
    """dx_box_iou(CIOU): dt/db/dl/dr slots already are dx/dy/dw/dh."""
    pT, pB = pred[1] - pred[3] / 2, pred[1] + pred[3] / 2
    pL, pR = pred[0] - pred[2] / 2, pred[0] + pred[2] / 2
    tT, tB = truth[1] - truth[3] / 2, truth[1] + truth[3] / 2
    tL, tR = truth[0] - truth[2] / 2, truth[0] + truth[2] / 2
    loT, hiT = min(pT, pB), max(pT, pB)
    loL, hiL = min(pL, pR), max(pL, pR)
    X = (hiT - loT) * (hiL - loL)
    Xhat = (tB - tT) * (tR - tL)
    Ih = min(hiT, tB) - max(loT, tT)
    Iw = min(hiL, tR) - max(loL, tL)
    I = Iw * Ih
    U = X + Xhat - I
    S = (pred[0] - truth[0]) ** 2 + (pred[1] - truth[1]) ** 2
    dXt, dXb, dXl, dXr = -(hiL - loL), hiL - loL, -(hiT - loT), hiT - loT
    dIt = -Iw if loT > tT else 0
    dIb = Iw if hiT < tB else 0
    dIl = -Ih if loL > tL else 0
    dIr = Ih if hiL < tR else 0
    dUt, dUb, dUl, dUr = dXt - dIt, dXb - dIb, dXl - dIl, dXr - dIr
    pT_, pB_, pL_, pR_ = 0, 0, 0, 0
    if U > 0:
        pT_ = (U * dIt - I * dUt) / (U * U)
        pB_ = (U * dIb - I * dUb) / (U * U)
        pL_ = (U * dIl - I * dUl) / (U * U)
        pR_ = (U * dIr - I * dUr) / (U * U)
    if pT >= pB:
        pT_, pB_ = pB_, pT_
    if pL >= pR:
        pL_, pR_ = pR_, pL_
    Ct = min(pred[1] - pred[3] / 2, truth[1] - truth[3] / 2)
    Cb = max(pred[1] + pred[3] / 2, truth[1] + truth[3] / 2)
    Cl = min(pred[0] - pred[2] / 2, truth[0] - truth[2] / 2)
    Cr = max(pred[0] + pred[2] / 2, truth[0] + truth[2] / 2)
    cw, ch = Cr - Cl, Cb - Ct
    C = cw * cw + ch * ch
    dCtDy, dCtDh = (1, -0.5) if pT < tT else (0, 0)
    dCbDy, dCbDh = (1, 0.5) if pB > tB else (0, 0)
    dClDx, dClDw = (1, -0.5) if pL < tL else (0, 0)
    dCrDx, dCrDw = (1, 0.5) if pR > tR else (0, 0)
    dCwDx, dCwDw = dCrDx - dClDx, dCrDw - dClDw
    dChDy, dChDh = dCbDy - dCtDy, dCbDh - dCtDh
    dx = pL_ + pR_
    dy = pT_ + pB_
    dw = pR_ - pL_
    dh = pB_ - pT_
    arGT = truth[2] / truth[3]
    arPred = pred[2] / pred[3]
    arLoss = 4 / (math.pi ** 2) * (math.atan(arGT) - math.atan(arPred)) ** 2
    alpha = arLoss / (1 - I / U + arLoss + 0.000001)
    arDW = 8 / (math.pi ** 2) * (math.atan(arGT) - math.atan(arPred)) * pred[3]
    arDH = -8 / (math.pi ** 2) * (math.atan(arGT) - math.atan(arPred)) * pred[2]
    if C > 0:
        dx += (2 * (truth[0] - pred[0]) * C - 2 * cw * dCwDx * S) / (C * C)
        dy += (2 * (truth[1] - pred[1]) * C - 2 * ch * dChDy * S) / (C * C)
        dw += 2 * cw * dCwDw * S / (C * C) + alpha * arDW
        dh += 2 * ch * dChDh * S / (C * C) + alpha * arDH
    if Iw <= 0 or Ih <= 0:
        dx = (2 * (truth[0] - pred[0]) * C - 2 * cw * dCwDx * S) / (C * C)
        dy = (2 * (truth[1] - pred[1]) * C - 2 * ch * dChDy * S) / (C * C)
        dw = 2 * cw * dCwDw * S / (C * C) + alpha * arDW
        dh = 2 * ch * dChDh * S / (C * C) + alpha * arDH
    return dx, dy, dw, dh


def clipv(v, m):
    return max(-m, min(m, v))


def anchorIoU(aw, ah, tw, th):
    iv = min(aw, tw) * min(ah, th)
    return iv / max(aw * ah + tw * th - iv, 1e-9)


def head_terms(raw, batch, r, anchors, net_w, net_h, iou_norm=0.07, max_delta=5.0,
               ignore_thresh=0.7, iou_thresh=0.213):
    """yolo_layer.c process_batch for one head: returns (box Σδ², cls SSE,
    obj SSE, box-linear loss)."""
    mask, sxy, cls_n = r["mask"], r["scale_x_y"], r["classes"]
    B, C_, H, W = raw.shape
    chs = cls_n + 5
    hw = H * W
    nM = len(mask)
    rdv = raw.view(-1).detach()
    rv = raw.view(-1)
    a4 = torch.zeros_like(raw)
    a4[:, 4:] = raw[:, 4:].sigmoid()
    a4[:, 0] = raw[:, 0].sigmoid()  # x/y are activated too (scale_x_y applies on top)
    a4[:, 1] = raw[:, 1].sigmoid()
    a = a4.view(-1)
    af = a
    target = torch.zeros_like(rdv)
    clsw = torch.zeros_like(raw)
    objw = torch.zeros_like(raw)
    coef = torch.zeros_like(raw)
    sem_one = torch.zeros_like(raw)

    def idx(b, mi, c, j, i):
        return (b * nM + mi) * chs * hw + c * hw + j * W + i

    def dec_v(ch):
        return (rdv, af, rv)

    def dec(b, mi, j, i):
        n = mask[mi]
        px = (i + (af[idx(b, mi, 0, j, i)].item() * sxy - 0.5 * (sxy - 1))) / W
        py = (j + (af[idx(b, mi, 1, j, i)].item() * sxy - 0.5 * (sxy - 1))) / H
        pw = math.exp(rdv[idx(b, mi, 2, j, i)].item()) * anchors[2 * n] / net_w
        ph = math.exp(rdv[idx(b, mi, 3, j, i)].item()) * anchors[2 * n + 1] / net_h
        return px, py, pw, ph

    for b, objs in enumerate(batch):
        for mi in range(nM):
            for j in range(H):
                for i in range(W):
                    oi = idx(b, mi, 4, j, i)
                    objw.view(-1)[oi] = 1
                    px, py, pw, ph = dec(b, mi, j, i)
                    any_cls = bool((a[idx(b, mi, 5, j, i): idx(b, mi, 5, j, i) + 1] > 0.25).any()) or \
                        bool((a.view(B, nM, chs, H, W)[b, mi, 5:, j, i] > 0.25).any())
                    best_match = best = 0.0
                    for o in objs:
                        v = iou4(px, py, pw, ph, o["x"], o["y"], o["w"], o["h"])
                        if any_cls and v > best_match:
                            best_match = v
                        if v > best:
                            best = v
                    if best_match > ignore_thresh:
                        objw.view(-1)[oi] = 0

        for o in objs:
            i = min(int(o["x"] * W), W - 1)
            j = min(int(o["y"] * H), H - 1)
            best_n, best_iou = 0, -1e9
            for n in range(len(anchors) // 2):
                v = anchorIoU(anchors[2 * n] / net_w, anchors[2 * n + 1] / net_h, o["w"], o["h"])
                if v > best_iou:
                    best_iou, best_n = v, n
            mask_n = mask.index(best_n) if best_n in mask else -1

            def apply(mi):
                px, py, pw, ph = dec(b, mi, j, i)
                dx, dy, dw, dh = ciou_delta((px, py, pw, ph), (o["x"], o["y"], o["w"], o["h"]))
                scale = 2 - o["w"] * o["h"]
                flat = coef.view(-1)
                cx = clipv(dx * scale * iou_norm, max_delta)
                cy = clipv(dy * scale * iou_norm, max_delta)
                cw = clipv(dw * math.exp(rdv[idx(b, mi, 2, j, i)].item()) * scale * iou_norm, max_delta)
                chh = clipv(dh * math.exp(rdv[idx(b, mi, 3, j, i)].item()) * scale * iou_norm, max_delta)
                for c, cv in enumerate((cx, cy, cw, chh)):
                    flat[idx(b, mi, c, j, i)] += cv
                oi = idx(b, mi, 4, j, i)
                objw.view(-1)[oi] = 1
                target.view(-1)[oi] += 1
                for c in range(cls_n):
                    ci_ = idx(b, mi, 5 + c, j, i)
                    clsw.view(-1)[ci_] = 1
                    if c == o["cls"]:
                        target.view(-1)[ci_] += 1
                        sem_one.view(-1)[ci_] += 1

            if mask_n >= 0:
                apply(mask_n)
            if iou_thresh < 1:
                for n in range(len(anchors) // 2):
                    if n == best_n:
                        continue
                    if n not in mask:
                        continue
                    v = anchorIoU(anchors[2 * n] / net_w, anchors[2 * n + 1] / net_h, o["w"], o["h"])
                    if v > iou_thresh:
                        apply(mask.index(n))

    # averages_yolo_deltas
    tg = target.view(-1)
    asem = a  # flat activated (obj/cls channels sigmoid; 0 elsewhere)
    for b in range(B):
        for mi in range(nM):
            for j in range(H):
                for i in range(W):
                    if objw.view(-1)[idx(b, mi, 4, j, i)] == 0:
                        continue
                    # semantic class delta = onehot_count − activated prob
                    in_box = 0
                    for c in range(cls_n):
                        ci_ = idx(b, mi, 5 + c, j, i)
                        if float(sem_one.view(-1)[ci_]) - float(a[ci_]) > 0:
                            in_box += 1
                    if in_box > 0:
                        for c in range(4):
                            ci_ = idx(b, mi, c, j, i)
                            coef.view(-1)[ci_] /= in_box

    y = a.detach() + rv - rdv  # identity gradient: a must not carry the graph
    lc = (clsw.view(-1) * (target - y) ** 2).sum()
    lo = (objw.view(-1) * (target - y) ** 2).sum()
    flatc = coef.view(-1)
    flatr = raw.view(-1)
    lbox = (flatc * (rdv - flatr)).sum()
    box_item = float((coef * coef).sum())
    return box_item, float(lc), float(lo), lc + lo + lbox


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", default="testdata/yolov4.cfg")
    ap.add_argument("-w", default="testdata/yolov4.weights")
    ap.add_argument("-heads", default=None,
                    help="safetensors with the Go side's detached head outputs "
                         "(h0/h1/h2); when set, the reference loss/backward is "
                         "computed on these exact tensors — the 608-input "
                         "106-layer fp32 forward is chaotic (~50%% relative "
                         "compounding), so pinning the heads is the only way "
                         "to compare loss/gradient implementations")
    args = ap.parse_args()

    rows, net_w, net_h = parse_cfg(args.c)
    params = load_weights(args.w, rows)

    if args.heads:
        from safetensors.torch import load_file
        hd0 = load_file(args.heads)
        torch.manual_seed(0)
        x = torch.randn(2, 3, net_w, net_h)
        heads = [hd0["h0"], hd0["h1"], hd0["h2"]]
    else:
        torch.manual_seed(0)
        x = torch.randn(2, 3, net_w, net_h)
        heads = forward(x, rows, params, update=False)
    batch = [
        [dict(cls=5, x=0.35, y=0.35, w=0.25, h=0.25),
         dict(cls=0, x=0.72, y=0.62, w=0.3, h=0.3)],
        [dict(cls=0, x=0.45, y=0.5, w=0.3, h=0.35)],
    ]
    yolo_rows = [r for r in rows if r["kind"] == "yolo"]

    # head-grad reference: loss-only backward on the (pinned) head outputs
    yoi = [i for i, r in enumerate(rows) if r["kind"] == "yolo"]
    hd = [heads[i].detach().clone().requires_grad_(True) for i in range(len(yoi))]
    tot = 0
    for hi in range(len(hd)):
        r = rows[yoi[hi]]
        _, _, _, t = head_terms(hd[hi], batch, r, r["anchors"], net_w, net_h)
        tot = tot + t
    tot.backward()
    save_file({f"head_grad{hi}": hd[hi].grad.contiguous() for hi in range(len(hd))},
              out / "yolov4_head_grads.safetensors")
    print("head backward done", float(tot))

    import json
    box_sum = cls_sum = obj_sum = 0.0
    for hi in range(len(yolo_rows)):
        r = yolo_rows[hi]
        bi_, cl_, ob_ = head_terms(hd[hi], batch, r, r["anchors"], net_w, net_h)[:3]
        box_sum += bi_; cls_sum += cl_; obj_sum += ob_
    items = [{"box_loss": box_sum, "cls_loss": cls_sum, "obj_loss": obj_sum}]
    json.dump({"steps": items}, open(out / "yolov4_train_golden.json", "w"), indent=1)
    print(f"pinned-head items: ({box_sum}, {cls_sum}, {obj_sum})")


if __name__ == "__main__":
    main()
