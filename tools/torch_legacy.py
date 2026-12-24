#!/usr/bin/env python3
"""torch_legacy.py — YOLOv1/v2/v4 的 PyTorch 训练转写（bench_torch.py 用）。

结构/损失语义忠实于 goyolo 的 Go 转写（唯一权威参考）：
  v1: v1/v1.go + train/loss_v1.go（darknet 2016 detection_layer.c）
  v2: v2/v2.go + train/loss_v2.go（darknet region_layer.c）
  v4: v4/v4.go（动态解析 v4/yolov4.cfg）+ train/loss_v4.go（yolo_layer.c）
数值参考：tools/export_v{1,2,4}_train_gate.py（同构 PyTorch golden 导出）。
权重随机初始化（kaiming 默认）；训练单步基准只需结构/损失等价。
"""
import math
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

# v1: convTable + poolAfter + local 层（v1/v1.go）
V1_CONVS = [
    (64, 7, 2), (192, 3, 1),
    (128, 1, 1), (256, 3, 1), (256, 1, 1), (512, 3, 1),
    (256, 1, 1), (512, 3, 1), (256, 1, 1), (512, 3, 1), (256, 1, 1), (512, 3, 1), (256, 1, 1), (512, 3, 1),
    (512, 1, 1), (1024, 3, 1),
    (512, 1, 1), (1024, 3, 1), (512, 1, 1), (1024, 3, 1),
    (1024, 3, 1), (1024, 3, 2), (1024, 3, 1), (1024, 3, 1),
]
V1_POOL_AFTER = {0, 1, 5, 15}
V1_LOCAL_LOC, V1_LOCAL_C, V1_LOCAL_K, V1_LOCAL_IN = 49, 256, 3, 1024

# v2: convTable（row→(out,k,s,cin)，行号=darknet 图行，route/reorg 相对源依赖它）
V2_CONVS = {
    0: (32, 3, 1, 3), 2: (64, 3, 1, 32),
    4: (128, 3, 1, 64), 5: (64, 1, 1, 128), 6: (128, 3, 1, 64),
    8: (256, 3, 1, 128), 9: (128, 1, 1, 256), 10: (256, 3, 1, 128),
    12: (512, 3, 1, 256), 13: (256, 1, 1, 512), 14: (512, 3, 1, 256),
    15: (256, 1, 1, 512), 16: (512, 3, 1, 256),
    18: (1024, 3, 1, 512), 19: (512, 1, 1, 1024), 20: (1024, 3, 1, 512),
    21: (512, 1, 1, 1024), 22: (1024, 3, 1, 512), 23: (1024, 3, 1, 1024), 24: (1024, 3, 1, 1024),
    26: (64, 1, 1, 512), 29: (1024, 3, 1, 1280), 30: (125, 1, 1, 1024),
}
V2_ROWS, V2_POOL_ROWS = 31, {1, 3, 7, 11, 17}


class V1Net(nn.Module):
    """YOLOv1 backbone + [local] + fc → raw [B, S·S·(cls+nb·5)]（v1.go）。"""

    def __init__(self, num_boxes=3, classes=20):
        super().__init__()
        cin = 3
        convs, bns = [], []
        for out_c, k, s in V1_CONVS:
            convs.append(nn.Conv2d(cin, out_c, k, s, k // 2, bias=False))
            bns.append(nn.BatchNorm2d(out_c, eps=1e-5, momentum=0.1))
            cin = out_c
        self.convs = nn.ModuleList(convs)
        self.bns = nn.ModuleList(bns)
        loc, c, kk, cinl = V1_LOCAL_LOC, V1_LOCAL_C, V1_LOCAL_K, V1_LOCAL_IN
        self.local_w = nn.Parameter(torch.zeros(loc, kk * kk * cinl, c))
        self.local_b = nn.Parameter(torch.zeros(c, loc))
        self.fc = nn.Linear(loc * c, loc * (classes + num_boxes * 5), True)
        nn.init.normal_(self.local_w, std=0.01)
        nn.init.zeros_(self.local_b)
        self.num_boxes, self.classes = num_boxes, classes

    def forward(self, x):
        for i, cv in enumerate(self.convs):
            x = F.leaky_relu(self.bns[i](cv(x)), 0.1)
            if i in V1_POOL_AFTER:
                x = F.max_pool2d(x, 2, 2)
        loc, c, kk = V1_LOCAL_LOC, V1_LOCAL_C, V1_LOCAL_K
        # v1.go：pad1 → unfold → [B, k*k*c, loc]，batched matmul vs [loc, k, c]
        col = F.unfold(x, kk, padding=1)                      # [B, 9216, 49]
        local = torch.einsum("bkv,vkm->bmv", col, self.local_w)  # [B, C, loc]
        local = local + self.local_b.view(1, c, loc)
        return self.fc(F.leaky_relu(local.reshape(-1, c, 7, 7), 0.1).flatten(1))


class V1Loss:
    """detection_layer.c SSE（loss_v1.go）：segment 布局 classes|confs|coords，
    target/weight 平面同 Go Planes。"""

    def __init__(self, side=7, num_boxes=3, classes=20):
        self.side, self.nb, self.cls = side, num_boxes, classes
        self.coord, self.obj, self.noobj, self.cls_s = 5.0, 1.0, 0.5, 1.0

    def planes(self, raw, batches):
        s, nb, cls = self.side, self.nb, self.cls
        locs, per = s * s, s * s * (cls + nb * 5)
        b_n = len(batches)
        raw = raw.detach().view(-1)
        target = torch.zeros_like(raw)
        boxw = torch.zeros_like(raw)
        clsw = torch.zeros_like(raw)
        objw = torch.zeros_like(raw)
        for b in range(b_n):
            objw[b * per + locs * cls: b * per + locs * (cls + nb)] = self.noobj
        for b, objs in enumerate(batches):
            base = b * per
            for o in objs:
                col_, row_ = min(int(o[2] * s), s - 1), min(int(o[3] * s), s - 1)
                loc = row_ * s + col_
                clsw[base + loc * cls: base + (loc + 1) * cls] = self.cls_s
                target[base + loc * cls + int(o[1])] = 1.0
                best, best_score = 0, -1e9
                for j in range(nb):
                    bi = base + locs * (cls + nb) + (loc * nb + j) * 4
                    px = (raw[bi].item() + col_) / s
                    py = (raw[bi + 1].item() + row_) / s
                    pw, ph = raw[bi + 2].item() ** 2, raw[bi + 3].item() ** 2
                    tx, ty, tw, th = float(o[2]), float(o[3]), float(o[4]), float(o[5])
                    x1, y1 = max(px - pw / 2, tx - tw / 2), max(py - ph / 2, ty - th / 2)
                    x2, y2 = min(px + pw / 2, tx + tw / 2), min(py + ph / 2, ty + th / 2)
                    inter = max(x2 - x1, 0) * max(y2 - y1, 0)
                    iou = inter / max(pw * ph + tw * th - inter, 1e-9)
                    score = iou if iou > 0 else -((px - tx) ** 2 + (py - ty) ** 2 + (pw - tw) ** 2 + (ph - th) ** 2)
                    if score > best_score:
                        best, best_score = j, score
                ci = base + locs * cls + loc * nb + best
                objw[ci] = self.obj
                target[ci] = 1.0
                bi = base + locs * (cls + nb) + (loc * nb + best) * 4
                boxw[bi: bi + 4] = self.coord
                target[bi + 0] = o[2] * s - col_
                target[bi + 1] = o[3] * s - row_
                target[bi + 2] = math.sqrt(float(o[4]))
                target[bi + 3] = math.sqrt(float(o[5]))
        return target, boxw, clsw, objw, per

    def __call__(self, raw, batches):
        target, boxw, clsw, objw, per = self.planes(raw, batches)
        raw2 = raw.view(-1, per)
        diff = raw2 - target.view_as(raw2)
        sq = diff * diff
        lb = (boxw.view_as(sq) * sq).sum()
        lc = (clsw.view_as(sq) * sq).sum()
        lo = (objw.view_as(sq) * sq).sum()
        return (float(lb), float(lc), float(lo)), lb + lc + lo


def v2_reorg(x):
    """darknet [reorg]（v2.go reorg_cpu 转写）：channel-interleave
    space-to-depth；输出 buffer 尾部零与 darknet calloc 一致。"""
    b, c, h, w = x.shape
    s_ = 2
    oc = c // (s_ * s_)
    xv = x.view(b, oc, h * s_, w * s_)
    out = torch.empty(b, c, h, w, device=x.device)
    jj = (torch.arange(h, device=x.device) * s_)
    ii = (torch.arange(w, device=x.device) * s_)
    for off in range(s_ * s_):
        out[:, off * oc: (off + 1) * oc] = xv[:, :, jj + off // s_][:, :, :, ii + off % s_]
    n = b * (h // s_) * (w // s_) * (c * s_ * s_)
    flat = torch.cat([out.reshape(b, -1), torch.zeros(b, n - b * c * h * w, device=out.device)], 1)
    return flat.reshape(b, c * s_ * s_, h // s_, w // s_)


class V2Net(nn.Module):
    """YOLOv2 row 图（v2.go）：pools/route/reorg 是独立行，行号精确。"""

    def __init__(self, classes=20, num_boxes=5):
        super().__init__()
        rows = sorted(V2_CONVS)
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.row_conv = {}
        self.row_bn = {}
        bi = 0
        for gi, r in enumerate(rows):
            out_c, k, s, cin = V2_CONVS[r]
            last = r == 30
            self.row_conv[r] = gi
            self.convs.append(nn.Conv2d(cin, out_c, k, s, k // 2, bias=last))
            if not last:
                self.row_bn[r] = bi
                self.bns.append(nn.BatchNorm2d(out_c, eps=1e-5, momentum=0.1))
                bi += 1
        self.classes, self.num_boxes = classes, num_boxes

    def forward(self, x):
        rows = [None] * V2_ROWS
        y = x
        for r in range(V2_ROWS):
            if r not in V2_CONVS:
                if r in V2_POOL_ROWS:
                    y = F.max_pool2d(y, 2, 2)
                elif r == 25:  # route(-9)
                    y = rows[16]
                elif r == 28:  # route(-1,-4)：reorg + 24 行 concat
                    y = torch.cat([rows[27], rows[24]], 1)
                rows[r] = y
                continue
            ci = self.row_conv[r]
            y = self.convs[ci](y)
            if r == 30:
                rows[r] = y
                continue
            y = F.leaky_relu(self.bns[self.row_bn[r]](y), 0.1)
            if r == 26:  # row 27 的 reorg 折进 26 行输出（与 v2.go 行为等价）
                y = v2_reorg(y)
            rows[r] = y
        return y


def v2_iou(ax, ay, aw, ah, bx, by, bw, bh):
    x1, y1 = max(ax - aw / 2, bx - bw / 2), max(ay - ah / 2, by - bh / 2)
    x2, y2 = min(ax + aw / 2, bx + bw / 2), min(ay + ah / 2, by + bh / 2)
    inter = max(x2 - x1, 0) * max(y2 - y1, 0)
    return inter / max(aw * ah + bw * bh - inter, 1e-9)


class V2Loss:
    """region_layer.c SSE（loss_v2.go）：激活值上评估、raw logits 恒等梯度
    （t' = t − a + raw），rescore=1 objectness，thresh 0.6 noobj 门控。"""

    def __init__(self, num_boxes=5, classes=20, gw=13, gh=13):
        self.nb, self.cls, self.gw, self.gh = num_boxes, classes, gw, gh
        self.coord, self.obj, self.noobj, self.cls_s, self.thresh = 1.0, 5.0, 1.0, 1.0, 0.6
        self.anch = [1.3221, 1.73145, 3.19275, 4.00944, 5.05587,
                     8.09892, 9.47112, 4.84053, 11.2364, 10.0071]

    def __call__(self, raw, batches):
        nb, cls, gw, gh = self.nb, self.cls, self.gw, self.gh
        nv, hw = cls + 5, gw * gh
        b_n = raw.shape[0]
        ad = raw.detach()
        a = torch.zeros_like(ad)
        for n in range(nb):  # sigmoid x/y/obj，per-anchor softmax classes
            a[:, n * nv + 0] = ad[:, n * nv + 0].sigmoid()
            a[:, n * nv + 1] = ad[:, n * nv + 1].sigmoid()
            a[:, n * nv + 4] = ad[:, n * nv + 4].sigmoid()
            a[:, n * nv + 5: (n + 1) * nv] = ad[:, n * nv + 5: (n + 1) * nv].softmax(1)
        target = raw.detach()  # t' = t − a + raw（t 初始 0）
        target = target - a
        boxw = torch.zeros_like(raw)
        clsw = torch.zeros_like(raw)
        objw = torch.zeros_like(raw)
        objw[:, [n * nv + 4 for n in range(nb)]] = self.noobj

        def dec(b, n, j, i):
            px = (i + a[b, n * nv + 0, j, i].item()) / gw
            py = (j + a[b, n * nv + 1, j, i].item()) / gh
            pw = math.exp(ad[b, n * nv + 2, j, i].item()) * self.anch[2 * n] / gw
            ph = math.exp(ad[b, n * nv + 3, j, i].item()) * self.anch[2 * n + 1] / gh
            return px, py, pw, ph

        for b, objs in enumerate(batches):
            for j in range(gh):
                for i in range(gw):
                    for n in range(nb):
                        px, py, pw, ph = dec(b, n, j, i)
                        best = max((v2_iou(px, py, pw, ph, float(o[2]), float(o[3]), float(o[4]), float(o[5]))
                                    for o in objs), default=0.0)
                        if best > self.thresh:
                            objw[b, n * nv + 4, j, i] = 0
            for o in objs:
                i = min(int(float(o[2]) * gw), gw - 1)
                j = min(int(float(o[3]) * gh), gh - 1)
                best_n, best_iou = 0, -1e9
                for n in range(nb):
                    pw, ph = self.anch[2 * n] / gw, self.anch[2 * n + 1] / gh
                    tw, th = float(o[4]), float(o[5])
                    iv = min(pw, tw) * min(ph, th)
                    v = iv / max(pw * ph + tw * th - iv, 1e-9)
                    if v > best_iou:
                        best_iou, best_n = v, n
                scale = self.coord * (2 - float(o[4]) * float(o[5]))
                for c in range(4):
                    boxw[b, best_n * nv + c, j, i] = scale
                target[b, best_n * nv + 0, j, i] += float(o[2]) * gw - i
                target[b, best_n * nv + 1, j, i] += float(o[3]) * gh - j
                target[b, best_n * nv + 2, j, i] += math.log(float(o[4]) * gw / self.anch[2 * best_n])
                target[b, best_n * nv + 3, j, i] += math.log(float(o[5]) * gh / self.anch[2 * best_n + 1])
                px, py, pw, ph = dec(b, best_n, j, i)
                objw[b, best_n * nv + 4, j, i] = self.obj
                target[b, best_n * nv + 4, j, i] += v2_iou(px, py, pw, ph, float(o[2]), float(o[3]), float(o[4]), float(o[5]))
                for c in range(cls):
                    clsw[b, best_n * nv + 5 + c, j, i] = self.cls_s
                    if c == int(o[1]):
                        target[b, best_n * nv + 5 + c, j, i] += 1.0
        per = nb * nv * hw
        # folded target（t'=t−a+raw）配 raw 直减（Go loss_v2.go：diff = raw2 − target）
        diff = raw.view(-1, per) - target.view(-1, per)
        sq = diff * diff
        lb = (boxw.view(-1, per) * sq).sum()
        lc = (clsw.view(-1, per) * sq).sum()
        lo = (objw.view(-1, per) * sq).sum()
        return (float(lb), float(lc), float(lo)), lb + lc + lo


class V4CfgParser:
    """yolov4.cfg → graph rows（v4.go parseCfg 转写：每节一行）。"""

    def __init__(self, path):
        rows = []
        cur = None
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if line[0] == "[":
                    if cur:
                        rows.append(cur)
                    cur = {"kind": line[1:line.index("]")], "m": {}}
                elif "=" in line and cur is not None:
                    k, v = line.split("=", 1)
                    cur["m"][k.strip()] = v.strip()
        if cur:
            rows.append(cur)
        self.rows = []
        self.net_w = self.net_h = 0
        cin = 3
        for r in rows:
            k, m = r["kind"], r["m"]
            if k == "net":
                self.net_w, self.net_h = int(m["width"]), int(m["height"])
                continue
            row = {"kind": k}
            if k == "convolutional":
                row["out"] = int(m["filters"])
                row["k"] = int(m.get("size", 3))
                row["s"] = int(m.get("stride", 1))
                row["p"] = row["k"] // 2 if int(m.get("pad", 0)) else int(m.get("padding", 0))
                row["bn"] = int(m.get("batch_normalize", 0)) != 0
                row["cin"] = cin
                row["act"] = m.get("activation", "linear")
            elif k == "maxpool":
                row["k"] = int(m.get("size", 2))
                row["s"] = int(m.get("stride", 1))
                row["p"] = int(m.get("padding", row["k"] - 1))
            elif k == "route":
                row["from"] = [int(v) for v in m["layers"].split(",")]
            elif k == "upsample":
                row["s"] = int(m.get("stride", 2))
            elif k == "shortcut":
                row["from"] = int(m["from"])
            elif k == "yolo":
                row["mask"] = [int(v) for v in m["mask"].split(",")]
                row["anchors"] = [float(v) for v in m["anchors"].split(",")]
                row["scale_x_y"] = float(m.get("scale_x_y", 1.0))
                row["classes"] = int(m["classes"])
            if k == "convolutional":
                row["ch"] = row["out"]
            else:
                prev = self.rows[-1]["ch"] if self.rows else 3
                if k == "route":
                    ch = 0
                    for f_ in row["from"]:
                        ch += self.rows[f_]["ch"] if f_ >= 0 else self.rows[len(self.rows) + f_]["ch"]
                    prev = ch
                row.setdefault("ch", prev)
            cin = row["ch"]  # 每行输出即下一 conv 的 cin（含 route/shortcut/reorg 路径）
            self.rows.append(row)


class V4Net(nn.Module):
    """YOLOv4（v4.go）：CSPDarknet53 + SPP + PANet，三 [yolo] 头 raw 输出。"""

    def __init__(self, cfg_path, classes=80):
        super().__init__()
        p = V4CfgParser(cfg_path)
        self.rows, self.net_w, self.net_h = p.rows, p.net_w, p.net_h
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        for r in self.rows:
            if r["kind"] != "convolutional":
                continue
            self.convs.append(nn.Conv2d(r["cin"], r["out"], r["k"], r["s"], r["p"], bias=not r["bn"]))
            if r["bn"]:
                self.bns.append(nn.BatchNorm2d(r["out"], eps=1e-5, momentum=0.1))
        self.classes = classes

    def forward(self, x):
        outs, yolo_outs = [], []
        ci = bi = 0
        cur = x
        for i, r in enumerate(self.rows):
            k = r["kind"]
            if k == "convolutional":
                cur = self.convs[ci](cur)
                if r["bn"]:
                    cur = self.bns[bi](cur)
                    bi += 1
                if r["act"] == "mish":
                    cur = F.mish(cur)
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
                cur = cur + outs[i + r["from"]]  # cur 已是 outs[i-1]
            elif k == "yolo":
                yolo_outs.append(cur)
                outs.append(cur)
                continue
            outs.append(cur)
        return yolo_outs if yolo_outs else cur


def v4_ciou_delta(pred, truth):
    """dx_box_iou(CIOU)（loss_v4.go ciouDelta）：darknet 手推 GDarknet
    jacobian，槽位即 dx/dy/dw/dh。"""
    px, py, pw, ph = pred
    tx, ty, tw, th = truth
    pT, pB = py - ph / 2, py + ph / 2
    pL, pR = px - pw / 2, px + pw / 2
    tT, tB = ty - th / 2, ty + th / 2
    tL, tR = tx - tw / 2, tx + tw / 2
    loT, hiT = min(pT, pB), max(pT, pB)
    loL, hiL = min(pL, pR), max(pL, pR)
    X = (hiT - loT) * (hiL - loL)
    Xhat = (tB - tT) * (tR - tL)
    Ih = min(hiT, tB) - max(loT, tT)
    Iw = min(hiL, tR) - max(loL, tL)
    I = Iw * Ih
    U = X + Xhat - I
    S = (px - tx) ** 2 + (py - ty) ** 2
    dIt = -Iw if loT > tT else 0
    dIb = Iw if hiT < tB else 0
    dIl = -Ih if loL > tL else 0
    dIr = Ih if hiL < tR else 0
    dUt, dUb, dUl, dUr = -(hiL - loL) - dIt, (hiL - loL) - dIb, -(hiT - loT) - dIl, (hiT - loT) - dIr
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
    Ct = min(pT, tT)
    Cb = max(pB, tB)
    Cl = min(pL, tL)
    Cr = max(pR, tR)
    cw, ch = Cr - Cl, Cb - Ct
    C = cw * cw + ch * ch
    # Go ciouDelta：dCwDx/dChDy 是 ±1 指示差，dCwDw/dChDh 是 0.5 和
    dCwDx = (1.0 if pR > tR else 0) - (1.0 if pL < tL else 0)
    dCwDw = (0.5 if pR > tR else 0) + (0.5 if pL < tL else 0)
    dChDy = (1.0 if pB > tB else 0) - (1.0 if pT < tT else 0)
    dChDh = (0.5 if pB > tB else 0) + (0.5 if pT < tT else 0)
    dx, dy, dw, dh = pL_ + pR_, pT_ + pB_, pR_ - pL_, pB_ - pT_
    arGT = tw / th
    arPred = pw / ph
    arLoss = 4 / (math.pi ** 2) * (math.atan(arGT) - math.atan(arPred)) ** 2
    alpha = arLoss / (1 - I / U + arLoss + 0.000001)
    arDW = 8 / (math.pi ** 2) * (math.atan(arGT) - math.atan(arPred)) * ph
    arDH = -8 / (math.pi ** 2) * (math.atan(arGT) - math.atan(arPred)) * pw
    if C > 0:
        dx += (2 * (tx - px) * C - 2 * cw * dCwDx * S) / (C * C)
        dy += (2 * (ty - py) * C - 2 * ch * dChDy * S) / (C * C)
        dw += 2 * cw * dCwDw * S / (C * C) + alpha * arDW
        dh += 2 * ch * dChDh * S / (C * C) + alpha * arDH
    if Iw <= 0 or Ih <= 0:
        dx = (2 * (tx - px) * C - 2 * cw * dCwDx * S) / (C * C)
        dy = (2 * (ty - py) * C - 2 * ch * dChDy * S) / (C * C)
        dw = 2 * cw * dCwDw * S / (C * C) + alpha * arDW
        dh = 2 * ch * dChDh * S / (C * C) + alpha * arDH
    return dx, dy, dw, dh


def _iou_xywh_vec(ax_, ay_, aw_, ah_, bx, by, bw, bh):
    """v2_iou 的广播版：预测为张量、truth 为标量，逐元素同分支语义。"""
    bx, by, bw, bh = map(float, (bx, by, bw, bh))
    x1 = torch.maximum(ax_ - aw_ / 2, torch.full_like(ax_, bx - bw / 2))
    y1 = torch.maximum(ay_ - ah_ / 2, torch.full_like(ay_, by - bh / 2))
    x2 = torch.minimum(ax_ + aw_ / 2, torch.full_like(ax_, bx + bw / 2))
    y2 = torch.minimum(ay_ + ah_ / 2, torch.full_like(ay_, by + bh / 2))
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    return inter / (aw_ * ah_ + bw * bh - inter).clamp(min=1e-9)


def _anchor_iou_vec(aw, ah, tw, th):
    """V4Loss._anchor_iou 的广播版（aw/ah 张量 [nA]，truth 标量）。"""
    tw, th = float(tw), float(th)
    iv = torch.minimum(aw, torch.full_like(aw, tw)) * torch.minimum(ah, torch.full_like(ah, th))
    return iv / (aw * ah + tw * th - iv).clamp(min=1e-9)


def v4_ciou_delta_vec(pred, truth):
    """v4_ciou_delta 的向量化：pred/truth [N,4]（xywh）。逐元素复刻标量版
    的分支语义（U>0、pred 角互换、C>0 附加项、Iw/Ih≤0 覆盖）；torch.where
    掩码下未选中支的 inf/nan 不外泄。分母守卫（U2/C2/upos）只在标量版会
    除零崩溃的不可达 lane 上偏离。"""
    px, py, pw, ph = pred.unbind(-1)
    tx, ty, tw, th = truth.unbind(-1)
    pT, pB = py - ph / 2, py + ph / 2
    pL, pR = px - pw / 2, px + pw / 2
    tT, tB = ty - th / 2, ty + th / 2
    tL, tR = tx - tw / 2, tx + tw / 2
    loT, hiT = torch.minimum(pT, pB), torch.maximum(pT, pB)
    loL, hiL = torch.minimum(pL, pR), torch.maximum(pL, pR)
    X = (hiT - loT) * (hiL - loL)
    Xhat = (tB - tT) * (tR - tL)
    Ih = torch.minimum(hiT, tB) - torch.maximum(loT, tT)
    Iw = torch.minimum(hiL, tR) - torch.maximum(loL, tL)
    I = Iw * Ih
    U = X + Xhat - I
    S = (px - tx) ** 2 + (py - ty) ** 2
    z = torch.zeros_like(U)
    dIt = torch.where(loT > tT, -Iw, z)
    dIb = torch.where(hiT < tB, Iw, z)
    dIl = torch.where(loL > tL, -Ih, z)
    dIr = torch.where(hiL < tR, Ih, z)
    dUt, dUb, dUl, dUr = (-(hiL - loL)) - dIt, (hiL - loL) - dIb, -(hiT - loT) - dIl, (hiT - loT) - dIr
    upos = U > 0
    U2 = torch.where(upos, U * U, torch.ones_like(U))
    pT_ = torch.where(upos, (U * dIt - I * dUt) / U2, z)
    pB_ = torch.where(upos, (U * dIb - I * dUb) / U2, z)
    pL_ = torch.where(upos, (U * dIl - I * dUl) / U2, z)
    pR_ = torch.where(upos, (U * dIr - I * dUr) / U2, z)
    swt = pT >= pB
    pT_, pB_ = torch.where(swt, pB_, pT_), torch.where(swt, pT_, pB_)
    swl = pL >= pR
    pL_, pR_ = torch.where(swl, pR_, pL_), torch.where(swl, pL_, pR_)
    Ct, Cb = torch.minimum(pT, tT), torch.maximum(pB, tB)
    Cl, Cr = torch.minimum(pL, tL), torch.maximum(pR, tR)
    cw_, ch_ = Cr - Cl, Cb - Ct
    C = cw_ * cw_ + ch_ * ch_
    o, ol = (pR > tR).to(U.dtype), (pL < tL).to(U.dtype)
    ob, ot = (pB > tB).to(U.dtype), (pT < tT).to(U.dtype)
    dCwDx, dCwDw = o - ol, 0.5 * (o + ol)
    dChDy, dChDh = ob - ot, 0.5 * (ob + ot)
    dx, dy, dw, dh = pL_ + pR_, pT_ + pB_, pR_ - pL_, pB_ - pT_
    dA = torch.atan(tw / th) - torch.atan(pw / ph)
    arLoss = 4 / (math.pi ** 2) * dA * dA
    alpha = arLoss / (1 - I / torch.where(upos, U, torch.ones_like(U)) + arLoss + 1e-6)
    arDW = 8 / (math.pi ** 2) * dA * ph
    arDH = -8 / (math.pi ** 2) * dA * pw
    cpos = C > 0
    C2 = torch.where(cpos, C * C, torch.ones_like(C))
    tcx = (2 * (tx - px) * C - 2 * cw_ * dCwDx * S) / C2
    tcy = (2 * (ty - py) * C - 2 * ch_ * dChDy * S) / C2
    tcw = 2 * cw_ * dCwDw * S / C2 + alpha * arDW
    tch = 2 * ch_ * dChDh * S / C2 + alpha * arDH
    dx, dy = dx + torch.where(cpos, tcx, z), dy + torch.where(cpos, tcy, z)
    dw, dh = dw + torch.where(cpos, tcw, z), dh + torch.where(cpos, tch, z)
    noov = (Iw <= 0) | (Ih <= 0)
    dx, dy = torch.where(noov, tcx, dx), torch.where(noov, tcy, dy)
    dw, dh = torch.where(noov, tcw, dw), torch.where(noov, tch, dh)
    return torch.stack([dx, dy, dw, dh], -1)


class V4Loss:
    """yolo_layer.c（loss_v4.go）：cls/obj SSE 平面（恒等梯度，folded
    target），box 组为线性项 L=Σ coef·(raw0−raw)，coef=clip(CIoU delta)；
    noobj 门控（any_cls>0.25 + best_match IoU>0.7）、iou_thresh 0.213 次锚、
    averages_yolo_deltas 除法均照 Go。cls 是 BCE 语义（sigmoid + SSE 平面）
    而非 focal，与 Go 一致。

    计算路径向量化（网格张量运算，无逐 cell 循环 / .item()）；旧逐 cell
    循环版保留在 _head_loop + _loss_loop_reference 供数值对拍。
    """

    def __init__(self, heads, net_w, net_h):
        self.heads = heads
        self.net_w, self.net_h = float(net_w), float(net_h)
        self.iou_norm, self.max_delta = 0.07, 5.0
        self.ignore, self.truth_t, self.iou_t = 0.7, 1.0, 0.213

    @staticmethod
    def _anchor_iou(aw, ah, tw, th):
        iv = min(aw, tw) * min(ah, th)
        return iv / max(aw * ah + tw * th - iv, 1e-9)

    def _head_loop(self, raw, batches, h):
        """旧逐 cell 循环版（darknet yolo_layer.c 字面转写）——仅作对拍参考，
        不进训练路径（cuda 上每 cell .item() 同步）。"""
        mask, sxy, cls_n = h["mask"], h["scale_x_y"], h["classes"]
        anchors = h["anchors"]
        chs = cls_n + 5
        b_n, _, hh, ww = raw.shape
        hw = hh * ww
        n_m = len(mask)
        per = n_m * chs * hw
        ad = raw.detach().view(-1)
        a4 = torch.zeros_like(raw)
        a4[:, 4:] = raw[:, 4:].sigmoid()
        a4[:, 0] = raw[:, 0].sigmoid()
        a4[:, 1] = raw[:, 1].sigmoid()
        a = a4.view(-1)
        target = torch.zeros_like(ad)
        clsw = torch.zeros_like(ad)
        objw = torch.zeros_like(ad)
        coef = torch.zeros_like(ad)
        sem_one = torch.zeros_like(ad)

        def idx(b, mi, c, j, i):
            return (b * n_m + mi) * chs * hw + c * hw + j * ww + i

        def dec(b, mi, j, i):
            n = mask[mi]
            px = (i + (a[idx(b, mi, 0, j, i)].item() * sxy - 0.5 * (sxy - 1))) / ww
            py = (j + (a[idx(b, mi, 1, j, i)].item() * sxy - 0.5 * (sxy - 1))) / hh
            pw = math.exp(ad[idx(b, mi, 2, j, i)].item()) * anchors[2 * n] / self.net_w
            ph = math.exp(ad[idx(b, mi, 3, j, i)].item()) * anchors[2 * n + 1] / self.net_h
            return px, py, pw, ph

        def apply(b, mi, j, i, o):
            px, py, pw, ph = dec(b, mi, j, i)
            dx, dy, dw, dh = v4_ciou_delta((px, py, pw, ph), (float(o[2]), float(o[3]), float(o[4]), float(o[5])))
            scale = 2 - float(o[4]) * float(o[5])
            cx = max(-self.max_delta, min(self.max_delta, dx * scale * self.iou_norm))
            cy = max(-self.max_delta, min(self.max_delta, dy * scale * self.iou_norm))
            cw = max(-self.max_delta, min(self.max_delta, dw * math.exp(ad[idx(b, mi, 2, j, i)].item()) * scale * self.iou_norm))
            chv = max(-self.max_delta, min(self.max_delta, dh * math.exp(ad[idx(b, mi, 3, j, i)].item()) * scale * self.iou_norm))
            for c, cv in enumerate((cx, cy, cw, chv)):
                coef[idx(b, mi, c, j, i)] += cv
            oi = idx(b, mi, 4, j, i)
            objw[oi] = 1
            target[oi] += 1
            for c in range(cls_n):
                ci_ = idx(b, mi, 5 + c, j, i)
                clsw[ci_] = 1
                if c == int(o[1]):
                    target[ci_] += 1
                    sem_one[ci_] += 1

        for b, objs in enumerate(batches):
            for mi in range(n_m):
                for j in range(hh):
                    for i in range(ww):
                        oi = idx(b, mi, 4, j, i)
                        objw[oi] = 1
                        px, py, pw, ph = dec(b, mi, j, i)
                        any_cls = any(a[idx(b, mi, 5 + c, j, i)].item() > 0.25 for c in range(cls_n))
                        best_match = best = 0.0
                        for o in objs:
                            v = v2_iou(px, py, pw, ph, float(o[2]), float(o[3]), float(o[4]), float(o[5]))
                            if any_cls and v > best_match:
                                best_match = v
                            if v > best:
                                best = v
                        if best_match > self.ignore:
                            objw[oi] = 0
            for o in objs:
                i = min(int(float(o[2]) * ww), ww - 1)
                j = min(int(float(o[3]) * hh), hh - 1)
                best_n, best_iou = 0, -1e9
                for n in range(len(anchors) // 2):
                    v = self._anchor_iou(anchors[2 * n] / self.net_w, anchors[2 * n + 1] / self.net_h,
                                         float(o[4]), float(o[5]))
                    if v > best_iou:
                        best_iou, best_n = v, n
                if best_n in mask:
                    apply(b, mask.index(best_n), j, i, o)
                if self.iou_t < 1:
                    for n in range(len(anchors) // 2):
                        if n == best_n or n not in mask:
                            continue
                        if self._anchor_iou(anchors[2 * n] / self.net_w, anchors[2 * n + 1] / self.net_h,
                                            float(o[4]), float(o[5])) > self.iou_t:
                            apply(b, mask.index(n), j, i, o)
        # averages_yolo_deltas：box delta /= 该格正类通道数
        for b in range(b_n):
            for mi in range(n_m):
                for j in range(hh):
                    for i in range(ww):
                        if objw[idx(b, mi, 4, j, i)] == 0:
                            continue
                        in_box = sum(1 for c in range(cls_n)
                                     if float(sem_one[idx(b, mi, 5 + c, j, i)]) - float(a[idx(b, mi, 5 + c, j, i)]) > 0)
                        if in_box > 0:
                            for c in range(4):
                                coef[idx(b, mi, c, j, i)] /= in_box
        # SSE 组（cls/obj）：语义 target（0 + 赋值）配 y = a + raw − raw.detach()，
        # diff 数值 = t − a、梯度恒等过 raw（Go loss_v4.go 的 folded planes 等价形式）
        y = a + raw.view(-1) - ad
        diff = target - y
        lc = (clsw * diff * diff).sum()
        lo = (objw * diff * diff).sum()
        lbox = (coef * (ad - raw.view(-1))).sum()
        box_item = float((coef * coef).sum())
        return (box_item, float(lc), float(lo)), lc + lo + lbox

    def _head(self, raw, batches, h):
        """向量化 _head_loop：解码/门控/赋值/平均全部为网格张量运算
        （torch.where 掩码 + 高级索引 gather/scatter），无逐 cell 循环、
        无 .item()（仅 truth 级小循环，anchor 选择在 CPU 上避免同步）。
        激活/解码全部 no_grad 常数；cls/obj diff 的梯度 = 恒等（Go 的
        folded plane 语义），box 组系数为 detach 常数。"""
        mask, sxy, cls_n = h["mask"], h["scale_x_y"], h["classes"]
        anchors = h["anchors"]
        chs = cls_n + 5
        b_n, _, hh, ww = raw.shape
        n_m = len(mask)
        dev = raw.device
        raw_v = raw.view(b_n, n_m, chs, hh, ww)
        with torch.no_grad():
            # v4activate：x/y/obj/cls 各 sigmoid（w/h 保持 raw；w/h 的 a 槽位
            # 恒 0——Go 同款，不参与任何 loss 项）
            a4 = torch.zeros_like(raw)
            ent = torch.arange(n_m * chs, device=dev) % chs
            a4[:, (ent != 2) & (ent != 3)] = raw[:, (ent != 2) & (ent != 3)].sigmoid()
            a = a4.view(b_n, n_m, chs, hh, ww)
            # 全网格解码（归一化 xywh，get_yolo_box + scale_x_y）
            ancw = torch.tensor([anchors[2 * n] for n in mask], device=dev) / self.net_w
            anch = torch.tensor([anchors[2 * n + 1] for n in mask], device=dev) / self.net_h
            jj = torch.arange(hh, device=dev).view(1, 1, hh, 1)
            ii = torch.arange(ww, device=dev).view(1, 1, 1, ww)
            px = (ii + a[:, :, 0] * sxy - 0.5 * (sxy - 1)) / ww      # [B, n_m, hh, ww]
            py = (jj + a[:, :, 1] * sxy - 0.5 * (sxy - 1)) / hh
            pw = raw_v[:, :, 2].exp() * ancw.view(1, n_m, 1, 1)
            ph = raw_v[:, :, 3].exp() * anch.view(1, n_m, 1, 1)
            ew, eh = raw_v[:, :, 2].exp(), raw_v[:, :, 3].exp()
            any_cls = (a[:, :, 5:] > 0.25).any(2)
        # noobj 门控：best_match_iou（any_cls 下逐 truth IoU 最大）> ignore → 0
        objw = torch.ones(b_n, n_m, hh, ww, device=dev)
        best_match = torch.zeros(b_n, n_m, hh, ww, device=dev)
        for b, objs in enumerate(batches):
            for o in objs:
                v = _iou_xywh_vec(px[b], py[b], pw[b], ph[b],
                                  float(o[2]), float(o[3]), float(o[4]), float(o[5]))
                best_match[b] = torch.where(any_cls[b],
                                            torch.maximum(best_match[b], v), best_match[b])
        objw = (best_match <= self.ignore).to(raw.dtype)
        # per-truth 赋值：best_n（全 9 anchor）必赋，其余 mask anchor 过 iou_t 亦赋
        tobj = torch.zeros(b_n, n_m, hh, ww, device=dev)
        tcls = torch.zeros(b_n, n_m, cls_n, hh, ww, device=dev)
        coef = torch.zeros(b_n, n_m, 4, hh, ww, device=dev)
        assigned = torch.zeros(b_n, n_m, hh, ww, dtype=torch.bool, device=dev)
        aw_all = torch.tensor(anchors[0::2]) / self.net_w   # anchor 选择在 CPU 上做：
        ah_all = torch.tensor(anchors[1::2]) / self.net_h   # truth 也是 CPU 数据，免同步
        mask_t = torch.tensor(mask)
        for b, objs in enumerate(batches):
            for o in objs:
                tx, ty, tw_, th_ = float(o[2]), float(o[3]), float(o[4]), float(o[5])
                i = min(int(tx * ww), ww - 1)
                j = min(int(ty * hh), hh - 1)
                aiou = _anchor_iou_vec(aw_all, ah_all, tw_, th_)
                best_n = int(aiou.argmax())
                sel = ((mask_t == best_n) | (aiou[mask_t] > self.iou_t)).nonzero(as_tuple=True)[0]
                if sel.numel() == 0:
                    continue
                mis = sel.to(dev)
                pb = torch.stack([px[b, mis, j, i], py[b, mis, j, i],
                                  pw[b, mis, j, i], ph[b, mis, j, i]], -1)   # [S, 4]
                tr = torch.tensor([[tx, ty, tw_, th_]], device=dev).expand(len(sel), 4)
                ddx = v4_ciou_delta_vec(pb, tr)
                scale = 2 - tw_ * th_
                nrm = scale * self.iou_norm
                cv = torch.stack([ddx[:, 0] * nrm, ddx[:, 1] * nrm,
                                  ddx[:, 2] * ew[b, mis, j, i] * nrm,
                                  ddx[:, 3] * eh[b, mis, j, i] * nrm], -1)
                coef[b, mis, :, j, i] += cv.clamp(-self.max_delta, self.max_delta)
                tobj[b, mis, j, i] += 1
                tcls[b, mis, int(o[1]), j, i] += 1
                assigned[b, mis, j, i] = True
        objw[assigned] = 1.0
        # averages_yolo_deltas：box delta /= 该格正类通道数（objw≠0 且 in_box>0）
        in_box = ((tcls - a[:, :, 5:]) > 0).sum(2)                  # [B, n_m, hh, ww]
        div = torch.where((objw > 0) & (in_box > 0), in_box, torch.ones_like(in_box))
        coef = coef / div.unsqueeze(2)
        # SSE 组（cls/obj）：diff = (t − a) + (ad − raw)，数值 = t − a、
        # 梯度 = −1 过 raw（Go folded plane 的恒等梯度等价形式）
        ad_v = raw_v.detach()
        do = (tobj - a[:, :, 4]) + (ad_v[:, :, 4] - raw_v[:, :, 4])
        lo = (objw * do * do).sum()
        clsw = (tcls.sum(2) > 0).to(raw.dtype).unsqueeze(2)         # [B, n_m, 1, hh, ww]
        dc = (tcls - a[:, :, 5:]) + (ad_v[:, :, 5:] - raw_v[:, :, 5:])
        lc = (clsw * dc * dc).sum()
        lbox = (coef * (ad_v[:, :, :4] - raw_v[:, :, :4])).sum()
        box_item = float((coef * coef).sum())
        return (box_item, float(lc), float(lo)), lc + lo + lbox

    def _loss_loop_reference(self, raws, batches):
        """旧逐 cell 循环版整体入口（与 __call__ 同形状），供向量化对拍。"""
        items = [0.0, 0.0, 0.0]
        total = None
        for h, raw in zip(self.heads, raws):
            it, t = self._head_loop(raw, batches, h)
            for i in range(3):
                items[i] += it[i]
            total = t if total is None else total + t
        return tuple(items), total

    def __call__(self, raws, batches):
        items = [0.0, 0.0, 0.0]
        total = None
        for h, raw in zip(self.heads, raws):
            it, t = self._head(raw, batches, h)
            for i in range(3):
                items[i] += it[i]
            total = t if total is None else total + t
        return tuple(items), total


def load_v4_cfg_path():
    import os
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "v4", "yolov4.cfg")


def load_legacy(model, num_boxes=None):
    """工厂：(nn.Module, loss_fn, imgsz)。loss_fn(raw|raws, batches)→(items,total)；
    batches 为 [(batch_idx, cls, x, y, w, h), ...] 归一化 xywh（bench 约定）。"""
    if model == "v1":
        nb = num_boxes or 3
        net = V1Net(nb)
        return net, V1Loss(7, nb, 20), 448
    if model == "v2":
        net = V2Net()
        return net, V2Loss(), 416
    if model == "v4":
        net = V4Net(load_v4_cfg_path())
        # 网格尺寸在 loss 内从 raw 形状推导（cfg 608 → 76/38/19）
        heads = [{"mask": r["mask"], "anchors": r["anchors"],
                  "scale_x_y": r["scale_x_y"], "classes": r["classes"]}
                 for r in net.rows if r["kind"] == "yolo"]
        loss = V4Loss(heads, net.net_w, net.net_h)
        return net, loss, net.net_w
    raise ValueError(f"unknown legacy model {model}")


def remap_go_state(net, sd, n_conv, n_bn, last_conv_no_bn=False):
    """Go 侧命名 conv{i}/bn{i}（cfg 顺序）→ torch ModuleList 键。"""
    out = {}
    for k, v in sd.items():
        m = re.match(r"conv(\d+)\.(.+)", k)
        if m:
            i, leaf = int(m.group(1)), m.group(2)
            out[f"convs.{i}.{leaf}"] = v
            continue
        m = re.match(r"bn(\d+)\.(.+)", k)
        if m:
            i, leaf = int(m.group(1)), m.group(2)
            out[f"bns.{i}.{leaf}"] = v
            continue
        m = re.match(r"local\.(weight|bias)", k)
        if m:
            # exporter/Go 存 [loc, C, k·k·in]；matmul 需要 [loc, k·k·in, C]
            out["local_w" if m.group(1) == "weight" else "local_b"] = (
                v.transpose(1, 2).contiguous() if m.group(1) == "weight" else v)
            continue
        out[k] = v
    return out
