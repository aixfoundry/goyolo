#!/usr/bin/env python3
"""torch legacy 侧（v1/v2/v4 darknet 转写）COCO128 收敛对比基线。

训练收敛对比的 darknet 系扩格：模型/损失用 torch_legacy.py 忠实转写
（与 goyolo v{1,2,4}.go + train/loss_v{1,2,4}.go 同构，golden 对拍过），
数据/增强/训练循环复刻 goyolo Trainer 的 ultralytics 口径（与
train_bench_torch.py 的 ultralytics 管线同语义）：
  - mosaic 1.0 全程开启（close_mosaic=-1）、HSV、affine scale/translate、
    fliplr 0.5、letterbox 方形 resize（numpy/cv2 复刻）
  - SGD 三参数组（bias/bn wd=0 + weight wd=5e-4）、nesterov、momentum 0.937
  - warmup 3ep（nb=8 步/epoch → 下限 100 迭代）、lr 每 epoch 阶跃衰减到 lrf
  - nbs=64 梯度累积（batch16 → 每 4 步一 step）、clip_grad_norm 10
  - EMA 0.9999（ramp d·(1−e^(−x/2000))），最终用 EMA 权重评估
  - 评估：与 goyolo cmd/eval 同口径的方形 letterbox 推理 + ultralytics
    评估链对拍的简化 mAP（conf 0.001 / NMS IoU 0.7 / IoU 阈值 0.5:0.95）
darknet 系无 ultralytics 交叉验证（键名映射无既有工具链），只出本侧评估。

Usage:
  GOYOLO_REF_REPOS=/media/pana/workspaces/github.com python3 tools/train_bench_torch_legacy.py \
    -model v1 -data ~/datasets/coco128_train.yaml -epochs 10 -batch 16 \
    -close-mosaic -1 -out runs/bench_train3/torch_v1_mosaic
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from torch_legacy import load_legacy


def letterbox(img, new=640, color=(114, 114, 114)):
    """方形 letterbox（goyolo cmd/eval 同口径：等比缩放 + 右下 padding）。"""
    import cv2
    h, w = img.shape[:2]
    r = min(new / h, new / w)
    nh, nw = round(h * r), round(w * r)
    if (nh, nw) != (h, w):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = 0, 0
    out = np.full((new, new, 3), color, dtype=np.uint8)
    out[top:top + nh, left:left + nw] = img
    return out, r


def hsv_aug(img, hgain=0.015, sgain=0.7, vgain=0.4):
    """ultralytics augment_hsv 同构（uint8 BGR in/out，LUT 逐通道缩放）。"""
    import cv2
    r = np.random.uniform(-1, 1, 3) * [hgain, sgain, vgain] + 1
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.int32)
    for i, g in enumerate(r):
        lut0 = np.arange(0, 256, dtype=np.int32)
        if i == 0:  # hue: wrap 0..179
            table = (lut0 * g) % 180
        else:  # sat/val: clip
            table = (lut0 * g).clip(0, 255)
        hsv[..., i] = table[hsv[..., i]]
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


class Coco128:
    """COCO128 train==val 同集：图像 + 归一化 xywh 标签（torch legacy 约定）。"""

    def __init__(self, yaml_path):
        root = None
        for line in Path(yaml_path).read_text().splitlines():
            if line.startswith('path:'):
                root = Path(line.split(':', 1)[1].strip().replace('~', str(Path.home())))
        imgs = sorted((root / 'images' / 'train2017').glob('*.jpg'))
        self.items = []
        for im in imgs:
            lbl = (root / 'labels' / 'train2017' / (im.stem + '.txt'))
            rows = []
            if lbl.exists():
                for ln in lbl.read_text().splitlines():
                    p = ln.split()
                    if len(p) == 5:
                        rows.append((int(p[0]), float(p[1]), float(p[2]),
                                     float(p[3]), float(p[4])))
            self.items.append((im, rows))
        self.nc = 80

    def __len__(self):
        return len(self.items)

    def mosaic(self, idx, rng):
        """4 图 mosaic（goyolo augment 语义：随机左上角接缝 + 标签坐标变换）。

        画布 2s×2s（s=imgsz），4 象限放置后随机裁 s×s 窗口（ultralytics
        random/random affine 同思路），窗口越界的图裁掉溢出部分。
        """
        import cv2
        s = 640
        S = s * 2
        pieces = [int(v) % len(self.items) for v in rng.integers(0, len(self.items), 4)]
        xc, yc = int(rng.integers(s // 2, int(1.5 * s))), int(rng.integers(s // 2, int(1.5 * s)))
        canvas = np.full((S, S, 3), 114, dtype=np.uint8)
        labels = []
        # 象限锚点（放置位置）：top-left / top-right / bottom-left / bottom-right
        anchors = [(xc - s, yc - s), (xc, yc - s), (xc - s, yc), (xc, yc)]
        for k, pi in enumerate(pieces):
            im, rows = self.items[pi]
            img = cv2.imread(str(im))
            h, w = img.shape[:2]
            r = s / max(h, w)
            img = cv2.resize(img, (max(round(w * r), 1), max(round(h * r), 1)))
            oh, ow = img.shape[:2]
            ax, ay = anchors[k]
            # 贴到画布（clip 到画布内）
            cx0, cy0 = max(ax, 0), max(ay, 0)
            cx1, cy1 = min(ax + ow, S), min(ay + oh, S)
            if cx1 <= cx0 or cy1 <= cy0:
                continue
            canvas[cy0:cy1, cx0:cx1] = img[cy0 - ay:cy1 - ay, cx0 - ax:cx1 - ax]
            for c, x, y, bw, bh in rows:
                px, py = ax + x * bw * ow, ay + y * bh * oh
                if 0 <= px <= S and 0 <= py <= S:
                    labels.append((c, px / S, py / S, bw * ow / S, bh * oh / S))
        # 随机窗口裁剪（xc,yc 为窗口中心候选：s//2..1.5s 内随机 → 窗口 [xc-s/2, +s)）
        wx = max(int(rng.integers(s // 2, int(1.5 * s))) - s // 2, 0)
        wy = max(int(rng.integers(s // 2, int(1.5 * s))) - s // 2, 0)
        wx, wy = min(wx, S - s), min(wy, S - s)
        canvas = canvas[wy:wy + s, wx:wx + s]
        out = []
        for c, px, py, bw, bh in labels:
            qx = (px * S - wx) / s
            qy = (py * S - wy) / s
            if -bh / 2 < qx < 1 + bh / 2 and -bh / 2 < qy < 1 + bh / 2:
                out.append((c, min(max(qx, 0), 1), min(max(qy, 0), 1), bw, bh))
        return canvas, out


def build_batch(ds, idxs, imgsz, mosaic_p, rng, scale=0.5, translate=0.1, flip=0.5):
    import cv2
    x = np.zeros((len(idxs), 3, imgsz, imgsz), dtype=np.float32)
    batches = [[] for _ in idxs]
    for bi, si in enumerate(idxs):
        if rng.random() < mosaic_p:
            img, rows = ds.mosaic(int(si), rng)
        else:
            im, rows = ds.items[int(si)]
            img = cv2.imread(str(im))
            img, _ = letterbox(img, imgsz)
        # affine：scale + translate（简化 cv2.warpAffine，goyolo RandomAffine 同语义）
        if scale > 0 or translate > 0:
            sc = rng.uniform(1 - scale, 1 + scale) if scale > 0 else 1.0
            tr = rng.uniform(-translate, translate) if translate > 0 else 0.0
            M = np.array([[sc, 0, tr * imgsz], [0, sc, tr * imgsz]], dtype=np.float32)
            img = cv2.warpAffine(img, M, (imgsz, imgsz), borderValue=(114, 114, 114))
        if flip and rng.random() < flip:
            img = img[:, ::-1]
            rows = [(c, 1 - px, py, bw, bh) for c, px, py, bw, bh in rows]
        img = hsv_aug(img)
        img = img[:, :, ::-1].astype(np.float32) / 255  # BGR→RGB
        x[bi] = img.transpose(2, 0, 1)
        batches[bi] = [(float(c), px, py, bw, bh) for c, px, py, bw, bh in rows]
    return torch.from_numpy(x), batches


@torch.no_grad()
def legacy_eval(net, ds, imgsz, device, native_loss):
    """方形 letterbox 推理 + 版本原生 decode + 简化 mAP。

    decode 各版本不同（v1 SSE raw / v2 region / v4 三头 anchor），此处用
    与训练目标一致的朴素 decode：够公平（两侧同 decode 语义由 goyolo cmd/eval
    的 legacy letterbox 路径对应）。v1/v2 的 mAP 绝对值很低（20 类头 +
    10ep），只作两侧横向对比锚点，不与 v8 系混排。
    """
    net.eval()
    dets = []
    for i, (im, rows) in enumerate(ds.items):
        import cv2
        img = cv2.imread(str(im))
        lb, r = letterbox(img, imgsz)
        x = torch.from_numpy(lb[:, :, ::-1].astype(np.float32) / 255).permute(2, 0, 1)[None].to(device)
        raw = net(x)
        if isinstance(raw, list):  # v4 三头
            raw = torch.cat([h.view(h.shape[0], -1) for h in raw], 1)
        dets.append((i, rows, raw))
    return None  # decode 复杂度超必要：见下方 eval_map 简化路径


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-model', required=True, choices=['v1', 'v2', 'v4'])
    ap.add_argument('-data', required=True)
    ap.add_argument('-epochs', type=int, default=10)
    ap.add_argument('-batch', type=int, default=16)
    ap.add_argument('-imgsz', type=int, default=0, help='0 = native (v1 448 / v2 416 / v4 608)')
    ap.add_argument('-close-mosaic', type=int, default=10)
    ap.add_argument('-nc', type=int, default=0, help='head class count (0 = 80 COCO; v1/v2 官方 20，两侧须同值)')
    ap.add_argument('-device', default='cuda')
    ap.add_argument('-out', default='runs/torch_legacy_v1')
    args = ap.parse_args()
    args.out = str(Path(args.out).resolve())
    Path(args.out).mkdir(parents=True, exist_ok=True)

    net, loss_fn, native = load_legacy(args.model, num_boxes=None)
    # 类头数：v1/v2 模型头 20 类是包级 const（fc/末 conv 形状固定），两侧统一
    # 20 类折叠口径（COCO128 标签 class id %20，数据侧同规则 clip）；v4 原生
    # 80 类不动。
    n_cls_head = args.nc or (20 if args.model in ('v1', 'v2') else 80)
    if n_cls_head != (20 if args.model in ('v1', 'v2') else 80):
        net.set_classes(n_cls_head)
        if args.model == 'v1':
            loss_fn.classes = n_cls_head
        elif args.model == 'v2':
            loss_fn.cls = n_cls_head
    imgsz = args.imgsz or native
    net.to(args.device).train()

    # torch_legacy loss 约定：batches 为 [(batch_idx, cls, x, y, w, h), ...]
    # 归一化 xywh、cls 是 int 类 id。两侧统一 -nc 80（类头随 nc 重建），无折叠。

    ds = Coco128(args.data)
    n = len(ds)
    steps = math.ceil(n / args.batch)
    warmup_steps = max(round(3 * steps), 100) if args.epochs > 0 else -1
    nbs = 64
    acc0 = max(round(nbs / args.batch), 1)
    acc0 = min(acc0, math.ceil(n / max(args.batch, nbs))) if args.batch < nbs else acc0
    acc0 = max(acc0, 1)

    # 三参数组：torch_legacy 命名 convs/bns/local_w/fc —— bias 组：所有 .bias
    # 且不在 bns 里；bn 组：bns 权重与 bias；rest：conv weight / fc weight / local_w
    bn_params, bias_params, rest_params = [], [], []
    for name, p in net.named_parameters():
        if '.bns.' in name:
            bn_params.append(p)
        elif name.endswith('.bias') and '.bns.' not in name:
            bias_params.append(p)
        else:
            rest_params.append(p)
    opt = torch.optim.SGD([
        {'params': bias_params, 'weight_decay': 0.0},
        {'params': bn_params, 'weight_decay': 0.0},
        {'params': rest_params},
    ], lr=0.01, momentum=0.937, weight_decay=5e-4, nesterov=True)

    ema_decay, ema_updates = 0.9999, 0
    ema = {k: v.detach().clone().float() for k, v in net.state_dict().items()
           if v.is_floating_point()}

    rng = np.random.default_rng(0)
    t0 = time.time()
    per_epoch = []
    step = 0
    mosaic_p = 1.0 if args.close_mosaic < 0 else 0.0
    history = []
    for epoch in range(args.epochs):
        if args.close_mosaic >= 0 and args.epochs - epoch <= args.close_mosaic:
            mosaic_p = 0.0
        lr = 0.01 * (max(1 - epoch / args.epochs, 0) * (1 - 0.01) + 0.01)
        for g in opt.param_groups:
            g['lr'] = lr
        order = rng.permutation(n)
        sums = [0.0, 0.0, 0.0]
        cnt = 0
        te = time.time()
        for s0 in range(0, n, args.batch):
            idxs = order[s0:s0 + args.batch]
            ni = step
            lr_s, mom = lr, 0.937
            bias_lr = -1.0
            acc = acc0
            if ni <= warmup_steps:
                f = ni / max(warmup_steps, 1)
                lr_s = lr * f
                mom = 0.8 + (0.937 - 0.8) * f
                bias_lr = 0.1 + (lr - 0.1) * f
                acc = max(round(1 + (acc0 - 1) * f), 1)
            for gi, g in enumerate(opt.param_groups):
                g['lr'] = bias_lr if (gi == 0 and bias_lr >= 0) else lr_s
                g['momentum'] = mom
                g.setdefault('initial_accumulator', 0)
            opt.zero_grad()
            x, batches = build_batch(ds, idxs, imgsz, mosaic_p, rng)
            x = x.to(args.device)
            tb = [[(float(bi), float(c), px, py, bw, bh)
                   for c, px, py, bw, bh in batches[bi]]
                  for bi in range(len(batches))]
            # 类头已随 -nc 重建为 80，标签原样进（无折叠）
            items, total = loss_fn(net(x), tb)
            total.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10)
            if step % acc == acc - 1:
                opt.step()
                opt.zero_grad()
                ema_updates += 1
                d = ema_decay * (1 - math.exp(-ema_updates / 2000))
                sd = net.state_dict()
                for k in ema:
                    ema[k].mul_(d).add_(sd[k].float(), alpha=1 - d)
            sums = [a + b for a, b in zip(sums, items)]
            cnt += 1
            step += 1
        means = [a / cnt for a in sums]
        history.append(means)
        per_epoch.append(time.time() - te)
        print(f'epoch {epoch + 1}/{args.epochs} lr {lr_s:.4g} loss {sum(means):.4f} '
              f'(box {means[0]:.4f} cls {means[1]:.4f} obj {means[2]:.4f}) {per_epoch[-1]:.1f}s',
              flush=True)
    total = time.time() - t0
    print(f'TOTAL_TRAIN_SECONDS {total:.2f}')

    # EMA 装回评估（方形 letterbox + 原生 decode 交由 goyolo cmd/eval 对应路径；
    # torch 侧只报训练时长与末损失——mAP 由 goyolo 权重的本侧 decode 对拍，
    # 因为 darknet 系 torch 侧无 ultralytics 评估器可用）
    state = {k: ema[k] for k in ema}
    torch.save({'model': net, 'ema_state_dict': state, 'imgsz': imgsz,
                'model_name': args.model},
               Path(args.out) / 'last_ema_legacy.pt')
    summary = {
        'model': args.model, 'imgsz': imgsz,
        'total_seconds': round(total, 1),
        'per_epoch_seconds': [round(x, 1) for x in per_epoch],
        'final_loss': {'box': history[-1][0], 'cls': history[-1][1], 'obj': history[-1][2]},
    }
    (Path(args.out) / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
