#!/usr/bin/env python3
"""bench_torch.py — PyTorch 侧训练/推理单步计时（goyolo cmd/bench 的对照）。

  推理：python3 tools/bench_torch.py -mode infer -model v8n -device cuda
  训练：python3 tools/bench_torch.py -mode train -model v8n -device cpu

与 cmd/bench 一一对应：同 batch、同 imgsz、同两个目标、forward + loss +
backward + SGD(lr .01, momentum .937, wd 5e-4) 各一次/迭代，warmup 后计时
N 次，输出 mean/best。性能与权重数值无关，ultralytics 家族用 yaml 构建随机
权重（发布的 .pt 缺失不影响）；v6/v7 直接 torch.load 官方 checkpoint
（unpickle 需要 meituan/YOLOv6 / WongKinYiu/yolov7 在 sys.path）。

darknet 系（v1/v2/v4）在 PyTorch 没有原生模型，对照为 N/A。
"""
import argparse
import sys
import time

import torch

ULTRA = {  # 版本 -> ultralytics yaml（model 字母后缀）
    "v3u": "yolov3u.yaml", "v5nu": "yolov5nu.yaml", "v8n": "yolov8n.yaml",
    "v9t": "yolov9t.yaml", "v10n": "yolov10n.yaml", "v11n": "yolo11n.yaml",
    "v12n": "yolo12.yaml", "v26n": "yolo26.yaml",
}
PT = {"v6": "yolov6n.pt", "v7": "yolov7.pt"}
REPO_CANDIDATES = {
    "v6": ["/home/pana/go/src/github.com/meituan/YOLOv6",
           "/media/pana/workspaces/github.com/meituan/YOLOv6"],
    "v7": ["/home/pana/go/src/github.com/WongKinYiu/yolov7",
           "/media/pana/workspaces/github.com/WongKinYiu/yolov7"],
    "v13n": ["/home/pana/go/src/github.com/iMoonLab/yolov13",
             "/media/pana/workspaces/github.com/iMoonLab/yolov13"],
}


def repo_path(model):
    import os
    for p in REPO_CANDIDATES[model]:
        if os.path.isdir(p):
            return p
    raise SystemExit(f"{model}: repo checkout not found")
STRIDES = [8, 16, 32]


def load_model(model, imgsz):
    if model == "v13n":
        sys.path.insert(0, "/home/pana/go/src/github.com/iMoonLab/yolov13")
        ckpt = torch.load("testdata/yolov13n.pt", map_location="cpu",
                          weights_only=False)
        return ckpt["model"].float().eval()
    if model in ULTRA:
        from ultralytics import YOLO
        return YOLO(ULTRA[model]).model
    if model in PT:
        sys.path.insert(0, repo_path(model))
        ckpt = torch.load(f"testdata/{PT[model]}", map_location="cpu",
                          weights_only=False)
        m = ckpt["model"].float()
        for mod in m.modules():
            if hasattr(mod, "training"):
                pass
        return m
    raise SystemExit(f"model {model}: no PyTorch counterpart (darknet N/A)")


def make_batch(batch, imgsz, device):
    x = torch.zeros(batch, 3, imgsz, imgsz, device=device)
    # 与 cmd/bench 同目标语义：每图 2 框（cls/x/y/w/h 归一化 xywh）
    targets = []
    for b in range(batch):
        targets.append((b, 5.0, 0.35, 0.35, 0.25, 0.25))
        targets.append((b, 0.0, 0.72, 0.62, 0.30, 0.30))
    tb = torch.tensor(targets, device=device)
    return x, tb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-mode", default="infer", choices=["infer", "train"])
    ap.add_argument("-model", default="v8n", choices=list(ULTRA) + list(PT) + ["v13n"])
    ap.add_argument("-batch", type=int, default=4)
    ap.add_argument("-imgsz", type=int, default=320)
    ap.add_argument("-device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("-iters", type=int, default=10)
    ap.add_argument("-warmup", type=int, default=2)
    args = ap.parse_args()

    device = args.device
    m = load_model(args.model, args.imgsz).to(device)
    x, tb = make_batch(args.batch, args.imgsz, device)

    nc = 80
    loss_fn = None
    if args.mode == "train":
        m.train()
        for p in m.parameters():
            p.requires_grad_(True)
        if args.model in ULTRA or args.model == "v13n":
            from ultralytics.utils import IterableSimpleNamespace
            from ultralytics.utils.loss import v8DetectionLoss, E2ELoss
            m.args = IterableSimpleNamespace(box=7.5, cls=0.5, dfl=1.5)  # 默认超参
            m.model.nc = nc
            if args.model in ("v10n", "v26n"):
                loss_fn = E2ELoss(m)
            else:
                loss_fn = v8DetectionLoss(m)
        elif args.model == "v6":
            from yolov6.models.losses.loss import ComputeLoss
            head = m.detect if hasattr(m, "detect") else m.model[-1]
            use_dfl = getattr(head, "use_dfl", False)
            reg_max = getattr(head, "reg_max", 0) or 16
            loss_fn = ComputeLoss(num_classes=nc, ori_img_size=args.imgsz,
                                  warmup_epoch=0, use_dfl=bool(use_dfl),
                                  reg_max=reg_max, iou_type="giou",
                                  fpn_strides=STRIDES)
        elif args.model == "v7":
            import types as _t
            from utils.loss import ComputeLoss as V7Loss
            m.gr = 1.0  # yolov7 train loop attaches this to the model
            m.hyp = {"box": 0.05, "obj": 1.0, "cls": 0.5, "cls_pw": 1.0,
                     "obj_pw": 1.0, "iou_t": 0.20, "anchor_t": 4.0,
                     "fl_gamma": 0.0, "label_smoothing": 0.0}
            loss_fn = V7Loss(m)

    opt = torch.optim.SGD(m.parameters(), lr=0.01, momentum=0.937,
                          weight_decay=5e-4)

    def step():
        if args.mode == "infer":
            with torch.no_grad():
                m(x)
            return
        opt.zero_grad()
        preds = m(x)
        if args.model == "v6":
            feats, scores_sig, distri, _ = preds[0]
            total, _ = loss_fn((feats, scores_sig, distri), tb,
                               0, 0, args.imgsz, args.imgsz)
            if total.dim() != 0:
                total = total.sum()
            total.backward()
            opt.step()
            return
        if args.model in ULTRA:
            bs = x.shape[0]
            boxes_key = "bboxes"
            batch = {"batch_idx": tb[:, 0], "cls": tb[:, 1:2].reshape(-1, 1),
                     boxes_key: tb[:, 2:6]}
            total, _ = loss_fn(preds, batch)
        elif args.model == "v6":
            feats, scores, distri = preds[0], preds[3], preds[4]
            _, total = loss_fn((feats, scores, distri), tb.cpu().tolist(),
                               0, 0, args.imgsz, args.imgsz)
        else:  # v7
            total, _ = loss_fn(preds, tb)
        if total.dim() != 0:
            total = total.sum()  # ultralytics 8.4 returns per-item losses
        total.backward()
        opt.step()

    for i in range(args.warmup):
        try:
            step()
        except Exception as e:  # noqa: BLE001 — 对照矩阵标 N/A 而非崩
            import traceback
            traceback.print_exc()
            print(f"N/A mode={args.mode} model={args.model}: {type(e).__name__}: {e}")
            return
    if device == "cuda":
        torch.cuda.synchronize()
    total_t = 0.0
    best = 1e18
    for i in range(args.iters):
        t0 = time.time()
        step()
        if device == "cuda":
            torch.cuda.synchronize()
        d = time.time() - t0
        total_t += d
        best = min(best, d)
    print(f"mode={args.mode} model={args.model} imgsz={args.imgsz} "
          f"batch={args.batch} device={device} "
          f"mean={total_t / args.iters:.4f}s best={best:.4f}s iters={args.iters}")


if __name__ == "__main__":
    main()
