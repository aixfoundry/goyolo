#!/usr/bin/env python3
"""bench_torch.py — PyTorch 侧训练/推理单步计时（goyolo cmd/bench 的对照）。

  推理：python3 tools/bench_torch.py -mode infer -model v8n -device cuda
  训练：python3 tools/bench_torch.py -mode train -model v8n -device cpu

与 cmd/bench 一一对应：同 batch、同 imgsz、同两个目标、forward + loss +
backward + SGD(lr .01, momentum .937, wd 5e-4) 各一次/迭代，warmup 后计时
N 次，输出 mean/best。性能与权重数值无关，ultralytics 家族用 yaml 构建随机
权重（发布的 .pt 缺失不影响）；v6/v7 直接 torch.load 官方 checkpoint
（unpickle 需要 meituan/YOLOv6 / WongKinYiu/yolov7 在 sys.path）。

darknet 系（v1/v2/v4）用 tools/torch_legacy.py 的忠实 torch 转写
（结构与损失语义对齐 goyolo 的 v1/v2.go + train/loss_v{1,2,4}.go，
数值经 tools/export_v{1,2,4}_train_gate.py 的 golden 验证），
随机初始化权重。
"""
import argparse
import resource
import sys
import time

import torch

from torch_legacy import load_legacy

ULTRA = {  # 版本 -> ultralytics yaml（model 字母后缀）
    "v3u": "yolov3u.yaml", "v5nu": "yolov5nu.yaml", "v8n": "yolov8n.yaml",
    "v9t": "yolov9t.yaml", "v10n": "yolov10n.yaml", "v11n": "yolo11n.yaml",
    "v12n": "yolo12.yaml", "v26n": "yolo26.yaml",
}
ULTRA_NAME = {  # 版本 -> testdata 发布权重（bench_torch 训练用，见 load_model 注释）
    "v3u": "yolov3u", "v5nu": "yolov5nu", "v8n": "yolov8n",
    "v9t": "yolov9t", "v10n": "yolov10n", "v11n": "yolo11n",
    "v12n": "yolov12n", "v26n": "yolo26n",
}
PT = {"v6": "yolov6n.pt", "v7": "yolov7.pt"}


def ref_repo(*suffixes):
    """第三方参考仓库定位：环境变量 GOYOLO_REF_REPOS（冒号分隔的候选根目录），
    默认 ~/go/src/github.com。机器相关路径不入库。"""
    import os
    roots = os.environ.get("GOYOLO_REF_REPOS", os.path.expanduser("~/go/src/github.com"))
    for root in filter(None, (r.strip() for r in roots.split(":"))):
        for suf in suffixes:
            p = os.path.join(root, suf)
            if os.path.isdir(p):
                return p
    raise FileNotFoundError(f"reference repo not found {suffixes}; set GOYOLO_REF_REPOS")


REPO_SUFFIXES = {
    "v6": ["meituan/YOLOv6", "meituan-YOLOv6"],
    "v7": ["WongKinYiu/yolov7", "WongKinYiu-yolov7"],
    "v13n": ["iMoonLab/yolov13"],
}


def repo_path(model):
    return ref_repo(*REPO_SUFFIXES[model])
STRIDES = [8, 16, 32]
LEGACY = {"v1", "v2", "v4"}


def load_model(model, imgsz):
    if model == "v13n":
        sys.path.insert(0, repo_path("v13n"))
        ckpt = torch.load("testdata/yolov13n.pt", map_location="cpu",
                          weights_only=False)
        return ckpt["model"].float().eval()
    if model in ULTRA:
        from ultralytics import YOLO
        # 真实发布权重（与 cmd/bench 同源）：随机 init + 全零输入会让 torch
        # DFL/BN 链 2-3 步内梯度爆到 1e34 → loss NaN，gotorch 位级内核 eps
        # 语义不同则不爆——权重数值不影响计时，但影响训练链有限性。
        # 优先 testdata/.pt，缺失则从同名 safetensors 装入 yaml 模型，再缺则 yaml 随机 init。
        try:
            return YOLO(f"testdata/{ULTRA_NAME[model]}.pt").model
        except Exception:
            pass
        m = YOLO(ULTRA[model]).model
        try:
            from safetensors.torch import load_file
            import re
            sd = load_file(f"testdata/{ULTRA_NAME[model]}.safetensors")
            msd = m.state_dict()
            mkn = list(msd)
            out = {}
            for k, v in sd.items():
                if k.startswith("model."):
                    key = k
                else:
                    key = f"model.{k}"
                if key in msd and msd[key].shape == v.shape:
                    out[key] = v
            m.load_state_dict({**msd, **out}, strict=False)
        except Exception:
            pass
        return m
    if model in PT:
        sys.path.insert(0, repo_path(model))
        ckpt = torch.load(f"testdata/{PT[model]}", map_location="cpu",
                          weights_only=False)
        m = ckpt["model"].float()
        for mod in m.modules():
            if hasattr(mod, "training"):
                pass
        return m
    if model in LEGACY:
        net, _, native = load_legacy(model)
        return net, native  # (model, 默认 imgsz 覆盖)
    raise SystemExit(f"model {model}: no PyTorch counterpart")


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
    ap.add_argument("-model", default="v8n",
                    choices=list(ULTRA) + list(PT) + ["v13n"] + sorted(LEGACY))
    ap.add_argument("-batch", type=int, default=4)
    ap.add_argument("-imgsz", type=int, default=0,
                    help="0 = each version's native training size")
    ap.add_argument("-device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("-iters", type=int, default=10)
    ap.add_argument("-warmup", type=int, default=2)
    ap.add_argument("-mem", action="store_true",
                    help="report memory peaks (gpu max_memory_allocated / cpu ru_maxrss)")
    args = ap.parse_args()

    device = args.device
    loaded = load_model(args.model, args.imgsz)
    native = None
    if isinstance(loaded, tuple):
        m, native = loaded
    else:
        m = loaded
    imgsz = args.imgsz or native or 640
    m = m.to(device)
    x, tb = make_batch(args.batch, imgsz, device)

    nc = 80
    loss_fn = None
    legacy_fn = None
    if args.mode == "train":
        m.train()
        for p in m.parameters():
            p.requires_grad_(True)
        if args.model in LEGACY:
            _, legacy_fn, _ = load_legacy(args.model)
        elif args.model in ULTRA or args.model == "v13n":
            from ultralytics.utils import IterableSimpleNamespace
            from ultralytics.utils import loss as _ul_loss
            E2ELoss = getattr(_ul_loss, "E2ELoss", None) or _ul_loss.E2EDetectLoss
            v8DetectionLoss = _ul_loss.v8DetectionLoss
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
            loss_fn = ComputeLoss(num_classes=nc, ori_img_size=imgsz,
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

    def legacy_batch():
        # 按 batch_idx 分组的归一化 xywh 目标（torch_legacy loss 约定）
        out = [[] for _ in range(args.batch)]
        for row in tb.tolist():
            out[int(row[0])].append(tuple(row))
        return out

    total_loss = 0.0

    def step():
        if args.mode == "infer":
            with torch.no_grad():
                m(x)
            return
        opt.zero_grad()
        if args.model in LEGACY:
            items, total = legacy_fn(m(x), legacy_batch())
            total.backward()
            opt.step()
            return total
        preds = m(x)
        if args.model == "v6":
            feats, scores_sig, distri, _ = preds[0]
            total, _ = loss_fn((feats, scores_sig, distri), tb,
                               0, 0, imgsz, imgsz)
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
        elif args.model == "v13n":  # iMoonLab ckpt: 同 ultralytics batch dict 约定
            batch = {"batch_idx": tb[:, 0], "cls": tb[:, 1:2].reshape(-1, 1),
                     "bboxes": tb[:, 2:6]}
            total, _ = loss_fn(preds, batch)
        else:  # v7 外部 ckpt
            total, _ = loss_fn(preds, tb)
        if total.dim() != 0:
            total = total.sum()  # ultralytics 8.4 returns per-item losses
        total.backward()
        opt.step()
        return total

    if device == "cuda" and args.mem:
        torch.cuda.reset_peak_memory_stats()
    first_loss = None
    for i in range(args.warmup):
        try:
            first_loss = step()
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
        first_loss = step()
        if device == "cuda":
            torch.cuda.synchronize()
        d = time.time() - t0
        total_t += d
        best = min(best, d)
    loss_s = ""
    if args.mode == "train" and first_loss is not None:
        loss_s = f" loss={float(first_loss):.4f}"
    mem_s = ""
    if args.mem:
        # 内存口径：GPU = max_memory_allocated（训练 step 级峰值）；CPU =
        # ru_maxrss 峰值（Linux KiB→MiB）。峰值在 warmup+iters 全程累计。
        if device == "cuda":
            torch.cuda.synchronize()
            peak_mib = torch.cuda.max_memory_allocated() / (1 << 20)
            mem_s = f" gpu_peak={peak_mib:.1f}MiB"
        else:
            peak_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            mem_s = f" rss_peak={peak_kib / 1024:.1f}MiB"
    print(f"mode={args.mode} model={args.model} imgsz={imgsz} "
          f"batch={args.batch} device={device} "
          f"mean={total_t / args.iters:.4f}s best={best:.4f}s iters={args.iters}{loss_s}{mem_s}")


if __name__ == "__main__":
    main()
