#!/usr/bin/env python3
"""把 goyolo 训练产出的 safetensors 装回 ultralytics（交叉验证用）。

gotorch docs/bench_matrix.md 训练收敛对比的评估器等价性证据：goyolo 训出
的权重经本脚本转成 .pt 后，用 ultralytics val 评估——两侧评估器对同一权重
的 mAP 差值即评估器差值（权重无差）。

键名约定：goyolo safetensors 与 ultralytics state_dict 同名（export_weights.py
导出口径，v8n 355 / v10n 595 键已证逐位一致）；模型结构从 ultralytics yaml
构建（v8→yolov8n.yaml，v10→yolov10.yaml；v26 需含 o2o 头的 e9001ee 导出）。

Usage:
  python3 tools/import_goyolo_weights.py -st runs/goyolo_v8n/last_ema.safetensors \
    -arch yolov8n -out runs/goyolo_v8n/last_ema.pt
"""
import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file
from ultralytics import YOLO

ARCH = {
    'yolov8n': 'yolov8n.yaml',
    'yolov8s': 'yolov8s.yaml',
    'yolov10n': 'yolov10n.yaml',
    'yolo11n': 'yolo11n.yaml',
    'yolo12n': 'yolo12n.yaml',
    'yolo26n': 'yolo26n.yaml',
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-st', required=True, help='goyolo safetensors (ultralytics key names)')
    ap.add_argument('-arch', required=True, help=f"architecture key {sorted(ARCH)}")
    ap.add_argument('-out', required=True, help='output .pt path')
    args = ap.parse_args()

    sd = load_file(args.st)
    # 浮点统一 fp32；num_batches_tracked 等 int buffer 保持原 dtype（cast 会
    # 破坏 BN 统计计数）
    sd = {k: (v.float().contiguous() if v.is_floating_point() else v) for k, v in sd.items()}

    m = YOLO(ARCH[args.arch])
    net = m.model.model  # DetectionModel 内层 Sequential（键名前缀与导出时一致）
    missing, unexpected = net.load_state_dict(sd, strict=False)
    # num_batches_tracked 为 torch 侧 int64 buffer，goyolo safetensors 不带：
    # 缺失属预期；其余缺失/多余一律报错（不许静默错位）。
    bad_missing = [k for k in missing if 'num_batches_tracked' not in k]
    if bad_missing or unexpected:
        raise SystemExit(f'key mismatch: missing {bad_missing[:8]} unexpected {list(unexpected)[:8]}')

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {'model': m.model, 'epoch': -1, 'train_args': {'imported_from': args.st}}
    torch.save(ckpt, out)
    print(f'{out}: {len(sd)} tensors loaded from {args.st} (arch {args.arch})')


if __name__ == '__main__':
    main()
