#!/usr/bin/env python3
"""torch 侧 COCO128 收敛对比基线（gotorch docs/bench_matrix.md 训练收敛对比）。

口径（两侧共同约定，见 bench_matrix "训练收敛对比"）：
  - 数据 COCO128（train==val 同 128 图），epochs 10（压缩时长口径；
    mAP 绝对值相应降低但两侧可比），batch 16，imgsz 640
  - optimizer=SGD（显式，避免 auto 在小迭代数下选 AdamW），lr0=0.01，
    lrf=0.01，momentum=0.937，weight_decay=0.0005，nesterov=True（SGD 分支固定），
    warmup_epochs=3（官方默认），amp=False（两侧同 fp32）
  - 增强保持 ultralytics 默认全套（mosaic 1.0/close_mosaic 10、HSV、
    translate/scale、fliplr 0.5）——goyolo 侧仅 fliplr 0.5，差异如实记录
  - 计时：训练总时长（含每 epoch 内建 val）+ results.csv 逐 epoch time 列
  - 指标：训练器最终 val（EMA 权重，rect batch）+ 追加一轮 rect=False val
    （与 goyolo cmd/eval 的方形 letterbox 同口径）

Usage:
  python3 tools/train_bench_torch.py -model testdata/yolov8n.pt \
    -data ~/datasets/coco128_train.yaml -out runs/torch_v8n
"""
import argparse
import csv
import json
import time
from pathlib import Path

from ultralytics import YOLO, settings


def main():
    # 远端 settings 的 runs_dir 指向别处：project 相对路径会被改写，先钉到 cwd
    settings.update({'runs_dir': str(Path.cwd())})
    ap = argparse.ArgumentParser()
    ap.add_argument('-model', required=True, help='official .pt checkpoint')
    ap.add_argument('-data', required=True, help='coco128 dataset yaml')
    ap.add_argument('-epochs', type=int, default=10)
    ap.add_argument('-batch', type=int, default=16)
    ap.add_argument('-imgsz', type=int, default=640)
    ap.add_argument('-close-mosaic', type=int, default=10,
                    help='close_mosaic value (-1 keeps mosaic on throughout)')
    ap.add_argument('-out', default='runs/torch_v8n')
    args = ap.parse_args()
    # project 必须绝对路径：ultralytics 对相对 project 会改写到 settings 的
    # runs_dir（远端 settings 指向 visionai，同进程内 settings.update 不生效）
    args.out = str(Path(args.out).resolve())

    m = YOLO(args.model)
    t0 = time.time()
    m.train(
        data=args.data, epochs=args.epochs, batch=args.batch, imgsz=args.imgsz,
        optimizer='SGD', lr0=0.01, lrf=0.01, momentum=0.937, weight_decay=0.0005,
        warmup_epochs=3, amp=False, seed=0, val=True, close_mosaic=args.close_mosaic,
        project=args.out, name='train', exist_ok=True, workers=8,
    )
    total = time.time() - t0
    print(f'TOTAL_TRAIN_SECONDS {total:.2f}')

    # 训练器内建的 final val 在 results.csv 尾行（EMA 权重）；再补一轮
    # rect=False（方形 letterbox，与 goyolo cmd/eval 同口径）作交叉锚点
    val_rect = m.val(data=args.data, rect=False, verbose=False, project=args.out, name='val_rect', exist_ok=True)

    # 逐 epoch 时长：results.csv 的 time 列差分（秒，累计值）
    per_epoch = []
    csv_path = Path(args.out) / 'train' / 'results.csv'
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            per_epoch.append(float(row['time']))
    per_epoch = [b - a for a, b in zip([0.0] + per_epoch, per_epoch)]

    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    last = rows[-1]
    summary = {
        'model': args.model,
        'total_seconds': round(total, 1),
        'per_epoch_seconds': [round(x, 1) for x in per_epoch],
        'final_val_em': {  # 训练器 final val（EMA，rect batch）末行指标
            'map50_95': float(last.get('metrics/mAP50-95(B)', 'nan')),
            'map50': float(last.get('metrics/mAP50(B)', 'nan')),
            'box_loss': float(last.get('train/box_loss', 'nan')),
            'cls_loss': float(last.get('train/cls_loss', 'nan')),
            'dfl_loss': float(last.get('train/dfl_loss', 'nan')),
        },
        'val_rect_false': {  # 追加 val：方形 letterbox，EMA 权重
            'map50_95': float(val_rect.box.map),
            'map50': float(val_rect.box.map50),
        },
    }
    out = Path(args.out) / 'summary.json'
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
