#!/usr/bin/env python3
"""ultralytics val 一轮（交叉验证用）：goyolo 训出的权重经
import_goyolo_weights.py 装回 torch 后，用 ultralytics 评估器出
mAP50/mAP50-95，与 goyolo cmd/eval -labels 同一权重对拍。

Usage:
  python3 tools/crossval_val.py -pt runs/bench_train/goyolo_v8n/last_ema.pt \
    -data ~/datasets/coco128_train.yaml -out runs/bench_train/goyolo_v8n/val_em.json
"""
import argparse
import json

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-pt', required=True)
    ap.add_argument('-data', required=True)
    ap.add_argument('-imgsz', type=int, default=640)
    ap.add_argument('-out', required=True)
    ap.add_argument('-tag', default='rect_false')
    args = ap.parse_args()

    m = YOLO(args.pt)
    r = m.val(data=args.data, imgsz=args.imgsz, rect=False, verbose=False,
              project=str(args.out) + '_run', exist_ok=True)
    res = {
        'pt': args.pt,
        'tag': args.tag,
        'map50_95': float(r.box.map),
        'map50': float(r.box.map50),
        'precision': float(r.box.mp),
        'recall': float(r.box.mr),
    }
    with open(args.out, 'w') as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
