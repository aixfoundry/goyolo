#!/usr/bin/env python3
"""mAP parity eval: ultralytics vs goyolo detections on the same COCO subset.

Runs ultralytics predict over the subset (conf/iou/max_det matching cmd/eval),
dumps its detections in COCO format, then scores BOTH result files with
pycocotools over identical image ids.

Usage:
  python3 tools/eval_map.py -anns testdata/coco/instances_val2017.json \
    -images testdata/coco/images -go-dets testdata/coco/go_v8n_dets.json \
    -weights yolov8n.pt
"""
import argparse
import json
from pathlib import Path

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO


def coco91(class_idx):
    table = [1,2,3,4,5,6,7,8,9,10,11,13,14,15,16,17,18,19,20,21,22,23,24,25,27,28,31,32,33,34,35,36,37,38,39,40,
             41,42,43,44,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,67,70,72,73,74,75,76,77,78,79,
             80,81,82,84,85,86,87,88,89,90]
    return table[class_idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-anns', required=True)
    ap.add_argument('-images', required=True)
    ap.add_argument('-go-dets', required=True)
    ap.add_argument('-weights', required=True)
    ap.add_argument('-conf', type=float, default=0.001)
    ap.add_argument('-iou', type=float, default=0.7)
    ap.add_argument('-imgsz', type=int, default=640)
    args = ap.parse_args()

    anns = json.load(open(args.anns))
    name_to_id = {img['file_name']: img['id'] for img in anns['images']}
    files = sorted(p.name for p in Path(args.images).iterdir() if p.suffix == '.jpg')
    img_ids = sorted(name_to_id[f] for f in files)
    print(f'subset: {len(img_ids)} images')

    # ultralytics detections, same thresholds/max_det as cmd/eval
    m = YOLO(args.weights)
    results = []
    for r in m.predict(source=[str(Path(args.images) / f) for f in files],
                       conf=args.conf, iou=args.iou, max_det=300, imgsz=args.imgsz,
                       stream=True, verbose=False):
        image_id = name_to_id[Path(r.path).name]
        for b in r.boxes:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            results.append({
                'image_id': image_id,
                'category_id': coco91(int(b.cls[0])),
                'bbox': [x1, y1, x2 - x1, y2 - y1],
                'score': float(b.conf[0]),
            })
    print(f'ultralytics: {len(results)} detections')
    ul_path = Path(args.go_dets).with_name('ultralytics_dets.json')
    json.dump(results, open(ul_path, 'w'))

    for name, path in (('ultralytics', ul_path), ('goyolo', args.go_dets)):
        coco = COCO(args.anns)
        ev = COCOeval(coco, iouType='bbox')
        ev.params.imgIds = img_ids
        ev.params.catIds = sorted({d['category_id'] for d in results})
        ev.cocoDt = ev.cocoGt.loadRes(str(path))
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
        print(f'{name}: mAP@0.5={ev.stats[1]:.4f} mAP@0.5:0.95={ev.stats[0]:.4f}')


if __name__ == '__main__':
    main()
