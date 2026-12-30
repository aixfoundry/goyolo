#!/usr/bin/env python3
"""Export the iMoonLab YOLOv13 checkpoint for goyolo.

Produces next to the .pt file:
  yolov13n.safetensors         full inference state
  yolov13n_golden.safetensors  fixed random input, final output, per-layer
                               outputs (layer-wise numeric parity reference)
  meta.json                    class names and strides
  bus_v13_python.json          ultralytics predict() detections on bus.jpg

Usage: python3 tools/export_v13_golden.py [yolov13n.pt]
Requires the iMoonLab/yolov13 checkout on sys.path (fork's vendored
ultralytics) + safetensors; see the repo path baked in below.
"""
import json
import sys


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


from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, ref_repo("iMoonLab/yolov13"))
from ultralytics import YOLO  # noqa: E402

pt = Path(sys.argv[1] if len(sys.argv) > 1 else "yolov13n.pt")
out = pt.parent

m = YOLO(str(pt))
net = m.model.model
sd = {k: v.float().contiguous() for k, v in net.state_dict().items()}
save_file(sd, out / (pt.stem + ".safetensors"))
print(f"weights: {len(sd)} tensors -> {pt.stem}.safetensors")

net.eval()
torch.manual_seed(0)
x = torch.randn(1, 3, 640, 640)
outs, h = {}, x
with torch.no_grad():
    for i, layer in enumerate(net):
        f = layer.f if isinstance(layer.f, (list, tuple)) else [layer.f]
        args = [h if (j < 0 and i + j < 0) else (outs[i + j] if j < 0 else outs[j]) for j in f]
        h = layer(args[0] if len(args) == 1 else args)
        outs[i] = h
    y = h
y0 = y[0] if isinstance(y, (tuple, list)) else y
print(f"output: {tuple(y0.shape)}")

save_file(
    {"input": x, "output": y0, **{f"l{i}": v for i, v in outs.items() if hasattr(v, "shape")}},
    out / f"{pt.stem}_golden.safetensors",
)
json.dump({"names": m.model.names, "stride": m.model.stride.tolist()}, open(out / "meta.json", "w"))

r = m.predict(str(out / "bus.jpg"), conf=0.2, iou=0.45, verbose=False)[0]
dets = [
    {"class": int(c), "score": float(s), "box": [round(v, 2) for v in xyxy]}
    for c, s, xyxy in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist())
]
json.dump(dets, open(out / "bus_v13_python.json", "w"), indent=1)
print(f"meta + golden + {len(dets)} bus dets written")
