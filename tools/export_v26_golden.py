#!/usr/bin/env python3
"""Export the ultralytics YOLO26 checkpoint for goyolo.

Produces next to the .pt file:
  yolo26n.safetensors         o2m inference state (one2one training heads
                              and the parameter-free DFL identity dropped)
  yolo26n_golden.safetensors  fixed random input, final output, per-layer
                              outputs (layer-wise numeric parity reference)
  meta.json                   class names and strides
  bus_v26_python.json         ultralytics predict() detections on bus.jpg

Usage: python3 tools/export_v26_golden.py [yolo26n.pt]
Requires ultralytics >= 8.4 (yolo26 support) + safetensors.
"""
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from ultralytics import YOLO

pt = Path(sys.argv[1] if len(sys.argv) > 1 else "yolo26n.pt")
out = pt.parent

m = YOLO(str(pt))
net = m.model.model
sd = {
    k: v.float().contiguous()
    for k, v in net.state_dict().items()
    if not k.startswith("23.one2one_")  # o2m inference path only
}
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
json.dump(dets, open(out / "bus_v26_python.json", "w"), indent=1)
print(f"meta + golden + {len(dets)} bus dets written")
