#!/usr/bin/env python3
"""Export an ultralytics YOLO checkpoint for goyolo.

Produces next to the .pt file:
  <name>.safetensors  — model.state_dict() (float32, ultralytics key names)
  golden.safetensors  — fixed random input, final output, per-layer outputs
                        (layer-wise numeric parity reference)
  meta.json           — class names and strides

Usage: python3 tools/export_weights.py [yolov8n.pt]
Requires a venv with ultralytics + safetensors:
  pip install ultralytics --extra-index-url https://download.pytorch.org/whl/cpu
"""
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from ultralytics import YOLO

pt = Path(sys.argv[1] if len(sys.argv) > 1 else "yolov8n.pt")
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
print("meta + golden written")
