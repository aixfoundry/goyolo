#!/usr/bin/env python3
"""Export the v8 training-parity gate reference.

Loads the official yolov8n.pt, runs 3 SGD steps (batch 2×640 randn seed 0,
fixed synthetic targets) in train mode with v8DetectionLoss, and writes to
testdata/:
  yolov8n_train_gate.safetensors — final float32 state_dict (post-training)
  train_gate_golden.json         — per-step (box, cls, dfl) losses

Usage: python3 tools/export_v8_train_gate.py [yolov8n.pt]
Requires the ultralytics >= 8.4 venv (gotorch-py3-ul wrapper).
"""
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from ultralytics import YOLO
from ultralytics.utils import IterableSimpleNamespace
from ultralytics.utils.loss import v8DetectionLoss

pt = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/opencode/yolov8n.pt")
out = Path(__file__).resolve().parent.parent / "testdata"

torch.manual_seed(0)
x = torch.randn(2, 3, 640, 640)

y = YOLO(str(pt))
net = y.model
net.train()
for p in net.parameters():
    p.requires_grad = True  # checkpoint load freezes params; the trainer unfreezes
net.args = IterableSimpleNamespace(**{**net.args, "box": 7.5, "cls": 0.5, "dfl": 1.5})
loss_fn = v8DetectionLoss(net, tal_topk=10)

# synthetic targets: img_idx, cls, xywh normalized (img0: 3 boxes, img1: 1)
batch = dict(
    batch_idx=torch.tensor([0.0, 0.0, 0.0, 1.0]),
    cls=torch.tensor([5.0, 0.0, 0.0, 0.0]),
    bboxes=torch.tensor([[0.4, 0.5, 0.5, 0.4], [0.2, 0.6, 0.2, 0.5],
                         [0.7, 0.6, 0.15, 0.5], [0.3, 0.5, 0.3, 0.4]]),
)
opt = torch.optim.SGD(net.parameters(), lr=0.01, momentum=0.937)

from ultralytics.utils.tal import make_anchors, dist2bbox

items = []
for step in range(3):
    preds = net(x)  # train mode returns {boxes, scores, feats}
    if step == 0:
        # head-only backward reference: freeze everything, differentiate the
        # raw head outputs alone (bisects model-backward vs loss-backward)
        hb = preds["boxes"].detach().clone().requires_grad_(True)
        hs = preds["scores"].detach().clone().requires_grad_(True)
        loss2, _ = loss_fn({"boxes": hb, "scores": hs, "feats": preds["feats"]}, batch)
        loss2.sum().backward()
        from safetensors.torch import save_file as _sf
        _sf({"head_box_grad": hb.grad, "head_cls_grad": hs.grad},
            out / "yolov8n_head_grads.safetensors")
        loss, detach = loss_fn(preds, batch)
    else:
        loss, detach = loss_fn(preds, batch)
    # assignment diagnostics for Go-side parity debugging
    feats = preds["feats"]
    anchor_points, stride_tensor = make_anchors(feats, loss_fn.stride, 0.5)
    pd = preds["boxes"].permute(0, 2, 1).contiguous()
    ps = preds["scores"].permute(0, 2, 1).contiguous()
    b_, a_, _c = pd.shape
    dd = pd.view(b_, a_, 4, _c // 4).softmax(3).matmul(loss_fn.proj.type(pd.dtype))
    pb = dist2bbox(dd, anchor_points, xywh=False) * stride_tensor
    tcat = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
    tpre = loss_fn.preprocess(tcat, b_, scale_tensor=torch.tensor([640.0, 640.0, 640.0, 640.0]))
    gl, gb = tpre.split((1, 4), 2)
    mg = gb.sum(2, keepdim=True).gt_(0.0)
    _, tb_, tsc, fg, _ = loss_fn.assigner(ps.detach().sigmoid(), pb.detach(),
                                          anchor_points * stride_tensor, gl, gb, mg)
    dbg = dict(fg=int(fg.sum()), ts_sum=float(tsc.sum().clamp(min=1)),
               w_sum=float(tsc[fg.bool()].sum(-1).sum()),
               raw_box=float(loss[0]) / 7.5, raw_cls=float(loss[1]) / 0.5,
               raw_dfl=float(loss[2]) / 1.5)
    total = loss.sum()
    total.backward()
    grads = {f"grad_{n}": p.grad.float().contiguous()
             for n, p in net.model.named_parameters() if p.grad is not None}
    if step == 0:
        save_file(grads, out / "yolov8n_train_grads.safetensors")
    opt.step()
    opt.zero_grad()
    if step == 0:
        sd0 = {k: v.float().contiguous() for k, v in net.model.state_dict().items()}
        save_file(sd0, out / "yolov8n_train_step0.safetensors")
    d = {k: float(v) for k, v in detach.items()}
    items.append({"box_loss": d["box_loss"], "cls_loss": d["cls_loss"], "dfl_loss": d["dfl_loss"], "dbg": dbg})
    print(f"step {step}: {d} total={float(total):.4f}")

sd = {"gate_input": x}
sd.update({k: v.float().contiguous() for k, v in net.model.state_dict().items()})
save_file(sd, out / "yolov8n_train_gate.safetensors")
json.dump({"steps": items, "batch": {
    "batch_idx": batch["batch_idx"].tolist(),
    "cls": batch["cls"].tolist(),
    "bboxes": batch["bboxes"].tolist(),
}}, open(out / "train_gate_golden.json", "w"), indent=1)
print(f"weights: {len(sd)} tensors -> testdata/yolov8n_train_gate.safetensors")
