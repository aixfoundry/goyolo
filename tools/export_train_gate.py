#!/usr/bin/env python3
"""Export a training-parity gate reference for any v8-lineage YOLO checkpoint.

Loads the official .pt, runs 3 SGD steps (batch 2×640 randn seed 0, fixed
synthetic targets) in train mode with v8DetectionLoss, and writes to
testdata/ (tag = checkpoint stem):
  <tag>_train_gate.safetensors  — final float32 state_dict + gate_input
  <tag>_train_golden.json       — per-step (box, cls, dfl) losses
  <tag>_train_grads.safetensors — step-0 parameter gradients
  <tag>_train_step0.safetensors — post-step-0 state_dict
  <tag>_head_grads.safetensors  — loss-only backward on detached head outputs

Usage: python3 tools/export_train_gate.py [yolo11n.pt ...]
Requires the ultralytics >= 8.4 venv (gotorch-py3-ul wrapper).
"""
import json
import os
import sys
from pathlib import Path

# optional: a vendored ultralytics fork on sys.path first (iMoonLab yolov13
# checkpoints pickle classes from their own fork, plain 8.4 cannot load them)
fork = os.environ.get("ULTRALYTICS_FORK", "")
if fork:
    sys.path.insert(0, fork)
FORKED = bool(fork)  # 8.3.x-style forks: train forward returns the raw level list

import torch
from safetensors.torch import save_file
from ultralytics import YOLO
from ultralytics.utils import IterableSimpleNamespace
from ultralytics.utils.loss import v8DetectionLoss
try:  # older forks (iMoonLab yolov13 = 8.3.x) predate E2ELoss
    from ultralytics.utils.loss import E2ELoss
except ImportError:
    E2ELoss = None
from ultralytics.utils.tal import make_anchors, dist2bbox

out = Path(__file__).resolve().parent.parent / "testdata"

for arg in sys.argv[1:]:
    pt = Path(arg)
    tag = pt.stem
    torch.manual_seed(0)
    x = torch.randn(2, 3, 640, 640)

    y = YOLO(str(pt))
    net = y.model
    net.train()
    for p in net.parameters():
        p.requires_grad = True  # checkpoint load freezes params
    net.args = IterableSimpleNamespace(**{**net.args, "box": 7.5, "cls": 0.5, "dfl": 1.5})
    e2e = hasattr(net.model[-1], "one2one_cv2")
    if e2e and E2ELoss is None:
        raise SystemExit("e2e checkpoint requires an ultralytics with E2ELoss")
    loss_fn = E2ELoss(net) if e2e else v8DetectionLoss(net, tal_topk=10)
    # initial full state (deploy exports strip the one2one training branch)
    sd_init = {k: v.float().contiguous() for k, v in net.model.state_dict().items()}
    save_file(sd_init, out / f"{tag}_train_init.safetensors")

    batch = dict(
        batch_idx=torch.tensor([0.0, 0.0, 0.0, 1.0]),
        cls=torch.tensor([5.0, 0.0, 0.0, 0.0]),
        bboxes=torch.tensor([[0.4, 0.5, 0.5, 0.4], [0.2, 0.6, 0.2, 0.5],
                             [0.7, 0.6, 0.15, 0.5], [0.3, 0.5, 0.3, 0.4]]),
    )
    opt = torch.optim.SGD(net.parameters(), lr=0.01, momentum=0.937)

    items = []
    for step in range(3):
        if step == 1:
            # steps 1+ shrink the lr: at 0.01 the trajectory is chaotic under
            # ±1e-3 kernel noise (torch vs itself diverges with a 1e-4
            # initial perturbation), so later gates run in the low-chaos
            # regime while step 0 validates the realistic-magnitude update
            opt.param_groups[0]["lr"] = 1e-4
        preds = net(x)  # train mode returns {boxes, scores, feats} (+ one2one for e2e)
        if step == 0:
            # head-only backward reference on the one2many branch (bisects
            # model vs loss backward); the one2one loss runs detached anyway
            om = preds["one2many"] if e2e else preds
            om_loss = loss_fn.one2many if e2e else loss_fn
            if FORKED:
                # 8.3-style raw list: split each level into detached box/cls
                # leaves; grads concat per level into the [b, c, A] layout Go
                # produces
                box_leaves, cls_leaves = [], []
                for xi in om:
                    bx = xi[:, :64].detach().clone().requires_grad_(True)
                    cs = xi[:, 64:].detach().clone().requires_grad_(True)
                    box_leaves.append(bx)
                    cls_leaves.append(cs)
                raw2 = [torch.cat((bx, cs), 1) for bx, cs in zip(box_leaves, cls_leaves)]
                loss2, _ = om_loss(raw2, batch)
                loss2.sum().backward()
                hb_grad = torch.cat([bx.grad.view(bx.shape[0], 64, -1) for bx in box_leaves], 2)
                hc_grad = torch.cat([cs.grad.view(cs.shape[0], cs.shape[1], -1) for cs in cls_leaves], 2)
                save_file({"head_box_grad": hb_grad, "head_cls_grad": hc_grad},
                          out / f"{tag}_head_grads.safetensors")
            else:
                hb = om["boxes"].detach().clone().requires_grad_(True)
                hs = om["scores"].detach().clone().requires_grad_(True)
                loss2, _ = om_loss({"boxes": hb, "scores": hs, "feats": om["feats"]}, batch)
                loss2.sum().backward()
                save_file({"head_box_grad": hb.grad, "head_cls_grad": hs.grad},
                          out / f"{tag}_head_grads.safetensors")
        loss, detach = loss_fn(preds, batch)
        if not e2e and not FORKED:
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
                       raw_box=float(loss[0]) / 7.5 / b_, raw_cls=float(loss[1]) / 0.5 / b_,
                       raw_dfl=float(loss[2]) / 1.5 / b_)
        else:
            dbg = {}
        if e2e:
            om_d = loss_fn.one2many(preds["one2many"], batch)[1]
            oo_d = loss_fn.one2one(preds["one2one"], batch)[1]
            arr = lambda d: [float(d["box_loss"]), float(d["cls_loss"]),
                             float(d.get("dfl_loss", d.get("l1_loss")))]
            dbg = {"om": arr(om_d), "oo": arr(oo_d)}
        total = loss.sum()
        total.backward()
        grads = {f"grad_{n}": p.grad.float().contiguous()
                 for n, p in net.model.named_parameters() if p.grad is not None}
        save_file(grads, out / f"{tag}_train_grads{step}.safetensors")
        if step == 0:
            import shutil
            shutil.copy(out / f"{tag}_train_grads0.safetensors",
                        out / f"{tag}_train_grads.safetensors")
        opt.step()
        opt.zero_grad()
        if step == 0:
            sd0 = {k: v.float().contiguous() for k, v in net.model.state_dict().items()}
            save_file(sd0, out / f"{tag}_train_step0.safetensors")
        if isinstance(detach, dict):
            d = {k: float(v) for k, v in detach.items()}
            dfl = d.get("dfl_loss", d.get("l1_loss"))  # reg_max=1 heads name it l1_loss
            triple = (d["box_loss"], d["cls_loss"], dfl)
        else:
            triple = tuple(float(v) for v in detach)  # 8.3 forks return the raw [3] tensor
        items.append({"box_loss": triple[0], "cls_loss": triple[1],
                      "dfl_loss": triple[2], "dbg": dbg})
        print(f"{tag} step {step}: {triple} total={float(total):.4f}")

    sd = {"gate_input": x}
    sd.update({k: v.float().contiguous() for k, v in net.model.state_dict().items()})
    save_file(sd, out / f"{tag}_train_gate.safetensors")
    json.dump({"steps": items, "batch": {
        "batch_idx": batch["batch_idx"].tolist(),
        "cls": batch["cls"].tolist(),
        "bboxes": batch["bboxes"].tolist(),
    }}, open(out / f"{tag}_train_golden.json", "w"), indent=1)
    print(f"{tag}: {len(sd)} tensors -> testdata/{tag}_train_gate.safetensors")
