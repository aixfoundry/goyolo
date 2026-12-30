#!/usr/bin/env python3
"""Independent PyTorch exporter for meituan YOLOv6 checkpoints (v6n etc.).

Loads the released .pt (fp16), manually fuses every RepVGGBlock into a
single 3x3 conv (the upstream switch_to_deploy mis-handles bias-less
ConvModules: conv.bias is None and the branch-fusion adds None), converts
to float32 and exports:
  <name>.safetensors   deployed state_dict (key names preserved)
  <name>_golden.safetensors  fixed random input + backbone/neck feats + output
  bus/dog detections json is produced separately by tools/export_v6_dets.py.

The head runs in eval mode: per level stems/cls_convs/cls_preds (sigmoid),
reg_convs/reg_preds_dist → reshape [b,4,17,l] → softmax → proj_conv → [b,4,l];
boxes = dist2bbox(lt/rb grid units on anchor (i+0.5, j+0.5)) × stride.

Usage: python3 tools/export_v6_golden.py -w yolov6n.pt
Requires the meituan-YOLOv6 checkout on sys.path for unpickling.
"""
import argparse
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



import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

sys.path.insert(0, ref_repo("meituan-YOLOv6", "meituan/YOLOv6"))
from yolov6.layers.common import RepVGGBlock  # noqa: E402


def fuse_repvgg(b):
    """RepVGG fusion that tolerates bias-less ConvModules."""
    t = b.rbr_dense.bn.weight / (b.rbr_dense.bn.running_var + b.rbr_dense.bn.eps).sqrt()
    k = b.rbr_dense.conv.weight * t.view(-1, 1, 1, 1)
    bias = b.rbr_dense.bn.bias - b.rbr_dense.bn.running_mean * b.rbr_dense.bn.weight / (b.rbr_dense.bn.running_var + b.rbr_dense.bn.eps).sqrt()
    if b.rbr_1x1 is not None:
        t1 = b.rbr_1x1.bn.weight / (b.rbr_1x1.bn.running_var + b.rbr_1x1.bn.eps).sqrt()
        k = k + F.pad(b.rbr_1x1.conv.weight * t1.view(-1, 1, 1, 1), [1, 1, 1, 1])
        bias = bias + (b.rbr_1x1.bn.bias - b.rbr_1x1.bn.running_mean * b.rbr_1x1.bn.weight / (b.rbr_1x1.bn.running_var + b.rbr_1x1.bn.eps).sqrt())
    if getattr(b, "rbr_identity", None) is not None:
        idk = torch.zeros_like(k)
        for i in range(k.shape[0]):
            idk[i, i % k.shape[1], 1, 1] = 1.0
        t2 = b.rbr_identity.weight / (b.rbr_identity.running_var + b.rbr_identity.eps).sqrt()
        k = k + idk * t2.view(-1, 1, 1, 1)
        bias = bias + (b.rbr_identity.bias - b.rbr_identity.running_mean * b.rbr_identity.weight / (b.rbr_identity.running_var + b.rbr_identity.eps).sqrt())
    b.rbr_reparam = torch.nn.Conv2d(k.shape[1], k.shape[0], 3,
                                    stride=b.rbr_dense.conv.stride[0], padding=1, bias=True)
    b.rbr_reparam.weight.data = k
    b.rbr_reparam.bias.data = bias
    del b.rbr_dense
    del b.rbr_1x1
    b.rbr_identity = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-w", default="yolov6n.pt")
    ap.add_argument("-o", default=None, help="weights safetensors output (default <stem>.safetensors)")
    ap.add_argument("-g", default=None, help="golden safetensors output")
    args = ap.parse_args()

    ckpt = torch.load(args.w, map_location="cpu", weights_only=False)
    m = ckpt["model"].eval().float()
    for mod in m.modules():
        if isinstance(mod, RepVGGBlock):
            fuse_repvgg(mod)

    sd = {k: v.contiguous() for k, v in m.state_dict().items()}
    out_w = args.o or args.w.rsplit(".", 1)[0] + ".safetensors"
    save_file(sd, out_w)
    print(f"weights: {len(sd)} tensors -> {out_w}")

    blob = {}

    def hook(name):
        def h(mod, inp, outp):
            if isinstance(outp, (list, tuple)):
                for i, t in enumerate(outp):
                    blob[f"{name}{i}"] = t.detach().clone().contiguous()
            else:
                blob[name] = outp.detach().clone().contiguous()
        return h

    m.backbone.register_forward_hook(hook("bb"))
    m.neck.register_forward_hook(hook("nk"))

    torch.manual_seed(0)
    x = torch.randn(1, 3, 640, 640)
    with torch.no_grad():
        y = m(x)
    if isinstance(y, (list, tuple)):
        y = y[0]
    print("output:", tuple(y.shape))
    blob["input"] = x
    blob["output"] = y.detach().clone().contiguous()
    out_g = args.g or args.w.rsplit(".", 1)[0] + "_golden.safetensors"
    save_file(blob, out_g)
    print(f"golden written: {len(blob)} tensors -> {out_g}")


if __name__ == "__main__":
    main()
