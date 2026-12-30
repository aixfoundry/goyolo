#!/usr/bin/env python3
"""Independent PyTorch exporter for WongKinYiu YOLOv7 checkpoints (v0.1).

Fuses the three head RepConv blocks (rbr_dense 3x3 + rbr_1x1 1x1 + SiLU)
into single 3x3 convs, strips the "model." prefix from the state dict and
dumps:
  <name>.safetensors         fused state dict (keys "0.conv.weight", …)
  <name>_golden.safetensors  fixed random input, stage features, output rows
                             [1, 25200, 85] (xywh net px, conf 1, sigmoid cls)

Usage: python3 tools/export_v7_golden.py -w yolov7.pt
Requires the WongKinYiu/yolov7 checkout on sys.path for unpickling.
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



import torch
import torch.nn.functional as F
from safetensors.torch import save_file

sys.path.insert(0, ref_repo("WongKinYiu-yolov7", "WongKinYiu/yolov7"))
from models.common import RepConv  # noqa: E402


def fuse_repconv(rc):
    def fuse(seq):
        w = seq[0].weight
        rm, rv = seq[1].running_mean, seq[1].running_var
        gm, be = seq[1].weight, seq[1].bias
        std = (rv + seq[1].eps).sqrt()
        return w * (gm / std).view(-1, 1, 1, 1), be - rm * gm / std
    k3, b3 = fuse(rc.rbr_dense)
    k1, b1 = fuse(rc.rbr_1x1)
    k = k3 + F.pad(k1, [1, 1, 1, 1])
    b = b3 + b1
    rc.rbr_reparam = torch.nn.Conv2d(k.shape[1], k.shape[0], 3,
                                     stride=rc.rbr_dense[0].stride[0],
                                     padding=1, bias=True)
    rc.rbr_reparam.weight.data = k
    rc.rbr_reparam.bias.data = b
    del rc.rbr_dense
    del rc.rbr_1x1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-w", default="yolov7.pt")
    args = ap.parse_args()

    ckpt = torch.load(args.w, map_location="cpu", weights_only=False)
    m = ckpt["model"].eval().float()
    for mod in m.modules():
        if isinstance(mod, RepConv) and hasattr(mod, "rbr_1x1"):
            fuse_repconv(mod)

    sd = {k[len("model."):]: v.contiguous() for k, v in m.state_dict().items()}
    out_w = args.w.rsplit(".", 1)[0] + ".safetensors"
    save_file(sd, out_w)
    print(f"weights: {len(sd)} tensors -> {out_w}")

    blob = {}

    def hook(name):
        def h(mod, inp, outp):
            o = outp
            if isinstance(o, (list, tuple)):
                o = o[0]
            blob[name] = o.detach().clone().contiguous()
        return h

    for idx, name in ((50, "l50"), (51, "l51"), (54, "l54"), (55, "l55"), (56, "l56"), (62, "l62"), (63, "l63"), (75, "l75"), (87, "l87"), (101, "l101"), (102, "l102"), (103, "l103"), (104, "l104")):
        inner = m.model
        inner[idx].register_forward_hook(hook(name))

    torch.manual_seed(0)
    x = torch.randn(1, 3, 640, 640)
    with torch.no_grad():
        y = m(x)
    if isinstance(y, (list, tuple)):
        y = y[0]
    print("output:", tuple(y.shape))
    blob["input"] = x
    blob["output"] = y.detach().clone().contiguous()
    out_g = args.w.rsplit(".", 1)[0] + "_golden.safetensors"
    save_file(blob, out_g)
    print(f"golden written: {len(blob)} tensors -> {out_g}")


if __name__ == "__main__":
    main()
