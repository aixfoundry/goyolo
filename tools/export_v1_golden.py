#!/usr/bin/env python3
"""Independent PyTorch transcription of yolov1.cfg for goyolo's parity gate.

Consumes the same darknet weight file as the Go v1 package (identical layer
order), forwards a fixed random input, and stores input/output plus drill-down
tensors as safetensors.

Usage: python3 tools/export_v1_golden.py -w yolov1_synth.weights -o yolov1_golden.safetensors
"""
import argparse

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

# mirrors yolov1.cfg: (out, k, s); pools after convs 0, 1, 5, 15
CONVS = [
    (64, 7, 2), (192, 3, 1),
    (128, 1, 1), (256, 3, 1), (256, 1, 1), (512, 3, 1),
    (256, 1, 1), (512, 3, 1), (256, 1, 1), (512, 3, 1), (256, 1, 1), (512, 3, 1), (256, 1, 1), (512, 3, 1),
    (512, 1, 1), (1024, 3, 1),
    (512, 1, 1), (1024, 3, 1), (512, 1, 1), (1024, 3, 1),
    (1024, 3, 1), (1024, 3, 2), (1024, 3, 1), (1024, 3, 1),
]
POOL_AFTER = {0, 1, 5, 15}
LOCAL_LOC, LOCAL_C, LOCAL_K, LOCAL_IN = 49, 256, 3, 1024
FC_IN = 12544


def local_layer(x, w, cur):
    nb = LOCAL_LOC * LOCAL_C  # darknet local biases are per location per channel
    biases = torch.from_numpy(w[cur : cur + nb].copy()).reshape(LOCAL_C, LOCAL_LOC); cur += nb
    nw = LOCAL_LOC * LOCAL_C * LOCAL_K * LOCAL_K * LOCAL_IN
    lw = torch.from_numpy(w[cur : cur + nw].copy()).reshape(LOCAL_LOC, LOCAL_C, LOCAL_K * LOCAL_K * LOCAL_IN); cur += nw
    col = F.unfold(x, LOCAL_K, padding=1)  # [B, 9216, 49]
    local = torch.einsum("bkv,vkm->bmv", col, lw.transpose(1, 2))  # [B, C, loc]
    local = local + biases.view(1, LOCAL_C, LOCAL_LOC)
    return F.leaky_relu(local.reshape(-1, LOCAL_C, 7, 7), 0.1), cur  # CHW: darknet output layout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-w", required=True)
    ap.add_argument("-o", required=True)
    ap.add_argument("-num", type=int, default=3, help="[detection] num: 3 for repo cfg, 2 for released weights")
    args = ap.parse_args()

    raw = np.fromfile(args.w, dtype=np.float32)
    major, minor = (int(v) for v in raw[:2].view(np.int32))  # version fields are int32
    skip = 5 if (major * 10 + minor >= 2 and major < 1000 and minor < 1000) else 4  # seen is size_t on >=0.2
    w = raw[skip:].copy()

    torch.manual_seed(42)
    x = torch.randn(1, 3, 448, 448)
    collect = {"input": x}
    cur = 0
    y = x
    cin = 3
    for i, (out_c, k, s) in enumerate(CONVS):
        biases = torch.from_numpy(w[cur : cur + out_c].copy()); cur += out_c
        scales = torch.from_numpy(w[cur : cur + out_c].copy()); cur += out_c
        mean = torch.from_numpy(w[cur : cur + out_c].copy()); cur += out_c
        var = torch.from_numpy(w[cur : cur + out_c].copy()); cur += out_c
        nw = out_c * cin * k * k
        weight = torch.from_numpy(w[cur : cur + nw].copy()).reshape(out_c, cin, k, k); cur += nw
        y = F.conv2d(y, weight, stride=s, padding=k // 2)
        y = F.batch_norm(y, mean, var, weight=scales, bias=biases, training=False, eps=1e-5)
        y = F.leaky_relu(y, 0.1)
        if i in POOL_AFTER:
            y = F.max_pool2d(y, 2, 2)
        collect[f"l{i}"] = y.clone()
        print(f"  l{i}: {tuple(y.shape)}")
        cin = out_c
    y, cur = local_layer(y, w, cur)
    collect["local"] = y.clone()
    FC_OUT = 49 * (20 + args.num * 5)
    n = FC_OUT
    fb = torch.from_numpy(w[cur : cur + n].copy()); cur += n
    fw = torch.from_numpy(w[cur : cur + FC_IN * FC_OUT].copy()).reshape(FC_OUT, FC_IN); cur += FC_IN * FC_OUT  # darknet [out, in]
    fc_in = y.flatten(1)
    y = fc_in @ fw.t() + fb
    collect["fc_in"] = fc_in.clone()
    collect["output"] = y
    print(f"output: {tuple(y.shape)}")
    save_file({k: v.contiguous() for k, v in collect.items()}, args.o)


if __name__ == "__main__":
    main()
