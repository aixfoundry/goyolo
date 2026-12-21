#!/usr/bin/env python3
"""Independent PyTorch transcription of yolov1.cfg for goyolo's parity gate.

Consumes the same darknet weight file as the Go v1 package (identical layer
order), forwards a fixed random input, and stores input/output plus
drill-down tensors (first conv, local, fc input) as safetensors.

Usage: python3 tools/export_v1_golden.py -w yolov1_synth.weights -o yolov1_golden.safetensors
"""
import argparse
import struct

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

CONVS = [
    (64, 7, 2), (192, 3, 1),
    (128, 1, 1), (256, 3, 1), (256, 1, 1), (512, 3, 1),
    (256, 1, 1), (512, 3, 1), (256, 1, 1), (512, 3, 1),
    (256, 1, 1), (512, 3, 1), (256, 1, 1), (512, 3, 1),
    (512, 1, 1), (1024, 3, 1),
    (512, 1, 1), (1024, 3, 1), (512, 1, 1), (1024, 3, 1),
    (1024, 3, 1), (1024, 3, 2), (1024, 3, 1), (1024, 3, 1),
]
LOCAL_LOC, LOCAL_C, LOCAL_K, LOCAL_IN = 49, 256, 3, 1024
FC_IN, FC_OUT = 12544, 1715
POOL_AFTER = {0, 1, 5, 15}


class DarknetV1(torch.nn.Module):
    def __init__(self, w):
        super().__init__()
        self.w = w

    def forward(self, x, collect):
        w = self.w
        cin = 3
        cur = 0
        conv1_out = None
        for i, (out_c, k, s) in enumerate(CONVS):
            n = 4 * out_c
            biases = torch.from_numpy(w[cur : cur + out_c].copy()); cur += out_c
            scales = torch.from_numpy(w[cur : cur + out_c].copy()); cur += out_c
            mean = torch.from_numpy(w[cur : cur + out_c].copy()); cur += out_c
            var = torch.from_numpy(w[cur : cur + out_c].copy()); cur += out_c
            nw = out_c * cin * k * k
            weight = torch.from_numpy(w[cur : cur + nw].copy()).reshape(out_c, cin, k, k); cur += nw
            x = F.conv2d(x, weight, stride=s, padding=k // 2)
            x = F.batch_norm(x, mean, var, weight=scales, bias=biases, training=False, eps=1e-5)
            x = F.leaky_relu(x, 0.1)
            if i == 0:
                conv1_out = x.clone()
            if i in POOL_AFTER:
                x = F.max_pool2d(x, 2, 2)
            cin = out_c
        n = LOCAL_C
        biases = torch.from_numpy(w[cur : cur + n].copy()); cur += n
        nw = LOCAL_LOC * LOCAL_C * LOCAL_K * LOCAL_K * LOCAL_IN
        lw = torch.from_numpy(w[cur : cur + nw].copy()).reshape(LOCAL_LOC, LOCAL_C, LOCAL_K * LOCAL_K * LOCAL_IN); cur += nw
        col = F.unfold(x, LOCAL_K, padding=1)  # [B, 9216, 196]
        local = torch.einsum("bkv,vkm->bmv", col, lw.transpose(1, 2)).reshape(-1, LOCAL_C, 7, 7) + biases.view(1, -1, 1, 1)
        local = F.leaky_relu(local, 0.1)
        local_out = local.clone()
        n = FC_OUT
        fb = torch.from_numpy(w[cur : cur + n].copy()); cur += n
        fw = torch.from_numpy(w[cur : cur + FC_IN * FC_OUT].copy()).reshape(FC_IN, FC_OUT); cur += FC_IN * FC_OUT
        fc_in = local.flatten(1)
        y = fc_in @ fw + fb
        collect.update(conv1=conv1_out, local_out=local_out, fc_in=fc_in, output=y)
        return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-w", required=True)
    ap.add_argument("-o", required=True)
    args = ap.parse_args()

    raw = np.fromfile(args.w, dtype=np.float32)
    w = raw[4:].copy()  # skip the 16-byte header (3 int32 + int32 seen)

    torch.manual_seed(42)
    x = torch.randn(1, 3, 448, 448)
    collect = {"input": x}
    y = DarknetV1(w)(x, collect)
    print(f"output: {tuple(y.shape)}")
    save_file({k: v.contiguous() for k, v in collect.items()}, args.o)


if __name__ == "__main__":
    main()
