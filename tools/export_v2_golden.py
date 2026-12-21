#!/usr/bin/env python3
"""Independent PyTorch transcription of yolov2-voc.cfg for goyolo's parity gate.

Same weight file, same fixed random input; reorg transcribed from
reorg_cpu's channel-interleave ordering. Rows follow darknet's model
indexing (pools are rows), mirroring the Go v2 Forward exactly.

Usage: python3 tools/export_v2_golden.py -w yolov2-voc_synth.weights -o yolov2_golden.safetensors
"""
import argparse

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

# row → (out_c, k, s, cin); rows not listed are maxpools (1, 3, 7, 11, 17),
# route (25, 28) or reorg (27).
CONVS = {
    0: (32, 3, 1, 3),
    2: (64, 3, 1, 32),
    4: (128, 3, 1, 64),
    5: (64, 1, 1, 128),
    6: (128, 3, 1, 64),
    8: (256, 3, 1, 128),
    9: (128, 1, 1, 256),
    10: (256, 3, 1, 128),
    12: (512, 3, 1, 256),
    13: (256, 1, 1, 512),
    14: (512, 3, 1, 256),
    15: (256, 1, 1, 512),
    16: (512, 3, 1, 256),
    18: (1024, 3, 1, 512),
    19: (512, 1, 1, 1024),
    20: (1024, 3, 1, 512),
    21: (512, 1, 1, 1024),
    22: (1024, 3, 1, 512),
    23: (1024, 3, 1, 1024),
    24: (1024, 3, 1, 1024),
    26: (64, 1, 1, 512),   # on the route -9 passthrough
    29: (1024, 3, 1, 1280),  # on route -1,-4 (reorg 256 + row 24 1024)
    30: (125, 1, 1, 1024),
}
ROWS = 31
REORG_STRIDE = 2


def reorg(x):
    """darknet reorg_cpu: out[b, k%oc, j*s+off/s, i*s+off%s] = in[b, k, j, i]."""
    b, c, h, w = x.shape
    oc = c // (REORG_STRIDE * REORG_STRIDE)
    g = x.reshape(b, REORG_STRIDE * REORG_STRIDE, oc, h, w)  # k = off*oc + c2
    g = g.permute(0, 2, 1, 3, 4).contiguous()  # [b, oc, off, c2, h, w]
    out = torch.zeros(b, oc, h * REORG_STRIDE, w * REORG_STRIDE, dtype=x.dtype)  # [oc, hs, ws] flat = darknet order
    for off in range(REORG_STRIDE * REORG_STRIDE):
        offh, offw = off // REORG_STRIDE, off % REORG_STRIDE
        out[:, :, offh::REORG_STRIDE, offw::REORG_STRIDE] = g[:, :, off, :, :]
    return out.contiguous().view(b, c * REORG_STRIDE * REORG_STRIDE, h // REORG_STRIDE, w // REORG_STRIDE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-w", required=True)
    ap.add_argument("-o", required=True)
    args = ap.parse_args()

    raw = np.fromfile(args.w, dtype=np.float32)
    w = raw[4:].copy()  # skip the 16-byte header (3 int32 + int32 seen)

    torch.manual_seed(42)
    x = torch.randn(1, 3, 416, 416)
    collect = {"input": x}
    rows = [None] * ROWS
    cur = 0
    y = x
    for r in range(ROWS):
        if r not in CONVS:
            if r in (1, 3, 7, 11, 17):
                y = F.max_pool2d(y, 2, 2)
            elif r == 25:
                y = rows[16]  # route -9 passthrough
            elif r == 27:
                pass          # reorg handled below
            elif r == 28:
                y = torch.cat([rows[27], rows[24]], 1)  # route -1,-4
            rows[r] = y
            continue
        out_c, k, s, cin = CONVS[r]
        nw = cin * out_c * k * k
        weight = torch.from_numpy(w[cur : cur + nw].copy()).reshape(out_c, cin, k, k); cur += nw
        if r == 30:
            fb = torch.from_numpy(w[cur : cur + out_c].copy()); cur += out_c
            y = F.conv2d(y, weight, bias=fb, stride=s, padding=k // 2)
            rows[r] = y
            continue
        biases = torch.from_numpy(w[cur : cur + out_c].copy()); cur += out_c
        scales = torch.from_numpy(w[cur : cur + out_c].copy()); cur += out_c
        mean = torch.from_numpy(w[cur : cur + out_c].copy()); cur += out_c
        var = torch.from_numpy(w[cur : cur + out_c].copy()); cur += out_c
        y = F.conv2d(y, weight, stride=s, padding=k // 2)
        y = F.batch_norm(y, mean, var, weight=scales, bias=biases, training=False, eps=1e-5)
        y = F.leaky_relu(y, 0.1)
        if r == 0:
            collect["conv1"] = y.clone()
        if r == 16:
            pass
        if r == 25:
            y = rows[16]  # route -9 passthrough
        if r == 26:
            collect["reorg_in"] = y.clone()
            y = reorg(y)
            collect["reorg_out"] = y.clone()
        if r == 27:
            y = torch.cat([rows[26], rows[24]], 1)
            collect["fc_in"] = y.clone()
        rows[r] = y
    print(f"output: {tuple(y.shape)}")
    collect["output"] = y
    save_file({k: v.contiguous() for k, v in collect.items()}, args.o)


if __name__ == "__main__":
    main()
