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
    """darknet [reorg] exactly as the reference binary runs it:
    reorg_cpu(..., forward=0) writes out[i + w*(j + h*(k + c*b))] =
    x[w2 + W2*(h2 + H2*(c2 + oc*b))] with c2 = k%oc, off = k//oc,
    w2 = i*s + off%s, h2 = j*s + off//s; the calloc'd view buffer leaves the
    tail zero."""
    b, c, h, w = x.shape
    s_ = REORG_STRIDE
    oc = c // (s_ * s_)
    xv = x.view(b, oc, h * s_, w * s_)
    out = torch.empty(b, c, h, w)
    jj = torch.arange(h) * s_
    ii = torch.arange(w) * s_
    for off in range(s_ * s_):
        out[:, off * oc : (off + 1) * oc] = xv[:, :, jj + off // s_][:, :, :, ii + off % s_]
    n = b * (h // s_) * (w // s_) * (c * s_ * s_)
    flat = torch.cat([out.reshape(b, -1), torch.zeros(b, n - b * c * h * w)], 1)
    return flat.reshape(b, c * s_ * s_, h // s_, w // s_)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-w", required=True)
    ap.add_argument("-o", required=True)
    args = ap.parse_args()

    raw = np.fromfile(args.w, dtype=np.float32)
    major, minor = (int(v) for v in raw[:2].view(np.int32))  # version fields are int32
    skip = 5 if (major * 10 + minor >= 2 and major < 1000 and minor < 1000) else 4  # seen is size_t on >=0.2
    w = raw[skip:].copy()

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
            collect[f"r{r}"] = y.clone()
            continue
        out_c, k, s, cin = CONVS[r]
        biases = torch.from_numpy(w[cur : cur + out_c].copy()); cur += out_c
        if r == 30:
            nw = cin * out_c * k * k
            weight = torch.from_numpy(w[cur : cur + nw].copy()).reshape(out_c, cin, k, k); cur += nw
            y = F.conv2d(y, weight, bias=biases, stride=s, padding=k // 2)
            rows[r] = y
            collect[f"r{r}"] = y.clone()
            continue
        scales = torch.from_numpy(w[cur : cur + out_c].copy()); cur += out_c
        mean = torch.from_numpy(w[cur : cur + out_c].copy()); cur += out_c
        var = torch.from_numpy(w[cur : cur + out_c].copy()); cur += out_c
        nw = cin * out_c * k * k
        weight = torch.from_numpy(w[cur : cur + nw].copy()).reshape(out_c, cin, k, k); cur += nw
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
        collect[f"r{r}"] = y.clone()
    print(f"output: {tuple(y.shape)}")
    collect["output"] = y
    save_file({k: v.contiguous() for k, v in collect.items()}, args.o)


if __name__ == "__main__":
    main()
