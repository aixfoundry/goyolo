#!/usr/bin/env python3
"""Synthesize a format-correct darknet yolov2-voc.weights file (see
make_v1_weights.py for the rationale — the official download is dead).

Each BN conv writes the structured darknet block (biases, scales, running
mean, running variance > 0, weights); the final 125-filter conv is linear.
"""
import struct
import sys

import numpy as np

# darknet row → conv (out, k, s); rows 1,3,7,11,17 are maxpools
CONVS = [
    (32, 3, 1), (64, 3, 1),
    (128, 3, 1), (64, 1, 1), (128, 3, 1),
    (256, 3, 1), (128, 1, 1), (256, 3, 1),
    (512, 3, 1), (256, 1, 1), (512, 3, 1), (256, 1, 1), (512, 3, 1),
    (1024, 3, 1), (512, 1, 1), (1024, 3, 1), (512, 1, 1), (1024, 3, 1), (1024, 3, 1), (1024, 3, 1),
    (64, 1, 1),
    (1024, 3, 1),
    (125, 1, 1),  # linear, no BN; cin = 256(reorg) + 1024(route) = 1280
]
CIN = [3, 32, 64, 128, 64, 128, 256, 128, 256, 512, 256, 512, 256, 512, 1024, 512, 1024, 512, 1024, 1024, 512, 1280, 1024]

out = sys.argv[1] if len(sys.argv) > 1 else "yolov2-voc_synth.weights"
rng = np.random.default_rng(42)
total = 0
with open(out, "wb") as f:
    f.write(struct.pack("<3ii", 0, 1, 0, 1))
    for i, (out_c, k, _) in enumerate(CONVS):
        last = i == len(CONVS) - 1
        cin = CIN[i]
        if last:
            f.write((rng.standard_normal(out_c, dtype=np.float32) * 0.05).tobytes())  # biases
            f.write((rng.standard_normal(cin * out_c * k * k, dtype=np.float32) * 0.05).tobytes())
            total += out_c + cin * out_c * k * k
        else:
            f.write((rng.standard_normal(out_c, dtype=np.float32) * 0.02).tobytes())      # biases
            f.write((1 + rng.standard_normal(out_c, dtype=np.float32) * 0.02).tobytes())  # scales ~ 1
            f.write((rng.standard_normal(out_c, dtype=np.float32) * 0.02).tobytes())      # mean
            f.write((0.5 + np.abs(rng.standard_normal(out_c, dtype=np.float32))).tobytes())  # var > 0
            f.write((rng.standard_normal(cin * out_c * k * k, dtype=np.float32) * 0.05).tobytes())
            total += 4 * out_c + cin * out_c * k * k
print(f"{out}: {total} floats, header 16 bytes")
