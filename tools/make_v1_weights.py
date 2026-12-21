#!/usr/bin/env python3
"""Synthesize a format-correct darknet yolov1.weights file.

The official pjreddie.com download is dead; the parity gate only needs a
deterministic weight stream in the correct binary layout (header + floats
in cfg order), which both the PyTorch golden transcription and the Go
implementation consume identically.

Usage: python3 tools/make_v1_weights.py [out=path]
"""
import struct
import sys

import numpy as np

CONVS = [
    (64, 7, 2), (192, 3, 1),
    (128, 1, 1), (256, 3, 1), (256, 1, 1), (512, 3, 1),
    (256, 1, 1), (512, 3, 1), (256, 1, 1), (512, 3, 1), (256, 1, 1), (512, 3, 1), (256, 1, 1), (512, 3, 1),
    (512, 1, 1), (1024, 3, 1),
    (512, 1, 1), (1024, 3, 1), (512, 1, 1), (1024, 3, 1),
    (1024, 3, 1), (1024, 3, 2), (1024, 3, 1), (1024, 3, 1),
]
LOCAL_LOC, LOCAL_C, LOCAL_K, LOCAL_IN = 49, 256, 3, 1024
FC_IN, FC_OUT = 12544, 1715

out = sys.argv[1] if len(sys.argv) > 1 else "yolov1_synth.weights"
rng = np.random.default_rng(42)
total = 0
with open(out, "wb") as f:
    f.write(struct.pack("<3ii", 0, 1, 0, 1))  # major=0 minor=1 revision=0 seen(int32)
    cin = 3
    for out_c, k, _ in CONVS:
        f.write((rng.standard_normal(out_c, dtype=np.float32) * 0.02).tobytes())      # biases
        f.write((1 + rng.standard_normal(out_c, dtype=np.float32) * 0.02).tobytes())  # scales
        f.write((rng.standard_normal(out_c, dtype=np.float32) * 0.02).tobytes())      # mean
        f.write((0.5 + np.abs(rng.standard_normal(out_c, dtype=np.float32))).tobytes())  # var > 0
        f.write((rng.standard_normal(cin * out_c * k * k, dtype=np.float32) * 0.05).tobytes())
        total += 4 * out_c + cin * out_c * k * k
        cin = out_c
    n = LOCAL_LOC * LOCAL_C + LOCAL_LOC * LOCAL_C * LOCAL_K * LOCAL_K * LOCAL_IN
    blk = rng.standard_normal(n, dtype=np.float32) * 0.05
    for i in range(0, n, 32_000_000):  # write in chunks, avoid 1.8GB bytes copy
        f.write(blk[i : i + 32_000_000].tobytes())
    total += n
    n = FC_OUT + FC_IN * FC_OUT
    f.write((rng.standard_normal(n, dtype=np.float32) * 0.05).tobytes())
    total += n
print(f"{out}: {total} floats, header 16 bytes")
