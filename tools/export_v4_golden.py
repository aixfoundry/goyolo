#!/usr/bin/env python3
"""Independent PyTorch transcription of AlexeyAB yolov4.cfg for goyolo's
parity gate.

Same weight file, same fixed random input; every cfg section is a row so
darknet's row numbering (route/shortcut relative sources) stays exact.
Convs: darknet pad=1 → k/2 padding; BN transcribed as
scale*(x−mean)/sqrt(var+1e-5)+bias; maxpool: darknet formula
(w+padding−size)/stride+1 with window offset −pad/2 and border clamp
(= torch max_pool2d with padding=(size−1)/2 for the SPP pools).

Usage: python3 tools/export_v4_golden.py -c yolov4.cfg -w yolov4.weights -o yolov4_golden.safetensors
"""
import argparse
import struct

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file


def parse_cfg(path):
    rows = []
    net = {}
    cur = None
    ch = 3  # [net] channels

    def flush():
        nonlocal cur, ch
        if cur is None:
            return
        kind = cur.pop("__kind")
        if kind == "net":
            net.update(cur)
            cur = None
            return
        r = dict(cur)
        r["kind"] = kind
        ch_prev = ch
        if kind == "convolutional":
            r["out"] = int(r["filters"])
            r["k"] = int(r["size"])
            r["s"] = int(r.get("stride", 1))
            r["p"] = r["k"] // 2 if int(r.get("pad", 0)) else int(r.get("padding", 0))
            r["bn"] = int(r.get("batch_normalize", 0)) != 0
            r["act"] = r.get("activation", "linear")
            r["cin"] = ch_prev
            r["ch"] = r["out"]
            ch = r["out"]
        elif kind == "maxpool":
            r["k"] = int(r["size"])
            r["s"] = int(r.get("stride", 1))
            r["p"] = int(r.get("padding", r["k"] - 1))
            r["ch"] = ch_prev
        elif kind == "route":
            idx = [int(v) for v in r["layers"].split(",")]
            r["from"] = idx
            ch = sum(rows[i]["ch"] if i >= 0 else rows[len(rows) + i]["ch"] for i in idx)
            r["ch"] = ch
        elif kind == "upsample":
            r["s"] = int(r.get("stride", 2))
            r["ch"] = ch_prev
        elif kind == "shortcut":
            r["from"] = int(r["from"])
            r["ch"] = ch_prev
        elif kind == "yolo":
            r["mask"] = [int(v) for v in r["mask"].split(",")]
            r["anchors"] = [float(v) for v in r["anchors"].split(",")]
            r["ch"] = ch_prev
        r["ch_prev"] = ch_prev
        rows.append(r)
        cur = None

    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#") or line.startswith(";"):
            continue
        if line.startswith("["):
            flush()
            cur = {"__kind": line.strip("[]")}
            continue
        if cur is None:
            continue
        k, _, v = line.partition("=")
        cur[k.strip()] = v.strip()
    flush()
    return rows, int(net["width"]), int(net["height"])


def load_weights(path, rows):
    with open(path, "rb") as f:
        major, minor, _rev = struct.unpack("3i", f.read(12))
        if major * 10 + minor >= 2 and major < 1000 and minor < 1000:
            f.read(8)  # size_t seen
        else:
            f.read(4)  # int32 seen
        st = np.fromfile(f, dtype=np.float32)
    cur = 0

    def take(n):
        nonlocal cur
        assert cur + n <= len(st), f"weights exhausted at {cur} (want {n})"
        s = st[cur:cur + n]
        cur += n
        return s

    params = []
    for i, r in enumerate(rows):
        if r["kind"] != "convolutional":
            continue
        n = r["out"]
        if r["bn"]:
            p = {
                "bias": torch.from_numpy(take(n).copy()),
                "scale": torch.from_numpy(take(n).copy()),
                "mean": torch.from_numpy(take(n).copy()),
                "var": torch.from_numpy(take(n).copy()),
            }
        else:
            p = {"bias": torch.from_numpy(take(n).copy())}
        w = take(r["cin"] * r["out"] * r["k"] * r["k"])
        p["weight"] = torch.from_numpy(w.reshape(r["out"], r["cin"], r["k"], r["k"]).copy())
        params.append(p)
    assert cur == len(st), f"{len(st) - cur} unconsumed weight values"
    return params


def forward(x, rows, params):
    outs = []
    ci = 0
    cur = x
    for i, r in enumerate(rows):
        k = r["kind"]
        if k == "convolutional":
            p = params[ci]
            cur = F.conv2d(cur, p["weight"], stride=r["s"], padding=r["p"])
            if r["bn"]:
                s4 = p["scale"].view(1, -1, 1, 1)
                b4 = p["bias"].view(1, -1, 1, 1)
                m4 = p["mean"].view(1, -1, 1, 1)
                v4 = p["var"].view(1, -1, 1, 1)
                cur = s4 * (cur - m4) / torch.sqrt(v4 + 1e-5) + b4
            else:
                cur = cur + p["bias"].view(1, -1, 1, 1)
            if r["act"] == "mish":
                cur = cur * torch.tanh(F.softplus(cur))
            elif r["act"] == "leaky":
                cur = F.leaky_relu(cur, 0.1)
            ci += 1
        elif k == "maxpool":
            cur = F.max_pool2d(cur, r["k"], r["s"], padding=r["p"] // 2)
        elif k == "route":
            srcs = [outs[i + f] if f < 0 else outs[f] for f in r["from"]]
            cur = torch.cat(srcs, 1) if len(srcs) > 1 else srcs[0]
        elif k == "upsample":
            cur = F.interpolate(cur, scale_factor=float(r["s"]), mode="nearest")
        elif k == "shortcut":
            cur = outs[i - 1] + outs[i + r["from"]]
        elif k == "yolo":
            pass  # passthrough
        outs.append(cur)
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", default="yolov4.cfg")
    ap.add_argument("-w", default="yolov4.weights")
    ap.add_argument("-o", default="yolov4_golden.safetensors")
    args = ap.parse_args()

    rows, w, h = parse_cfg(args.c)
    print(f"cfg: {len(rows)} rows, net {w}x{h}")
    params = load_weights(args.w, rows)

    torch.manual_seed(0)
    x = torch.randn(1, 3, h, w)
    with torch.no_grad():
        outs = forward(x, rows, params)
    print(f"final row: {tuple(outs[-1].shape)}")

    blob = {"input": x, "output": outs[-1]}
    for i, t in enumerate(outs):
        blob[f"l{i}"] = t.detach().clone().contiguous()
    save_file(blob, args.o)
    print(f"golden written: {len(outs)} rows")


if __name__ == "__main__":
    main()
