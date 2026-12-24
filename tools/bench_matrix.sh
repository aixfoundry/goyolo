#!/bin/bash
# bench_matrix.sh — 五方性能矩阵采集循环（gotorch cpu/simd 本机侧）。
# 用法: ./bench_matrix.sh <bench二进制路径> <输出log>
# 14 版本 × {infer,train}，batch=2，imgsz=各版本原生，iters=3。
set -u
BIN=${1:?bench binary}
LOG=${2:?output log}
ITERS=${ITERS:-3}
WARMUP=${WARMUP:-2}
MODELS="v3u v5nu v8n v9t v10n v11n v12n v13n v26n v1 v2 v4 v6 v7"
: > "$LOG"
for m in $MODELS; do
  for mode in infer train; do
    echo "=== $mode $m $(date +%H:%M:%S)" >> "$LOG"
    "$BIN" -mode "$mode" -model "$m" -batch 2 -iters "$ITERS" -warmup "$WARMUP" >> "$LOG" 2>&1
  done
done
grep -E "^mode=" "$LOG"
