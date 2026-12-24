#!/bin/bash
# bench_matrix_torch.sh — torch 侧五方矩阵采集（远端 56 核 python3 + 3090）。
# 用法: ./bench_matrix_torch.sh <log>   （在 goyolo 仓库根运行）
# 14 版本 × {infer,train} × {cpu,cuda}，batch=2，imgsz=原生（-imgsz 0），iters=3。
set -u
LOG=${1:?output log}
MODELS="v3u v5nu v8n v9t v10n v11n v12n v13n v26n v1 v2 v4 v6 v7"
: > "$LOG"
for dev in cpu cuda; do
  for m in $MODELS; do
    for mode in infer train; do
      echo "=== $dev $mode $m $(date +%H:%M:%S)" >> "$LOG"
      # GPU 0/1 被 llama-server 占（21G/19G），2/3 也各有 ~2.5G 残留；
      # v4@608 train 峰值 ~22G 会 OOM → 只用 3 号卡并接受已用基线
      if [ "$dev" = cuda ]; then
        CUDA_VISIBLE_DEVICES=3 timeout 900 python3 tools/bench_torch.py \
          -mode "$mode" -model "$m" -device cuda -batch 2 -imgsz 0 -iters 3 -warmup 0 \
          >> "$LOG" 2>&1
        python3 -c "import torch; torch.cuda.empty_cache()" 2>/dev/null
      else
        timeout 1800 python3 tools/bench_torch.py \
          -mode "$mode" -model "$m" -device cpu -batch 2 -imgsz 0 -iters 3 -warmup 0 \
          >> "$LOG" 2>&1
      fi
    done
  done
done
grep -cE "^mode=" "$LOG"
