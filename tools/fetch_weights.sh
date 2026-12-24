#!/usr/bin/env bash
# fetch_weights.sh — 下载 goyolo 全部推理权重（Hugging Face: aixfoundry/goyolo）
# 到 testdata/，文件名与各版本 Load/CLI 的默认路径一致。
#
# 用法：
#   tools/fetch_weights.sh              # 下载全部
#   tools/fetch_weights.sh v7 v1        # 只下载指定版本
#
# 网络：
#   默认走 huggingface.co（需要代理时先 export https_proxy=...）。
#   国内直连可切换镜像（无需代理）：
#     export HF_ENDPOINT=https://hf-mirror.com
set -euo pipefail

ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
REPO="aixfoundry/goyolo"
DIR="$(cd "$(dirname "$0")/.." && pwd)/testdata"
mkdir -p "$DIR"

# HF 仓库路径 -> 本地 testdata 文件名（版本 -> 文件映射）
declare -A FILES=(
  [v1]="v1/yolov1_golden.safetensors testdata/yolov1_golden.safetensors|v1/yolov1_real_golden.safetensors testdata/yolov1_real_golden.safetensors|v1/yolov1.safetensors testdata/yolov1.safetensors"
  [v2]="v2/yolov2_golden.safetensors testdata/yolov2_golden.safetensors|v2/yolov2_real_golden.safetensors testdata/yolov2_real_golden.safetensors|v2/yolov2-voc.safetensors testdata/yolov2-voc.safetensors"
  [v3]="v3/yolov3u_golden.safetensors testdata/yolov3u_golden.safetensors|v3/yolov3u.safetensors testdata/yolov3u.safetensors"
  [v4]="v4/yolov4_golden.safetensors testdata/yolov4_golden.safetensors|v4/yolov4.safetensors testdata/yolov4.safetensors"
  [v5]="v5/yolov5nu_golden.safetensors testdata/yolov5nu_golden.safetensors|v5/yolov5nu.safetensors testdata/yolov5nu.safetensors"
  [v6]="v6/yolov6n_golden.safetensors testdata/yolov6n_golden.safetensors|v6/yolov6n.safetensors testdata/yolov6n.safetensors"
  [v7]="v7/yolov7_golden.safetensors testdata/yolov7_golden.safetensors|v7/yolov7.safetensors testdata/yolov7.safetensors"
  [v8]="v8/yolov8n_golden.safetensors testdata/yolov8n_golden.safetensors|v8/yolov8n.safetensors testdata/yolov8n.safetensors"
  [v8train]="train/yolov8n_train_gate.safetensors|train/yolov8n_train_step0.safetensors|train/yolov8n_train_grads.safetensors|train/yolov8n_head_grads.safetensors"
  [v11train]="train/yolo11n_train_gate.safetensors|train/yolo11n_train_step0.safetensors|train/yolo11n_train_grads.safetensors|train/yolo11n_train_grads1.safetensors|train/yolo11n_train_grads2.safetensors|train/yolo11n_head_grads.safetensors"
  [v12train]="train/yolo12n_train_gate.safetensors|train/yolo12n_train_step0.safetensors|train/yolo12n_train_grads.safetensors|train/yolo12n_train_grads1.safetensors|train/yolo12n_train_grads2.safetensors|train/yolo12n_head_grads.safetensors"
  [v10train]="train/yolov10n_train_gate.safetensors|train/yolov10n_train_step0.safetensors|train/yolov10n_train_grads.safetensors|train/yolov10n_train_grads1.safetensors|train/yolov10n_train_grads2.safetensors|train/yolov10n_head_grads.safetensors"
  [v5train]="train/yolov5nu_train_gate.safetensors|train/yolov5nu_train_init.safetensors|train/yolov5nu_train_step0.safetensors|train/yolov5nu_train_grads.safetensors|train/yolov5nu_train_grads1.safetensors|train/yolov5nu_train_grads2.safetensors|train/yolov5nu_head_grads.safetensors"
  [v3train]="train/yolov3u_train_gate.safetensors|train/yolov3u_train_init.safetensors|train/yolov3u_train_step0.safetensors|train/yolov3u_train_grads.safetensors|train/yolov3u_train_grads1.safetensors|train/yolov3u_train_grads2.safetensors|train/yolov3u_head_grads.safetensors"
  [v9train]="train/yolov9t_train_gate.safetensors|train/yolov9t_train_init.safetensors|train/yolov9t_train_step0.safetensors|train/yolov9t_train_grads.safetensors|train/yolov9t_train_grads1.safetensors|train/yolov9t_train_grads2.safetensors|train/yolov9t_head_grads.safetensors"
  [v26train]="train/yolo26n_train_gate.safetensors|train/yolo26n_train_init.safetensors|train/yolo26n_train_step0.safetensors|train/yolo26n_train_grads.safetensors|train/yolo26n_train_grads1.safetensors|train/yolo26n_train_grads2.safetensors|train/yolo26n_head_grads.safetensors"
  [v1train]="train/yolov1_train_gate.safetensors|train/yolov1_train_golden.json|train/yolov1_train_grads.safetensors|train/yolov1_train_step0.safetensors|train/yolov1_head_grads.safetensors"
  [v2train]="train/yolov2_train_gate.safetensors|train/yolov2_train_golden.json|train/yolov2_train_grads.safetensors|train/yolov2_train_step0.safetensors|train/yolov2_head_grads.safetensors"
  [v4train]="train/yolov4_train_gate.safetensors|train/yolov4_train_golden.json|train/yolov4_train_grads.safetensors|train/yolov4_train_step0.safetensors|train/yolov4_head_grads.safetensors"
  [v6train]="train/yolov6_train_golden.json|train/yolov6_head_grads.safetensors|train/yolov6_train_gate.safetensors"
  [v7train]="train/yolov7_train_golden.json|train/yolov7_head_grads.safetensors|train/yolov7_train_gate.safetensors"
  [v9]="v9/yolov9t_golden.safetensors testdata/yolov9t_golden.safetensors|v9/yolov9t.safetensors testdata/yolov9t.safetensors"
  [v10]="v10/yolov10n_golden.safetensors testdata/yolov10n_golden.safetensors|v10/yolov10n.safetensors testdata/yolov10n.safetensors"
  [v11]="v11/yolo11n_golden.safetensors testdata/yolo11n_golden.safetensors|v11/c2psa_ref.safetensors testdata/c2psa_ref.safetensors|v11/yolo11n.safetensors testdata/yolo11n.safetensors"
  [v12]="v12/yolov12n_golden.safetensors testdata/yolov12n_golden.safetensors|v12/yolov12n.safetensors testdata/yolov12n.safetensors"
  [v26]="v26/yolo26n_golden.safetensors testdata/yolo26n_golden.safetensors|v26/yolo26n.safetensors testdata/yolo26n.safetensors"
  [v13]="v13/yolov13n_golden.safetensors testdata/yolov13n_golden.safetensors|v13/yolov13n.safetensors testdata/yolov13n.safetensors"
)

wanted=("$@")
if [ ${#wanted[@]} -eq 0 ]; then
  wanted=(v1 v2 v3 v4 v5 v6 v7 v8train v8 v9train v9 v10train v10 v11train v11 v12train v12 v13 v3train v5train v26train v26 v1train v2train v4train v6train v7train)
fi

for v in "${wanted[@]}"; do
  pair=${FILES[$v]:-}
  if [ -z "$pair" ]; then
    echo "unknown version: $v (expected v1..v13, v26, v1train/v2train/v3train/v4train/v5train/v6train/v7train/v8train/v9train/v10train/v11train/v12train/v26train)" >&2
    exit 1
  fi
  IFS='|' read -ra entries <<< "$pair"
  for entry in "${entries[@]}"; do
    # 条目格式 "HF路径 [本地相对 testdata 的文件名]"；省略本地名时取 basename
    # （train 分类的历史格式只有 HF 路径）
    read -r rpath lpath <<< "$entry"
    lpath=${lpath#testdata/}
    out="$DIR/${lpath:-$(basename "$rpath")}"
    if [ -s "$out" ]; then
      echo "== $v: 已存在，跳过（重新下载请删除 $out）"
      continue
    fi
    echo "== $v: $rpath -> $out"
    # -C - 断点续传；-f 让 HTTP 错误返回非零
    curl -fsSL -C - --retry 3 -o "$out" "$ENDPOINT/$REPO/resolve/main/$rpath"
  done
done

echo "done. weights in $DIR"
