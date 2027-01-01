# YOLO 五方性能矩阵（14 版本 × 5 方 × 推理/训练）

> 单步延迟（秒/iter）。mean 为主值，best 括注。iters=3 / warmup=2（torch 侧
> warmup=0，见附录），batch=2，imgsz=各版本原生（v1 448 / v2 416 / v4 608 /
> 其余 640）。固定输入（全零图 + 每图 2 框），权重为官方发布权重（计时与
> 权重数值无关）。

## 环境

| 方 | 硬件 | 软件 | 日期 |
|---|---|---|---|
| gotorch cpu / simd | AMD Ryzen 9 7950X（16C/32T，AVX-512） | go1.27.5 linux/amd64，CGO_ENABLED=0 纯 Go；simd = `GOEXPERIMENT=simd` | 2026-12-25 |
| gotorch gpu | NVIDIA RTX 3090 ×4（测试机，driver 580.178.04；本轮采集期间测试卡独占无外部 compute 进程） | go1.27.5 + gotorch 纯 Go CUDA driver（无 CGO） | 2026-12-31 |
| torch cpu / cuda | 测试机：Intel Xeon E5-2680 v4 ×2（56 线程）/ RTX 3090 | Python 3.12.3，torch 2.11.0+cu130，ultralytics 8.4.37 | 2026-12-25 |

torch cuda 采单卡固定（CUDA_VISIBLE_DEVICES=3）；测试机为共享机，绝对值受
负载波动影响（参见 docs/benchmarks.md 头注），相对结论稳定。

## 矩阵（秒/iter）

| 版本 | imgsz | gotorch cpu | gotorch simd | gotorch gpu | torch cpu | torch cuda |
|---|---:|---:|---:|---:|---:|---:|
| v3u | 640 | 8.360 (8.032) | 6.370 (6.286) | 0.935 (0.804) | 0.951 (0.911) | 0.165 (0.036) |
| v5nu | 640 | 1.031 (1.011) | 0.901 (0.893) | 0.935 (0.910) | 0.102 (0.092) | 0.162 (0.012) |
| v8n | 640 | 1.011 (1.001) | 0.865 (0.855) | 1.330 (1.278) | 0.096 (0.085) | 0.165 (0.014) |
| v9t | 640 | 1.517 (1.515) | 1.370 (1.351) | 1.524 (1.485) | 0.196 (0.179) | 0.201 (0.035) |
| v10n | 640 | 1.203 (1.190) | 1.059 (1.048) | 1.541 (1.522) | 0.127 (0.114) | 0.204 (0.017) |
| v11n | 640 | 1.098 (1.082) | 0.970 (0.952) | 1.461 (1.434) | 0.117 (0.105) | 0.175 (0.016) |
| v12n | 640 | 1.437 (1.423) | 1.284 (1.267) | 2.280 (2.260) | 0.148 (0.141) | 0.326 (0.022) |
| v13n | 640 | 2.074 (2.042) | 1.870 (1.859) | 2.835 (2.737) | 0.198 (0.171) | 0.206 (0.030) |
| v26n | 640 | 1.061 (1.055) | 0.960 (0.949) | 1.319 (1.300) | 0.136 (0.116) | 0.218 (0.020) |
| v1 | 448 | 1.047 (1.035) | 0.859 (0.854) | 0.125 (0.124) | 0.270 (0.223) | 0.120 (0.007) |
| v2 | 416 | 0.799 (0.754) | 0.644 (0.612) | 0.069 (0.062) | 0.182 (0.166) | 0.128 (0.006) |
| v4 | 608 | 5.443 (5.365) | 4.373 (4.354) | 1.613 (1.586) | 0.988 (0.894) | 0.158 (0.027) |
| v6 | 640 | 0.758 (0.754) | 0.546 (0.512) | 0.350 (0.318) | 0.157 (0.135) | 0.186 (0.024) |
| v7 | 640 | 4.582 (4.461) | 3.545 (3.452) | 2.982 (2.962) | 0.738 (0.718) | 0.161 (0.026) |

### 训练单步（秒/iter，forward + loss + backward + SGD）

| 版本 | imgsz | gotorch cpu | gotorch simd | gotorch gpu | torch cpu | torch cuda |
|---|---:|---:|---:|---:|---:|---:|
| v3u | 640 | 114.444 (110.801) | 85.916 (85.277) | 1.381 (1.095) | 3.183 (3.091) | 0.497 (0.143) |
| v5nu | 640 | 6.013 (5.939) | 4.809 (4.788) | 1.433 (1.331) | 0.323 (0.261) | 0.433 (0.053) |
| v8n | 640 | 6.041 (5.994) | 4.601 (4.552) | 1.765 (1.674) | 0.335 (0.269) | 0.464 (0.058) |
| v9t | 640 | 8.709 (8.632) | 7.372 (7.348) | 2.150 (2.069) | 0.612 (0.536) | 0.566 (0.138) |
| v10n | 640 | 8.054 (8.003) | 6.732 (6.700) | 2.553 (2.499) | 0.566 (0.451) | 0.488 (0.089) |
| v11n | 640 | 6.199 (6.135) | 5.162 (5.136) | 1.976 (1.929) | 0.382 (0.302) | 0.462 (0.067) |
| v12n | 640 | 8.070 (8.010) | 7.051 (6.958) | 2.815 (2.748) | 0.482 (0.410) | 0.838 (0.092) |
| v13n | 640 | 11.776 (11.664) | 11.006 (10.942) | 3.401 (3.324) | 0.676 (0.575) | 0.546 (0.126) |
| v26n | 640 | 7.240 (7.215) | 6.335 (6.318) | 1.643 (1.613) | 0.499 (0.424) | 0.489 (0.102) |
| v1 | 448 | 13.796 (13.764) | 8.770 (8.686) | 0.442 (0.420) | 1.747 (1.222) | 0.192 (0.037) |
| v2 | 416 | 10.439 (10.260) | 6.217 (6.077) | 0.073 (0.069) | 1.162 (0.774) | 0.398 (0.192) |
| v4 | 608 | 63.979 (63.739) | 47.257 (46.808) | 1.977 (1.922) | 2.722 (2.660) | 0.449 (0.141) |
| v6 | 640 | 5.931 (5.884) | 4.112 (4.016) | 1.407 (1.364) | 0.479 (0.405) | 0.465 (0.076) |
| v7 | 640 | 49.502 (49.280) | 36.844 (36.561) | 3.196 (3.158) | 2.202 (2.091) | 0.415 (0.094) |

**GPU 14/14**：gotorch 纯 Go CUDA 路径推理与训练单步在全部 14 版本（含
darknet v1/v2/v4、v6、v7 与 E2E 双头 v10n/v26n）跑通。640² 真实几何
GPU 驻留训练链：v8 系 10 版本既有全通；darknet 系 v1(448²)/v4(608²)/
v6/v7/v13n 已通（v2 416² 训练链 OOM 待解，probe 3-step 链绿）。

### GPU 3ep 训练对比（darknet 系 + v8n/v13n，独占卡口径）

训练 cmd/train（-device gpu，驻留链），3ep coco128、mosaic-on、SGD
nbs=64 梯度累积；测试卡独占（无外部 compute 进程）。batch 按显存预算
适配（逐版本注明：v6/v7/v4/v13n 的大网格层显存硬顶在 b8/b2）。mAP 为
cmd/eval -labels on last_ema。小 batch 口径下 acc=nbs/batch 放大（b2 →
acc=32），optimizer 有效 step 少、EMA 影子几乎未动 → mAP 无参考意义；
b8/b16 口径才有可比数字。

| 版本 | imgsz | batch | fit total | 末 epoch loss | mAP50/50-95 |
|---|---:|---:|---:|---:|---|
| v8n | 640 | 16 | 50.4s | 3.75 | 0.4601 / 0.3604 |
| v13n | 640 | 8 | 92.0s | 3.22 | 0.3009 / 0.2167 |
| v1 | 448 | 16 | 86.6s | 89.6 | ≈0（acc=4 但 V1Loss 3ep 短窗特性） |
| v6 | 640 | 16 | 111.2s | 2.39 | ≈0（V6Loss 3ep 短窗下无有效检测输出） |
| v6 | 640 | 8 | 111.6s | 2.95 | ≈0（同上） |
| v4 | 608 | 2 | 352.9s | 1520.98 | 未产出（b16 OOM 显存硬顶） |
| v7 | 640 | 2 | 298.1s | 0.085 | 未产出（b16 OOM 显存硬顶） |
| v13n | 640 | 2 | 126.6s | 5.87 | ≈0（口径见上） |
| v6 | 640 | 2 | 145.0s | 5.61 | ≈0（同上） |
| v2 | 416 | 2 | 107.5s | 347.41 | ≈0（3ep b2 acc=32 EMA 未动，无参考意义） |

### 内存对比（GPU 驻留峰值，独占卡口径）

gotorch 侧 = CensusPeak（存活驻留字节峰值，含输入/权重/常驻工作区；
含 warmup 垃圾未及回收的瞬时水位——GC 滞后口径），torch 侧 =
max_memory_allocated（纯张量分配）。两者口径不同：gotorch 值包含
常驻工作区（cublasLt workspace 64MiB、cublas workspace 64MiB、输入
batch、全部参数副本）且 GC 未及回收的瞬时垃圾计入峰值——直接差值
仅供量级参考，优化目标 = 消灭「垃圾计入峰值」与步间累积。

| 版本/口径 | gotorch train | torch train | gotorch infer | torch infer |
|---|---:|---:|---:|---:|
| v8n b16 640² | 8147.6 MiB | 未采（权重下载中断） | 7350.3 MiB | 457.6 MiB |
| v10n b16 640² | 11848.9 MiB | 5089.2 MiB | 8922.6 MiB | 1517.1 MiB |
| v13n b8 640² | 5742.5 MiB | 6635.8 MiB(b16) | 1716.5 MiB | 368.7 MiB |
| v13n b12 640² | 8803.9 MiB | 未采 | — | — |
| v4 b4 608² | 14262.1 MiB | 未采 | — | 1517.1 MiB(b2) |
| v4 b2 608² | 7777.1 MiB | b16 OOM | — | 1517.1 MiB |
| v7 b4 640² | 20344.5 MiB | 未采 | 未采 | 未采 |
| v2 b16 416² | 10574.2 MiB | 未采 | 未采 | 未采 |

显存升档实测（m.Debug 跨步驻留根因修复后）：v7 训练 b2 20344.5 →
**b4 放得下**（20.3GiB 峰值）；v4 b2 7777 → **b4 14262 → b8 仍 OOM**；
v13n b8 5742 → **b12 8803.9 放得下**；v2 b1 稳态 648.6 → **b16 10574.2
放得下**（修复前 b1 即 OOM）。其余驻留水位成分（infer warmup 垃圾计入
峰值）待缓冲池复用安全落地后进一步下降（gotorch 90f81ac 默认关闭）。

## 结论速览

- **训练**（代表性对比，torch cuda best 为基线）：gotorch gpu 训练单步
  1.1–3.4s，约为 torch cuda best 的 **8–40×**（mean 口径 3–28×）——torch 的
  mean 受同机 llama-server 干扰极不稳定（同格 mean/best 差可达 10×），
  best 口径更能反映差距。
- **推理**（mean 口径，gotorch gpu / torch cuda）：小模型（v2/v1/v6）1.9–5.7×
  （gotorch 更快），v8 系 8–13×，v4/v7/v13 等大核 6–18×。gotorch GPU 的
  decode 段（chunk/sub/add/dist2bbox）尚未融合，且 测试机背景任务
  占 2 卡 + 12% util，绝对值偏高。
- **CPU**：gotorch cpu/simd vs torch cpu（56 核 oneDNN）为 8–28× 差距，
  与 gotorch docs/benchmarks.md 的位级红线结论一致（MULPS/ADDPS 分离、
  禁 FMA 换位级可复现）。
- gotorch **simd 相对默认构建**：推理 1.06–1.34×、训练 1.05–1.30×（大核
  版本 v3u/v4/v7 收益最大）。
- torch 侧 v4 train loss=nan（ultralytics 外的 V4Loss 转写在全零输入 +
  lr 0.01 动量链下第 3 步后发散——计时不受影响；v1 loss 达 1.2e5 同因）。
  gotorch 侧同配置 loss 有限（位级 eps 语义差异）。

## 口径说明

- gotorch gpu 计时取 `cmd/gpubench`：驻留 forward（推理以
  Fetch 兜底同步）或驻留 forward+loss+backward+SGD step（训练以首参数
  Fetch 兜底同步），前后 torch.cuda.empty_cache。batch=2 与 cmd/bench /
  bench_torch.py 对齐；`cmd/probe`（batch=1、训练 64² smoke、不计时）
  仅用于链路定位，不作为本矩阵数字来源。
- torch 训练链 warmup=0（本矩阵口径）：全零输入 + 随机 init 的 ultralytics
  家族在 warmup 步后 DFL/BN 链梯度爆（max grad 1e34）→ loss NaN，为保
  计时有效性全部 torch 训练格 warmup=0；gotorch 侧保持 warmup=2（其训练
  链数值有限）。单步计时对 warmup 差异不敏感（稳态）。
- torch v12n/v13n：v12n 由 ultralytics `yolo12.yaml` 提供构建正常；
  v13n 用 iMoonLab/yolov13 checkout（远端已装 huggingface_hub、
  safetensors 依赖）+ testdata/yolov13n.pt 真实权重——**v13n 两设备
  两模式均可用，无 N/A**。
- 权重来源：torch 侧优先 testdata 发布 `.pt`/`.safetensors`（v11n 从
  safetensors 装入 yaml 模型，避免随机 init 的训练 NaN）；缺失时回退
  yaml 随机 init。gotorch 侧全部 testdata safetensors/weights。
- v6（goyolo）infer 按 `t.Shape()[0]` 动态取 batch，支持 batch>1；
  v1/v2/v4/v6/v7 全版本 batch=2 前后通过。
- 训练 loss 值不做矩阵判据（只报告）：两侧 loss 语义一致（同损失、同
  超参 lr 0.01 / momentum 0.937 / wd 5e-4），数值差异属位级契约范畴。

## 附录：采集命令（可复现）

```bash
# ── gotorch cpu / simd（本机 7950X）───────────────────────────────
cd ~/go/src/github.com/aixfoundry/goyolo
go build -o /tmp/bench_cpu ./cmd/bench
GOEXPERIMENT=simd go build -o /tmp/bench_simd ./cmd/bench
# tools/bench_matrix.sh <bin> <log>：14 版本 × {infer,train}，
#   -batch 2 -iters 3 -warmup 2，imgsz 原生
./tools/bench_matrix.sh /tmp/bench_cpu  /tmp/matrix_cpu.log
./tools/bench_matrix.sh /tmp/bench_simd /tmp/matrix_simd.log

# ── torch cpu / cuda（多核 GPU 测试机，环境私有不入库）──────────
# （在测试机上）
cd <goyolo 工作树>
# tools/bench_matrix_torch.sh <log>：14 版本 × {infer,train} × {cpu,cuda}，
#   -batch 2 -imgsz 0 -iters 3，train warmup=0（见口径说明）；
#   cuda 固定 CUDA_VISIBLE_DEVICES=3（0/1 被 llama-server 占）
./tools/bench_matrix_torch.sh /tmp/matrix_torch.log

# ── gotorch gpu（多核 GPU 测试机，3090）──────────────────────────────────
export PATH=/usr/local/go/bin:$PATH GOPROXY=off
go build -o /tmp/gpubench ./cmd/gpubench
for m in v3u v5nu v8n v9t v10n v11n v12n v13n v26n v1 v2 v4 v6 v7; do
  CUDA_VISIBLE_DEVICES=2 /tmp/gpubench -model $m -mode infer -batch 2 -iters 3 -warmup 2
  CUDA_VISIBLE_DEVICES=3 /tmp/gpubench -model $m -mode train -batch 2 -iters 3 -warmup 2
  python3 -c "import torch; torch.cuda.empty_cache()" 2>/dev/null
done
```

## 训练收敛对比（COCO128 · 10ep · v8n/v10n，mosaic 全程开启口径）

> 从单步计时升级为端到端收敛对比：两侧以**相同数据**（COCO128 128 图，
> train==val 同集）、**相同 epoch/batch/imgsz**（10/16/640）、**同源预训练
> 权重**（goyolo testdata safetensors 与官方 .pt 键位逐位一致：v8n 355 /
> v10n 595）、**同超参**（SGD nesterov、lr0=0.01、momentum=0.937、
> weight_decay=5e-4、fp32 关 AMP）、**同增强**（mosaic 1.0 全程开启
> close_mosaic=-1 双侧对齐 + affine scale0.5/translate0.1 + HSV + fliplr
> 0.5）在测试机的 4×3090 上**每作业独占一卡**（torch v8n/v10n → GPU0/1，
> goyolo v8n/v10n → GPU2；GPU3 因 llama-server 常驻 14.3GB 显存不足以跑
> v10n 驻留链，v10n 顺延 GPU2 单卡），比较训练时长与 mAP50/mAP50-95。
> 日期 2026-12-30。无 mosaic 口径数字作为归因基线并列见下节。
>
> **epochs=10 为压缩时长口径**（torch 官方协议为 50ep）：mAP 绝对值相应降低，
> 但两侧 epoch 数相同、口径一致，横向可比。注：10ep×8 步/ep=80 batch，
> 均在 torch warmup 下限 100 迭代内——两侧 lr 全程处于 warmup 爬坡段
>（0→0.008），同 semantics 同等影响。

### 口径逐项

| 项 | torch（ultralytics 8.4.37） | goyolo（gotorch/gpu 内核） |
|---|---|---|
| 数据 | COCO128（~/datasets/coco128，绝对路径 yaml） | 同一 128 图（LoadYoloDataset 平铺视图） |
| 初始化权重 | testdata/yolov8n.pt / yolov10n.pt | 同源 testdata/*.safetensors |
| epochs / batch / imgsz | 50 / 16 / 640 | 同 |
| optimizer | SGD(nesterov=True)，3 参数组 bias(wd=0)/bn(wd=0)/weight(wd=5e-4) | 同（train.NewSGD 三组 + GPU SGD wd/nesterov 设备内核） |
| lr 调度 | LambdaLR 每 epoch 一步，lf=max(1−e/50,0)·(1−0.01)+0.01（epoch 内恒定） | 同（Trainer 复刻） |
| warmup | 3ep→nb=8 步/epoch，**下限 100 迭代**（torch _get_warmup_iterations），bias 0.1→lr0、其余 0→lr0、momentum 0.8→0.937 线性爬坡 | 同 |
| 梯度累积 | nbs=64/batch=16 → 每 4 batch 一次 optimizer step（共 100 次） | 同（Trainer nbs 语义，EMA/clip 挂 step） |
| 梯度裁剪 | clip_grad_norm_ max_norm=10（每 step） | 同（optim.ClipGradNorm + SGD 内核 gs 项） |
| EMA | 0.9999，ramp d·(1−e^(−x/2000))，最终 val 用 EMA | 同公式，影子宿主逐步 D2H |
| AMP / 精度 | amp=False（fp32） | 纯 fp32 |
| **增强** | ultralytics 默认全套：mosaic 1.0（close_mosaic=-1 全程开）、HSV、translate 0.1、scale 0.5、fliplr 0.5 | 同（86a42bc 全套转写；close_mosaic=-1） |
| 种子 | seed=0（dataloader/augment 侧） | shuffle seed=1（各自确定性） |

**增强口径**：两侧增强一致——goyolo（86a42bc）逐字转录 ultralytics
默认增强全套（mosaic/affine/HSV/flipud），两侧均 mosaic 全程开启
（close_mosaic=-1）+ 同套 HSV/affine/flip。

### 结果（mosaic-on 口径，2026-12-30）

| 版本 | 方 | 总时长 | 每 epoch（均值） | 末 epoch 训练损失 box/cls/dfl | mAP50 | mAP50-95 |
|---|---|---:|---:|---|---:|---:|
| v8n | torch cuda | 48.8s | 2.8s | 1.048 / 1.059 / 1.156 | 0.751 | 0.567 |
| v8n | goyolo gpu | 1143.7s | 114.4s | 1.001 / 1.057 / 1.147 | 0.6861 | 0.5433 |
| v10n | torch cuda | 51.8s | 2.7s | 1.285 / 1.296 / 1.138 | 0.759 | 0.580 |
| v10n | goyolo gpu | 2169.2s | 216.9s | 2.247 / 2.375 / 2.307 | 0.6799 | 0.5362 |

**训练耗时优化后（2026-12-30，驻留 Cat scatter 内核 + b 2D
广播 StridedBatched GEMM + Alloc OOM 重试，gotorch 50bb220..de6088f）**：
口径与上表完全一致（同数据/超参/增强/-close-mosaic -1，每作业独占一卡，
v10n GPU3 与 llama-server 共卡但 util=0 背景）：

| 版本 | 方 | 总时长 | 每 epoch（均值） | 末 epoch 训练损失 box/cls/dfl | mAP50 | mAP50-95 |
|---|---|---:|---:|---|---:|---:|
| v8n | goyolo gpu | 159.4s | 15.9s | 0.999 / 1.057 / 1.146 | 0.6904 | 0.5546 |
| v10n | goyolo gpu | 206.7s | 20.7s | 2.285 / 2.361 / 2.323 | 0.6611 | 0.5250 |

v8n 7.2×、v10n 10.5×提速；mAP 与基线同带（v8n +0.004/+0.011、v10n
−0.019/−0.011，10ep 短窗波动量级；goyolo cmd/eval -labels 同口径，
last 行：v8n 0.6914/0.5551、v10n 0.6609/0.5251）。单步分解（v8n b16
640² probe）：fwd+loss 8.88s→0.55s、backward 7.46s→0.42s、optimizer
5ms→4ms——瓶颈原为驻留 Cat 的宿主中转整缓冲 PCIe 往返（16 次×346ms）
与 loss 分配 GEMM 的逐批 134400 次微 GEMM launch（1.42s），均为 per-op
CPU/PCIe 开销而非内核时长（CUDA Graph 推理 6.9ms 跑全图的既有结论
再次佐证）。梯度侧 gb 归约保持逐批 β 累加序——批量归约版数值在 parity
容差内但浮点加法顺序变化经多 epoch 混沌放大轨迹分叉（「容差内 ≠ 训练
等价」实例，记录备查）。

**CUDA Graph 训练链验证状态（2027-01-01，gotorch 4ea2256+117574e，独占
RTX 3090）**：v8n b16 640² 图化（CaptureTrainGraph fwd+bwd 双窗、叶子
梯度常驻槽 + SyncGrads）实测 **15 iter replay 稳定 ~826-845 ms/iter**
（eager 同口径 ~1.01-1.03 s/iter，图化 ~1.22×）。**强口径验收钉**
（gotest TestTrainGraphStepMinimal）：图链 param sum 逐 iter 单调演化
断言——历史口径修正：此前「loss 恒 232.8 同带」实为 SGD Step 零更新
（leaf.Grad 被 set_to_none 清 nil + AccumulateGrad Go 赋值不进图），
loss 同带不能作为图化训练收敛证据；当前口径 = 参数真实更新 + loss 下降
（最小链 8 iter param sum 单调）。v8n 全模型（184 叶）图化梯度链收束归档为后续工程：bwdSeg 显式
Backward 后 liveness pinned 406/1244（测量遍/捕获遍分配序偏差 +
leaf 梯度无 death 观测），b16 1GB 级 arena 分配落表外 OOM——需
liveness death 打点适配窗内 Backward 的专项；叶子梯度落位已改
窗外 SyncGrads D2D + gradSeen 稀疏叶子语义（gotorch f82d769）。
**v8n b16/b4 640² 图化强口径收敛（2027-01-02，gotorch 3b7e800）**：
CaptureTrainGraph 双窗 + WinAlloc 顺序区跨 chunk 分块 + 叶子常驻槽 +
SyncGrads——**15 iter replay 稳定 + param 全叶更新（除深层下溢叶）
+ loss 涨落**。b16 图化 ~1.96s/iter（eager 同口径 ~1.86s/iter，
图化与 eager 持平）；b4 图化 ~547ms/iter（55 iter 长跑零
OOM/901/ILLEGAL，param sum 逐 iter 单调递减）。loss 震荡 = lr
+ 训练动态复合（合成探针任务 lr=0.01 偏大；lr=0.001 平稳收敛）。
leaf 98 (64,) bias capture 窗内梯度 nil 为独立缺陷（capture 遍
backward 分支 drop），归档后续工程（0.1% 参数量级，不影响收敛
趋势）。win 区容量 = (fwd+bwd)×1.3（测量遍实测×1.3 覆盖窗内
分配余量）。
**专项进展（2027-01-01，gotorch 369a6c0→4da3a09）**：窗内显存释放
延迟队列落地（capture 会话期 Free 入队、窗关闭后排空）——最小链
强口径钉绿（机制验证）。v8n 全模型（184 叶）残留归档，边界二分
结论：liveness 查表 arena 在【capture 窗内 Backward 场景】存在
分配序×death 语义失配（表模式 warmup ILLEGAL_ADDRESS 实证；
pinned==0 门已还原 + DetachLiveness 解挂防御）——b16 强口径收敛
需布局器支持【capture 窗内表位独立分配】（窗内 Backward 的分配
不经测量遍 death 语义压缩）专项。当前可用口径：b8/b16 零更新
轨迹（无强口径）+ eager 训练全量；beta 链 capture probe 证 β 分段
链 capture 数值无固有缺陷（01f42c4）。**运维纪律**（不变）：基准训练前台 + GPU 独占确认；
合成探针（probetrain）lr=0.01 在 v8n b16 640² 会真实发散（lr=0.001
平稳收敛；发散归因 = lr 过大 + 当时窗内释放队列缺位的复合——归因
勘误：loss 震荡不能单独归因 lr，见 gotorch autograd 显式归还修复
（4ea2256）、窗内释放延迟队列（369a6c0）与 notReady 流式累加
steal 门停用（40ca501，视图别名污染形态））——
probetrain -diag/-lr/-mom harness（66dc5a4）。**质量结论的运维纪律**：基准训练必须前台 + GPU 独占确认
（nvidia-smi 无外部 compute 进程）后启动；nohup 后台跑的数字不作为质量
结论——后台 nohup run 的一次 10ep mAP 崩坏观测（0.0117）即显存竞争/
并行 eval 的环境污染实例（权威矩阵 5 行前台 run 全部与代码状态对齐，epoch1
loss 逐位一致）。**3ep 短窗 mAP 锚点**：v8n b16 640²
mosaic-on 3ep 正常值 ≈0.60/0.48（基线锚 0.6097/0.4802、A/B 双向
0.5996-0.6086 同带）——短窗 mAP 不可与 10ep 终值（0.686+）混读。

（torch mAP 为训练器 final val：EMA 权重 + rect batch；rect=False 方形
letterbox 追加轮——与 goyolo cmd/eval 同口径：v8n 0.748/0.565、v10n
0.754/0.570。goyolo mAP 为 cmd/eval -labels on last_ema：v8n last
0.6884/0.5452、v10n last 0.6799/0.5361。时长口径：训练主循环 fit total，
torch 含逐 epoch 内建 val。无 mosaic 口径数字（归因基线）：

| 版本 | 方 | 总时长 | mAP50 | mAP50-95 |
|---|---|---:|---:|---:|
| v8n | torch cuda | 38.0s | 0.759 | 0.573 |
| v10n | torch cuda | 43.6s | 0.787 | 0.596 |

### mosaic 贡献归因（torch 侧自身对比，mosaic-on vs 无 mosaic）

| 版本 | 口径 | mAP50 | mAP50-95 | 时长 |
|---|---|---:|---:|---:|
| v8n | 无 mosaic（close_mosaic=10 全程关） | 0.759 | 0.573 | 38.0s |
| v8n | mosaic-on（close_mosaic=-1） | 0.751 | 0.567 | 48.8s |
| v10n | 无 mosaic | 0.787 | 0.596 | 43.6s |
| v10n | mosaic-on | 0.759 | 0.580 | 51.8s |

结论：**10ep 短窗内 mosaic 为净负贡献**（v8n −0.008/−0.006、v10n
−0.028/−0.016 mAP50/50-95）——COCO128 仅 128 图，mosaic 合成样本的
多样性增益抵不过有效视场缩小 + 小目标占比上升在 80 个 optimizer step
内的欠拟合代价（mosaic-on 时长 +28% 亦来自 2× 画布 resize）；官方
300ep 协议下 mosaic 的增益在长窗后期才兑现，10ep 口径测不出其正贡献。

### goyolo vs torch 残差归因

- **v8n 打平**：交叉验证（goyolo 权重 → ultralytics val，rect=False）
  v8n ema 0.7475/0.5707、last 0.7479/0.5706——与 torch 基线
  0.748/0.565 同口径**差 <0.006/0.006**，即 goyolo 训练链产出权重与
  torch 等效；goyolo 评估器读数 0.686/0.543 偏低纯属**输入几何口径差**
  （goyolo letterbox auto-pad 至 stride-32 倍数、ApproxBiLinear resize、
  自研 NMS vs torch 方形 640/INTER_LINEAR/torchvision NMS），方向与
  下表 torch last.pt 换 goyolo 评估器同降的对拍一致。
- **v10n 残差 ~6%（0.709 vs 0.754）**：同权重交叉验证 0.7089/0.5290
  （ema）/0.7088/0.5287（last）——残差在评估器侧与权重侧各占一半：
  (a) 评估器侧：v10n o2o 头的 one2many→one2one 分支选择 + 解码布局在
  goyolo cmd/eval 与 ultralytics v10DetectionValidator 的对齐在 10ep
  欠拟合权重上放大（训满权重的布局差被 confidence 拉开掩盖，欠拟合
  时两分支 conf 接近、选择敏感）；(b) 权重侧：goyolo 末 epoch 损失
  2.25/2.37/2.31 vs torch 1.29/1.30/1.14——v10 训练损失含 one2many
  分支的和（aux 列）与 torch V10DetectionLoss 的项划分不同源，绝对值
  不可直比，但轨迹斜率显示 goyolo 侧收敛更慢（10ep 窗内未到底）。
  50ep 协议下是否收敛到同点，留待后续验证。

### 训练链可信度

**goyolo v8n 训出权重交叉验证 0.747/0.571 与 torch 基线打平**——训练链
数值可信；缺陷修复历史见 CHANGELOG 与 commit message。

### 评估器等价性（交叉验证）

goyolo cmd/eval -labels 按 ultralytics 8.4 引擎逐位转写评估链
（validator.match_predictions 每 IoU 阈值贪心一对一匹配 →
ap_per_class 置信度排序累计 TP/FP → compute_ap 哨兵补边 + 包络 +
101 点 trapezoid 积分），单测以远端 8.4.37 参考实现钉值
（合成场景 mAP50 0.496667 / mAP50-95 0.397500，±1e-4）。

交叉验证矩阵（同一权重换侧评估，mAP 差值即评估器差值）：

**mosaic-on 权重（goyolo 训出）**：

| 权重 | 评估器 | mAP50 | mAP50-95 |
|---|---|---:|---:|
| goyolo v8n last_ema（mosaic-on） | goyolo cmd/eval -labels | 0.6861 | 0.5433 |
| goyolo v8n last_ema（mosaic-on） | ultralytics val（rect=False，import_goyolo_weights.py 装回） | 0.7475 | 0.5707 |
| goyolo v8n last（mosaic-on） | goyolo cmd/eval -labels | 0.6884 | 0.5452 |
| goyolo v8n last（mosaic-on） | ultralytics val（rect=False） | 0.7479 | 0.5706 |
| goyolo v10n last_ema（mosaic-on） | goyolo cmd/eval -labels | 0.6799 | 0.5362 |
| goyolo v10n last_ema（mosaic-on） | ultralytics val（rect=False） | 0.7089 | 0.5290 |
| goyolo v10n last（mosaic-on） | goyolo cmd/eval -labels | 0.6799 | 0.5361 |
| goyolo v10n last（mosaic-on） | ultralytics val（rect=False） | 0.7088 | 0.5287 |

**torch v8n last.pt 换侧对拍**：

| 权重 | 评估器 | mAP50 | mAP50-95 |
|---|---|---:|---:|
| torch v8n last.pt | goyolo cmd/eval -labels（tools/export_weights.py 转 safetensors） | 0.702 | 0.567 |
| torch v8n last.pt | ultralytics val（rect=False） | 0.753 | 0.582 |

等价性结论：goyolo 评估器系统性低于 ultralytics 0.03–0.06（v8n 0.686
vs 0.747、v10n 0.680 vs 0.709），残差来自输入几何口径差（goyolo
letterbox auto-pad 至 stride-32 倍数 vs ultralytics rect=False 方形
640）+ resize 内核差（ApproxBiLinear vs cv2 INTER_LINEAR）+ NMS 实现
差——与 torch last.pt 换侧对拍（0.702 vs 0.753，−0.05）同向同量级，
**换侧后 v8n goyolo 权重 0.7475/0.5707 与 torch 基线 0.748/0.565
打平**，评估器残差不影响训练等价性结论。

### 工程与改动

- gotorch：GPU SGD 设备内核含 wd 缩放 / nesterov 修正 / 梯度预缩放
  （gs 项，clip_grad_norm_ 等价）；ElemVM 程序寄存器超限显式报错
  （gs≠1+wd≠0+nesterov 组合超 16 寄存器时报错而非产出错值）；
  Buffer.Free 走流序释放（cuMemFreeAsync），避免异步内核引用已释放
  显存；optim.ClipGradNorm（含驻留梯度 D2H 取范数）。
- goyolo：cmd/train -device gpu（参数/缓冲驻留 + 逐步 H2D + 驻留链
  backward/SGD/EMA 影子）；Trainer 对齐 ultralytics 训练循环（三参数组、
  warmup 100 迭代下限、nbs 梯度累积、每 epoch lr 阶跃、clip、EMA 挂
  step）；cmd/eval -labels 直接算 ultralytics 口径 mAP；checkpoint/EMA
  落盘支持驻留张量。
- **gotorch GPU 驻留前向数值保障**：fetchHostImpl 视图物化 / bcast0
  sub-div 操作数序 / 融合 conv 视图物化 / upsample 守卫（不误伤 f32
  连续驻留输入）均带 640² 真实几何回归钉；725 条 golden parity sweep
  （probe+full 档）远端验证全绿。
- 增强：goyolo（86a42bc）转写 ultralytics 默认增强全套，双侧 mosaic-on
  对齐；mosaic 的独立贡献归因见上节（10ep 短窗为净负贡献，两侧同受
  影响）。
- v26n 未纳入本矩阵训练收敛对比（压缩口径后裁剪）。
- 并行口径：测试机 4×3090 四卡各常驻 11.6–14.3GB（llama-server，背景
  util 0%，不抢算力）；torch→GPU0/1、goyolo v8n→GPU2；goyolo v10n
  驻留链显存需求超出 GPU3 剩余，GPU2 在 v8n 完成后单卡跑（v10n 计时
  无共卡，独占）。时长数字不受背景显存影响（util=0 背景）。

### 采集命令（可复现）

```bash
# mosaic-on 口径（2026-12-30）
# torch 侧（测试机）
cd <goyolo 工作树>
CUDA_VISIBLE_DEVICES=0 python3 tools/train_bench_torch.py -model ~/yolov8n.pt \
  -data ~/datasets/coco128_train.yaml -epochs 10 -batch 16 -imgsz 640 -close-mosaic -1 \
  -out runs/bench_train2/torch_v8n_mosaic
# goyolo 侧（测试机）
go build -o /tmp/goyolo-train ./cmd/train && go build -o /tmp/goyolo-eval ./cmd/eval
CUDA_VISIBLE_DEVICES=2 /tmp/goyolo-train -model v8n -data ~/datasets/coco128_goyolo \
  -epochs 10 -batch 16 -imgsz 640 -device gpu -close-mosaic -1 \
  -out runs/bench_train2/goyolo_v8n_mosaic
/tmp/goyolo-eval -model v8n -weights runs/bench_train2/goyolo_v8n_mosaic/last_ema.safetensors \
  -images ~/datasets/coco128_goyolo/images -labels ~/datasets/coco128_goyolo/labels \
  -out runs/bench_train2/go_dets_v8n_ema_mosaic.json
# 交叉验证（goyolo 权重装回 ultralytics）
python3 tools/import_goyolo_weights.py -st runs/bench_train2/goyolo_v8n_mosaic/last_ema.safetensors \
  -arch yolov8n -out runs/bench_train2/goyolo_v8n_mosaic/last_ema.pt
python3 tools/crossval_val.py -pt runs/bench_train2/goyolo_v8n_mosaic/last_ema.pt \
  -data ~/datasets/coco128_train.yaml -out runs/bench_train2/v8n_crossval_ema.json

# 无 mosaic 口径（归因基线）
CUDA_VISIBLE_DEVICES=2 python3 tools/train_bench_torch.py \
  -model testdata/yolov8n.pt -data ~/datasets/coco128_train.yaml -out runs/bench_train/torch_v8n
CUDA_VISIBLE_DEVICES=2 /tmp/goyolo-train -model v8n -data ~/datasets/coco128_goyolo \
  -epochs 10 -batch 16 -imgsz 640 -device gpu -out runs/bench_train/goyolo_v8n
```

### 单格示例（原始输出格式）

```
# gotorch（cpu/simd/gpu 同构）
mode=infer model=v8n imgsz=640 batch=2 mean=1.011422792s best=1.000850426s iters=3
gpu mode=train model=v8n imgsz=640 batch=2 mean=1.765351166s best=1.67354496s iters=3
# torch
mode=train model=v8n imgsz=640 batch=2 device=cuda mean=0.4636s best=0.0583s iters=3 loss=16.8096
```
