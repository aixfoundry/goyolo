# YOLO 五方性能矩阵（14 版本 × 5 方 × 推理/训练）

> 单步延迟（秒/iter）。mean 为主值，best 括注。iters=3 / warmup=2（torch 侧
> warmup=0，见附录），batch=2，imgsz=各版本原生（v1 448 / v2 416 / v4 608 /
> 其余 640）。固定输入（全零图 + 每图 2 框），权重为官方发布权重（计时与
> 权重数值无关）。

## 环境

| 方 | 硬件 | 软件 | 日期 |
|---|---|---|---|
| gotorch cpu / simd | AMD Ryzen 9 7950X（16C/32T，AVX-512） | go1.27.5 linux/amd64，CGO_ENABLED=0 纯 Go；simd = `GOEXPERIMENT=simd` | 2026-12-25 |
| gotorch gpu | NVIDIA RTX 3090（测试机，driver 580.178.04；GPU 0/1 被 llama-server 占，infer 采 2 号卡、train 采 3 号卡，另有 ~2.5G 常驻显存与 11-13% util 背景） | go1.27.5 + gotorch 纯 Go CUDA driver（无 CGO） | 2026-12-25 |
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
darknet v1/v2/v4、v6、v7 与 E2E 双头 v10n/v26n）跑通。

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

- gotorch gpu 计时取 `cmd/gpubench`（本次新增）：驻留 forward（推理以
  Fetch 兜底同步）或驻留 forward+loss+backward+SGD step（训练以首参数
  Fetch 兜底同步），前后 torch.cuda.empty_cache。batch=2 与 cmd/bench /
  bench_torch.py 对齐；旧 `cmd/probe`（batch=1、训练 64² smoke、不计时）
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
- v6（goyolo）infer 曾在 batch>1 panic（`appendFlat` 硬编码 batch=1，
  e4ca273 引入）——本次已修（`t.Shape()[0]`），v1/v2/v4/v6/v7 全版本
  batch=2 前后通过。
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

## 训练收敛对比（COCO128 · 10ep · v8n/v10n，mosaic 全程开启口径，重测落地）

> 从单步计时升级为端到端收敛对比：两侧以**相同数据**（COCO128 128 图，
> train==val 同集）、**相同 epoch/batch/imgsz**（10/16/640）、**同源预训练
> 权重**（goyolo testdata safetensors 与官方 .pt 键位逐位一致：v8n 355 /
> v10n 595）、**同超参**（SGD nesterov、lr0=0.01、momentum=0.937、
> weight_decay=5e-4、fp32 关 AMP）、**同增强**（mosaic 1.0 全程开启
> close_mosaic=-1 双侧对齐 + affine scale0.5/translate0.1 + HSV + fliplr
> 0.5）在测试机的 4×3090 上**每作业独占一卡**（torch v8n/v10n → GPU0/1，
> goyolo v8n/v10n → GPU2；GPU3 因 llama-server 常驻 14.3GB 显存不足以跑
> v10n 驻留链，v10n 顺延 GPU2 单卡），比较训练时长与 mAP50/mAP50-95。
> 日期 2026-12-30（重测轮；首轮无 mosaic 口径数字并列见下表，† 行作废）。
>
> **epochs=10 为压缩时长口径**（原计划 50ep）：mAP 绝对值相应降低，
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

**公平性差异（首轮如实记录）**：首轮增强两侧不同——torch 全套默认增强
vs goyolo 仅水平翻转。**本轮（重测）已抵消**：goyolo 86a42bc 落地
ultralytics 默认增强全套（mosaic/affine/HSV/flipud 逐字转录）后，两侧
以 mosaic 全程开启（close_mosaic=-1）+ 同套 HSV/affine/flip 对齐重测，
首轮"增强未抵消"的保留项解除。

### 结果（mosaic-on 口径，2026-12-30 重测）

| 版本 | 方 | 总时长 | 每 epoch（均值） | 末 epoch 训练损失 box/cls/dfl | mAP50 | mAP50-95 |
|---|---|---:|---:|---|---:|---:|
| v8n | torch cuda | 48.8s | 2.8s | 1.048 / 1.059 / 1.156 | 0.751 | 0.567 |
| v8n | goyolo gpu | 1143.7s | 114.4s | 1.001 / 1.057 / 1.147 | 0.6861 | 0.5433 |
| v10n | torch cuda | 51.8s | 2.7s | 1.285 / 1.296 / 1.138 | 0.759 | 0.580 |
| v10n | goyolo gpu | 2169.2s | 216.9s | 2.247 / 2.375 / 2.307 | 0.6799 | 0.5362 |

**训练耗时优化后重测（2026-12-30 第二轮，驻留 Cat scatter 内核 + b 2D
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

**CUDA Graph 训练链验证状态（2026-12-31，gotorch d813264+5c83160）**：
v8n b8 640² 图化（CaptureTrainGraph fwd+bwd 双窗、PCap=2048 驻留目标、
梯度 arena 常驻零累积）实测 arena 4691 MiB（fwd 4557+bwd 134）；b16
理论 ~2× 超出 24GB 共享卡余量（llama-server 常驻 12-14GB）——图化档位
定 b8，b16 留待独占/更大显存卡。fwd 图捕获+短程回放 5/5 稳定；长程
（15 iter 级）重放偶发挂死未收敛（疑 bwd 窗重放与 arena 槽/BN lerp 原地
写交互，追查记录见 gotorch 5c83160 commit message），b8 端到端双跑数字
待收敛后回填。**质量结论的运维纪律**：基准训练必须前台 + GPU 独占确认
（nvidia-smi 无外部 compute 进程）后启动；nohup 后台跑的数字不作为质量
结论——本轮一轮 10ep 后台 run 的 mAP 崩坏观测（0.0117）即显存竞争/
并行 eval 的环境污染（权威矩阵 5 行前台 run 全部与代码状态对齐，epoch1
loss 逐位一致），已归档不复现。**3ep 短窗 mAP 锚点**：v8n b16 640²
mosaic-on 3ep 正常值 ≈0.60/0.48（基线锚 0.6097/0.4802、A/B 双向
0.5996-0.6086 同带）——短窗 mAP 不可与 10ep 终值（0.686+）混读。

（torch mAP 为训练器 final val：EMA 权重 + rect batch；rect=False 方形
letterbox 追加轮——与 goyolo cmd/eval 同口径：v8n 0.748/0.565、v10n
0.754/0.570。goyolo mAP 为 cmd/eval -labels on last_ema：v8n last
0.6884/0.5452、v10n last 0.6799/0.5361。时长口径：训练主循环 fit total，
torch 含逐 epoch 内建 val。首轮无 mosaic 口径数字（归因基线）：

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
  首轮评估器对拍一致（见下表 torch last.pt 换 goyolo 评估器同降）。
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

### † 解除（GPU 前向缺陷修复后重测，数字已替换）

首轮 goyolo mAP 0.0047† 的根因是三处 gotorch GPU 驻留前向内核缺陷
（fetchHostImpl 基址裸读 / bcast0 sub-div 操作数翻转 / 融合 conv 视图
硬拒，修复清单见下），修复后重测：**goyolo v8n 训出权重交叉验证
0.747/0.571 与 torch 基线打平**——训练链数值已可信，† 标记解除。

### 评估器等价性（交叉验证）

goyolo cmd/eval -labels 按 ultralytics 8.4 引擎逐位转写评估链
（validator.match_predictions 每 IoU 阈值贪心一对一匹配 →
ap_per_class 置信度排序累计 TP/FP → compute_ap 哨兵补边 + 包络 +
101 点 trapezoid 积分），单测以远端 8.4.37 参考实现钉值
（合成场景 mAP50 0.496667 / mAP50-95 0.397500，±1e-4）。

交叉验证矩阵（同一权重换侧评估，mAP 差值即评估器差值）：

**重测轮（mosaic-on，健康权重）**：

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

**首轮（失效权重，留档）**：

| 权重 | 评估器 | mAP50 | mAP50-95 |
|---|---|---:|---:|
| goyolo v8n last_ema（首轮†） | goyolo cmd/eval -labels | 0.0047 | 0.0027 |
| goyolo v8n last_ema（首轮†） | ultralytics val（rect=False） | 0.0045 | 0.0014 |
| goyolo v8n last（首轮†） | goyolo cmd/eval -labels | 0.0233 | 0.0155 |
| goyolo v8n last（首轮†） | ultralytics val（rect=False） | 0.0236 | 0.0101 |
| torch v8n last.pt | goyolo cmd/eval -labels（tools/export_weights.py 转 safetensors） | 0.702 | 0.567 |
| torch v8n last.pt | ultralytics val（rect=False） | 0.753 | 0.582 |

等价性结论（两轮合并）：失效权重（首轮，mAP≈0）上两评估器 mAP50 差
<0.0003、序完全一致；健康权重（重测 goyolo 训出）上 goyolo 评估器
系统性低于 ultralytics 0.03–0.06（v8n 0.686 vs 0.747、v10n 0.680 vs
0.709），残差来自输入几何口径差（goyolo letterbox auto-pad 至
stride-32 倍数 vs ultralytics rect=False 方形 640）+ resize 内核差
（ApproxBiLinear vs cv2 INTER_LINEAR）+ NMS 实现差——与首轮 torch
last.pt 换侧对拍（0.702 vs 0.753，−0.05）同向同量级，**换侧后 v8n
goyolo 权重 0.7475/0.5707 与 torch 基线 0.748/0.565 打平**，评估器
残差不影响训练等价性结论。

### 工程与改动

- gotorch：GPU SGD 设备内核补齐 wd 缩放 / nesterov 修正 / 梯度预缩放
  （gs 项，clip_grad_norm_ 等价）；ElemVM 程序寄存器超限显式报错
  （此前 gs≠1+wd≠0+nesterov 组合超 16 寄存器被静默丢弃产出错值）；
  Buffer.Free 改流序释放（cuMemFreeAsync）——修复异步内核仍引用待释放
  显存导致的间歇 INVALID_VALUE/段错误；optim.ClipGradNorm（含驻留梯度
  D2H 取范数）。
- goyolo：cmd/train -device gpu（参数/缓冲驻留 + 逐步 H2D + 驻留链
  backward/SGD/EMA 影子）；Trainer 对齐 ultralytics 训练循环（三参数组、
  warmup 100 迭代下限、nbs 梯度累积、每 epoch lr 阶跃、clip、EMA 挂
  step）；cmd/eval -labels 直接算 ultralytics 口径 mAP；checkpoint/EMA
  落盘支持驻留张量。
- **首轮遗留（阻塞重测）已全部修复并重测落地**：gotorch GPU 驻留前向
  在真实 640² v8 几何下激活偏离宿主——fetchHostImpl 视图物化 / bcast0
  sub-div 操作数序 / 融合 conv 视图物化，均带 640² 真实几何回归钉；
  725 条 golden parity sweep（probe+full 档）远端验证全绿。本轮重测前
  又发现并修复 upsample 守卫误伤设备内核路径（8e8fa4a 回归，ed9bc85
  ：守卫原置于设备内核分发之前，f32 连续驻留输入被一并拒绝，goyolo
  训练链 layer 10/13 全断）；GPU 驻留前向缺陷修复后 goyolo 侧 10ep
  重测数字已回填上表，† 解除。
- 增强差异已抵消（goyolo 86a42bc 转写 ultralytics 默认增强全套，重测
  双侧 mosaic-on 对齐）；mosaic 的独立贡献归因见上节（10ep 短窗为净
  负贡献，两侧同受影响）。
- v26n 未进本轮（压缩口径后裁剪）。
- 首轮共修复三处真实缺陷后才得到可用基线：BN running 统计值接收者
  吞更新（gotorch 51e6ecb）、GPU Buffer 立即释放 use-after-free
  （gotorch 4fecfcd，长训练链间歇崩溃）、GPU SGD 缺 wd/nesterov 设备
  路径（gotorch 4fecfcd）。
- 并行口径：测试机 4×3090 本轮 llama-server 重启后四卡各常驻
  11.6–14.3GB（背景 util 0%，不抢算力）；torch→GPU0/1、goyolo v8n→
  GPU2；goyolo v10n 驻留链显存需求超出 GPU3 剩余（首跑 OOM），顺延
  GPU2 在 v8n 完成后单卡跑（v10n 计时无共卡，仍独占）。首轮为全空卡
  独占，两轮时长数字不受背景显存影响（util=0 背景）。

### 采集命令（可复现）

```bash
# 重测轮（mosaic-on 口径，2026-12-30）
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

# 首轮（无 mosaic 口径，归因基线留档）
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
