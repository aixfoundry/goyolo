# goyolo

YOLO 家族的纯 Go 实现聚合库，基于 [gotorch](../gotorch)（零第三方依赖、纯 Go 张量库）。
覆盖 v1–v13 与最新的 v26 共 14 个版本，每个版本带真权重数值 parity 门禁与检测配对测试。
各版本以包名组织：`v1/`、`v3/`、`v8/`、…；共享的块库、图 runner、权重加载、NMS、
letterbox 预处理在根包 `goyolo`。

推理权重托管在 Hugging Face：[aixfoundry/goyolo](https://huggingface.co/aixfoundry/goyolo)。

## 结构

```
goyolo/          # 共享块库：Conv/Bottleneck/C2f/C3/C3k2/C3k/SPPF/C2PSA/Detect/DFL、
                 # 图 runner、LoadStateTensors（按 ultralytics 参数名加载）、NMS、letterbox
v1/              # YOLOv1（darknet cfg 转写；24 conv + [local] + connected）
v2/              # YOLOv2（darknet-19 + [reorg] passthrough + [region] 解码，VOC 20 类）
v3/              # YOLOv3u（darknet-53 骨架 + anchor-free 头）装配 + 权重加载
v4/              # YOLOv4（AlexeyAB cfg 解析装配：CSPDarknet53 mish + SPP + PANet +
                 # 3×[yolo] 头）
v5/              # YOLOv5 n/s/m/l/x（u 变体，anchor-free 头）装配 + 权重加载
v6/              # YOLOv6-n（meituan 0.4.0：EfficientRep 部署融合 + Rep-BiFPAN + 解耦头）
v7/              # YOLOv7（WongKinYiu v0.1：E-ELAN 表驱动装配 + SPPCSPC +
                 # RepConv 融合 + anchor 头）
v8/              # YOLOv8 n/s/m/l/x 装配 + 权重加载
v9/              # YOLOv9-t（ELAN-GELAN：RepNCSPELAN4 + AConv + SPPELAN）装配 + 权重加载
v10/             # YOLOv10（SCDown + C2fCIB/CIB + PSA + one2one light head）装配 + 权重加载
v11/             # YOLO11 n/s/m/l/x（C3k2/C2PSA/DWConv 头）装配 + 权重加载
v12/             # YOLO12 n/s/m/l/x（A2C2f 面注意力：AAttn/ABlock + C3k 阶段）装配 + 权重加载
v13/             # YOLOv13 n/s/l/x（iMoonLab：DSConv/DSC3k2 轻量块 + 超图 HyperACE +
                 # FullPAD 门控隧道 + 分离 qk/v 面注意力 A2C2f）装配 + 权重加载
v26/             # YOLO26 n/s/m/l/x（v11 拓扑 + SPPF 变体 + attn-C3k2 P5 + 无 DFL 头，
                 # reg_max=1 直接回归）装配 + 权重加载
cmd/predict/       # CLI：单图推理 + 计时（v3–v13/v26 吃 safetensors，v1/v2/v4 吃 safetensors（darknet .weights 仍兼容））
cmd/eval/        # COCO 子集批量推理，导出 COCO results json
cmd/train/       # 训练 CLI：goyolo-train -model v8n -data <yolo 格式> -epochs 50
                 #（全部 14 个版本：v3u/v5nu/v8n/s/m/v9t 单头 + v10n/v26n E2E 双头 +
                 # v1/v2/v4/v6/v7 各自损失转写；flip 增强、warmup+线性 lr、SGD
                 # momentum、checkpoint 续训；v1 冻结 BN、nc 需匹配权重的类别数）
cmd/bench/       # 计时基准 CLI：-device cpu|gpu × infer|train，全版本单步计时
cmd/convert/     # darknet .weights → safetensors 转换（内置逐位验证）
cmd/probetrain/  # 图化训练验收 harness（合成探针任务：param 更新 + loss 口径）
train/           # 训练栈：全部版本的损失转写（gotorch autograd 可微）+ YOLO 格式
                 # 数据集 + Trainer + 共享门禁 runner——v8 系 DetectionLoss
                 #（TaskAlignedAssigner + BCE/CIoU/DFL/L1）、v1/v2 darknet SSE、
                 # v4 yolo_layer.c CIoU、v6 meituan ComputeLoss（TAL+VFL+GIoU+DFL）、
                 # v7 ComputeLoss（CIoU + tobj BCE×balance）
docs/            # 算法图解：每个版本的架构动图（SVG/SMIL），见 docs/README.md
tools/           # fetch_weights.sh（从 HF 拉取全部权重）、export_weights.py、
                 # eval_map.py、make_v1+v2_weights.py、export_v1+v2+v4+v6+v7_golden.py、
                 # export_train_gate.py（v8 系训练 parity 导出）、
                 # export_v6/v7_train_gate.py（钉定头 fp64 训练 parity 导出）
```

块与参数命名镜像 ultralytics 检查点（`0.conv.weight`、`22.cv2.0.0.conv.weight`），
因此导出的 safetensors 按名字直接装入，架构漂移会硬报错。

## 快速开始

```bash
# 1) 下载权重到 testdata/（全部或按版本）
tools/fetch_weights.sh               # 全部 14 个版本
tools/fetch_weights.sh v7 v8         # 指定版本

# 国内直连（无需代理）
export HF_ENDPOINT=https://hf-mirror.com && tools/fetch_weights.sh

# 2) 推理
go run ./cmd/predict -model v8 -weights testdata/yolov8n.safetensors -image bus.jpg
```

等价的手动方式：

```bash
hf download aixfoundry/goyolo v7/yolov7.safetensors --local-dir testdata
# 或
curl -L -o testdata/yolov7.safetensors \
  https://huggingface.co/aixfoundry/goyolo/resolve/main/v7/yolov7.safetensors
```

CLI 各版本示例：

```bash
# safetensors 版本（v3/v5/v6/v7/v8/v9/v10/v11/v12/v13/v26）
go run ./cmd/predict -model v7 -weights testdata/yolov7.safetensors -image bus.jpg
go run ./cmd/predict -model v6 -weights testdata/yolov6n.safetensors -image bus.jpg
go run ./cmd/predict -model v26 -weights testdata/yolo26n.safetensors -image bus.jpg
go run ./cmd/predict -model v13 -weights testdata/yolov13n.safetensors -image bus.jpg

# darknet 权重版本（v1/v2/v4）
go run ./cmd/predict -model v4 -weights testdata/yolov4.safetensors -image dog.jpg
go run ./cmd/predict -model v2 -weights testdata/yolov2.safetensors -image dog.jpg
```

在 Go 中：

```go
import (
    "github.com/aixfoundry/goyolo"
    "github.com/aixfoundry/goyolo/v7"
)

m, _ := v7.Load[float32]("testdata/yolov7.safetensors")
m.Train(false)
x, letterbox, _ := goyolo.LoadImageTensor("bus.jpg", 640)
y, _ := m.Forward(x)
dets := v7.NmsSort(v7.DecodeRows(y, 0.25), 0.45)
for _, d := range dets {
    x1, y1, x2, y2 := letterbox.ScaleRect(d)
}
```

### 自行导出权重

`export_weights.py` 从 ultralytics `.pt` 产出三件套：`<name>.safetensors`（权重）、
`golden.safetensors`（固定输入 + 逐层输出，数值 parity 参照）、`meta.json`
（类别名与 strides）。这些文件不入库（.gitignore），由脚本再生：

```bash
python3 tools/export_weights.py yolov8n.pt       # ultralytics 家族（v3u/v5/v8–v12）
python3 tools/export_v26_golden.py yolo26n.pt    # v26（需 ultralytics >= 8.4，剥 one2one 头）
python3 tools/export_v13_golden.py yolov13n.pt   # v13（需 iMoonLab/yolov13 checkout 在 sys.path）
python3 tools/export_v6_golden.py -w yolov6n.pt  # v6（需 meituan/YOLOv6 在 sys.path）
python3 tools/export_v7_golden.py -w yolov7.pt   # v7（需 WongKinYiu/yolov7 在 sys.path）
```

## 性能（batch=1，fp32）

> 全版本五方矩阵（gotorch cpu/simd/GPU + torch cpu/cuda，14 版本 × 推理/
> 训练单步，batch=2）见 [docs/bench_matrix.md](docs/bench_matrix.md)。最新结论：GPU
> 推理/训练 **14/14 全通**，gotorch GPU 训练单步 0.07–3.4s（v2 72ms →
> v7 3.2s），对 torch cuda best 约 1.5–30× 差距（decode 未融合 + 共享机
> 背景负载）；v8n/v10n 10ep COCO128 **收敛级训练对比**（mosaic 全程开启
> 双侧对齐口径：v8n goyolo 权重交叉验证 0.747/0.571 与 torch 基线
> 0.748/0.565 打平；v10n 0.709/0.529 vs 0.754/0.570，残差见归因）同
> 文档"训练收敛对比"章节。

YOLOv7/v3u/v4/v1 前向延迟（本机 32 线程）：

| 版本 | 默认构建 | `GOEXPERIMENT=simd` |
|---|---|---|
| YOLOv7 @640 | 2.2s | 1.2s |
| YOLOv3u @640 | 4.5s | 1.8s |
| YOLOv4 @608 | 4.2s | 2.5s |
| YOLOv1 @448 | 0.89s | 0.32s |
| v8/v9/v10/v11/v12/v13/v26-n @640 | 0.4–1.1s | — |

decode + NMS 约 2.5ms。PyTorch CPU（oneDNN，4 线程）在同机约快 2–4×——差距来自
FMA 与打包微内核；gotorch 的位级 parity 契约（RNE mul/add 分离、严格左折累加）是
换取位级可复现结果的代价。

yolov8n 对照基线：

| 配置 | 延迟 | 相对 |
|---|---|---|
| PyTorch GPU（GTX 970） | 9.1ms | 1× |
| PyTorch CPU（torch 2.4） | 30ms | 3.3× |
| gotorch CPU（GOEXPERIMENT=simd） | 648ms | 21× |
| gotorch CPU（默认构建） | 875ms | 29× |

定位：纯 Go 零依赖部署（嵌入 Go 服务、无 Python 环境），不是 GPU 实时检测的替代。

## 测试

```bash
go test ./...
```

权重缺失的测试自动 skip；`tools/fetch_weights.sh` 下载后全部启用。

- **Golden parity**（`TestGoldenV1`…`TestGoldenYolo12n` / `Yolo13n` / `Yolo26n`，全版本）：逐层对照
  PyTorch 参考实现输出，torch.testing 风格 allclose（atol 1e-2 / rtol 2e-2）。
  v1/v2 的合成权重门禁由 `tools/make_v1_weights.py` / `make_v2_weights.py`
  再生（同结构、数值随机的 darknet 格式权重）。
- **真实权重 parity**（`TestGoldenV1Real` / `TestGoldenV2Real` / `TestGoldenV4Real`
  等）：同样的门禁跑在官方发布的权重上。
- **检测配对**（`TestBusJpgParity` / `TestDogJpgDarknetParity`，v1/v2/v4/v6/v7/
  v8/v9/v10/v12/v13/v26）：端到端 parity——letterbox → 前向 → 解码 → NMS → 坐标还原，
  与参考实现（ultralytics 预测框：分数 ≤0.02、框 ≤5px；v1/v2/v4 与 darknet 二进制
  按类别 + 中心距配对）必须逐框对上，无漏检、无多检。
- `TestPostProcessNMS` / `TestIou`：NMS/IoU 单元测试。
- **训练管线**（`TestFitSmoke`）：合成数据集 → YOLO 格式加载 → 方形 letterbox →
  flip 增强 → TAL loss → SGD（momentum/weight decay）→ checkpoint 续训，
  单批过拟合验证 loss 7.9→2.0。
- **训练 parity**（v3u / v5nu / v8n / v9t / v10n / v11n / v12n / v26n，`train.RunGate`/`RunGateE2E` 共享 runner）：官方权重、
  2×640 合成批、v8DetectionLoss（TaskAlignedAssigner + BCE/CIoU/DFL）train 模式
  多步 SGD 与 PyTorch 对比——step-0 全部梯度（逐张量 L2 范数 rtol 2e-2 + 绝对
  下限 1e-4）、step-0 更新后全部权重/缓冲（atol 1e-3 / rtol 1e-2）、step-0/1
  loss 分项（atol 1e-2 / rtol 2e-2）、头输出梯度单独钉死 ≤1e-4、最终权重
  （max |Δ| ≤ 3e-3）。step-1 起 lr 降为 1e-4：lr 0.01 下轨迹混沌（torch 对
  ±1e-4 初始扰动同样完全发散），step ≥2 的 loss/梯度只报告不设门。
  v8n 用独立等价门禁（lr 0.01 全程，权重 max |Δ| ≤ 5e-2）。
  v10n/v26n 走 E2E 双头门禁：E2ELoss（one2many topk10 ×0.8 + one2one
  topk7/topk2=1 ×0.2，one2one 分支跑在 detach 特征上），v26n 另有 reg_max=1
  的 L1 box 分支，初始权重用含 one2one 分支的全量检查点导出
  （`{tag}_train_init.safetensors`）。大核版本按各自内核噪声底设门
  （v9t：grad 单元素 7.7% 相对、冻结权重偏差 ~0.023，前向经
  TestLayerBisect 逐层钉死 ≤7e-4）。参考由 `tools/export_train_gate.py`
  导出（需 ultralytics >= 8.4 venv），fixture 走 `tools/fetch_weights.sh
  v3train/v5train/v8train/v9train/v10train/v11train/v12train/v26train`。
  默认与 `GOEXPERIMENT=simd` 构建均绿。
- **训练 parity——历史版本**（v1 / v2 / v4 / v6 / v7，`train/v*_gate_test.go`）：
  各自损失转写的逐项对比——v1 darknet detection SSE、v2 region SSE、
  v4 yolo_layer.c（SSE 平面 + CIoU）、v6 meituan ComputeLoss（TAL topk13 +
  VarifocalLoss + GIoU + DFL）、v7 ComputeLoss（CIoU + tobj BCE×balance）。
  640² 输入的前向是混沌的 fp32（核噪声逐层复利），因此 v4/v6/v7 采用
  **钉定头设计**：参考在 Go 侧自己的 detached 头输出上以 float64 计算
  （`V4_DUMP=1`/`V6_DUMP=1`/`V7_DUMP=1` → exporter `-heads`），loss 分项与
  loss-only 反传逐元素对比；v6 参考全程 fp64（fp32 混合精度反向与其自身
  有限差分不一致，已实证）。训练路径的前向由 eval golden 与共享 trainer
  覆盖，每个门禁附 3 步真实 SGD smoke（loss 值只报告不设门）。v1/v2 前向
  混沌可控，走完整 step-0 梯度/状态/最终权重门禁。
  训练步基准（`BenchmarkV8TrainStep320`/`BenchmarkV6TrainStep640`，
  b.Loop）守护共享热路径：conv 反向样本循环并行化后 v8n 320² 单步
  5.92→2.54s、v6n 640² 单步 12.83→5.23s（7950X 32 核）。

### mAP parity（300 张 COCO val 子集，conf=0.001/iou=0.7/max_det=300）

| 模型 | 引擎 | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|
| yolov8n | ultralytics | 0.5736 | 0.4133 |
| yolov8n | goyolo | 0.5788 | 0.4164 |
| yolo11n | ultralytics | 0.5824 | 0.4330 |
| yolo11n | goyolo | 0.5848 | 0.4324 |
| yolov3u | ultralytics | 0.7245 | 0.5633 |
| yolov3u | goyolo | 0.7132 | 0.5549 |

差异 ~0.3pp，在 resize 核差异范围内。复现：

```bash
# 1) 下载子集（标注 zip 的 instances_val2017.json + 前 300 张 val 图）
# 2) go run ./cmd/eval -weights yolov8n.safetensors -model v8 \
#      -images testdata/coco/images -anns testdata/coco/instances_val2017.json \
#      -out testdata/coco/go_v8n_dets.json
# 3) python3 tools/eval_map.py -anns ... -images ... -go-dets ... -weights yolov8n.pt
```

## 约定

- goyolo 依赖已发布的 gotorch 模块（go.mod `require github.com/aixfoundry/gotorch`），
  gotorch 侧零特例改动。
- 每个版本包只做「配置表 + 块组装」；块复用根包，避免跨版本重复实现。
- `package v8` 风格命名（模块名已含 yolo，不写 yolovN）。
- bus.jpg / dog.jpg 来自 ultralytics assets 与 COCO，仅作测试夹具。

## License

goyolo and gotorch are licensed under the **MIT + NO CLAUDE License
(MITNC-1.0)** — see [LICENSE](LICENSE). Claude and other Excluded Parties as
defined in the license are granted no rights to this software.

The model weight files keep their upstream licenses (GPL-3.0 / AGPL-3.0 —
see the upstream repositories linked in the structure list above); they are
referenced here solely for pure-Go inference.
