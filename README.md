# goyolo

YOLO 家族的纯 Go 实现聚合库，基于 [gotorch](../gotorch)（零第三方依赖、纯 Go 张量库）。
各版本以包名组织：`v1/`、`v3/`、`v8/`、…；共享的块库、图 runner、权重加载、NMS、
letterbox 预处理在根包 `goyolo`。

## 结构

```
goyolo/          # 共享块库：Conv/Bottleneck/C2f/C3/C3k2/C3k/SPPF/C2PSA/Detect/DFL、
                 # 图 runner、LoadStateTensors（按 ultralytics 参数名加载）、NMS、letterbox
v8/              # YOLOv8 n/s/m/l/x 装配 + 权重加载
v5/              # YOLOv5 n/s/m/l/x（u 变体，anchor-free 头）装配 + 权重加载
v11/             # YOLO11 n/s/m/l/x（C3k2/C2PSA/DWConv 头）装配 + 权重加载
v3/              # YOLOv3u（darknet-53 骨架 + anchor-free 头）装配 + 权重加载
v6/              # YOLOv6-n（meituan 0.4.0：EfficientRep 部署融合 + Rep-BiFPAN +
                 # 解耦头；真权重 parity + PyTorch 检测配对）
v7/              # YOLOv7（WongKinYiu v0.1：E-ELAN 表驱动装配 + SPPCSPC +
                 # RepConv 融合 + anchor 头；真权重 parity + PyTorch 检测配对）
v9/              # YOLOv9-t（ELAN-GELAN：RepNCSPELAN4 + AConv + SPPELAN）装配 + 权重加载
v10/             # YOLOv10（SCDown + C2fCIB/CIB + PSA + one2one light head）装配 + 权重加载
v12/             # YOLO12 n/s/m/l/x（A2C2f 面注意力：AAttn/ABlock + C3k 阶段）装配 + 权重加载
v4/              # YOLOv4（AlexeyAB cfg 解析装配：CSPDarknet53 mish + SPP + PANet +
                 # 3×[yolo] 头；真权重 parity + 与 darknet 二进制的检测配对）
v1/              # YOLOv1（darknet cfg 转写；24 conv + [local] + connected；
                 # 真权重 parity + 与 darknet 二进制的检测配对）
v2/              # YOLOv2（darknet-19 + [reorg] passthrough + [region] 解码；
                 # 真权重 parity + 与 darknet 二进制的检测配对）
cmd/yolo/        # CLI：单图推理 + 计时（-model v8/v5/v11/v3 用 safetensors，
                 # -model v1/v2 直接吃 darknet .weights）
cmd/eval/        # COCO 子集批量推理，导出 COCO results json
tools/           # export_weights.py / eval_map.py / make_v1+v2_weights.py / export_v1+v2+v4+v6+v7_golden.py
```

块与参数命名镜像 ultralytics 检查点（`0.conv.weight`、`22.cv2.0.0.conv.weight`），
因此导出的 safetensors 按名字直接装入，架构漂移会硬报错。

## 快速开始

```bash
# 1) 导出权重（需要一个装有 ultralytics + safetensors 的 Python 环境）
python3 tools/export_weights.py yolov8n.pt

# 2) 推理
go run ./cmd/yolo -weights yolov8n.safetensors -image bus.jpg
```

`export_weights.py` 产出三件套：`<name>.safetensors`（权重）、`golden.safetensors`
（固定输入 + 逐层输出，数值 parity 参照）、`meta.json`（类别名与 strides）。
这些文件不入库（.gitignore），由脚本再生。

### darknet 时代的权重（v1 / v2）

`-model v1` / `-model v2` 直接消费 darknet `.weights` 文件，走 darknet 自己的
letterbox 预处理、region/detection 解码与 per-class NMS：

```bash
go run ./cmd/yolo -model v2 -weights testdata/yolov2-voc.weights -image dog.jpg
# dog 0.908 / car 0.866 / bicycle 0.819 —— 与 darknet 二进制一致

YOLOv4（AlexeyAB 官方权重）：

```bash
go run ./cmd/yolo -model v4 -weights testdata/yolov4.weights -image dog.jpg
# dog 0.979 / bicycle 0.943 / truck 0.937 —— 与 darknet 二进制一致
```

YOLOv9-t / YOLOv10 / YOLO12 / YOLOv6-n / YOLOv7（权重导出后）：

```bash
python3 tools/export_weights.py testdata/yolov9t.pt
python3 tools/export_weights.py yolov10n.pt
python3 tools/export_weights.py testdata/yolov12n.pt
python3 tools/export_v6_golden.py -w testdata/yolov6n.pt   # 需 meituan/YOLOv6 在 sys.path
python3 tools/export_v7_golden.py -w testdata/yolov7.pt    # 需 WongKinYiu/yolov7 在 sys.path
go run ./cmd/yolo -model v9  -weights testdata/yolov9t.safetensors  -image bus.jpg
go run ./cmd/yolo -model v10 -weights yolov10n.safetensors          -image bus.jpg
go run ./cmd/yolo -model v12 -weights testdata/yolov12n.safetensors -image bus.jpg
go run ./cmd/yolo -model v6  -weights testdata/yolov6n.safetensors  -image bus.jpg
go run ./cmd/yolo -model v7  -weights testdata/yolov7.safetensors   -image bus.jpg
```

权重下载：全部 12 个版本的推理权重托管在 Hugging Face
[aixfoundry/goyolo](https://huggingface.co/aixfoundry/goyolo)（含 v1/v2/v4 的
darknet 权重；v1/v2 官方源已下线，仓库内为其 Wayback Machine 快照的留存）：

```bash
tools/fetch_weights.sh            # 全部下载到 testdata/
tools/fetch_weights.sh v7 v8      # 只下载指定版本

# 国内直连（无需代理）：
export HF_ENDPOINT=https://hf-mirror.com && tools/fetch_weights.sh
```

或用 hf CLI / 直接 URL：

```bash
hf download aixfoundry/goyolo v7/yolov7.safetensors --local-dir testdata
curl -L -o testdata/yolov7.safetensors \
  https://huggingface.co/aixfoundry/goyolo/resolve/main/v7/yolov7.safetensors
```

### CPU 推理速度（dog.jpg，单线程，本机参照）

| 实现 | v1 (448) | v2 (416) |
|---|---|---|
| darknet (C, -Ofast) | 2.89s | 1.96s |
| goyolo (纯 Go) | 2.69s | 2.04s |

## 测试

```bash
go test ./...
```

- `TestGoldenV8n` / `TestGoldenV5nu` / `TestGoldenYolo11n` / `TestGoldenV3u` / `TestGoldenV10n` / `TestGoldenV9t` / `TestGoldenYolo12n` / `TestGoldenV1` / `TestGoldenV2`：
  数值 parity 门禁。逐层对照 ultralytics（或独立 torch 转写）输出，torch.testing 风格
  allclose（atol 1e-2 / rtol 2e-2，两种 fp32 卷积核实现间无法逐位一致）。
  v1/v2 用 tools/make_v1_weights.py、make_v2_weights.py 的合成 darknet 格式权重
  （结构完全一致，仅数值随机）。
- `TestGoldenV1Real` / `TestGoldenV2Real`：同样的门禁跑在**真实的官方 darknet 权重**上
  （`tools/fetch_weights.sh` 下载 `yolov1.weights` / `yolo.weights` 后即启用；
  v1/v2 官方源已下线，HF 仓库内为其 Wayback Machine 快照留存；文件不入库）。
- `TestDogJpgDarknetParity`（v1/v2/v4）：端到端检测 parity，与**本机编译的 darknet
  二进制**对照：darknet letterbox 预处理 → 前向 → region/detection 解码 → per-class
  NMS，检测框按类别 + 中心距配对。
- `TestBusJpgParity`（v6/v7/v8/v9/v10/v12）：端到端检测 parity。letterbox → 前向 → NMS → 坐标还原，
  与 ultralytics 的预测框配对（分数 ≤0.02、框 ≤5px）。resize 核差异（cv2 vs x/image）
  会让贴着 conf 阈值的检测略有出入，属预期。
- `TestPostProcessNMS` / `TestIou`：NMS/IoU 单元测试。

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

## 基线速度（batch=1, 640×640, fp32, 同机, yolov8n）

| 配置 | 延迟 | 相对 |
|---|---|---|
| PyTorch GPU（GTX 970） | 9.1ms | 1× |
| PyTorch CPU（torch 2.4） | 30ms | 3.3× |
| gotorch CPU（GOEXPERIMENT=simd） | 648ms | 21× |
| gotorch CPU（默认构建） | 875ms | 29× |

定位：纯 Go 零依赖部署（嵌入 Go 服务、无 Python 环境），不是 GPU 实时检测的替代。

## 约定

- gotorch 侧零改动；goyolo 依赖本地 gotorch（go.mod `replace ../gotorch`）。
- 每个版本包只做「配置表 + 块组装」；块复用根包，避免跨版本重复实现。
- `package v8` 风格命名（模块名已含 yolo，不写 yolovN）。
- bus.jpg 来自 ultralytics assets（AGPL-3），仅作测试夹具。

## License

goyolo and gotorch are licensed under the **MIT + NO CLAUDE License
(MITNC-1.0)** — see [LICENSE](LICENSE). Claude and other Excluded Parties as
defined in the license are granted no rights to this software.

The model weight files keep their upstream licenses (GPL-3.0 / AGPL-3.0 —
see the upstream repositories linked in the version table above); they are
referenced here solely for pure-Go inference.
