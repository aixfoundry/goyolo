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
v1/              # YOLOv1（darknet cfg 转写；24 conv + [local] + connected）
v2/              # YOLOv2（darknet-19 + [reorg] passthrough + [region] 解码）
cmd/yolo/        # CLI：单图推理 + 计时
cmd/eval/        # COCO 子集批量推理，导出 COCO results json
tools/           # export_weights.py / eval_map.py / make_v1+v2_weights.py / export_v1+v2_golden.py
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

## 测试

```bash
go test ./...
```

- `TestGoldenV8n` / `TestGoldenV5nu` / `TestGoldenYolo11n` / `TestGoldenV3u` / `TestGoldenV1` / `TestGoldenV2`：
  数值 parity 门禁。逐层对照 ultralytics（或独立 torch 转写）输出，torch.testing 风格
  allclose（atol 1e-2 / rtol 2e-2，两种 fp32 卷积核实现间无法逐位一致）。
  v1/v2 因官方权重源失效，parity 用 tools/make_v1_weights.py、make_v2_weights.py 的合成 darknet 格式权重
  （结构完全一致，仅数值随机）。
- `TestBusJpgParity`：端到端检测 parity。letterbox → 前向 → NMS → 坐标还原，与
  ultralytics 的预测框配对（分数 ≤0.02、框 ≤5px）。resize 核差异（cv2 vs x/image）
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
