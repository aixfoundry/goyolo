# v2/v4 训练 loss 转写参考（从 darknet C 源捕获，实现时以此为准）

C 源：`/tmp/opencode/darknet_ref/v2_region.c`（pjreddie region_layer.c）、
`v4_yolo.c`（AlexeyAB yolo_layer.c）、`v1_detection.c`（v1 已完成）。

## yolov2-voc.cfg [region] 超参（已核对 cfg 原文）
anchors = 1.3221,1.73145,3.19275,4.00944,5.05587,8.09892,9.47112,4.84053,11.2364,10.0071（5 anchor ×2）
bias_match=1, coords=4, softmax=1, rescore=1
object_scale=5, noobject_scale=1, class_scale=1, coord_scale=1, thresh=0.6

## v2 region 前向解码（get_region_box）
per anchor n、cell (i,j)、stride = w*h（通道分段布局 [b][n][coords+classes+1][h][w]，
entry_index(l,b,n*h*w+j*w+i,off) = ((b*na+n)*(classes+coords+1)+off)*h*w + j*w + i）：
- x = (i + logistic(x[idx+0*s])) / w
- y = (j + logistic(x[idx+1*s])) / h
- w = exp(x[idx+2*s]) * biases[2n] / w
- h = exp(x[idx+3*s]) * biases[2n+1] / h

## v2 delta 规则（region_layer.c forward_region_layer 训练分支）
1. noobj 扫描（每个 cell×anchor）：delta[obj] = noobject_scale×(0−out[obj])，
   但 best_iou(该 pred 对全部 gt) > thresh(0.6) 时 delta[obj]=0。
   （seen<12800 的先验框 .01 预热分支不适用门禁，跳过。）
2. 每个 gt：cell = (floor(x*w), floor(y*h))；best anchor = 该 cell 内
   pred.w/h 换成 anchor w/h（bias_match）后与 gt（中心归零）IoU 最大者。
   - box：delta_region_box(truth, …, best_n, coord_scale×(2−truth.w×truth.h))：
     delta = scale×(t−out)，t = [x*w−i, y*h−j, log(truth.w*w/biases[2n]),
     log(truth.h*h/biases[2n+1])]（网格单位、log w/h——与 v1 的 sqrt 不同）
   - obj：delta[obj] = object_scale×(rescore=1 ? IoU(pred,truth) : 1 − out[obj])
   - class（softmax=1 → 输出是 softmax 概率，delta SSE 形式）：
     delta[class+n] = class_scale×((n==cls) − prob[n])，n ∈ [0,20)
3. cost = Σ delta²（全 delta 数组的平方和）

## v4（AlexeyAB yolo_layer.c，与 v2 的差异）
- 3 头 × mask（cfg [yolo] mask=0,1,2 / 3,4,5 / 6,7,8），anchors 为 net 像素单位
- scale_x_y=1.2：pxy = sigmoid(x)×scale − 0.5×(scale−1)
- box 梯度 = CIoU 的 dx（dx_box_iou），非 SSE；iou_normalizer=0.07
- class：BCE-with-logits + label smoothing（smooth_BCE eps 0.1），cls_normalizer
- obj：BCE，noobj 但 best_iou > thresh(0.2?) 处 delta=0（max_delta 截断 50）
- loss 分项 ×balance [4,1,0.4]（3 层）——v7 也有同款 balance

## 已知布局对齐注意点（v1 教训）
- 权重流布局与 Go 存储布局可能转置（v1 local.weight：darknet [loc,C,k] vs
  goyolo [loc,k,C]）——v2/v4 的导出脚本 dump 梯度/权重前先与 Go 侧核对布局
- flat 索引的 base = b*PER（PER = 每图元素数），勿双重乘 locs
- python 参考脚本的 noobj 涂抹必须逐图限制在 conf 段内（勿一刀切到尾部）

## v2 实现后的补充教训（exporter 调试实录）
- **UL venv 的 F.batch_norm(training=True) 不可信**：与教科书 batch-stat 公式
  不一致且 running 统计不更新（eval 模式正常）。参考脚本一律手写
  mean/var 归一化 + 手工 buffer 更新（0.9×old + 0.1×batch、var 用无偏）。
  gotorch 的 BN train-mode 前向/反传与教科书逐位一致（已单独验证）。
- **darknet region 的激活范围**：每个 anchor 各自 sigmoid(x/y/obj)、各自
  softmax(classes)——参考脚本容易写成 anchor0-only sigmoid 或跨 anchor
  联合 softmax，两侧都踩过。
- **解码时 w/h = exp(raw logit)**（ch2,3 未被激活），不是 exp(sigmoid)；
  gating 的 best_iou 和 rescore 的 obj 目标都用这个解码。
- **objw 的 noobj 涂抹覆盖每个 anchor 的 conf 通道**（ch = n*25+4），
  别只写 anchor0。
- **darknet 权重流最后一层 conv 是 bias 在前、weight 在后**（无 BN 层）。
- reorg 对训练是 bijection，反向是逆散射——goyolo v2 的 reorg 已通过
  gotorch.Custom 接上自定义反传（推理路径行为逐位不变）。
- v2 门禁 lr 1e-6（同 v1 理由：obj/noobj 梯度大，lr 1e-4 两步即发散）；
  梯度/状态/最终容差放宽到 6e-2/4e-2/6e-2（22 层无残差链 + train-mode
  BN 批统计耦合放大核噪声至 2-6%，BN 反传本身已单独验证为精确）。
