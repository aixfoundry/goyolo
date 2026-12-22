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

## v4 完整转写参考（yolov4.cfg + yolo_layer.c/box.c，已核对源码；实现以此为准）

### cfg [yolo] ×3 头（testdata/yolov4.cfg）
- mask 0,1,2 / 3,4,5 / 6,7,8；anchors 同 v2 9 组；classes=80
- scale_x_y = 1.2 / 1.1 / 1.05（按头递减）
- iou_loss=ciou, iou_normalizer=0.07, cls_normalizer=1, obj_normalizer 默认 1
- ignore_thresh=0.7（best_match_iou 门控），truth_thresh=1（永不触发）
- max_delta=5（CIoU delta 截断 ±5），iou_thresh=0.213（额外 anchor 赋框）
- label_smooth_eps 未设 → 0；classes_multipliers NULL → 1；objectness_smooth=0
- 无 balance/delta_normalizer（默认 1）

### 前向激活（forward=0, new_coords=0）
- x,y = sigmoid(x)·scale_x_y − 0.5·(scale_x_y−1)（再 /lw 得归一化）
- w = exp(raw)·biases[2n]/net_w；h 同；obj、80 类 = sigmoid（LOGISTIC）
- entry_index 布局同 v2：(b*n + loc)*NV + ch)*hw … ch: 4 box | 1 obj | 80 cls

### delta 规则（process_batch，identity backward）
1. 每 (cell, mask anchor)：解码 pred；best_match_iou = class_id 匹配（compare_yolo_class
   conf 0.25）中 IoU 最大；best_iou = 全 truth IoU 最大。
   obj delta = 1·(0 − out[obj])；若 best_match_iou > 0.7 → obj delta = 0。
2. 每 truth：cell = floor(x·lw), floor(y·lh)；best_n = 全 9 anchor 中
   anchor-only（bias/net_w）IoU 最大；mask_n = best_n 在本层 mask 的下标；
   若 ≥0：
   - box：CIoU delta（见下），scale = (2 − truth.w·truth.h)，× iou_normalizer(0.07)，
     clip ±5，累加（该 cell 的 box delta 初始 0）
   - obj delta = 1·(1 − out[obj])（直接赋值，覆盖 noobj）
   - class：全 80 通道 delta = onehot − out（label_smooth=0），truth 类 ×1
3. iou_thresh 循环：全 9 anchor 中 n ≠ best_n 且 anchor-IoU > 0.213 的 mask_n：
   同样 box CIoU delta 累加 + obj delta = (1−out) 赋值 + class 全 80 重写
4. averages_yolo_deltas（iou_thresh<1 时执行）：对 delta[obj]!=0 的 (cell, mask
   anchor)：classes_in_one_box = 该 80 类 delta 中 >0 的个数（通常=1，truth 类），
   box delta /= 该数（→ 通常无操作，但要忠实实现）
5. cost = Σ delta²；backward = identity（net.delta += l.delta，无激活导数）

### CIoU delta（dx_box_iou, CIOU；注意 GDarknet 的 dt/db/dl/dr 已经是 dx/dy/dw/dh）
pred t/b/l/r = 中心±半宽高（to_tblr），取 pred_t=min(t,b) 等：
- X=pred 面积, Xhat=truth 面积, I=重叠, U=X+Xhat−I
- dI_wrt_t = pred_t>truth_t ? −Iw : 0；dI_wrt_b = pred_b<truth_b ? Iw : 0；l/r 同理
- dU = dX − dI（dX_wrt_t=−(r−l), _b=+(r−l), _l=−(b−t), _r=+(b−t)）
- p_dt = (U·dI_t − I·dU_t)/U²（U>0），四角同理；corner 选择：
  p_dt/dt 互换按 pred_tblr.top<bot（正常框 p_dt=dt, p_db=db）
- CIOU 附加（C>0）：S=(dx)²+(dy)²（中心距²）；Cw,Ch = 最小外包框宽高；C=Cw²+Ch²
  p_dx += (2(tx−px)C − (2Cw·dCw_dx + 2Ch·dCh_dx)S)/C²；p_dy 同（y 向）
  p_dw += (2Cw·dCw_dw + 2Ch·dCh_dw)S/C² + alpha·ar_dw；p_dh 同 + alpha·ar_dh
  其中 dCt_dy = pred_t<truth_t ? 1 : 0, dCt_dh = pred_t<truth_t ? −0.5 : 0；
  dCb_dy = pred_b>truth_b ? 1 : 0, dCb_dh = pred_b>truth_b ? 0.5 : 0；
  dCl_dx = pred_l<truth_l ? 1 : 0, dCl_dw = 同 ? −0.5 : 0；
  dCr_dx = pred_r>truth_r ? 1 : 0, dCr_dw = 同 ? 0.5 : 0；dCw = dCr − dCl, dCh = dCb − dCt
  ar_gt=truth.w/h, ar_pred=pred.w/h；ar_loss = 4/π²·(atan ar_gt − atan ar_pred)²
  alpha = ar_loss/(1 − I/U + ar_loss + 1e-6)；ar_dw = 8/π²·(atan ar_gt−atan ar_pred)·pred.h
  ar_dh = −8/π²·(...)·pred.w
  Iw≤0||Ih≤0 时：p_* 直接 = CIOU 附加项（不含 IoU 项）
- yolo_layer 映射：dx=ddx.dt=p_dx, dy=ddx.db=p_dy, dw=ddx.dl=p_dw·exp(raw_w),
  dh=ddx.dr=p_dh·exp(raw_h)；再 ×iou_normalizer×scale(2−area)，clip ±5

### 自然的 Go/torch 转写形态（与 v1/v2 平面法不同！）
- cls/obj 组：SSE 平面（t' = t − a + raw），同 v2 机制 ✓ autograd 自然
- box 组：darknet 的 CIoU delta 是手写梯度常数（非 SSE 残差）→ 用**线性项**：
  L_box = Σ coef_i·(raw0_i − raw_i)（raw0 = 当前 raw 的 detach 常数），
  ∂L/∂raw = +coef = darknet delta ✓；两侧同构即可 parity。
  items 报告：box = Σ delta²（darknet cost 的 box 部分，常数可门禁）
- 头结构：m.yoloOuts（3 头）已在 Forward 中填充；DecodeYolo 按 yoloRows 遍历

## v7 ComputeLoss 转写参考（utils/loss.py:422，repo 在 go/src/github.com/WongKinYiu/yolov7）
纯可微 torch 形式（无手写梯度）→ gotorch autograd 自然转录，与 v8 系同机制。

### 超参（yolov7 hyp 默认）
box 0.05, cls 0.3, obj 0.7; cls_pw 1.0, obj_pw 1.0; label_smoothing 0.0
→ smooth_BCE: cp=1, cn=0; anchor_t 4.0; fl_gamma 0（无 focal）; gr=1.0
balance = [4.0, 1.0, 0.4]（3 头）; autobalance False; ssi 0

### build_targets（每层）
1. targets (image,class,x,y,w,h) repeat na 份 + anchor idx
2. gain = 该层 (W,H,W,H)（grid 空间）; t = targets × gain
3. 匹配: r = t_wh / anchor_wh; max(r, 1/r).max < anchor_t(4.0) 过滤
4. offsets: g=0.5; gxy%1<0.5 且 >1 → 相邻格偏移 (0,0),(±1,0),(0,±1)×0.5
   j/k/l/m 分别对 x%1<0.5、y%1<0.5、gxi=gain−gxy 同规则
5. gij = (gxy − offsets).long(); gi,gj; tbox = (gxy−gij, gwh)（grid 单位）
   anch = anchors[a]; indices = (b, a, gj.clamp, gi.clamp)

### 每层 loss
- ps = pi[b,a,gj,gi]; pxy = sigmoid(ps[:,:2])×2−0.5; pwh = (sigmoid(ps[:,2:4])×2)²×anch
- lbox += (1 − CIoU(pbox.T, tbox)).mean()
- tobj = zeros_like(pi[...,0]); tobj[b,a,gj,gi] = (1−gr) + gr·iou.detach().clamp(0)
  （gr=1 → = iou）
- lcls += BCEWithLogits(ps[:,5:], t).mean()（t 全 cn，truth 类 = cp）
- lobj += BCEWithLogits(pi[...,4], tobj).mean() × balance[i] ← 全位置 mean
- 最终: loss = (lbox×0.05 + lobj×0.7 + lcls×0.3) × bs
- 注意 BCE 是 WithLogits（raw logits 进，内部 sigmoid）— gotorch BCE 接口对齐 v8

### 门禁注意
- v7 推理门禁用 rep-fused 权重；RepConv 融合数学恒等 → 训练 loss 转写可直接
  跑在 fused 模型上
- v7 网络更深（ELAN, 640 输入）→ 前向混沌可能比 v4 更强；门禁大概率也要
  钉定头设计（v4 模式：V7_DUMP → exporter -heads → 精确 loss/反传对比）
  需先实测混沌幅度再定（先试 RunGate 式端到端，不行再钉头）
- CIoU 已有 gotorch 实现（train/loss.go 的 v8 路径用）✓
