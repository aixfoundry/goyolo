# goyolo 算法图解

每个版本的架构与核心算法动图（SVG，SMIL 动画，浏览器直接打开即可播放，
无需任何插件或构建步骤）。

| 版本 | 图解 | 核心算法 |
|---|---|---|
| YOLOv1 | [v1.svg](v1.svg) | 检测即回归：7×7 网格每格直接回归 B 个框 + 20 类分数；24 conv + 全连接给出全局上下文；7×7×30 张量 → NMS |
| YOLOv2 | [v2.svg](v2.svg) | darknet-19 + k-means 聚类锚框（网络只回归偏移）；[reorg] passthrough 把 26×26 细粒度特征交错成通道引回 13×13；objectness 用 Sigmoid |
| YOLOv3u | [v3.svg](v3.svg) | darknet-53 残差主干 + FPN 自顶向下三尺度融合；v8 式 anchor-free 解耦头 + DFL（框边 = 离散分布的期望） |
| YOLOv4 | [v4.svg](v4.svg) | CSPDarknet53（CSP 分流拼接降算力）+ Mish 激活；SPP 并行 5/9/13 感受野金字塔；PANet 双向特征；3×[yolo] 多锚框头 |
| YOLOv5u | [v5.svg](v5.svg) | C3（CSP 最小实现）+ SPPF（串行 5×5 池化等价 5/9/13 金字塔）+ PAN；anchor-free 解耦头 + DFL（与 v8 共用块库） |
| YOLOv6 | [v6.svg](v6.svg) | RepConv 重参数化：训练 3×3+1×1+identity 三分支数学合并为单个 3×3；EfficientRep 主干 + Rep-PAN；v6-n 头不走 DFL、4 通道直接 dist2bbox |
| YOLOv7 | [v7.svg](v7.svg) | E-ELAN 多分支 shuffle 合并（梯度路径设计）；SPPCSPC（5/9/13 并行池化 + CSP 双路）；RepConv 融合头 + 3 锚框解码 |
| YOLOv8 | [v8.svg](v8.svg) | C2f（全部 Bottleneck 中间态进拼接，ELAN 式重梯度）；anchor-free 解耦头 + DFL（softmax 概率 × bin 位移求和）+ TAL 分配 |
| YOLOv9 | [v9.svg](v9.svg) | PGI 解决信息瓶颈（辅助可逆分支，推理可剥离）；GELAN 把任意块装进 ELAN 骨架（RepNCSPELAN4）；CSP-PAFPN + AConv/SPPELAN |
| YOLOv10 | [v10.svg](v10.svg) | NMS-free：训练期 o2m 头（TAL 丰富监督）+ o2o 头（一目标一框）与一致匹配损失，推理只留 o2o；SCDown 解耦下采样 + CIB + PSA |
| YOLO11 | [v11.svg](v11.svg) | C3k2（split 后接 Bottleneck 或 C3k 小核瓶颈）；C2PSA 位置敏感注意力（通道对半，10×10 区域 MHSA，只放最深层）；DWConv 精简头 |
| YOLO12 | [v12.svg](v12.svg) | 区域注意力 A2C2f：特征图切 l 个区域内做注意力（O(L²/l·r)），AMaxPool 降内存；以注意力为中心的网络，浅层与小模型保留卷积 |
| YOLOv13 | [v13.svg](v13.svg) | 超图关联增强 HyperACE：多尺度融合后两条 C3AH 超图分支（自适应超边生成 + 两段消息传递）并行建模高阶关联；FullPAD 门控隧道把增强特征注回每个尺度；DSConv/DSC3k2 深度可分离轻量块；FullPAD 全管线聚合分发 |
| YOLO26 | [v26.svg](v26.svg) | v11 拓扑三处升级：SPPF 去激活 + 残差直连；P5 的 C3k2 内嵌 Bottleneck+PSABlock；去掉 DFL——头直接回归 4 距离（reg_max=1），o2o 头支持端到端 NMS-free |

配套实现说明见仓库根 [README.md](../README.md)。所有动图为纯 SVG/SMIL，无脚本依赖。

对应的门禁：每个版本的 golden parity（逐层对照 PyTorch 参考实现）与检测配对
（与参考实现的预测框逐框配对）见根 README「测试」一节。
