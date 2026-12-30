# Parity Golden 格式与 gotorch 侧 Runner 对接规格

`tools/parity_gen.py` 用 torch 前向 + `autograd.grad` 自动生成数值参考（无手写公式），
输出 golden 供 gotorch 侧 runner 做差分对拍。所有数值为 **fp32 CPU 张量**（与设备无关的
参考），逐 case 固定种子，重新生成逐字节可复现（同 torch 版本）。

## 文件布局

```
parity_golden/
  <family>.json   # 索引：case 元数据 + 每个张量在 blob 中的字节偏移
  <family>.bin    # 该 family 全部张量数据，小端，16 字节对齐，顺序拼接
```

`family ∈ {unary, binary, reduce, softmax, batchnorm, conv2d, conv_transpose,
pool, upsample, matmul, embedding, shape}`（生成器 `--families` 同名）。

## JSON 结构

```jsonc
{
  "meta": {
    "format": 1,
    "generator": "parity_gen.py",
    "torch": "2.11.0+cu130",     // 生成环境
    "dtype": "float32",
    "device": "cpu",
    "seed_rule": "seed = crc32(case_id)",
    "blob": "<family>.bin",
    "bytes": 123456,             // blob 总字节数（完整性校验）
    "counts": {"probe": n, "mid": n, "real": n}
  },
  "cases": [
    {
      "id": "conv2d:conv2d:probe:transpose:17",
      "family": "conv2d", "op": "conv2d",
      "tier": "probe",            // probe(<64²) | mid(128-320²) | real(640²/真实几何)
      "view": "transpose",        // 首输入的视图构造方式
      "attrs": {"k":[3,3],"s":[1,1],"p":[1,1],"d":[1,1],"g":1,"op":0,"bias":true},
      "scalars": {},              // 标量参数（add_s 的 c 等），非张量
      "tol": {"class":"conv", "rtol":2e-4, "atol":1e-5},
      "inputs": [
        {
          "name": "x",
          "gen": "randn",          // randn|pos(|randn|+0.5)|shift(randn+3)|idx
          "hi": null,              // idx 上界（randint 生成范围）
          "leaf": true,            // 是否 autograd 叶子（有对应梯度）
          "dtype": "f32",          // f32 | i64
          "shape": [4,8,64,64],    // 逻辑形状（视图之后）
          "recipe": [["transpose",1,2]],   // base→逻辑形状的视图步骤
          "blob": {"shape":[4,8,64,64], "dtype":"f32", "off":0, "nbytes":524288}
        }
      ],
      "output": {"shape":[...], "dtype":"f32", "off":..., "nbytes":...},
      "aux":   {"running_mean": {...}, "running_var": {...}},  // 仅 batch_norm
      "grads": {"x": {...}, "w": {...}, "b": {...}},           // 逐叶子梯度，键=输入 name
      "noise_band": {"x": 1.9e-05, "y": 7.6e-06}               // 仅 conv2d/conv_transpose/matmul，可缺省
    }
  ]
}
```

### blob 记录约定

`blob` 字段统一为 `{shape, dtype, off, nbytes}`。`off` 是 `<family>.bin` 内的**绝对
字节偏移**（16 字节对齐）。读取：

```python
np.frombuffer(data, dtype=np.float32 if dtype=="f32" else np.int64,
              count=int(np.prod(shape)), offset=off).reshape(shape)
```

输入的 `blob.shape` 是 **base（叶子）形状**；`recipe` 为空则 base=逻辑形状。

### 视图 recipe（步骤按序作用于 base）

| step | 含义 | gotorch 对应 |
|---|---|---|
| `["narrow", dim, start, len]` | 沿 dim 取窗口（存储偏移>0） | `t.Narrow(dim, start, len)` |
| `["chunk", dim, parts, idx]` | `torch.chunk` 取第 idx 块 | `t.Chunk(parts, dim)[idx]` |
| `["transpose", a, b]` | 交换两维 | `t.Transpose(a, b)` |
| `["expand", shape]` | 广播到 shape（尺寸 1 维展开） | `t.Expand(shape...)` |

runner 必须**先建叶子→套 recipe 得视图→再调算子**；`grads` 是对**叶子**的梯度
（视图/expand 的梯度已折算回 base 形状，如 expand 梯度按广播维求和、narrow 外侧补零）。

`view` 字段语义：`contig`（直用）、`narrow_b`（batch 维偏移窗口）、`narrow_w`
（末维偏移窗口，非连续）、`chunk_c`（channel 双倍切半）、`transpose`（4D 用 1↔2，
2D 用 0↔1）、`expand`（channel 1→C 广播）。组合矩阵 = 算子 × 这些视图；
probe 档全视图，mid 档 {contig, narrow_w, transpose}，real 档仅 contig。

## 数据生成约定（复现用）

- 每 case 种子 `seed = crc32(case_id) & 0x7FFFFFFF`，一个 `torch.Generator` 按
  `inputs` 顺序依次抽取：`randn(shape)`；`pos = |randn|+0.5`；`shift = randn+3`；
  `idx = randint(0, hi, shape)`（i64）。
- fp32 CPU；`autograd.grad(out, [全部 leaf 输入])`，顺序=inputs 中 leaf 出现顺序，
  写入 `grads`。
- case `id` 形如 `<family>:<op>:<tier>:<view>:<序号>`；序号=同族内追加计数，
  生成顺序由 builder 决定，重生成不变。

## 容差分级（写进每 case 的 tol）

| class | rtol / atol | 适用 |
|---|---|---|
| bitexact | 0 / 0 | 形状算子、cat/expand、maxpool、upsample nearest、neg/abs/clamp、min/max |
| elemwise | 2e-5 / 2e-6 | add/sub/mul/div/fmod、relu、index_select |
| approx | 2e-4 / 2e-5 | exp 系激活（exp/log/sqrt/rsqrt/sigmoid/tanh/silu/mish/gelu/softplus/pow） |
| reduce | 2e-4 / 1e-5 | sum/mean/amax/amin、softmax、avgpool、adaptive pool |
| gemm | 2e-4 / 1e-5 | matmul/mm/bmm/broadcast、embedding backward |
| conv | 2e-4 / 1e-5 | conv2d/conv_transpose2d |
| norm | 2e-4 / 1e-5 | batch_norm（含 running stats 更新） |

判定：`|got - ref| <= atol + rtol*|ref|`，对 output、aux、每个 grad 逐张量套同一
class（runner 可整体收紧，不得放宽）。

**解析真值原则**：数学上可解析确定为零的梯度（如 BN γ/β——标准化输入的逐通道
求和恒为零），golden 直接写解析值（f32 零），不用 torch f32 生成值：torch f32
autograd 在此类归约上给 ~4e-4 噪声（2.11 实测，f64 复算=0），存噪声等于把参考
实现自身的舍入缺陷钉进合同。生成器对这类值在 selfcheck 里以 f64 重算验证真值
确实为零。**BN 补充**：β (b) 梯度 = N·H·W（grad_out=ones 时逐通道和，f64=f32
实测精确，train/eval 均成立）；γ (w) 梯度**仅在 training 下解析为零**（批次统计
标准化 → Σx̂ₖ=0，torch f32 噪声 ~4e-4，f64 ≤3e-10）。**eval 模式 x̂ 用 running
统计，Σ g·(x−rm)/√(rv+eps) ≠ 0**——γ 按 f64 闭式 `Σ(x−rm)/√(rv+eps)` 逐通道
计算钉入 golden（torch f32 autograd 同样有噪声，不用；selfcheck 以 f64
autograd 交叉验证闭式值）。

### noise_band（跨实现序校准噪声带：conv2d/conv_transpose/matmul 全档；
### binary/reduce 仅 real 档）

大归约和梯度（dW/dA/dB/dy）的 f32 噪声不随 |参考值| 缩放（相关和中噪声随 Σ|项|
长大），固定 rtol 会误报。band 语义 = **golden 工具链可达的重排噪声上界**，
按算子族用不同第二序实测：

- **conv2d**：golden native im2col+GEMM vs **oneDNN**（跨内核实现族——离
  gotorch 异族实现形态最近的实证序，能测出 torch 内部双序测不到的真实偏差带）。
- **conv_transpose**：golden native vs **strided-zero-grid conv2d 恒等式**
  （`convT(x,w,s,p,d,g,op) = conv2d(zero-grid(x), rot180(w)ᵀ, 1×1)`，纯
  im2col+GEMM；本 build 的 oneDNN deconv 原语损坏，恒等式是同等的跨形态序）。
- **matmul**：归约维 flip 双序（纯重排）。
- **binary（real 档 bcast）**：flip 全尺寸操作数 x 的存储序——bcast 反向把 x 项
  归约到 size-1 维，flip 即重排归约项序；forward 输出仅置换（outflip=-1，flip 后
  位级一致），autograd 自动还原 x 叶子梯度。
- **reduce（real 档）**：flip 元素序重排全量/分维归约。

门禁：第二序 forward 必须与 golden forward 位级一致（纯重排/恒等检验），不一致
的 case 不写 noise_band，runner 回退 class 容差。

**runner 断言**：`|got - ref| <= max(atol + rtol*|ref|, noise_band[name])`；
无 noise_band 的 case 与其余张量按 class 容差。

band 语义 = **跨实现 f32 累加噪声上界 = 工具链双序自差 ∨ 比例地板**：

```
band[input] = max(双序实测自差, 2e-5 × max|grad[input]|)
```

**比例地板的数学依据**：f32 尾数 24 bit，异族实现对大相关和的累加相对差在
~1e-6..1e-5 量级（实测 4.5e-6~7.6e-6）；绝对差随 Σ|项| 缩放、与 max|grad| 强
相关，2e-5 为保守地板。没有地板时，大和小幅值的梯度（如 conv bias、broadcast
路径的 dA）携带未被记录的噪声，固定 rtol 会误报。地板按实际梯度幅值逐条目
写入 golden，生成端落地，runner 断言逻辑不变。

其余性质不变：noise_band 是 torch 侧跨内核序的实测偏差上界，超出即真差异；
dX/dy 类无重排自由度处由双序自差给 ~0，由地板兜底。

## gotorch 侧 op 映射约定

`case.op` → gotorch 调用（`Tensor[T]` 方法 / 包级函数，张量+包级双形态取其一即可）：

| op | torch 参考 | gotorch 调用 |
|---|---|---|
| relu/silu/mish/gelu/gelu_tanh/sigmoid/tanh/softplus/exp/log/sqrt/rsqrt/neg/abs | `F.*` | `t.ReLU()` `t.Silu()` `t.Mish()` `t.GELU()` `t.GELUApprox()` `t.Sigmoid()` `t.Tanh()` `t.Softplus()` `t.Exp()` `t.Log()` `t.Sqrt()` `t.Rsqrt()` `t.Neg()` `t.Abs()` |
| clamp / clamp_min / clamp_max | `x.clamp*(lo,hi)` | `t.Clamp(min,max)` `t.ClampMin(m)` `t.ClampMax(m)`（attrs `lo`/`hi`） |
| add/sub/mul/div/fmod/maximum/minimum/pow | 张量形 | `t.Add/Add...` — `Maximum` `Minimum` `Pow` |
| add_s/sub_s/mul_s/div_s/fmod_s/pow_s | 标量形 | `t.AddS(s)` `SubS` `MulS` `DivS` `FmodS` `PowS(e)`（scalars.c） |
| sum/mean/amax/amin | `x.sum(dim,keepdim)` | `t.Sum(dim,keepdim)` `Mean` `Amax` `Amin`（attrs.dim=null → 全局） |
| softmax / log_softmax | `F.softmax(x,dim)` | `t.Softmax(dim)` `t.LogSoftmax(dim)` |
| batch_norm | `F.batch_norm(...)` | `nn.NewBatchNorm2d[T](C, 0.1, 1e-5)` 或 `NativeBatchNormOut`；`aux.running_mean/var` 对比更新后 buffer（momentum=0.1, eps=1e-5）。**梯度解析钉值：β=N·H·W（train/eval）；γ=0 仅 training，eval γ=f64 闭式 Σ(x−rm)/√(rv+eps)（见容差节的解析真值原则）** |
| conv2d | `F.conv2d(x,w,b,s,p,d,g)` | `Conv2d(x,w,b, stride,pad,dilation, groups)` / `nn.NewConv2d[T](in,out,[2]int{k},[2]int{s},[2]int{p},[2]int{d},bias,g)` |
| conv_transpose2d | `F.conv_transpose2d(...)` | `ConvTranspose2d(...)`（attrs.op=output_padding；weight 布局 `(in, out/g, k, k)`，与 conv2d 相反） |
| maxpool2d | `F.max_pool2d` | `MaxPool2d` / `nn.NewMaxPool2d[T](k,s,p)`（dilation 走 `MaxPool2d` 函数变体） |
| avgpool2d | `F.avg_pool2d` | `AvgPool2d`（attrs.cip=count_include_pad） |
| adaptive_avgpool2d | `F.adaptive_avg_pool2d` | `AdaptiveAvgPool2d(x, out)` / `nn.NewAdaptiveAvgPool2d` |
| upsample_nearest2d | `F.interpolate(mode=nearest)` | `t.UpsampleNearest2d(oH,oW)`（attrs.out） |
| mm / bmm / mm_bcast | `torch.matmul` | `MatMul(a,b)` `Bmm(a,b)`（bcast：x 4D × y 2D） |
| embedding | `F.embedding(idx,w,pad)` | `w.Embedding(idx)`（attrs.pad=-1 → 无 padding_idx） |
| index_select | `x.index_select(dim,idx)` | `x.IndexSelect(dim, idx)` |
| view/reshape/permute/transpose/narrow/expand/flatten/cat/chunk_cat | 同名 | `t.View` `Reshape` `Permute` `Transpose` `Narrow` `Expand` `Flatten` `Cat`（cat 的 op= `torch.cat(chunk(x,parts,dim),dim)`） |

`b`（bias）缺失时（attrs.bias=false）传 nil。梯度：runner 对每个 `leaf=true` 的输入
建 requires-grad 叶子，backward 后与 `grads[name]` 对拍；非叶子（BN running stats）
只作为 buffer 输入，`aux` 对比 forward 后的值。**注意 batch_norm 训练模式原地更新
buffer：输入 blob 是 forward 前的 rm/rv，`aux` 是 forward 后（含 momentum=0.1 更新）
的值——runner 不得把 aux 当作输入，否则会双重更新。**

## Runner 流程（建议）

1. 读 `<family>.json` + mmap `<family>.bin`（校验 `meta.bytes`）。
2. 逐 case：按 `inputs` 顺序重建 base（数据来自 blob，不需重新随机），套 recipe，
   调 gotorch 对应算子（attrs/scalars 直传）。
3. Forward 对拍 `output`（+`aux`）；Backward（gotorch `Backward`/`autograd.grad`
   等价路径，种子梯度=上游全 1 与 torch autograd.grad 一致性由 runner 保证——
   推荐对 out 全 1 seed 或直接比较各叶子梯度比值）对拍 `grads`。
4. 容差按 `tol.class` 判定；任何超差报 case id。
5. `--tier probe`（仓库内已提交）可作 CI 快档；real 档在测试机本地重新生成
   （见下）。

## 再生成

`parity_golden/` **不入库**（全量约 9.3 GB，已加 .gitignore）：固定种子下同 torch 版本
逐字节可复现，runner 机器本地生成即可。参考规模：725 cases（probe 527 / mid 131 /
real 67），全量生成 32 s（56 核 CPU，native 路径）。gotorch 侧 runner 只依赖本文件
约定的格式与 op 映射，不依赖生成机器。

```bash
python3 tools/parity_gen.py --out parity_golden                       # 全量（约 9.3 GB）
python3 tools/parity_gen.py --tier probe --out parity_golden          # 快档（约 0.9 GB）
python3 tools/parity_gen.py --selfcheck 20                            # 抽样回归钉
```

同 torch 大版本内 blob 逐字节稳定；升级 torch 后需全量重生成（meta.torch 记录版本）。
生成走 native CPU 内核（mkldnn off）：oneDNN deconv 在部分 config 下原语创建失败，
native 路径跨 oneDNN 版本稳定，fp32 差异在 conv 容差内。
