// Command probe 是全版本 GPU 可行性探针：mode=infer 做参数/输入驻留
// 后的前向计时；mode=train 逐段定位训练链（ForwardTrain→Loss→
// Backward→opt.Step）的第一个驻留断点。
//
//	go run ./cmd/probe -model v8n
//	go run ./cmd/probe -model v11n -mode train
package main

import (
	"flag"
	"fmt"
	"iter"
	"math"
	"math/rand"
	"os"
	"strings"
	"time"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/gpu"
	"github.com/aixfoundry/gotorch/nn"
	"github.com/aixfoundry/gotorch/optim"

	"github.com/aixfoundry/goyolo"
	"github.com/aixfoundry/goyolo/cmd/internal/reg"
	"github.com/aixfoundry/goyolo/train"
)

// inferrer is the unified inference surface (all version Models expose it).
type inferrer interface {
	Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error)
}

// hostVal 连续宿主张量的平坦视图（对拍辅助）。
func hostVal(t *gotorch.Tensor[float32]) []float32 {
	return t.Impl.Data[t.Impl.Offset : t.Impl.Offset+t.Impl.Numel]
}

// maxAbsVal 绝对值最大元素。
func maxAbsVal(a []float32) float64 {
	m := 0.0
	for _, v := range a {
		d := float64(v)
		if d < 0 {
			d = -d
		}
		if d > m {
			m = d
		}
	}
	return m
}

// maxAbsDiff 两序列逐元素最大绝对差。
func maxAbsDiff(a, b []float32) float64 {
	if len(a) != len(b) {
		return 1e30
	}
	m := 0.0
	for i := range a {
		d := float64(a[i] - b[i])
		if d < 0 {
			d = -d
		}
		if d > m {
			m = d
		}
	}
	return m
}

// step reports each probe stage; the first break exits with its location.
func step(name string, err error) {
	if err != nil {
		fmt.Printf("BREAK at %s: %v\n", name, err)
		os.Exit(0)
	}
	fmt.Printf("ok: %s\n", name)
}

var (
	imgszFlag  = flag.Int("imgsz", 0, "override probe input size (0 = model native; train smoke default 64)")
	batchFlagN = flag.Int("batch", 1, "probe batch (train chain)")
	stepsFlag  = flag.Int("steps", 3, "train probe step count")
)

func main() {
	model := flag.String("model", "v8n", "registry key")
	weights := flag.String("weights", "", "init weights path (default per model)")
	mode := flag.String("mode", "infer", "infer|train")
	graphFlag := flag.Bool("graph", false, "CUDA graph capture+replay inference (infer only; 失败显式回退逐算子)")
	flag.Parse()
	build, ok := reg.Registry()[*model]
	if !ok {
		panic(fmt.Errorf("unknown model %q", *model))
	}
	w := *weights
	if w == "" {
		w = reg.DefaultWeights(*model)
	}
	b, err := build(reg.DefaultNC(*model), w)
	if err != nil {
		panic(err)
	}
	if b.Imgsz == 0 {
		b.Imgsz = 640 // v8-family default
	}
	if *mode == "infer" {
		probeInfer(b, *model, *graphFlag)
		return
	}
	probeTrain(b, *model)
}

// probeInfer: resident forward feasibility + timing. graph=true 时先捕获
// 前向子图再回放计时；捕获失败打印原因并回退逐算子（宁可慢不可错）。
func probeInfer(b reg.Build, model string, graph bool) {
	b.M.Train(false)
	if err := gpu.SwapParamsResident(b.Root); err != nil {
		panic(err)
	}
	xh, err := gotorch.New(make([]float32, 1*3*b.Imgsz*b.Imgsz), 1, 3, b.Imgsz, b.Imgsz)
	if err != nil {
		panic(err)
	}
	x, err := gpu.Resident(xh)
	if err != nil {
		panic(err)
	}
	inf, ok := any(b.M).(inferrer)
	if !ok {
		panic(fmt.Errorf("model %q has no Forward", model))
	}
	// rawForward = 纯网络前向（驻留入/驻留出），解码图外照旧。
	rawForward := func(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
		if ri, ok := any(b.M).(interface {
			ForwardRaw(*gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error)
		}); ok {
			return ri.ForwardRaw(x)
		}
		return inf.Forward(x)
	}
	rawOnly := func(m any) bool {
		_, ok := m.(interface {
			ForwardRaw(*gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error)
			DecodeRaw(*gotorch.Tensor[float32], float64, float64) []goyolo.Det
		})
		return ok
	}(b.M)
	run := func(x *gotorch.Tensor[float32]) error {
		// v6/v7: ForwardRaw 驻留安全，解码在宿主（Fetch 后）
		if rawOnly {
			raw, err := rawForward(x)
			if err != nil {
				return err
			}
			yh, err := gpu.Fetch(raw)
			if err != nil {
				return err
			}
			any(b.M).(interface {
				DecodeRaw(*gotorch.Tensor[float32], float64, float64) []goyolo.Det
			}).DecodeRaw(yh, 0.25, 0.45)
			return nil
		}
		_, err := inf.Forward(x)
		return err
	}
	for i := range 2 {
		if err = run(x); err != nil {
			panic(fmt.Errorf("forward %d: %w", i, err))
		}
	}
	if graph {
		exec, _, cerr := gpu.CaptureGraph(x, rawForward)
		if cerr != nil {
			fmt.Printf("graph capture FAILED (%v) — fallback eager\n", cerr)
		} else {
			defer exec.Free()
			// 捕获窗只录制不执行：先回放一次，再与逐算子执行对拍
			//（fp32 容差 2e-5；eager 参照在捕获后跑——同一 cublas
			// workspace 下的同算法基线，排 workspace 切换噪声）。
			y, err := exec.Replay(x)
			if err != nil {
				panic(fmt.Errorf("graph replay: %w", err))
			}
			gotHost, err := gpu.Fetch(y)
			if err != nil {
				panic(err)
			}
			refRaw, rerr := rawForward(x)
			if rerr != nil {
				panic(rerr)
			}
			refHost, err := gpu.Fetch(refRaw)
			if err != nil {
				panic(err)
			}
			md := maxAbsDiff(hostVal(refHost), hostVal(gotHost))
			// eager 自身重跑对照：量化内核固有非确定性（atomic 归约等）
			ref2Raw, _ := rawForward(x)
			ref2Host, err := gpu.Fetch(ref2Raw)
			if err != nil {
				panic(err)
			}
			selfDiff := maxAbsDiff(hostVal(refHost), hostVal(ref2Host))
			tol := 2e-5 + 1e-4*maxAbsVal(hostVal(refHost))
			if md > tol {
				panic(fmt.Sprintf("graph replay deviates beyond tol %g (maxdiff %g, eager-self %g, max|ref| %g)", tol, md, selfDiff, maxAbsVal(hostVal(refHost))))
			}
			fmt.Printf("graph captured — parity OK (maxdiff %g ≤ tol %.2g, eager-self %g) — timing 3 (%s @%d)\n", md, tol, selfDiff, model, b.Imgsz)
			for i := range 3 {
				t0 := time.Now()
				y, err := exec.Replay(x)
				if err != nil {
					panic(err)
				}
				if rawOnly {
					yh, err := gpu.Fetch(y)
					if err != nil {
						panic(err)
					}
					any(b.M).(interface {
						DecodeRaw(*gotorch.Tensor[float32], float64, float64) []goyolo.Det
					}).DecodeRaw(yh, 0.25, 0.45)
				}
				fmt.Printf("iter %d: %v\n", i, time.Since(t0))
			}
			return
		}
	}
	fmt.Printf("GPU forward OK — timing 3 (%s @%d)\n", model, b.Imgsz)
	for i := range 3 {
		t0 := time.Now()
		if err = run(x); err != nil {
			panic(err)
		}
		fmt.Printf("iter %d: %v\n", i, time.Since(t0))
	}
}

// randnInput builds a seeded-standard-normal input [1,3,sz,sz] — probe 用
// 确定性随机输入（种子固定跨机一致），避免全零输入的退化动力学。
func randnInput(sz int) (*gotorch.Tensor[float32], error) {
	rng := rand.New(rand.NewSource(0))
	x := make([]float32, 1*3*sz*sz)
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	return gotorch.New(x, 1, 3, sz, sz)
}

// randnInputBatch = randnInput with batch bN ([bN,3,sz,sz], 同一种子逐样本).
func randnInputBatch(sz, bN int) (*gotorch.Tensor[float32], error) {
	rng := rand.New(rand.NewSource(0))
	x := make([]float32, bN*3*sz*sz)
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	return gotorch.New(x, bN, 3, sz, sz)
}

// setWarmup applies the ultralytics warmup interp at iteration ni over
// nw=3 (bias lr 0.1→lr0 向下、其余 lr 0→lr0、momentum 0.8→0.937)：组 0 是
// bias 组，与 engine/trainer.py warmup 段同式。f 已钳到 ≤1——warmup 之后
// 保持 lr0/0.937，不再线性外插。
func setWarmup(opt *optim.SGD[float32], ni float64) {
	const lr0, momEnd, warmupBiasLr, nw = 0.01, 0.937, 0.1, 3.0
	f := ni / nw
	if f > 1 {
		f = 1
	}
	g := opt.Groups()
	for i := range g {
		g[i].LR = lr0 * f
		g[i].Momentum = 0.8 + (momEnd-0.8)*f
	}
	if len(g) > 1 {
		g[0].LR = warmupBiasLr + (lr0-warmupBiasLr)*f
	}
}

// buildDualSGD builds the official dual-group SGD over a model's parameters
// (group 0 bias 免 decay，group 1 the rest)；GPU 可用的 momentum 形态。
func buildDualSGD(params iter.Seq2[string, *gotorch.Tensor[float32]]) *optim.SGD[float32] {
	var bias, rest []*gotorch.Tensor[float32]
	for name, p := range params {
		if strings.Contains(name, "bias") {
			bias = append(bias, p)
		} else {
			rest = append(rest, p)
		}
	}
	return optim.NewSGDGroups(optim.Hyper{LR: 0.01, Momentum: 0.937},
		[]optim.ParamGroup[float32]{{Params: bias}, {Params: rest}})
}

// probeTrain: staged resident-training chain locator (64² smoke shapes).
// 输入用种子化 randn 而非全零：零图让同层所有空间位置预测逐位相同，TAL
// aligner 指标跨层并列，topk 选择落在刀刃上——内核 ±1e-6 噪声即可翻转
// 正样本集合，loss/梯度在步间跳变一个量级（v8n/v10n/v26n cls NaN 的探针
// 域根因之一）。randn 让预测位置可分，动力学对齐真实训练。
func probeTrain(b reg.Build, model string) {
	if *imgszFlag > 0 {
		b.Imgsz = *imgszFlag
	} else {
		b.Imgsz = 64
	}
	b.M.Train(true)
	step("build", nil)
	if err := gpu.SwapParamsResident(b.Root); err != nil {
		panic(err)
	}
	step("SwapParamsResident", nil)
	if err := train.EnableGrad(b.M); err != nil {
		panic(err)
	}
	step("EnableGrad", nil)

	xh, err := randnInputBatch(b.Imgsz, *batchFlagN)
	if err != nil {
		panic(err)
	}
	// 输入也驻留（训练真实路径）
	xr, rerr := gpu.Resident(xh)
	if rerr != nil {
		panic(rerr)
	}
	gm, ok := any(b.M).(train.GateModel)
	if !ok {
		// 端到端双头版本（v10/v26）：one2many + detached one2one 走 E2E loss
		gd, dual := any(b.M).(train.GateDualModel)
		if !dual {
			// darknet/v6 系：raw 前向 + 各家 loss（v7 三头 raw、v4 三头
			// yolo、v1/v2 单 raw 面、v6 cls+distri 双输出）
			if v7m, isV7 := any(b.M).(interface {
				ForwardTrain(*gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error)
			}); isV7 && model == "v7" {
				probeTrainV7(v7m, b, model, xr)
				return
			}
			if v4m, isV4 := any(b.M).(interface {
				ForwardTrain(*gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error)
			}); isV4 && model == "v4" {
				probeTrainV4(v4m, b, model, xr)
				return
			}
			if v6m, isV6 := any(b.M).(interface {
				ForwardTrain(*gotorch.Tensor[float32]) (*gotorch.Tensor[float32], *gotorch.Tensor[float32], error)
			}); isV6 && model == "v6" {
				probeTrainV6(v6m, b, model, xr)
				return
			}
			// v1/v2：raw 面 [B, 1470]/[B, 125·13·13] + 各家 region SSE
			if m1, isM := any(b.M).(interface {
				Forward(*gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error)
			}); isM && (model == "v1" || model == "v2") {
				probeTrainRegion(m1, b, model, xr)
				return
			}
			panic("model is neither GateModel, GateDualModel nor darknet/v6-raw")
		}
		probeTrainE2E(gd, b, model, xr)
		return
	}
	box, cls, shapes, err := gm.ForwardTrain(xr)
	step("ForwardTrain(resident-in)", err)
	// 同步定位：前向尾内核的异步 ILLEGAL_ADDRESS 会在首个 D2H 浮出
	if _, err := gpu.Fetch(box); err != nil {
		fmt.Printf("BREAK at Fetch(box) — forward-tail async kernel: %v\n", err)
		os.Exit(0)
	}
	if _, err := gpu.Fetch(cls); err != nil {
		fmt.Printf("BREAK at Fetch(cls) — forward-tail async kernel: %v\n", err)
		os.Exit(0)
	}
	fmt.Println("ok: Fetch(box/cls) — forward sync clean")

	nc := reg.DefaultNC(model)
	loss := train.NewDetectionLoss(nc, 16, []int{8, 16, 32})
	targets := make([][]train.Target, xr.Impl.Sizes[0])
	for i := range targets {
		targets[i] = []train.Target{{Cls: 1, X: 0.5, Y: 0.5, W: 0.2, H: 0.3}}
	}
	// 官方 warmup 三件套 + bias/rest 双组——v8n 分支与 E2E 分支同口径。
	// SGD 走 momentum 形态：gotorch GPU SGD 无 wd/nesterov 设备路径
	// （显式 panic），3 步 smoke 内二者对动力学影响可忽略，warmup 才是
	// 主导项
	opt := buildDualSGD(gm.Parameters())
	for st := 1; st <= *stepsFlag; st++ {
		setWarmup(opt, float64(st-1))
		box, cls, _, err := gm.ForwardTrain(xr)
		if err != nil {
			fmt.Printf("BREAK at ForwardTrain step %d: %v\n", st, err)
			os.Exit(0)
		}
		items, total, err := loss.Loss(box, cls, shapes, targets)
		if err != nil {
			fmt.Printf("BREAK at Loss step %d: %v\n", st, err)
			os.Exit(0)
		}
		if err := total.Backward(nil); err != nil {
			fmt.Printf("BREAK at Backward step %d: %v\n", st, err)
			os.Exit(0)
		}
		opt.Step(nil)
		lb, lc := gpu.CensusResident()
		fmt.Printf("census: step %d live %.1f MiB / %d bufs\n", st, float64(lb)/(1<<20), lc)
		fmt.Printf("ok: step %d loss=[%v %v %v]\n", st, items[0], items[1], items[2])
		for _, it := range items {
			if math.IsNaN(it) || math.IsInf(it, 0) {
				fmt.Println("BREAK: non-finite loss")
				os.Exit(0)
			}
		}
	}
	fmt.Println("ok: TRAINING CHAIN FULLY RESIDENT (3 steps, finite losses)")
}

// probeTrainRegion is probeTrain for darknet v1/v2: the raw [B, per] region
// face + the respective SSE loss (V1Loss / V2Loss).
func probeTrainRegion(m interface {
	Forward(*gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error)
}, b reg.Build, model string, xr *gotorch.Tensor[float32]) {
	raw, err := m.Forward(xr)
	step("Forward(resident-in)", err)
	if _, err := gpu.Fetch(raw); err != nil {
		fmt.Printf("BREAK at Fetch(raw) — forward-tail async kernel: %v\n", err)
		os.Exit(0)
	}
	fmt.Println("ok: Fetch(raw) — forward sync clean")

	var loss interface {
		Loss(*gotorch.Tensor[float32], [][]train.Target) ([3]float64, *gotorch.Tensor[float32], error)
	}
	if model == "v1" {
		lv1 := train.NewV1Loss(3)
		lv1.Classes = reg.DefaultNC(model)
		lv1.Side = 7 // v1 头输出恒 7×7 网格（darknet v1 结构固定）
		loss = lv1
	} else {
		lv2 := train.NewV2Loss()
		lv2.Classes = reg.DefaultNC(model)
		lv2.GW, lv2.GH = b.Imgsz/32, b.Imgsz/32 // stride 32 网格随 imgsz 走
		loss = lv2
	}
	targets := make([][]train.Target, xr.Impl.Sizes[0])
	for i := range targets {
		targets[i] = []train.Target{{Cls: 1, X: 0.5, Y: 0.5, W: 0.2, H: 0.3}}
	}
	var params []*gotorch.Tensor[float32]
	for _, p := range nn.Parameters[float32](b.Root) {
		params = append(params, p)
	}
	opt := optim.NewSGD(params, optim.WithLR(0.01), optim.WithMomentum(0.937))
	for st := 1; st <= *stepsFlag; st++ {
		raw, err := m.Forward(xr)
		if err != nil {
			fmt.Printf("BREAK at Forward step %d: %v\n", st, err)
			os.Exit(0)
		}
		items, total, err := loss.Loss(raw, targets)
		if err != nil {
			fmt.Printf("BREAK at Loss step %d: %v\n", st, err)
			os.Exit(0)
		}
		if err := total.Backward(nil); err != nil {
			fmt.Printf("BREAK at Backward step %d: %v\n", st, err)
			os.Exit(0)
		}
		opt.Step(nil)
		lb, lc := gpu.CensusResident()
		fmt.Printf("census: step %d live %.1f MiB / %d bufs\n", st, float64(lb)/(1<<20), lc)
		fmt.Printf("ok: step %d loss=[%v %v %v]\n", st, items[0], items[1], items[2])
		for _, it := range items {
			if math.IsNaN(it) || math.IsInf(it, 0) {
				fmt.Println("BREAK: non-finite loss")
				os.Exit(0)
			}
		}
	}
	fmt.Println("ok: TRAINING CHAIN FULLY RESIDENT (3 steps, finite losses)")
}

// probeTrainV4 is probeTrain for darknet v4: three [yolo] head raws +
// train.V4Loss on 608² geometry (probe feeds 64² smoke shapes).
func probeTrainV4(raw interface {
	ForwardTrain(*gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error)
}, b reg.Build, model string, xr *gotorch.Tensor[float32]) {
	heads, err := raw.ForwardTrain(xr)
	step("ForwardTrain(resident-in)", err)
	for i, h := range heads {
		if _, err := gpu.Fetch(h); err != nil {
			fmt.Printf("BREAK at Fetch(head%d) — forward-tail async kernel: %v\n", i, err)
			os.Exit(0)
		}
	}
	fmt.Println("ok: Fetch(heads) — forward sync clean")

	// yolov4.cfg head specs (train/v4_gate_test.go): 80 classes, strides 8/16/32
	nc := reg.DefaultNC(model)
	// 共享 9 锚表（train/v4_gate_test.go 同构），64² smoke：网格 8/4/2
	anchors9 := []float64{12, 16, 19, 36, 40, 28, 36, 75, 76, 55, 72, 146, 142, 110, 192, 243, 459, 401}
	headsSpec := []train.V4HeadSpec{
		{Mask: []int{0, 1, 2}, Anchors: anchors9, LW: b.Imgsz / 8, LH: b.Imgsz / 8, ScaleXY: 1.2, Classes: nc},
		{Mask: []int{3, 4, 5}, Anchors: anchors9, LW: b.Imgsz / 16, LH: b.Imgsz / 16, ScaleXY: 1.1, Classes: nc},
		{Mask: []int{6, 7, 8}, Anchors: anchors9, LW: b.Imgsz / 32, LH: b.Imgsz / 32, ScaleXY: 1.05, Classes: nc},
	}
	loss := train.NewV4Loss(headsSpec, b.Imgsz, b.Imgsz)
	targets := make([][]train.Target, xr.Impl.Sizes[0])
	for i := range targets {
		targets[i] = []train.Target{{Cls: 1, X: 0.5, Y: 0.5, W: 0.2, H: 0.3}}
	}
	var params []*gotorch.Tensor[float32]
	for _, p := range nn.Parameters[float32](b.Root) {
		params = append(params, p)
	}
	opt := optim.NewSGD(params, optim.WithLR(0.01), optim.WithMomentum(0.937))
	for st := 1; st <= *stepsFlag; st++ {
		heads, err := raw.ForwardTrain(xr)
		if err != nil {
			fmt.Printf("BREAK at ForwardTrain step %d: %v\n", st, err)
			os.Exit(0)
		}
		items, total, err := loss.Loss(heads, targets)
		if err != nil {
			fmt.Printf("BREAK at Loss step %d: %v\n", st, err)
			os.Exit(0)
		}
		if err := total.Backward(nil); err != nil {
			fmt.Printf("BREAK at Backward step %d: %v\n", st, err)
			os.Exit(0)
		}
		opt.Step(nil)
		lb, lc := gpu.CensusResident()
		fmt.Printf("census: step %d live %.1f MiB / %d bufs\n", st, float64(lb)/(1<<20), lc)
		fmt.Printf("ok: step %d loss=[%v %v %v]\n", st, items[0], items[1], items[2])
		for _, it := range items {
			if math.IsNaN(it) || math.IsInf(it, 0) {
				fmt.Println("BREAK: non-finite loss")
				os.Exit(0)
			}
		}
	}
	fmt.Println("ok: TRAINING CHAIN FULLY RESIDENT (3 steps, finite losses)")
}

// probeTrainV6 is probeTrain for v6: cls logits + reg distri dual outputs +
// train.V6Loss on 64² smoke shapes.
func probeTrainV6(raw interface {
	ForwardTrain(*gotorch.Tensor[float32]) (*gotorch.Tensor[float32], *gotorch.Tensor[float32], error)
}, b reg.Build, model string, xr *gotorch.Tensor[float32]) {
	cls, distri, err := raw.ForwardTrain(xr)
	step("ForwardTrain(resident-in)", err)
	if _, err := gpu.Fetch(cls); err != nil {
		fmt.Printf("BREAK at Fetch(cls) — forward-tail async kernel: %v\n", err)
		os.Exit(0)
	}
	if _, err := gpu.Fetch(distri); err != nil {
		fmt.Printf("BREAK at Fetch(distri) — forward-tail async kernel: %v\n", err)
		os.Exit(0)
	}
	fmt.Println("ok: Fetch(cls/distri) — forward sync clean")

	nc := reg.DefaultNC(model)
	loss := train.NewV6Loss(nc, b.Imgsz, b.Imgsz)
	targets := make([][]train.Target, xr.Impl.Sizes[0])
	for i := range targets {
		targets[i] = []train.Target{{Cls: 1, X: 0.5, Y: 0.5, W: 0.2, H: 0.3}}
	}
	var params []*gotorch.Tensor[float32]
	for _, p := range nn.Parameters[float32](b.Root) {
		params = append(params, p)
	}
	opt := optim.NewSGD(params, optim.WithLR(0.01), optim.WithMomentum(0.937))
	for st := 1; st <= *stepsFlag; st++ {
		cls, distri, err := raw.ForwardTrain(xr)
		if err != nil {
			fmt.Printf("BREAK at ForwardTrain step %d: %v\n", st, err)
			os.Exit(0)
		}
		items, total, err := loss.Loss(cls, distri, targets)
		if err != nil {
			fmt.Printf("BREAK at Loss step %d: %v\n", st, err)
			os.Exit(0)
		}
		if err := total.Backward(nil); err != nil {
			fmt.Printf("BREAK at Backward step %d: %v\n", st, err)
			os.Exit(0)
		}
		opt.Step(nil)
		lb, lc := gpu.CensusResident()
		fmt.Printf("census: step %d live %.1f MiB / %d bufs\n", st, float64(lb)/(1<<20), lc)
		fmt.Printf("ok: step %d loss=[%v %v %v]\n", st, items[0], items[1], items[2])
		for _, it := range items {
			if math.IsNaN(it) || math.IsInf(it, 0) {
				fmt.Println("BREAK: non-finite loss")
				os.Exit(0)
			}
		}
	}
	fmt.Println("ok: TRAINING CHAIN FULLY RESIDENT (3 steps, finite losses)")
}

// probeTrainV7 is probeTrain for darknet v7: ForwardTrain returns the three
// raw IDetect head outputs; the loss is train.V7Loss on 640² geometry (the
// probe feeds 64² input, matching the smoke shapes of the other probes).
func probeTrainV7(raw interface {
	ForwardTrain(*gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error)
}, b reg.Build, model string, xr *gotorch.Tensor[float32]) {
	heads, err := raw.ForwardTrain(xr)
	step("ForwardTrain(resident-in)", err)
	for i, h := range heads {
		if _, err := gpu.Fetch(h); err != nil {
			fmt.Printf("BREAK at Fetch(head%d) — forward-tail async kernel: %v\n", i, err)
			os.Exit(0)
		}
	}
	fmt.Println("ok: Fetch(heads) — forward sync clean")

	// v7 anchors in grid units per level (v7/v7.go anchors var)
	anchors := [][][]float64{
		{{1.5, 2.0}, {2.375, 4.5}, {5.0, 3.5}},
		{{2.25, 4.6875}, {4.75, 3.4375}, {4.5, 9.125}},
		{{4.4375, 3.4375}, {6.0, 7.59375}, {14.34375, 12.53125}},
	}
	nc := reg.DefaultNC(model)
	loss := train.NewV7Loss(anchors, nc, b.Imgsz, b.Imgsz)
	targets := make([][]train.Target, xr.Impl.Sizes[0])
	for i := range targets {
		targets[i] = []train.Target{{Cls: 1, X: 0.5, Y: 0.5, W: 0.2, H: 0.3}}
	}
	var params []*gotorch.Tensor[float32]
	for _, p := range nn.Parameters[float32](b.Root) {
		params = append(params, p)
	}
	opt := optim.NewSGD(params, optim.WithLR(0.01), optim.WithMomentum(0.937))
	for st := 1; st <= *stepsFlag; st++ {
		heads, err := raw.ForwardTrain(xr)
		if err != nil {
			fmt.Printf("BREAK at ForwardTrain step %d: %v\n", st, err)
			os.Exit(0)
		}
		items, total, err := loss.Loss(heads, targets)
		if err != nil {
			fmt.Printf("BREAK at Loss step %d: %v\n", st, err)
			os.Exit(0)
		}
		if err := total.Backward(nil); err != nil {
			fmt.Printf("BREAK at Backward step %d: %v\n", st, err)
			os.Exit(0)
		}
		opt.Step(nil)
		lb, lc := gpu.CensusResident()
		fmt.Printf("census: step %d live %.1f MiB / %d bufs\n", st, float64(lb)/(1<<20), lc)
		fmt.Printf("ok: step %d loss=[%v %v %v]\n", st, items[0], items[1], items[2])
		for _, it := range items {
			if math.IsNaN(it) || math.IsInf(it, 0) {
				fmt.Println("BREAK: non-finite loss")
				os.Exit(0)
			}
		}
	}
	fmt.Println("ok: TRAINING CHAIN FULLY RESIDENT (3 steps, finite losses)")
}

// probeTrainE2E is probeTrain for end-to-end dual-head models (v10/v26):
// total = o2m·one2many + o2o·one2one (torch E2ELoss weighting).
func probeTrainE2E(gd train.GateDualModel, b reg.Build, model string, xr *gotorch.Tensor[float32]) {
	// 官方 E2E 动力学：lr0=0.01 常数 + momentum 0.937 会梯度爆炸 NaN，根因
	// 是缺 ultralytics warmup（engine/trainer.py warmup 段）。3 步 smoke 即
	// warmup 初段 interp（nw=3，经 setWarmup 统一施加），两参数组按
	// train.NewSGD 的 bias/rest 拆分。输入退化动力学见 probeTrain 注释。
	box, cls, _, _, _, err := gd.ForwardTrainDual(xr)
	step("ForwardTrainDual(resident-in)", err)
	// 同步定位：前向尾内核的异步 ILLEGAL_ADDRESS 会在首个 D2H 浮出
	if _, err := gpu.Fetch(box); err != nil {
		fmt.Printf("BREAK at Fetch(box) — forward-tail async kernel: %v\n", err)
		os.Exit(0)
	}
	if _, err := gpu.Fetch(cls); err != nil {
		fmt.Printf("BREAK at Fetch(cls) — forward-tail async kernel: %v\n", err)
		os.Exit(0)
	}
	fmt.Println("ok: Fetch(box/cls) — forward sync clean")

	nc := reg.DefaultNC(model)
	regMax := 16
	if model == "v26n" {
		regMax = 1
	}
	lossOM := train.NewDetectionLoss(nc, regMax, []int{8, 16, 32})
	lossOO := train.NewDetectionLoss(nc, regMax, []int{8, 16, 32})
	lossOO.SetTopk(7, 1)
	targets := make([][]train.Target, xr.Impl.Sizes[0])
	for i := range targets {
		targets[i] = []train.Target{{Cls: 1, X: 0.5, Y: 0.5, W: 0.2, H: 0.3}}
	}
	opt := buildDualSGD(gd.Parameters())
	e2eStep := func(box, cls, box2, cls2 *gotorch.Tensor[float32], shapes [][2]int, st int) error {
		itemsOM, totalOM, err := lossOM.Loss(box, cls, shapes, targets)
		if err != nil {
			return fmt.Errorf("loss OM: %w", err)
		}
		itemsOO, totalOO, err := lossOO.Loss(box2, cls2, shapes, targets)
		if err != nil {
			return fmt.Errorf("loss OO: %w", err)
		}
		wOM, err := totalOM.MulS(0.8)
		if err != nil {
			return err
		}
		wOO, err := totalOO.MulS(0.2)
		if err != nil {
			return err
		}
		total, err := wOM.Add(wOO)
		if err != nil {
			return err
		}
		if err := total.Backward(nil); err != nil {
			return fmt.Errorf("backward: %w", err)
		}
		opt.Step(nil)
		fmt.Printf("ok: step %d om=%v oo=%v\n", st, itemsOM, itemsOO)
		for _, it := range itemsOM {
			if math.IsNaN(it) || math.IsInf(it, 0) {
				return fmt.Errorf("non-finite om loss %v", it)
			}
		}
		return nil
	}
	for st := 1; st <= *stepsFlag; st++ {
		box, cls, box2, cls2, shapes, err := gd.ForwardTrainDual(xr)
		if err != nil {
			fmt.Printf("BREAK at ForwardTrainDual step %d: %v\n", st, err)
			os.Exit(0)
		}
		if err := e2eStep(box, cls, box2, cls2, shapes, st); err != nil {
			fmt.Printf("BREAK at step %d: %v\n", st, err)
			os.Exit(0)
		}
	}
	fmt.Println("ok: TRAINING CHAIN FULLY RESIDENT (3 steps, finite losses)")
}
