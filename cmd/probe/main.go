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
	"math"
	"os"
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

// step reports each probe stage; the first break exits with its location.
func step(name string, err error) {
	if err != nil {
		fmt.Printf("BREAK at %s: %v\n", name, err)
		os.Exit(0)
	}
	fmt.Printf("ok: %s\n", name)
}

func main() {
	model := flag.String("model", "v8n", "registry key")
	weights := flag.String("weights", "", "init weights path (default per model)")
	mode := flag.String("mode", "infer", "infer|train")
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
		probeInfer(b, *model)
		return
	}
	probeTrain(b, *model)
}

// probeInfer: resident forward feasibility + timing.
func probeInfer(b reg.Build, model string) {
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
	run := func(x *gotorch.Tensor[float32]) error {
		// v6/v7: ForwardRaw 驻留安全，解码在宿主（Fetch 后）
		if ri, ok := any(b.M).(interface {
			ForwardRaw(*gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error)
			DecodeRaw(*gotorch.Tensor[float32], float64, float64) []goyolo.Det
		}); ok {
			raw, err := ri.ForwardRaw(x)
			if err != nil {
				return err
			}
			yh, err := gpu.Fetch(raw)
			if err != nil {
				return err
			}
			ri.DecodeRaw(yh, 0.25, 0.45)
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
	fmt.Printf("GPU forward OK — timing 3 (%s @%d)\n", model, b.Imgsz)
	for i := range 3 {
		t0 := time.Now()
		if err = run(x); err != nil {
			panic(err)
		}
		fmt.Printf("iter %d: %v\n", i, time.Since(t0))
	}
}

// probeTrain: staged resident-training chain locator (64² smoke shapes).
func probeTrain(b reg.Build, model string) {
	b.Imgsz = 64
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

	xh, err := gotorch.New(make([]float32, 1*3*b.Imgsz*b.Imgsz), 1, 3, b.Imgsz, b.Imgsz)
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
		panic("model is not a GateModel")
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
	targets := [][]train.Target{{{Cls: 1, X: 0.5, Y: 0.5, W: 0.2, H: 0.3}}}
	var params []*gotorch.Tensor[float32]
	for _, p := range nn.Parameters[float32](b.Root) {
		params = append(params, p)
	}
	opt := optim.NewSGD(params, optim.WithLR(0.01), optim.WithMomentum(0.937))
	for st := 1; st <= 3; st++ {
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
