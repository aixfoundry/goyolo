// gpuprobetrain: v8n 训练链 GPU 驻留探针——定位 loss/backward 链的
// 第一个驻留断点（逐段报告）。用法：go run ./cmd/gpuprobetrain
package main

import (
	"flag"
	"fmt"
	"math"
	"os"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/gpu"
	"github.com/aixfoundry/gotorch/nn"
	"github.com/aixfoundry/gotorch/optim"

	"github.com/aixfoundry/goyolo/cmd/internal/reg"
	"github.com/aixfoundry/goyolo/train"
)

func step(name string, err error) {
	if err != nil {
		fmt.Printf("BREAK at %s: %v\n", name, err)
		os.Exit(0)
	}
	fmt.Printf("ok: %s\n", name)
}

func main() {
	model := flag.String("model", "v11n", "registry key")
	weights := flag.String("weights", "testdata/yolo11n.safetensors", "init weights path")
	flag.Parse()
	build, ok := reg.Registry()[*model]
	if !ok {
		panic("unknown model")
	}
	b, err := build(reg.DefaultNC(*model), *weights)
	if err != nil {
		panic(err)
	}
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

	nc := reg.DefaultNC(*model)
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
