// gpuprobe: 全版本 GPU 推理可行性探针——参数/输入驻留后各跑一次前向。
// 用法：go run ./cmd/gpuprobe -model v8n [-weights …]
package main

import (
	"flag"
	"fmt"
	"time"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/gpu"

	"github.com/aixfoundry/goyolo/cmd/internal/reg"
)

// inferrer is the unified inference surface (all version Models expose it).
type inferrer interface {
	Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error)
}

func main() {
	model := flag.String("model", "v8n", "registry key")
	flag.Parse()
	build, ok := reg.Registry()[*model]
	if !ok {
		panic(fmt.Errorf("unknown model %q", *model))
	}
	w := reg.DefaultWeights(*model)
	b, err := build(reg.DefaultNC(*model), w)
	if err != nil {
		panic(err)
	}
	if b.Imgsz == 0 {
		b.Imgsz = 640 // v8-family default
	}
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
		panic(fmt.Errorf("model %q has no Forward", *model))
	}
	for i := range 2 {
		if _, err = inf.Forward(x); err != nil {
			panic(fmt.Errorf("forward %d: %w", i, err))
		}
	}
	fmt.Printf("GPU forward OK — timing 3 (%s @%d)\n", *model, b.Imgsz)
	for i := range 3 {
		t0 := time.Now()
		if _, err = inf.Forward(x); err != nil {
			panic(err)
		}
		fmt.Printf("iter %d: %v\n", i, time.Since(t0))
	}
}
