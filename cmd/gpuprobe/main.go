// gpuprobe: v8n 推理的 GPU 路径可行性探针——参数/输入全部驻留，
// 计时 5 次前向。用法：go run ./cmd/gpuprobe -weights testdata/yolov8n.safetensors
package main

import (
	"flag"
	"fmt"
	"time"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/gpu"
	"github.com/aixfoundry/goyolo/v8"
)

func main() {
	w := flag.String("weights", "testdata/yolov8n.safetensors", "")
	flag.Parse()
	m, err := v8.Load[float32]("n", 80, *w)
	if err != nil {
		panic(err)
	}
	m.Train(false)
	if err := gpu.SwapParamsResident(&m.Module); err != nil {
		panic(err)
	}
	n, res := 0, 0
	miss := ""
	for name, p := range m.Parameters() {
		n++
		if p.Impl.Dev != nil {
			res++
		} else if len(miss) < 80 {
			miss += name + " "
		}
	}
	fmt.Println("params:", n, "resident:", res, "miss:", miss)
	xh, err := gotorch.New(make([]float32, 1*3*640*640), 1, 3, 640, 640)
	if err != nil {
		panic(err)
	}
	x, err := gpu.Resident(xh)
	if err != nil {
		panic(err)
	}
	for i := range 2 {
		if _, err = m.Forward(x); err != nil {
			panic(fmt.Errorf("forward %d: %w", i, err))
		}
	}
	fmt.Println("GPU forward OK — timing 5")
	for i := range 5 {
		t0 := time.Now()
		if _, err = m.Forward(x); err != nil {
			panic(err)
		}
		fmt.Printf("iter %d: %v\n", i, time.Since(t0))
	}
}
