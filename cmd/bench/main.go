// goyolo-bench: 训练/推理单步计时基准（gotorch CPU 路径；simd 构建经
// GOEXPERIMENT=simd 重编译测得）。
//
//	推理：go run ./cmd/bench -mode infer -model v8n -weights testdata/yolov8n.safetensors
//	训练：go run ./cmd/bench -mode train -model v8n -weights testdata/yolov8n.safetensors
//
// 训练步 = forward + loss + backward + SGD step，与 PyTorch 对照脚本
// （tools/bench_torch.py）的 forward + loss + backward + SGD 一一对应，
// 双方共用同一固定输入与目标（种子固定，非随机流）。
package main

import (
	"flag"
	"fmt"
	"time"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/optim"

	"github.com/aixfoundry/goyolo/train"
	"github.com/aixfoundry/goyolo/v8"
)

func main() {
	mode := flag.String("mode", "infer", "infer | train")
	size := flag.String("size", "n", "model size letter (n/s/m)")
	weights := flag.String("weights", "testdata/yolov8n.safetensors", "")
	batch := flag.Int("batch", 4, "batch size")
	imgsz := flag.Int("imgsz", 320, "input size")
	iters := flag.Int("iters", 10, "timed iterations")
	warmup := flag.Int("warmup", 2, "warmup iterations")
	flag.Parse()

	m, err := v8.Load[float32](*size, 80, *weights)
	if err != nil {
		panic(err)
	}
	if err := train.EnableGrad(m); err != nil {
		panic(err)
	}
	m.Train(true)
	x, err := gotorch.New(make([]float32, *batch*3*(*imgsz)*(*imgsz)), *batch, 3, *imgsz, *imgsz)
	if err != nil {
		panic(err)
	}
	batches := make([][]train.Target, *batch)
	for b := range *batch {
		batches[b] = []train.Target{
			{Cls: 5, X: 0.35, Y: 0.35, W: 0.25, H: 0.25},
			{Cls: 0, X: 0.72, Y: 0.62, W: 0.3, H: 0.3},
		}
	}
	loss := train.NewDetectionLoss(80, 16, []int{8, 16, 32})
	var params []*gotorch.Tensor[float32]
	for _, p := range m.Parameters() {
		params = append(params, p)
	}
	opt := optim.NewSGD(params, optim.WithLR(0.01), optim.WithMomentum(0.937), optim.WithWeightDecay(0.0005))

	step := func() error {
		if *mode == "infer" {
			_, err := m.Forward(x)
			return err
		}
		box, cls, shapes, ferr := m.ForwardTrain(x)
		if ferr != nil {
			return ferr
		}
		_, total, lerr := loss.Loss(box, cls, shapes, batches)
		if lerr != nil {
			return lerr
		}
		if berr := total.Backward(nil); berr != nil {
			return berr
		}
		opt.Step(nil)
		opt.ZeroGrad()
		return nil
	}
	for i := range *warmup {
		if err := step(); err != nil {
			panic(fmt.Errorf("warmup %d: %w", i, err))
		}
	}
	var total time.Duration
	best := time.Duration(1 << 62)
	for i := range *iters {
		t0 := time.Now()
		if err := step(); err != nil {
			panic(fmt.Errorf("iter %d: %w", i, err))
		}
		d := time.Since(t0)
		total += d
		if d < best {
			best = d
		}
	}
	fmt.Printf("mode=%s model=v8%s imgsz=%d batch=%d mean=%v best=%v iters=%d\n",
		*mode, *size, *imgsz, *batch, total/time.Duration(*iters), best, *iters)
}
