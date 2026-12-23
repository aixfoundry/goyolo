// goyolo-bench: 全版本训练/推理单步计时基准（gotorch CPU 路径；simd 构建
// 经 GOEXPERIMENT=simd 重编译测得；GPU 路径见 cmd/gpuprobe）。
//
//	推理：go run ./cmd/bench -mode infer -model v8n -weights testdata/yolov8n.safetensors
//	训练：go run ./cmd/bench -mode train -model v8n -weights testdata/yolov8n.safetensors
//
// 训练步 = forward + loss + backward + SGD step（lr .01, momentum .937,
// wd 5e-4），与 PyTorch 对照脚本 tools/bench_torch.py 一一对应，双方共用
// 同一固定输入与目标（种子固定）。推理 = 纯前向。
//
// -imgsz 0 = 各版本原生训练尺寸（v1 448 / v2 416 / v4 608 / 其余 640）。
package main

import (
	"flag"
	"fmt"
	"time"

	"github.com/aixfoundry/gotorch"

	"github.com/aixfoundry/goyolo/cmd/internal/reg"
	"github.com/aixfoundry/goyolo/train"
)

// inferrer is the unified inference surface: every version's Model exposes
// Forward(x) → raw head output ([1, 8400, 85] for v3-v26, darknet grids for
// v1/v2/v4).
type inferrer interface {
	Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error)
}

func main() {
	mode := flag.String("mode", "infer", "infer | train")
	model := flag.String("model", "v8n", "v1..v13, v26 (sizes: v8s/m, v5nu, v3u, v9t …)")
	// sized families (v8s/m, v5n, …) are separate registry keys — no size arg
	nc := flag.Int("nc", 0, "class count (0 = checkpoint default: 80 COCO / 20 VOC)")
	weights := flag.String("weights", "", "checkpoint (empty = testdata default)")
	batch := flag.Int("batch", 4, "batch size")
	imgsz := flag.Int("imgsz", 0, "input size (0 = version native)")
	iters := flag.Int("iters", 10, "timed iterations")
	warmup := flag.Int("warmup", 2, "warmup iterations")
	flag.Parse()

	build, ok := reg.Registry()[*model]
	if !ok {
		panic(fmt.Errorf("unknown model %q", *model))
	}
	w := *weights
	if w == "" {
		w = reg.DefaultWeights(*model)
	}
	k := *nc
	if k == 0 {
		k = reg.DefaultNC(*model)
	}
	b, err := build(k, w)
	if err != nil {
		panic(err)
	}
	if *imgsz == 0 {
		*imgsz = b.Imgsz
		if *imgsz == 0 {
			*imgsz = 640
		}
	}
	x, err := gotorch.New(make([]float32, *batch*3*(*imgsz)*(*imgsz)), *batch, 3, *imgsz, *imgsz)
	if err != nil {
		panic(err)
	}
	batches := make([][]train.Target, *batch)
	for bI := range *batch {
		batches[bI] = []train.Target{
			{Cls: 5, X: 0.35, Y: 0.35, W: 0.25, H: 0.25},
			{Cls: 0, X: 0.72, Y: 0.62, W: 0.3, H: 0.3},
		}
	}

	if *mode == "train" {
		// Load/LoadWeights leave parameters grad-free (inference); the
		// training step needs leaves on the graph.
		if err := train.EnableGrad(b.M); err != nil {
			panic(err)
		}
		b.M.Train(true)
	}

	step := func() error {
		if *mode == "infer" {
			inf, ok := any(b.M).(inferrer)
			if !ok {
				return fmt.Errorf("model %q has no Forward", *model)
			}
			_, err := inf.Forward(x)
			return err
		}
		_, total, err := b.Step(x, batches)
		if err != nil {
			return err
		}
		if err := total.Backward(nil); err != nil {
			return err
		}
		opt := b.Opt()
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
	fmt.Printf("mode=%s model=%s imgsz=%d batch=%d mean=%v best=%v iters=%d\n",
		*mode, *model, *imgsz, *batch, total/time.Duration(*iters), best, *iters)
}
