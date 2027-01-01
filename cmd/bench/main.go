// goyolo-bench: 全版本训练/推理单步计时基准（-device cpu | gpu）。
//
//	CPU: go run ./cmd/bench -mode infer -model v8n -weights testdata/yolov8n.safetensors
//	     simd 构建经 GOEXPERIMENT=simd 重编译测得
//	GPU: CUDA_VISIBLE_DEVICES=2 go run ./cmd/bench -device gpu -model v8n [-mode train] [-mem]
//
// 训练步 = forward + loss + backward + SGD step（lr .01, momentum .937；
// CPU 另带 wd 5e-4），与 PyTorch 对照脚本 tools/bench_torch.py 一一对应，
// 双方共用同一固定输入与目标（种子固定）。推理 = 纯前向。
//
// -imgsz 0 = 各版本原生训练尺寸（v1 448 / v2 416 / v4 608 / 其余 640）。
package main

import (
	"flag"
	"fmt"
	"time"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/gpu"
	"github.com/aixfoundry/gotorch/nn"
	"github.com/aixfoundry/gotorch/optim"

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
	device := flag.String("device", "cpu", "cpu | gpu")
	model := flag.String("model", "v8n", "v1..v13, v26 (sizes: v8s/m, v5nu, v3u, v9t …)")
	// sized families (v8s/m, v5n, …) are separate registry keys — no size arg
	nc := flag.Int("nc", 0, "class count (0 = checkpoint default: 80 COCO / 20 VOC)")
	weights := flag.String("weights", "", "checkpoint (empty = testdata default)")
	batch := flag.Int("batch", 2, "batch size")
	imgsz := flag.Int("imgsz", 0, "input size (0 = version native)")
	iters := flag.Int("iters", 10, "timed iterations")
	warmup := flag.Int("warmup", 2, "warmup iterations")
	mem := flag.Bool("mem", false, "gpu: report resident-memory peak (CensusPeak)")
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

	var x *gotorch.Tensor[float32]
	var gpuOpt optim.Optimizer[float32]
	var firstParam *gotorch.Tensor[float32]
	if *device == "gpu" {
		if err := gpu.SwapParamsResident(b.Root); err != nil {
			panic(err)
		}
		xh, err := gotorch.New(make([]float32, *batch*3*(*imgsz)*(*imgsz)), *batch, 3, *imgsz, *imgsz)
		if err != nil {
			panic(err)
		}
		x, err = gpu.Resident(xh)
		if err != nil {
			panic(err)
		}
		// GPU 驻留训练的 SGD：无 weight-decay（gotorch GPU sgd 无 wd 设备
		// 路径，显式 panic）
		var params []*gotorch.Tensor[float32]
		for _, p := range nn.Parameters[float32](b.Root) {
			params = append(params, p)
		}
		gpuOpt = optim.NewSGD(params, optim.WithLR(0.01), optim.WithMomentum(0.937))
		firstParam = params[0]
	} else {
		x, err = gotorch.New(make([]float32, *batch*3*(*imgsz)*(*imgsz)), *batch, 3, *imgsz, *imgsz)
		if err != nil {
			panic(err)
		}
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
			if *device == "gpu" {
				// v6/v7: ForwardRaw 驻留安全，解码在宿主（Fetch 后）
				if ri, ok := any(b.M).(interface {
					ForwardRaw(*gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error)
				}); ok {
					raw, ferr := ri.ForwardRaw(x)
					if ferr != nil {
						return ferr
					}
					_, ferr = gpu.Fetch(raw)
					return ferr
				}
			}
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
		if *device == "gpu" {
			gpuOpt.Step(nil)
			return nil
		}
		o := b.Opt()
		o.Step(nil)
		o.ZeroGrad()
		return nil
	}
	for i := range *warmup {
		if err := step(); err != nil {
			panic(fmt.Errorf("warmup %d: %w", i, err))
		}
	}
	var total time.Duration
	best := time.Duration(1 << 62)
	peakS := ""
	if *device == "gpu" {
		gpu.ResetCensusPeak() // 计时段前峰值归零（分段口径）
	}
	for i := range *iters {
		t0 := time.Now()
		if err := step(); err != nil {
			panic(fmt.Errorf("iter %d: %w", i, err))
		}
		if *device == "gpu" {
			// D2H 兜底同步（Fetch 语义同 gotorch cmd/perf 的 syncGPU）
			if *mode == "train" && firstParam != nil {
				if _, err := gpu.Fetch(firstParam); err != nil {
					panic(err)
				}
			}
			gpu.CensusResident() // 采样推进峰值（CensusPeak 口径）
		}
		d := time.Since(t0)
		total += d
		if d < best {
			best = d
		}
	}
	if *device == "gpu" && *mem {
		peak, _ := gpu.CensusPeak()
		peakS = fmt.Sprintf(" gpu_peak=%.1fMiB", float64(peak)/(1<<20))
	}
	if *device == "gpu" {
		fmt.Printf("gpu mode=%s model=%s imgsz=%d batch=%d mean=%v best=%v iters=%d%s\n",
			*mode, *model, *imgsz, *batch, total/time.Duration(*iters), best, *iters, peakS)
		return
	}
	fmt.Printf("mode=%s model=%s imgsz=%d batch=%d mean=%v best=%v iters=%d\n",
		*mode, *model, *imgsz, *batch, total/time.Duration(*iters), best, *iters)
}
