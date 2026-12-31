// goyolo-gpubench: 全版本 GPU 驻留推理/训练单步计时（cmd/bench 的 GPU 侧
// 对应物；训练链 = 驻留 forward + loss + backward + SGD step，与 probe 的
// 64² smoke 同构但按各版本原生 imgsz + batch 计时）。
//
//	CUDA_VISIBLE_DEVICES=2 go run ./cmd/gpubench -model v8n
//	CUDA_VISIBLE_DEVICES=3 go run ./cmd/gpubench -model v8n -mode train
//
// batch 口径：-batch 2 与 cmd/bench / bench_torch.py 对齐（probe 为 batch 1，
// 仅用于可行性定位）。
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

// inferrer is the unified inference surface (all version Models expose it).
type inferrer interface {
	Forward(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error)
}

func main() {
	mode := flag.String("mode", "infer", "infer | train")
	model := flag.String("model", "v8n", "registry key")
	weights := flag.String("weights", "", "init weights path (default per model)")
	batch := flag.Int("batch", 2, "batch size")
	iters := flag.Int("iters", 3, "timed iterations")
	warmup := flag.Int("warmup", 2, "warmup iterations")
	mem := flag.Bool("mem", false, "report resident-memory peak (CensusPeak; resets before timed iters)")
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
	imgsz := b.Imgsz
	if imgsz == 0 {
		imgsz = 640
	}
	if err := gpu.SwapParamsResident(b.Root); err != nil {
		panic(err)
	}
	xh, err := gotorch.New(make([]float32, *batch*3*imgsz*imgsz), *batch, 3, imgsz, imgsz)
	if err != nil {
		panic(err)
	}
	x, err := gpu.Resident(xh)
	if err != nil {
		panic(err)
	}

	// 训练目标与 cmd/bench 同语义：每图 2 框（归一化 xywh）
	batches := make([][]train.Target, *batch)
	for bI := range *batch {
		batches[bI] = []train.Target{
			{Cls: 5, X: 0.35, Y: 0.35, W: 0.25, H: 0.25},
			{Cls: 0, X: 0.72, Y: 0.62, W: 0.3, H: 0.3},
		}
	}
	if *mode == "train" {
		if err := train.EnableGrad(b.M); err != nil {
			panic(err)
		}
		b.M.Train(true)
	}
	// GPU 驻留训练的 SGD：无 weight-decay（gotorch GPU sgd 无 wd 设备
	// 路径，显式 panic）；探针同配置
	var params []*gotorch.Tensor[float32]
	for _, p := range nn.Parameters[float32](b.Root) {
		params = append(params, p)
	}
	opt := optim.NewSGD(params, optim.WithLR(0.01), optim.WithMomentum(0.937))
	var firstParam *gotorch.Tensor[float32]
	for _, p := range params {
		firstParam = p
		break
	}

	step := func() error {
		t0 := time.Now()
		defer func() { fmt.Println("V4TIME total step:", time.Since(t0)) }()
		if *mode == "infer" {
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
			inf, ok := any(b.M).(inferrer)
			if !ok {
				return fmt.Errorf("model %q has no Forward", *model)
			}
			_, err := inf.Forward(x)
			return err
		}
		tl := time.Now()
		_, total, err := b.Step(x, batches)
		if err != nil {
			return err
		}
		fmt.Println("V4TIME fwd+loss:", time.Since(tl))
		tb := time.Now()
		if err := total.Backward(nil); err != nil {
			return err
		}
		fmt.Println("V4TIME backward:", time.Since(tb))
		tb = time.Now()
		opt.Step(nil)
		fmt.Println("V4TIME opt:", time.Since(tb))
		return nil
	}

	for i := range *warmup {
		if err := step(); err != nil {
			panic(fmt.Errorf("warmup %d: %w", i, err))
		}
	}
	var total time.Duration
	best := time.Duration(1 << 62)
	gpu.ResetCensusPeak() // 计时段前峰值归零（分段口径）
	for i := range *iters {
		t0 := time.Now()
		if err := step(); err != nil {
			panic(fmt.Errorf("iter %d: %w", i, err))
		}
		// D2H 兜底同步（Fetch 语义同 bench/perf 的 syncGPU）
		if *mode == "train" && firstParam != nil {
			if _, err := gpu.Fetch(firstParam); err != nil {
				panic(err)
			}
		}
		d := time.Since(t0)
		total += d
		if d < best {
			best = d
		}
		gpu.CensusResident() // 采样推进峰值（CensusPeak 口径）
	}
	peakS := ""
	if *mem {
		peak, _ := gpu.CensusPeak()
		peakS = fmt.Sprintf(" gpu_peak=%.1fMiB", float64(peak)/(1<<20))
	}
	fmt.Printf("gpu mode=%s model=%s imgsz=%d batch=%d mean=%v best=%v iters=%d%s\n",
		*mode, *model, imgsz, *batch, total/time.Duration(*iters), best, *iters, peakS)
}
