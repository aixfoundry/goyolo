// Command goyolo-train trains the supported v8-lineage YOLO versions on a
// YOLO-format dataset (images/ + labels/, ultralytics label convention).
//
//	goyolo-train -model v8n -data ~/datasets/coco128 -epochs 50 -batch 16
//
// Checkpoints land in -out (params + SGD momentum buffers, resumable via
// -resume). Augmentation defaults mirror ultralytics: mosaic 1.0
// (close_mosaic 10), affine scale 0.5 / translate 0.1 (114 border), HSV
// h 0.015 / s 0.7 / v 0.4, fliplr 0.5 (pass a negative flag value to
// disable a default-on aug; 0 is the off sentinel for flips). The
// optimizer loop mirrors ultralytics engine/trainer.py: SGD(nesterov) over
// bias/bn/weight groups, grad accumulation nbs/batch (default 64), warmup
// with the 100-iteration floor, per-epoch linear decay to -lrf, gradient
// clip norm 10 and per-step EMA.
package main

import (
	"flag"
	"fmt"
	"os"

	"github.com/aixfoundry/gotorch/gpu"

	"github.com/aixfoundry/goyolo/cmd/internal/reg"
	"github.com/aixfoundry/goyolo/train"
)

func main() {
	model := flag.String("model", "v8n", "v3u, v5nu, v8n/s/m, v9t, v10n, v11n, v12n, v26n")
	data := flag.String("data", "", "dataset root (images/ + labels/)")
	imgsz := flag.Int("imgsz", 0, "input size (0 = each version's native training size)")
	epochs := flag.Int("epochs", 50, "epochs")
	batch := flag.Int("batch", 16, "batch size")
	nc := flag.Int("nc", 0, "class count (0 = checkpoint default: 80 COCO / 20 VOC)")
	weights := flag.String("weights", "", "initial weights (default testdata/<model>.safetensors)")
	resume := flag.String("resume", "", "checkpoint to resume (params + SGD momentum)")
	lr0 := flag.Float64("lr0", 0.01, "initial lr")
	lrf := flag.Float64("lrf", 0.01, "final lr fraction")
	wd := flag.Float64("weight-decay", 0.0005, "SGD weight decay")
	warmup := flag.Float64("warmup-epochs", 3, "linear warmup epochs")
	flip := flag.Float64("flip", 0.5, "horizontal flip probability")
	flipUD := flag.Float64("flipud", 0.0, "vertical flip probability")
	mosaic := flag.Float64("mosaic", 1.0, "4-image mosaic probability (negative disables)")
	closeMosaic := flag.Int("close-mosaic", 10, "mosaic off for the final N epochs (negative keeps mosaic on)")
	scale := flag.Float64("scale", 0.5, "affine scale gain ± (negative disables)")
	translate := flag.Float64("translate", 0.1, "affine translation fraction ± (negative disables)")
	hsvH := flag.Float64("hsv-h", 0.015, "HSV hue gain (negative disables)")
	hsvS := flag.Float64("hsv-s", 0.7, "HSV saturation gain (negative disables)")
	hsvV := flag.Float64("hsv-v", 0.4, "HSV value gain (negative disables)")
	ema := flag.Float64("ema", 0.9999, "parameter EMA decay (0 disables)")
	device := flag.String("device", "cpu", "cpu | gpu (resident params/grads/SGD via gotorch/gpu)")
	out := flag.String("out", "", "checkpoint dir (default runs/<model>)")
	quiet := flag.Bool("quiet", false, "disable the progress line (results.csv still written)")
	flag.Parse()

	if *data == "" {
		fail(fmt.Errorf("-data is required"))
	}
	weightsPath := *weights
	if weightsPath == "" {
		weightsPath = reg.DefaultWeights(*model)
	}
	if *out == "" {
		*out = "runs/" + *model
	}
	build, ok := reg.Registry()[*model]
	if !ok {
		fail(fmt.Errorf("unknown model %q (expected v1, v2, v3u, v4, v5nu, v6, v7, v8n/s/m, v9t, v10n, v11n, v12n, v26n)", *model))
	}
	if *nc == 0 {
		*nc = reg.DefaultNC(*model)
	}
	b, err := build(*nc, weightsPath)
	if err != nil {
		fail(err)
	}
	gpuDev := *device == "gpu"
	if gpuDev { // 参数/缓冲全部驻留（含 requires_grad 重挂）——先于 resume
		// 的 optimizer 装配，动量 buffer 随驻留参数走设备路径
		if err := gpu.SwapParamsResident(b.Root); err != nil {
			fail(err)
		}
	}
	if *imgsz == 0 {
		*imgsz = b.Imgsz
		if *imgsz == 0 {
			*imgsz = 640 // v8-family default
		}
	}
	ds, err := train.LoadYoloDataset(*data, *imgsz)
	if err != nil {
		fail(err)
	}
	fmt.Printf("%s: %d images, imgsz %d, epochs %d, batch %d, device %s, weights %s\n",
		*model, len(ds.Samples), *imgsz, *epochs, *batch, *device, weightsPath)

	// 进度行默认开（TTY 自动检测；重定向时 Progress 自动降级），
	// -quiet 关闭线渲染（results.csv 不受影响）
	cfg := train.Config{
		Epochs: *epochs, BatchSize: *batch,
		Lr0: *lr0, Lrf: *lrf, Momentum: 0.937, WeightDecay: *wd,
		WarmupEpochs: *warmup, FlipP: *flip, FlipUDP: *flipUD,
		Mosaic: *mosaic, CloseMosaic: *closeMosaic,
		Scale: *scale, Translate: *translate,
		HSVH: *hsvH, HSVS: *hsvS, HSVV: *hsvV,
		EMADecay: *ema,
		FreezeBN: b.FreezeBN,
		Seed:     1, OutDir: *out, Log: os.Stdout,
		Gain: b.Gain,
		GPU:  gpuDev,
	}
	if !*quiet {
		cfg.ProgressHook = train.NewProgress(cfg)
	}
	t := &train.Trainer{
		Model: b.M,
		Data:  ds,
		Step:  b.Step,
		Cfg:   cfg,
	}
	if b.Gain != nil {
		b.Gain.Epochs = *epochs
	}
	if *resume != "" {
		opt := b.Opt()
		if err := train.Resume(b.Root, opt, *resume); err != nil {
			fail(err)
		}
		t.Opt = opt
		fmt.Printf("resumed from %s\n", *resume)
	}
	if _, err := t.Fit(); err != nil {
		fail(err)
	}
	fmt.Printf("checkpoints in %s\n", *out)
}

func fail(err error) {
	fmt.Fprintln(os.Stderr, "goyolo-train:", err)
	os.Exit(1)
}
