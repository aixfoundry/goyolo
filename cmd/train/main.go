// Command goyolo-train trains the supported v8-lineage YOLO versions on a
// YOLO-format dataset (images/ + labels/, ultralytics label convention).
//
//	goyolo-train -model v8n -data ~/datasets/coco128 -epochs 50 -batch 16
//
// Checkpoints land in -out (params + SGD momentum buffers, resumable via
// -resume). Augmentation: horizontal flip only; mosaic/mixup off. The lr
// schedule is linear warmup then linear decay to -lrf × lr0.
package main

import (
	"flag"
	"fmt"
	"iter"
	"os"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
	"github.com/aixfoundry/gotorch/optim"

	"github.com/aixfoundry/goyolo"
	"github.com/aixfoundry/goyolo/train"

	v1 "github.com/aixfoundry/goyolo/v1"
	v10 "github.com/aixfoundry/goyolo/v10"
	v11 "github.com/aixfoundry/goyolo/v11"
	v12 "github.com/aixfoundry/goyolo/v12"
	v2 "github.com/aixfoundry/goyolo/v2"
	v26 "github.com/aixfoundry/goyolo/v26"
	v3 "github.com/aixfoundry/goyolo/v3"
	v4 "github.com/aixfoundry/goyolo/v4"
	v5 "github.com/aixfoundry/goyolo/v5"
	v6 "github.com/aixfoundry/goyolo/v6"
	v7 "github.com/aixfoundry/goyolo/v7"
	v8 "github.com/aixfoundry/goyolo/v8"
	v9 "github.com/aixfoundry/goyolo/v9"
)

// built is one version's training wiring: model, batch stepper and the
// pieces the resume path needs.
type built struct {
	m        train.Trainable
	step     train.Stepper
	root     *nn.Module[float32]
	opt      func() *optim.SGD[float32]
	imgsz    int  // native training input size (dataset letterbox target)
	freezeBN bool // v1: darknet conv biases masquerade as BN params
}

var strides = []int{8, 16, 32}

// newOpt builds the ultralytics-default SGD over a model's parameters.
func newOpt(m train.Trainable) *optim.SGD[float32] {
	var params []*gotorch.Tensor[float32]
	for _, p := range m.Parameters() {
		params = append(params, p)
	}
	return optim.NewSGD(params, optim.WithLR(0.01), optim.WithMomentum(0.937), optim.WithWeightDecay(0.0005))
}

func main() {
	model := flag.String("model", "v8n", "v3u, v5nu, v8n/s/m, v9t, v10n, v11n, v12n, v26n")
	data := flag.String("data", "", "dataset root (images/ + labels/)")
	imgsz := flag.Int("imgsz", 0, "input size (0 = each version's native training size)")
	epochs := flag.Int("epochs", 50, "epochs")
	batch := flag.Int("batch", 16, "batch size")
	nc := flag.Int("nc", 80, "class count")
	weights := flag.String("weights", "", "initial weights (default testdata/<model>.safetensors)")
	resume := flag.String("resume", "", "checkpoint to resume (params + SGD momentum)")
	lr0 := flag.Float64("lr0", 0.01, "initial lr")
	lrf := flag.Float64("lrf", 0.01, "final lr fraction")
	wd := flag.Float64("weight-decay", 0.0005, "SGD weight decay")
	warmup := flag.Float64("warmup-epochs", 3, "linear warmup epochs")
	flip := flag.Float64("flip", 0.5, "horizontal flip probability")
	ema := flag.Float64("ema", 0.9999, "parameter EMA decay (0 disables)")
	out := flag.String("out", "", "checkpoint dir (default runs/<model>)")
	flag.Parse()

	if *data == "" {
		fail(fmt.Errorf("-data is required"))
	}
	weightsPath := *weights
	if weightsPath == "" {
		switch *model {
		case "v8n":
			weightsPath = "testdata/yolov8n.safetensors"
		case "v1":
			weightsPath = "testdata/yolov1.weights"
		case "v2":
			weightsPath = "testdata/yolov2-voc.weights"
		case "v4":
			weightsPath = "testdata/yolov4.weights"
		case "v6":
			weightsPath = "testdata/yolov6n.safetensors"
		case "v7":
			weightsPath = "testdata/yolov7.safetensors"
		default:
			weightsPath = "testdata/" + *model + ".safetensors"
		}
	}
	if *out == "" {
		*out = "runs/" + *model
	}
	build, ok := registry()[*model]
	if !ok {
		fail(fmt.Errorf("unknown model %q (expected v1, v2, v3u, v4, v5nu, v6, v7, v8n/s/m, v9t, v10n, v11n, v12n, v26n)", *model))
	}
	b, err := build(*nc, weightsPath)
	if err != nil {
		fail(err)
	}
	if *imgsz == 0 {
		*imgsz = b.imgsz
		if *imgsz == 0 {
			*imgsz = 640 // v8-family default
		}
	}
	ds, err := train.LoadYoloDataset(*data, *imgsz)
	if err != nil {
		fail(err)
	}
	fmt.Printf("%s: %d images, imgsz %d, epochs %d, batch %d, weights %s\n",
		*model, len(ds.Samples), *imgsz, *epochs, *batch, weightsPath)

	t := &train.Trainer{
		Model: b.m,
		Data:  ds,
		Step:  b.step,
		Cfg: train.Config{
			Epochs: *epochs, BatchSize: *batch,
			Lr0: *lr0, Lrf: *lrf, Momentum: 0.937, WeightDecay: *wd,
			WarmupEpochs: *warmup, FlipP: *flip, EMADecay: *ema,
			FreezeBN: b.freezeBN,
			Seed:     1, OutDir: *out, Log: os.Stdout,
		},
	}
	if *resume != "" {
		opt := b.opt()
		if err := train.Resume(b.root, opt, *resume); err != nil {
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

// registry wires each supported version.
func registry() map[string]func(nc int, weights string) (built, error) {
	// 历史版本：训练签名各版本不同（darknet Forward raw / v4 三头 raws /
	// v6 cls+distri / v7 255ch 头数组），各自闭包适配成统一 Stepper。
	return map[string]func(nc int, weights string) (built, error){
		"v1":   func(nc int, w string) (built, error) { return v1Build(nc)(w) },
		"v2":   func(nc int, w string) (built, error) { return v2Build(nc)(w) },
		"v4":   func(nc int, w string) (built, error) { return v4Build(nc)(w) },
		"v6":   func(nc int, w string) (built, error) { return v6Build(nc)(w) },
		"v7":   func(nc int, w string) (built, error) { return v7Build(nc)(w) },
		"v8n":  v8Build("n"),
		"v8s":  v8Build("s"),
		"v8m":  v8Build("m"),
		"v5nu": v5Build("n"),
		"v3u":  v3Build(),
		"v9t":  v9Build(),
		"v11n": v11Build("n"),
		"v12n": v12Build("n"),
		"v10n": v10Build(),
		"v26n": v26Build(),
	}
}

// darknetLoad loads a darknet .weights checkpoint into a cfg-assembled
// model (v1/v2/v4 loading shape).
type darknetModel interface {
	train.Trainable
	LoadWeights(path string) error
}

func v1Build(nc int) func(weights string) (built, error) {
	return func(weights string) (built, error) {
		m, err := v1.New[float32](3)
		if err != nil {
			return built{}, err
		}
		if err := v1.LoadV1Weights(m, weights); err != nil {
			return built{}, err
		}
		l := train.NewV1Loss(3)
		l.Classes = nc
		step := func(x *gotorch.Tensor[float32], batches [][]train.Target) ([3]float64, *gotorch.Tensor[float32], error) {
			raw, ferr := m.Forward(x)
			if ferr != nil {
				return [3]float64{}, nil, ferr
			}
			return l.Loss(raw.Contiguous(), batches)
		}
		return built{m: m, step: step, root: &m.Module, opt: func() *optim.SGD[float32] { return newOpt(m) }, imgsz: 448, freezeBN: true}, nil
	}
}

func v2Build(nc int) func(weights string) (built, error) {
	return func(weights string) (built, error) {
		m, err := v2.New[float32]()
		if err != nil {
			return built{}, err
		}
		if err := v2.LoadV2Weights(m, weights); err != nil {
			return built{}, err
		}
		l := train.NewV2Loss()
		l.Classes = nc
		step := func(x *gotorch.Tensor[float32], batches [][]train.Target) ([3]float64, *gotorch.Tensor[float32], error) {
			raw, ferr := m.Forward(x)
			if ferr != nil {
				return [3]float64{}, nil, ferr
			}
			return l.Loss(raw.Contiguous(), batches)
		}
		return built{m: m, step: step, root: &m.Module, opt: func() *optim.SGD[float32] { return newOpt(m) }, imgsz: 416}, nil
	}
}

func v4Build(nc int) func(weights string) (built, error) {
	return func(weights string) (built, error) {
		m, err := v4.New[float32]("testdata/yolov4.cfg")
		if err != nil {
			return built{}, err
		}
		if err := m.LoadWeights(weights); err != nil {
			return built{}, err
		}
		anchors := []float64{12, 16, 19, 36, 40, 28, 36, 75, 76, 55, 72, 146, 142, 110, 192, 243, 459, 401}
		loss := train.NewV4Loss([]train.V4HeadSpec{
			{Mask: []int{0, 1, 2}, Anchors: anchors, LW: 76, LH: 76, ScaleXY: 1.2, Classes: nc},
			{Mask: []int{3, 4, 5}, Anchors: anchors, LW: 38, LH: 38, ScaleXY: 1.1, Classes: nc},
			{Mask: []int{6, 7, 8}, Anchors: anchors, LW: 19, LH: 19, ScaleXY: 1.05, Classes: nc},
		}, 608, 608)
		step := func(x *gotorch.Tensor[float32], batches [][]train.Target) ([3]float64, *gotorch.Tensor[float32], error) {
			raws, ferr := m.ForwardTrain(x)
			if ferr != nil {
				return [3]float64{}, nil, ferr
			}
			return loss.Loss(raws, batches)
		}
		return built{m: m, step: step, root: &m.Module, opt: func() *optim.SGD[float32] { return newOpt(m) }, imgsz: 608}, nil
	}
}

func v6Build(nc int) func(weights string) (built, error) {
	return func(weights string) (built, error) {
		m, err := v6.Load[float32](weights)
		if err != nil {
			return built{}, err
		}
		loss := train.NewV6Loss(nc, 640, 640)
		step := func(x *gotorch.Tensor[float32], batches [][]train.Target) ([3]float64, *gotorch.Tensor[float32], error) {
			cl, di, ferr := m.ForwardTrain(x)
			if ferr != nil {
				return [3]float64{}, nil, ferr
			}
			return loss.Loss(cl, di, batches)
		}
		return built{m: m, step: step, root: &m.Module, opt: func() *optim.SGD[float32] { return newOpt(m) }, imgsz: 640}, nil
	}
}

func v7Build(nc int) func(weights string) (built, error) {
	return func(weights string) (built, error) {
		m, err := v7.Load[float32](weights)
		if err != nil {
			return built{}, err
		}
		anchors := [][][]float64{
			{{1.5, 2.0}, {2.375, 4.5}, {5.0, 3.5}},
			{{2.25, 4.6875}, {4.75, 3.4375}, {4.5, 9.125}},
			{{4.4375, 3.4375}, {6.0, 7.59375}, {14.34375, 12.53125}},
		}
		loss := train.NewV7Loss(anchors, nc, 640, 640)
		step := func(x *gotorch.Tensor[float32], batches [][]train.Target) ([3]float64, *gotorch.Tensor[float32], error) {
			hd, ferr := m.ForwardTrain(x)
			if ferr != nil {
				return [3]float64{}, nil, ferr
			}
			return loss.Loss(hd, batches)
		}
		return built{m: m, step: step, root: &m.Module, opt: func() *optim.SGD[float32] { return newOpt(m) }, imgsz: 640}, nil
	}
}

func v8Build(size string) func(nc int, weights string) (built, error) {
	return func(nc int, weights string) (built, error) {
		m, err := v8.Load[float32](size, nc, weights)
		if err != nil {
			return built{}, err
		}
		loss := train.NewDetectionLoss(nc, 16, strides)
		step := func(x *gotorch.Tensor[float32], batches [][]train.Target) ([3]float64, *gotorch.Tensor[float32], error) {
			box, cls, shapes, err := m.ForwardTrain(x)
			if err != nil {
				return [3]float64{}, nil, err
			}
			return loss.Loss(box, cls, shapes, batches)
		}
		return built{m: m, step: step, root: &m.Module, opt: func() *optim.SGD[float32] { return newOpt(m) }}, nil
	}
}

func v5Build(size string) func(nc int, weights string) (built, error) {
	return func(nc int, weights string) (built, error) {
		m, err := v5.Load[float32](size, nc, weights)
		if err != nil {
			return built{}, err
		}
		loss := train.NewDetectionLoss(nc, 16, strides)
		step := func(x *gotorch.Tensor[float32], batches [][]train.Target) ([3]float64, *gotorch.Tensor[float32], error) {
			box, cls, shapes, err := m.ForwardTrain(x)
			if err != nil {
				return [3]float64{}, nil, err
			}
			return loss.Loss(box, cls, shapes, batches)
		}
		return built{m: m, step: step, root: &m.Module, opt: func() *optim.SGD[float32] { return newOpt(m) }}, nil
	}
}

func v3Build() func(nc int, weights string) (built, error) {
	return func(nc int, weights string) (built, error) {
		m, err := v3.Load[float32]("n", nc, weights)
		if err != nil {
			return built{}, err
		}
		loss := train.NewDetectionLoss(nc, 16, strides)
		step := func(x *gotorch.Tensor[float32], batches [][]train.Target) ([3]float64, *gotorch.Tensor[float32], error) {
			box, cls, shapes, err := m.ForwardTrain(x)
			if err != nil {
				return [3]float64{}, nil, err
			}
			return loss.Loss(box, cls, shapes, batches)
		}
		return built{m: m, step: step, root: &m.Module, opt: func() *optim.SGD[float32] { return newOpt(m) }}, nil
	}
}

func v9Build() func(nc int, weights string) (built, error) {
	return func(nc int, weights string) (built, error) {
		m, err := v9.New[float32](nc)
		if err != nil {
			return built{}, err
		}
		st, err := goyolo.LoadSafetensorsFile[float32](weights)
		if err != nil {
			return built{}, err
		}
		if err := m.LoadWeights(st); err != nil {
			return built{}, err
		}
		loss := train.NewDetectionLoss(nc, 16, strides)
		step := func(x *gotorch.Tensor[float32], batches [][]train.Target) ([3]float64, *gotorch.Tensor[float32], error) {
			box, cls, shapes, err := m.ForwardTrain(x)
			if err != nil {
				return [3]float64{}, nil, err
			}
			return loss.Loss(box, cls, shapes, batches)
		}
		return built{m: m, step: step, root: &m.Module, opt: func() *optim.SGD[float32] { return newOpt(m) }}, nil
	}
}

func v11Build(size string) func(nc int, weights string) (built, error) {
	return func(nc int, weights string) (built, error) {
		m, err := v11.Load[float32](size, nc, weights)
		if err != nil {
			return built{}, err
		}
		loss := train.NewDetectionLoss(nc, 16, strides)
		step := func(x *gotorch.Tensor[float32], batches [][]train.Target) ([3]float64, *gotorch.Tensor[float32], error) {
			box, cls, shapes, err := m.ForwardTrain(x)
			if err != nil {
				return [3]float64{}, nil, err
			}
			return loss.Loss(box, cls, shapes, batches)
		}
		return built{m: m, step: step, root: &m.Module, opt: func() *optim.SGD[float32] { return newOpt(m) }}, nil
	}
}

func v12Build(size string) func(nc int, weights string) (built, error) {
	return func(nc int, weights string) (built, error) {
		m, err := v12.Load[float32](size, nc, weights)
		if err != nil {
			return built{}, err
		}
		loss := train.NewDetectionLoss(nc, 16, strides)
		step := func(x *gotorch.Tensor[float32], batches [][]train.Target) ([3]float64, *gotorch.Tensor[float32], error) {
			box, cls, shapes, err := m.ForwardTrain(x)
			if err != nil {
				return [3]float64{}, nil, err
			}
			return loss.Loss(box, cls, shapes, batches)
		}
		return built{m: m, step: step, root: &m.Module, opt: func() *optim.SGD[float32] { return newOpt(m) }}, nil
	}
}

// e2eStep wraps ForwardTrainDual with the E2ELoss sum: one2many ×0.8 plus
// one2one ×0.2 (the one2one branch runs on detached features).
func e2eStep(m e2eModel, nc, regMax int) train.Stepper {
	om := train.NewDetectionLoss(nc, regMax, strides)
	oo := train.NewDetectionLoss(nc, regMax, strides)
	oo.SetTopk(7, 1)
	return func(x *gotorch.Tensor[float32], batches [][]train.Target) ([3]float64, *gotorch.Tensor[float32], error) {
		box, cls, box2, cls2, shapes, err := m.ForwardTrainDual(x)
		if err != nil {
			return [3]float64{}, nil, err
		}
		itemsOM, totalOM, err := om.Loss(box, cls, shapes, batches)
		if err != nil {
			return [3]float64{}, nil, err
		}
		itemsOO, totalOO, err := oo.Loss(box2, cls2, shapes, batches)
		if err != nil {
			return [3]float64{}, nil, err
		}
		wOM, err := totalOM.MulS(0.8)
		if err != nil {
			return [3]float64{}, nil, err
		}
		wOO, err := totalOO.MulS(0.2)
		if err != nil {
			return [3]float64{}, nil, err
		}
		total, err := wOM.Add(wOO)
		if err != nil {
			return [3]float64{}, nil, err
		}
		items := [3]float64{itemsOM[0] + itemsOO[0], itemsOM[1] + itemsOO[1], itemsOM[2] + itemsOO[2]}
		return items, total, nil
	}
}

type e2eModel interface {
	Parameters() iter.Seq2[string, *gotorch.Tensor[float32]]
	Buffers() iter.Seq2[string, *gotorch.Tensor[float32]]
	Train(mode bool)
	ForwardTrainDual(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], *gotorch.Tensor[float32],
		*gotorch.Tensor[float32], *gotorch.Tensor[float32], [][2]int, error)
}

func v10Build() func(nc int, weights string) (built, error) {
	return func(nc int, weights string) (built, error) {
		m, err := v10.Load[float32]("n", nc, weights)
		if err != nil {
			return built{}, err
		}
		return built{m: m, step: e2eStep(m, nc, 16), root: &m.Module, opt: func() *optim.SGD[float32] { return newOpt(m) }}, nil
	}
}

func v26Build() func(nc int, weights string) (built, error) {
	return func(nc int, weights string) (built, error) {
		m, err := v26.Load[float32]("n", nc, weights)
		if err != nil {
			return built{}, err
		}
		return built{m: m, step: e2eStep(m, nc, 1), root: &m.Module, opt: func() *optim.SGD[float32] { return newOpt(m) }}, nil
	}
}

func fail(err error) {
	fmt.Fprintln(os.Stderr, "goyolo-train:", err)
	os.Exit(1)
}
