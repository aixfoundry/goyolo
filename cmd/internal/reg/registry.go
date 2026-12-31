package reg

import (
	"os"
	"fmt"
	"iter"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
	"github.com/aixfoundry/gotorch/optim"

	"github.com/aixfoundry/goyolo"
	"github.com/aixfoundry/goyolo/train"

	v1 "github.com/aixfoundry/goyolo/v1"
	v10 "github.com/aixfoundry/goyolo/v10"
	v11 "github.com/aixfoundry/goyolo/v11"
	v12 "github.com/aixfoundry/goyolo/v12"
	v13 "github.com/aixfoundry/goyolo/v13"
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

// 共享训练装配注册表：cmd/train 与 cmd/bench 共用。每个版本的训练签名
// 不同（darknet Forward raw / v4 三头 raws / v6 cls+distri / v7 255ch 头
// 数组 / v8 系 box+cls+shapes），各自由闭包适配成统一 Stepper。

// Type aliases to the shared training stack.
type (
	Trainable = train.Trainable
	Stepper   = train.Stepper
	Target    = train.Target
)

// Build is one version's training wiring: model, batch stepper and the
// pieces the resume path needs.
type Build struct {
	M        Trainable
	Step     Stepper
	Root     *nn.Module[float32]
	Opt      func() *optim.SGD[float32]
	Imgsz    int            // native training input size (dataset letterbox target)
	FreezeBN bool           // v1: darknet conv biases masquerade as BN params
	Gain     *train.E2EGain // dual-head versions: per-epoch o2m→o2o decay (cmd/train sets Epochs)
}

// newOpt builds the ultralytics-default SGD over a model's parameters.
func NewOpt(m Trainable) *optim.SGD[float32] {
	return train.NewSGD(m, train.Config{Lr0: 0.01, Momentum: 0.937, WeightDecay: 0.0005})
}

// registry wires each supported version.
// Registry returns every version's training wiring by model key
// ("v1".."v13", "v26", plus the *train fixture-free variants).
func Registry() map[string]func(nc int, weights string) (Build, error) {
	// 历史版本：训练签名各版本不同（darknet Forward raw / v4 三头 raws /
	// v6 cls+distri / v7 255ch 头数组），各自闭包适配成统一 Stepper。
	return map[string]func(nc int, weights string) (Build, error){
		"v1":   func(nc int, w string) (Build, error) { return v1Build(nc)(w) },
		"v2":   func(nc int, w string) (Build, error) { return v2Build(nc)(w) },
		"v4":   func(nc int, w string) (Build, error) { return v4Build(nc)(w) },
		"v6":   func(nc int, w string) (Build, error) { return v6Build(nc)(w) },
		"v7":   func(nc int, w string) (Build, error) { return v7Build(nc)(w) },
		"v8n":  v8Build("n"),
		"v8s":  v8Build("s"),
		"v8m":  v8Build("m"),
		"v5nu": v5Build("n"),
		"v3u":  v3Build(),
		"v9t":  v9Build(),
		"v11n": v11Build("n"),
		"v12n": v12Build("n"),
		"v13n": v13Build("n"),
		"v10n": v10Build(),
		"v26n": v26Build(),
	}
}

// darknetLoad loads a darknet .weights checkpoint into a cfg-assembled
// model (v1/v2/v4 loading shape).
type darknetModel interface {
	Trainable
	LoadWeights(path string) error
}

func v1Build(nc int) func(weights string) (Build, error) {
	return func(weights string) (Build, error) {
		m, err := v1.Load[float32](weights)
		if err != nil {
			return Build{}, err
		}
		l := train.NewV1Loss(3)
		l.Classes = nc
		step := func(x *gotorch.Tensor[float32], batches [][]Target) ([3]float64, *gotorch.Tensor[float32], error) {
			raw, ferr := m.Forward(x)
			if ferr != nil {
				return [3]float64{}, nil, ferr
			}
			return l.Loss(raw.Contiguous(), batches)
		}
		return Build{M: m, Step: step, Root: &m.Module, Opt: func() *optim.SGD[float32] { return NewOpt(m) }, Imgsz: 448, FreezeBN: true}, nil
	}
}

func v2Build(nc int) func(weights string) (Build, error) {
	return func(weights string) (Build, error) {
		m, err := v2.Load[float32](weights)
		if err != nil {
			return Build{}, err
		}
		l := train.NewV2Loss()
		l.Classes = nc
		step := func(x *gotorch.Tensor[float32], batches [][]Target) ([3]float64, *gotorch.Tensor[float32], error) {
			raw, ferr := m.Forward(x)
			if ferr != nil {
				return [3]float64{}, nil, ferr
			}
			return l.Loss(raw.Contiguous(), batches)
		}
		freeze := os.Getenv("V2_FREEZE_BN") != ""
		return Build{M: m, Step: step, Root: &m.Module, Opt: func() *optim.SGD[float32] { return NewOpt(m) }, Imgsz: 416, FreezeBN: freeze}, nil
	}
}

func v4Build(nc int) func(weights string) (Build, error) {
	return func(weights string) (Build, error) {
		m, err := v4.Load[float32](weights)
		if err != nil {
			return Build{}, err
		}
		anchors := []float64{12, 16, 19, 36, 40, 28, 36, 75, 76, 55, 72, 146, 142, 110, 192, 243, 459, 401}
		loss := train.NewV4Loss([]train.V4HeadSpec{
			{Mask: []int{0, 1, 2}, Anchors: anchors, LW: 76, LH: 76, ScaleXY: 1.2, Classes: nc},
			{Mask: []int{3, 4, 5}, Anchors: anchors, LW: 38, LH: 38, ScaleXY: 1.1, Classes: nc},
			{Mask: []int{6, 7, 8}, Anchors: anchors, LW: 19, LH: 19, ScaleXY: 1.05, Classes: nc},
		}, 608, 608)
		step := func(x *gotorch.Tensor[float32], batches [][]Target) ([3]float64, *gotorch.Tensor[float32], error) {
			raws, ferr := m.ForwardTrain(x)
			if ferr != nil {
				return [3]float64{}, nil, ferr
			}
			return loss.Loss(raws, batches)
		}
		return Build{M: m, Step: step, Root: &m.Module, Opt: func() *optim.SGD[float32] { return NewOpt(m) }, Imgsz: 608}, nil
	}
}

func v6Build(nc int) func(weights string) (Build, error) {
	return func(weights string) (Build, error) {
		m, err := v6.Load[float32](weights)
		if err != nil {
			return Build{}, err
		}
		loss := train.NewV6Loss(nc, 640, 640)
		step := func(x *gotorch.Tensor[float32], batches [][]Target) ([3]float64, *gotorch.Tensor[float32], error) {
			cl, di, ferr := m.ForwardTrain(x)
			if ferr != nil {
				return [3]float64{}, nil, ferr
			}
			return loss.Loss(cl, di, batches)
		}
		return Build{M: m, Step: step, Root: &m.Module, Opt: func() *optim.SGD[float32] { return NewOpt(m) }, Imgsz: 640}, nil
	}
}

func v7Build(nc int) func(weights string) (Build, error) {
	return func(weights string) (Build, error) {
		m, err := v7.Load[float32](weights)
		if err != nil {
			return Build{}, err
		}
		anchors := [][][]float64{
			{{1.5, 2.0}, {2.375, 4.5}, {5.0, 3.5}},
			{{2.25, 4.6875}, {4.75, 3.4375}, {4.5, 9.125}},
			{{4.4375, 3.4375}, {6.0, 7.59375}, {14.34375, 12.53125}},
		}
		loss := train.NewV7Loss(anchors, nc, 640, 640)
		step := func(x *gotorch.Tensor[float32], batches [][]Target) ([3]float64, *gotorch.Tensor[float32], error) {
			hd, ferr := m.ForwardTrain(x)
			if ferr != nil {
				return [3]float64{}, nil, ferr
			}
			return loss.Loss(hd, batches)
		}
		return Build{M: m, Step: step, Root: &m.Module, Opt: func() *optim.SGD[float32] { return NewOpt(m) }, Imgsz: 640}, nil
	}
}

func v8Build(size string) func(nc int, weights string) (Build, error) {
	return func(nc int, weights string) (Build, error) {
		m, err := v8.Load[float32](size, nc, weights)
		if err != nil {
			return Build{}, err
		}
		loss := train.NewDetectionLoss(nc, 16, []int{8, 16, 32})
		step := func(x *gotorch.Tensor[float32], batches [][]Target) ([3]float64, *gotorch.Tensor[float32], error) {
			box, cls, shapes, err := m.ForwardTrain(x)
			if err != nil {
				return [3]float64{}, nil, err
			}
			return loss.Loss(box, cls, shapes, batches)
		}
		return Build{M: m, Step: step, Root: &m.Module, Opt: func() *optim.SGD[float32] { return NewOpt(m) }}, nil
	}
}

func v5Build(size string) func(nc int, weights string) (Build, error) {
	return func(nc int, weights string) (Build, error) {
		m, err := v5.Load[float32](size, nc, weights)
		if err != nil {
			return Build{}, err
		}
		loss := train.NewDetectionLoss(nc, 16, []int{8, 16, 32})
		step := func(x *gotorch.Tensor[float32], batches [][]Target) ([3]float64, *gotorch.Tensor[float32], error) {
			box, cls, shapes, err := m.ForwardTrain(x)
			if err != nil {
				return [3]float64{}, nil, err
			}
			return loss.Loss(box, cls, shapes, batches)
		}
		return Build{M: m, Step: step, Root: &m.Module, Opt: func() *optim.SGD[float32] { return NewOpt(m) }}, nil
	}
}

func v3Build() func(nc int, weights string) (Build, error) {
	return func(nc int, weights string) (Build, error) {
		m, err := v3.Load[float32]("n", nc, weights)
		if err != nil {
			return Build{}, err
		}
		loss := train.NewDetectionLoss(nc, 16, []int{8, 16, 32})
		step := func(x *gotorch.Tensor[float32], batches [][]Target) ([3]float64, *gotorch.Tensor[float32], error) {
			box, cls, shapes, err := m.ForwardTrain(x)
			if err != nil {
				return [3]float64{}, nil, err
			}
			return loss.Loss(box, cls, shapes, batches)
		}
		return Build{M: m, Step: step, Root: &m.Module, Opt: func() *optim.SGD[float32] { return NewOpt(m) }}, nil
	}
}

func v9Build() func(nc int, weights string) (Build, error) {
	return func(nc int, weights string) (Build, error) {
		m, err := v9.New[float32](nc)
		if err != nil {
			return Build{}, err
		}
		st, err := goyolo.LoadSafetensorsFile[float32](weights)
		if err != nil {
			return Build{}, err
		}
		if err := m.LoadWeights(st); err != nil {
			return Build{}, err
		}
		loss := train.NewDetectionLoss(nc, 16, []int{8, 16, 32})
		step := func(x *gotorch.Tensor[float32], batches [][]Target) ([3]float64, *gotorch.Tensor[float32], error) {
			box, cls, shapes, err := m.ForwardTrain(x)
			if err != nil {
				return [3]float64{}, nil, err
			}
			return loss.Loss(box, cls, shapes, batches)
		}
		return Build{M: m, Step: step, Root: &m.Module, Opt: func() *optim.SGD[float32] { return NewOpt(m) }}, nil
	}
}

func v11Build(size string) func(nc int, weights string) (Build, error) {
	return func(nc int, weights string) (Build, error) {
		m, err := v11.Load[float32](size, nc, weights)
		if err != nil {
			return Build{}, err
		}
		loss := train.NewDetectionLoss(nc, 16, []int{8, 16, 32})
		step := func(x *gotorch.Tensor[float32], batches [][]Target) ([3]float64, *gotorch.Tensor[float32], error) {
			box, cls, shapes, err := m.ForwardTrain(x)
			if err != nil {
				return [3]float64{}, nil, err
			}
			return loss.Loss(box, cls, shapes, batches)
		}
		return Build{M: m, Step: step, Root: &m.Module, Opt: func() *optim.SGD[float32] { return NewOpt(m) }}, nil
	}
}

func v12Build(size string) func(nc int, weights string) (Build, error) {
	return func(nc int, weights string) (Build, error) {
		m, err := v12.Load[float32](size, nc, weights)
		if err != nil {
			return Build{}, err
		}
		loss := train.NewDetectionLoss(nc, 16, []int{8, 16, 32})
		step := func(x *gotorch.Tensor[float32], batches [][]Target) ([3]float64, *gotorch.Tensor[float32], error) {
			box, cls, shapes, err := m.ForwardTrain(x)
			if err != nil {
				return [3]float64{}, nil, err
			}
			return loss.Loss(box, cls, shapes, batches)
		}
		return Build{M: m, Step: step, Root: &m.Module, Opt: func() *optim.SGD[float32] { return NewOpt(m) }}, nil
	}
}

func v13Build(size string) func(nc int, weights string) (Build, error) {
	return func(nc int, weights string) (Build, error) {
		m, err := v13.Load[float32](size, nc, weights)
		if err != nil {
			return Build{}, err
		}
		loss := train.NewDetectionLoss(nc, 16, []int{8, 16, 32})
		step := func(x *gotorch.Tensor[float32], batches [][]Target) ([3]float64, *gotorch.Tensor[float32], error) {
			box, cls, shapes, err := m.ForwardTrain(x)
			if err != nil {
				return [3]float64{}, nil, err
			}
			return loss.Loss(box, cls, shapes, batches)
		}
		return Build{M: m, Step: step, Root: &m.Module, Opt: func() *optim.SGD[float32] { return NewOpt(m) }}, nil
	}
}

// e2eStep wraps ForwardTrainDual with the E2ELoss sum: one2many ×o2m plus
// one2one ×o2o (the one2one branch runs on detached features). gain carries
// the official per-epoch decay schedule; nil pins the init 0.8/0.2 (the
// fresh-criterion weighting the train gates are pinned to).
func e2eStep(m e2eModel, nc, regMax int, gain *train.E2EGain) Stepper {
	om := train.NewDetectionLoss(nc, regMax, []int{8, 16, 32})
	oo := train.NewDetectionLoss(nc, regMax, []int{8, 16, 32})
	oo.SetTopk(7, 1)
	return func(x *gotorch.Tensor[float32], batches [][]Target) ([3]float64, *gotorch.Tensor[float32], error) {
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
		o2m, o2o := 0.8, 0.2
		if gain != nil {
			o2m, o2o = gain.Weights()
		}
		wOM, err := totalOM.MulS(float32(o2m))
		if err != nil {
			return [3]float64{}, nil, err
		}
		wOO, err := totalOO.MulS(float32(o2o))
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

func v10Build() func(nc int, weights string) (Build, error) {
	return func(nc int, weights string) (Build, error) {
		m, err := v10.Load[float32]("n", nc, weights)
		if err != nil {
			return Build{}, err
		}
		gain := &train.E2EGain{}
		return Build{M: m, Step: e2eStep(m, nc, 16, gain), Root: &m.Module, Opt: func() *optim.SGD[float32] { return NewOpt(m) }, Gain: gain}, nil
	}
}

func v26Build() func(nc int, weights string) (Build, error) {
	return func(nc int, weights string) (Build, error) {
		m, err := v26.Load[float32]("n", nc, weights)
		if err != nil {
			return Build{}, err
		}
		gain := &train.E2EGain{}
		return Build{M: m, Step: e2eStep(m, nc, 1, gain), Root: &m.Module, Opt: func() *optim.SGD[float32] { return NewOpt(m) }, Gain: gain}, nil
	}
}

// DefaultWeights is the released checkpoint path per model key (testdata-
// relative; darknet .weights for v1/v2/v4, safetensors elsewhere).
func DefaultWeights(model string) string {
	names := map[string]string{
		"v1": "yolov1.safetensors", "v2": "yolov2.safetensors", "v4": "yolov4.safetensors",
		"v3u": "yolov3u.safetensors", "v5nu": "yolov5nu.safetensors",
		"v8n": "yolov8n.safetensors", "v8s": "yolov8s.safetensors", "v8m": "yolov8m.safetensors",
		"v6": "yolov6n.safetensors", "v7": "yolov7.safetensors",
		"v9t": "yolov9t.safetensors", "v10n": "yolov10n.safetensors",
		"v11n": "yolo11n.safetensors", "v12n": "yolov12n.safetensors",
		"v13n": "yolov13n.safetensors", "v26n": "yolo26n.safetensors",
	}
	n, ok := names[model]
	if !ok {
		return "testdata/" + model + ".safetensors"
	}
	return "testdata/" + n
}

// DefaultNC is the released checkpoint's class count per model key — the
// -nc default: a training run must match the checkpoint it starts from.
func DefaultNC(model string) int {
	if model == "v1" || model == "v2" {
		return 20
	}
	return 80
}

// Decode turns a model's Forward output into detections — the per-family
// dispatch the inference CLIs share. Safetensors-lineage heads emit
// [1, 4+nc, A] and share PostProcess; v6/v7 decode their packed raw
// (ForwardRaw output) through the model instance (it carries the per-level
// dims). The darknet trio (v1/v2/v4) decodes through the legacy letterbox
// path and is deliberately not covered here.
func Decode(model string, m any, y *gotorch.Tensor[float32], nc int, conf, iou float64) ([]goyolo.Det, error) {
	switch model {
	case "v3u", "v5nu", "v8n", "v8s", "v8m", "v9t", "v10n", "v11n", "v12n", "v13n", "v26n":
		return goyolo.PostProcess(y, nc, conf, iou, 300)
	case "v1":
		v1m, ok := m.(*v1.Model[float32])
		if !ok {
			return nil, fmt.Errorf("reg: %q model is not *v1.Model[float32]", model)
		}
		_ = v1m
		d := v1.DecodeDetection(y, 3, conf)
		out := make([]goyolo.Det, 0, len(d))
		for _, e := range d {
			out = append(out, goyolo.Det{
				Class: e.Class, Score: float32(e.Score),
				X1: float32(e.X - e.W/2), Y1: float32(e.Y - e.H/2),
				X2: float32(e.X + e.W/2), Y2: float32(e.Y + e.H/2),
			})
		}
		return out, nil
	case "v6", "v7":
		d, ok := m.(interface {
			DecodeRaw(*gotorch.Tensor[float32], float64, float64) []goyolo.Det
		})
		if !ok {
			return nil, fmt.Errorf("reg: %q model does not expose DecodeRaw", model)
		}
		return d.DecodeRaw(y, conf, iou), nil
	}
	return nil, fmt.Errorf("reg: %q decode unsupported (darknet legacy path)", model)
}

// ResolveKey maps a CLI -model/-size pair onto a registry key: exact key
// first, then model+size ("v8"+"n" → "v8n").
func ResolveKey(model, size string) (string, bool) {
	if _, ok := Registry()[model]; ok {
		return model, true
	}
	if k := model + size; func() bool { _, ok := Registry()[k]; return ok }() {
		return k, true
	}
	return "", false
}
