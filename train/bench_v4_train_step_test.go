package train

import (
	"os"
	"runtime/pprof"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
	"github.com/aixfoundry/gotorch/optim"

	"github.com/aixfoundry/goyolo/v4"
)

// BenchmarkV4TrainStep608: one full training step of the released v4 at
// 608² — the CPU regression anchor (old matrix: 63.979s/step).
// V4_PROF out path enables a blocking CPU profile over the bench body.
func BenchmarkV4TrainStep608(b *testing.B) {
	benchV4Step(b, 608)
}

// BenchmarkV4TrainStep320: scaled-down geometry for fast iteration.
func BenchmarkV4TrainStep320(b *testing.B) {
	benchV4Step(b, 320)
}

func benchV4Step(b *testing.B, imgsz int) {
	m, err := v4.New[float32]("../v4/yolov4.cfg")
	if err != nil {
		b.Fatal(err)
	}
	if err := m.LoadWeights("../testdata/yolov4.weights"); err != nil {
		b.Skipf("v4 weights missing: %v", err)
	}
	if err := EnableGrad(m); err != nil {
		b.Fatal(err)
	}
	m.Train(true)
	anchors := []float64{12, 16, 19, 36, 40, 28, 36, 75, 76, 55, 72, 146, 142, 110, 192, 243, 459, 401}
	lw := imgsz / 8
	loss := NewV4Loss([]V4HeadSpec{
		{Mask: []int{0, 1, 2}, Anchors: anchors, LW: lw, LH: lw, ScaleXY: 1.2, Classes: 80},
		{Mask: []int{3, 4, 5}, Anchors: anchors, LW: lw / 2, LH: lw / 2, ScaleXY: 1.1, Classes: 80},
		{Mask: []int{6, 7, 8}, Anchors: anchors, LW: lw / 4, LH: lw / 4, ScaleXY: 1.05, Classes: 80},
	}, imgsz, imgsz)
	step := func(x *gotorch.Tensor[float32], batches [][]Target) ([3]float64, *gotorch.Tensor[float32], error) {
		heads, ferr := m.ForwardTrain(x)
		if ferr != nil {
			return [3]float64{}, nil, ferr
		}
		return loss.Loss(heads, batches)
	}
	x, err := gotorch.New(make([]float32, 2*3*imgsz*imgsz), 2, 3, imgsz, imgsz)
	if err != nil {
		b.Fatal(err)
	}
	batches := [][]Target{
		{{Cls: 5, X: 0.35, Y: 0.35, W: 0.25, H: 0.25}, {Cls: 0, X: 0.72, Y: 0.62, W: 0.3, H: 0.3}},
		{{Cls: 0, X: 0.45, Y: 0.5, W: 0.3, H: 0.35}},
	}
	var params []*gotorch.Tensor[float32]
	for _, p := range nn.Parameters[float32](&m.Module) {
		params = append(params, p)
	}
	opt := optim.NewSGD(params, optim.WithLR(1e-6))
	run := func() {
		for b.Loop() {
			_, total, serr := step(x, batches)
			if serr != nil {
				b.Fatal(serr)
			}
			if serr := total.Backward(nil); serr != nil {
				b.Fatal(serr)
			}
			opt.Step(nil)
			opt.ZeroGrad()
		}
	}
	// one warm step (graph/alloc setup)
	if _, _, serr := step(x, batches); serr != nil {
		b.Fatal(serr)
	}
	b.ResetTimer()
	if prof := os.Getenv("V4_PROF"); prof != "" {
		f, ferr := os.Create(prof)
		if ferr != nil {
			b.Fatal(ferr)
		}
		if err := pprof.StartCPUProfile(f); err != nil {
			b.Fatal(err)
		}
		run()
		pprof.StopCPUProfile()
		f.Close()
		return
	}
	run()
}
