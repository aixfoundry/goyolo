package train

import (
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/goyolo/v6"
	"github.com/aixfoundry/goyolo/v8"
)

// benchStep runs forward+loss+backward+SGD once on a fixed batch.
func benchStep(b *testing.B, step func(x *gotorch.Tensor[float32], batches [][]Target) ([3]float64, *gotorch.Tensor[float32], error), x *gotorch.Tensor[float32], batches [][]Target, optMaker func() interface {
	Step([]float64) error
	ZeroGrad()
}) {
	b.Helper()
	b.ResetTimer()
	for b.Loop() {
		_, total, err := step(x, batches)
		if err != nil {
			b.Fatal(err)
		}
		if err := total.Backward(nil); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkV8TrainStep: one full training step of v8n at 320² (fit smoke
// scale) — the shared trainer hot path.
func BenchmarkV8TrainStep320(b *testing.B) {
	m, err := v8.Load[float32]("n", 80, "../testdata/yolov8n.safetensors")
	if err != nil {
		b.Skipf("v8n weights missing: %v", err)
	}
	if err := EnableGrad(m); err != nil {
		b.Fatal(err)
	}
	m.Train(true)
	loss := NewDetectionLoss(80, 16, []int{8, 16, 32})
	step := func(x *gotorch.Tensor[float32], batches [][]Target) ([3]float64, *gotorch.Tensor[float32], error) {
		box, cls, shapes, ferr := m.ForwardTrain(x)
		if ferr != nil {
			return [3]float64{}, nil, ferr
		}
		return loss.Loss(box, cls, shapes, batches)
	}
	x, err := gotorch.New(make([]float32, 4*3*320*320), 4, 3, 320, 320)
	if err != nil {
		b.Fatal(err)
	}
	batches := [][]Target{
		{{Cls: 5, X: 0.35, Y: 0.35, W: 0.25, H: 0.25}, {Cls: 0, X: 0.72, Y: 0.62, W: 0.3, H: 0.3}},
		{{Cls: 0, X: 0.45, Y: 0.5, W: 0.3, H: 0.35}},
		{{Cls: 2, X: 0.5, Y: 0.5, W: 0.2, H: 0.4}},
		{{Cls: 7, X: 0.3, Y: 0.7, W: 0.15, H: 0.2}},
	}
	benchStep(b, step, x, batches, nil)
}

// BenchmarkV6TrainStep: one full training step of the released v6n at 640².
func BenchmarkV6TrainStep640(b *testing.B) {
	m, err := v6.Load[float32]("../testdata/yolov6n.safetensors")
	if err != nil {
		b.Skipf("v6n weights missing: %v", err)
	}
	if err := EnableGrad(m); err != nil {
		b.Fatal(err)
	}
	m.Train(true)
	loss := NewV6Loss(80, 640, 640)
	step := func(x *gotorch.Tensor[float32], batches [][]Target) ([3]float64, *gotorch.Tensor[float32], error) {
		cl, di, ferr := m.ForwardTrain(x)
		if ferr != nil {
			return [3]float64{}, nil, ferr
		}
		return loss.Loss(cl, di, batches)
	}
	x, err := gotorch.New(make([]float32, 2*3*640*640), 2, 3, 640, 640)
	if err != nil {
		b.Fatal(err)
	}
	batches := [][]Target{
		{{Cls: 5, X: 0.35, Y: 0.35, W: 0.25, H: 0.25}, {Cls: 0, X: 0.72, Y: 0.62, W: 0.3, H: 0.3}},
		{{Cls: 0, X: 0.45, Y: 0.5, W: 0.3, H: 0.35}},
	}
	benchStep(b, step, x, batches, nil)
}
