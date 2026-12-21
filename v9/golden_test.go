package v9

import (
	"math"
	"os"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/goyolo"
)

// TestGoldenV9t gates the Go v9 transcription against the ultralytics
// checkpoint's own layer-wise outputs (tools/export_weights.py golden):
// any weight-order, shape or math drift blows past the tolerances.
func TestGoldenV9t(t *testing.T) {
	const (
		weightsPath = "../testdata/yolov9t.safetensors"
		goldenPath  = "../testdata/yolov9t_golden.safetensors"
		atol        = 1e-2
		rtol        = 2e-2
	)
	if _, err := os.Stat(weightsPath); err != nil {
		t.Skipf("weights missing (%v); run tools/export_weights.py testdata/yolov9t.pt", err)
	}
	if _, err := os.Stat(goldenPath); err != nil {
		t.Skipf("golden missing (%v); run tools/export_weights.py testdata/yolov9t.pt", err)
	}
	golden, err := goyolo.LoadSafetensorsFile[float32](goldenPath)
	if err != nil {
		t.Fatal(err)
	}
	m, err := New[float32](80)
	if err != nil {
		t.Fatal(err)
	}
	m.Train(false)
	st, err := goyolo.LoadSafetensorsFile[float32](weightsPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := m.LoadWeights(st); err != nil {
		t.Fatal(err)
	}
	x := golden["input"].(*gotorch.Tensor[float32])
	y, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	wantOut := golden["output"].(*gotorch.Tensor[float32])
	if r := violationRate(y, wantOut, atol, rtol); r > 0.0001 {
		t.Errorf("output allclose violations %.4f%% (max abs %g)", r*100, maxAbsDiff(y, wantOut))
	}
	if !t.Failed() {
		t.Logf("v9 golden parity OK (output atol=%g rtol=%g)", atol, rtol)
	}
}

func violationRate(a, b *gotorch.Tensor[float32], atol, rtol float64) float64 {
	if a == nil || !equalShape(a.Shape(), b.Shape()) {
		return 1
	}
	ad, bd := a.Data(), b.Data()
	bad := 0
	for i := range ad {
		if math.IsNaN(float64(ad[i])) || math.IsNaN(float64(bd[i])) ||
			math.Abs(float64(ad[i]-bd[i])) > atol+rtol*math.Abs(float64(bd[i])) {
			bad++
		}
	}
	return float64(bad) / float64(len(ad))
}

func equalShape(s, t []int) bool {
	if len(s) != len(t) {
		return false
	}
	for i := range s {
		if s[i] != t[i] {
			return false
		}
	}
	return true
}

func maxAbsDiff(a, b *gotorch.Tensor[float32]) float64 {
	if !equalShape(a.Shape(), b.Shape()) {
		return math.Inf(1)
	}
	ad, bd := a.Data(), b.Data()
	var worst float64
	for i := range ad {
		d := math.Abs(float64(ad[i] - bd[i]))
		if d > worst {
			worst = d
		}
	}
	return worst
}
