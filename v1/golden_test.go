package v1

import (
	"math"
	"os"
	"testing"

	"github.com/aixfoundry/gotorch"

	"github.com/aixfoundry/goyolo"
)

// TestGoldenV1 gates the Go v1 transcription against tools/export_v1_golden.py,
// an independent PyTorch implementation of yolov1.cfg consuming the same
// (synthetic) darknet weight file. Structural parity: any weight-order,
// shape or math drift blows past the tolerances.
func TestGoldenV1(t *testing.T) {
	runGolden(t, "../testdata/yolov1_synth.weights", "../testdata/yolov1_golden.safetensors")
}

// TestGoldenV1Real runs the gate against the real darknet yolov1 weights
// (Wayback Machine archive of pjreddie.com); skipped when absent.
func TestGoldenV1Real(t *testing.T) {
	runGoldenN(t, 3, "../testdata/yolov1.weights", "../testdata/yolov1_real_golden.safetensors")
}

func runGolden(t *testing.T, weightsPath, goldenPath string) {
	t.Helper()
	runGoldenN(t, 3, weightsPath, goldenPath)
}

func runGoldenN(t *testing.T, numBoxes int, weightsPath, goldenPath string) {
	t.Helper()
	const (
		atol = 1e-2
		rtol = 2e-2
		// v1's local layer (9216-term dots) and fc (12544-term) amplify fp32
		// kernel-ordering noise far more than the conv-only gates; semantic
		// drift shows up at the 99% level, so 0.2% leaves wide margin.
		maxRate = 0.002
	)
	if _, err := os.Stat(weightsPath); err != nil {
		t.Skipf("weights missing (%v); run tools/make_v1_weights.py", err)
	}
	if _, err := os.Stat(goldenPath); err != nil {
		t.Skipf("golden missing (%v); run tools/export_v1_golden.py", err)
	}
	golden, err := goyolo.LoadSafetensorsFile[float32](goldenPath)
	if err != nil {
		t.Fatal(err)
	}
	m, err := New[float32](numBoxes)
	if err != nil {
		t.Fatal(err)
	}
	m.Train(false)
	if err := LoadV1Weights(m, weightsPath); err != nil {
		t.Fatal(err)
	}
	x := golden["input"].(*gotorch.Tensor[float32])
	y, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	wantOut := golden["output"].(*gotorch.Tensor[float32])
	if r := violationRate(y, wantOut, atol, rtol); r > maxRate {
		t.Errorf("output allclose violations %.4f%% (max abs %g)", r*100, maxAbsDiff(y, wantOut))
	}
	if !t.Failed() {
		t.Logf("v1 golden parity OK (%s, output atol=%g rtol=%g)", weightsPath, atol, rtol)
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
