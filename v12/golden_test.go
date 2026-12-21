package v12

import (
	"fmt"
	"math"
	"os"
	"testing"

	"github.com/aixfoundry/gotorch"

	"github.com/aixfoundry/goyolo"
)

// TestGoldenYolo12n is the numeric parity gate against ultralytics yolo12n;
// see v8/golden_test.go for the tolerance rationale.
func TestGoldenYolo12n(t *testing.T) {
	const (
		weightsPath = "../testdata/yolov12n.safetensors"
		goldenPath  = "../testdata/yolov12n_golden.safetensors"
		atol        = 1e-2
		rtol        = 2e-2
	)
	if _, err := os.Stat(weightsPath); err != nil {
		t.Skipf("weights missing (%v); run tools/export_weights.py", err)
	}
	if _, err := os.Stat(goldenPath); err != nil {
		t.Skipf("golden missing (%v); run tools/export_weights.py", err)
	}
	golden, err := goyolo.LoadSafetensorsFile[float32](goldenPath)
	if err != nil {
		t.Fatal(err)
	}
	m, err := Load[float32]("n", 80, weightsPath)
	if err != nil {
		t.Fatal(err)
	}
	m.Train(false)

	x := golden["input"].(*gotorch.Tensor[float32])
	y, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}

	for i := range 21 {
		want, ok := golden[fmt.Sprintf("l%d", i)].(*gotorch.Tensor[float32])
		if !ok {
			t.Fatalf("golden missing layer %d", i)
		}
		if r := violationRate(m.LayerOutput(i), want, atol, rtol); r > 0.0001 {
			t.Errorf("layer %d allclose violations %.4f%% (max abs %g)", i, r*100, maxAbsDiff(m.LayerOutput(i), want))
		}
	}
	wantOut := golden["output"].(*gotorch.Tensor[float32])
	if r := violationRate(y, wantOut, atol, rtol); r > 0.0001 {
		t.Errorf("output allclose violations %.4f%% (max abs %g)", r*100, maxAbsDiff(y, wantOut))
	}
	if !t.Failed() {
		t.Logf("yolo12n golden parity OK (21 layers + output, atol=%g rtol=%g)", atol, rtol)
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
	ad, bd := a.Data(), b.Data()
	worst := 0.0
	n := min(len(ad), len(bd))
	for i := range n {
		if d := math.Abs(float64(ad[i]) - float64(bd[i])); d > worst {
			worst = d
		}
	}
	return worst
}
