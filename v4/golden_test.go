package v4

import (
	"fmt"
	"math"
	"os"
	"testing"

	"github.com/aixfoundry/gotorch"

	"github.com/aixfoundry/goyolo"
)

// TestGoldenV4Real is the numeric parity gate against the independent
// PyTorch transcription (tools/export_v4_golden.py) run on the real
// AlexeyAB yolov4.weights; see v8/golden_test.go for the tolerance
// rationale. Every cfg row is compared, so a routing or activation bug
// pins to its row instead of surfacing at the heads.
func TestGoldenV4Real(t *testing.T) {
	const (
		weightsPath = "../testdata/yolov4.weights"
		goldenPath  = "../testdata/yolov4_golden.safetensors"
		atol        = 1e-2
		rtol        = 2e-2
	)
	if _, err := os.Stat(weightsPath); err != nil {
		t.Skipf("weights missing (%v); fetch the released darknet weights", err)
	}
	if _, err := os.Stat(goldenPath); err != nil {
		t.Skipf("golden missing (%v); run tools/export_v4_golden.py", err)
	}
	golden, err := goyolo.LoadSafetensorsFile[float32](goldenPath)
	if err != nil {
		t.Fatal(err)
	}
	rows, w, h, err := parseCfgBytes(defaultCfg)
	if err != nil {
		t.Fatal(err)
	}
	m, err := newModel[float32](rows, w, h)
	if err != nil {
		t.Fatal(err)
	}
	m.Train(false)
	if err := m.LoadWeights(weightsPath); err != nil {
		t.Fatal(err)
	}

	x := golden["input"].(*gotorch.Tensor[float32])
	y, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	if len(m.Debug) != len(golden)-2 {
		t.Fatalf("row count %d, golden has %d rows", len(m.Debug), len(golden)-2)
	}
	for i := range m.Debug {
		want, ok := golden[fmt.Sprintf("l%d", i)].(*gotorch.Tensor[float32])
		if !ok {
			t.Fatalf("golden missing row %d", i)
		}
		if r := violationRate(m.Debug[i], want, atol, rtol); r > 0.0001 {
			t.Errorf("row %d (%s) allclose violations %.4f%% (max abs %g)", i,
				kindName(m.rows[i].kind), r*100, maxAbsDiff(m.Debug[i], want))
		}
	}
	wantOut := golden["output"].(*gotorch.Tensor[float32])
	if r := violationRate(y, wantOut, atol, rtol); r > 0.0001 {
		t.Errorf("output allclose violations %.4f%% (max abs %g)", r*100, maxAbsDiff(y, wantOut))
	}
	if !t.Failed() {
		t.Logf("yolov4 golden parity OK (%d rows + output, atol=%g rtol=%g)", len(m.Debug), atol, rtol)
	}
}

func kindName(k rowKind) string {
	switch k {
	case rowConv:
		return "conv"
	case rowMaxpool:
		return "maxpool"
	case rowRoute:
		return "route"
	case rowUpsample:
		return "upsample"
	case rowShortcut:
		return "shortcut"
	default:
		return "yolo"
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
