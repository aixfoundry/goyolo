package v6

import (
	"fmt"
	"math"
	"os"
	"testing"

	"github.com/aixfoundry/gotorch"

	"github.com/aixfoundry/goyolo"
)

// TestGoldenV6n is the numeric parity gate against the deployed meituan
// yolov6n checkpoint (tools/export_v6_golden.py); see v8/golden_test.go for
// the tolerance rationale.
func TestGoldenV6n(t *testing.T) {
	const (
		weightsPath = "../testdata/yolov6n.safetensors"
		goldenPath  = "../testdata/yolov6n_golden.safetensors"
		atol        = 1e-2
		rtol        = 2e-2
	)
	if _, err := os.Stat(weightsPath); err != nil {
		t.Skipf("weights missing (%v); run tools/export_v6_golden.py", err)
	}
	if _, err := os.Stat(goldenPath); err != nil {
		t.Skipf("golden missing (%v); run tools/export_v6_golden.py", err)
	}
	golden, err := goyolo.LoadSafetensorsFile[float32](goldenPath)
	if err != nil {
		t.Fatal(err)
	}
	m, err := Load[float32](weightsPath)
	if err != nil {
		t.Fatal(err)
	}
	m.Train(false)

	x := golden["input"].(*gotorch.Tensor[float32])
	y, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	// per-stage drills: backbone (P3/P4/P5) and neck features
	for i, key := range []string{"bb1", "bb2", "bb3"} {
		want, ok := golden[key].(*gotorch.Tensor[float32])
		if !ok {
			continue
		}
		if r := violationRate(m.bb[i+1], want, atol, rtol); r > 0.0001 {
			t.Errorf("%s allclose violations %.4f%% (max abs %g)", key, r*100, maxAbsDiff(m.bb[i+1], want))
		}
	}
	for i, key := range []string{"nk0", "nk1", "nk2"} {
		want, ok := golden[key].(*gotorch.Tensor[float32])
		if !ok {
			continue
		}
		if r := violationRate(m.nk[i], want, atol, rtol); r > 0.0001 {
			t.Errorf("%s allclose violations %.4f%% (max abs %g)", key, r*100, maxAbsDiff(m.nk[i], want))
		}
	}
	wantOut := golden["output"].(*gotorch.Tensor[float32])
	if r := violationRate(y, wantOut, atol, rtol); r > 0.0001 {
		t.Errorf("output allclose violations %.4f%% (max abs %g)", r*100, maxAbsDiff(y, wantOut))
	}
	if !t.Failed() {
		t.Logf("yolov6n golden parity OK (stages + output, atol=%g rtol=%g)", atol, rtol)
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

func TestDbgRows(t *testing.T) {
	golden, err := goyolo.LoadSafetensorsFile[float32]("../testdata/yolov6n_golden.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	m, err := Load[float32]("../testdata/yolov6n.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	m.Train(false)
	x := golden["input"].(*gotorch.Tensor[float32])
	y, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	want := golden["output"].(*gotorch.Tensor[float32]).Data()
	got := y.Data()
	worst, worstRow, worstCol := 0.0, 0, 0
	badRows := map[int]bool{}
	for n := range 8400 {
		for c := range 85 {
			if d := math.Abs(float64(got[n*85+c] - want[n*85+c])); d > worst {
				worst, worstRow, worstCol = d, n, c
			}
			if d := math.Abs(float64(got[n*85+c] - want[n*85+c])); d > 0.6 {
				badRows[n] = true
			}
		}
	}
	fmt.Println("worst:", worst, "row", worstRow, "col", worstCol, "bad rows:", len(badRows))
	n := worstRow
	fmt.Printf("row %d: got  xywh=(%.2f,%.2f,%.2f,%.2f) want xywh=(%.2f,%.2f,%.2f,%.2f)\n",
		n, got[n*85], got[n*85+1], got[n*85+2], got[n*85+3], want[n*85], want[n*85+1], want[n*85+2], want[n*85+3])
	for c := 5; c < 85; c++ {
		if math.Abs(float64(got[n*85+c]-want[n*85+c])) > 0.01 {
			fmt.Printf("  cls%d got %.4f want %.4f\n", c-5, got[n*85+c], want[n*85+c])
		}
	}
}
