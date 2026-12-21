package v9

import (
	"fmt"
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/goyolo"
)

func fmtAF(v []float32) []string {
	out := make([]string, len(v))
	for i, x := range v {
		out[i] = fmt.Sprintf("%.3g", x)
	}
	return out
}

func TestRowDrill(t *testing.T) {
	golden, err := goyolo.LoadSafetensorsFile[float32]("../testdata/yolov9t_golden.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	m, err := New[float32](80)
	if err != nil {
		t.Fatal(err)
	}
	m.Train(false)
	st, err := goyolo.LoadSafetensorsFile[float32]("../testdata/yolov9t.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	if err := m.LoadWeights(st); err != nil {
		t.Fatal(err)
	}
	x := golden["input"].(*gotorch.Tensor[float32])
	if _, err := m.Forward(x); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 23; i++ {
		key := fmt.Sprintf("l%d", i)
		want, ok := golden[key]
		if !ok {
			continue
		}
		got := m.g.Output(i)
		w := want.(*gotorch.Tensor[float32])
		if got == nil {
			t.Errorf("%s: no cached output", key)
			continue
		}
		if fmt.Sprint(got.Shape()) != fmt.Sprint(w.Shape()) {
			t.Errorf("%s: shape %v vs %v", key, got.Shape(), w.Shape())
			continue
		}
		gd, wd := got.Data(), w.Data()
		worst := 0.0
		nan := 0
		for k := range gd {
			if math.IsNaN(float64(gd[k])) || math.IsNaN(float64(wd[k])) {
				nan++
				continue
			}
			if d := math.Abs(float64(gd[k] - wd[k])); d > worst {
				worst = d
			}
		}
		if worst > 0.05 || nan > 0 {
			t.Errorf("%s: worst %.4g nan %d go[0:4]=%v want[0:4]=%v", key, worst, nan, fmtAF(gd[:4]), fmtAF(wd[:4]))
		}
	}
}
