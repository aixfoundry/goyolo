package v9

import (
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"

	"github.com/aixfoundry/goyolo"
)

// TestLayerBisect: train-mode per-layer forward against the torch reference
// (/tmp/opencode/v9_layer_dump.py) — locates the first diverging layer.
func TestLayerBisect(t *testing.T) {
	gold, err := goyolo.LoadSafetensorsFile[float32]("/tmp/opencode/v9_train_layers.safetensors")
	if err != nil {
		t.Skipf("bisect golden missing: %v", err)
	}
	x := gold["-1"].(*gotorch.Tensor[float32]).Contiguous()
	m, err := New[float32](80)
	if err != nil {
		t.Fatal(err)
	}
	st, err := goyolo.LoadSafetensorsFile[float32]("../testdata/yolov9t.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	if err := m.LoadWeights(st); err != nil {
		t.Fatal(err)
	}
	m.Train(true)
	if _, _, _, err := m.ForwardTrain(x); err != nil {
		t.Fatal(err)
	}
	for i := range m.g.Len() - 1 {
		goldKey := itoa(i)
		if _, ok := gold[goldKey]; !ok {
			continue
		}
		out := m.g.Output(i)
		want := gold[goldKey].(*gotorch.Tensor[float32]).Data()
		got := out.Detach().Data()
		if len(got) != len(want) {
			t.Logf("layer %d: len %d vs %d (tuple output?)", i, len(got), len(want))
			continue
		}
		maxd, rel := 0.0, 0.0
		for j := range got {
			d := math.Abs(float64(got[j] - want[j]))
			if d > maxd {
				maxd = d
			}
			if r := d / math.Max(math.Abs(float64(want[j])), 1e-3); r > rel && d > 1e-4 {
				rel = r
			}
		}
		t.Logf("layer %d: maxdiff %.3g maxrel %.3g", i, maxd, rel)
	}
}

func itoa(i int) string {
	if i == 0 {
		return "0"
	}
	digits := ""
	for ; i > 0; i /= 10 {
		digits = string(rune('0'+i%10)) + digits
	}
	return digits
}
