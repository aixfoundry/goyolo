package v11

import (
	"fmt"
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"

	"github.com/aixfoundry/goyolo"
)

func TestLayerDrift(t *testing.T) {
	golden, err := goyolo.LoadSafetensorsFile[float32]("../testdata/yolo11n_golden.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	m, err := Load[float32]("n", 80, "../testdata/yolo11n.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	m.Train(false)
	x := golden["input"].(*gotorch.Tensor[float32])
	if _, err := m.Forward(x); err != nil {
		t.Fatal(err)
	}
	for _, i := range []int{9, 10, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22} {
		want, ok := golden[fmt.Sprintf("l%d", i)].(*gotorch.Tensor[float32])
		if !ok {
			continue
		}
		got := m.LayerOutput(i)
		gd, wd := got.Data(), want.Data()
		worst, maxw := 0.0, 0.0
		for j := range gd {
			if d := math.Abs(float64(gd[j] - wd[j])); d > worst {
				worst = d
			}
			if float64(wd[j]) > maxw {
				maxw = float64(wd[j])
			}
		}
		fmt.Printf("layer %2d: max abs %g (golden max %g) shape %v vs %v\n", i, worst, maxw, got.Shape(), want.Shape())
	}
}
