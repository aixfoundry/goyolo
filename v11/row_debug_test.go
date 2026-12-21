package v11

import (
	"fmt"
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"

	"github.com/aixfoundry/goyolo"
)

func TestRowDebug(t *testing.T) {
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
	y, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	gd, wd := y.Data(), golden["output"].(*gotorch.Tensor[float32]).Data()
	a := y.Shape()[2]
	levels := []struct {
		name   string
		lo, hi int
	}{{"P3", 0, 6400}, {"P4", 6400, 8000}, {"P5", 8000, 8400}}
	for _, lv := range levels {
		for _, row := range []int{0, 1, 2, 3} {
			bad := 0
			worst := 0.0
			for i := lv.lo; i < lv.hi; i++ {
				d := math.Abs(float64(gd[row*a+i] - wd[row*a+i]))
				if d > 0.01+0.02*math.Abs(float64(wd[row*a+i])) {
					bad++
				}
				if d > worst {
					worst = d
				}
			}
			fmt.Printf("%s row %d: violations %d max %g\n", lv.name, row, bad, worst)
			_ = bad
		}
	}
	// also compare layer 10 (C2PSA) directly
	for i := range 23 {
		want, ok := golden[fmt.Sprintf("l%d", i)].(*gotorch.Tensor[float32])
		if !ok {
			continue
		}
		got := m.LayerOutput(i).Data()
		w := want.Data()
		worst := 0.0
		for j := range got {
			if d := math.Abs(float64(got[j] - w[j])); d > worst {
				worst = d
			}
		}
		if worst > 0.3 {
			fmt.Printf("layer %d max abs %g\n", i, worst)
		}
	}
}
