package goyolo

import (
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
)

func TestPostProcessNMS(t *testing.T) {
	// nc=1, 4 anchors: two heavily overlapping dets (NMS keeps one), one
	// below conf, one disjoint. y layout [1, 5, 4]: rows x,y,w,h,cls.
	px := func(x, y, w, h, s float32) []float32 {
		return []float32{x, y, w, h, s}
	}
	anchors := [][]float32{
		px(10, 10, 20, 20, 0.9),    // kept
		px(11, 11, 20, 20, 0.8),    // suppressed by det 0 (IoU ~0.83)
		px(100, 100, 30, 40, 0.05), // below conf 0.25
		px(300, 300, 10, 10, 0.6),  // kept
	}
	flat := make([]float32, 0, 20)
	for row := range 5 {
		for _, a := range anchors {
			flat = append(flat, a[row])
		}
	}
	y, err := gotorch.New(flat, 1, 5, 4)
	if err != nil {
		t.Fatal(err)
	}
	dets, err := PostProcess(y, 1, 0.25, 0.5, 300)
	if err != nil {
		t.Fatal(err)
	}
	if len(dets) != 2 {
		t.Fatalf("want 2 dets, got %d: %+v", len(dets), dets)
	}
	if dets[0].Score != 0.9 || dets[0].X1 != 0 || dets[0].Y1 != 0 || dets[0].X2 != 20 || dets[0].Y2 != 20 {
		t.Errorf("det 0 wrong: %+v", dets[0])
	}
	if dets[1].Score != 0.6 || dets[1].Class != 0 {
		t.Errorf("det 1 wrong: %+v", dets[1])
	}
}

func TestIou(t *testing.T) {
	if v := iou(0, 0, 10, 10, 5, 5, 15, 15); math.Abs(float64(v)-25.0/175.0) > 1e-6 {
		t.Errorf("iou overlap = %g, want %g", v, 25.0/175.0)
	}
	if v := iou(0, 0, 10, 10, 20, 20, 30, 30); v != 0 {
		t.Errorf("disjoint iou = %g, want 0", v)
	}
	if v := iou(0, 0, 10, 10, 0, 0, 10, 10); v != 1 {
		t.Errorf("identical iou = %g, want 1", v)
	}
}
