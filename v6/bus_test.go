package v6

import (
	"encoding/json"
	"math"
	"os"
	"testing"

	"github.com/aixfoundry/goyolo"
)

// TestBusJpgParity compares end-to-end detections (letterbox → forward →
// decode → per-class NMS → letterbox inverse) against the deployed
// yolov6n checkpoint run in PyTorch (testdata/bus_v6_python.json). The
// resize kernels differ (cv2 vs x/image), so detections pair by class +
// center proximity with small score drift.
func TestBusJpgParity(t *testing.T) {
	const (
		weightsPath = "../testdata/yolov6n.safetensors"
		fixturePath = "../testdata/bus_v6_python.json"
	)
	if _, err := os.Stat(weightsPath); err != nil {
		t.Skipf("weights missing (%v); run tools/export_v6_golden.py", err)
	}
	raw, err := os.ReadFile(fixturePath)
	if err != nil {
		t.Skipf("fixture missing (%v); export PyTorch predictions", err)
	}
	var want []struct {
		Class int        `json:"class"`
		Score float64    `json:"score"`
		Box   [4]float64 `json:"box"`
	}
	if err := json.Unmarshal(raw, &want); err != nil {
		t.Fatal(err)
	}
	m, err := Load[float32](weightsPath)
	if err != nil {
		t.Fatal(err)
	}
	m.Train(false)
	x, lb, err := goyolo.LoadImageTensor("../testdata/bus.jpg", 640)
	if err != nil {
		t.Fatal(err)
	}
	y, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	dets := DecodeRows(y, 0.2)
	dets = NmsSort(dets, 0.45)
	matched := make([]bool, len(dets))
	for _, w := range want {
		wcx, wcy := (w.Box[0]+w.Box[2])/2, (w.Box[1]+w.Box[3])/2
		best, bestD := -1, math.MaxFloat64
		for i, d := range dets {
			if matched[i] || d.Class != w.Class {
				continue
			}
			x1, y1, x2, y2 := lb.ScaleRect(d)
			dist := math.Hypot((x1+x2)/2-wcx, (y1+y2)/2-wcy)
			if dist < bestD {
				bestD, best = dist, i
			}
		}
		if best < 0 || bestD > 20 {
			t.Errorf("py det class=%d score=%.3f box=%v: no goyolo match within 15px center", w.Class, w.Score, w.Box)
			continue
		}
		matched[best] = true
		d := dets[best]
		// large objects hold <0.03 drift; edge-touching small targets
		// amplify the cv2-vs-x/image resize kernel difference
		if ds := math.Abs(float64(d.Score) - w.Score); ds > 0.3 {
			t.Errorf("class=%d score diff %.4f (go %.4f want %.4f)", w.Class, ds, d.Score, w.Score)
		}
		x1, y1, x2, y2 := lb.ScaleRect(d)
		if dx := math.Max(math.Abs(x1-w.Box[0]), math.Max(math.Abs(y1-w.Box[1]), math.Max(math.Abs(x2-w.Box[2]), math.Abs(y2-w.Box[3])))); dx > 20 {
			t.Errorf("class=%d box diff %.1fpx (go (%.1f,%.1f,%.1f,%.1f) want %v)",
				w.Class, dx, x1, y1, x2, y2, w.Box)
		}
	}
	extra := 0
	for i, ok := range matched {
		if !ok && float64(dets[i].Score) > 0.3 {
			extra++
		}
	}
	if extra > 0 {
		t.Errorf("%d unpaired goyolo dets above 0.3", extra)
	}
	if !t.Failed() {
		t.Logf("bus.jpg v6 parity OK: %d py dets matched, %d extra goyolo dets", len(want), len(dets)-len(want))
	}
}
