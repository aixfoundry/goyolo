package v9

import (
	"encoding/json"
	"math"
	"os"
	"testing"

	"github.com/aixfoundry/goyolo"
)

// TestBusJpgParity compares end-to-end detections (letterbox → forward →
// NMS → scale-back) against ultralytics yolov9t predictions exported to
// testdata/bus_v9_python.json. The resize kernel differs (cv2 vs x/image),
// so edge-of-threshold detections may differ; conf is lowered to capture
// them and the gate pairs detections by class + box proximity.
func TestBusJpgParity(t *testing.T) {
	const (
		weightsPath = "../testdata/yolov9t.safetensors"
		fixturePath = "../testdata/bus_v9_python.json"
	)
	if _, err := os.Stat(weightsPath); err != nil {
		t.Skipf("weights missing (%v); run tools/export_weights.py yolov10n.pt", err)
	}
	raw2, err := os.ReadFile(fixturePath)
	if err != nil {
		t.Skipf("fixture missing (%v); export ultralytics predictions", err)
	}
	var want []struct {
		Class int        `json:"class"`
		Score float64    `json:"score"`
		Box   [4]float64 `json:"box"`
	}
	if err := json.Unmarshal(raw2, &want); err != nil {
		t.Fatal(err)
	}
	m, err := New[float32](80)
	if err != nil {
		t.Fatal(err)
	}
	m.Train(false)
	st, err := goyolo.LoadSafetensorsFile[float32](weightsPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := m.LoadWeights(st); err != nil {
		t.Fatal(err)
	}
	x, lb, err := goyolo.LoadImageTensor("../testdata/bus.jpg", 640)
	if err != nil {
		t.Fatal(err)
	}
	y, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	dets, err := goyolo.PostProcess(y, 80, 0.2, 0.45, 300)
	if err != nil {
		t.Fatal(err)
	}
	matched := make([]bool, len(dets))
	for _, w := range want {
		best, bestD := -1, math.MaxFloat64
		for i, d := range dets {
			if matched[i] || d.Class != w.Class {
				continue
			}
			dx1, dy1, dx2, dy2 := lb.ScaleRect(d)
			dist := math.Abs(dx1-float64(w.Box[0])) + math.Abs(dy1-float64(w.Box[1])) + math.Abs(dx2-float64(w.Box[2])) + math.Abs(dy2-float64(w.Box[3]))
			if dist < bestD {
				bestD, best = dist, i
			}
		}
		if best < 0 || bestD > 20 {
			t.Errorf("python det class=%d score=%.3f box=%v: no goyolo match within 5px/axis", w.Class, w.Score, w.Box)
			continue
		}
		matched[best] = true
		d := dets[best]
		if ds := math.Abs(float64(d.Score) - w.Score); ds > 0.02 {
			t.Errorf("class=%d score diff %.4f (go %.4f want %.4f)", w.Class, ds, d.Score, w.Score)
		}
		dx1, dy1, dx2, dy2 := lb.ScaleRect(d)
		if dx := math.Max(math.Abs(dx1-w.Box[0]), math.Max(math.Abs(dy1-w.Box[1]), math.Max(math.Abs(dx2-w.Box[2]), math.Abs(dy2-w.Box[3])))); dx > 5 {
			t.Errorf("class=%d box diff %.1fpx (go (%.1f,%.1f,%.1f,%.1f) want %v)",
				w.Class, dx, dx1, dy1, dx2, dy2, w.Box)
		}
	}
	if !t.Failed() {
		t.Logf("bus.jpg v9 parity OK: %d python dets matched, %d extra goyolo dets", len(want), len(dets)-len(want))
	}
}
