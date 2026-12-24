package v8

import (
	"encoding/json"
	"math"
	"os"
	"testing"

	"github.com/aixfoundry/goyolo"
)

// TestBusJpgParity compares end-to-end detections (letterbox → forward →
// NMS → scale-back) against ultralytics predictions exported to
// testdata/bus_v8_python.json. The resize kernel differs (cv2 INTER_LINEAR vs
// x/image), so edge-of-threshold detections may differ; conf is lowered to
// capture them and the gate pairs detections by class + box proximity.
func TestBusJpgParity(t *testing.T) {
	const (
		weightsPath = "../testdata/yolov8n.safetensors"
		fixturePath = "../testdata/bus_v8_python.json"
	)
	if _, err := os.Stat(weightsPath); err != nil {
		t.Skipf("weights missing (%v); run tools/export_weights.py", err)
	}
	raw2, err := os.ReadFile(fixturePath)
	if err != nil {
		t.Skipf("fixture missing (%v); run tools/export_weights.py", err)
	}
	var raw []struct {
		Class int        `json:"class"`
		Score float64    `json:"score"`
		Box   [4]float64 `json:"box"`
	}
	if err := json.Unmarshal(raw2, &raw); err != nil {
		t.Fatal(err)
	}
	var want []goyolo.Det
	for _, r := range raw {
		want = append(want, goyolo.Det{
			Class: r.Class, Score: float32(r.Score),
			X1: float32(r.Box[0]), Y1: float32(r.Box[1]), X2: float32(r.Box[2]), Y2: float32(r.Box[3]),
		})
	}
	m, err := Load[float32]("n", 80, weightsPath)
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
	// conf below python's smallest exported score so borderline dets survive.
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
			dist := math.Abs(dx1-float64(w.X1)) + math.Abs(dy1-float64(w.Y1)) + math.Abs(dx2-float64(w.X2)) + math.Abs(dy2-float64(w.Y2))
			if dist < bestD {
				bestD, best = dist, i
			}
		}
		if best < 0 || bestD > 20 {
			t.Errorf("python det class=%d score=%.3f box=(%.1f,%.1f,%.1f,%.1f): no goyolo match within 5px/axis",
				w.Class, w.Score, w.X1, w.Y1, w.X2, w.Y2)
			continue
		}
		matched[best] = true
		dx1, dy1, dx2, dy2 := lb.ScaleRect(dets[best])
		if ds := math.Abs(float64(dets[best].Score) - float64(w.Score)); ds > 0.02 {
			t.Errorf("class=%d score diff %.4f (go %.4f want %.4f)", w.Class, ds, dets[best].Score, w.Score)
		}
		if dx := math.Max(math.Abs(dx1-float64(w.X1)), math.Max(math.Abs(dy1-float64(w.Y1)), math.Max(math.Abs(dx2-float64(w.X2)), math.Abs(dy2-float64(w.Y2))))); dx > 5 {
			t.Errorf("class=%d box diff %.1fpx (go (%.1f,%.1f,%.1f,%.1f) want (%.1f,%.1f,%.1f,%.1f))",
				w.Class, dx, dx1, dy1, dx2, dy2, w.X1, w.Y1, w.X2, w.Y2)
		}
	}
	if !t.Failed() {
		t.Logf("bus.jpg parity OK: %d python dets matched, %d extra goyolo dets", len(want), len(dets)-len(want))
	}
}
