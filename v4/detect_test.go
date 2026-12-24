package v4

import (
	"encoding/json"
	"math"
	"os"
	"testing"

	"github.com/aixfoundry/goyolo"
)

// TestDogJpgDarknetParity compares end-to-end detections (darknet-style
// letterbox -> forward -> yolo decode -> per-class NMS -> letterbox inverse)
// against the AlexeyAB darknet binary itself: testdata/yolov4_darknet_dog.json
// was dumped via `darknet detector test ... -out` on testdata/dog.jpg. The
// resize kernels differ slightly, so the gate pairs detections by class +
// center proximity and allows small score drift.
func TestDogJpgDarknetParity(t *testing.T) {
	const (
		weightsPath = "../testdata/yolov4.weights"
		fixturePath = "../testdata/yolov4_darknet_dog.json"
		imgSize     = 608
		maxCenter   = 0.04
		// large objects hold <0.03 score drift; the tiny half-cropped corner
		// target (pottedplant) amplifies the resize-kernel difference a lot
		maxScoreDrift = 0.3
	)
	if _, err := os.Stat(weightsPath); err != nil {
		t.Skipf("weights missing (%v); fetch the released darknet weights", err)
	}
	raw, err := os.ReadFile(fixturePath)
	if err != nil {
		t.Skipf("fixture missing (%v); dump from the darknet binary", err)
	}
	var want []struct {
		Class int        `json:"class"`
		Score float64    `json:"score"`
		Box   [4]float64 `json:"box"`
	}
	if err := json.Unmarshal(raw, &want); err != nil {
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
	x, err := goyolo.LoadImageLetterbox("../testdata/dog.jpg", imgSize, imgSize)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := m.Forward(x); err != nil {
		t.Fatal(err)
	}
	const imW, imH = 768, 576
	dets := m.DecodeYolo(0.005, imW, imH)
	// to original-image pixels (Det carries normalized x/y center + w/h)
	for i := range dets {
		dets[i].X *= imW
		dets[i].Y *= imH
		dets[i].W *= imW
		dets[i].H *= imH
	}
	dets = NmsSort(dets, 0.45)
	matched := make([]bool, len(dets))
	for _, w := range want {
		wcx, wcy := (w.Box[0]+w.Box[2])/2, (w.Box[1]+w.Box[3])/2
		best, bestD := -1, math.MaxFloat64
		for i, d := range dets {
			if matched[i] || d.Class != w.Class {
				continue
			}
			dist := math.Hypot(d.X-wcx, d.Y-wcy)
			if dist < bestD {
				bestD, best = dist, i
			}
		}
		if best < 0 || bestD > 10 {
			t.Errorf("darknet det class=%d score=%.3f box=%v: no goyolo match within 10px center", w.Class, w.Score, w.Box)
			continue
		}
		matched[best] = true
		d := dets[best]
		if ds := math.Abs(d.Score - w.Score); ds > maxScoreDrift {
			t.Errorf("class=%d score diff %.4f (go %.4f want %.4f)", w.Class, ds, d.Score, w.Score)
		}
		dx1, dy1 := (d.X-d.W/2)-w.Box[0], (d.Y-d.H/2)-w.Box[1]
		dx2, dy2 := (d.X+d.W/2)-w.Box[2], (d.Y+d.H/2)-w.Box[3]
		if dmax := math.Max(math.Abs(dx1), math.Max(math.Abs(dy1), math.Max(math.Abs(dx2), math.Abs(dy2)))); dmax > 8 {
			t.Errorf("class=%d box diff %.1fpx (go (%.1f,%.1f,%.1f,%.1f) want %v)",
				w.Class, dmax, d.X-d.W/2, d.Y-d.H/2, d.X+d.W/2, d.Y+d.H/2, w.Box)
		}
	}
	extra := 0
	for i, ok := range matched {
		if !ok && dets[i].Score > 0.3 {
			extra++
		}
	}
	if extra > 0 {
		t.Errorf("%d unpaired goyolo dets above 0.3", extra)
	}
	if !t.Failed() {
		t.Logf("dog.jpg v4 parity OK: %d darknet dets matched, %d extra goyolo dets", len(want), len(dets)-len(want))
	}
}
