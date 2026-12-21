package v2

import (
	"encoding/json"
	"math"
	"os"
	"testing"

	"github.com/aixfoundry/goyolo"
)

// TestDogJpgDarknetParity compares end-to-end detections (darknet-style
// letterbox (darknet letterbox_image) -> forward -> decode) against the reference darknet binary
// itself: testdata/v2_darknet_dog.json was dumped from libdarknet
// get_network_boxes on data/dog.jpg. The resize kernels differ slightly, so
// the gate pairs detections by class + box proximity and allows small score
// drift.
func TestDogJpgDarknetParity(t *testing.T) {
	const (
		weightsPath   = "../testdata/yolov2-voc.weights"
		fixturePath   = "../testdata/yolov2_darknet_dog.json"
		imgSize       = 416
		maxCenter     = 0.03
		maxScoreDrift = 0.08
	)
	if _, err := os.Stat(weightsPath); err != nil {
		t.Skipf("weights missing (%v); fetch the released darknet weights", err)
	}
	raw2, err := os.ReadFile(fixturePath)
	if err != nil {
		t.Skipf("fixture missing (%v); dump from the darknet binary", err)
	}
	var want []struct {
		Class int        `json:"class"`
		Score float64    `json:"score"`
		Box   [4]float64 `json:"box"`
	}
	if err := json.Unmarshal(raw2, &want); err != nil {
		t.Fatal(err)
	}
	m, err := New[float32]()
	if err != nil {
		t.Fatal(err)
	}
	m.Train(false)
	if err := LoadV2Weights(m, weightsPath); err != nil {
		t.Fatal(err)
	}
	x, err := goyolo.LoadImageLetterbox("../testdata/dog.jpg", imgSize, imgSize)
	if err != nil {
		t.Fatal(err)
	}
	y, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	dets := DecodeRegion(y, 0.005, 768, 576)
	dets = nmsSort(dets, 0.4)
	matched := make([]bool, len(dets))
	for _, w := range want {
		wc := [2]float64{(w.Box[0] + w.Box[2]) / 2, (w.Box[1] + w.Box[3]) / 2}
		best, bestDist := -1, math.MaxFloat64
		for i, d := range dets {
			if matched[i] || d.Class != w.Class {
				continue
			}
			dist := math.Abs(d.X-wc[0]) + math.Abs(d.Y-wc[1])
			if dist < bestDist {
				bestDist, best = dist, i
			}
		}
		if best < 0 || bestDist > maxCenter {
			t.Errorf("darknet det class=%d score=%.3f center=(%.3f,%.3f): no goyolo match within %.3f",
				w.Class, w.Score, wc[0], wc[1], maxCenter)
			continue
		}
		matched[best] = true
		d := dets[best]
		if ds := math.Abs(d.Score - w.Score); ds > maxScoreDrift {
			t.Errorf("class=%d score diff %.4f (go %.4f want %.4f)", w.Class, ds, d.Score, w.Score)
		}
		if dx := math.Max(math.Abs(d.X-wc[0]), math.Abs(d.Y-wc[1])); dx > maxCenter {
			t.Errorf("class=%d center diff %.4f (go (%.3f,%.3f) want (%.3f,%.3f))",
				w.Class, dx, d.X, d.Y, wc[0], wc[1])
		}
	}
	if !t.Failed() {
		t.Logf("dog.jpg darknet parity OK: %d darknet dets matched, %d extra goyolo dets", len(want), len(dets)-len(want))
	}
}

// nmsSort transcribes darknet's do_nms_sort: per-class greedy suppression.
func nmsSort(dets []Det, thresh float64) []Det {
	boxIoU := func(a, b Det) float64 {
		ax1, ay1, ax2, ay2 := a.X-a.W/2, a.Y-a.H/2, a.X+a.W/2, a.Y+a.H/2
		bx1, by1, bx2, by2 := b.X-b.W/2, b.Y-b.H/2, b.X+b.W/2, b.Y+b.H/2
		ix := min(ax2, bx2) - max(ax1, bx1)
		iy := min(ay2, by2) - max(ay1, by1)
		if ix <= 0 || iy <= 0 {
			return 0
		}
		inter := ix * iy
		return inter / (a.W*a.H + b.W*b.H - inter)
	}
	kill := make([]bool, len(dets))
	var kept []Det
	idx := make([]int, len(dets))
	for i := range idx {
		idx[i] = i
	}
	for i := 0; i < len(idx); i++ { // insertion sort by score desc, stable
		for j := i; j > 0 && dets[idx[j]].Score > dets[idx[j-1]].Score; j-- {
			idx[j], idx[j-1] = idx[j-1], idx[j]
		}
	}
	for _, i := range idx {
		if kill[i] {
			continue
		}
		kept = append(kept, dets[i])
		for _, j := range idx {
			if j == i || kill[j] || dets[j].Class != dets[i].Class {
				continue
			}
			if boxIoU(dets[i], dets[j]) > thresh {
				kill[j] = true
			}
		}
	}
	return kept
}
