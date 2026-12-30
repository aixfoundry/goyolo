package train

import (
	"math/rand"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/gpu"
)

// TestLossGraphEquiv: LossTargets (eager variable-P) vs LossFromResident
// (PCap-padded) must agree to f32 sum-order noise.
func TestLossGraphEquiv(t *testing.T) {
	if !gpuAvailable() {
		t.Skip("GPU required")
	}
	rng := rand.New(rand.NewSource(7))
	mk := func(b, cOut, A int) *gotorch.Tensor[float32] {
		n := b * cOut * A
		d := make([]float32, n)
		for i := range d {
			d[i] = float32(rng.NormFloat64())
		}
		tt, err := gotorch.New(d, b, cOut, A)
		if err != nil {
			t.Fatal(err)
		}
		return tt
	}
	b, A := 2, 8400
	boxH, clsH := mk(b, 64, A), mk(b, 80, A)
	box, err := gpu.Resident(boxH)
	if err != nil {
		t.Fatal(err)
	}
	cls, err := gpu.Resident(clsH)
	if err != nil {
		t.Fatal(err)
	}
	if err := box.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	if err := cls.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	shapes := [][2]int{{80, 80}, {40, 40}, {20, 20}}
	batches := [][]Target{
		{{Cls: 5, X: 0.35, Y: 0.35, W: 0.25, H: 0.25}, {Cls: 0, X: 0.72, Y: 0.62, W: 0.3, H: 0.3}},
		{{Cls: 0, X: 0.45, Y: 0.5, W: 0.3, H: 0.35}, {Cls: 7, X: 0.3, Y: 0.7, W: 0.15, H: 0.2}},
	}
	l := NewDetectionLoss(80, 16, []int{8, 16, 32})
	items1, total1, err := l.Loss(box, cls, shapes, batches)
	if err != nil {
		t.Fatal(err)
	}
	if err := total1.Backward(nil); err != nil {
		t.Fatal(err)
	}
	bg, cg := box.Grad(), cls.Grad()
	if bg == nil || cg == nil {
		t.Fatal("eager grads missing")
	}

	box2, err := box.Detach(), error(nil)
	_ = box2
	b2h, c2h := box.Detach(), cls.Detach()
	b2r, err := gpu.Resident(b2h)
	if err != nil {
		t.Fatal(err)
	}
	c2r, err := gpu.Resident(c2h)
	if err != nil {
		t.Fatal(err)
	}
	b2, c2 := b2r, c2r
	if err := b2.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	if err := c2.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	_ = mk
	res, err := l.NewLossResident(b2, c2, shapes, batches)
	if err != nil {
		t.Fatal(err)
	}
	total2, err := l.LossFromResident(b2, c2, res)
	if err != nil {
		t.Fatal(err)
	}
	if err := total2.Backward(nil); err != nil {
		t.Fatal(err)
	}
	bg2, cg2 := b2.Grad(), c2.Grad()
	h1, err := gpu.Fetch(bg)
	if err != nil {
		t.Fatal(err)
	}
	h2, err := gpu.Fetch(bg2)
	if err != nil {
		t.Fatal(err)
	}
	d1 := h1.Data()
	d2 := h2.Data()
	nbad := 0
	maxd := float32(0)
	for i := range d1 {
		d := d1[i] - d2[i]
		if d < 0 {
			d = -d
		}
		if d > maxd {
			maxd = d
		}
		if d > 1e-4*(1+abs32(d1[i])) {
			nbad++
		}
	}
	t.Logf("box grad: %d/%d beyond tol, max abs diff %g", nbad, len(d1), maxd)
	c1h, _ := gpu.Fetch(cg)
	c1h2, _ := gpu.Fetch(cg2)
	cd1, cd2 := c1h.Data(), c1h2.Data()
	nbadc := 0
	maxdc := float32(0)
	for i := range cd1 {
		d := cd1[i] - cd2[i]
		if d < 0 {
			d = -d
		}
		if d > maxdc {
			maxdc = d
		}
		if d > 1e-4*(1+abs32(cd1[i])) {
			nbadc++
		}
	}
	t.Logf("cls grad: %d/%d beyond tol, max abs diff %g", nbadc, len(cd1), maxdc)
	if nbad > 0 || nbadc > 0 {
		t.Fatalf("graph-equiv mismatch: box %d cls %d", nbad, nbadc)
	}
	_ = items1
}

func abs32(v float32) float32 {
	if v < 0 {
		return -v
	}
	return v
}

func gpuAvailable() bool { return true }
