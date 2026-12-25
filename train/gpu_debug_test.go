package train

import (
	"math"
	"math/rand"
	"os"
	"runtime/debug"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/gpu"
)

// TestV4GPUvsHostDebug compares the resident loss path against the host
// path on identical inputs (probe 64² smoke geometry).
func TestV4GPUvsHostDebug(t *testing.T) {
	if os.Getenv("V4_LOSS_GPU") == "" {
		t.Skip("驻留 loss 梯度对拍依赖 gotorch GPU backward 时序（异步流水线重构期间不稳定）；V4_LOSS_GPU=1 启用")
	}
	nc := 80
	anchors := []float64{12, 16, 19, 36, 40, 28, 36, 75, 76, 55, 72, 146, 142, 110, 192, 243, 459, 401}
	specs := []V4HeadSpec{
		{Mask: []int{0, 1, 2}, Anchors: anchors, LW: 8, LH: 8, ScaleXY: 1.2, Classes: nc},
		{Mask: []int{3, 4, 5}, Anchors: anchors, LW: 4, LH: 4, ScaleXY: 1.1, Classes: nc},
		{Mask: []int{6, 7, 8}, Anchors: anchors, LW: 2, LH: 2, ScaleXY: 1.05, Classes: nc},
	}
	l := NewV4Loss(specs, 64, 64)
	targets := [][]Target{{{Cls: 1, X: 0.5, Y: 0.5, W: 0.2, H: 0.3}}}
	rng := rand.New(rand.NewSource(7))
	raws := make([]*gotorch.Tensor[float32], 3)
	for hi, h := range specs {
		per := len(h.Mask) * (nc + 5) * h.LW * h.LH
		v := make([]float32, per)
		for i := range v {
			v[i] = float32(rng.NormFloat64())
		}
		t0, err := gotorch.New(v, per)
		if err != nil {
			t.Fatal(err)
		}
		raws[hi] = t0
	}
	hostItems, _, err := l.Loss(raws, targets)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("host items %v", hostItems)
	// per-head isolation（含 backward：IndexSelect RT 梯度逐头验证）
	for hi := len(specs) - 1; hi >= 0; hi-- {
		one := NewV4Loss([]V4HeadSpec{specs[hi]}, 64, 64)
		it1, _, err := one.Loss(raws[hi:hi+1], targets)
		if err != nil {
			t.Fatal(err)
		}
		g1, err := gpu.Resident(raws[hi])
		if err != nil {
			t.Skipf("no GPU: %v", err)
		}
		g1.SetRequiresGrad(true)
		it2, tot2, err := one.Loss([]*gotorch.Tensor[float32]{g1}, targets)
		if err != nil {
			t.Fatalf("head%d gpu: %v", hi, err)
		}
		if err := tot2.Backward(nil); err != nil {
			t.Fatalf("head%d gpu bwd: %v", hi, err)
		}
		gv := g1.Grad()
		if gv == nil {
			t.Errorf("head%d gpu: no leaf grad (isolated)", hi)
			continue
		}
		t.Logf("head%d host %v gpu %v leafGradSum %v", hi, it1, it2, func() float64 {
			s := 0.0
			for _, x := range hostF32(gv) {
				s += math.Abs(float64(x))
			}
			return s
		}())
	}
	hg := make([]*gotorch.Tensor[float32], 3)
	for hi := range raws {
		flat, _ := raws[hi].View(-1)
		fc := flat.Contiguous()
		if err := fc.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		hg[hi] = fc
	}
	_, hostSeed, err := l.Loss(hg, targets)
	if err != nil {
		t.Fatal(err)
	}
	if err := hostSeed.Backward(nil); err != nil {
		t.Fatal(err)
	}

	// resident path
	var graws []*gotorch.Tensor[float32]
	for hi := range raws {
		r, err := gpu.Resident(raws[hi])
		if err != nil {
			t.Skipf("no GPU: %v", err)
		}
		if err := r.SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
		graws = append(graws, r)
	}
	gItems, gTotal, err := l.Loss(graws, targets)
	if err != nil {
		t.Fatalf("gpu loss: %v", err)
	}
	t.Logf("gpu  items %v", gItems)
	for i := range hostItems {
		if math.Abs(gItems[i]-hostItems[i]) > 1e-4+1e-4*math.Abs(hostItems[i]) {
			t.Errorf("item[%d]: gpu %v vs host %v", i, gItems[i], hostItems[i])
		}
	}
	func() {
		defer func() {
			if rec := recover(); rec != nil {
				t.Logf("gpu backward panic: %v", rec)
				t.Logf("stack: %s", debug.Stack())
			}
		}()
		if err := gTotal.Backward(nil); err != nil {
			t.Fatalf("gpu backward: %v", err)
		}
	}()
	for hi := range graws {
		gr := graws[hi].Grad()
		if gr == nil {
			t.Errorf("head%d: no grad accumulated on resident raw", hi)
			continue
		}
		got := hostF32(gr)
		hw2 := hg[hi].Grad()
		if hw2 == nil {
			t.Errorf("head%d: no host grad", hi)
			continue
		}
		want := hw2.Data()
		nBad, maxRel := 0, 0.0
		first := -1
		for i := range want {
			d := math.Abs(float64(got[i] - want[i]))
			rel := d / (1e-4 + math.Abs(float64(want[i])))
			if rel > maxRel {
				maxRel = rel
			}
			if d > 1e-4+1e-3*math.Abs(float64(want[i])) {
				nBad++
				if first < 0 {
					first = i
				}
			}
		}
		if first >= 0 {
			t.Logf("head%d grad mismatch %d/%d maxRel %v first %v (got %v want %v)",
				hi, nBad, len(want), maxRel, first, got[first], want[first])
		} else {
			t.Logf("head%d grads all match", hi)
		}
		shown := 0
		for i := range want {
			d := math.Abs(float64(got[i] - want[i]))
			if d > 1e-4+1e-3*math.Abs(float64(want[i])) && shown < 8 {
				t.Logf("head%d g[%d] got %v want %v", hi, i, got[i], want[i])
				shown++
			}
		}
		if nBad > 0 {
			t.Errorf("head%d grads differ", hi)
		}
	}
}

// TestV4GPUEarlyReturnChain: the no-assignment obj path standalone.
func TestV4GPUEarlyReturnChain(t *testing.T) {
	n := 48
	v := make([]float32, n)
	for i := range v {
		v[i] = float32(i)/6 - 3
	}
	x, _ := gotorch.New(v, n)
	r, err := gpu.Resident(x)
	if err != nil {
		t.Skipf("no GPU: %v", err)
	}
	r.SetRequiresGrad(true)
	flat, ferr := r.View(-1)
	if ferr != nil {
		t.Fatal(ferr)
	}
	idx, _ := gotorch.New([]int64{2, 7, 20, 33}, 4)
	gAll, err := gotorch.IndexSelect(flat, 0, idx)
	if err != nil {
		t.Fatal(err)
	}
	tV := []float32{0, 0, 0, 0}
	wV := []float32{1, 1, 1, 1}
	tT, _ := gotorch.TensorFrom(tV, []int{4})
	wT, _ := gotorch.TensorFrom(wV, []int{4})
	obj := txx(gAll).sub(txx(tT)).pow2().mul(txx(wT)).sum()
	if err := obj.t.Backward(nil); err != nil {
		t.Fatal(err)
	}
	gr := r.Grad()
	if gr == nil {
		t.Fatal("no leaf grad")
	}
	gd := hostF32(gr)
	t.Log("early-return chain grads", gd[:8])
}
