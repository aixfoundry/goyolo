package train

import (
	"fmt"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
	"github.com/aixfoundry/goyolo"
)

// TestE2EGain checks the official E2ELoss gain schedule against loss.py
// decay() numbers (epoch 0 at the init 0.8/0.2, linear decay to 0.1).
func TestE2EGain(t *testing.T) {
	tests := []struct {
		epochs, epoch int
		o2m, o2o      float64
	}{
		{100, 0, 0.8, 0.2},
		{100, 50, (1-50.0/99)*0.7 + 0.1, 1 - ((1-50.0/99)*0.7 + 0.1)},
		{100, 99, 0.1, 0.9},
		{3, 1, 0.45, 0.55}, // max(1-1/2,0)·0.7+0.1
		{3, 2, 0.1, 0.9},
	}
	for _, tt := range tests {
		g := &E2EGain{Epochs: tt.epochs}
		for range tt.epoch {
			g.Update()
		}
		o2m, o2o := g.Weights()
		if math.Abs(o2m-tt.o2m) > 1e-12 || math.Abs(o2o-tt.o2o) > 1e-12 {
			t.Errorf("epochs %d epoch %d: o2m %g o2o %g, want %g %g", tt.epochs, tt.epoch, o2m, o2o, tt.o2m, tt.o2o)
		}
	}
}

// tinyModel is a two-sublayer module with distinct-shape bias/weight params
// for optimizer/checkpoint tests.
type tinyModel struct {
	nn.Module[float32]
}

func newTinyModel(t *testing.T) *tinyModel {
	t.Helper()
	m := &tinyModel{}
	wp, _ := gotorch.New([]float32{0.1, 0.2, 0.3, 0.4}, 2, 2)
	bp, _ := gotorch.New([]float32{0.5, 0.6}, 2)
	fw, _ := gotorch.New([]float32{0.7, 0.8, 0.9}, 3, 1)
	fb, _ := gotorch.New([]float32{1.0, 1.1, 1.2}, 3)
	// register in fixed order: Parameters() yields registration order and
	// both the optimizer layout and the legacy-state remap depend on it
	for _, e := range []struct {
		name string
		p    *gotorch.Tensor[float32]
	}{
		{"conv.weight", wp}, {"conv.bias", bp}, {"fc.weight", fw}, {"fc.bias", fb},
	} {
		if err := m.RegisterParameter(e.name, e.p); err != nil {
			t.Fatal(err)
		}
	}
	return m
}

// TestNewSGDGroups pins the official build_optimizer split: bias group (any
// param named "*bias*") at weight decay 0 with nesterov on, the norm-weight
// group (names containing ".bn.") also at decay 0, the rest at
// decay=hyp.weight_decay, momentum 0.937 (torch engine/trainer.py
// build_optimizer SGD branch: optim_args nesterov=True, bias/bn no
// weight_decay key → torch default 0).
func TestNewSGDGroups(t *testing.T) {
	m := newTinyModel(t)
	opt := NewSGD(m, Config{Lr0: 0.01, Momentum: 0.937, WeightDecay: 0.0005})
	groups := opt.Groups()
	if len(groups) != 3 {
		t.Fatalf("%d groups, want 3", len(groups))
	}
	if len(groups[0].Params) != 2 || len(groups[1].Params) != 0 || len(groups[2].Params) != 2 {
		t.Fatalf("group sizes %d/%d/%d, want 2/0/2 (tinyModel has no .bn.)", len(groups[0].Params), len(groups[1].Params), len(groups[2].Params))
	}
	for i, g := range groups {
		if g.LR != 0.01 || g.Momentum != 0.937 || !g.Nesterov {
			t.Errorf("g%d lr %v momentum %v nesterov %v, want 0.01/0.937/true", i, g.LR, g.Momentum, g.Nesterov)
		}
	}
	if groups[0].WeightDecay != 0 {
		t.Errorf("bias group weight_decay %v, want 0", groups[0].WeightDecay)
	}
	if groups[2].WeightDecay != 0.0005 {
		t.Errorf("weight group weight_decay %v, want 0.0005", groups[2].WeightDecay)
	}
}

// TestNewSGDBNSplit pins the norm-layer name rule: a Conv block's BN weights
// (".bn." in the registered name) join the no-decay group 1, while the BN's
// own bias lands in the bias group (torch checks `hasattr(v, "bias")`
// before the BN branch — same precedence).
func TestNewSGDBNSplit(t *testing.T) {
	m := &tinyModel{}
	bw, _ := gotorch.New([]float32{0.3, 0.4}, 2)
	bb, _ := gotorch.New([]float32{0.5}, 1)
	cw, _ := gotorch.New([]float32{0.1, 0.2}, 2)
	for _, e := range []struct {
		name string
		p    *gotorch.Tensor[float32]
	}{
		{"0.bn.weight", bw}, {"0.bn.bias", bb}, {"0.conv.weight", cw},
	} {
		if err := m.RegisterParameter(e.name, e.p); err != nil {
			t.Fatal(err)
		}
	}
	groups := NewSGD(m, Config{Lr0: 0.01, Momentum: 0.937, WeightDecay: 0.0005}).Groups()
	if len(groups[0].Params) != 1 || len(groups[1].Params) != 1 || len(groups[2].Params) != 1 {
		t.Fatalf("group sizes %d/%d/%d, want 1/1/1 (bias/BN/weight)", len(groups[0].Params), len(groups[1].Params), len(groups[2].Params))
	}
	if groups[1].WeightDecay != 0 {
		t.Errorf("BN group weight_decay %v, want 0", groups[1].WeightDecay)
	}
}

// tinyShapes are tinyModel's parameter shapes in prefix order
// (conv.weight, conv.bias, fc.weight, fc.bias).
var tinyShapes = map[string][]int{
	"conv.weight": {2, 2}, "conv.bias": {2}, "fc.weight": {3, 1}, "fc.bias": {3},
}

// legacyFlatEntries builds a pre-dual-layout checkpoint's optimizer section:
// flat momentum indices over the prefix-ordered params, each buffer filled
// with a per-index constant so misplaced loads are caught bitwise.
func legacyFlatEntries(t *testing.T) (map[string]any, map[string]int) {
	t.Helper()
	names := []string{"conv.weight", "conv.bias", "fc.weight", "fc.bias"}
	entries := map[string]any{}
	fill := map[string]int{}
	for i, name := range names {
		shape := tinyShapes[name]
		n := 1
		for _, d := range shape {
			n *= d
		}
		data := make([]float32, n)
		data[0] = float32(i) + 1
		buf, err := gotorch.New(data, shape...)
		if err != nil {
			t.Fatal(err)
		}
		entries[fmt.Sprintf("opt.%d.momentum_buffer", i)] = buf
		fill[name] = i
	}
	return entries, fill
}

// resumeMomentum resumes ck into a fresh tinyModel and returns the flat
// momentum value per param name (all elements of a buffer share one value).
func resumeMomentum(t *testing.T, ck string) map[string]float32 {
	t.Helper()
	m := newTinyModel(t)
	opt := NewSGD(m, Config{Lr0: 0.01, Momentum: 0.937, WeightDecay: 0.0005})
	if err := Resume(&m.Module, opt, ck); err != nil {
		t.Fatal(err)
	}
	out := map[string]float32{}
	for name, p := range m.Parameters() {
		st, ok := opt.State[p]
		if !ok || st.MomentumBuffer == nil {
			t.Errorf("%s: no momentum buffer after resume", name)
			continue
		}
		data := st.MomentumBuffer.Data()
		out[name] = data[0]
	}
	return out
}

// TestResumeLegacyCheckpoint: a pre-dual (flat single-group) checkpoint's
// momentum remaps onto the bias-first layout so every buffer lands on its
// same-named parameter bitwise (bias-first flat order: conv.bias 0,
// fc.bias 1, conv.weight 2, fc.weight 3).
func TestResumeLegacyCheckpoint(t *testing.T) {
	entries, fill := legacyFlatEntries(t)
	ck := filepath.Join(t.TempDir(), "legacy.safetensors")
	f, err := os.Create(ck)
	if err != nil {
		t.Fatal(err)
	}
	if err := gotorch.SaveST(f, entries); err != nil {
		t.Fatal(err)
	}
	f.Close()

	got := resumeMomentum(t, ck)
	for name, want := range map[string]float32{
		"conv.weight": float32(fill["conv.weight"]) + 1,
		"conv.bias":   float32(fill["conv.bias"]) + 1,
		"fc.weight":   float32(fill["fc.weight"]) + 1,
		"fc.bias":     float32(fill["fc.bias"]) + 1,
	} {
		if got[name] != want {
			t.Errorf("%s momentum %v, want %v (legacy flat value of its own name)", name, got[name], want)
		}
	}
}

// TestResumeRoundTrip: a current-format checkpoint (layout marker present)
// resumes bitwise; the same file with the marker stripped (transitional
// dual-group file) also resumes through the direct-load fallback.
func TestResumeRoundTrip(t *testing.T) {
	m := newTinyModel(t)
	entries := map[string]any{}
	saved := map[string][]float32{}
	for name, p := range m.Parameters() {
		entries[name] = p
		shape := tinyShapes[name]
		n := 1
		for _, d := range shape {
			n *= d
		}
		data := make([]float32, n)
		for j := range data { // distinct per element: catches index transposition
			data[j] = float32(len(name))*1000 + float32(j)
		}
		buf, err := gotorch.New(data, shape...)
		if err != nil {
			t.Fatal(err)
		}
		entries[fmt.Sprintf("opt.%d.momentum_buffer", biasFirstIndex(name))] = buf
		saved[name] = data
	}
	entries[optLayoutKey], _ = gotorch.New([]float32{1}, 1)

	dir := t.TempDir()
	writeCk := func(name string, m map[string]any) string {
		t.Helper()
		ck := filepath.Join(dir, name)
		f, err := os.Create(ck)
		if err != nil {
			t.Fatal(err)
		}
		if err := gotorch.SaveST(f, m); err != nil {
			t.Fatal(err)
		}
		f.Close()
		return ck
	}

	// saveCheckpoint stamps the layout marker
	tr := &Trainer{Model: newTinyModel(t)}
	marked := filepath.Join(dir, "saved.safetensors")
	if err := tr.saveCheckpoint(NewSGD(tr.Model, Config{Lr0: 0.01, Momentum: 0.937, WeightDecay: 0.0005}), marked); err != nil {
		t.Fatal(err)
	}
	st2, err := goyolo.LoadSafetensorsFile[float32](marked)
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := st2[optLayoutKey]; !ok {
		t.Errorf("saveCheckpoint wrote no %s marker", optLayoutKey)
	}

	resumeAll := func(tag, ck string) {
		t.Helper()
		m2 := newTinyModel(t)
		opt2 := NewSGD(m2, Config{Lr0: 0.01, Momentum: 0.937, WeightDecay: 0.0005})
		if err := Resume(&m2.Module, opt2, ck); err != nil {
			t.Fatalf("%s: %v", tag, err)
		}
		for name, p := range m2.Parameters() {
			stp, ok := opt2.State[p]
			if !ok || stp.MomentumBuffer == nil {
				t.Errorf("%s: %s no momentum after resume", tag, name)
				continue
			}
			if !slices.Equal(stp.MomentumBuffer.Data(), saved[name]) {
				t.Errorf("%s: %s momentum mismatch: %v want %v", tag, name, stp.MomentumBuffer.Data()[:2], saved[name][:2])
			}
		}
	}
	resumeAll("marked", writeCk("last.safetensors", entries))

	// transitional: strip the marker, expect the direct-load fallback
	unmarked := maps.Clone(entries)
	delete(unmarked, optLayoutKey)
	resumeAll("unmarked", writeCk("nomark.safetensors", unmarked))
}

// biasFirstIndex maps a tinyModel param name to its flat index under the
// bias-first dual-group layout (prefix order within each group).
func biasFirstIndex(name string) int {
	order := []string{"conv.bias", "fc.bias", "conv.weight", "fc.weight"}
	for i, n := range order {
		if n == name {
			return i
		}
	}
	return -1
}

// TestResumeIncompatible: momentum that fits neither the legacy flat layout
// nor the bias-first layout stays an explicit error — never a silent load.
func TestResumeIncompatible(t *testing.T) {
	entries, _ := legacyFlatEntries(t)
	entries["opt.0.momentum_buffer"], _ = gotorch.New([]float32{1, 2, 3, 4, 5}, 5) // fits no position
	ck := filepath.Join(t.TempDir(), "bad.safetensors")
	f, err := os.Create(ck)
	if err != nil {
		t.Fatal(err)
	}
	if err := gotorch.SaveST(f, entries); err != nil {
		t.Fatal(err)
	}
	f.Close()
	m := newTinyModel(t)
	opt := NewSGD(m, Config{Lr0: 0.01, Momentum: 0.937, WeightDecay: 0.0005})
	if err := Resume(&m.Module, opt, ck); err == nil {
		t.Error("incompatible momentum state resumed without error")
	} else {
		t.Logf("rejected as expected: %v", err)
	}
}
