package train

import (
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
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
	for name, p := range map[string]*gotorch.Tensor[float32]{
		"conv.weight": wp, "conv.bias": bp, "fc.weight": fw, "fc.bias": fb,
	} {
		if err := m.RegisterParameter(name, p); err != nil {
			t.Fatal(err)
		}
	}
	return m
}

// TestNewSGDGroups pins the official build_optimizer split: bias group (any
// param named "*bias*") at weight decay 0 with nesterov on, the rest at
// decay=hyp.weight_decay, momentum 0.937 (torch engine/trainer.py
// build_optimizer SGD branch: optim_args nesterov=True, bias no
// weight_decay key → torch default 0).
func TestNewSGDGroups(t *testing.T) {
	m := newTinyModel(t)
	opt := NewSGD(m, Config{Lr0: 0.01, Momentum: 0.937, WeightDecay: 0.0005})
	groups := opt.Groups()
	if len(groups) != 2 {
		t.Fatalf("%d groups, want 2", len(groups))
	}
	if len(groups[0].Params) != 2 || len(groups[1].Params) != 2 {
		t.Fatalf("group sizes %d/%d, want 2/2 (bias first)", len(groups[0].Params), len(groups[1].Params))
	}
	for i, g := range groups {
		if g.LR != 0.01 || g.Momentum != 0.937 || !g.Nesterov {
			t.Errorf("g%d lr %v momentum %v nesterov %v, want 0.01/0.937/true", i, g.LR, g.Momentum, g.Nesterov)
		}
	}
	if groups[0].WeightDecay != 0 {
		t.Errorf("bias group weight_decay %v, want 0", groups[0].WeightDecay)
	}
	if groups[1].WeightDecay != 0.0005 {
		t.Errorf("weight group weight_decay %v, want 0.0005", groups[1].WeightDecay)
	}
}
