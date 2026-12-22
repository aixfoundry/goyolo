package train

import (
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
)

// TestEMA pins the ramp formula and the copy/restore round trip: after k
// updates of a constant source value v, the shadow must equal
// v·(1 − Π rampᵢ) (+ initial·Π rampᵢ); CopyTo swaps ema into the model,
// Restore brings the raw weights back and re-enables gradients.
func TestEMA(t *testing.T) {
	dir := t.TempDir()
	makeSyntheticDataset(t, dir, 1)
	ds, err := LoadYoloDataset(dir, 64)
	if err != nil {
		t.Fatal(err)
	}
	// a tiny leaf model: reuse the dataset images only for shape plausibility
	x, _, err := ds.Batch([]int{0}, BatchOptions{})
	if err != nil {
		t.Fatal(err)
	}
	_ = x

	m, err := NewEMAProbe()
	if err != nil {
		t.Fatal(err)
	}
	const decay = 0.9
	e := NewEMA(m, decay)

	// pin the ramped first update exactly: d₁ = decay·(1−e^(−1/2000)),
	// shadow = d₁·start + (1−d₁)·v — the ramp makes the shadow track the
	// model closely at the start of training (ultralytics ModelEMA)
	const v = float32(2.0)
	if err := m.SetAll(v); err != nil {
		t.Fatal(err)
	}
	e.Update()
	p := m.Param()
	d1 := decay * (1 - math.Exp(-1.0/2000.0))
	want := float32(d1)*float32(1.0) + float32(1-d1)*v
	got := e.shadow["w"].Data()[0]
	if math.Abs(float64(got-want)) > 1e-6 {
		t.Errorf("shadow after 1 update = %f, want %f (d₁ %g)", got, want, d1)
	}
	_ = p

	// CopyTo: model carries the ema value; Restore: raw value returns with
	// gradients re-enabled
	if err := e.CopyTo(m); err != nil {
		t.Fatal(err)
	}
	if g := m.Param().Data()[0]; math.Abs(float64(g-got)) > 1e-6 {
		t.Errorf("CopyTo left %f, want ema %f", g, got)
	}
	if gotorch.RequiresGradOf(m.Param()) {
		t.Error("CopyTo should disable grad on the raw params")
	}
	if err := e.Restore(m); err != nil {
		t.Fatal(err)
	}
	if g := m.Param().Data()[0]; math.Abs(float64(g-v)) > 1e-6 {
		t.Errorf("Restore left %f, want raw %f", g, v)
	}
	if !gotorch.RequiresGradOf(m.Param()) {
		t.Error("Restore should re-enable grad")
	}
}

// emaProbe is a one-parameter module for the EMA unit gate.
type emaProbe struct {
	nn.Module[float32]
	w *gotorch.Tensor[float32]
}

func NewEMAProbe() (*emaProbe, error) {
	w, err := gotorch.New([]float32{1, 1, 1, 1}, 4)
	if err != nil {
		return nil, err
	}
	if err := w.SetRequiresGrad(true); err != nil {
		return nil, err
	}
	m := &emaProbe{w: w}
	if err := m.RegisterParameter("w", w); err != nil {
		return nil, err
	}
	return m, nil
}

func (m *emaProbe) SetAll(v float32) error {
	src, err := gotorch.Full(v, 4)
	if err != nil {
		return err
	}
	return copyUnderNoGrad(m.w, src)
}

func (m *emaProbe) Param() *gotorch.Tensor[float32] { return m.w }
