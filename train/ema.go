package train

import (
	"math"

	"github.com/aixfoundry/gotorch"
)

// EMA is the ultralytics ModelEMA: exponential moving average of the model
// parameters with a warmup ramp — decay(x) = Decay·(1 − e^(−x/2000)), so the
// average starts fast and settles at Decay. The shadow lives on detached
// fp32 copies; CopyTo swaps the averages into the model (evaluation and
// export use the EMA weights).
type EMA struct {
	Decay   float64
	updates int
	shadow  map[string]*gotorch.Tensor[float32]
	raw     map[string]*gotorch.Tensor[float32] // snapshot taken by CopyTo
	names   []string
	tensors []*gotorch.Tensor[float32]
}

// NewEMA initializes the shadow from the model's current parameters.
func NewEMA(m Trainable, decay float64) *EMA {
	e := &EMA{Decay: decay, shadow: map[string]*gotorch.Tensor[float32]{},
		raw: map[string]*gotorch.Tensor[float32]{}}
	for name, p := range m.Parameters() {
		data := p.Detach().Data()
		cp, err := gotorch.TensorFrom(append([]float32(nil), data...), p.Shape())
		if err != nil {
			panic(err) // shape came from a live tensor; unreachable
		}
		e.shadow[name] = cp
		e.names = append(e.names, name)
		e.tensors = append(e.tensors, p)
	}
	return e
}

// Update folds the current parameters into the shadow with the ramped decay
// (called once per optimizer step, like ultralytics ema.update).
func (e *EMA) Update() {
	e.updates++
	d := e.Decay * (1 - math.Exp(-float64(e.updates)/2000))
	a := float32(1 - d)
	for i, name := range e.names {
		ema := e.shadow[name]
		ed, pd := ema.Data(), e.tensors[i].Detach().Data()
		for j := range ed {
			ed[j] = float32(d)*ed[j] + a*pd[j]
		}
	}
}

// CopyTo writes the shadow averages into the live model parameters,
// snapshotting the raw weights first so Restore can undo it (ultralytics
// swaps the ema attribute; the values move the same way).
func (e *EMA) CopyTo(m Trainable) error {
	for name, p := range m.Parameters() {
		ema, ok := e.shadow[name]
		if !ok {
			continue
		}
		cp, err := gotorch.TensorFrom(append([]float32(nil), p.Data()...), p.Shape())
		if err != nil {
			return err
		}
		e.raw[name] = cp
		if err := p.SetRequiresGrad(false); err != nil {
			return err
		}
		if err := copyUnderNoGrad(p, ema); err != nil {
			return err
		}
	}
	return nil
}

// Restore writes the pre-EMA parameters back (undoing CopyTo so training
// can continue from the raw weights) and re-enables their gradients.
func (e *EMA) Restore(m Trainable) error {
	for name, p := range m.Parameters() {
		raw, ok := e.raw[name]
		if !ok {
			continue
		}
		if err := copyUnderNoGrad(p, raw); err != nil {
			return err
		}
		if err := p.SetRequiresGrad(true); err != nil {
			return err
		}
	}
	return nil
}

// copyUnderNoGrad writes src into a (possibly requires-grad) leaf without
// the in-place guard — same shape, no graph, no grad bookkeeping
// (gotorch.CopyFrom is the _copy_from internal). Deliberately NOT
// gotorch.NoGrad+CopyInplace: gradMode is a package-global,
// single-goroutine flag, and toggling it would sever graphs built
// concurrently by parallel gates or trainer goroutines.
func copyUnderNoGrad(dst, src *gotorch.Tensor[float32]) error {
	_, err := gotorch.CopyFrom(dst, src)
	return err
}
