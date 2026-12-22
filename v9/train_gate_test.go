package v9

import (
	"testing"

	"github.com/aixfoundry/goyolo"
	"github.com/aixfoundry/goyolo/train"
)

// TestTrainGate replays the PyTorch reference from tools/export_train_gate.py
// (see train.RunGate for the gate design); the v9t head is the standard v8
// Detect, so the loss stack is identical to the v8 pilot. v9 has no scale
// constructor — build with New and load the exported state by hand.
func TestTrainGate(t *testing.T) {
	train.RunGate(t, func() (train.GateModel, error) {
		m, err := New[float32](80)
		if err != nil {
			return nil, err
		}
		st, err := goyolo.LoadSafetensorsFile[float32]("../testdata/yolov9t.safetensors")
		if err != nil {
			return nil, err
		}
		if err := m.LoadWeights(st); err != nil {
			return nil, err
		}
		return m, nil
	}, train.GatePaths{Tag: "yolov9t", NC: 80, RegMax: 16, Strides: []int{8, 16, 32},
		// the rep-fused big-K convs carry a larger cross-implementation
		// accumulation-noise floor (torch oneDNN blocked summation vs the
		// plain Go kernel): step-0 grads to 7.7% relative on |grad|~17
		// elements, frozen into ~0.023 post-step-0 weight deviation —
		// forward verified layer-exact (≤7e-4) by TestLayerBisect
		StateATol: 3e-2, MaxDiff: 2e-2, LossRTol: 3e-2})
}
