package v13

import (
	"testing"

	"github.com/aixfoundry/goyolo"
	"github.com/aixfoundry/goyolo/train"
)

// TestTrainGate replays the PyTorch reference from tools/export_train_gate.py
// (run with ULTRALYTICS_FORK pointing at the iMoonLab/yolov13 checkout — the
// checkpoint pickles classes from that fork). The HyperACE/A2C2f13 blocks
// share the v8 loss stack; the fork's 8.3 assigner lacks the 8.4 small-box
// stride_val widening, which is a no-op for the gate targets (all sides
// ≥16 px).
func TestTrainGate(t *testing.T) {
	train.RunGate(t, func() (train.GateModel, error) {
		m, err := New[float32]("n", 80)
		if err != nil {
			return nil, err
		}
		st, err := goyolo.LoadSafetensorsFile[float32]("../testdata/yolov13n.safetensors")
		if err != nil {
			return nil, err
		}
		if err := m.LoadWeights(st); err != nil {
			return nil, err
		}
		return m, nil
	}, train.GatePaths{Tag: "yolov13n", NC: 80, RegMax: 16, Strides: []int{8, 16, 32}})
}
