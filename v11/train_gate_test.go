package v11

import (
	"testing"

	"github.com/aixfoundry/goyolo/train"
)

// TestTrainGate replays the PyTorch reference from tools/export_train_gate.py
// (see train.RunGate for the gate design); the v11 head shares the v8 loss.
func TestTrainGate(t *testing.T) {
	train.RunGate(t, func() (train.GateModel, error) {
		return Load[float32]("n", 80, "../testdata/yolo11n.safetensors")
	}, train.GatePaths{Tag: "yolo11n", NC: 80, RegMax: 16, Strides: []int{8, 16, 32}})
}
