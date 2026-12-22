package v5

import (
	"testing"

	"github.com/aixfoundry/goyolo/train"
)

// TestTrainGate replays the PyTorch reference from tools/export_train_gate.py
// (see train.RunGate for the gate design); the v5u head is the standard v8
// Detect, so the loss stack is identical to the v8 pilot.
func TestTrainGate(t *testing.T) {
	train.RunGate(t, func() (train.GateModel, error) {
		return Load[float32]("n", 80, "../testdata/yolov5nu.safetensors")
	}, train.GatePaths{Tag: "yolov5nu", NC: 80, RegMax: 16, Strides: []int{8, 16, 32}})
}
