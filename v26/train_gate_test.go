package v26

import (
	"testing"

	"github.com/aixfoundry/goyolo/train"
)

// TestTrainGate replays the PyTorch reference from tools/export_train_gate.py:
// the end-to-end head trains through E2ELoss (one2many topk 10 + one2one
// topk 7/topk2 1 on detached features, reg_max=1 L1 box loss); the gate
// loads the full-checkpoint state including the one2one branch.
func TestTrainGate(t *testing.T) {
	train.RunGateE2E(t, func() (train.GateDualModel, error) {
		return Load[float32]("n", 80, "../testdata/yolo26n_train_init.safetensors")
	}, train.GatePaths{Tag: "yolo26n", NC: 80, RegMax: 1, Strides: []int{8, 16, 32}})
}
