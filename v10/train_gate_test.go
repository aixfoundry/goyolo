package v10

import (
	"testing"

	"github.com/aixfoundry/goyolo/train"
)

// TestTrainGate replays the PyTorch reference from tools/export_train_gate.py:
// the end-to-end head trains through E2ELoss (one2many topk 10 ×0.8 +
// one2one topk 7/topk2 1 ×0.2 on detached features, reg_max=16 DFL box loss);
// the safetensors carries the one2one branch weights.
func TestTrainGate(t *testing.T) {
	train.RunGateE2E(t, func() (train.GateDualModel, error) {
		return Load[float32]("n", 80, "../testdata/yolov10n.safetensors")
	}, train.GatePaths{Tag: "yolov10n", NC: 80, RegMax: 16, Strides: []int{8, 16, 32}})
}
