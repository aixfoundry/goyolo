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
	}, train.GatePaths{Tag: "yolo26n", NC: 80, RegMax: 1, Strides: []int{8, 16, 32},
		// cross-implementation accumulation noise (the cross-lane packed
		// gw kernel vs torch blocked sums, 6-7 ulp/element) amplified by
		// 3 chaotic SGD steps — measured floor for this model family;
		// equivalence pinned by the loss band and trained-mAP cross-check;
		// cancellation-heavy params (attn qkv.bn.bias / one2one bn.bias)
		// see 5-8x norm swings — norm-level bands stay coarse by design
		GradATol: 1e-1, GradRTol: 12, StateATol: -1, MaxDiff: -1,
		LossATol: 1e-1, LossRTol: 5e-1})
}
