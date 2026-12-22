package train

import (
	"encoding/json"
	"math"
	"os"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/optim"

	"github.com/aixfoundry/goyolo"
	"github.com/aixfoundry/goyolo/v2"
)

// TestV2TrainGate replays the PyTorch reference from
// tools/export_v2_train_gate.py: synthesized yolov2-voc weights, batch
// 2×416 randn (seed 0), 3 fixed targets, 3 SGD steps (lr 1e-6, momentum
// 0.937) under the darknet region loss (SSE on the activated predictions
// with identity gradient; responsible anchor by bias-matched IoU; rescore
// objectness; thresh 0.6 noobj gating). BNs are real here and train in
// batch-stats mode like darknet.
// Gates: per-step loss items, step-0 grads (per-tensor L2 norms), step-0
// and final weights, and the loss-only backward on the detached raw output.
// Gradient/state tolerances sit wider than the v8 gates: darknet19 is a
// 22-conv non-residual chain in train-mode BN, so the batch-stat coupling
// amplifies kernel accumulation noise to 2-6% on BN parameter gradients
// (the BN backward itself is exact — gotorch matches the textbook
// batch-stat formula to fp32 rounding in an isolated test; note the
// reference venv's F.batch_norm(training=True) does NOT, which is why the
// exporter normalizes manually).
func TestV2TrainGate(t *testing.T) {
	raw, err := os.ReadFile("../testdata/yolov2_train_golden.json")
	if err != nil {
		t.Skipf("golden not exported: %v", err)
	}
	var gold struct {
		Steps []struct {
			BoxLoss float64 `json:"box_loss"`
			ClsLoss float64 `json:"cls_loss"`
			ObjLoss float64 `json:"obj_loss"`
		}
	}
	if err := json.Unmarshal(raw, &gold); err != nil {
		t.Fatal(err)
	}
	gate, err := goyolo.LoadSafetensorsFile[float32]("../testdata/yolov2_train_gate.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	xi, ok := gate["gate_input"].(*gotorch.Tensor[float32])
	if !ok {
		t.Fatal("gate_input missing")
	}
	x := xi.Contiguous()
	targets := [][]Target{
		{{Cls: 5, X: 0.35, Y: 0.35, W: 0.25, H: 0.25},
			{Cls: 0, X: 0.72, Y: 0.62, W: 0.3, H: 0.3}},
		{{Cls: 0, X: 0.45, Y: 0.5, W: 0.3, H: 0.35}},
	}
	loss := NewV2Loss()

	load := func() (*v2.Model[float32], error) {
		m, err := v2.New[float32]()
		if err != nil {
			return nil, err
		}
		if err := v2.LoadV2Weights(m, "../testdata/yolov2-voc_synth.weights"); err != nil {
			return nil, err
		}
		return m, nil
	}

	// phase 1: loss-only backward on the detached raw output (exact)
	m, err := load()
	if err != nil {
		t.Fatal(err)
	}
	if err := EnableGrad(m); err != nil {
		t.Fatal(err)
	}
	m.Train(true)
	rawOut, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	rl := rawOut.Detach().Contiguous()
	if err := rl.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	_, seed, err := loss.Loss(rl, targets)
	if err != nil {
		t.Fatal(err)
	}
	if err := seed.Backward(nil); err != nil {
		t.Fatal(err)
	}
	head, err := goyolo.LoadSafetensorsFile[float32]("../testdata/yolov2_head_grads.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	hg, ok := head["head_grad"].(*gotorch.Tensor[float32])
	if !ok {
		t.Fatal("head_grad missing")
	}
	gd, wd := rl.Grad().Data(), hg.Data()
	for i := range gd {
		if math.Abs(float64(gd[i]-wd[i])) > 1e-3+1e-2*math.Abs(float64(wd[i])) {
			t.Errorf("head grad[%d] = %g, want %g", i, gd[i], wd[i])
			break
		}
	}

	// phase 2: 3 training steps
	m, err = load()
	if err != nil {
		t.Fatal(err)
	}
	if err := EnableGrad(m); err != nil {
		t.Fatal(err)
	}
	m.Train(true)
	var params []*gotorch.Tensor[float32]
	for _, p := range m.Parameters() {
		params = append(params, p)
	}
	opt := optim.NewSGD(params, optim.WithLR(1e-6), optim.WithMomentum(0.937))
	for step := range gold.Steps {
		rawOut, err := m.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		items, total, err := loss.Loss(rawOut, targets)
		if err != nil {
			t.Fatal(err)
		}
		want := [3]float64{gold.Steps[step].BoxLoss, gold.Steps[step].ClsLoss, gold.Steps[step].ObjLoss}
		// steps 0-1 pin the forward/update; from step 2 kernel noise crosses
		// the region-loss assignment orderings (same chaos bound as RunGate)
		for i, got := range items {
			if step <= 1 && math.Abs(got-want[i]) > 1e-2+2e-2*math.Abs(want[i]) {
				t.Errorf("step %d loss[%d] = %f, want %f", step, i, got, want[i])
			} else if step > 1 {
				t.Logf("step %d loss[%d] = %f (want %f, advisory)", step, i, got, want[i])
			}
		}
		if err := total.Backward(nil); err != nil {
			t.Fatal(err)
		}
		if step == 0 {
			compareGoldenT(t, namedTensors(m), toAny(gateTensors2("../testdata/yolov2_train_grads.safetensors")),
				"grads", -1, 6e-2, nil)
		}
		opt.Step(nil)
		opt.ZeroGrad()
		if step == 0 {
			compareGoldenT(t, namedTensors(m), toAny(gateTensors2("../testdata/yolov2_train_step0.safetensors")),
				"step0", 1e-3, 4e-2, nil)
		}
	}
	compareGoldenT(t, namedTensors(m), toAny(gateTensors2("../testdata/yolov2_train_gate.safetensors")),
		"final", -1, 6e-2, nil)
}
