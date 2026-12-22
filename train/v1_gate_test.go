package train

import (
	"encoding/json"
	"math"
	"os"
	"strings"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/optim"

	"github.com/aixfoundry/goyolo"
	"github.com/aixfoundry/goyolo/v1"
)

// TestV1TrainGate replays the PyTorch reference from
// tools/export_v1_train_gate.py: released yolov1.weights, batch 2×448 randn
// (seed 0), 3 fixed targets, 3 SGD steps (lr 1e-6, momentum 0.937) under
// the darknet detection loss (SSE planes; responsible box by IoU-best;
// sqrt w/h). v1's "BatchNorms" hold darknet conv biases, so they train
// frozen (eval mode — the darknet model has no batch statistics).
// Gates: per-step loss items, step-0 grads (per-tensor L2 norms), step-0
// and final weights (large fused-kernel noise; see the v9 notes), and the
// loss-only backward on the detached raw output (exact).
func TestV1TrainGate(t *testing.T) {
	raw, err := os.ReadFile("../testdata/yolov1_train_golden.json")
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
	gate, err := goyolo.LoadSafetensorsFile[float32]("../testdata/yolov1_train_gate.safetensors")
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
	loss := NewV1Loss(3)

	load := func() (*v1.Model[float32], error) {
		m, err := v1.New[float32](3)
		if err != nil {
			return nil, err
		}
		if err := v1.LoadV1Weights(m, "../testdata/yolov1.weights"); err != nil {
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
	m.Train(false) // frozen BNs (they hold conv biases, no batch stats)
	rawOut, err := m.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	vf, err := rawOut.Detach().View(-1)
	if err != nil {
		t.Fatal(err)
	}
	rl := vf.Contiguous()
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
	head, err := goyolo.LoadSafetensorsFile[float32]("../testdata/yolov1_head_grads.safetensors")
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
	m.Train(false)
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
		for i, got := range items {
			if math.Abs(got-want[i]) > 1e-2+2e-2*math.Abs(want[i]) {
				t.Errorf("step %d loss[%d] = %f, want %f", step, i, got, want[i])
			}
		}
		if err := total.Backward(nil); err != nil {
			t.Fatal(err)
		}
		if step == 0 {
			compareGoldenT(t, namedTensors(m), toAny(gateTensors2("../testdata/yolov1_train_grads.safetensors")),
				"grads", -1, 2e-2, nil)
		}
		opt.Step(nil)
		opt.ZeroGrad()
		if step == 0 {
			compareGoldenT(t, namedTensors(m), toAny(gateTensors2("../testdata/yolov1_train_step0.safetensors")),
				"step0", 1e-3, 1e-2, nil)
		}
	}
	compareGoldenT(t, namedTensors(m), gate, "final", -1, 2e-2, nil)
	_ = strings.TrimSpace
}

func gateTensors2(path string) map[string]*gotorch.Tensor[float32] {
	st, err := goyolo.LoadSafetensorsFile[float32](path)
	if err != nil {
		panic(err)
	}
	out := map[string]*gotorch.Tensor[float32]{}
	for k, v := range st {
		if tv, ok := v.(*gotorch.Tensor[float32]); ok {
			out[k] = tv
		}
	}
	return out
}

func toAny(m map[string]*gotorch.Tensor[float32]) map[string]any {
	out := make(map[string]any, len(m))
	for k, v := range m {
		out[k] = v
	}
	return out
}
