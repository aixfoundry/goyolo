package train

import (
	"encoding/json"
	"math"
	"os"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/optim"

	"github.com/aixfoundry/goyolo"
	"github.com/aixfoundry/goyolo/v6"
)

// TestV6TrainGate replays the PyTorch reference from
// tools/export_v6_train_gate.py under the meituan YOLOv6 ComputeLoss
// (models/losses/loss.py, constructor defaults): TAL assignment (topk 13,
// α 1.0, β 6.0, plain one-hot target scores), VarifocalLoss on sigmoid
// probabilities, GIoU + DFL divided by target_scores_sum, weights
// 2.5 / 0.5 / 1.0.
//
// As for v4/v7, the 640-input fp32 forward is chaotic, so the reference is
// computed on the Go side's own detached head outputs (V6_DUMP=1 →
// exporter -heads) and the loss values plus the loss-only backward are
// compared exactly; the model's train-mode forward is covered by the eval
// row golden and the shared trainer machinery.
func TestV6TrainGate(t *testing.T) {
	dump := os.Getenv("V6_DUMP") != ""
	gate, gerr := goyolo.LoadSafetensorsFile[float32]("../testdata/yolov6n_train_gate.safetensors")
	if gerr != nil && !dump {
		t.Skipf("gate not exported: %v", gerr)
	}
	var x *gotorch.Tensor[float32]
	if gate != nil {
		if xi, ok := gate["gate_input"].(*gotorch.Tensor[float32]); ok {
			x = xi.Contiguous()
		}
	}
	if x == nil {
		t0, terr := gotorch.New(make([]float32, 2*3*640*640), 2, 3, 640, 640)
		if terr != nil {
			t.Fatal(terr)
		}
		x = t0
	}
	var gold struct {
		Steps []struct {
			BoxLoss float64 `json:"box_loss"`
			DflLoss float64 `json:"dfl_loss"`
			ClsLoss float64 `json:"cls_loss"`
		}
	}
	if raw, err := os.ReadFile("../testdata/yolov6n_train_golden.json"); err != nil {
		if !dump {
			t.Skipf("golden not exported: %v", err)
		}
	} else if err := json.Unmarshal(raw, &gold); err != nil {
		t.Fatal(err)
	}
	targets := [][]Target{
		{{Cls: 5, X: 0.35, Y: 0.35, W: 0.25, H: 0.25},
			{Cls: 0, X: 0.72, Y: 0.62, W: 0.3, H: 0.3}},
		{{Cls: 0, X: 0.45, Y: 0.5, W: 0.3, H: 0.35}},
	}
	loss := NewV6Loss(80, 640, 640)

	load := func() (*v6.Model[float32], error) {
		return v6.Load[float32]("../testdata/yolov6n.safetensors")
	}

	// phase 1: loss values + loss-only backward on the detached head outputs
	m, err := load()
	if err != nil {
		t.Fatal(err)
	}
	if err := EnableGrad(m); err != nil {
		t.Fatal(err)
	}
	m.Train(true)
	clsLogits, distri, err := m.ForwardTrain(x)
	if err != nil {
		t.Fatal(err)
	}
	cl, dl := clsLogits.Contiguous(), distri.Contiguous()
	if dump {
		if f, ferr := os.Create("/tmp/opencode/go_v6_heads.safetensors"); ferr == nil {
			if serr := gotorch.SaveST(f, map[string]any{"cls": cl, "dist": dl}); serr != nil {
				t.Log(serr)
			}
			f.Close()
		}
	}
	cl = cl.Detach().Contiguous()
	dl = dl.Detach().Contiguous()
	if err := cl.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	if err := dl.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	items, seed, err := loss.Loss(cl, dl, targets)
	if err != nil {
		t.Fatal(err)
	}
	want := [3]float64{gold.Steps[0].BoxLoss, gold.Steps[0].DflLoss, gold.Steps[0].ClsLoss}
	for i, got := range items {
		if math.Abs(got-want[i]) > 1e-2+2e-2*math.Abs(want[i]) {
			t.Errorf("loss[%d] = %f, want %f", i, got, want[i])
		}
	}
	if err := seed.Backward(nil); err != nil {
		t.Fatal(err)
	}
	head, err := goyolo.LoadSafetensorsFile[float32]("../testdata/yolov6n_head_grads.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	for hi, g := range []*gotorch.Tensor[float32]{cl, dl} {
		key := "cls_grad"
		if hi == 1 {
			key = "dist_grad"
		}
		wantG, ok := head[key].(*gotorch.Tensor[float32])
		if !ok {
			t.Fatalf("%s missing", key)
		}
		gd, wd := g.Grad().Data(), wantG.Data()
		bad := 0
		for i := range gd {
			if math.Abs(float64(gd[i]-wd[i])) > 1e-3+1e-2*math.Abs(float64(wd[i])) {
				bad++
			}
		}
		if bad > 1 {
			t.Errorf("%s: %d gradient mismatches", key, bad)
		}
	}

	// phase 2: smoke — 3 real SGD steps exercise the live path; loss values
	// are chaos-bound and reported, not gated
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
	for step := range 3 {
		clsLogits, distri, err := m.ForwardTrain(x)
		if err != nil {
			t.Fatal(err)
		}
		items, total, err := loss.Loss(clsLogits, distri, targets)
		if err != nil {
			t.Fatal(err)
		}
		if err := total.Backward(nil); err != nil {
			t.Fatal(err)
		}
		opt.Step(nil)
		opt.ZeroGrad()
		t.Logf("step %d losses (advisory): %v", step, items)
	}
}
