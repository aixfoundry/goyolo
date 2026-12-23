package train

import (
	"encoding/json"
	"math"
	"os"
	"strconv"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/optim"

	"github.com/aixfoundry/goyolo"
	"github.com/aixfoundry/goyolo/v7"
)

// TestV7TrainGate replays the PyTorch reference from
// tools/export_v7_train_gate.py under the YOLOv7 ComputeLoss (utils/loss.py
// :422): build_targets (wh-ratio < 4, 5-offset scheme), lbox mean(1−CIoU),
// tobj detached-IoU BCE × balance [4, 1, 0.4], one-hot class BCE, hyp
// (box .05, cls .3, obj .7).
//
// As for v4, the 640-input ELAN fp32 forward is chaotic, so the reference
// is computed on the Go side's own detached head outputs (V7_DUMP=1 →
// exporter -heads) and the loss values plus the loss-only backward are
// compared exactly; the model's train-mode forward is covered by the eval
// row golden and the shared trainer machinery.
func TestV7TrainGate(t *testing.T) {
	// bootstrap order: the dump (V7_DUMP=1) must run before the golden
	// check — the exporter has no forward of its own and reads the dump
	dump := os.Getenv("V7_DUMP") != ""
	gate, gerr := goyolo.LoadSafetensorsFile[float32]("../testdata/yolov7_train_gate.safetensors")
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
			ObjLoss float64 `json:"obj_loss"`
			ClsLoss float64 `json:"cls_loss"`
		}
	}
	if raw, err := os.ReadFile("../testdata/yolov7_train_golden.json"); err != nil {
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
	anchors := [][][]float64{
		{{1.5, 2.0}, {2.375, 4.5}, {5.0, 3.5}},
		{{2.25, 4.6875}, {4.75, 3.4375}, {4.5, 9.125}},
		{{4.4375, 3.4375}, {6.0, 7.59375}, {14.34375, 12.53125}},
	}
	loss := NewV7Loss(anchors, 80, 640, 640)

	load := func() (*v7.Model[float32], error) {
		return v7.Load[float32]("../testdata/yolov7.safetensors")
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
	heads, err := m.ForwardTrain(x)
	if err != nil {
		t.Fatal(err)
	}
	hd := make([]*gotorch.Tensor[float32], len(heads))
	for i, h := range heads {
		hd[i] = h.Contiguous()
	}
	if dump {
		entries := map[string]any{}
		for i, hh := range hd {
			entries["h"+strconv.Itoa(i)] = hh
		}
		if f, ferr := os.Create("/tmp/opencode/go_v7_heads.safetensors"); ferr == nil {
			if serr := gotorch.SaveST(f, entries); serr != nil {
				t.Log(serr)
			}
			f.Close()
		}
	}
	for i := range hd {
		hd[i] = hd[i].Detach().Contiguous()
		if err := hd[i].SetRequiresGrad(true); err != nil {
			t.Fatal(err)
		}
	}
	items, seed, err := loss.Loss(hd, targets)
	if err != nil {
		t.Fatal(err)
	}
	want := [3]float64{gold.Steps[0].BoxLoss, gold.Steps[0].ObjLoss, gold.Steps[0].ClsLoss}
	for i, got := range items {
		if math.Abs(got-want[i]) > 1e-2+2e-2*math.Abs(want[i]) {
			t.Errorf("loss[%d] = %f, want %f", i, got, want[i])
		}
	}
	if err := seed.Backward(nil); err != nil {
		t.Fatal(err)
	}
	head, err := goyolo.LoadSafetensorsFile[float32]("../testdata/yolov7_head_grads.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	for hi, g := range hd {
		wantG, ok := head["head_grad"+strconv.Itoa(hi)].(*gotorch.Tensor[float32])
		if !ok {
			t.Fatalf("head_grad%d missing", hi)
		}
		gd, wd := g.Grad().Data(), wantG.Data()
		for i := range gd {
			if math.Abs(float64(gd[i]-wd[i])) > 1e-3+1e-2*math.Abs(float64(wd[i])) {
				t.Errorf("head%d grad[%d] = %g, want %g", hi, i, gd[i], wd[i])
				break
			}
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
		heads, err := m.ForwardTrain(x)
		if err != nil {
			t.Fatal(err)
		}
		items, total, err := loss.Loss(heads, targets)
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
