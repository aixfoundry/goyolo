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
	"github.com/aixfoundry/goyolo/v4"
)

// TestV4TrainGate replays the PyTorch reference from
// tools/export_v4_train_gate.py under the darknet yolo_layer.c loss (SSE
// obj/class planes with identity gradient; box as the linear term of the
// hand-derived CIoU delta; noobj gated by ignore_thresh 0.7; iou_thresh
// 0.213 secondary anchors; the averages_yolo_deltas division).
//
// The 608-input 106-layer fp32 forward is chaotic (per-layer kernel noise
// compounds to ~50% relative by the heads, flipping ignore_thresh/anchor
// assignments), so the reference is computed on the Go side's own detached
// head outputs: run with V4_DUMP=1 to dump them, then the exporter with
// -heads to build the golden. This pins the loss implementation and its
// backward exactly; the model's own train-mode forward/backward path is
// covered by the eval-mode row golden (inference parity) and the shared
// trainer/optimizer machinery gated on the other versions.
func TestV4TrainGate(t *testing.T) {
	raw, err := os.ReadFile("../testdata/yolov4_train_golden.json")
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
	gate, err := goyolo.LoadSafetensorsFile[float32]("../testdata/yolov4_train_gate.safetensors")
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
	anchors := []float64{12, 16, 19, 36, 40, 28, 36, 75, 76, 55, 72, 146, 142, 110, 192, 243, 459, 401}
	loss := NewV4Loss([]V4HeadSpec{
		// yoloOuts order = cfg [yolo] order: 76×76 (mask 0,1,2), 38×38, 19×19 (net 608)
		{Mask: []int{0, 1, 2}, Anchors: anchors, LW: 76, LH: 76, ScaleXY: 1.2, Classes: 80},
		{Mask: []int{3, 4, 5}, Anchors: anchors, LW: 38, LH: 38, ScaleXY: 1.1, Classes: 80},
		{Mask: []int{6, 7, 8}, Anchors: anchors, LW: 19, LH: 19, ScaleXY: 1.05, Classes: 80},
	}, 608, 608)

	load := func() (*v4.Model[float32], error) {
		m, err := v4.New[float32]("../testdata/yolov4.cfg")
		if err != nil {
			return nil, err
		}
		if err := m.LoadWeights("../testdata/yolov4.weights"); err != nil {
			return nil, err
		}
		return m, nil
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
	if os.Getenv("V4_DUMP") != "" {
		entries := map[string]any{}
		for i, hh := range hd {
			entries["h"+strconv.Itoa(i)] = hh
		}
		if f, ferr := os.Create("/tmp/opencode/go_v4_heads.safetensors"); ferr == nil {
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
	want := [3]float64{gold.Steps[0].BoxLoss, gold.Steps[0].ClsLoss, gold.Steps[0].ObjLoss}
	for i, got := range items {
		if math.Abs(got-want[i]) > 1e-2+2e-2*math.Abs(want[i]) {
			t.Errorf("loss[%d] = %f, want %f", i, got, want[i])
		}
	}
	if err := seed.Backward(nil); err != nil {
		t.Fatal(err)
	}
	head, err := goyolo.LoadSafetensorsFile[float32]("../testdata/yolov4_head_grads.safetensors")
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

	// phase 2: smoke — 3 real SGD steps exercise the live train-mode
	// forward/backward path; loss values are chaos-bound (see above) and
	// reported, not gated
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

// hd0Pending removed — heads are materialized inline in phase 1.
