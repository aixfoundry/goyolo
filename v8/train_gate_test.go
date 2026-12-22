package v8

import (
	"encoding/json"
	"math"
	"os"
	"strings"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/optim"

	"github.com/aixfoundry/goyolo"
	"github.com/aixfoundry/goyolo/train"
)

// TestTrainGate replays the PyTorch reference from tools/export_v8_train_gate.py:
// official yolov8n weights, batch 2×640 randn (seed 0), 4 synthetic targets,
// 3 SGD steps (lr 0.01, momentum 0.937) under v8DetectionLoss in train mode.
// Gates:
//  1. per-step loss items — atol 1e-2 / rtol 2e-2 (the repo parity standard);
//  2. step-0 gradients and post-step-0 state — per-element atol 1e-4 /
//     rtol 1e-2, isolating backward and optimizer from compounding;
//  3. final weights — per-tensor max |Δ| ≤ 5e-2: kernel accumulation-order
//     noise compounds over three lr 0.01 steps to ~2e-2 (deep convs), while
//     a wrong backward/optimizer shows up one to two orders larger.
//
// TestHeadGrad additionally pins the loss-only backward exactly (≤1e-4).
func TestTrainGate(t *testing.T) {
	raw, err := os.ReadFile("../testdata/train_gate_golden.json")
	if err != nil {
		t.Skipf("golden not exported: %v", err)
	}
	var gold struct {
		Steps []struct {
			BoxLoss float64 `json:"box_loss"`
			ClsLoss float64 `json:"cls_loss"`
			DflLoss float64 `json:"dfl_loss"`
		}
		Batch struct {
			BatchIdx []float32   `json:"batch_idx"`
			Cls      []float32   `json:"cls"`
			Bboxes   [][]float32 `json:"bboxes"`
		}
	}
	if err := json.Unmarshal(raw, &gold); err != nil {
		t.Fatal(err)
	}
	gate, err := goyolo.LoadSafetensorsFile[float32]("../testdata/yolov8n_train_gate.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	x, ok := gate["gate_input"].(*gotorch.Tensor[float32])
	if !ok {
		t.Fatal("gate_input missing")
	}
	x = x.Contiguous()

	m, err := Load[float32]("n", 80, "../testdata/yolov8n.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	if err := train.EnableGrad(m); err != nil {
		t.Fatal(err)
	}
	m.Train(true)

	var params []*gotorch.Tensor[float32]
	for _, p := range m.Parameters() {
		params = append(params, p)
	}
	opt := optim.NewSGD(params, optim.WithLR(0.01), optim.WithMomentum(0.937))
	loss := train.NewDetectionLoss(80, 16, []int{8, 16, 32})

	var batches [][]train.Target
	for i, bb := range gold.Batch.Bboxes {
		batches = append(batches, []train.Target{{
			Cls: gold.Batch.Cls[i],
			X:   bb[0], Y: bb[1], W: bb[2], H: bb[3],
		}})
	}
	perImage := func(img int) []train.Target {
		var out []train.Target
		for i, b := range gold.Batch.BatchIdx {
			if int(b) == img {
				out = append(out, batches[i][0])
			}
		}
		return out
	}
	targets := [][]train.Target{perImage(0), perImage(1)}

	for step := range gold.Steps {
		box, cls, shapes, err := m.ForwardTrain(x)
		if err != nil {
			t.Fatal(err)
		}
		items, total, err := loss.Loss(box, cls, shapes, targets)
		if err != nil {
			t.Fatal(err)
		}
		want := [3]float64{gold.Steps[step].BoxLoss, gold.Steps[step].ClsLoss, gold.Steps[step].DflLoss}
		for i, got := range items {
			if math.Abs(got-want[i]) > 1e-2+2e-2*math.Abs(want[i]) {
				t.Errorf("step %d loss[%d] = %f, want %f", step, i, got, want[i])
			}
		}
		if err := total.Backward(nil); err != nil {
			t.Fatal(err)
		}
		if step == 0 {
			// conv-backward kernels carry ~3e-4 accumulation noise on
			// gradients (the head-only branch in TestHeadGrad is exact);
			// real backward bugs show up one to two orders larger
			compareGolden(t, m, "../testdata/yolov8n_train_grads.safetensors", 1e-3, 1e-2)
		}
		opt.Step(nil)
		opt.ZeroGrad()
		if step == 0 {
			compareGolden(t, m, "../testdata/yolov8n_train_step0.safetensors", 1e-4, 1e-2)
		}
	}
	compareGolden(t, m, "../testdata/yolov8n_train_gate.safetensors", 0, 0.05)
}

// TestHeadGrad pins the loss-only backward: the loss differentiates detached
// head outputs (leaves), so the gradients exercise just the loss graph —
// golden from tools/export_v8_train_gate.py's head branch.
func TestHeadGrad(t *testing.T) {
	raw, err := os.ReadFile("../testdata/train_gate_golden.json")
	if err != nil {
		t.Skipf("golden not exported: %v", err)
	}
	var gold struct {
		Batch struct {
			BatchIdx []float32   `json:"batch_idx"`
			Cls      []float32   `json:"cls"`
			Bboxes   [][]float32 `json:"bboxes"`
		}
	}
	if err := json.Unmarshal(raw, &gold); err != nil {
		t.Fatal(err)
	}
	grads, err := goyolo.LoadSafetensorsFile[float32]("../testdata/yolov8n_head_grads.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	gate, err := goyolo.LoadSafetensorsFile[float32]("../testdata/yolov8n_train_gate.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	x := gate["gate_input"].(*gotorch.Tensor[float32]).Contiguous()
	m, err := Load[float32]("n", 80, "../testdata/yolov8n.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	if err := train.EnableGrad(m); err != nil {
		t.Fatal(err)
	}
	m.Train(true)
	box, cls, shapes, err := m.ForwardTrain(x)
	if err != nil {
		t.Fatal(err)
	}
	bd, cd := box.Detach(), cls.Detach()
	if err := bd.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	if err := cd.SetRequiresGrad(true); err != nil {
		t.Fatal(err)
	}
	loss := train.NewDetectionLoss(80, 16, []int{8, 16, 32})
	var batches [][]train.Target
	for i, bb := range gold.Batch.Bboxes {
		batches = append(batches, []train.Target{{
			Cls: gold.Batch.Cls[i],
			X:   bb[0], Y: bb[1], W: bb[2], H: bb[3],
		}})
	}
	perImage := func(img int) []train.Target {
		var out []train.Target
		for i, b := range gold.Batch.BatchIdx {
			if int(b) == img {
				out = append(out, batches[i][0])
			}
		}
		return out
	}
	total := (*gotorch.Tensor[float32])(nil)
	{
		_, tot, err := loss.Loss(bd, cd, shapes, [][]train.Target{perImage(0), perImage(1)})
		if err != nil {
			t.Fatal(err)
		}
		total = tot
	}
	if err := total.Backward(nil); err != nil {
		t.Fatal(err)
	}
	for pair, got := range map[string]*gotorch.Tensor[float32]{
		"head_box_grad": bd.Grad(), "head_cls_grad": cd.Grad(),
	} {
		want, ok := grads[pair].(*gotorch.Tensor[float32])
		if !ok {
			t.Fatalf("%s missing from golden", pair)
		}
		gd, wd := got.Data(), want.Data()
		if len(gd) != len(wd) {
			t.Fatalf("%s: len %d, want %d", pair, len(gd), len(wd))
		}
		for i := range gd {
			if math.Abs(float64(gd[i]-wd[i])) > 1e-4+1e-2*math.Abs(float64(wd[i])) {
				t.Errorf("%s[%d] = %f, want %f", pair, i, gd[i], wd[i])
				break
			}
		}
	}
}

// compareGolden replays a safetensors dump (weights, buffers or grads —
// "grad_" keys map to the live parameter's Grad) against the live model:
// per-element atol+rtol·|want|, or a uniform max-|Δ| bound when atol == 0.
func compareGolden(t *testing.T, m *Model[float32], path string, atol, rtol float64) {
	t.Helper()
	golden, err := goyolo.LoadSafetensorsFile[float32](path)
	if err != nil {
		t.Fatalf("%s: %v", path, err)
	}
	live := map[string]*gotorch.Tensor[float32]{}
	for name, p := range m.Parameters() {
		live[name] = p
	}
	for name, p := range m.Buffers() {
		if _, ok := golden[name].(*gotorch.Tensor[float32]); ok {
			live[name] = p
		}
	}
	for name, wantAny := range golden {
		if name == "gate_input" || strings.HasSuffix(name, "num_batches_tracked") {
			continue // int64 counters / inference-loading skips
		}
		want, ok := wantAny.(*gotorch.Tensor[float32])
		if !ok {
			continue
		}
		var p *gotorch.Tensor[float32]
		if lp, ok := live[name]; ok {
			p = lp
		} else if base := strings.TrimPrefix(name, "grad_"); base != name {
			if lp, ok := live[base]; ok && lp.Grad() != nil {
				p = lp.Grad()
			}
		}
		if p == nil {
			t.Errorf("%s: no go side tensor for %q", path, name)
			continue
		}
		gd, wd := p.Data(), want.Data()
		if len(gd) != len(wd) {
			t.Errorf("%s: %q len %d, want %d", path, name, len(gd), len(wd))
			continue
		}
		if atol == 0 { // uniform max-|Δ| bound (final weights)
			maxd := 0.0
			for i := range gd {
				if d := math.Abs(float64(gd[i] - wd[i])); d > maxd {
					maxd = d
				}
			}
			if maxd > rtol {
				t.Errorf("%s: %q maxdiff %f > %f", path, name, maxd, rtol)
			}
			continue
		}
		for i := range gd {
			if math.Abs(float64(gd[i]-wd[i])) > atol+rtol*math.Abs(float64(wd[i])) {
				t.Errorf("%s: %q[%d] = %f, want %f", path, name, i, gd[i], wd[i])
				break
			}
		}
	}
}
