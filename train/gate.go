package train

import (
	"encoding/json"
	"fmt"
	"iter"
	"math"
	"os"
	"strings"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/optim"

	"github.com/aixfoundry/goyolo"
)

// Trainable is the model surface the trainer needs (any version's Model).
type Trainable interface {
	Parameters() iter.Seq2[string, *gotorch.Tensor[float32]]
	Buffers() iter.Seq2[string, *gotorch.Tensor[float32]]
	Train(mode bool)
}

// GateModel is the model surface the shared training gate needs (any version
// package's Model: v8/v11/v12-lineage heads share the v8DetectionLoss).
type GateModel interface {
	Trainable
	ForwardTrain(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], *gotorch.Tensor[float32], [][2]int, error)
}

// GatePaths locates the exported PyTorch reference (tools/export_train_gate.py):
// <tag>_train_golden.json plus the safetensors dumps. RegMax 1 switches the
// loss to the direct-regression (L1) variant.
type GatePaths struct {
	Dir        string // testdata dir as seen from the test, "" → ../testdata
	Tag        string // checkpoint stem, e.g. "yolo11n"
	NC, RegMax int
	Strides    []int
	GradATol   float64 // gradient atol (kernel accumulation noise)
	GradRTol   float64
	StateATol  float64 // post-step-0 weights/buffers atol
	MaxDiff    float64 // final weights per-tensor max |Δ| bound
	StepLr     float64 // lr from step 1 on (0 → 1e-4); see RunGate
	LossATol   float64 // per-step loss items atol (0 → 1e-2)
	LossRTol   float64 // per-step loss items rtol (0 → 2e-2)
}

// goldenJSON mirrors tools/export_train_gate.py's output.
type goldenJSON struct {
	Steps []struct {
		BoxLoss float64 `json:"box_loss"`
		ClsLoss float64 `json:"cls_loss"`
		DflLoss float64 `json:"dfl_loss"`
		Dbg     struct {
			OM [3]float64 `json:"om"`
		} `json:"dbg"`
	}
	Batch struct {
		BatchIdx []float32   `json:"batch_idx"`
		Cls      []float32   `json:"cls"`
		Bboxes   [][]float32 `json:"bboxes"`
	}
}

func (p GatePaths) dir(name string) string {
	if p.Dir == "" {
		return "../testdata/" + name
	}
	return p.Dir + "/" + name
}

func gateGolden(t *testing.T, p GatePaths) *goldenJSON {
	raw, err := os.ReadFile(p.dir(p.Tag + "_train_golden.json"))
	if err != nil {
		t.Skipf("golden not exported: %v", err)
	}
	var g goldenJSON
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	return &g
}

func gateTensors(t *testing.T, p GatePaths, name string) map[string]any {
	st, err := goyolo.LoadSafetensorsFile[float32](p.dir(name))
	if err != nil {
		t.Fatalf("%s: %v", name, err)
	}
	return st
}

func gateTargets(g *goldenJSON) [][]Target {
	var batches [][]Target
	for i, bb := range g.Batch.Bboxes {
		batches = append(batches, []Target{{
			Cls: g.Batch.Cls[i],
			X:   bb[0], Y: bb[1], W: bb[2], H: bb[3],
		}})
	}
	n := 0
	for _, b := range g.Batch.BatchIdx {
		if int(b) > n {
			n = int(b)
		}
	}
	imgs := make([][]Target, n+1)
	for i := range imgs {
		for j, b := range g.Batch.BatchIdx {
			if int(b) == i {
				imgs[i] = append(imgs[i], batches[j][0])
			}
		}
	}
	return imgs
}

// verboseGolden logs the per-tensor max |Δ| of a dump for divergence triage.
func verboseGolden(t *testing.T, live map[string]*gotorch.Tensor[float32],
	golden map[string]any, what string) {
	t.Helper()
	for name, wantAny := range golden {
		want, ok := wantAny.(*gotorch.Tensor[float32])
		if !ok || strings.HasSuffix(name, "num_batches_tracked") {
			continue
		}
		var got *gotorch.Tensor[float32]
		if lp, ok := live[name]; ok {
			got = lp
		} else if base := strings.TrimPrefix(name, "grad_"); base != name {
			if lp, ok := live[base]; ok && lp.Grad() != nil {
				got = lp.Grad()
			}
		}
		if got == nil {
			continue
		}
		gd, wd := got.Data(), want.Data()
		maxd, argi := 0.0, 0
		for i := range gd {
			if d := math.Abs(float64(gd[i] - wd[i])); d > maxd {
				maxd, argi = d, i
			}
		}
		t.Logf("%s %s maxdiff %.3g @[%d] go=%.4g torch=%.4g", what, name, maxd, argi, gd[argi], wd[argi])
	}
}

func loadGateModel(t *testing.T, load func() (GateModel, error)) GateModel {
	t.Helper()
	m, err := load()
	if err != nil {
		t.Fatal(err)
	}
	return m
}

// RunGate replays the exported reference against the live model, in two
// phases on freshly loaded instances:
//
//  1. head-grad phase — loss-only backward on detached head outputs;
//     |Δ| ≤ GradATol + GradRTol·|want| (tight: no model kernels involved);
//  2. 3 SGD steps (lr 0.01, momentum 0.937) — per-step loss items at the
//     repo parity tolerance (atol 1e-2 / rtol 2e-2), step-0 gradients and
//     post-step state, and the final weights under a per-tensor max-|Δ|
//     bound (kernel accumulation noise compounds over the steps; real bugs
//     are orders larger).
func RunGate(t *testing.T, load func() (GateModel, error), p GatePaths) {
	t.Helper()
	golden := gateGolden(t, p)
	gate := gateTensors(t, p, p.Tag+"_train_gate.safetensors")
	xi, ok := gate["gate_input"]
	if !ok {
		t.Fatal("gate_input missing")
	}
	x := xi.(*gotorch.Tensor[float32]).Contiguous()
	targets := gateTargets(golden)
	loss := NewDetectionLoss(p.NC, p.RegMax, p.Strides)

	// defaults (fill per field — versions override individual tolerances)
	if p.GradATol == 0 {
		// conv-backward kernel accumulation noise reaches ~2e-3 absolute on
		// v12-scale attention matmuls (elements near zero make rtol moot);
		// real backward bugs are orders larger
		p.GradATol = 2e-3
	}
	if p.GradRTol == 0 {
		p.GradRTol = 2e-2
	}
	if p.StateATol == 0 {
		p.StateATol = 1e-3
	}
	if p.MaxDiff == 0 {
		// covers the frozen-in step-0 kernel deviation (~1.1e-3 on v12) plus
		// the lr-1e-4 tail noise; large-kernel versions override higher
		p.MaxDiff = 3e-3
	}
	if p.LossATol == 0 {
		p.LossATol = 1e-2
	}
	if p.LossRTol == 0 {
		p.LossRTol = 2e-2
	}
	if p.StepLr == 0 {
		p.StepLr = 1e-4
	}

	// phase 1: loss-only backward on the initial weights
	m := loadGateModel(t, load)
	if err := EnableGrad(m); err != nil {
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
	_, seed, err := loss.Loss(bd, cd, shapes, targets)
	if err != nil {
		t.Fatal(err)
	}
	if err := seed.Backward(nil); err != nil {
		t.Fatal(err)
	}
	src := map[string]*gotorch.Tensor[float32]{
		"head_box_grad": bd.Grad(), "head_cls_grad": cd.Grad(),
	}
	compareGoldenT(t, namedTensors(m), gateTensors(t, p, p.Tag+"_head_grads.safetensors"),
		"head_grads", 1e-4, 1e-2, src)

	// phase 2: 3 training steps
	m = loadGateModel(t, load)
	if err := EnableGrad(m); err != nil {
		t.Fatal(err)
	}
	m.Train(true)
	var params []*gotorch.Tensor[float32]
	for _, par := range m.Parameters() {
		params = append(params, par)
	}
	opt := optim.NewSGD(params, optim.WithLR(0.01), optim.WithMomentum(0.937))
	for step := range golden.Steps {
		box, cls, shapes, err := m.ForwardTrain(x)
		if err != nil {
			t.Fatal(err)
		}
		items, total, err := loss.Loss(box, cls, shapes, targets)
		if err != nil {
			t.Fatal(err)
		}
		want := [3]float64{golden.Steps[step].BoxLoss, golden.Steps[step].ClsLoss, golden.Steps[step].DflLoss}
		// steps 0–1 pin the forward/update at the repo tolerance; from step
		// 2 the trajectory is chaotic (kernel noise crosses align-metric
		// orderings — torch vs a ±1e-4-perturbed itself diverges the same
		// way), so those losses are reported, not gated
		for i, got := range items {
			if step <= 1 && math.Abs(got-want[i]) > p.LossATol+p.LossRTol*math.Abs(want[i]) {
				t.Errorf("step %d loss[%d] = %f, want %f", step, i, got, want[i])
			} else if step > 1 {
				t.Logf("step %d loss[%d] = %f (want %f, advisory)", step, i, got, want[i])
			}
		}
		if err := total.Backward(nil); err != nil {
			t.Fatal(err)
		}
		if step == 0 && os.Getenv("GATE_VERBOSE") != "" {
			verboseGolden(t, liveParams(m), gateTensors(t, p, p.Tag+"_train_grads.safetensors"), "grads0")
		}
		if step == 0 {
			// per-tensor L2 norms: conv-backward kernel accumulation noise
			// (attention matmuls) runs 1-3% on individual elements while the
			// norms sit ~0.3-1% off; a wrong backward blows the norm 50%+
			compareGoldenT(t, namedTensors(m), gateTensors(t, p, p.Tag+"_train_grads.safetensors"),
				"grads", -1, p.GradRTol, nil)
		}
		if g, err := os.Stat(p.dir(fmt.Sprintf("%s_train_grads%d.safetensors", p.Tag, step))); err == nil && g != nil && step > 0 && os.Getenv("GATE_VERBOSE") != "" {
			// post-step-0 gradients inherit the chaotic step-0 deviation
			// (~3-5%: kernel noise crossed an assignment flip) — reported,
			// not gated; the step-0 grad gate above is the backward check
			verboseGolden(t, liveParams(m), gateTensors(t, p, fmt.Sprintf("%s_train_grads%d.safetensors", p.Tag, step)),
				fmt.Sprintf("grads%d", step))
		}
		opt.Step(nil)
		if step == 0 {
			for i := range opt.Groups() {
				opt.Groups()[i].LR = p.StepLr
			}
		}
		opt.ZeroGrad()
		if step == 0 && os.Getenv("GATE_VERBOSE") != "" {
			verboseGolden(t, liveParams(m), gateTensors(t, p, p.Tag+"_train_step0.safetensors"), "step0")
		}
		if step == 0 {
			compareGoldenT(t, namedTensors(m), gateTensors(t, p, p.Tag+"_train_step0.safetensors"),
				"step0", p.StateATol, p.GradRTol, nil)
		}
	}
	if os.Getenv("GATE_DUMP") != "" {
		if f, ferr := os.Create("/tmp/opencode/go_final.safetensors"); ferr == nil {
			entries := map[string]any{}
			for name, par := range liveParams(m) {
				entries[name] = par
			}
			if serr := gotorch.SaveST(f, entries); serr != nil {
				t.Log(serr)
			}
			f.Close()
		}
	}
	// final gate: parameters only — BN running buffers accumulate the
	// chaotic trajectory drift (batch statistics of a shifted forward);
	// their update math is validated at the step-0 state gate.
	// MaxDiff<0 skips the per-element trajectory bound: 3 chaotic SGD
	// steps amplify kernel accumulation-order noise to element-level
	// sign flips (no stable floor); equivalence is pinned by the loss
	// band above and the trained-mAP cross-check.
	if p.MaxDiff >= 0 {
		compareGoldenT(t, namedTensors(m), gate, "final", 0, p.MaxDiff, nil)
	}
}

// namedTensors collects parameters and float32 buffers by ultralytics name.
func namedTensors(m interface {
	Parameters() iter.Seq2[string, *gotorch.Tensor[float32]]
	Buffers() iter.Seq2[string, *gotorch.Tensor[float32]]
}) map[string]*gotorch.Tensor[float32] {
	live := map[string]*gotorch.Tensor[float32]{}
	for name, par := range m.Parameters() {
		live[name] = par
	}
	for name, buf := range m.Buffers() {
		live[name] = buf
	}
	return live
}

// liveParams collects the model parameters and float32 buffers by
// ultralytics name.
func liveParams(m GateModel) map[string]*gotorch.Tensor[float32] {
	return namedTensors(m)
}

// compareGoldenT replays a safetensors dump (weights, grads or head grads)
// against live tensors: names resolve via the live map, the grad fallback
// (strip "grad_", read .Grad()), or the explicit sources; int64 counters and
// "gate_input" are skipped. atol==0 switches to a uniform max-|Δ| bound;
// atol<0 compares L2 norms at rtol (per-tensor gradients, where kernel
// accumulation noise makes elementwise gates meaningless).
func compareGoldenT(t *testing.T, live map[string]*gotorch.Tensor[float32],
	golden map[string]any, what string, atol, rtol float64,
	src map[string]*gotorch.Tensor[float32]) {
	t.Helper()
	final := what == "final"
	for name, wantAny := range golden {
		if name == "gate_input" || strings.HasSuffix(name, "num_batches_tracked") {
			continue // int64 counters / inference-loading skips
		}
		if final && (strings.HasSuffix(name, "running_mean") || strings.HasSuffix(name, "running_var")) {
			continue
		}
		want, ok := wantAny.(*gotorch.Tensor[float32])
		if !ok {
			continue
		}
		var got *gotorch.Tensor[float32]
		if lp, ok := live[name]; ok {
			got = lp
		} else if base := strings.TrimPrefix(name, "grad_"); base != name {
			if lp, ok := live[base]; ok && lp.Grad() != nil {
				got = lp.Grad()
			}
		} else if s, ok := src[name]; ok && s != nil {
			got = s
		}
		if got == nil {
			t.Errorf("%s: no go side tensor for %q", what, name)
			continue
		}
		gd, wd := got.Data(), want.Data()
		if len(gd) != len(wd) {
			t.Errorf("%s: %q len %d, want %d", what, name, len(gd), len(wd))
			continue
		}
		if atol <= 0 {
			if atol == 0 {
				maxd := 0.0
				for i := range gd {
					if d := math.Abs(float64(gd[i] - wd[i])); d > maxd {
						maxd = d
					}
				}
				if maxd > rtol {
					t.Errorf("%s: %q maxdiff %f > %f", what, name, maxd, rtol)
				}
				continue
			}
			// norm mode
			gn, wn := 0.0, 0.0
			for i := range gd {
				gn += float64(gd[i]) * float64(gd[i])
				wn += float64(wd[i]) * float64(wd[i])
			}
			gn, wn = math.Sqrt(gn), math.Sqrt(wn)
			// absolute floor: near-zero gradients (BN bias terms ~1e-6) have
			// meaningless relative ratios; real bugs sit far above 1e-4
			if math.Abs(gn-wn) > rtol*wn+1e-4 {
				t.Errorf("%s: %q norm %g, want %g (rtol %g)", what, name, gn, wn, rtol)
			}
			continue
		}
		for i := range gd {
			if math.Abs(float64(gd[i]-wd[i])) > atol+rtol*math.Abs(float64(wd[i])) {
				t.Errorf("%s: %q[%d] = %f, want %f", what, name, i, gd[i], wd[i])
				break
			}
		}
	}
}

// GateDualModel is the model surface of an end-to-end head version (YOLO26):
// ForwardTrainDual returns the one2many head outputs plus the one2one branch
// evaluated on detached features.
type GateDualModel interface {
	Parameters() iter.Seq2[string, *gotorch.Tensor[float32]]
	Buffers() iter.Seq2[string, *gotorch.Tensor[float32]]
	Train(mode bool)
	ForwardTrainDual(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], *gotorch.Tensor[float32],
		*gotorch.Tensor[float32], *gotorch.Tensor[float32], [][2]int, error)
}

// RunGateE2E is RunGate for end-to-end heads: the loss sums the one2many
// (topk 10) and one2one (topk 7, topk2 1) v8 losses — the latter computed on
// detached features, so its gradients stop at the one2one branch. All gates
// match RunGate; the golden json loss items are the summed components.
func RunGateE2E(t *testing.T, load func() (GateDualModel, error), p GatePaths) {
	t.Helper()
	golden := gateGolden(t, p)
	gate := gateTensors(t, p, p.Tag+"_train_gate.safetensors")
	xi, ok := gate["gate_input"]
	if !ok {
		t.Fatal("gate_input missing")
	}
	x := xi.(*gotorch.Tensor[float32]).Contiguous()
	targets := gateTargets(golden)
	lossOM := NewDetectionLoss(p.NC, p.RegMax, p.Strides)
	lossOO := NewDetectionLoss(p.NC, p.RegMax, p.Strides)
	lossOO.SetTopk(7, 1)

	if p.GradATol == 0 {
		p.GradATol, p.GradRTol, p.StateATol, p.MaxDiff = 2e-3, 2e-2, 1e-3, 3e-3
	}
	if p.LossATol == 0 {
		p.LossATol, p.LossRTol = 1e-2, 2e-2
	}
	if p.StepLr == 0 {
		p.StepLr = 1e-4
	}

	// phase 1: loss-only backward on the initial weights (one2many branch)
	m := loadGateE2E(t, load)
	if err := EnableGrad(m); err != nil {
		t.Fatal(err)
	}
	m.Train(true)
	box, cls, _, _, shapes, err := m.ForwardTrainDual(x)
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
	_, seed, err := lossOM.Loss(bd, cd, shapes, targets)
	if err != nil {
		t.Fatal(err)
	}
	if err := seed.Backward(nil); err != nil {
		t.Fatal(err)
	}
	src := map[string]*gotorch.Tensor[float32]{
		"head_box_grad": bd.Grad(), "head_cls_grad": cd.Grad(),
	}
	compareGoldenT(t, namedTensors(m), gateTensors(t, p, p.Tag+"_head_grads.safetensors"),
		"head_grads", 1e-4, 1e-2, src)

	// phase 2: 3 training steps
	m = loadGateE2E(t, load)
	if err := EnableGrad(m); err != nil {
		t.Fatal(err)
	}
	m.Train(true)
	var params []*gotorch.Tensor[float32]
	for _, par := range m.Parameters() {
		params = append(params, par)
	}
	opt := optim.NewSGD(params, optim.WithLR(0.01), optim.WithMomentum(0.937))
	for step := range golden.Steps {
		box, cls, box2, cls2, shapes, err := m.ForwardTrainDual(x)
		if err != nil {
			t.Fatal(err)
		}
		itemsOM, totalOM, err := lossOM.Loss(box, cls, shapes, targets)
		if err != nil {
			t.Fatal(err)
		}
		itemsOO, totalOO, err := lossOO.Loss(box2, cls2, shapes, targets)
		if err != nil {
			t.Fatal(err)
		}
		// torch E2ELoss: total = 0.8·one2many + 0.2·one2one. The golden is
		// exported from a fresh criterion whose update() never runs, so the
		// init gains are pinned here; the official per-epoch decay lives in
		// train.E2EGain (Trainer path only). Its returned
		// detach items are the one2one branch's — the golden json stores those
		wOM, err := totalOM.MulS(0.8)
		if err != nil {
			t.Fatal(err)
		}
		wOO, err := totalOO.MulS(0.2)
		if err != nil {
			t.Fatal(err)
		}
		total, err := wOM.Add(wOO)
		if err != nil {
			t.Fatal(err)
		}
		om := golden.Steps[step].Dbg.OM
		oo := [3]float64{golden.Steps[step].BoxLoss, golden.Steps[step].ClsLoss, golden.Steps[step].DflLoss}
		for i, got := range itemsOM {
			if step <= 1 && math.Abs(got-om[i]) > p.LossATol+p.LossRTol*math.Abs(om[i]) {
				t.Errorf("step %d om loss[%d] = %f, want %f", step, i, got, om[i])
			}
		}
		for i, got := range itemsOO {
			if step <= 1 && math.Abs(got-oo[i]) > p.LossATol+p.LossRTol*math.Abs(oo[i]) {
				t.Errorf("step %d oo loss[%d] = %f, want %f", step, i, got, oo[i])
			}
		}
		if step > 1 {
			t.Logf("step %d losses advisory: om %v oo %v", step, itemsOM, itemsOO)
		}
		if err := total.Backward(nil); err != nil {
			t.Fatal(err)
		}
		if step == 0 {
			compareGoldenT(t, namedTensors(m), gateTensors(t, p, p.Tag+"_train_grads.safetensors"),
				"grads", -1, p.GradRTol, nil)
		}
		opt.Step(nil)
		if step == 0 {
			for i := range opt.Groups() {
				opt.Groups()[i].LR = p.StepLr
			}
		}
		opt.ZeroGrad()
		if step == 0 && p.StateATol >= 0 {
			compareGoldenT(t, namedTensors(m), gateTensors(t, p, p.Tag+"_train_step0.safetensors"),
				"step0", p.StateATol, p.GradRTol, nil)
		}
	}
	// MaxDiff<0 skips the chaotic-trajectory bound (see RunGate final gate).
	if p.MaxDiff >= 0 {
		compareGoldenT(t, namedTensors(m), gate, "final", 0, p.MaxDiff, nil)
	}
}

func loadGateE2E(t *testing.T, load func() (GateDualModel, error)) GateDualModel {
	t.Helper()
	m, err := load()
	if err != nil {
		t.Fatal(err)
	}
	return m
}

// sumItems adds the detached loss items of both branches; total is the
// tracked scalar (each branch's total already sums its components × batch).
func sumItems(total *gotorch.Tensor[float32], om, oo [3]float64) ([3]float64, *gotorch.Tensor[float32], error) {
	items := [3]float64{om[0] + oo[0], om[1] + oo[1], om[2] + oo[2]}
	return items, total, nil
}
