package train

import (
	"fmt"
	"io"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
	"github.com/aixfoundry/gotorch/optim"

	"github.com/aixfoundry/goyolo"
)

// Stepper is the per-version training closure: one batch forward + loss.
// total must be the tracked scalar loss (backward target); items are the
// detached (box, cls, third) components for logging.
type Stepper func(x *gotorch.Tensor[float32], batches [][]Target) (items [3]float64, total *gotorch.Tensor[float32], err error)

// Config carries the trainer knobs (ultralytics-default values).
type Config struct {
	NC             int
	Epochs         int
	BatchSize      int
	Lr0            float64 // initial lr
	Lrf            float64 // final lr fraction (lr1 = Lr0·Lrf)
	Momentum       float64
	WarmupMomentum float64 // warmup-start momentum, interp up to Momentum (torch warmup_momentum; 0 → 0.8)
	WarmupBiasLr   float64 // warmup-start lr for the bias group, interp down to Lr0 (torch warmup_bias_lr; 0 → 0.1)
	WeightDecay    float64
	WarmupEpochs   float64 // linear lr warmup over this many epochs
	FlipP          float64 // horizontal flip probability
	EMADecay       float64 // parameter EMA decay (0 disables; ultralytics uses 0.9999)
	FreezeBN       bool    // keep BatchNorms in eval mode (v1: its "BNs" hold darknet conv biases, batch stats would corrupt them)
	Seed           int64
	OutDir         string // checkpoint directory (empty → no saving)
	Log            io.Writer
	Gain           *E2EGain // dual-head versions: per-epoch o2m→o2o decay, advanced at each epoch end (nil elsewhere)
}

// Trainer trains a GateModel over a Dataset.
type Trainer struct {
	Model Trainable
	Data  *Dataset
	Cfg   Config
	Log   io.Writer
	Step  Stepper
	// Opt overrides the internally-built SGD (resume paths attach their
	// loaded optimizer here); nil → built from Cfg with model parameters
	Opt *optim.SGD[float32]
}

// Fit runs the epochs. Returns the per-epoch mean loss items.
func (t *Trainer) Fit() ([][3]float64, error) {
	cfg := t.Cfg
	if cfg.Epochs <= 0 {
		cfg.Epochs = 1
	}
	if cfg.BatchSize <= 0 {
		cfg.BatchSize = 8
	}
	if cfg.Lr0 == 0 {
		cfg.Lr0 = 0.01
	}
	if cfg.Lrf == 0 {
		cfg.Lrf = 0.01
	}
	if cfg.Momentum == 0 {
		cfg.Momentum = 0.937
	}
	if cfg.WarmupEpochs == 0 {
		cfg.WarmupEpochs = 3
	}
	if cfg.WarmupMomentum == 0 {
		cfg.WarmupMomentum = 0.8
	}
	if cfg.WarmupBiasLr == 0 {
		cfg.WarmupBiasLr = 0.1
	}
	if cfg.Seed == 0 {
		cfg.Seed = 1
	}
	if cfg.OutDir != "" {
		if err := os.MkdirAll(cfg.OutDir, 0o755); err != nil {
			return nil, err
		}
	}
	if err := EnableGrad(t.Model); err != nil {
		return nil, err
	}
	t.Model.Train(!cfg.FreezeBN)

	opt := t.Opt
	if opt == nil {
		opt = NewSGD(t.Model, cfg)
	}

	n := len(t.Data.Samples)
	stepsPerEpoch := (n + cfg.BatchSize - 1) / cfg.BatchSize
	// torch _get_warmup_iterations: min(warmup_epochs, epochs-1), rounded
	warmupSteps := int(math.Round(math.Min(cfg.WarmupEpochs, math.Max(float64(cfg.Epochs-1), 0)) * float64(stepsPerEpoch)))
	totalSteps := cfg.Epochs * stepsPerEpoch
	rng := rand.New(rand.NewSource(cfg.Seed))
	step := 0
	lr := cfg.Lr0
	var ema *EMA
	if cfg.EMADecay > 0 {
		ema = NewEMA(t.Model, cfg.EMADecay)
	}
	history := make([][3]float64, 0, cfg.Epochs)
	for epoch := range cfg.Epochs {
		idx := shuffled(n, rng)
		var sums [3]float64
		var count int
		for start := 0; start < n; start += cfg.BatchSize {
			end := min(start+cfg.BatchSize, n)
			// warmup: lr ramp, momentum ramp and the bias group's own lr
			// interp (torch _do_train warmup段: bias 0.1→lr0 向下插值, 其余
			// lr 0→lr0, momentum 0.8→momentum); then linear decay to Lr0·Lrf
			lr, mom := cfg.Lr0, cfg.Momentum
			biasLr := -1.0
			if step < warmupSteps {
				f := float64(step) / math.Max(float64(warmupSteps), 1)
				lr = cfg.Lr0 * (0.01 + 0.99*f)
				mom = cfg.WarmupMomentum + (cfg.Momentum-cfg.WarmupMomentum)*f
				biasLr = cfg.WarmupBiasLr + (cfg.Lr0-cfg.WarmupBiasLr)*f
			} else {
				frac := float64(step-warmupSteps) / math.Max(float64(totalSteps-warmupSteps), 1)
				lr = cfg.Lr0 * (1 + (cfg.Lrf-1)*frac)
			}
			groups := opt.Groups()
			for i := range groups {
				groups[i].LR = lr
				groups[i].Momentum = mom
			}
			if biasLr >= 0 && len(groups) > 1 { // group 0 = bias (NewSGD layout)
				groups[0].LR = biasLr
			}
			x, batches, err := t.Data.Batch(idx[start:end], BatchOptions{FlipP: cfg.FlipP, Seed: cfg.Seed + int64(step)})
			if err != nil {
				return nil, err
			}
			items, total, err := t.Step(x, batches)
			if err != nil {
				return nil, err
			}
			if err := total.Backward(nil); err != nil {
				return nil, err
			}
			opt.Step(nil)
			opt.ZeroGrad()
			if ema != nil {
				ema.Update()
			}
			for i := range sums {
				sums[i] += items[i]
			}
			count++
			step++
		}
		mean := [3]float64{sums[0] / float64(count), sums[1] / float64(count), sums[2] / float64(count)}
		history = append(history, mean)
		if cfg.Gain != nil { // torch on_train_epoch_end: criterion.update()
			cfg.Gain.Update()
		}
		if cfg.Log != nil {
			fmt.Fprintf(cfg.Log, "epoch %d/%d lr %.4g loss %.4f (box %.4f cls %.4f aux %.4f)\n",
				epoch+1, cfg.Epochs, lr, mean[0]+mean[1]+mean[2], mean[0], mean[1], mean[2])
		}
		if cfg.OutDir != "" && (epoch == cfg.Epochs-1 || (epoch+1)%10 == 0) {
			if err := t.saveCheckpoint(opt, filepath.Join(cfg.OutDir, fmt.Sprintf("ckpt_e%d.safetensors", epoch+1))); err != nil {
				return nil, err
			}
		}
	}
	if cfg.OutDir != "" {
		if err := t.saveCheckpoint(opt, filepath.Join(cfg.OutDir, "last.safetensors")); err != nil {
			return nil, err
		}
		if ema != nil { // evaluation/export weights: the EMA averages
			if err := ema.CopyTo(t.Model); err != nil {
				return nil, err
			}
			if err := t.saveCheckpoint(opt, filepath.Join(cfg.OutDir, "last_ema.safetensors")); err != nil {
				return nil, err
			}
			if err := ema.Restore(t.Model); err != nil {
				return nil, err
			}
		}
	}
	return history, nil
}

// optLayoutKey marks checkpoints written since the bias-first dual param
// group layout (trainer NewSGD). Its absence means a pre-dual checkpoint:
// flat single-group momentum indices over the module's prefix-ordered
// params, remapped by name on resume.
const optLayoutKey = "opt.layout"

// saveCheckpoint writes the model state plus the SGD momentum buffers so
// training resumes exactly (the momentum buffer is the only SGD state).
func (t *Trainer) saveCheckpoint(opt *optim.SGD[float32], path string) error {
	entries := map[string]any{}
	for name, p := range t.Model.Parameters() {
		entries[name] = p
	}
	for name, b := range t.Model.Buffers() {
		entries[name] = b
	}
	for name, buf := range opt.StateDict() {
		entries["opt."+name] = buf
	}
	marker, err := gotorch.New([]float32{1}, 1) // 1 = bias-first dual-group layout
	if err != nil {
		return err
	}
	entries[optLayoutKey] = marker
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	if err := gotorch.SaveST(f, entries); err != nil {
		return err
	}
	return nil
}

// Resume loads a checkpoint written by saveCheckpoint into the model root
// module and optimizer (the optimizer receives only the momentum entries).
//
// Layout compatibility: marker-less (pre-dual-group) checkpoints carry flat
// momentum indices over the module's prefix-ordered params; those are
// remapped onto the live bias-first split by name (parameter order is state
// order in both layouts). A remap or load failure falls through to a strict
// direct load so mismatched layouts stay an explicit error — never silent
// misplacement.
func Resume(m *nn.Module[float32], opt *optim.SGD[float32], path string) error {
	st, err := goyolo.LoadSafetensorsFile[float32](path)
	if err != nil {
		return err
	}
	params := map[string]any{}
	optEntries := optim.StateDict{}
	layout := float32(0) // 0 = no marker (pre-dual checkpoint)
	for k, v := range st {
		if len(k) > 4 && k[:4] == "opt." {
			if k[4:] == optLayoutKey[4:] {
				mt, ok := v.(*gotorch.Tensor[float32])
				if !ok || mt == nil {
					return fmt.Errorf("resume %s: malformed optimizer layout marker %T", path, v)
				}
				if layout, err = mt.Item(); err != nil {
					return err
				}
				continue
			}
			optEntries[k[4:]] = v
			continue
		}
		params[k] = v
	}
	if err := goyolo.LoadStateTensorsLenient(m, params); err != nil {
		return err
	}
	if len(optEntries) == 0 {
		return nil
	}
	if layout >= 1 { // current bias-first dual-group layout
		return opt.LoadStateDict(optEntries)
	}
	// Pre-marker checkpoint: either a legacy flat single-group state or a
	// transitional dual-group file written before the marker existed. Try
	// the legacy remap first — LoadStateDict's strict shape validation
	// rejects a mis-detected layout (a dual-group file's first entry is a
	// bias-shaped buffer, the legacy read expects the first weight) — then
	// fall back to the direct load.
	sd, remapErr := remapLegacySGDState(m, optEntries)
	if remapErr == nil {
		if err := opt.LoadStateDict(sd); err == nil {
			return nil
		}
	}
	if err := opt.LoadStateDict(optEntries); err != nil {
		if remapErr != nil {
			return fmt.Errorf("resume %s: not legacy flat state (%v), direct load failed: %w", path, remapErr, err)
		}
		return fmt.Errorf("resume %s: %w", path, err)
	}
	return nil
}

// remapLegacySGDState reindexes a pre-dual-layout checkpoint's SGD momentum
// entries onto the bias-first split. The legacy state is flat over the
// module's prefix-ordered params (single group, Parameters() order);
// same-named params map 1:1, so flat position i is the i-th prefix-order
// param and its new index is its position in bias+rest order.
func remapLegacySGDState(m *nn.Module[float32], sd optim.StateDict) (optim.StateDict, error) {
	var names []string
	for name := range m.Parameters() {
		names = append(names, name)
	}
	biasCount := 0
	for _, name := range names {
		if strings.Contains(name, "bias") { // train.NewSGD split rule
			biasCount++
		}
	}
	biasPos, restPos := 0, 0
	newIdx := make([]int, len(names))
	for i, name := range names {
		if strings.Contains(name, "bias") { // train.NewSGD split rule
			newIdx[i] = biasPos
			biasPos++
		} else {
			newIdx[i] = biasCount + restPos
			restPos++
		}
	}
	out := make(optim.StateDict, len(sd))
	for k, v := range sd {
		idxStr, field, ok := strings.Cut(k, ".")
		if !ok {
			return nil, fmt.Errorf("legacy state: malformed name %q", k)
		}
		i, err := strconv.Atoi(idxStr)
		if err != nil || i < 0 || i >= len(names) {
			return nil, fmt.Errorf("legacy state %q: index out of range for %d params", k, len(names))
		}
		out[fmt.Sprintf("%d.%s", newIdx[i], field)] = v
	}
	return out, nil
}

// shuffled returns a seeded index permutation (deterministic augmentation
// and batch composition across runs).
func shuffled(n int, rng *rand.Rand) []int {
	return rng.Perm(n)
}

// NewSGD builds the trainer's SGD over the model parameters in the official
// two-group split — group 0 bias (any param named "*bias*"), group 1 the
// rest — so the warmup can ramp the bias lr separately (torch
// build_optimizer g[2]; weight decay stays on both groups as before).
//
// Official semantics (ultralytics engine/trainer.py build_optimizer, SGD
// branch): optim_args = {lr, momentum, nesterov: True}; the bias group
// carries no weight_decay key → torch default 0; the weight group carries
// decay=hyp.weight_decay. Momentum defaults to 0.937 (default.yaml).
// Defaults are built with optim.Defaults so the set-mask carries them —
// struct-literal Hyper fields are treated as inherited and would be dropped.
func NewSGD(m Trainable, cfg Config) *optim.SGD[float32] {
	bias, rest := splitParams(m)
	return optim.NewSGDGroups(
		optim.Defaults(optim.WithLR(cfg.Lr0), optim.WithMomentum(cfg.Momentum),
			optim.WithWeightDecay(cfg.WeightDecay), optim.WithNesterov(true)),
		[]optim.ParamGroup[float32]{
			optim.Group(bias, optim.WithWeightDecay(0)), // build_optimizer g[2]: bias (no decay)
			{Params: rest}, // g[0]: weight (decay)
		})
}

// splitParams partitions the named parameters into the bias group and the
// rest (torch: `elif "bias" in fullname`).
func splitParams(m Trainable) (bias, rest []*gotorch.Tensor[float32]) {
	for name, p := range m.Parameters() {
		if strings.Contains(name, "bias") {
			bias = append(bias, p)
		} else {
			rest = append(rest, p)
		}
	}
	return bias, rest
}

// E2EGain carries the official E2ELoss gain schedule for dual-head versions:
// the one2many weight decays linearly 0.8→final 0.1 over the epochs, the
// one2one weight is its complement (loss.py E2ELoss.decay:
// max(1−updates/max(epochs−1,1),0)·0.7+0.1). torch advances it once per
// epoch (trainer.py on_train_epoch_end criterion.update(); resume restores
// updates=start_epoch), so epoch 0 trains at the init 0.8/0.2.
type E2EGain struct {
	Epochs int
	epoch  int
}

// Weights returns the current (o2m, o2o) loss weights.
func (g *E2EGain) Weights() (o2m, o2o float64) {
	w := math.Max(1-float64(g.epoch)/math.Max(float64(g.Epochs-1), 1), 0)*(0.8-0.1) + 0.1
	return w, 1 - w
}

// Update advances the schedule one epoch.
func (g *E2EGain) Update() { g.epoch++ }
