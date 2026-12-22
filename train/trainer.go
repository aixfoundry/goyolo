package train

import (
	"fmt"
	"io"
	"math"
	"math/rand"
	"os"
	"path/filepath"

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
	NC           int
	Epochs       int
	BatchSize    int
	Lr0          float64 // initial lr
	Lrf          float64 // final lr fraction (lr1 = Lr0·Lrf)
	Momentum     float64
	WeightDecay  float64
	WarmupEpochs float64 // linear lr warmup over this many epochs
	FlipP        float64 // horizontal flip probability
	EMADecay     float64 // parameter EMA decay (0 disables; ultralytics uses 0.9999)
	FreezeBN     bool    // keep BatchNorms in eval mode (v1: its "BNs" hold darknet conv biases, batch stats would corrupt them)
	Seed         int64
	OutDir       string // checkpoint directory (empty → no saving)
	Log          io.Writer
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

	var params []*gotorch.Tensor[float32]
	for _, p := range t.Model.Parameters() {
		params = append(params, p)
	}
	opt := t.Opt
	if opt == nil {
		opt = optim.NewSGD(params, optim.WithLR(cfg.Lr0), optim.WithMomentum(cfg.Momentum),
			optim.WithWeightDecay(cfg.WeightDecay))
	}

	n := len(t.Data.Samples)
	stepsPerEpoch := (n + cfg.BatchSize - 1) / cfg.BatchSize
	warmupSteps := int(cfg.WarmupEpochs * float64(stepsPerEpoch))
	totalSteps := cfg.Epochs * stepsPerEpoch
	if warmupSteps > totalSteps {
		warmupSteps = 0
	}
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
			// warmup: linear ramp to Lr0; then linear decay to Lr0·Lrf
			lr := cfg.Lr0
			if step < warmupSteps {
				lr = cfg.Lr0 * (0.01 + 0.99*float64(step)/math.Max(float64(warmupSteps), 1))
			} else {
				frac := float64(step-warmupSteps) / math.Max(float64(totalSteps-warmupSteps), 1)
				lr = cfg.Lr0 * (1 + (cfg.Lrf-1)*frac)
			}
			for i := range opt.Groups() {
				opt.Groups()[i].LR = lr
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
func Resume(m *nn.Module[float32], opt *optim.SGD[float32], path string) error {
	st, err := goyolo.LoadSafetensorsFile[float32](path)
	if err != nil {
		return err
	}
	params := map[string]any{}
	optEntries := optim.StateDict{}
	for k, v := range st {
		if len(k) > 4 && k[:4] == "opt." {
			optEntries[k[4:]] = v
			continue
		}
		params[k] = v
	}
	if err := goyolo.LoadStateTensorsLenient(m, params); err != nil {
		return err
	}
	if len(optEntries) > 0 {
		if err := opt.LoadStateDict(optim.StateDict(optEntries)); err != nil {
			return err
		}
	}
	return nil
}

// shuffled returns a seeded index permutation (deterministic augmentation
// and batch composition across runs).
func shuffled(n int, rng *rand.Rand) []int {
	return rng.Perm(n)
}
