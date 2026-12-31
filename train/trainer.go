package train

import (
	"fmt"
	"io"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"strconv"
	"strings"
	"time"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/gpu"
	"github.com/aixfoundry/gotorch/nn"
	"github.com/aixfoundry/gotorch/optim"

	"github.com/aixfoundry/goyolo"
)

var censusLog bool

// SetCensus toggles the resident-memory census lines (post-backward and
// per-step live MiB, written to cfg.Log). API-only — env does not seed it.
func SetCensus(on bool) { censusLog = on }

var detachLoss = os.Getenv("GOTORCH_DETACH_LOSS") != ""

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
	WarmupEpochs   float64 // linear lr warmup over this many epochs (torch floor: 100 iterations when > 0)
	NominalBatch   float64 // torch nbs: gradient accumulation target (0 → 64)
	ClipNorm       float64 // global grad-norm clip per optimizer step, torch clip_grad_norm_ (0 → 10; negative disables)
	FlipP          float64 // horizontal flip probability (0 disables)
	FlipUDP        float64 // vertical flip probability (0 disables)
	Mosaic         float64 // 4-image mosaic probability (0 → official 1.0; negative disables)
	CloseMosaic    int     // mosaic off once remaining epochs (current incl.) ≤ this (0 → official 10; negative keeps mosaic)
	Scale          float64 // affine scale gain ± (0 → official 0.5; negative disables)
	Translate      float64 // affine translation fraction ± of imgsz (0 → official 0.1; negative disables)
	HSVH           float64 // hue jitter gain (0 → official 0.015; negative disables)
	HSVS           float64 // saturation jitter gain (0 → official 0.7; negative disables)
	HSVV           float64 // value jitter gain (0 → official 0.4; negative disables)
	MixUp          float64 // mixup probability — parameter place only, not implemented (official default 0.0 = off)
	CopyPaste      float64 // copy-paste fraction — parameter place only, not implemented (official default 0.0 = off)
	EMADecay       float64 // parameter EMA decay (0 disables; ultralytics uses 0.9999)
	FreezeBN       bool    // keep BatchNorms in eval mode (v1: its "BNs" hold darknet conv biases, batch stats would corrupt them)
	Seed           int64
	OutDir         string // checkpoint directory (empty → no saving)
	Log            io.Writer
	Gain           *E2EGain  // dual-head versions: per-epoch o2m→o2o decay, advanced at each epoch end (nil elsewhere)
	GPU            bool      // device-resident chain: batch input H2D per step, grads/SGD/BN on gotorch/gpu (EMA shadow stays host, fetched per step)
	ProgressHook   *Progress // optional train-observability hook (progress line + results.csv); nil → legacy epoch log only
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
	if cfg.NominalBatch == 0 {
		cfg.NominalBatch = 64 // torch default.yaml nbs
	}
	if cfg.ClipNorm == 0 {
		cfg.ClipNorm = 10 // torch optimizer_step clip_grad_norm_ max_norm
	}
	if cfg.WarmupMomentum == 0 {
		cfg.WarmupMomentum = 0.8
	}
	if cfg.WarmupBiasLr == 0 {
		cfg.WarmupBiasLr = 0.1
	}
	if cfg.Mosaic == 0 {
		cfg.Mosaic = 1 // default.yaml mosaic
	}
	if cfg.CloseMosaic == 0 {
		cfg.CloseMosaic = 10 // default.yaml close_mosaic
	}
	if cfg.Scale == 0 {
		cfg.Scale = 0.5 // default.yaml scale
	}
	if cfg.Translate == 0 {
		cfg.Translate = 0.1 // default.yaml translate
	}
	if cfg.HSVH == 0 {
		cfg.HSVH = 0.015 // default.yaml hsv_h
	}
	if cfg.HSVS == 0 {
		cfg.HSVS = 0.7 // default.yaml hsv_s
	}
	if cfg.HSVV == 0 {
		cfg.HSVV = 0.4 // default.yaml hsv_v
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
	// torch _get_warmup_iterations: round(warmup_epochs·nb)，且下限 100
	// 个迭代（COCO128 nb=8 → warmup 横跨 12.5 个 epoch）；warmup_epochs
	// 0 → -1（无 warmup）
	warmupSteps := -1
	if cfg.WarmupEpochs > 0 {
		warmupSteps = max(int(math.Round(cfg.WarmupEpochs*float64(stepsPerEpoch))), 100)
	}
	// torch build_optimizer：accumulate = round(nbs/batch)（默认 nbs 64，
	// batch<nbs 或 epochs>100 时 capped 到 ceil(dataset/max(batch,nbs))）
	acc0 := max(int(math.Round(cfg.NominalBatch/float64(cfg.BatchSize))), 1)
	if float64(cfg.BatchSize) < cfg.NominalBatch || cfg.Epochs > 100 {
		acc0 = min(acc0, (n+max(cfg.BatchSize, int(cfg.NominalBatch))-1)/max(cfg.BatchSize, int(cfg.NominalBatch)))
	}
	acc0 = max(acc0, 1)
	rng := rand.New(rand.NewSource(cfg.Seed))
	step := 0
	lastOptStep := -1
	lr := cfg.Lr0
	var ema *EMA
	if cfg.EMADecay > 0 {
		ema = NewEMA(t.Model, cfg.EMADecay)
	}
	history := make([][3]float64, 0, cfg.Epochs)
	var prog *Progress
	if cfg.ProgressHook != nil {
		prog = cfg.ProgressHook
		prog.SetPlan(stepsPerEpoch)
	}
	var epochStart time.Time
	totalStart := time.Now()
	for epoch := range cfg.Epochs {
		epochStart = time.Now()
		if prog != nil {
			if err := prog.OnStart(epoch + 1); err != nil {
				return nil, fmt.Errorf("hook: %w", err)
			}
		}
		// LambdaLR 每 epoch 一次 step：epoch 内 lr 恒定（lf =
		// max(1−e/epochs,0)·(1−lrf)+lrf，lr = lr0·lf）
		epochLr := cfg.Lr0 * (math.Max(1-float64(epoch)/float64(cfg.Epochs), 0)*(1-cfg.Lrf) + cfg.Lrf)
		if prog != nil {
			prog.SetLR(epochLr)
		}
		idx := shuffled(n, rng)
		mosaicP := mosaicForEpoch(cfg, epoch)
		var sums [3]float64
		var count int
		for start := 0; start < n; start += cfg.BatchSize {
			end := min(start+cfg.BatchSize, n)
			// warmup（ni 为全局 batch 序号，含 ni==nw）：lr 从 0 线性爬到
			// 当轮 epochLr，bias 组从 warmup_bias_lr 降到 epochLr，momentum
			// 0.8→0.937，accumulate 1→acc0；此后 lr 恒定为 epochLr
			ni := step
			lr, mom := epochLr, cfg.Momentum
			biasLr := -1.0
			acc := acc0
			if ni <= warmupSteps {
				f := float64(ni) / math.Max(float64(warmupSteps), 1)
				lr = epochLr * f
				mom = cfg.WarmupMomentum + (cfg.Momentum-cfg.WarmupMomentum)*f
				biasLr = cfg.WarmupBiasLr + (epochLr-cfg.WarmupBiasLr)*f
				acc = max(int(math.Round(1+(float64(acc0)-1)*f)), 1)
			}
			groups := opt.Groups()
			for i := range groups {
				groups[i].LR = lr
				groups[i].Momentum = mom
			}
			if biasLr >= 0 && len(groups) > 0 { // group 0 = bias (NewSGD layout)
				groups[0].LR = biasLr
			}
			x, batches, err := t.Data.Batch(idx[start:end], BatchOptions{
				FlipP: cfg.FlipP, FlipUDP: cfg.FlipUDP, MosaicP: mosaicP,
				Scale: cfg.Scale, Translate: cfg.Translate,
				HSVH: cfg.HSVH, HSVS: cfg.HSVS, HSVV: cfg.HSVV,
				Seed: cfg.Seed + int64(step),
			})
			if err != nil {
				return nil, err
			}
			if cfg.GPU { // H2D：驻留 forward/loss/backward 链的输入入口
				x, err = gpu.Resident(x)
				if err != nil {
					return nil, err
				}
			}
			items, total, err := t.Step(x, batches)
			if err != nil {
				return nil, err
			}
			if err := total.Backward(nil); err != nil {
				return nil, err
			}
			if cfg.GPU && detachLoss {
				// 用户侧图生命周期释放（torch 惯例：backward 后不再持有
				// loss/raw 引用）——detach 断 total 的图旗标，图链交 GC
				total.DetachInplace()
			}
			if cfg.GPU && censusLog {
				lb, _ := gpu.CensusResident()
				fmt.Fprintf(cfg.Log, "census post-backward %.1f MiB\n", float64(lb)/(1<<20))
			}
			// 梯度累积（torch nbs 语义）：每 acc 个 batch 一次 optimizer
			// step（loss 不除 acc，梯度求和）；clip + EMA 都挂在 step 上
			//（torch optimizer_step: clip_grad_norm_ → step → zero_grad →
			// ema.update）
			if cfg.ClipNorm >= 0 {
				opt.ClipGradNorm(cfg.ClipNorm)
			}
			if ni-lastOptStep >= acc {
				opt.Step(nil)
				opt.ZeroGrad()
				if ema != nil {
					ema.Update()
				}
				lastOptStep = ni
			}
			for i := range sums {
				sums[i] += items[i]
			}
			if prog != nil {
				prog.SetItems(items[0], items[1], items[2])
				if err := prog.OnStep(epoch+1, step+1, items[0]+items[1]+items[2]); err != nil {
					return nil, fmt.Errorf("hook: %w", err)
				}
			}
			count++
			step++
			// 调试 step 语境：窗口/采样门与 alloc 聚合行都接同一个
			// step 序（诊断面开销 = 常数次比较，零开销红线不破）
			gotorch.AdvanceDebugStep()
			gpu.AllocStepBoundary(step)
			// 驻留缓冲经 finalizer 释放，高速训练循环下 GC 滞后会抬显存
			// 峰值——周期性 GC 促使 finalizer 及时执行；FreeOSMemory
			// 同步等待 finalizer 队列排空（runtime.GC 只标记清扫，
			// finalizer 在独立 goroutine 异步运行）
			if cfg.GPU && step%32 == 0 {
				runtime.GC()
				debug.FreeOSMemory()
			}
			if cfg.GPU && censusLog {
				lb, lc := gpu.CensusResident()
				fmt.Fprintf(cfg.Log, "census step %d: live %.1f MiB / %d bufs\n", step, float64(lb)/(1<<20), lc)
			}
		}
		mean := [3]float64{sums[0] / float64(count), sums[1] / float64(count), sums[2] / float64(count)}
		history = append(history, mean)
		if cfg.Gain != nil { // torch on_train_epoch_end: criterion.update()
			cfg.Gain.Update()
		}
		if prog != nil {
			if err := prog.OnEpoch(epoch+1, mean[0]+mean[1]+mean[2], 0, false); err != nil {
				return nil, fmt.Errorf("hook: %w", err)
			}
		}
		if cfg.Log != nil {
			fmt.Fprintf(cfg.Log, "epoch %d/%d lr %.4g loss %.4f (box %.4f cls %.4f aux %.4f) %.1fs\n",
				epoch+1, cfg.Epochs, lr, mean[0]+mean[1]+mean[2], mean[0], mean[1], mean[2],
				time.Since(epochStart).Seconds())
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
		if cfg.Log != nil {
			fmt.Fprintf(cfg.Log, "fit total %.1fs\n", time.Since(totalStart).Seconds())
		}
		if ema != nil { // evaluation/export weights: the EMA averages
			if cfg.GPU {
				// GPU 链：EMA 影子直接落盘（影子本就留宿主，驻留参数
				// 无跨设备原地拷贝；BN 统计未 EMA，随模型 buffers 落盘）
				if err := t.saveEMA(ema, filepath.Join(cfg.OutDir, "last_ema.safetensors")); err != nil {
					return nil, err
				}
			} else {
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
// Device-resident tensors (GPU chain) are fetched to host first.
func (t *Trainer) saveCheckpoint(opt *optim.SGD[float32], path string) error {
	entries := map[string]any{}
	for name, p := range t.Model.Parameters() {
		entries[name] = hostTensor(p)
	}
	for name, b := range t.Model.Buffers() {
		entries[name] = hostTensor(b)
	}
	for name, buf := range opt.StateDict() {
		pt, ok := buf.(*gotorch.Tensor[float32])
		if !ok {
			return fmt.Errorf("saveCheckpoint: opt state %s: %T", name, buf)
		}
		entries["opt."+name] = hostTensor(pt)
	}
	marker, err := gotorch.New([]float32{2}, 1) // 2 = bias/bn/weight triple-group layout
	if err != nil {
		return err
	}
	entries[optLayoutKey] = marker
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	serr := gotorch.SaveST(f, entries)
	if cerr := f.Close(); cerr != nil && serr == nil {
		serr = cerr
	}
	if serr == nil {
		infoCheckpoint(path)
	}
	return serr
}

// saveEMA writes the EMA shadow (host fp32 averages) plus the model buffers
// as an evaluable checkpoint — the GPU-chain counterpart of CopyTo +
// saveCheckpoint (the raw-weights last.safetensors pairs with it).
func (t *Trainer) saveEMA(ema *EMA, path string) error {
	entries := map[string]any{}
	for name, p := range t.Model.Parameters() {
		shadow, ok := ema.shadow[name]
		if !ok {
			shadow = hostTensor(p)
		}
		entries[name] = shadow
	}
	for name, b := range t.Model.Buffers() {
		entries[name] = hostTensor(b)
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	serr := gotorch.SaveST(f, entries)
	if cerr := f.Close(); cerr != nil && serr == nil {
		serr = cerr
	}
	if serr == nil {
		infoCheckpoint(path)
	}
	return serr
}

// infoCheckpoint writes one checkpoint INFO line (unified diagnostics).
func infoCheckpoint(path string) {
	fmt.Fprintf(gotorch.DebugSink(), "INFO checkpoint path=%s\n", path)
}

// hostTensor returns t's host copy, fetching device-resident tensors (the
// GPU training chain keeps params/grads/BN on the device; Data panics on
// those). Host tensors pass through unchanged.
func hostTensor(t *gotorch.Tensor[float32]) *gotorch.Tensor[float32] {
	if t.Impl.Dev == nil {
		return t
	}
	h, err := gpu.Fetch(t)
	if err != nil {
		panic("train: fetch resident tensor: " + err.Error()) // D2H failure is unrecoverable mid-save
	}
	return h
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

// mosaicForEpoch transcribes the official close_mosaic gate: mosaic runs
// until the remaining epochs (current one included) drop to CloseMosaic
// (engine/trainer.py "epoch == epochs - close_mosaic"; a run of exactly
// CloseMosaic epochs trains mosaic-free). CloseMosaic < 0 keeps mosaic on.
func mosaicForEpoch(cfg Config, epoch int) float64 {
	if cfg.Mosaic <= 0 {
		return 0
	}
	if cfg.CloseMosaic >= 0 && cfg.Epochs-epoch <= cfg.CloseMosaic {
		return 0
	}
	return cfg.Mosaic
}

// NewSGD builds the trainer's SGD over the model parameters in the official
// three-group split — group 0 bias (any param named "*bias*"), group 1 the
// norm-layer weights (ultralytics Conv blocks register BN under ".bn."),
// group 2 the rest — mirroring torch build_optimizer g[2]/g[1]/g[0] (SGD
// branch): bias no decay, BN no decay, weight decay=hyp.weight_decay. Group
// 0 stays the bias group so the warmup can ramp its lr separately (torch
// _do_train). Official semantics: optim_args = {lr, momentum, nesterov:
// True} (ultralytics engine/trainer.py build_optimizer). Defaults are built
// with optim.Defaults so the set-mask carries them — struct-literal Hyper
// fields are treated as inherited and would be dropped.
func NewSGD(m Trainable, cfg Config) *optim.SGD[float32] {
	bias, bn, rest := splitParams(m)
	return optim.NewSGDGroups(
		optim.Defaults(optim.WithLR(cfg.Lr0), optim.WithMomentum(cfg.Momentum),
			optim.WithWeightDecay(cfg.WeightDecay), optim.WithNesterov(true)),
		[]optim.ParamGroup[float32]{
			optim.Group(bias, optim.WithWeightDecay(0)), // build_optimizer g[2]: bias (no decay)
			optim.Group(bn, optim.WithWeightDecay(0)),   // g[1]: norm-layer weights (no decay)
			{Params: rest}, // g[0]: weight (decay)
		})
}

// splitParams partitions the named parameters into the torch build_optimizer
// three-way split: bias (`elif "bias" in fullname`, checked first so a BN's
// own bias lands in the bias group), norm weights (ultralytics Conv blocks
// register their BatchNorm2d under the child name "bn" — name rule ".bn.";
// torch keys off isinstance(module, nn.BatchNorm2d)), and the decayed rest.
func splitParams(m Trainable) (bias, bn, rest []*gotorch.Tensor[float32]) {
	for name, p := range m.Parameters() {
		switch {
		case strings.Contains(name, "bias"):
			bias = append(bias, p)
		case strings.Contains(name, ".bn."):
			bn = append(bn, p)
		default:
			rest = append(rest, p)
		}
	}
	return bias, bn, rest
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
