package train

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/gpu"
)

// DetectionLoss is the ultralytics v8DetectionLoss (loss.py): BCE class loss
// on task-aligned soft targets, CIoU box loss and DFL distribution loss on
// the assigned foreground anchors. All differentiable pieces are composed
// from gotorch autograd ops so gradients flow into the model weights; the
// assigner runs as plain Go over detached predictions.
type DetectionLoss struct {
	nc, regMax int
	strides    []int
	boxGain    float64
	clsGain    float64
	dflGain    float64
	topk       int
	topk2      int // 0 → disabled; the one2one assigner keeps topk2 best anchors
}

// NewDetectionLoss builds the loss for a model head: class count, reg_max
// (16 → DFL, 1 → the direct-regression L1 variant) and per-level strides.
func NewDetectionLoss(nc, regMax int, strides []int) *DetectionLoss {
	return &DetectionLoss{nc: nc, regMax: regMax, strides: strides,
		boxGain: 7.5, clsGain: 0.5, dflGain: 1.5, topk: 10}
}

// tx carries a tensor-or-error through composed-op chains so the loss reads
// as math instead of an if per line.
type tx struct {
	t   *gotorch.Tensor[float32]
	err error
}

func (x tx) ok() bool { return x.err == nil && x.t != nil }

func (x tx) bind(f func(*gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error)) tx {
	if !x.ok() {
		return x
	}
	t, err := f(x.t)
	return tx{t, err}
}

func (x tx) bin(f func(a, b *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error), y tx) tx {
	if x.err != nil {
		return x
	}
	if y.err != nil {
		return y
	}
	t, err := f(x.t, y.t)
	return tx{t, err}
}

func txx(t *gotorch.Tensor[float32]) tx { return tx{t: t} }

func contigBind(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	return t.Contiguous(), nil
}

func (x tx) add(y tx) tx { return x.bin((*gotorch.Tensor[float32]).Add, y) }
func (x tx) sub(y tx) tx { return x.bin((*gotorch.Tensor[float32]).Sub, y) }
func (x tx) mul(y tx) tx { return x.bin((*gotorch.Tensor[float32]).Mul, y) }
func (x tx) div(y tx) tx { return x.bin((*gotorch.Tensor[float32]).Div, y) }
func (x tx) min(y tx) tx { return x.bin((*gotorch.Tensor[float32]).Minimum, y) }
func (x tx) max(y tx) tx { return x.bin((*gotorch.Tensor[float32]).Maximum, y) }
func (x tx) neg() tx     { return x.bind((*gotorch.Tensor[float32]).Neg) }
func (x tx) atan() tx    { return x.bind((*gotorch.Tensor[float32]).Atan) }
func (x tx) pow2() tx    { return x.mul(x) }
func (x tx) adds(s float32) tx {
	return x.bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) { return t.AddS(s) })
}
func (x tx) muls(s float32) tx {
	return x.bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) { return t.MulS(s) })
}
func (x tx) divs(s float32) tx {
	return x.bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) { return t.DivS(s) })
}
func (x tx) rsubs(s float32) tx {
	return x.bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) { return t.RsubS(s) })
}
func (x tx) clampMin(s float32) tx {
	return x.bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) { return t.ClampMin(s) })
}
func (x tx) sum() tx {
	return x.bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) { return t.Sum() })
}
func (x tx) detach() tx {
	return x.bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) { return t.Detach(), nil })
}

// hostF32 驻留感知宿主取值：GPU 训练链 loss 的 assigner/指标段按设计在
// 宿主跑（task assignment 是宿主算法），驻留张量先 Fetch。
func hostF32(t *gotorch.Tensor[float32]) []float32 {
	if t.Impl.Dev == nil {
		return t.Data()
	}
	f, err := gpu.Fetch(t)
	if err != nil {
		return nil
	}
	return f.Data()
}

func scalarOf(x tx) float64 {
	if !x.ok() {
		return 0
	}
	d := hostF32(x.t)
	if len(d) == 0 {
		return 0
	}
	return float64(d[0])
}

// Loss computes the v8 loss.
//
//	box  [b, regMax*4, A] raw distribution logits; cls [b, nc, A] raw scores;
//	shapes per-level (h, w) with sum(h*w) == A; batches per-image targets
//	(normalized xywh). Returns the detached (box, cls, dfl) items, each with
//	its gain applied, and the tracked total (sum × batch size).
func (l *DetectionLoss) Loss(box, cls *gotorch.Tensor[float32], shapes [][2]int, batches [][]Target) ([3]float64, *gotorch.Tensor[float32], error) {
	tg, err := l.AssignTargets(box, cls, shapes, batches)
	if err != nil {
		return [3]float64{}, nil, err
	}
	return l.LossTargets(box, cls, tg)
}

// lossTargets carries the assigner's outputs between the host assigner
// section and the resident loss chain (LossTargets).
type lossTargets struct {
	bs, A, P  int
	tsSum     float32
	imgsz     int
	grid      []float32 // anchor grid (constant for static shapes)
	strides   []float32 // per-anchor stride array (constant for static shapes)
	tgtScores []float32
	fgIdx     []int64
	tgtBox    []float32 // fgRows(asn.tgtBoxGrid, fgIdx)
	fgWeight  []float32
	dfl       dflSup    // zero-value on the reg_max=1 path
	ltrb      []float32 // reg_max=1 L1 targets
}

// AssignTargets runs the host-side assigner section: decode preds to host
// (2 D2H), runAssign, and pack every constant the loss chain uploads. Pure
// host compute + D2H — safe outside a CUDA Graph capture window.
func (l *DetectionLoss) AssignTargets(box, cls *gotorch.Tensor[float32], shapes [][2]int, batches [][]Target) (*lossTargets, error) {
	fail := func(err error) (*lossTargets, error) {
		return nil, fmt.Errorf("goyolo/train: %w", err)
	}
	bs := box.Shape()[0]
	A := box.Shape()[2]
	regMax := l.regMax

	grid, pix, strides := makeAnchors(shapes, l.strides)
	imgsz := shapes[0][0] * l.strides[0]

	distri := txx(box).bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
		return t.Transpose(1, 2)
	}).bind(contigBind) // [b,A,regMax*4]
	scores := txx(cls).bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
		return t.Transpose(1, 2)
	}).bind(contigBind) // [b,A,nc]
	if !distri.ok() || !scores.ok() {
		return fail(firstErr(distri.err, scores.err))
	}

	// decode → grid-unit xyxy (tracked); reg_max 1 (YOLO26) regresses the
	// ltrb distances directly, no DFL distribution
	dist := tx{}
	if regMax == 1 {
		dist = distri
	} else {
		soft := distri.bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return t.Reshape(bs, A, 4, regMax)
		}).bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return t.Softmax(3)
		})
		proj, err := gotorch.Arange[float32](0, float32(regMax), 1)
		if err != nil {
			return fail(err)
		}
		projCol, err := proj.Reshape(regMax, 1)
		if err != nil {
			return fail(err)
		}
		dist = soft.bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return t.MatMul(projCol)
		}).bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return t.Reshape(bs, A, 4)
		})
	}
	if !dist.ok() {
		return fail(dist.err)
	}
	ancT, err := gotorch.TensorFrom(grid, []int{1, A, 2})
	if err != nil {
		return fail(err)
	}
	chunks, err := dist.t.Chunk(2, 2) // lt, rb [b,A,2]
	if err != nil {
		return fail(err)
	}
	x1y1 := txx(ancT).sub(txx(chunks[0])) // anchor − lt (broadcast)
	x2y2 := txx(ancT).add(txx(chunks[1])) // anchor + rb
	if !x1y1.ok() || !x2y2.ok() {
		return fail(firstErr(x1y1.err, x2y2.err))
	}
	pbCat, err := x1y1.t.Cat([]*gotorch.Tensor[float32]{x2y2.t}, 2)
	if err != nil {
		return fail(err)
	}
	predBoxes := txx(pbCat) // [b,A,4] grid-unit xyxy

	sig := scores.bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
		return t.Sigmoid()
	})
	if !sig.ok() {
		return fail(sig.err)
	}
	// assigner inputs are pixel-space (torch: pred_bboxes * stride_tensor)
	pbd := hostF32(predBoxes.t)
	pdPix := make([]float32, len(pbd))
	for i := range bs {
		for k := range A {
			s := strides[k]
			dst := pdPix[(i*A+k)*4:]
			src := pbd[(i*A+k)*4 : (i*A+k)*4+4]
			dst[0], dst[1], dst[2], dst[3] = src[0]*s, src[1]*s, src[2]*s, src[3]*s
		}
	}
	asn := runAssign(batches, hostF32(sig.t), pdPix, pix, strides, A, l.nc, l.topk, l.topk2, imgsz)
	P := len(asn.fgIdx)
	s := float32(0)
	for _, v := range asn.tgtScores {
		s += v
	}
	tg := &lossTargets{
		bs: bs, A: A, P: P,
		tsSum:     float32(math.Max(float64(s), 1)),
		imgsz:     imgsz,
		grid:      grid,
		strides:   strides,
		tgtScores: asn.tgtScores,
		fgIdx:     int64Slice(asn.fgIdx),
		tgtBox:    fgRows(asn.tgtBoxGrid, asn.fgIdx),
		fgWeight:  asn.fgWeight,
	}
	if P > 0 && regMax != 1 {
		tg.dfl = dflTargets(grid, asn.tgtBoxGrid, asn.fgIdx, A, regMax)
	}
	if P > 0 && regMax == 1 {
		tg.ltrb = ltrbTargets(grid, asn.tgtBoxGrid, asn.fgIdx, A)
	}
	return tg, nil
}

// LossTargets runs the resident loss chain from pre-assigned targets (the
// graphable half of Loss; tg blobs must keep shape across steps for the
// CUDA Graph replay to stay valid).
func (l *DetectionLoss) LossTargets(box, cls *gotorch.Tensor[float32], tg *lossTargets) ([3]float64, *gotorch.Tensor[float32], error) {
	fail := func(err error) ([3]float64, *gotorch.Tensor[float32], error) {
		return [3]float64{}, nil, fmt.Errorf("goyolo/train: %w", err)
	}
	bs, A, regMax := tg.bs, tg.A, l.regMax
	grid := tg.grid
	P, tsSum := tg.P, tg.tsSum

	distri := txx(box).bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
		return t.Transpose(1, 2)
	}).bind(contigBind) // [b,A,regMax*4]
	scores := txx(cls).bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
		return t.Transpose(1, 2)
	}).bind(contigBind) // [b,A,nc]
	if !distri.ok() || !scores.ok() {
		return fail(firstErr(distri.err, scores.err))
	}

	// decode → grid-unit xyxy (tracked)
	dist := tx{}
	if regMax == 1 {
		dist = distri
	} else {
		soft := distri.bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return t.Reshape(bs, A, 4, regMax)
		}).bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return t.Softmax(3)
		})
		proj, err := gotorch.Arange[float32](0, float32(regMax), 1)
		if err != nil {
			return fail(err)
		}
		projCol, err := proj.Reshape(regMax, 1)
		if err != nil {
			return fail(err)
		}
		dist = soft.bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return t.MatMul(projCol)
		}).bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return t.Reshape(bs, A, 4)
		})
	}
	if !dist.ok() {
		return fail(dist.err)
	}
	ancT, err := gotorch.TensorFrom(grid, []int{1, A, 2})
	if err != nil {
		return fail(err)
	}
	chunks, err := dist.t.Chunk(2, 2) // lt, rb [b,A,2]
	if err != nil {
		return fail(err)
	}
	x1y1 := txx(ancT).sub(txx(chunks[0])) // anchor − lt (broadcast)
	x2y2 := txx(ancT).add(txx(chunks[1])) // anchor + rb
	if !x1y1.ok() || !x2y2.ok() {
		return fail(firstErr(x1y1.err, x2y2.err))
	}
	pbCat, err := x1y1.t.Cat([]*gotorch.Tensor[float32]{x2y2.t}, 2)
	if err != nil {
		return fail(err)
	}
	predBoxes := txx(pbCat) // [b,A,4] grid-unit xyxy

	targetT, err := gotorch.TensorFrom(tg.tgtScores, []int{bs, A, l.nc})
	if err != nil {
		return fail(err)
	}
	clsLoss := txx(scores.t).bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
		return gotorch.BceWithLogitsLoss(t, targetT, gotorch.ReduceNone)
	}).sum().divs(tsSum).muls(float32(l.clsGain))
	if !clsLoss.ok() {
		return fail(clsLoss.err)
	}

	// empty foreground: torch sums over zero elements → 0 (tracked zero so
	// the backward graph still terminates at the model weights)
	zero := tx{}
	boxLoss, dflLoss := zero, zero
	if P == 0 {
		z, err := gotorch.Zeros[float32]()
		if err != nil {
			return fail(err)
		}
		boxLoss, dflLoss = txx(z), txx(z)
	} else {
		fgIdxT, err := gotorch.TensorFrom(tg.fgIdx, []int{P})
		if err != nil {
			return fail(err)
		}
		pdFg := distri.bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return t.Reshape(bs*A, regMax*4)
		}).bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return gotorch.IndexSelect(t, 0, fgIdxT)
		})
		pbFg := predBoxes.bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return t.Reshape(bs*A, 4)
		}).bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return gotorch.IndexSelect(t, 0, fgIdxT)
		})
		if !pdFg.ok() || !pbFg.ok() {
			return fail(firstErr(pdFg.err, pbFg.err))
		}
		tbT, err := gotorch.TensorFrom(tg.tgtBox, []int{P, 4})
		if err != nil {
			return fail(err)
		}
		wT, err := gotorch.TensorFrom(tg.fgWeight, []int{P, 1})
		if err != nil {
			return fail(err)
		}

		// CIoU (bbox_iou xywh=False, CIoU=True; torch eps 1e-7)
		e := float32(1e-7)
		chunks4 := func(t *gotorch.Tensor[float32]) []tx {
			parts, err := t.Chunk(4, 1)
			out := make([]tx, len(parts))
			for i, p := range parts {
				out[i] = tx{t: p, err: err}
			}
			return out
		}
		b1, b2 := chunks4(pbFg.t), chunks4(tbT)
		w1 := b1[2].sub(b1[0]).adds(e)
		h1 := b1[3].sub(b1[1]).adds(e)
		w2 := b2[2].sub(b2[0]).adds(e)
		h2 := b2[3].sub(b2[1]).adds(e)
		inter := b1[2].min(b2[2]).sub(b1[0].max(b2[0])).clampMin(0).
			mul(b1[3].min(b2[3]).sub(b1[1].max(b2[1])).clampMin(0))
		iou := inter.div(w1.mul(h1).add(w2.mul(h2)).sub(inter).adds(e))
		cw := b1[2].max(b2[2]).sub(b1[0].min(b2[0]))
		chh := b1[3].max(b2[3]).sub(b1[1].min(b2[1]))
		c2 := cw.mul(cw).add(chh.mul(chh)).adds(e)
		rho2 := b2[0].add(b2[2]).sub(b1[0].add(b1[2])).pow2().
			add(b2[1].add(b2[3]).sub(b1[1].add(b1[3])).pow2()).divs(4)
		pi2 := float32(4 / (math.Pi * math.Pi))
		v := w2.div(h2).atan().sub(w1.div(h1).atan()).pow2().muls(pi2)
		alpha := v.div(iou.rsubs(1).add(v).adds(e)).detach()
		ciou := iou.sub(rho2.div(c2)).sub(v.mul(alpha))

		liou := ciou.rsubs(1).mul(txx(wT)).sum().divs(tsSum).muls(float32(l.boxGain))
		if !liou.ok() {
			return fail(liou.err)
		}
		boxLoss = liou

		if regMax == 1 {
			// BboxLoss L1 variant (reg_max=1): |pred−target|·stride/imgsz,
			// mean over the 4 distances, weighted sum — lands in the dfl slot
			tbL, err := gotorch.TensorFrom(tg.ltrb, []int{P, 4})
			if err != nil {
				return fail(err)
			}
			diff := pdFg.sub(txx(tbL))
			if !diff.ok() {
				return fail(diff.err)
			}
			scale := make([]float32, P)
			for i := range P {
				scale[i] = tg.strides[int(tg.fgIdx[i])%A] / float32(tg.imgsz)
			}
			scaleT, err := gotorch.TensorFrom(scale, []int{P, 1})
			if err != nil {
				return fail(err)
			}
			l1 := diff.mul(txx(scaleT)).bind((*gotorch.Tensor[float32]).Abs).
				bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
					return t.Mean(-1)
				}).bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
				return t.Reshape(P, 1)
			}).mul(txx(wT)).sum().divs(tsSum).muls(float32(l.dflGain))
			if !l1.ok() {
				return fail(l1.err)
			}
			boxLoss = liou
			dflLoss = l1
			// fall through to the total below — skip the DFL block
			total := boxLoss.add(clsLoss).add(dflLoss).muls(float32(bs))
			if !total.ok() {
				return fail(total.err)
			}
			items := [3]float64{scalarOf(boxLoss), scalarOf(clsLoss), scalarOf(dflLoss)}
			return items, total.t, nil
		}

		// DFL (DFLoss.__call__): ltrb clamp [0, regMax−1−0.01], two-bin
		// gather on log-softmax, weighted mean
		tlT, err := gotorch.TensorFrom(tg.dfl.tl, []int{P * 4, 1})
		if err != nil {
			return fail(err)
		}
		trT, err := gotorch.TensorFrom(tg.dfl.tr, []int{P * 4, 1})
		if err != nil {
			return fail(err)
		}
		logp := pdFg.bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return t.Reshape(P*4, regMax)
		}).bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return t.LogSoftmax(1)
		})
		if !logp.ok() {
			return fail(logp.err)
		}
		gtl := logp.bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return gotorch.Gather(t, 1, tlT)
		}).bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return t.Reshape(P, 4)
		})
		gtr := logp.bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return gotorch.Gather(t, 1, trT)
		}).bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return t.Reshape(P, 4)
		})
		if !gtl.ok() || !gtr.ok() {
			return fail(firstErr(gtl.err, gtr.err))
		}
		wlT, err := gotorch.TensorFrom(tg.dfl.wl, []int{P, 4})
		if err != nil {
			return fail(err)
		}
		wrT, err := gotorch.TensorFrom(tg.dfl.wr, []int{P, 4})
		if err != nil {
			return fail(err)
		}
		dfl := gtl.mul(txx(wlT)).add(gtr.mul(txx(wrT))).neg().
			bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
				return t.Mean(-1)
			}).bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return t.Reshape(P, 1)
		}).mul(txx(wT)).sum().divs(tsSum).muls(float32(l.dflGain))
		if !dfl.ok() {
			return fail(dfl.err)
		}
		dflLoss = dfl
	}

	total := boxLoss.add(clsLoss).add(dflLoss).muls(float32(bs))
	if !total.ok() {
		return fail(total.err)
	}
	items := [3]float64{scalarOf(boxLoss), scalarOf(clsLoss), scalarOf(dflLoss)}
	return items, total.t, nil
}

// PCap is the fixed foreground-anchor capacity of the CUDA Graph path:
// fg rows pad to PCap with index 0 / zero weight — zero-weight rows add
// nothing to the loss or its gradients, so padded replays match the
// variable-P eager path to the sum (gather idx 0 is a valid row). Sized
// above every observed batch (10 candidates × ~70 instances).
const PCap = 2048

// LossResident is the graphable loss state: every host constant the chain
// consumes lives in pre-uploaded device buffers with stable pointers
// (replay updates them via H2D outside the capture window).
type LossResident struct {
	ancT   *gotorch.Tensor[float32] // [1,A,2] anchors (constant per shape)
	tgtT   *gotorch.Tensor[float32] // [bs,A,nc] soft cls targets
	fgIdxT *gpu.IndexIdx            // [PCap] fg anchor indices (idx 0 pad)
	tbT    *gotorch.Tensor[float32] // [PCap,4] fg gt boxes (0 pad)
	wT     *gotorch.Tensor[float32] // [PCap,1] fg weights (0 pad)
	bins   *gpu.BinWeights          // DFL tl/tr idx + wl/wr weights
	scaleT *gotorch.Tensor[float32] // [PCap,1] reg_max=1 stride/imgsz
	ltrbT  *gotorch.Tensor[float32] // [PCap,4] reg_max=1 L1 targets

	P, bs, A int
	tsSum    float32
	grid     []float32
	strides  []float32
	imgsz    int
	regMax   int
}

// NewLossResident allocates the graph-stable target buffers from the first
// assigned batch (call once; then UpdateTargets per step). Shapes freeze
// here — the CUDA Graph replay contract is static shape.
func (l *DetectionLoss) NewLossResident(box, cls *gotorch.Tensor[float32], shapes [][2]int, batches [][]Target) (*LossResident, error) {
	tg, err := l.AssignTargets(box, cls, shapes, batches)
	if err != nil {
		return nil, err
	}
	if tg.P > PCap {
		return nil, fmt.Errorf("goyolo/train: fg anchors %d exceed graph PCap %d", tg.P, PCap)
	}
	r := &LossResident{P: tg.P, bs: tg.bs, A: tg.A, tsSum: tg.tsSum,
		grid: tg.grid, strides: tg.strides, imgsz: tg.imgsz, regMax: l.regMax}
	r.ancT, err = gpuUploadF32(tg.grid, []int{1, tg.A, 2})
	if err != nil {
		return nil, err
	}
	r.tgtT, err = gpuUploadF32(tg.tgtScores, []int{tg.bs, tg.A, l.nc})
	if err != nil {
		return nil, err
	}
	r.fgIdxT, err = gpu.PackIndexIdx(padIdx(tg.fgIdx, tg.P))
	if err != nil {
		return nil, err
	}
	r.tbT, err = gpuUploadF32(pad4(tg.tgtBox, tg.P), []int{PCap, 4})
	if err != nil {
		return nil, err
	}
	r.wT, err = gpuUploadF32(padW(tg.fgWeight, tg.P), []int{PCap, 1})
	if err != nil {
		return nil, err
	}
	if l.regMax == 1 {
		scale := make([]float32, PCap)
		for i := range PCap {
			k := 0
			if i < tg.P {
				k = int(tg.fgIdx[i]) % tg.A
			}
			scale[i] = tg.strides[k] / float32(tg.imgsz)
		}
		r.scaleT, err = gpuUploadF32(scale, []int{PCap, 1})
		if err != nil {
			return nil, err
		}
		r.ltrbT, err = gpuUploadF32(pad4(tg.ltrb, tg.P), []int{PCap, 4})
		if err != nil {
			return nil, err
		}
		return r, nil
	}
	tl := make([]int64, PCap*4)
	tr := make([]int64, PCap*4)
	wl := make([]float32, PCap*4)
	wr := make([]float32, PCap*4)
	copy(tl, tg.dfl.tl)
	copy(tr, tg.dfl.tr)
	copy(wl, tg.dfl.wl)
	copy(wr, tg.dfl.wr)
	tlIdx, err := gpu.PackIndexIdx(tl)
	if err != nil {
		return nil, err
	}
	trIdx, err := gpu.PackIndexIdx(tr)
	if err != nil {
		return nil, err
	}
	wlT, err := gpuUploadF32(wl, []int{PCap * 4})
	if err != nil {
		return nil, err
	}
	wrT, err := gpuUploadF32(wr, []int{PCap * 4})
	if err != nil {
		return nil, err
	}
	r.bins = &gpu.BinWeights{TL: tlIdx, TR: trIdx, WL: wlT, WR: wrT}
	return r, nil
}

// UpdateTargets refreshes the resident buffers with this step's assigner
// output (H2D per buffer, outside any capture window; same pointers).
func (l *DetectionLoss) UpdateTargets(r *LossResident, box, cls *gotorch.Tensor[float32], shapes [][2]int, batches [][]Target) error {
	tg, err := l.AssignTargets(box, cls, shapes, batches)
	if err != nil {
		return err
	}
	if tg.P > PCap {
		return fmt.Errorf("goyolo/train: fg anchors %d exceed graph PCap %d", tg.P, PCap)
	}
	r.P, r.tsSum = tg.P, tg.tsSum
	if err := gpu.WriteF32(r.tgtT, tg.tgtScores); err != nil {
		return err
	}
	if err := r.fgIdxT.Update(padIdx(tg.fgIdx, tg.P)); err != nil {
		return err
	}
	if err := gpu.WriteF32(r.tbT, pad4(tg.tgtBox, tg.P)); err != nil {
		return err
	}
	if err := gpu.WriteF32(r.wT, padW(tg.fgWeight, tg.P)); err != nil {
		return err
	}
	if l.regMax == 1 {
		scale := make([]float32, PCap)
		for i := range PCap {
			k := 0
			if i < tg.P {
				k = int(tg.fgIdx[i]) % tg.A
			}
			scale[i] = tg.strides[k] / float32(tg.imgsz)
		}
		if err := gpu.WriteF32(r.scaleT, scale); err != nil {
			return err
		}
		return gpu.WriteF32(r.ltrbT, pad4(tg.ltrb, tg.P))
	}
	tl := make([]int64, PCap*4)
	tr := make([]int64, PCap*4)
	wl := make([]float32, PCap*4)
	wr := make([]float32, PCap*4)
	copy(tl, tg.dfl.tl)
	copy(tr, tg.dfl.tr)
	copy(wl, tg.dfl.wl)
	copy(wr, tg.dfl.wr)
	if err := r.bins.TL.Update(tl); err != nil {
		return err
	}
	if err := r.bins.TR.Update(tr); err != nil {
		return err
	}
	if err := gpu.WriteF32(r.bins.WL, wl); err != nil {
		return err
	}
	return gpu.WriteF32(r.bins.WR, wr)
}

// padIdx/pad4/padW zero-fill the fg blobs to the fixed PCap capacity
// (index 0 / weight 0 pads are loss- and gradient-neutral).
func padIdx(idx []int64, p int) []int64 {
	out := make([]int64, PCap)
	copy(out, idx)
	return out
}

func pad4(rows []float32, p int) []float32 {
	out := make([]float32, PCap*4)
	copy(out, rows)
	return out
}

func padW(w []float32, p int) []float32 {
	out := make([]float32, PCap)
	copy(out, w)
	return out
}

// gpuUploadF32 allocates a resident buffer from host data (plain H2D).
func gpuUploadF32(data []float32, shape []int) (*gotorch.Tensor[float32], error) {
	t, err := gotorch.TensorFrom(data, shape)
	if err != nil {
		return nil, err
	}
	return gpu.Resident(t)
}

// LossFromResident is the graphable loss chain: everything resident, no
// H2D inside (CUDA Graph capture-safe given resident targets). Items read
// the caller-fetched scalars after replay; here they are read via Fetch
// (windows 外的 D2H) when report=true.
func (l *DetectionLoss) LossFromResident(box, cls *gotorch.Tensor[float32], r *LossResident) (*gotorch.Tensor[float32], error) {
	fail := func(err error) (*gotorch.Tensor[float32], error) {
		return nil, fmt.Errorf("goyolo/train: %w", err)
	}
	bs, A, regMax := r.bs, r.A, r.regMax
	tsSum := r.tsSum

	distri := txx(box).bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
		return t.Transpose(1, 2)
	}).bind(contigBind) // [b,A,regMax*4]
	scores := txx(cls).bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
		return t.Transpose(1, 2)
	}).bind(contigBind) // [b,A,nc]
	if !distri.ok() || !scores.ok() {
		return fail(firstErr(distri.err, scores.err))
	}
	ancT := r.ancT

	// decode → grid-unit xyxy (tracked)
	dist := tx{}
	if regMax == 1 {
		dist = distri
	} else {
		soft := distri.bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return t.Reshape(bs, A, 4, regMax)
		}).bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return t.Softmax(3)
		})
		proj, err := gotorch.Arange[float32](0, float32(regMax), 1)
		if err != nil {
			return fail(err)
		}
		projCol, err := proj.Reshape(regMax, 1)
		if err != nil {
			return fail(err)
		}
		dist = soft.bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return t.MatMul(projCol)
		}).bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return t.Reshape(bs, A, 4)
		})
	}
	if !dist.ok() {
		return fail(dist.err)
	}
	chunks, err := dist.t.Chunk(2, 2) // lt, rb [b,A,2]
	if err != nil {
		return fail(err)
	}
	x1y1 := txx(ancT).sub(txx(chunks[0])) // anchor − lt (broadcast)
	x2y2 := txx(ancT).add(txx(chunks[1])) // anchor + rb
	if !x1y1.ok() || !x2y2.ok() {
		return fail(firstErr(x1y1.err, x2y2.err))
	}
	pbCat, err := x1y1.t.Cat([]*gotorch.Tensor[float32]{x2y2.t}, 2)
	if err != nil {
		return fail(err)
	}
	predBoxes := txx(pbCat) // [b,A,4] grid-unit xyxy

	clsLoss := txx(scores.t).bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
		return gotorch.BceWithLogitsLoss(t, r.tgtT, gotorch.ReduceNone)
	}).sum().divs(tsSum).muls(float32(l.clsGain))
	if !clsLoss.ok() {
		return fail(clsLoss.err)
	}

	pdFg := distri.bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
		return t.Reshape(bs*A, regMax*4)
	}).bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
		return gpu.IndexSelectFlat(t, r.fgIdxT)
	})
	pbFg := predBoxes.bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
		return t.Reshape(bs*A, 4)
	}).bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
		return gpu.IndexSelectFlat(t, r.fgIdxT)
	})
	if !pdFg.ok() || !pbFg.ok() {
		return fail(firstErr(pdFg.err, pbFg.err))
	}

	// CIoU (bbox_iou xywh=False, CIoU=True; torch eps 1e-7)
	e := float32(1e-7)
	chunks4 := func(t *gotorch.Tensor[float32]) []tx {
		parts, err := t.Chunk(4, 1)
		out := make([]tx, len(parts))
		for i, p := range parts {
			out[i] = tx{t: p, err: err}
		}
		return out
	}
	b1, b2 := chunks4(pbFg.t), chunks4(r.tbT)
	w1 := b1[2].sub(b1[0]).adds(e)
	h1 := b1[3].sub(b1[1]).adds(e)
	w2 := b2[2].sub(b2[0]).adds(e)
	h2 := b2[3].sub(b2[1]).adds(e)
	inter := b1[2].min(b2[2]).sub(b1[0].max(b2[0])).clampMin(0).
		mul(b1[3].min(b2[3]).sub(b1[1].max(b2[1])).clampMin(0))
	iou := inter.div(w1.mul(h1).add(w2.mul(h2)).sub(inter).adds(e))
	cw := b1[2].max(b2[2]).sub(b1[0].min(b2[0]))
	chh := b1[3].max(b2[3]).sub(b1[1].min(b2[1]))
	c2 := cw.mul(cw).add(chh.mul(chh)).adds(e)
	rho2 := b2[0].add(b2[2]).sub(b1[0].add(b1[2])).pow2().
		add(b2[1].add(b2[3]).sub(b1[1].add(b1[3])).pow2()).divs(4)
	pi2 := float32(4 / (math.Pi * math.Pi))
	v := w2.div(h2).atan().sub(w1.div(h1).atan()).pow2().muls(pi2)
	alpha := v.div(iou.rsubs(1).add(v).adds(e)).detach()
	ciou := iou.sub(rho2.div(c2)).sub(v.mul(alpha))

	liou := ciou.rsubs(1).mul(txx(r.wT)).sum().divs(tsSum).muls(float32(l.boxGain))
	if !liou.ok() {
		return fail(liou.err)
	}
	boxLoss := liou

	var dflLoss tx
	if regMax == 1 {
		// BboxLoss L1 variant (reg_max=1): |pred−target|·stride/imgsz
		diff := pdFg.sub(txx(r.ltrbT))
		if !diff.ok() {
			return fail(diff.err)
		}
		l1 := diff.mul(txx(r.scaleT)).bind((*gotorch.Tensor[float32]).Abs).
			bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
				return t.Mean(-1)
			}).bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return t.Reshape(PCap, 1)
		}).mul(txx(r.wT)).sum().divs(tsSum).muls(float32(l.dflGain))
		if !l1.ok() {
			return fail(l1.err)
		}
		dflLoss = l1
	} else {
		// DFL (DFLoss.__call__): ltrb clamp, two-bin gather, weighted mean.
		// Gather 走驻留索引内核（CUDA Graph 捕获窗内零 H2D）；数学语义同
		// gtl = wl·logp[tl]、gtr = wr·logp[tr] 逐行两桶插值。
		logp := pdFg.bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return t.Reshape(PCap*4, regMax)
		}).bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return t.LogSoftmax(1)
		})
		if !logp.ok() {
			return fail(logp.err)
		}
		var gt *gotorch.Tensor[float32]
		gt, err = gpu.DFLGather(logp.t, r.bins, regMax)
		if err != nil {
			return fail(err)
		}
		dfl := txx(gt).bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return t.Neg()
		}).bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return t.Reshape(PCap, 4)
		}).bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return t.Mean(-1)
		}).bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return t.Reshape(PCap, 1)
		}).mul(txx(r.wT)).sum().divs(tsSum).muls(float32(l.dflGain))
		if !dfl.ok() {
			return fail(dfl.err)
		}
		dflLoss = dfl
	}

	total := boxLoss.add(clsLoss).add(dflLoss).muls(float32(bs))
	if !total.ok() {
		return fail(total.err)
	}
	return total.t, nil
}

// ItemsFrom reads the three detached loss scalars after a graph replay:
// box/cls/dfl from the eager-side totals of the resident chain. In the
// graph path the three items are not separate arena outputs — the caller
// reads them from a second tiny graph-free total or reports the combined
// total; the trainer log uses total = box+cls+dfl.
func (l *DetectionLoss) ItemsFrom(box, cls *gotorch.Tensor[float32], r *LossResident) [3]float64 {
	// 图路径不拆三项（三项标量各自 Fetch 需要 3 次 D2H/步）：返回 0 占位，
	// 训练日志在图路径只报 total。如需逐项诊断，走 eager Loss。
	return [3]float64{}
}

// SetTopk overrides the assigner candidate counts — the end-to-end one2one
// branch trains with topk=7, topk2=1 (torch E2ELoss).
func (l *DetectionLoss) SetTopk(topk, topk2 int) {
	l.topk, l.topk2 = topk, topk2
}

func firstErr(errs ...error) error {
	for _, e := range errs {
		if e != nil {
			return e
		}
	}
	return nil
}

func int64Slice(s []int32) []int64 {
	out := make([]int64, len(s))
	for i, v := range s {
		out[i] = int64(v)
	}
	return out
}

// fgRows picks the 4-column rows of batch-flattened fg anchors.
func fgRows(rows []float32, fg []int32) []float32 {
	out := make([]float32, 0, len(fg)*4)
	for _, f := range fg {
		p := int(f) * 4
		out = append(out, rows[p:p+4]...)
	}
	return out
}

// ltrbTargets computes the raw grid-unit ltrb distances (no clamp — the
// reg_max=1 L1 variant regresses negative distances for anchors outside).
func ltrbTargets(gridAnc, boxGrid []float32, fgIdx []int32, aCount int) []float32 {
	out := make([]float32, 0, len(fgIdx)*4)
	for _, f := range fgIdx {
		p := int(f)
		a := p % aCount
		ax, ay := gridAnc[a*2], gridAnc[a*2+1]
		x1, y1, x2, y2 := boxGrid[p*4], boxGrid[p*4+1], boxGrid[p*4+2], boxGrid[p*4+3]
		out = append(out, ax-x1, ay-y1, x2-ax, y2-ay)
	}
	return out
}

// dflSup carries the DFL supervision constants (no gradient).
type dflSup struct {
	tl, tr []int64
	wl, wr []float32
}

// dflTargets computes DFLoss targets: ltrb distances of the assigned gt
// boxes from their anchors in grid units, clamped to [0, regMax−1−0.01],
// split into left/right bins with linear weights. fgIdx are batch-flattened
// (b*A+a); the anchor array is per-image [A,2].
func dflTargets(gridAnc, boxGrid []float32, fgIdx []int32, aCount, regMax int) dflSup {
	P := len(fgIdx)
	sup := dflSup{
		tl: make([]int64, 0, P*4),
		tr: make([]int64, 0, P*4),
		wl: make([]float32, 0, P*4),
		wr: make([]float32, 0, P*4),
	}
	hi := float32(regMax-1) - 0.01
	for _, f := range fgIdx {
		p := int(f)
		a := p % aCount
		ax, ay := gridAnc[a*2], gridAnc[a*2+1]
		x1, y1, x2, y2 := boxGrid[p*4], boxGrid[p*4+1], boxGrid[p*4+2], boxGrid[p*4+3]
		for _, d := range [4]float32{ax - x1, ay - y1, x2 - ax, y2 - ay} {
			t := min(max(d, 0), hi)
			tl := int64(t)
			sup.tl = append(sup.tl, tl)
			sup.tr = append(sup.tr, tl+1)
			sup.wl = append(sup.wl, float32(tl+1)-t)
			sup.wr = append(sup.wr, 1-(float32(tl+1)-t))
		}
	}
	return sup
}

// makeAnchors builds make_anchors' outputs for the level shapes: grid-unit
// centers [A,2] (x,y per row), pixel centers [A,2], per-anchor strides [A].
func makeAnchors(shapes [][2]int, strides []int) (grid, pixel, stride []float32) {
	total := 0
	for _, s := range shapes {
		total += s[0] * s[1]
	}
	grid = make([]float32, 0, total*2)
	pixel = make([]float32, 0, total*2)
	stride = make([]float32, 0, total)
	for li, s := range shapes {
		h, w := s[0], s[1]
		st := float32(strides[li])
		for y := range h {
			for x := range w {
				grid = append(grid, float32(x)+0.5, float32(y)+0.5)
				pixel = append(pixel, (float32(x)+0.5)*st, (float32(y)+0.5)*st)
				stride = append(stride, st)
			}
		}
	}
	return grid, pixel, stride
}
