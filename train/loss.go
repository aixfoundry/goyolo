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
	fail := func(err error) ([3]float64, *gotorch.Tensor[float32], error) {
		return [3]float64{}, nil, fmt.Errorf("goyolo/train: %w", err)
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
	tsSum := float32(math.Max(float64(s), 1))

	targetT, err := gotorch.TensorFrom(asn.tgtScores, []int{bs, A, l.nc})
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
		fgIdxT, err := gotorch.TensorFrom(int64Slice(asn.fgIdx), []int{P})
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
		tbT, err := gotorch.TensorFrom(fgRows(asn.tgtBoxGrid, asn.fgIdx), []int{P, 4})
		if err != nil {
			return fail(err)
		}
		wT, err := gotorch.TensorFrom(asn.fgWeight, []int{P, 1})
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
			ltrb := ltrbTargets(grid, asn.tgtBoxGrid, asn.fgIdx, A)
			tbL, err := gotorch.TensorFrom(ltrb, []int{P, 4})
			if err != nil {
				return fail(err)
			}
			diff := pdFg.sub(txx(tbL))
			if !diff.ok() {
				return fail(diff.err)
			}
			scale := make([]float32, P)
			for i := range P {
				scale[i] = strides[int(asn.fgIdx[i])%A] / float32(imgsz)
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
		sup := dflTargets(grid, asn.tgtBoxGrid, asn.fgIdx, A, regMax)
		tlT, err := gotorch.TensorFrom(sup.tl, []int{P * 4, 1})
		if err != nil {
			return fail(err)
		}
		trT, err := gotorch.TensorFrom(sup.tr, []int{P * 4, 1})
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
		wlT, err := gotorch.TensorFrom(sup.wl, []int{P, 4})
		if err != nil {
			return fail(err)
		}
		wrT, err := gotorch.TensorFrom(sup.wr, []int{P, 4})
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
