package train

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"

	"github.com/aixfoundry/goyolo"
)

// V7Loss is the YOLOv7 ComputeLoss (utils/loss.py:422) transcribed with
// gotorch autograd — a fully differentiable torch loss (no darknet-style
// hand gradients). Per level: build_targets matches every anchor whose
// whole-ratio max(r, 1/r) < anchor_t across the 5 coarse-offset cells,
// lbox = mean(1 − CIoU) over assigned targets (pxy = sigmoid·2−0.5, pwh =
// (sigmoid·2)²·anchor), tobj carries the detached IoU at assigned cells and
// 0 elsewhere with lobj = BCEWithLogits(all cells)·balance, lcls =
// BCEWithLogits(assigned class logits, smooth_BCE(0) one-hot); the total is
// (lbox·box + lcls·cls + lobj·obj)·bs with the yolov7 hyp (0.05 / 0.3 /
// 0.7) and balance [4, 1, 0.4]. Duplicate (cell, anchor) assignments are
// kept, matching torch.
type V7Loss struct {
	NC            int
	Strides       []int
	Anchors       [][][]float64 // [level][3][2], grid units
	Box, Cls, Obj float64
	Balance       []float64
	AnchorT       float64
	ImgW, ImgH    int
}

// NewV7Loss builds the loss for yolov7.yaml (80 classes, strides 8/16/32,
// hyp box .05 / cls .3 / obj .7, anchor_t 4, balance [4, 1, 0.4]).
func NewV7Loss(anchors [][][]float64, nc, imgW, imgH int) *V7Loss {
	return &V7Loss{
		NC: nc, Strides: []int{8, 16, 32}, Anchors: anchors,
		Box: 0.05, Cls: 0.3, Obj: 0.7,
		Balance: []float64{4.0, 1.0, 0.4}, AnchorT: 4.0,
		ImgW: imgW, ImgH: imgH,
	}
}

// v7asgn is one build_targets assignment at one level.
type v7asgn struct {
	b, a, gi, gj, cls int
	cx, cy, tw, th    float64 // grid-space targets (fractional center, wh)
	aw, ah            float64 // anchor wh (grid units)
}

// buildTargets transcribes build_targets for one level: anchor matching by
// wh ratio, then the 5-offset scheme with g = 0.5 (torch stacks the 5
// combinations and keeps them via per-dimension flags).
func (l *V7Loss) buildTargets(lvl int, batches [][]Target) []v7asgn {
	w := l.ImgW / l.Strides[lvl]
	hh := l.ImgH / l.Strides[lvl]
	var out []v7asgn
	for b, ts := range batches {
		for _, t := range ts {
			gx, gy := float64(t.X)*float64(w), float64(t.Y)*float64(hh)
			gw, gh := float64(t.W)*float64(w), float64(t.H)*float64(hh)
			for a := range 3 {
				aw, ah := l.Anchors[lvl][a][0], l.Anchors[lvl][a][1]
				rw, rh := gw/aw, gh/ah
				r := math.Max(rw, 1/rw)
				if q := 1 / rh; q > r {
					r = q
				}
				if rh > r {
					r = rh
				}
				if r >= l.AnchorT {
					continue
				}
				fx, fy := gx-math.Floor(gx), gy-math.Floor(gy)
				gxi, gyi := float64(w)-gx, float64(hh)-gy
				// the 5 fixed candidates, each kept by its own flag:
				// (0,0) always; (−½,0)/(+½,0) by the x flags; (0,−½)/(0,+½)
				// by the y flags (torch never mixes x and y offsets)
				type cand struct {
					dx, dy float64
					ok     bool
				}
				cands := []cand{{0, 0, true}}
				if fx < 0.5 && gx > 1 {
					cands = append(cands, cand{-0.5, 0, true})
				}
				if fy < 0.5 && gy > 1 {
					cands = append(cands, cand{0, -0.5, true})
				}
				if math.Mod(gxi, 1) < 0.5 && gxi > 1 {
					cands = append(cands, cand{0.5, 0, true})
				}
				if math.Mod(gyi, 1) < 0.5 && gyi > 1 {
					cands = append(cands, cand{0, 0.5, true})
				}
				for _, c := range cands {
					gijx := int(gx - c.dx)
					gijy := int(gy - c.dy)
					out = append(out, v7asgn{
						b: b, a: a, gi: gijx, gj: gijy, cls: int(t.Cls),
						cx: gx - c.dx - float64(gijx), cy: gy - c.dy - float64(gijy),
						tw: gw, th: gh, aw: aw, ah: ah,
					})
				}
			}
		}
	}
	// gj.clamp_(0, H−1), gi.clamp_(0, W−1)
	for k := range out {
		out[k].gi = min(max(out[k].gi, 0), w-1)
		out[k].gj = min(max(out[k].gj, 0), hh-1)
	}
	return out
}

// Loss computes the v7 loss over the three raw IDetect feature maps
// (strides 8/16/32 order). Returns the scaled (box, obj, cls) sums — in
// torch's return order — and the tracked total.
func (l *V7Loss) Loss(raws []*gotorch.Tensor[float32], batches [][]Target) ([3]float64, *gotorch.Tensor[float32], error) {
	fail := func(err error) ([3]float64, *gotorch.Tensor[float32], error) {
		return [3]float64{}, nil, fmt.Errorf("goyolo/train: %w", err)
	}
	if len(raws) != len(l.Strides) {
		return fail(fmt.Errorf("v7: %d head outputs, want %d", len(raws), len(l.Strides)))
	}
	bs := float32(len(batches))
	var lb, lc, lo *gotorch.Tensor[float32]
	for lvl, raw := range raws {
		w := l.ImgW / l.Strides[lvl]
		hh := l.ImgH / l.Strides[lvl]
		hw := w * hh
		nA := 3
		chs := l.NC + 5
		B := len(batches)
		asg := l.buildTargets(lvl, batches)
		n := len(asg)

		flat, verr := raw.View(-1)
		if verr != nil {
			return fail(verr)
		}
		base := func(k, c int) int {
			t := &asg[k]
			return ((t.b*nA+t.a)*chs+c)*hw + t.gj*w + t.gi
		}
		// objectness: target plane with the detached IoU at assigned cells
		objCol := make([]int64, 0, B*nA*hw)
		for b := range B {
			for a := range nA {
				for j := range hh {
					for i := range w {
						objCol = append(objCol, int64(base0Idx(b, nA, a, chs, 4, hw, j, w, i)))
					}
				}
			}
		}
		// 每 head 一次 IndexSelect RT（union 索引：obj 全枚举 + box + cls
		// 行），RT 宿主往返按整张量取回整幅头图；合并后每头 1 次往返而非 3 次
		clsCols := make([]int, l.NC)
		for c := range clsCols {
			clsCols[c] = 5 + c
		}
		gather := func(cols []int) []int64 {
			idx := make([]int64, 0, n*len(cols))
			for k := range asg {
				for _, c := range cols {
					idx = append(idx, int64(base(k, c)))
				}
			}
			return idx
		}
		boxIdx := gather([]int{0, 1, 2, 3})
		clsIdx := gather(clsCols)
		union := append(append([]int64{}, objCol...), boxIdx...)
		union = append(union, clsIdx...)
		unionT, uerr := gotorch.New(union, len(union))
		if uerr != nil {
			return fail(uerr)
		}
		uni, uerr := gotorch.IndexSelect(flat, 0, unionT)
		if uerr != nil {
			return fail(uerr)
		}
		nObj := len(objCol)
		if goyolo.V7LossTrace() {
			fmt.Fprintf(gotorch.DebugSink(), "TRACE v7-assign lvl=%d nObj=%d boxIdx=%d clsIdx=%d uni=%d n=%d\n",
				lvl, nObj, len(boxIdx), len(clsIdx), uni.Numel(), n)
		}
		objSeg, uerr := uni.Narrow(0, 0, nObj)
		if uerr != nil {
			return fail(uerr)
		}
		objRaw, uerr := objSeg.View(-1)
		if uerr != nil {
			return fail(uerr)
		}
		var pb, pc *gotorch.Tensor[float32]
		if n > 0 {
			boxSeg, uerr := uni.Narrow(0, nObj, len(boxIdx))
			if uerr != nil {
				return fail(uerr)
			}
			clsSeg, uerr := uni.Narrow(0, nObj+len(boxIdx), len(clsIdx))
			if uerr != nil {
				return fail(uerr)
			}
			pbv, perr := boxSeg.View(-1)
			if perr != nil {
				return fail(perr)
			}
			pcv, perr := clsSeg.View(-1)
			if perr != nil {
				return fail(perr)
			}
			pb, pc = pbv, pcv
		}
		objCol2, verr := objRaw.View(B, nA, hh, w)
		if verr != nil {
			return fail(verr)
		}
		tobj := make([]float32, B*nA*hw)
		if n > 0 {
			pb2, verr := pb.View(n, 4)
			if verr != nil {
				return fail(verr)
			}
			chunks := func(t *gotorch.Tensor[float32]) []tx {
				parts, cerr := t.Chunk(4, 1)
				out := make([]tx, len(parts))
				for i, p := range parts {
					out[i] = tx{t: p, err: cerr}
				}
				return out
			}
			b1 := chunks(pb2)
			sigmoid := func(x tx) tx {
				return x.bind((*gotorch.Tensor[float32]).Sigmoid)
			}
			px := sigmoid(b1[0]).muls(2).adds(-0.5)
			py := sigmoid(b1[1]).muls(2).adds(-0.5)
			sw := sigmoid(b1[2]).muls(2)
			sh := sigmoid(b1[3]).muls(2)
			awT := make([]float32, n)
			ahT := make([]float32, n)
			tbx := make([]float32, n)
			tby := make([]float32, n)
			tbw := make([]float32, n)
			tbh := make([]float32, n)
			for k := range asg {
				awT[k], ahT[k] = float32(asg[k].aw), float32(asg[k].ah)
				tbx[k], tby[k] = float32(asg[k].cx), float32(asg[k].cy)
				tbw[k], tbh[k] = float32(asg[k].tw), float32(asg[k].th)
			}
			mk1 := func(v []float32) *gotorch.Tensor[float32] {
				t, _ := gotorch.TensorFrom(v, []int{n, 1})
				return t
			}
			pw := sw.mul(sw).mul(txx(mk1(awT)))
			if !pw.ok() {
				return fail(pw.err)
			}
			ph := sh.mul(sh).mul(txx(mk1(ahT)))
			if !ph.ok() {
				return fail(ph.err)
			}
			tx1, ty1 := txx(mk1(tbx)), txx(mk1(tby))
			tw1, th1 := txx(mk1(tbw)), txx(mk1(tbh))
			// corners
			p1x := px.sub(pw.divs(2))
			p2x := px.add(pw.divs(2))
			p1y := py.sub(ph.divs(2))
			p2y := py.add(ph.divs(2))
			t1x := tx1.sub(tw1.divs(2))
			t2x := tx1.add(tw1.divs(2))
			t1y := ty1.sub(th1.divs(2))
			t2y := ty1.add(th1.divs(2))
			e := float32(1e-7)
			inter := p2x.min(t2x).sub(p1x.max(t1x)).clampMin(0).
				mul(p2y.min(t2y).sub(p1y.max(t1y)).clampMin(0))
			// yolov7's bbox_iou quirks: eps lands on h only, the atan ratio
			// denominators get another eps, and alpha runs under no_grad
			h1 := ph.adds(e)
			h2 := th1.adds(e)
			iou := inter.div(pw.mul(h1).add(tw1.mul(h2)).sub(inter).adds(e))
			cw := p2x.max(t2x).sub(p1x.min(t1x))
			chh := p2y.max(t2y).sub(p1y.min(t1y))
			c2 := cw.mul(cw).add(chh.mul(chh)).adds(e)
			rho2 := px.sub(tx1).pow2().add(py.sub(ty1).pow2())
			pi2 := float32(4 / (math.Pi * math.Pi))
			v := tw1.div(h2.adds(e)).atan().sub(pw.div(h1.adds(e)).atan()).pow2().muls(pi2)
			alpha := v.div(iou.rsubs(1).add(v).adds(e)).detach()
			ciou := iou.sub(rho2.div(c2)).sub(v.mul(alpha))
			lbL := ciou.rsubs(1).sum().divs(float32(n))
			if !lbL.ok() {
				return fail(lbL.err)
			}
			if lb == nil {
				lb = lbL.t
			} else {
				next := tx{t: lb}.add(lbL)
				if !next.ok() {
					return fail(next.err)
				}
				lb = next.t
			}
			// tobj values: detached IoU clamped at 0（驻留感知宿主取值，
			// assigner 段按设计在宿主）
			iouVals := hostF32(iou.t.Detach())
			for k := range asg {
				t := &asg[k]
				v32 := iouVals[k]
				if v32 < 0 {
					v32 = 0
				}
				tobj[(t.b*nA+t.a)*hw+t.gj*w+t.gi] = v32
			}
			// class targets + BCE over the assigned rows (smooth_BCE(0): cp 1, cn 0)
			pc2, verr := pc.View(n, l.NC)
			if verr != nil {
				return fail(verr)
			}
			tc := make([]float32, n*l.NC)
			for k := range asg {
				tc[k*l.NC+asg[k].cls] = 1
			}
			tcT, err := gotorch.TensorFrom(tc, []int{n, l.NC})
			if err != nil {
				return fail(err)
			}
			lcL, berr := gotorch.BceWithLogitsLoss(pc2, tcT, gotorch.ReduceMean)
			if berr != nil {
				return fail(berr)
			}
			if lc == nil {
				lc = lcL
			} else {
				next := tx{t: lc}.add(tx{t: lcL})
				if !next.ok() {
					return fail(next.err)
				}
				lc = next.t
			}
		}
		tobjT, err := gotorch.TensorFrom(tobj, []int{B, nA, hh, w})
		if err != nil {
			return fail(err)
		}
		objCol3, verr := objCol2.View(B*nA*hw, 1)
		if verr != nil {
			return fail(verr)
		}
		tobjF, verr := tobjT.View(B*nA*hw, 1)
		if verr != nil {
			return fail(verr)
		}
		loL, berr := gotorch.BceWithLogitsLoss(objCol3, tobjF, gotorch.ReduceMean)
		if berr != nil {
			return fail(berr)
		}
		loL = tx{t: loL}.muls(float32(l.Balance[lvl])).t
		if lo == nil {
			lo = loL
		} else {
			next := tx{t: lo}.add(tx{t: loL})
			if !next.ok() {
				return fail(next.err)
			}
			lo = next.t
		}
	}
	zero := func() *gotorch.Tensor[float32] {
		t, _ := gotorch.TensorFrom([]float32{0}, []int{1})
		return t
	}
	if lb == nil {
		lb = zero()
	}
	if lc == nil {
		lc = zero()
	}
	if lo == nil {
		lo = zero()
	}
	sb := tx{t: lb}.muls(float32(l.Box))
	sc := tx{t: lc}.muls(float32(l.Cls))
	so := tx{t: lo}.muls(float32(l.Obj))
	total := sb.add(sc).add(so).muls(bs)
	if !total.ok() {
		return fail(total.err)
	}
	items := [3]float64{scalarOf(sb), scalarOf(so), scalarOf(sc)}
	return items, total.t, nil
}

// base0Idx is the flat index of (b, n, ch, j, i) in a [B, na·chs, H, W]
// tensor.
func base0Idx(b, nA, n, chs, ch, hw, j, w, i int) int {
	return ((b*nA+n)*chs+ch)*hw + j*w + i
}
