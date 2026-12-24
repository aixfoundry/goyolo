package train

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
)

// V4Loss is the YOLOv4 yolo_layer.c loss transcribed for the three [yolo]
// heads of yolov4.cfg. Unlike the v1/v2 region SSE, darknet's box delta here
// is a hand-derived CIoU gradient (dx_box_iou, GDarknet jacobian) — a
// constant once the prediction is decoded — so the box group enters the
// loss as a linear term L_box = Σ coef·(raw0 − raw) whose gradient is
// exactly darknet's delta; its item reports Σ coef² (the box part of
// darknet's cost). The class/objectness groups stay SSE: delta = y_true −
// output with identity gradient, expressed as folded planes t' = t − a + raw
// (the activation is plain LOGISTIC on obj + all classes — no softmax — and
// x/y carry the scale_x_y shift only inside the decoded box).
// The noobj term (obj_normalizer·(0 − out), zeroed where best_match_iou >
// ignore_thresh), the per-truth (1 − out) assignment, the iou_thresh
// secondary anchors and the averages_yolo_deltas box-delta division all
// follow yolo_layer.c order. label_smooth_eps is 0 and classes_multipliers
// is NULL in the released cfg, so y_true is one-hot and multipliers are 1.
type V4Loss struct {
	NetW, NetH                           float64
	IoUNorm, MaxDelta                    float64
	IgnoreThresh, TruthThresh, IouThresh float64
	Heads                                []V4HeadSpec
}

// V4HeadSpec is one [yolo] layer's parameters.
type V4HeadSpec struct {
	Mask    []int // anchor indices this head covers
	Anchors []float64
	LW, LH  int
	ScaleXY float64
	Classes int
}

// NewV4Loss builds the loss for the released yolov4.cfg (3 heads, 80 classes,
// ciou 0.07, ignore 0.7, truth 1, iou_thresh 0.213, max_delta 5).
func NewV4Loss(heads []V4HeadSpec, netW, netH int) *V4Loss {
	return &V4Loss{
		NetW: float64(netW), NetH: float64(netH),
		IoUNorm: 0.07, MaxDelta: 5,
		IgnoreThresh: 0.7, TruthThresh: 1, IouThresh: 0.213,
		Heads: heads,
	}
}

// addF64 adds two DType values via float64 (DType carries no arithmetic).
func addF64[T gotorch.DType](a, b T) T {
	var z T
	switch any(z).(type) {
	case float32:
		return any(float32(float64(any(a).(float32)) + float64(any(b).(float32)))).(T)
	case float64:
		return any(any(a).(float64) + any(b).(float64)).(T)
	default:
		return any(any(a).(bool) || any(b).(bool)).(T)
	}
}

// v4activate transcribes the yolo-layer activation: sigmoid on the x/y,
// objectness and class channels (w/h channels keep raw logits — they are
// decoded with exp).
func v4activate(rd []float32, chs, hw int) []float32 {
	out := make([]float32, len(rd))
	sq := func(v float32) float32 { return 1 / (1 + float32(math.Exp(-float64(v)))) }
	for base := 0; base+chs*hw <= len(rd); base += chs * hw {
		for c := 0; c < chs; c++ {
			if c == 2 || c == 3 {
				continue
			}
			off := base + c*hw
			for loc := 0; loc < hw; loc++ {
				out[off+loc] = sq(rd[off+loc])
			}
		}
	}
	return out
}

// decodeXY applies the scale_x_y shift to the activated x/y value.
func decodeXY(raw, sxy float64) float64 { return raw*sxy - 0.5*(sxy-1) }

// v4Pred decodes the prediction box at idx(b, mi, ·, j, i) in normalized
// units: x/y from the scale_x_y-shifted activation, w/h from exp(raw logit)
// scaled by the anchor over the network size (get_yolo_box, new_coords=0).
func (l *V4Loss) v4Pred(rd, a []float32, idx func(b, mi, c, j, i int) int, h *V4HeadSpec, b, mi, j, i int) (px, py, pw, ph float64) {
	n := h.Mask[mi]
	px = (float64(i) + decodeXY(float64(a[idx(b, mi, 0, j, i)]), h.ScaleXY)) / float64(h.LW)
	py = (float64(j) + decodeXY(float64(a[idx(b, mi, 1, j, i)]), h.ScaleXY)) / float64(h.LH)
	pw = math.Exp(float64(rd[idx(b, mi, 2, j, i)])) * h.Anchors[2*n] / l.NetW
	ph = math.Exp(float64(rd[idx(b, mi, 3, j, i)])) * h.Anchors[2*n+1] / l.NetH
	return
}

// ciouDelta transcribes dx_box_iou(CIOU): the GDarknet jacobian whose
// dt/db/dl/dr slots already are dx/dy/dw/dh (boxes center-format xywh).
func ciouDelta(pred, truth [4]float64) (dx, dy, dw, dh float64) {
	predT, predB := pred[1]-pred[3]/2, pred[1]+pred[3]/2
	predL, predR := pred[0]-pred[2]/2, pred[0]+pred[2]/2
	tT, tB := truth[1]-truth[3]/2, truth[1]+truth[3]/2
	tL, tR := truth[0]-truth[2]/2, truth[0]+truth[2]/2
	loT, hiT := min(predT, predB), max(predT, predB)
	loL, hiL := min(predL, predR), max(predL, predR)
	X := (hiT - loT) * (hiL - loL)
	Xhat := (tB - tT) * (tR - tL)
	Ih := min(hiT, tB) - max(loT, tT)
	Iw := min(hiL, tR) - max(loL, tL)
	I := Iw * Ih
	U := X + Xhat - I
	S := (pred[0]-truth[0])*(pred[0]-truth[0]) + (pred[1]-truth[1])*(pred[1]-truth[1])
	// dX partials
	dXt, dXb, dXl, dXr := -(hiL - loL), hiL-loL, -(hiT - loT), hiT-loT
	// dI partials (prediction min/max corner selection)
	var dIt, dIb, dIl, dIr float64
	if loT > tT {
		dIt = -Iw
	}
	if hiT < tB {
		dIb = Iw
	}
	if loL > tL {
		dIl = -Ih
	}
	if hiL < tR {
		dIr = Ih
	}
	dUt, dUb, dUl, dUr := dXt-dIt, dXb-dIb, dXl-dIl, dXr-dIr
	// giou C min/max partials (unused by ciou's first term but part of dCw/dCh)
	var dCt, dCb, dCl, dCr float64
	if loT < tT {
		dCt = -(hiL - loL)
	}
	if hiT > tB {
		dCb = hiL - loL
	}
	if loL < tL {
		dCl = -(hiT - loT)
	}
	if hiL > tR {
		dCr = hiT - loT
	}
	_ = dCt
	_ = dCb
	_ = dCl
	_ = dCr
	var pT, pB, pL, pR float64
	if U > 0 {
		pT = (U*dIt - I*dUt) / (U * U)
		pB = (U*dIb - I*dUb) / (U * U)
		pL = (U*dIl - I*dUl) / (U * U)
		pR = (U*dIr - I*dUr) / (U * U)
	}
	// apply grad from prediction min/max for correct corner selection
	if predT >= predB {
		pT, pB = pB, pT
	}
	if predL >= predR {
		pL, pR = pR, pL
	}
	// CIoU distance/aspect terms
	Ct := min(pred[1]-pred[3]/2, truth[1]-truth[3]/2)
	Cb := max(pred[1]+pred[3]/2, truth[1]+truth[3]/2)
	Cl := min(pred[0]-pred[2]/2, truth[0]-truth[2]/2)
	Cr := max(pred[0]+pred[2]/2, truth[0]+truth[2]/2)
	cw, ch := Cr-Cl, Cb-Ct
	C := cw*cw + ch*ch
	dCtDy, dCtDh := 0.0, 0.0
	if predT < tT {
		dCtDy, dCtDh = 1, -0.5
	}
	dCbDy, dCbDh := 0.0, 0.0
	if predB > tB {
		dCbDy, dCbDh = 1, 0.5
	}
	dClDx, dClDw := 0.0, 0.0
	if predL < tL {
		dClDx, dClDw = 1, -0.5
	}
	dCrDx, dCrDw := 0.0, 0.0
	if predR > tR {
		dCrDx, dCrDw = 1, 0.5
	}
	dCwDx, dCwDw := dCrDx-dClDx, dCrDw-dClDw
	dChDy, dChDh := dCbDy-dCtDy, dCbDh-dCtDh
	pDx := pL + pR
	pDy := pT + pB
	pDw := pR - pL
	pDh := pB - pT
	arGT := truth[2] / truth[3]
	arPred := pred[2] / pred[3]
	arLoss := 4 / (math.Pi * math.Pi) * (math.Atan(arGT) - math.Atan(arPred)) * (math.Atan(arGT) - math.Atan(arPred))
	alpha := arLoss / (1 - I/U + arLoss + 0.000001)
	arDW := 8 / (math.Pi * math.Pi) * (math.Atan(arGT) - math.Atan(arPred)) * pred[3]
	arDH := -8 / (math.Pi * math.Pi) * (math.Atan(arGT) - math.Atan(arPred)) * pred[2]
	if C > 0 {
		pDx += (2*(truth[0]-pred[0])*C - 2*cw*dCwDx*S) / (C * C)
		pDy += (2*(truth[1]-pred[1])*C - 2*ch*dChDy*S) / (C * C)
		pDw += 2*cw*dCwDw*S/(C*C) + alpha*arDW
		pDh += 2*ch*dChDh*S/(C*C) + alpha*arDH
	}
	if Iw <= 0 || Ih <= 0 {
		pDx = (2*(truth[0]-pred[0])*C - 2*cw*dCwDx*S) / (C * C)
		pDy = (2*(truth[1]-pred[1])*C - 2*ch*dChDy*S) / (C * C)
		pDw = 2*cw*dCwDw*S/(C*C) + alpha*arDW
		pDh = 2*ch*dChDh*S/(C*C) + alpha*arDH
	}
	return pDx, pDy, pDw, pDh
}

// clipValue is darknet's clip_value.
func clipValue(v, maxVal float64) float64 {
	if v > maxVal {
		return maxVal
	}
	if v < -maxVal {
		return -maxVal
	}
	return v
}

// anchorIoU is the bias-matched centered-box IoU used for anchor selection.
func anchorIoU(aw, ah, tw, th float64) float64 {
	iv := min(aw, tw) * min(ah, th)
	return iv / math.Max(aw*ah+tw*th-iv, 1e-9)
}

// Loss computes the v4 loss over the three head outputs (raws in
// yoloOuts order); batches hold normalized xywh targets per image.
// Returns the detached (box, cls, obj) sums and the tracked total.
func (l *V4Loss) Loss(raws []*gotorch.Tensor[float32], batches [][]Target) ([3]float64, *gotorch.Tensor[float32], error) {
	fail := func(err error) ([3]float64, *gotorch.Tensor[float32], error) {
		return [3]float64{}, nil, fmt.Errorf("goyolo/train: %w", err)
	}
	var items [3]float64
	var totals []*gotorch.Tensor[float32]
	for hi := range l.Heads {
		if hi >= len(raws) {
			return fail(fmt.Errorf("head %d: missing raw output", hi))
		}
		it, tot, err := l.headLoss(&l.Heads[hi], raws[hi].Contiguous(), batches)
		if err != nil {
			return fail(err)
		}
		for i := range items {
			items[i] += it[i]
		}
		totals = append(totals, tot)
	}
	total := totals[0]
	for _, t := range totals[1:] {
		next := tx{t: total}.add(tx{t: t})
		if !next.ok() {
			return fail(next.err)
		}
		total = next.t
	}
	return items, total, nil
}

// headLoss transcribes one [yolo] layer's process_batch.
func (l *V4Loss) headLoss(h *V4HeadSpec, raw *gotorch.Tensor[float32], batches [][]Target) ([3]float64, *gotorch.Tensor[float32], error) {
	fail := func(err error) ([3]float64, *gotorch.Tensor[float32], error) {
		return [3]float64{}, nil, fmt.Errorf("goyolo/train: %w", err)
	}
	chs := h.Classes + 5
	hw := h.LW * h.LH
	nM := len(h.Mask)
	per := nM * chs * hw
	B := len(batches)
	if raw.Numel() != B*per {
		return fail(fmt.Errorf("v4 head raw %d elements, want %d", raw.Numel(), B*per))
	}
	rd := hostF32(raw)
	a := v4activate(rd, chs, hw)
	target := make([]float32, B*per)
	clsW := make([]float32, B*per)
	objW := make([]float32, B*per)
	coef := make([]float32, B*per)
	// semantic one-hot truth classes per position, for the averaging step
	semOne := make([]float32, B*per)
	idx := func(b, mi, c, j, i int) int { return b*per + (mi*chs+c)*hw + j*h.LW + i }
	decode := func(b, mi, j, i int) (float64, float64, float64, float64) {
		return l.v4Pred(rd, a, idx, h, b, mi, j, i)
	}
	iou := iouXYWH
	// fold the activated values: t' = t − a + raw
	for k := range target {
		target[k] = rd[k] - a[k]
	}
	// no-object term on every conf channel, gated by best_match_iou
	for b, ts := range batches {
		for mi := range nM {
			for j := range h.LH {
				for i := range h.LW {
					oi := idx(b, mi, 4, j, i)
					objW[oi] = 1
					px, py, pw, ph := decode(b, mi, j, i)
					anyCls := false
					for c := range h.Classes {
						if a[idx(b, mi, 5+c, j, i)] > 0.25 {
							anyCls = true
							break
						}
					}
					bestMatch, bestIou := 0.0, 0.0
					for _, t := range ts {
						v := iou(px, py, pw, ph, float64(t.X), float64(t.Y), float64(t.W), float64(t.H))
						if anyCls && v > bestMatch {
							bestMatch = v
						}
						if v > bestIou {
							bestIou = v
						}
					}
					if bestMatch > l.IgnoreThresh {
						objW[oi] = 0
					}
					// truth_thresh branch (1.0 in the released cfg) never fires
				}
			}
		}
		// per-truth assignment
		for _, t := range ts {
			i := min(int(t.X*float32(h.LW)), h.LW-1)
			j := min(int(t.Y*float32(h.LH)), h.LH-1)
			// best anchor over all anchors (bias-matched centered IoU)
			bestN := 0
			bestAIoU := math.Inf(-1)
			for n := range len(h.Anchors) / 2 {
				if v := anchorIoU(h.Anchors[2*n]/l.NetW, h.Anchors[2*n+1]/l.NetH, float64(t.W), float64(t.H)); v > bestAIoU {
					bestAIoU, bestN = v, n
				}
			}
			maskN := -1
			for mi, m := range h.Mask {
				if m == bestN {
					maskN = mi
					break
				}
			}
			type assign struct{ mi, j, i int }
			apply := func(mi int) error {
				// box: CIoU delta accumulated (scale × normalizer, exp w/h, clip)
				px, py, pw, ph := decode(b, mi, j, i)
				dxp, dyp, dwp, dhp := ciouDelta([4]float64{px, py, pw, ph}, [4]float64{float64(t.X), float64(t.Y), float64(t.W), float64(t.H)})
				scale := 2 - float64(t.W)*float64(t.H)
				cx := clipValue(dxp*scale*l.IoUNorm, l.MaxDelta)
				cy := clipValue(dyp*scale*l.IoUNorm, l.MaxDelta)
				cw := clipValue(dwp*math.Exp(float64(rd[idx(b, mi, 2, j, i)]))*scale*l.IoUNorm, l.MaxDelta)
				chv := clipValue(dhp*math.Exp(float64(rd[idx(b, mi, 3, j, i)]))*scale*l.IoUNorm, l.MaxDelta)
				coef[idx(b, mi, 0, j, i)] = float32(float64(coef[idx(b, mi, 0, j, i)]) + cx)
				coef[idx(b, mi, 1, j, i)] = float32(float64(coef[idx(b, mi, 1, j, i)]) + cy)
				coef[idx(b, mi, 2, j, i)] = float32(float64(coef[idx(b, mi, 2, j, i)]) + cw)
				coef[idx(b, mi, 3, j, i)] = float32(float64(coef[idx(b, mi, 3, j, i)]) + chv)
				// objectness: delta = 1 − out (assignment)
				oi := idx(b, mi, 4, j, i)
				objW[oi] = 1
				target[oi] += 1
				// classes: one-hot SSE over all 80 channels (assignment)
				for c := range h.Classes {
					ci := idx(b, mi, 5+c, j, i)
					clsW[ci] = 1
					if c == int(t.Cls) {
						target[ci] += 1
						semOne[ci] = addF64(semOne[ci], 1)
					}
				}
				return nil
			}
			if maskN >= 0 {
				if err := apply(maskN); err != nil {
					return fail(err)
				}
			}
			// iou_thresh secondary anchors
			if l.IouThresh < 1 {
				for n := range len(h.Anchors) / 2 {
					if n == bestN {
						continue
					}
					maskN2 := -1
					for mi, m := range h.Mask {
						if m == n {
							maskN2 = mi
							break
						}
					}
					if maskN2 < 0 {
						continue
					}
					if v := anchorIoU(h.Anchors[2*n]/l.NetW, h.Anchors[2*n+1]/l.NetH, float64(t.W), float64(t.H)); v > l.IouThresh {
						if err := apply(maskN2); err != nil {
							return fail(err)
						}
					}
				}
			}
		}
	}
	// averages_yolo_deltas: box delta /= #positive class deltas at the cell
	for b := range B {
		for mi := range nM {
			for j := range h.LH {
				for i := range h.LW {
					if objW[idx(b, mi, 4, j, i)] == 0 {
						continue
					}
					inBox := 0
					for c := range h.Classes {
						ci := idx(b, mi, 5+c, j, i)
						if float64(semOne[ci])-float64(a[ci]) > 0 {
							inBox++
						}
					}
					if inBox > 0 {
						for c := range 4 {
							ci := idx(b, mi, c, j, i)
							coef[ci] = float32(float64(coef[ci]) / float64(inBox))
						}
					}
				}
			}
		}
	}
	// SSE groups (cls/obj) via planes; box group as a linear term
	raw2, verr := raw.View(B, per)
	if verr != nil {
		return fail(verr)
	}
	tT, err := gotorch.TensorFrom(target, []int{B, per})
	if err != nil {
		return fail(err)
	}
	cT, err := gotorch.TensorFrom(clsW, []int{B, per})
	if err != nil {
		return fail(err)
	}
	oT, err := gotorch.TensorFrom(objW, []int{B, per})
	if err != nil {
		return fail(err)
	}
	coefT, err := gotorch.TensorFrom(coef, []int{B, per})
	if err != nil {
		return fail(err)
	}
	raw0T, err := gotorch.TensorFrom(append([]float32(nil), rd...), []int{B, per})
	if err != nil {
		return fail(err)
	}
	diff := tx{t: raw2}.sub(txx(tT))
	sq := diff.mul(diff)
	lc := tx{t: cT}.mul(sq).sum()
	if !lc.ok() {
		return fail(lc.err)
	}
	lo := tx{t: oT}.mul(sq).sum()
	if !lo.ok() {
		return fail(lo.err)
	}
	// L_box = Σ coef·(raw0 − raw); gradient = +coef (darknet's delta)
	dr := txx(raw0T).sub(tx{t: raw2})
	lbox := tx{t: coefT}.mul(dr).sum()
	if !lbox.ok() {
		return fail(lbox.err)
	}
	total := lc.add(lo).add(lbox)
	if !total.ok() {
		return fail(total.err)
	}
	boxSum := 0.0
	for _, c := range coef {
		boxSum += float64(c) * float64(c)
	}
	items := [3]float64{boxSum, scalarOf(lc), scalarOf(lo)}
	return items, total.t, nil
}
