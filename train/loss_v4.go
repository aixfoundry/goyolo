package train

import (
	"fmt"
	"math"
	"os"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/gpu"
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

	// gpuHeads/gpuPlanes 缓存每头驻留常量与 gather 索引，仅 GPU 训练链
	// 使用；CPU 路径不触碰。
	gpuHeads  []*v4HeadGPU
	gpuPlanes []*v4PlaneSet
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
// 驻留 raw 走 headLossGPU（assigner 段张量化，全 iter 无 PCIe round-trip，
// 仅标量/gather 结果 D2H）；宿主 raw 走原 headLoss（CPU 位级不变）。
func (l *V4Loss) Loss(raws []*gotorch.Tensor[float32], batches [][]Target) ([3]float64, *gotorch.Tensor[float32], error) {
	fail := func(err error) ([3]float64, *gotorch.Tensor[float32], error) {
		return [3]float64{}, nil, fmt.Errorf("goyolo/train: %w", err)
	}
	resident := len(raws) > 0 && raws[0].Impl.Dev != nil
	for _, r := range raws {
		if (r.Impl.Dev != nil) != resident {
			return fail(fmt.Errorf("v4: mixed resident/host head outputs"))
		}
	}
	var items [3]float64
	var totals []*gotorch.Tensor[float32]
	for hi := range l.Heads {
		if hi >= len(raws) {
			return fail(fmt.Errorf("head %d: missing raw output", hi))
		}
		var (
			it  [3]float64
			tot *gotorch.Tensor[float32]
			err error
		)
		// 驻留 loss（零 PCIe、梯度已对拍宿主）目前 launch 慢于 D2H+宿主
		// 路径（本栈 launch 延迟 ~ms 级），默认关闭；V4_LOSS_GPU=1 启用
		gpuLoss := os.Getenv("V4_LOSS_GPU") != ""
		if resident && gpuLoss {
			it, tot, err = l.headLossGPU(&l.Heads[hi], raws[hi].Contiguous(), batches, hi)
		} else {
			it, tot, err = l.headLoss(&l.Heads[hi], raws[hi].Contiguous(), batches)
		}
		if err != nil {
			return fail(err)
		}
		for i := range items {
			items[i] += it[i]
		}
		totals = append(totals, tot)
	}
	total := totals[0]
	if resident {
		// GPU：标量加法经 v4scalarAdd2（gotorch scalar-y Add backward
		// 只回传 x 槽，y 链会被静默丢弃）；CPU 路径不受影响
		for _, t := range totals[1:] {
			next, err := l.v4scalarAdd2(total, t)
			if err != nil {
				return fail(err)
			}
			total = next
		}
		return items, total, nil
	}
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

// ---------------------------------------------------------------------------
// GPU 驻留路径
// ---------------------------------------------------------------------------

// v4GPUStepK 饱和式指示函数 min(max((x−thr)·K, 0), 1) 的放大系数：IoU 与
// 阈值的距离远大于 1/K 时恒饱和 0/1（gotorch 缺比较算子 GPU 分发的一般
// 张量替代；距阈值 1e-12 内不饱和，量级为浮点噪声）。
const v4GPUStepK = float32(1e12)

// v4HeadGPU caches per-head resident constants and host gather indices,
// keyed by batch size (grids/indices are iteration-invariant; truth planes
// and gather values are staged per step).
type v4HeadGPU struct {
	b     int
	gridX *gotorch.Tensor[float32] // [1,hw] column index, resident
	gridY *gotorch.Tensor[float32] // [1,hw] row index, resident
	ones  *gotorch.Tensor[float32] // [B,hw] resident
	// idx5/idxC/idx4 host int64 indices for Embedding row gathers over the
	// [B·nM·chs, hw] row view: per mask slot the channel 0..4 rows, the
	// class rows and the objectness row.
	idx5 []*gotorch.Tensor[int64]
	idxC []*gotorch.Tensor[int64]
	idx4 []*gotorch.Tensor[int64]
}

// v4PlaneSet carries the mi-major gather indices and per-slot constant
// planes ([nM·B, hw] row layout: row = mi·B+b).
type v4PlaneSet struct {
	nb      int
	rows5   *gotorch.Tensor[int64] // [nM·B·5] channel rows 0..4
	rowsCls *gotorch.Tensor[int64] // [nM·B·nc] class rows
	gridX   *gotorch.Tensor[float32]
	gridY   *gotorch.Tensor[float32]
	ones    *gotorch.Tensor[float32]
	aw, ah  *gotorch.Tensor[float32] // anchor w/h scale per row
	idxAll  *gotorch.Tensor[int64]   // [nM·B·hw] conf 单元展平 raw 索引
}

// v4subs is the tx scalar-subtract helper (SubS).
func v4subs(x tx, s float32) tx {
	return x.bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) { return t.SubS(s) })
}

// v4stepInd ≙ (x > thr) as a 0/1 plane: min(max((x−thr)·K, 0), 1).
func v4stepInd(x tx, thr float32, ones *gotorch.Tensor[float32]) tx {
	return v4subs(x, thr).muls(v4GPUStepK).clampMin(0).min(txx(ones))
}

// headLossGPU transcribes headLoss with the assigner/matching 段 as resident
// tensor ops. Per-iter PCIe drops from ~90 MB (full raw D2H + five dense
// planes H2D) to a few hundred bytes of gathered scalars:
//
//   - sigmoid/raw channel planes are extracted by Embedding row gathers
//     (GPU kernel over cached host indices; no D2H);
//   - per-cell ignore gating (decoded IoU vs truths, any-class > 0.25) runs
//     as elementwise/broadcast/reduce tensor ops; comparisons use the
//     scaled-clamp indicator (v4stepInd) as gotorch lacks a GPU comparison
//     dispatch;
//   - the per-truth assignment (anchor-IoU selection — pure host math on
//     the target box and anchor table) stays on host; every SSE 组保持宿主
//     语义（t′ = raw − sig + n 折叠目标按数据常量，梯度 identity）:
//     对 [nM·B,hw] conf 平面与 cls 行做 tracked raw 一次 gather，
//     L = (g − t′)²·w 以宿主常量 t′/w 逐元素表达；
//   - ignore 门控 (bestMatch/anyInd) 在 GPU 算，阈值比较经 Fetch 回宿主
//     做精确 > 判定，w/t 向量 H2D；
//   - the box group keeps the dense path's exact algebra (value 0, gradient
//     −coef at the assigned cells) via a detached-minus-tracked gather.
//
// v4padIdx2 是标量自复制 gather 的常量索引 [0,0]（包级缓存）。
var v4padIdx2 *gotorch.Tensor[int64]

// v4scalarAdd2 两个 GPU 标量的加法：gotorch GPU scalar-y Add backward
// 只返回 x 槽梯度（y 被当常数），链到 y 的子图梯度静默丢失；复制成
// [2,1] 走同形 Add 的完整双槽 backward，sum 后 ×0.5 还原。
func (l *V4Loss) v4scalarAdd2(a, b *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
	if v4padIdx2 == nil {
		t, err := gotorch.New([]int64{0, 0}, 2)
		if err != nil {
			return nil, err
		}
		v4padIdx2 = t
	}
	dup := func(x *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
		v, verr := x.View(1, 1)
		if verr != nil {
			return nil, verr
		}
		return gotorch.Embedding(v, v4padIdx2)
	}
	da, err := dup(a)
	if err != nil {
		return nil, err
	}
	db, err := dup(b)
	if err != nil {
		return nil, err
	}
	s, err := da.Add(db)
	if err != nil {
		return nil, err
	}
	sum, err := s.Sum()
	if err != nil {
		return nil, err
	}
	return sum.MulS(0.5)
}

// cellRef 是一个已赋值 cell 的坐标。
type cellRef struct{ b, mi, i, j int }

// onesComplement 返回 1−v（v ∈ {0,1}）。
func onesComplement(v []float32) []float32 {
	out := make([]float32, len(v))
	for i, x := range v {
		out[i] = 1 - x
	}
	return out
}

// miMajorPlaneIdx 把 raw flat 单元索引换算到 [nM·B, hw] 平面内偏移。
func miMajorPlaneIdx(cell cellRef, B, hw, lw int) int {
	row := cell.mi*B + cell.b
	return row*hw + cell.j*lw + cell.i
}

// v4planeIdx builds host Embedding row indices for a channel list over the
// [B·nM·chs, hw] row view.
func v4planeIdx(B, rowSpan, base int, chans []int) (*gotorch.Tensor[int64], error) {
	idx := make([]int64, 0, B*len(chans))
	for b := range B {
		for _, ch := range chans {
			idx = append(idx, int64(b*rowSpan+base+ch))
		}
	}
	return gotorch.New(idx, len(idx))
}

func onesF32(n int) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = 1
	}
	return v
}

// residentConst stages a host constant plane as a resident tensor.
func residentConst(v []float32, sizes ...int) (*gotorch.Tensor[float32], error) {
	t, err := gotorch.TensorFrom(v, sizes)
	if err != nil {
		return nil, err
	}
	return gpu.Resident(t)
}

// headGPUConsts lazily builds/returns the per-head scalar-geometry cache.
func (l *V4Loss) headGPUConsts(h *V4HeadSpec, B, hi int) (*v4HeadGPU, error) {
	if hi < len(l.gpuHeads) && l.gpuHeads[hi] != nil && l.gpuHeads[hi].b == B {
		return l.gpuHeads[hi], nil
	}
	c := &v4HeadGPU{b: B}
	if len(l.gpuHeads) != len(l.Heads) {
		l.gpuHeads = make([]*v4HeadGPU, len(l.Heads))
	}
	l.gpuHeads[hi] = c
	return c, nil
}

// headGPUPlanes builds/returns the mi-major gather indices and const planes.
func (l *V4Loss) headGPUPlanes(h *V4HeadSpec, B, hi int, c *v4HeadGPU) (*v4PlaneSet, error) {
	chs := h.Classes + 5
	hw := h.LW * h.LH
	nM := len(h.Mask)
	per := nM * chs * hw
	NB := nM * B
	if hi < len(l.gpuPlanes) && l.gpuPlanes[hi] != nil && l.gpuPlanes[hi].nb == NB {
		return l.gpuPlanes[hi], nil
	}
	// rows5 为 cc-major（通道外层、槽位内层）：chanOf(k) = Narrow(0, k·NB, NB)
	// 恰取通道 k 的全部槽位平面；rowsCls/rowsConf 为槽位主序。
	rows5 := make([]int64, 0, NB*5)
	rowsCls := make([]int64, 0, NB*h.Classes)
	for cc := range 5 {
		for mi := range nM {
			for b := range B {
				rows5 = append(rows5, int64(b*nM*chs+mi*chs+cc))
			}
		}
	}
	for mi := range nM {
		for b := range B {
			r := b*nM*chs + mi*chs // 槽位号（非全局 anchor id）
			for cl := range h.Classes {
				rowsCls = append(rowsCls, int64(r+5+cl))
			}
		}
	}
	r5, err := gotorch.New(rows5, len(rows5))
	if err != nil {
		return nil, err
	}
	rc, err := gotorch.New(rowsCls, len(rowsCls))
	if err != nil {
		return nil, err
	}
	gx := make([]float32, hw)
	gy := make([]float32, hw)
	for j := range h.LH {
		for i := range h.LW {
			gx[j*h.LW+i] = float32(i)
			gy[j*h.LW+i] = float32(j)
		}
	}
	gridX, err := residentConst(gx, 1, hw)
	if err != nil {
		return nil, err
	}
	gridY, err := residentConst(gy, 1, hw)
	if err != nil {
		return nil, err
	}
	ones, err := residentConst(onesF32(NB*hw), NB, hw)
	if err != nil {
		return nil, err
	}
	aw := make([]float32, NB*hw)
	for mi := range nM {
		v := float32(h.Anchors[2*h.Mask[mi]] / l.NetW)
		for b := range B {
			for k := range hw {
				aw[(mi*B+b)*hw+k] = v
			}
		}
	}
	awT, err := residentConst(aw, NB, hw)
	if err != nil {
		return nil, err
	}
	ah := make([]float32, NB*hw)
	for mi := range nM {
		v := float32(h.Anchors[2*h.Mask[mi]+1] / l.NetH)
		for b := range B {
			for k := range hw {
				ah[(mi*B+b)*hw+k] = v
			}
		}
	}
	ahT, err := residentConst(ah, NB, hw)
	if err != nil {
		return nil, err
	}
	idxAll := make([]int64, 0, NB*hw)
	for mi := range nM {
		for b := range B {
			base := b*per + mi*chs*hw + 4*hw
			for k := range hw {
				idxAll = append(idxAll, int64(base+k))
			}
		}
	}
	iaT, err := gotorch.New(idxAll, len(idxAll))
	if err != nil {
		return nil, err
	}
	p := &v4PlaneSet{nb: NB, rows5: r5, rowsCls: rc,
		gridX: gridX, gridY: gridY, ones: ones, aw: awT, ah: ahT, idxAll: iaT}
	if len(l.gpuPlanes) != len(l.Heads) {
		l.gpuPlanes = make([]*v4PlaneSet, len(l.Heads))
	}
	l.gpuPlanes[hi] = p
	return p, nil
}

// v4truthPlanes stages per-truth constant planes [nM·B,hw]（行 = mi·B+b，
// 每槽位重复同一图的真值；无真图的行保持 0——零框 IoU 恒 0，不门控）。
func v4truthPlanes(NB, hw int, batches [][]Target) ([4][]*gotorch.Tensor[float32], error) {
	T := 0
	for _, ts := range batches {
		T = max(T, len(ts))
	}
	var out [4][]*gotorch.Tensor[float32]
	if T == 0 {
		return out, nil
	}
	fill := func(get func(t Target) float32) ([]*gotorch.Tensor[float32], error) {
		ps := make([]*gotorch.Tensor[float32], T)
		for ti := range T {
			vals := make([]float32, NB)
			for b, ts := range batches {
				if ti < len(ts) {
					vals[b] = get(ts[ti])
				}
			}
			v := make([]float32, NB*hw)
			for row := range NB {
				vb := vals[row%len(vals)]
				for k := range hw {
					v[row*hw+k] = vb
				}
			}
			p, err := residentConst(v, NB, hw)
			if err != nil {
				return nil, err
			}
			ps[ti] = p
		}
		return ps, nil
	}
	var err error
	if out[0], err = fill(func(t Target) float32 { return t.X }); err != nil {
		return out, err
	}
	if out[1], err = fill(func(t Target) float32 { return t.Y }); err != nil {
		return out, err
	}
	if out[2], err = fill(func(t Target) float32 { return t.W }); err != nil {
		return out, err
	}
	out[3], err = fill(func(t Target) float32 { return t.H })
	return out, err
}

// v4iouPlanes transcribes iouXYWH elementwise between the decoded per-cell
// prediction planes and one truth's constant planes (all detached consts).
func v4iouPlanes(px, py, pw, ph, txp, typ, twp, thp *gotorch.Tensor[float32]) tx {
	half := func(t *gotorch.Tensor[float32]) tx { return txx(t).muls(0.5) }
	x1 := tx{t: px}.sub(half(pw)).max(tx{t: txp}.sub(half(twp)))
	y1 := tx{t: py}.sub(half(ph)).max(tx{t: typ}.sub(half(thp)))
	x2 := tx{t: px}.add(half(pw)).min(tx{t: txp}.add(half(twp)))
	y2 := tx{t: py}.add(half(ph)).min(tx{t: typ}.add(half(thp)))
	inter := x2.sub(x1).clampMin(0).mul(y2.sub(y1).clampMin(0))
	den := tx{t: pw}.mul(tx{t: ph}).add(tx{t: twp}.mul(tx{t: thp})).sub(inter).clampMin(1e-9)
	return inter.div(den)
}
func (l *V4Loss) headLossGPU(h *V4HeadSpec, raw *gotorch.Tensor[float32], batches [][]Target, hi int) ([3]float64, *gotorch.Tensor[float32], error) {
	fail := func(err error) ([3]float64, *gotorch.Tensor[float32], error) {
		return [3]float64{}, nil, fmt.Errorf("goyolo/train: %w", err)
	}
	chs := h.Classes + 5
	hw := h.LW * h.LH
	nM := len(h.Mask)
	per := nM * chs * hw
	B := len(batches)
	R := B * nM * chs // Embedding 行跨度（一行 = 一个通道平面）
	NB := nM * B
	NC := NB * hw // conf 单元总数（mi-major 展平）
	if raw.Numel() != B*per {
		return fail(fmt.Errorf("v4 head raw %d elements, want %d", raw.Numel(), B*per))
	}
	c, err := l.headGPUConsts(h, B, hi)
	if err != nil {
		return fail(err)
	}
	plane, err := l.headGPUPlanes(h, B, hi, c)
	if err != nil {
		return fail(err)
	}
	truths, err := v4truthPlanes(NB, hw, batches)
	if err != nil {
		return fail(err)
	}

	flat, verr := raw.View(-1)
	if verr != nil {
		return fail(verr)
	}
	sigFlat, serr := flat.Sigmoid()
	if serr != nil {
		return fail(serr)
	}
	sigD := sigFlat.Detach()
	sigW, verr := sigD.View(R, hw)
	if verr != nil {
		return fail(verr)
	}
	rawD := flat.Detach()
	rawWT, verr := rawD.View(R, hw)
	if verr != nil {
		return fail(verr)
	}
	mkIdx := func(v []int64) (*gotorch.Tensor[int64], error) { return gotorch.New(v, len(v)) }
	rawFlat := flat // [numel] tracked（IndexSelect RT 的宿主往返按整张量取回）
	flatN := flat.Numel()
	rawN1, verr := flat.View(flatN, 1)
	if verr != nil {
		return fail(verr)
	}
	sigN1, verr := sigFlat.View(flatN, 1)
	if verr != nil {
		return fail(verr)
	}

	// ---- 	// ---- host assignment collection（与宿主路径一致的纯 anchor/目标数学，
	// 不读张量数据）----
	type v4asgn struct {
		b, mi, i, j, cls int
		tx, ty, tw, th   float64
	}
	var asgns []v4asgn
	confN := map[int]int{} // flat conf idx → 赋值数
	semN := map[int]int{}  // flat cls idx → 赋值数
	coef := map[int]float64{}
	coefOrder := []int{}
	for b, ts := range batches {
		for _, t := range ts {
			i := min(int(t.X*float32(h.LW)), h.LW-1)
			j := min(int(t.Y*float32(h.LH)), h.LH-1)
			bestN, bestAIoU := 0, math.Inf(-1)
			for n := range len(h.Anchors) / 2 {
				if v := anchorIoU(h.Anchors[2*n]/l.NetW, h.Anchors[2*n+1]/l.NetH, float64(t.W), float64(t.H)); v > bestAIoU {
					bestAIoU, bestN = v, n
				}
			}
			apply := func(mi int) {
				asgns = append(asgns, v4asgn{b: b, mi: mi, i: i, j: j, cls: int(t.Cls),
					tx: float64(t.X), ty: float64(t.Y), tw: float64(t.W), th: float64(t.H)})
				base := b*per + mi*chs*hw + j*h.LW + i
				confN[base+4*hw]++
				semN[base+(5+int(t.Cls))*hw]++
				if _, ok := coef[base]; !ok {
					coefOrder = append(coefOrder, base) // 每 cell 一个基址（ch0）
				}
			}
			maskN := -1
			for mi, m := range h.Mask {
				if m == bestN {
					maskN = mi
					break
				}
			}
			if maskN >= 0 {
				apply(maskN)
			}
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
						apply(maskN2)
					}
				}
			}
		}
	}

	// ---- 	// ---- 全槽位解码 + 门控（detached，值即时消费）----
	dec, gerr := gotorch.Embedding(sigW, plane.rows5)
	if gerr != nil {
		return fail(fmt.Errorf("gAll: %w", gerr))
	}
	rp5, gerr := gotorch.Embedding(rawWT, plane.rows5)
	if gerr != nil {
		return fail(fmt.Errorf("rowRaw: %w", gerr))
	}
	chanOf := func(src *gotorch.Tensor[float32], k int) *gotorch.Tensor[float32] {
		v, _ := src.Narrow(0, k*NB, NB) // [nM·B,hw] 连续视图
		return v
	}
	sig0, sig1 := chanOf(dec, 0), chanOf(dec, 1)
	ex2, ex3 := chanOf(rp5, 2), chanOf(rp5, 3)
	confSigP := chanOf(dec, 4) // conf 通道 sig 平面（Fetch 用）
	confRawP := chanOf(rp5, 4) // conf 通道 raw 平面（Fetch 用）
	decodeC := float32(-0.5 * (h.ScaleXY - 1))
	px := tx{t: sig0}.muls(float32(h.ScaleXY)).add(txx(plane.gridX)).adds(decodeC).muls(1 / float32(h.LW))
	py := tx{t: sig1}.muls(float32(h.ScaleXY)).add(txx(plane.gridY)).adds(decodeC).muls(1 / float32(h.LH))
	pw := tx{t: ex2}.bind((*gotorch.Tensor[float32]).Exp).mul(txx(plane.aw))
	ph := tx{t: ex3}.bind((*gotorch.Tensor[float32]).Exp).mul(txx(plane.ah))
	if !px.ok() || !py.ok() || !pw.ok() || !ph.ok() {
		return fail(fmt.Errorf("decode: %w", firstErr(px.err, py.err, pw.err, ph.err)))
	}
	var bestMatch tx
	if truths[0] != nil {
		clsP, gerr := gotorch.Embedding(sigW, plane.rowsCls)
		if gerr != nil {
			return fail(fmt.Errorf("rowSig: %w", gerr))
		}
		cls4, verr := clsP.View(NB, h.Classes, hw)
		if verr != nil {
			return fail(verr)
		}
		anySum := v4subs(tx{t: cls4}, 0.25).muls(v4GPUStepK).clampMin(0).
			bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) { return t.Sum(1) })
		anyInd := v4stepInd(anySum, 0.5, plane.ones)
		if !anyInd.ok() {
			return fail(fmt.Errorf("anyInd: %w", anyInd.err))
		}
		var best tx
		for ti := range truths[0] {
			iou := v4iouPlanes(px.t, py.t, pw.t, ph.t,
				truths[0][ti], truths[1][ti], truths[2][ti], truths[3][ti])
			if !iou.ok() {
				return fail(iou.err)
			}
			if best.t == nil {
				best = iou
			} else {
				best = best.max(iou)
			}
		}
		bestMatch = best.mul(anyInd)
		if !bestMatch.ok() {
			return fail(fmt.Errorf("bestMatch: %w", bestMatch.err))
		}
	}

	// ---- tracked SSE：conf 平面一次 tracked gather + 宿主常量 t/w 向量，
	// 梯度 identity（与宿主折叠目标语义一致）----
	// 宿主向量：t_k = r_k − s_k + n_k；w_k = 0 仅当 (gated 且未赋值)
	confSig := hostF32(confSigP.Contiguous())
	confRaw := hostF32(confRawP.Contiguous())
	var bmPlane []float32
	if bestMatch.t != nil {
		bmPlane = hostF32(bestMatch.t.Contiguous())
	}
	nCell := make([]int, NC)
	for ci, n := range confN {
		b := ci / per
		rem := ci % per
		mi := rem / (chs * hw)
		rem2 := (rem % (chs * hw)) - 4*hw
		nCell[(mi*B+b)*hw+rem2] = n
	}
	tV := make([]float32, NC)
	wV := make([]float32, NC)
	for pos := range NC {
		s, r := confSig[pos], confRaw[pos]
		n := float32(nCell[pos])
		tV[pos] = r - s + n
		gated := bmPlane != nil && bmPlane[pos] > float32(l.IgnoreThresh)
		wV[pos] = 1
		if gated && nCell[pos] == 0 {
			wV[pos] = 0
		}
	}
	gAll, gerr := gotorch.IndexSelect(rawFlat, 0, plane.idxAll)
	if gerr != nil {
		return fail(gerr)
	}
	tT, terr := gotorch.TensorFrom(tV, []int{NC})
	if terr != nil {
		return fail(terr)
	}
	wT, terr := gotorch.TensorFrom(wV, []int{NC})
	if terr != nil {
		return fail(terr)
	}
	objSum := txx(gAll).sub(txx(tT)).pow2().mul(txx(wT)).sum()
	if !objSum.ok() {
		return fail(fmt.Errorf("objSum: %w", objSum.err))
	}
	if len(asgns) == 0 {
		// 无赋值：L = obj dense（w 已处理门控），L_cls = L_box = 0
		items := [3]float64{0, 0, scalarOf(objSum)}
		return items, objSum.t, nil
	}

	// ---- assigned-cell 收集（宿主）----
	confU := make([]struct {
		flat int
		cell cellRef
		n    int
	}, 0, len(confN))
	for ci, n := range confN {
		b := ci / per
		rem := ci % per
		mi := rem / (chs * hw)
		rem2 := (rem % (chs * hw)) - 4*hw // 去掉 conf 通道偏移 → j·LW+i
		confU = append(confU, struct {
			flat int
			cell cellRef
			n    int
		}{ci, cellRef{b, mi, rem2 % h.LW, rem2 / h.LW}, n})
	}
	clsU := make([]struct {
		flat int
		n    int
	}, 0, len(semN))
	for ci, n := range semN {
		clsU = append(clsU, struct {
			flat int
			n    int
		}{ci, n})
	}
	// 宿主取值（detached 小 gather）：conf/cls sig、bestMatch 门控值
	var clsSigHost []float32
	{
		idxs := make([]int64, 0, len(confU)+len(clsU))
		for _, cu := range confU {
			idxs = append(idxs, int64(cu.flat))
		}
		for _, cu := range clsU {
			idxs = append(idxs, int64(cu.flat))
		}
		it, cerr := mkIdx(idxs)
		if cerr != nil {
			return fail(cerr)
		}
		g, gerr := gotorch.Embedding(sigN1.Detach(), it)
		if gerr != nil {
			return fail(gerr)
		}
		v := hostF32(g)
		clsSigHost = v[len(confU):]
	}

	// ---- host decode：ciouDelta coef（与宿主路径逐式一致，值来自 gather）----
	sigF32 := func(v float32) float64 {
		return float64(float32(1 / (1 + math.Exp(-float64(v)))))
	}
	posOf := map[int]int{}
	for p, bi := range coefOrder {
		posOf[bi] = p
	}
	boxIdxs := make([]int64, 0, 4*len(coefOrder))
	for _, bi := range coefOrder {
		for cc := range 4 {
			boxIdxs = append(boxIdxs, int64(bi+cc*hw))
		}
	}
	var rawVals []float32
	{
		it, cerr := mkIdx(boxIdxs)
		if cerr != nil {
			return fail(cerr)
		}
		g, gerr := gotorch.Embedding(rawN1.Detach(), it)
		if gerr != nil {
			return fail(fmt.Errorf("rawTrk: %w", gerr))
		}
		rawVals = hostF32(g)
	}
	for _, a := range asgns {
		base := a.b*per + a.mi*chs*hw + a.j*h.LW + a.i
		pos := posOf[base]
		n := h.Mask[a.mi]
		px := (float64(a.i) + decodeXY(sigF32(rawVals[pos*4+0]), h.ScaleXY)) / float64(h.LW)
		py := (float64(a.j) + decodeXY(sigF32(rawVals[pos*4+1]), h.ScaleXY)) / float64(h.LH)
		r2 := float64(rawVals[pos*4+2])
		pw := math.Exp(r2) * h.Anchors[2*n] / l.NetW
		ph := math.Exp(float64(rawVals[pos*4+3])) * h.Anchors[2*n+1] / l.NetH
		dxp, dyp, dwp, dhp := ciouDelta([4]float64{px, py, pw, ph}, [4]float64{a.tx, a.ty, a.tw, a.th})
		scale := 2 - a.tw*a.th
		coef[base] = float64(coef[base]) + clipValue(dxp*scale*l.IoUNorm, l.MaxDelta)
		coef[base+hw] = float64(coef[base+hw]) + clipValue(dyp*scale*l.IoUNorm, l.MaxDelta)
		coef[base+2*hw] = float64(coef[base+2*hw]) + clipValue(dwp*math.Exp(r2)*scale*l.IoUNorm, l.MaxDelta)
		coef[base+3*hw] = float64(coef[base+3*hw]) + clipValue(dhp*math.Exp(r3v(rawVals, pos))*scale*l.IoUNorm, l.MaxDelta)
	}
	// averages_yolo_deltas：coef /= inBox（sem 通道中 sig < n 的个数）
	clsSlotOf := map[int]int{}
	for k, cu := range clsU {
		clsSlotOf[cu.flat] = k
	}
	for _, cu := range confU {
		inBox := 0
		for cl := range h.Classes {
			slot, ok := clsSlotOf[cu.flat+(1+cl)*hw]
			if !ok {
				continue
			}
			if float64(clsSigHost[slot]) < float64(semN[cu.flat+(1+cl)*hw]) {
				inBox++
			}
		}
		if inBox > 0 {
			for cc := range 4 {
				bi := cu.flat - 4*hw + cc*hw
				coef[bi] = float64(coef[bi]) / float64(inBox)
			}
		}
	}
	boxSum := 0.0
	coefVec := make([]float32, 0, 4*len(coefOrder))
	for _, bi := range coefOrder {
		for cc := range 4 {
			v := coef[bi+cc*hw]
			boxSum += v * v
			coefVec = append(coefVec, float32(v))
		}
	}

	// ---- 	// lc：非真值 cls 行 (r − (r−s)) = s；真值行 (r − (r−s+n)) = s−n —— 同一
	// tracked gather + 宿主 t 向量
	rows := kConfN(h, len(confU)) // 上界
	rowIdx := make([]int64, 0, rows+len(clsU))
	tRow := make([]float32, 0, rows+len(clsU))
	assigned := map[int]bool{}
	for ci := range semN {
		assigned[ci] = true
	}
	for _, cu := range confU {
		for cl := range h.Classes {
			fi := cu.flat + (1+cl)*hw
			if assigned[fi] {
				continue
			}
			rowIdx = append(rowIdx, int64(fi))
			tRow = append(tRow, 0) // 占位，下面填 r−s
		}
	}
	for _, cu := range clsU {
		rowIdx = append(rowIdx, int64(cu.flat))
		tRow = append(tRow, 0) // 占位，下面填 r−s+n
	}
	rowIt, cerr := mkIdx(rowIdx)
	if cerr != nil {
		return fail(cerr)
	}
	rowRaw, gerr := gotorch.Embedding(rawN1.Detach(), rowIt)
	if gerr != nil {
		return fail(gerr)
	}
	rowRawV := hostF32(rowRaw)
	rowSig, gerr := gotorch.Embedding(sigN1.Detach(), rowIt)
	if gerr != nil {
		return fail(gerr)
	}
	rowSigV := hostF32(rowSig)
	nRow := make([]float32, len(rowIdx))
	nonTruth := len(rowIdx) - len(clsU)
	for k, cu := range clsU {
		nRow[nonTruth+k] = float32(cu.n)
	}
	// 行 t′ = r − s + n（宿主常量）
	for k := range tRow {
		tRow[k] = rowRawV[k] - rowSigV[k] + nRow[k]
	}
	rowTrk, gerr := gotorch.IndexSelect(rawFlat, 0, rowIt) // tracked raw：t′ = r−s+n 常量，(g−t′) = s−n ✓
	if gerr != nil {
		return fail(gerr)
	}
	tRT, terr := gotorch.TensorFrom(tRow, []int{len(tRow)})
	if terr != nil {
		return fail(terr)
	}
	lc := txx(rowTrk).sub(txx(tRT)).pow2().sum()
	if !lc.ok() {
		return fail(fmt.Errorf("lc: %w", lc.err))
	}

	// lbox：Σ coef·(raw0 − raw)，值恒 0、梯度 −coef（首位补零绕开标量分支）
	if len(coefVec) == 0 {
		return fail(fmt.Errorf("v4GPU: assignments without box cells"))
	}
	padIdxs := append([]int64{boxIdxs[0]}, boxIdxs...)
	padCoef := append([]float32{0}, coefVec...)
	boxIt, cerr := mkIdx(padIdxs)
	if cerr != nil {
		return fail(cerr)
	}
	rawTrk, gerr := gotorch.Embedding(rawN1, boxIt)
	if gerr != nil {
		return fail(gerr)
	}
	coefT, terr := gotorch.TensorFrom(padCoef, []int{len(padCoef)})
	if terr != nil {
		return fail(terr)
	}
	drD, derr := rawTrk.Detach().View(-1)
	if derr != nil {
		return fail(derr)
	}
	drT, terr2 := rawTrk.View(-1)
	if terr2 != nil {
		return fail(terr2)
	}
	dr := txx(drD).sub(txx(drT))
	lbox := txx(coefT).mul(dr).sum()
	if !lbox.ok() {
		return fail(fmt.Errorf("lbox: %w", lbox.err))
	}

	// 标量合成：pad2（Embedding 自复制 [2,1]）后同形 Add，×0.5 还原
	padIdx2, cerr := mkIdx([]int64{0, 0})
	if cerr != nil {
		return fail(cerr)
	}
	pad2 := func(x tx) tx {
		return x.bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			v, verr := t.View(1, 1)
			if verr != nil {
				return nil, verr
			}
			return gotorch.Embedding(v, padIdx2)
		})
	}
	pre := pad2(lc).add(pad2(objSum)).add(pad2(lbox))
	total := pre.sum().muls(0.5)
	if !pre.ok() || !total.ok() {
		return fail(firstErr(pre.err, total.err))
	}
	items := [3]float64{boxSum, scalarOf(lc), scalarOf(objSum)}
	return items, total.t, nil
}

// r3v 取 rawVals[pos*4+3]。
func r3v(rawVals []float32, pos int) float64 {
	return float64(rawVals[pos*4+3])
}

// kConfN 估算非真值 cls 行数上界。
func kConfN(h *V4HeadSpec, kConf int) int {
	return kConf * h.Classes
}
