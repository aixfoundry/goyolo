package train

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
)

// V6Loss transcribes the meituan YOLOv6 ComputeLoss (models/losses/loss.py)
// for the released yolov6n checkpoint: anchor-free TAL assignment (topk 13,
// alpha 1.0, beta 6.0 — plain one-hot target scores, no soft-label
// normalization), VarifocalLoss on the sigmoid probabilities, GIoU box loss
// and the two-bin DFL cross entropy, each divided by target_scores_sum when
// it exceeds 1 and combined with weights iou 2.5 / dfl 0.5 / class 1.0
// (ComputeLoss defaults: use_dfl, reg_max 16, warmup 0 → the formal TAL
// assigner runs from epoch 0). The head feeds raw class logits and raw
// reg_preds_dist logits, so the loss applies the sigmoid itself.
type V6Loss struct {
	nc     int
	regMax int
	imgW   int
	imgH   int
	// fpn strides, level order 8/16/32 (anchors flattened in that order)
	strides []int
}

// NewV6Loss builds the loss; defaults match the ComputeLoss constructor.
func NewV6Loss(nc, imgW, imgH int) *V6Loss {
	return &V6Loss{nc: nc, regMax: 16, imgW: imgW, imgH: imgH, strides: []int{8, 16, 32}}
}

// v6Assign is the assigner output in flat row-major slices.
type v6Assign struct {
	// tgtScores [b*A*nc]: one-hot classification targets (0/1)
	tgtScores []float32
	// tgtBoxGrid [b*A*4]: assigned gt box in grid-unit xyxy
	tgtBoxGrid []float32
	// fgIdx [P]: flattened anchor indices (b*A+a) of foreground anchors
	fgIdx []int32
}

// runAssignV6 mirrors TaskAlignedAssigner (tal_assigner.py) over detached
// predictions: pdScores are the sigmoid probabilities [b*A*nc], pdBoxes the
// pixel xyxy predictions [b*A*4], anchorXY the pixel anchor points [A*2].
func runAssignV6(batches [][]Target, pdScores, pdBoxes, anchorXY []float32, aCount, nc, topk int, imgW, imgH int, stridesPer []float32) *v6Assign {
	b := len(batches)
	nMax := 1
	for _, objs := range batches {
		nMax = max(nMax, len(objs))
	}
	const eps = 1e-9

	// preprocess + xywh2xyxy → padded pixel xyxy per image
	gt := make([][][4]float64, b)
	gtCls := make([][]int32, b)
	gtOK := make([][]bool, b)
	for i, objs := range batches {
		rows := make([][4]float64, nMax)
		cls := make([]int32, nMax)
		ok := make([]bool, nMax)
		for j := range nMax {
			cls[j] = int32(nc) // background sentinel
			if j < len(objs) {
				o := objs[j]
				w, h := float64(o.W)*float64(imgW), float64(o.H)*float64(imgH)
				cx, cy := float64(o.X)*float64(imgW), float64(o.Y)*float64(imgH)
				rows[j] = [4]float64{cx - w/2, cy - h/2, cx + w/2, cy + h/2}
				cls[j] = int32(o.Cls)
				ok[j] = true
			}
		}
		gt[i], gtCls[i], gtOK[i] = rows, cls, ok
	}

	asn := &v6Assign{
		tgtScores:  make([]float32, b*aCount*nc),
		tgtBoxGrid: make([]float32, b*aCount*4),
	}

	for i := range b {
		// align metric: score^1.0 × iou^6.0 (get_box_metrics)
		align := make([][]float64, nMax)
		ovs := make([][]float64, nMax)
		for g := range nMax {
			align[g] = make([]float64, aCount)
			ovs[g] = make([]float64, aCount)
			if !gtOK[i][g] {
				continue
			}
			gb := gt[i][g]
			gArea := (gb[2] - gb[0]) * (gb[3] - gb[1])
			gc := int(gtCls[i][g])
			for a := range aCount {
				off := (i*aCount + a) * 4
				pb := [4]float64{float64(pdBoxes[off]), float64(pdBoxes[off+1]),
					float64(pdBoxes[off+2]), float64(pdBoxes[off+3])}
				pArea := (pb[2] - pb[0]) * (pb[3] - pb[1])
				iw := min(pb[2], gb[2]) - max(pb[0], gb[0])
				ih := min(pb[3], gb[3]) - max(pb[1], gb[1])
				if iw < 0 {
					iw = 0
				}
				if ih < 0 {
					ih = 0
				}
				inter := iw * ih
				iou := inter / (gArea + pArea - inter + eps)
				ovs[g][a] = iou
				s := float64(pdScores[(i*aCount+a)*nc+gc])
				align[g][a] = s * math.Pow(iou, 6.0)
			}
		}
		// select_topk_candidates + select_candidates_in_gts
		isTopk := make([][]bool, nMax)
		inGts := make([][]bool, nMax)
		for g := range nMax {
			isTopk[g] = make([]bool, aCount)
			inGts[g] = make([]bool, aCount)
			if !gtOK[i][g] {
				continue
			}
			gb := gt[i][g]
			for a := range aCount {
				ax, ay := float64(anchorXY[a*2]), float64(anchorXY[a*2+1])
				d := min(ax-gb[0], gb[2]-ax)
				d = min(d, ay-gb[1])
				d = min(d, gb[3]-ay)
				inGts[g][a] = d > eps
			}
			// torch.topk largest; alignment metrics are continuous fp64 so
			// ties are pathological — order by value, stable on equal keys
			idx := make([]int, aCount)
			for a := range idx {
				idx[a] = a
			}
			for x := 1; x < len(idx); x++ {
				for y := x; y > 0 && align[g][idx[y]] > align[g][idx[y-1]]; y-- {
					idx[y], idx[y-1] = idx[y-1], idx[y]
				}
			}
			for k := range topk {
				isTopk[g][idx[k]] = true
			}
		} // mask_pos = topk × in_gts × mask_gt; conflicts resolved by highest
		// overlap (select_highest_overlaps)
		best := make([]int, aCount)
		for a := range best {
			best[a] = -1
		}
		for g := range nMax {
			if !gtOK[i][g] {
				continue
			}
			for a := range aCount {
				if !isTopk[g][a] || !inGts[g][a] {
					continue
				}
				if best[a] == -1 || ovs[g][a] > ovs[best[a]][a] {
					best[a] = g
				}
			}
		}
		// get_targets: one-hot scores, gt boxes rescaled to grid units
		for a := range aCount {
			g := best[a]
			if g == -1 {
				continue
			}
			flat := i*aCount + a
			asn.fgIdx = append(asn.fgIdx, int32(flat))
			asn.tgtScores[flat*nc+int(gtCls[i][g])] = 1
			for c := range 4 {
				asn.tgtBoxGrid[flat*4+c] = float32(gt[i][g][c] / float64(stridesPer[a]))
			}
		}
	}
	return asn
}

// v6Anchors builds the train-mode anchor points [(i+0.5)·stride] per level
// (generate_anchors is_eval=False, mode='af'), row-major h·w per level.
func v6Anchors(shapes [][2]int, strides []int) (points, stridesPer []float32) {
	for lvl, sh := range shapes {
		for j := range sh[0] {
			for i := range sh[1] {
				points = append(points, float32((float64(i)+0.5)*float64(strides[lvl])),
					float32((float64(j)+0.5)*float64(strides[lvl])))
				stridesPer = append(stridesPer, float32(strides[lvl]))
			}
		}
	}
	return points, stridesPer
}

// Loss computes the loss items ([iou, dfl, cls] as the engine reports them)
// and the differentiable total.
//
//	clsLogits [b,A,nc] raw class scores (sigmoid applied here),
//	distri [b,A,(regMax+1)*4] raw reg_preds_dist logits.
func (l *V6Loss) Loss(clsLogits, distri *gotorch.Tensor[float32], batches [][]Target) ([3]float64, *gotorch.Tensor[float32], error) {
	fail := func(err error) ([3]float64, *gotorch.Tensor[float32], error) {
		return [3]float64{}, nil, fmt.Errorf("goyolo/train: %w", err)
	}
	bs := clsLogits.Shape()[0]
	A := clsLogits.Shape()[1]
	nc := l.nc
	regMax := l.regMax

	points, stridesPer := v6Anchors(v6Shapes(l.strides), l.strides)

	// decode: softmax over bins × proj → ltrb → dist2bbox (bbox_decode)
	proj, err := gotorch.Arange[float32](0, float32(regMax+1), 1)
	if err != nil {
		return fail(err)
	}
	projCol, err := proj.Reshape(regMax+1, 1)
	if err != nil {
		return fail(err)
	}
	soft := txx(distri).bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
		return t.Reshape(bs*A, 4, regMax+1)
	}).bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
		return t.Softmax(2)
	}).bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
		return t.MatMul(projCol)
	}).bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
		return t.Reshape(bs, A, 4)
	})
	if !soft.ok() {
		return fail(soft.err)
	}
	ancT, err := gotorch.TensorFrom(gridPoints(points, stridesPer), []int{1, A, 2})
	if err != nil {
		return fail(err)
	}
	chs, err := soft.t.Chunk(2, 2) // lt, rb [b,A,2]
	if err != nil {
		return fail(err)
	}
	x1y1 := txx(ancT).sub(txx(chs[0]))
	x2y2 := txx(ancT).add(txx(chs[1]))
	if !x1y1.ok() || !x2y2.ok() {
		return fail(firstErr(x1y1.err, x2y2.err))
	}
	pbCat, err := x1y1.t.Cat([]*gotorch.Tensor[float32]{x2y2.t}, 2)
	if err != nil {
		return fail(err)
	}
	predBoxes := txx(pbCat) // [b,A,4] grid-unit xyxy

	// assigner inputs are pixel space (torch: pred_bboxes.detach()*stride)
	pbd := hostF32(predBoxes.t)
	pdPix := make([]float32, len(pbd))
	for i := range bs {
		for k := range A {
			s := stridesPer[k]
			dst := pdPix[(i*A+k)*4:]
			src := pbd[(i*A+k)*4 : (i*A+k)*4+4]
			dst[0], dst[1] = src[0]*s, src[1]*s
			dst[2], dst[3] = src[2]*s, src[3]*s
		}
	}
	probs := txx(clsLogits).bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
		return t.Sigmoid()
	})
	if !probs.ok() {
		return fail(probs.err)
	}
	asn := runAssignV6(batches, hostF32(probs.t), pdPix, points, A, nc, 13, l.imgW, l.imgH, stridesPer)
	P := len(asn.fgIdx)

	// classification: VarifocalLoss
	//   weight = 0.75·p²·(1−label) + target_score·label
	//   loss   = Σ BCE(p, target_score) · weight, / tsSum when tsSum > 1
	tsSum := float32(0)
	for _, v := range asn.tgtScores {
		tsSum += v
	}
	targetT, err := gotorch.TensorFrom(asn.tgtScores, []int{bs, A, nc})
	if err != nil {
		return fail(err)
	}
	bce, err := gotorch.BceLoss(probs.t, targetT, nil, gotorch.ReduceNone)
	if err != nil {
		return fail(err)
	}
	// label == target_scores (fg cells carry their one-hot score), so
	// weight = 0.75·p²·(1−tgt) + tgt
	oneMinus := txx(targetT).rsubs(1)
	bgW := txx(probs.t).mul(txx(probs.t)).mul(oneMinus).muls(0.75)
	weightT := bgW.add(txx(targetT))
	clsLoss := txx(bce).mul(weightT).sum().muls(1.0)
	if tsSum > 1 {
		clsLoss = clsLoss.divs(tsSum)
	}
	if !clsLoss.ok() {
		return fail(firstErr(oneMinus.err, bgW.err, weightT.err, clsLoss.err))
	}

	// box losses on the fg rows
	boxLoss, dflLoss := tx{}, tx{}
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
		pbFg := predBoxes.bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return t.Reshape(bs*A, 4)
		}).bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return gotorch.IndexSelect(t, 0, fgIdxT)
		})
		if !pbFg.ok() {
			return fail(pbFg.err)
		}
		tbT, err := gotorch.TensorFrom(fgRows(asn.tgtBoxGrid, asn.fgIdx), []int{P, 4})
		if err != nil {
			return fail(err)
		}
		// bbox_weight = target_scores.sum(-1) — 1 for one-hot fg rows
		wFg := make([]float32, P)
		for k := range wFg {
			wFg[k] = 1
		}
		wFgT, err := gotorch.TensorFrom(wFg, []int{P, 1})
		if err != nil {
			return fail(err)
		}

		// GIoU (figure_iou.py iou_type='giou', box_format xyxy, eps 1e-10:
		// eps lands on the h terms, the union and the convex area)
		e := float32(1e-10)
		chunks4 := func(t *gotorch.Tensor[float32]) []tx {
			parts, err := t.Chunk(4, 1)
			out := make([]tx, len(parts))
			for i, p := range parts {
				out[i] = tx{t: p, err: err}
			}
			return out
		}
		b1, b2 := chunks4(pbFg.t), chunks4(tbT)
		w1 := b1[2].sub(b1[0])
		h1 := b1[3].sub(b1[1]).adds(e)
		w2 := b2[2].sub(b2[0])
		h2 := b2[3].sub(b2[1]).adds(e)
		inter := b1[2].min(b2[2]).sub(b1[0].max(b2[0])).clampMin(0).
			mul(b1[3].min(b2[3]).sub(b1[1].max(b2[1])).clampMin(0))
		union := w1.mul(h1).add(w2.mul(h2)).sub(inter).adds(e)
		iou := inter.div(union)
		cArea := b1[2].max(b2[2]).sub(b1[0].min(b2[0])).
			mul(b1[3].max(b2[3]).sub(b1[1].min(b2[1]))).adds(e)
		giou := iou.sub(cArea.sub(union).div(cArea))
		liou := giou.rsubs(1).mul(txx(wFgT)).sum()
		if tsSum > 1 {
			liou = liou.divs(tsSum)
		}
		liou = liou.muls(2.5)
		if !liou.ok() {
			return fail(liou.err)
		}
		boxLoss = liou

		// DFL: bbox2dist(anchor_points_s, target_grid_xyxy, reg_max) then
		// the two-bin CE on raw logits (F.cross_entropy == −log_softmax
		// gather), mean over the 4 distances, × weight, sum
		tg := fgRows(asn.tgtBoxGrid, asn.fgIdx)
		ltRb := make([]float32, P*4)
		for k := range P {
			gi := int(asn.fgIdx[k]) % A
			ltRb[k*4] = points[gi*2]/stridesPer[gi] - tg[k*4]
			ltRb[k*4+1] = points[gi*2+1]/stridesPer[gi] - tg[k*4+1]
			ltRb[k*4+2] = tg[k*4+2] - points[gi*2]/stridesPer[gi]
			ltRb[k*4+3] = tg[k*4+3] - points[gi*2+1]/stridesPer[gi]
		}
		tl := make([]float32, P*4)
		tr := make([]float32, P*4)
		wl := make([]float32, P*4)
		wr := make([]float32, P*4)
		for k := range P * 4 {
			d := ltRb[k]
			if d < 0 {
				d = 0
			}
			if d > float32(regMax)-0.01 {
				d = float32(regMax) - 0.01
			}
			tl[k] = float32(int64(d))
			tr[k] = tl[k] + 1
			wl[k] = tr[k] - d
			wr[k] = 1 - wl[k]
		}
		tlT, err := gotorch.TensorFrom(int64SliceF(tl), []int{P * 4, 1})
		if err != nil {
			return fail(err)
		}
		trT, err := gotorch.TensorFrom(int64SliceF(tr), []int{P * 4, 1})
		if err != nil {
			return fail(err)
		}
		wlT, err := gotorch.TensorFrom(wl, []int{P, 4})
		if err != nil {
			return fail(err)
		}
		wrT, err := gotorch.TensorFrom(wr, []int{P, 4})
		if err != nil {
			return fail(err)
		}
		logp := txx(distri).bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return t.Reshape(bs*A, 4, regMax+1)
		}).bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return gotorch.IndexSelect(t, 0, fgIdxT)
		}).bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return t.Reshape(P*4, regMax+1)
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
		dfl := gtl.mul(txx(wlT)).add(gtr.mul(txx(wrT))).neg().
			bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
				return t.Mean(-1)
			}).bind(func(t *gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
			return t.Reshape(P, 1)
		}).mul(txx(wFgT)).sum()
		if tsSum > 1 {
			dfl = dfl.divs(tsSum)
		}
		dfl = dfl.muls(0.5)
		if !dfl.ok() {
			return fail(dfl.err)
		}
		dflLoss = dfl
	}

	total := boxLoss.add(dflLoss).add(clsLoss)
	if !total.ok() {
		return fail(total.err)
	}
	items := [3]float64{scalarOf(boxLoss), scalarOf(dflLoss), scalarOf(clsLoss)}
	return items, total.t, nil
}

func v6Shapes(strides []int) [][2]int {
	out := make([][2]int, len(strides))
	for i, s := range strides {
		out[i] = [2]int{640 / s, 640 / s}
	}
	return out
}

func gridPoints(points, stridesPer []float32) []float32 {
	out := make([]float32, len(points))
	for i := range stridesPer {
		out[i*2] = points[i*2] / stridesPer[i]
		out[i*2+1] = points[i*2+1] / stridesPer[i]
	}
	return out
}

func int64SliceF(v []float32) []int64 {
	out := make([]int64, len(v))
	for i, x := range v {
		out[i] = int64(x)
	}
	return out
}
