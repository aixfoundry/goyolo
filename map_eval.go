package goyolo

import (
	"sort"
)

// Ultralytics 8.4 口径的 mAP 评估（engine/validator.py match_predictions +
// utils/metrics.py ap_per_class/compute_ap 的逐位转写）：每 IoU 阈值贪心
// 一对一匹配（IoU 降序，先去重预测列再去重真值行），101 点插值 PR 曲线下
// 面积；类别集 = target 中出现的类别，无预测类别 AP 记 0 并参与均值。
// 与 pycocotools COCOeval 口径不同（后者为全点连续面积 + maxDets 语义）。

// MAPDet is one detection in source-image pixel coordinates (Letterbox
// ScaleRect output); score-descending order is applied inside EvaluateMAP.
type MAPDet struct {
	Cls            int
	Score          float32
	X1, Y1, X2, Y2 float64
}

// MAPLabel is one YOLO-format ground-truth row: class + normalized center
// xywh (the label .txt convention).
type MAPLabel struct {
	Cls int
	X   float64
	Y   float64
	W   float64
	H   float64
}

// MAPImage is one image's evaluation input: detections plus its YOLO labels
// and source dimensions.
type MAPImage struct {
	Dets   []MAPDet
	Labels []MAPLabel
	W      float64 // source width in pixels
	H      float64 // source height in pixels
}

// MAPScores are the headline ultralytics metrics.
type MAPScores struct {
	MAP50   float64 // mAP@0.5
	MAP5095 float64 // mAP@0.5:0.95
	NC      int     // classes with ground truth
	NImages int
	NDets   int
	NLabels int
}

// mAPMaxDet mirrors ultralytics default.yaml max_det.
const mAPMaxDet = 300

// EvaluateMAP computes mAP50 / mAP50-95 over the images.
func EvaluateMAP(imgs []MAPImage) MAPScores {
	var m MAPScores
	m.NImages = len(imgs)
	type pred struct {
		cls  int
		conf float32
		tp   [10]bool
	}
	var preds []pred
	for _, im := range imgs {
		m.NLabels += len(im.Labels)
		dets := append([]MAPDet(nil), im.Dets...)
		sort.SliceStable(dets, func(i, j int) bool { return dets[i].Score > dets[j].Score })
		if len(dets) > mAPMaxDet {
			dets = dets[:mAPMaxDet]
		}
		m.NDets += len(dets)
		base := len(preds)
		for _, d := range dets {
			preds = append(preds, pred{cls: d.Cls, conf: d.Score})
		}
		if len(dets) == 0 || len(im.Labels) == 0 {
			continue
		}
		gt := make([][4]float64, len(im.Labels)) // xyxy source pixels
		for i, l := range im.Labels {
			gt[i] = [4]float64{(l.X - l.W/2) * im.W, (l.Y - l.H/2) * im.H, (l.X + l.W/2) * im.W, (l.Y + l.H/2) * im.H}
		}
		iou := make([][]float64, len(gt))
		for g := range gt {
			iou[g] = make([]float64, len(dets))
			for p, d := range dets {
				iou[g][p] = iouXYXY(gt[g], [4]float64{d.X1, d.Y1, d.X2, d.Y2})
			}
		}
		for ti := range 10 { // iouv 0.5:0.95:0.05
			t := 0.5 + 0.05*float64(ti)
			type match struct {
				g, p int
				v    float64
			}
			var ms []match
			for g := range gt {
				for p := range dets {
					if dets[p].Cls == im.Labels[g].Cls && iou[g][p] >= t {
						ms = append(ms, match{g, p, iou[g][p]})
					}
				}
			}
			if len(ms) == 0 {
				continue
			}
			sort.Slice(ms, func(i, j int) bool {
				if ms[i].v != ms[j].v {
					return ms[i].v > ms[j].v
				}
				return ms[i].p < ms[j].p // numpy argsort[::-1] 的并列退化序近似
			})
			seenP := make([]bool, len(dets))
			seenG := make([]bool, len(gt))
			for _, x := range ms { // np.unique(col) 先去重预测，再 np.unique(row) 去重真值
				if seenP[x.p] {
					continue
				}
				seenP[x.p] = true
				if seenG[x.g] {
					continue
				}
				seenG[x.g] = true
				preds[base+x.p].tp[ti] = true
			}
		}
	}
	if m.NDets == 0 || m.NLabels == 0 {
		return m
	}
	// ap_per_class：按 conf 降序累计 TP/FP
	sort.SliceStable(preds, func(i, j int) bool { return preds[i].conf > preds[j].conf })
	var classList []int
	seen := map[int]bool{}
	for _, im := range imgs {
		for _, lb := range im.Labels {
			if !seen[lb.Cls] {
				seen[lb.Cls] = true
				classList = append(classList, lb.Cls)
			}
		}
	}
	sort.Ints(classList) // np.unique 有序
	m.NC = len(classList)
	ap := make([][]float64, len(classList))
	nLof := func(c int) int {
		n := 0
		for _, im := range imgs {
			for _, lb := range im.Labels {
				if lb.Cls == c {
					n++
				}
			}
		}
		return n
	}
	for ci, c := range classList {
		row := make([]float64, 10)
		var sel []int
		for i, p := range preds {
			if p.cls == c {
				sel = append(sel, i)
			}
		}
		if nL := nLof(c); len(sel) > 0 && nL > 0 {
			for j := range 10 {
				var tpc, fpc float64
				var rec, prec []float64
				for _, i := range sel {
					if preds[i].tp[j] {
						tpc++
					} else {
						fpc++
					}
					rec = append(rec, tpc/float64(nL))
					prec = append(prec, tpc/(tpc+fpc))
				}
				row[j] = computeAP(rec, prec)
			}
		}
		ap[ci] = row
	}
	sum50, sum := 0.0, 0.0
	for _, row := range ap {
		sum50 += row[0]
		for _, v := range row {
			sum += v
		}
	}
	n := float64(len(ap))
	m.MAP50 = sum50 / n
	m.MAP5095 = sum / (n * 10)
	return m
}

// computeAP is ultralytics metrics.compute_ap: sentinel-padded PR curve,
// precision envelope, 101-point interpolated area (np.trapezoid).
func computeAP(rec, prec []float64) float64 {
	last := 1.0
	if len(rec) > 0 {
		last = rec[len(rec)-1]
	}
	mrec := append(append([]float64{0}, rec...), last, 1)
	mpre := append(append([]float64{1}, prec...), 0, 0)
	for i := len(mpre) - 2; i >= 0; i-- { // precision envelope（右向左累计最大）
		if mpre[i] < mpre[i+1] {
			mpre[i] = mpre[i+1]
		}
	}
	sum := 0.0
	prev := interp1(0, mrec, mpre)
	for i := 1; i <= 100; i++ {
		x := float64(i) / 100
		y := interp1(x, mrec, mpre)
		sum += (x - float64(i-1)/100) * (y + prev) / 2
		prev = y
	}
	return sum
}

// interp1 is np.interp for an increasing xp: right-continuous at repeated
// abscissas (numpy 内部先 upper-bound 再取右端点值).
func interp1(x float64, xp, fp []float64) float64 {
	hi := sort.Search(len(xp), func(i int) bool { return xp[i] > x })
	if hi == 0 {
		return fp[0]
	}
	if hi == len(xp) {
		return fp[len(xp)-1]
	}
	lo := hi - 1
	if xp[hi] == xp[lo] { // 重复 xp 区间内：numpy 取右端 fp
		return fp[hi]
	}
	w := (x - xp[lo]) / (xp[hi] - xp[lo])
	return fp[lo] + w*(fp[hi]-fp[lo])
}

func iouXYXY(a, b [4]float64) float64 {
	x1, y1 := max(a[0], b[0]), max(a[1], b[1])
	x2, y2 := min(a[2], b[2]), min(a[3], b[3])
	inter := max(0, x2-x1) * max(0, y2-y1)
	if inter == 0 {
		return 0
	}
	areaA := (a[2] - a[0]) * (a[3] - a[1])
	areaB := (b[2] - b[0]) * (b[3] - b[1])
	return inter / (areaA + areaB - inter)
}
