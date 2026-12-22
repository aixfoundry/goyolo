package train

import (
	"iter"
	"math"
	"sort"

	"github.com/aixfoundry/gotorch"
)

// Target is one ground-truth object in normalized xywh (ultralytics label).
type Target struct {
	Cls        float32
	X, Y, W, H float32
}

// EnableGrad turns the parameters of an inference-loaded model back into
// trainable leaves (LoadStateTensors disables grad for graph-free inference).
func EnableGrad[T gotorch.DType](m interface {
	Parameters() iter.Seq2[string, *gotorch.Tensor[T]]
}) error {
	for _, p := range m.Parameters() {
		if err := p.SetRequiresGrad(true); err != nil {
			return err
		}
	}
	return nil
}

// assigner mirrors ultralytics TaskAlignedAssigner (tal.py defaults:
// topk=10, alpha=0.5, beta=6.0, stride_val=16, eps=1e-9) as plain Go loops
// over detached predictions; it produces the constant targets the loss
// differentiates against.
type assigner struct {
	topk, nc  int
	alpha     float64
	beta      float64
	strideVal float64
	eps       float64
	b         int
	nMax      int
	aCount    int
	// per-image ground truth in pixel xyxy (original boxes) and validity
	gtXYXY  [][]float32
	gtValid [][]bool
	gtCls   [][]float32
}

// assignment is the assigner output in flat row-major slices.
type assignment struct {
	// tgtScores [b*A*nc]: normalized soft classification targets
	tgtScores []float32
	// tgtBoxGrid [b*A*4]: assigned gt box in grid-unit xyxy (pixel/stride)
	tgtBoxGrid []float32
	// fgIdx [P]: flattened anchor indices (b*A+a) of foreground anchors
	fgIdx []int32
	// fgWeight [P]: per-anchor target score sum
	fgWeight []float32
}

// runAssign executes the full assignment.
//
//	pdScores [b*A*nc] sigmoid scores, pdBoxes [b*A*4] predicted pixel xyxy,
//	anchorXY [A*2] anchor centers in pixels, strides [A] per-anchor stride,
//	gts per image (normalized xywh).
func runAssign(batches [][]Target, pdScores, pdBoxes, anchorXY, strides []float32, aCount, nc, topk, topk2 int, imgsz int) *assignment {
	b := len(batches)
	nMax := 0
	for _, ts := range batches {
		if len(ts) > nMax {
			nMax = len(ts)
		}
	}
	a := &assigner{topk: topk, nc: nc, alpha: 0.5, beta: 6.0,
		strideVal: 16, eps: 1e-9, b: b, nMax: nMax, aCount: aCount}
	a.gtXYXY = make([][]float32, b)
	a.gtValid = make([][]bool, b)
	a.gtCls = make([][]float32, b)
	// enlarged boxes (small sides widened to strideVal about the center) for
	// the candidate gate; overlap uses the original boxes.
	enlarged := make([][]float32, b)
	for i, ts := range batches {
		a.gtXYXY[i] = make([]float32, nMax*4)
		enlarged[i] = make([]float32, nMax*4)
		a.gtValid[i] = make([]bool, nMax)
		a.gtCls[i] = make([]float32, nMax)
		for j, t := range ts {
			// square letterbox: pixel scale is imgsz on both axes; stride_val
			// widening happens in pixel units (tal.py wh < stride_val)
			ow := t.W * float32(imgsz)
			oh := t.H * float32(imgsz)
			if ow < float32(a.strideVal) {
				ow = float32(a.strideVal)
			}
			if oh < float32(a.strideVal) {
				oh = float32(a.strideVal)
			}
			cx, cy := t.X*float32(imgsz), t.Y*float32(imgsz)
			orig := a.gtXYXY[i][j*4 : j*4+4]
			orig[0], orig[1], orig[2], orig[3] = cx-t.W*float32(imgsz)/2, cy-t.H*float32(imgsz)/2, cx+t.W*float32(imgsz)/2, cy+t.H*float32(imgsz)/2
			ocx, ocy := (orig[0]+orig[2])/2, (orig[1]+orig[3])/2
			en := enlarged[i][j*4 : j*4+4]
			en[0], en[1], en[2], en[3] = ocx-ow/2, ocy-oh/2, ocx+ow/2, ocy+oh/2
			a.gtValid[i][j] = true
			a.gtCls[i][j] = t.Cls
		}
	}

	// select_candidates_in_gts + get_box_metrics
	maskIn := make([]bool, b*nMax*aCount)
	align := make([]float64, b*nMax*aCount)
	overlap := make([]float64, b*nMax*aCount)
	for i := range b {
		for j := range nMax {
			if !a.gtValid[i][j] {
				continue
			}
			en := enlarged[i][j*4 : j*4+4]
			orig := a.gtXYXY[i][j*4 : j*4+4]
			for k := range aCount {
				ax, ay := float64(anchorXY[k*2]), float64(anchorXY[k*2+1])
				if ax-float64(en[0]) <= a.eps || ay-float64(en[1]) <= a.eps ||
					float64(en[2])-ax <= a.eps || float64(en[3])-ay <= a.eps {
					continue
				}
				idx := (i*nMax+j)*aCount + k
				maskIn[idx] = true
				ov := ciou(orig, pdBoxes[(i*aCount+k)*4:(i*aCount+k)*4+4])
				overlap[idx] = ov
				align[idx] = math.Pow(float64(pdScores[(i*aCount+k)*nc+int(a.gtCls[i][j])]), a.alpha) *
					math.Pow(ov, a.beta)
			}
		}
	}

	// select_topk_candidates + mask_pos, then conflict resolution
	fgMask := make([]bool, b*aCount)
	gtOf := make([]int, b*aCount) // chosen gt per fg anchor
	maskPos := make([]float32, b*nMax*aCount)
	for i := range b {
		for j := range nMax {
			if !a.gtValid[i][j] {
				continue
			}
			row := align[(i*nMax+j)*aCount : (i*nMax+j+1)*aCount]
			ids := make([]int, aCount)
			for k := range ids {
				ids[k] = k
			}
			sort.SliceStable(ids, func(p, q int) bool { return row[ids[p]] > row[ids[q]] })
			count := make([]int, aCount)
			for t := range a.topk {
				idx := ids[t] // topk_mask is true for every real gt
				count[idx]++
			}
			for k := range aCount {
				if count[k] == 1 && maskIn[(i*nMax+j)*aCount+k] {
					maskPos[(i*nMax+j)*aCount+k] = 1
				}
			}
		}
		// select_highest_overlaps: first claiming gt wins, later conflicts
		// re-assign by highest overlap
		for k := range aCount {
			owner, any := -1, false
			for j := range nMax {
				if maskPos[(i*nMax+j)*aCount+k] > 0 {
					if !any {
						owner, any = j, true
					} else {
						if overlap[(i*nMax+owner)*aCount+k] < overlap[(i*nMax+j)*aCount+k] {
							owner = j
						}
					}
				}
			}
			if any {
				fgMask[i*aCount+k] = true
				gtOf[i*aCount+k] = owner
			}
		}
	}

	// topk2 filter (the one2one assigner): keep only the align-best anchor
	// per gt; anchors whose assigned gt dropped them leave the fg set
	if topk2 > 0 && topk2 != topk {
		for i := range b {
			for j := range nMax {
				if !a.gtValid[i][j] {
					continue
				}
				best, bestK := -1.0, -1
				for k := range aCount {
					if maskPos[(i*nMax+j)*aCount+k] > 0 {
						if v := align[(i*nMax+j)*aCount+k]; v > best {
							best, bestK = v, k
						}
					}
				}
				for k := range aCount {
					if k != bestK {
						maskPos[(i*nMax+j)*aCount+k] = 0
					}
				}
			}
		}
		for k := range b * aCount {
			if fgMask[k] && maskPos[(k/aCount*nMax+gtOf[k])*aCount+k%aCount] == 0 {
				fgMask[k] = false
			}
		}
	}

	// get_targets + normalize
	out := &assignment{
		tgtScores:  make([]float32, b*aCount*nc),
		tgtBoxGrid: make([]float32, b*aCount*4),
	}
	// pos_align_metrics / pos_overlaps per (i, j)
	posAlign := make([]float64, b*nMax)
	posOv := make([]float64, b*nMax)
	for i := range b {
		for j := range nMax {
			best, bestOv := 0.0, 0.0
			for k := range aCount {
				if maskPos[(i*nMax+j)*aCount+k] > 0 {
					best = max(best, align[(i*nMax+j)*aCount+k])
					bestOv = max(bestOv, overlap[(i*nMax+j)*aCount+k])
				}
			}
			posAlign[i*nMax+j] = best
			posOv[i*nMax+j] = bestOv
		}
	}
	for i := range b {
		for k := range aCount {
			if !fgMask[i*aCount+k] {
				continue
			}
			j := gtOf[i*aCount+k]
			s := strides[k]
			g := a.gtXYXY[i][j*4 : j*4+4]
			out.tgtBoxGrid[(i*aCount+k)*4+0] = g[0] / s
			out.tgtBoxGrid[(i*aCount+k)*4+1] = g[1] / s
			out.tgtBoxGrid[(i*aCount+k)*4+2] = g[2] / s
			out.tgtBoxGrid[(i*aCount+k)*4+3] = g[3] / s
			c := int(a.gtCls[i][j])
			out.tgtScores[(i*aCount+k)*nc+c] = 1
		}
	}
	// second pass: norm_align_metric = amax over gt of the normalized align
	normAlign := make([]float64, b*aCount)
	for i := range b {
		for k := range aCount {
			best := 0.0
			for j := range nMax {
				if maskPos[(i*nMax+j)*aCount+k] == 0 || posAlign[i*nMax+j] <= 0 {
					continue
				}
				v := align[(i*nMax+j)*aCount+k] * posOv[i*nMax+j] / (posAlign[i*nMax+j] + a.eps)
				best = max(best, v)
			}
			normAlign[i*aCount+k] = best
		}
	}
	for i := range b {
		for k := range aCount {
			if !fgMask[i*aCount+k] {
				continue
			}
			j := gtOf[i*aCount+k]
			c := int(a.gtCls[i][j])
			out.tgtScores[(i*aCount+k)*nc+c] = float32(normAlign[i*aCount+k])
		}
	}
	for i := range b {
		for k := range aCount {
			if !fgMask[i*aCount+k] {
				continue
			}
			out.fgIdx = append(out.fgIdx, int32(i*aCount+k))
			sum := float32(0)
			for c := range nc {
				sum += out.tgtScores[(i*aCount+k)*nc+c]
			}
			out.fgWeight = append(out.fgWeight, sum)
		}
	}
	return out
}

// ciou computes torch bbox_iou(xywh=False, CIoU=True).clamp(min 0) on two
// xyxy boxes (the assigner's overlap metric).
func ciou(b1, b2 []float32) float64 {
	const eps = 1e-7
	x1, y1, x2, y2 := float64(b1[0]), float64(b1[1]), float64(b1[2]), float64(b1[3])
	gx1, gy1, gx2, gy2 := float64(b2[0]), float64(b2[1]), float64(b2[2]), float64(b2[3])
	w1, h1 := x2-x1, y2-y1+eps
	w2, h2 := gx2-gx1, gy2-gy1+eps
	inter := max(min(x2, gx2)-max(x1, gx1), 0) * max(min(y2, gy2)-max(y1, gy1), 0)
	iou := inter / (w1*h1 + w2*h2 - inter + eps)
	cw := max(x2, gx2) - min(x1, gx1)
	ch := max(y2, gy2) - min(y1, gy1)
	c2 := cw*cw + ch*ch + eps
	rho2 := ((gx1+gx2-x1-x2)*(gx1+gx2-x1-x2) + (gy1+gy2-y1-y2)*(gy1+gy2-y1-y2)) / 4
	v := (4 / (math.Pi * math.Pi)) * math.Pow(math.Atan(w2/h2)-math.Atan(w1/h1), 2)
	alpha := v / (1 - iou + v + eps)
	return max(iou-rho2/c2-v*alpha, 0)
}
