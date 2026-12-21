package goyolo

import (
	"fmt"
	"sort"

	"github.com/aixfoundry/gotorch"
)

// Det is one post-NMS detection in the letterboxed (model-input) coordinate
// frame; use Letterbox.ScaleRect to map back to source-image pixels.
type Det struct {
	Class int
	Score float32
	X1    float32
	Y1    float32
	X2    float32
	Y2    float32
}

// PostProcess decodes a [1, 4+nc, A] raw prediction tensor (Detect.ForwardList
// output) with confidence/iou thresholds, class-separated NMS and the
// ultralytics max_det cap.
func PostProcess[T float32 | float64](y *gotorch.Tensor[T], nc int, confThres, iouThres float64, maxDet int) ([]Det, error) {
	s := y.Shape()
	if len(s) != 3 || s[0] != 1 {
		return nil, fmt.Errorf("goyolo: postprocess expects [1,4+nc,A], got %v", s)
	}
	a := s[2]
	d := y.Data()
	box := func(row, i int) T { return d[row*a+i] }

	var cands []Det
	for i := range a {
		best, bestCls := T(0), 0
		for c := range nc {
			v := box(4+c, i)
			if v > best {
				best, bestCls = v, c
			}
		}
		if float64(best) < confThres {
			continue
		}
		cx, cy, w, h := box(0, i), box(1, i), box(2, i), box(3, i)
		cands = append(cands, Det{
			Class: bestCls,
			Score: float32(best),
			X1:    float32(cx - w/2), Y1: float32(cy - h/2),
			X2: float32(cx + w/2), Y2: float32(cy + h/2),
		})
	}
	// Score-descending greedy NMS, class-separated like non_max_suppression.
	sort.Slice(cands, func(i, j int) bool { return cands[i].Score > cands[j].Score })
	var kept []Det
	for _, c := range cands {
		ok := true
		for _, k := range kept {
			if c.Class != k.Class {
				continue
			}
			if iou(c.X1, c.Y1, c.X2, c.Y2, k.X1, k.Y1, k.X2, k.Y2) >= float32(iouThres) {
				ok = false
				break
			}
		}
		if ok {
			kept = append(kept, c)
			if len(kept) >= maxDet {
				break
			}
		}
	}
	return kept, nil
}

func iou(ax1, ay1, ax2, ay2, bx1, by1, bx2, by2 float32) float32 {
	x1, y1 := max(ax1, bx1), max(ay1, by1)
	x2, y2 := min(ax2, bx2), min(ay2, by2)
	iw, ih := max(0, x2-x1), max(0, y2-y1)
	inter := iw * ih
	areaA := (ax2 - ax1) * (ay2 - ay1)
	areaB := (bx2 - bx1) * (by2 - by1)
	union := areaA + areaB - inter
	if union <= 0 {
		return 0
	}
	return inter / union
}
