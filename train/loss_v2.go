package train

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
)

// V2Loss is the YOLOv2 region loss transcribed from darknet's
// region_layer.c: sum-squared error over the [B, 125, 13, 13] raw conv
// output, per (cell, anchor) channel layout (4 coords | 1 obj | classes).
// Darknet's CPU backward passes the region delta through with identity (no
// activation derivative), so the SSE is evaluated at the activated
// predictions (sigmoid x/y/obj, softmax classes) while the gradient stays
// identity in the raw logits: each plane target is folded as
// t' = t − a(raw) + raw. The responsible anchor is the bias-matched
// (anchor-only) IoU best at the truth's cell; the objectness target is the
// decoded-prediction IoU (rescore=1); cells whose best IoU over all truths
// exceeds Thresh skip the no-object term; box targets are grid-unit x/y and
// log w/h against the anchors, weighted coord_scale·(2−truth_area).
type V2Loss struct {
	NumBoxes, Classes, GW, GH int
	CoordScale, ObjectScale   float64
	NoobjScale, ClassScale    float64
	Thresh                    float64
	Anchors                   []float64
}

// NewV2Loss builds the loss for yolov2-voc.cfg (13×13 grid, 5 anchors,
// 20 VOC classes, cfg scales: coord 1, obj 5, noobj 1, cls 1, thresh .6).
func NewV2Loss() *V2Loss {
	return &V2Loss{
		NumBoxes: 5, Classes: 20, GW: 13, GH: 13,
		CoordScale: 1, ObjectScale: 5, NoobjScale: 1, ClassScale: 1,
		Thresh:  0.6,
		Anchors: []float64{1.3221, 1.73145, 3.19275, 4.00944, 5.05587, 8.09892, 9.47112, 4.84053, 11.2364, 10.0071},
	}
}

// iouXYWH is darknet's box_iou for center-formatted boxes.
func iouXYWH(ax, ay, aw, ah, bx, by, bw, bh float64) float64 {
	x1, y1 := max(ax-aw/2, bx-bw/2), max(ay-ah/2, by-bh/2)
	x2, y2 := min(ax+aw/2, bx+bw/2), min(ay+ah/2, by+bh/2)
	inter := max(x2-x1, 0) * max(y2-y1, 0)
	return inter / math.Max(aw*ah+bw*bh-inter, 1e-9)
}

// activate transcribes the region-layer forward activation: sigmoid on the
// x/y/objectness channels, per-(cell, anchor) softmax on the class channels.
func (l *V2Loss) activate(rd []float32) []float32 {
	nv := l.Classes + 5
	hw := l.GW * l.GH
	per := l.NumBoxes * nv * hw
	B := len(rd) / per
	out := make([]float32, len(rd))
	sq := func(v float32) float32 { return 1 / (1 + float32(math.Exp(-float64(v)))) }
	for b := range B {
		for n := range l.NumBoxes {
			base := b*per + n*nv*hw
			for loc := range hw {
				out[base+loc] = sq(rd[base+loc])
				out[base+hw+loc] = sq(rd[base+hw+loc])
				out[base+4*hw+loc] = sq(rd[base+4*hw+loc])
				cbase := base + 5*hw
				mx := float32(math.Inf(-1))
				for c := range l.Classes {
					if v := rd[cbase+c*hw+loc]; v > mx {
						mx = v
					}
				}
				sum := float32(0)
				for c := range l.Classes {
					e := float32(math.Exp(float64(rd[cbase+c*hw+loc] - mx)))
					out[cbase+c*hw+loc] = e
					sum += e
				}
				for c := range l.Classes {
					out[cbase+c*hw+loc] /= sum
				}
			}
		}
	}
	return out
}

// Activate exposes the region activation (sigmoid x/y/obj, softmax classes)
// for gate diagnostics.
func (l *V2Loss) Activate(raw *gotorch.Tensor[float32]) *gotorch.Tensor[float32] {
	a := l.activate(raw.Contiguous().Data())
	t, _ := gotorch.TensorFrom(a, raw.Contiguous().Shape())
	return t
}

// Planes builds the folded target/weight planes over the raw output:
// target[t] = t − a + raw (identity-gradient shift), weights per group.
func (l *V2Loss) Planes(raw *gotorch.Tensor[float32], batches [][]Target) (*gotorch.Tensor[float32], *gotorch.Tensor[float32], *gotorch.Tensor[float32], *gotorch.Tensor[float32], error) {
	nv := l.Classes + 5
	hw := l.GW * l.GH
	per := l.NumBoxes * nv * hw
	B := len(batches)
	if raw.Numel() != B*per {
		return nil, nil, nil, nil, fmt.Errorf("goyolo/train: v2 raw %d elements, want %d", raw.Numel(), B*per)
	}
	rd := hostF32(raw)
	a := l.activate(rd)
	target := make([]float32, B*per)
	boxW := make([]float32, B*per)
	clsW := make([]float32, B*per)
	objW := make([]float32, B*per)
	idx := func(b, n, c, j, i int) int { return b*per + (n*nv+c)*hw + j*l.GW + i }
	// no-object term on every conf channel
	for b := range B {
		for n := range l.NumBoxes {
			for j := range l.GH {
				for i := range l.GW {
					objW[idx(b, n, 4, j, i)] = float32(l.NoobjScale)
				}
			}
		}
	}
	// fold the activated values: t' = t − a + raw (semantic t stays 0 here)
	for k := range target {
		target[k] = rd[k] - a[k]
	}
	for b, ts := range batches {
		// noobj gating: cells whose decoded box overlaps a truth > Thresh
		for j := range l.GH {
			for i := range l.GW {
				for n := range l.NumBoxes {
					bi := idx(b, n, 0, j, i)
					px := (float64(i) + float64(a[bi])) / float64(l.GW)
					py := (float64(j) + float64(a[bi+hw])) / float64(l.GH)
					pw := math.Exp(float64(rd[bi+2*hw])) * l.Anchors[2*n] / float64(l.GW)
					ph := math.Exp(float64(rd[bi+3*hw])) * l.Anchors[2*n+1] / float64(l.GH)
					best := 0.0
					for _, t := range ts {
						if v := iouXYWH(px, py, pw, ph, float64(t.X), float64(t.Y), float64(t.W), float64(t.H)); v > best {
							best = v
						}
					}
					if best > l.Thresh {
						objW[idx(b, n, 4, j, i)] = 0
					}
				}
			}
		}
		for _, t := range ts {
			i := int(t.X * float32(l.GW))
			j := int(t.Y * float32(l.GH))
			if i >= l.GW {
				i = l.GW - 1
			}
			if j >= l.GH {
				j = l.GH - 1
			}
			// responsible anchor: bias-matched (anchor-only) IoU at the cell
			bestN, bestIou := 0, math.Inf(-1)
			for n := range l.NumBoxes {
				pw := l.Anchors[2*n] / float64(l.GW)
				ph := l.Anchors[2*n+1] / float64(l.GH)
				iv := min(pw, float64(t.W)) * min(ph, float64(t.H))
				if v := iv / math.Max(pw*ph+float64(t.W*t.H)-iv, 1e-9); v > bestIou {
					bestIou, bestN = v, n
				}
			}
			scale := float32(l.CoordScale * (2 - float64(t.W)*float64(t.H)))
			bi := idx(b, bestN, 0, j, i)
			boxW[bi], boxW[bi+hw], boxW[bi+2*hw], boxW[bi+3*hw] = scale, scale, scale, scale
			target[bi] += float32(float64(t.X)*float64(l.GW) - float64(i))
			target[bi+hw] += float32(float64(t.Y)*float64(l.GH) - float64(j))
			target[bi+2*hw] += float32(math.Log(float64(t.W) * float64(l.GW) / l.Anchors[2*bestN]))
			target[bi+3*hw] += float32(math.Log(float64(t.H) * float64(l.GH) / l.Anchors[2*bestN+1]))
			// objectness target: decoded-prediction IoU (rescore=1)
			px := (float64(i) + float64(a[bi])) / float64(l.GW)
			py := (float64(j) + float64(a[bi+hw])) / float64(l.GH)
			pw := math.Exp(float64(rd[bi+2*hw])) * l.Anchors[2*bestN] / float64(l.GW)
			ph := math.Exp(float64(rd[bi+3*hw])) * l.Anchors[2*bestN+1] / float64(l.GH)
			oi := idx(b, bestN, 4, j, i)
			objW[oi] = float32(l.ObjectScale)
			target[oi] += float32(iouXYWH(px, py, pw, ph, float64(t.X), float64(t.Y), float64(t.W), float64(t.H)))
			// one-hot class SSE over the responsible anchor's class channels
			for c := range l.Classes {
				ci := idx(b, bestN, 5+c, j, i)
				clsW[ci] = float32(l.ClassScale)
				if c == int(t.Cls) {
					target[ci] += 1
				}
			}
		}
	}
	tT, err := gotorch.TensorFrom(target, []int{B, per})
	if err != nil {
		return nil, nil, nil, nil, err
	}
	bT, err := gotorch.TensorFrom(boxW, []int{B, per})
	if err != nil {
		return nil, nil, nil, nil, err
	}
	cT, err := gotorch.TensorFrom(clsW, []int{B, per})
	if err != nil {
		return nil, nil, nil, nil, err
	}
	oT, err := gotorch.TensorFrom(objW, []int{B, per})
	if err != nil {
		return nil, nil, nil, nil, err
	}
	return tT, bT, cT, oT, nil
}

// Loss computes the v2 region loss. raw is the [B, 125, GH, GW] raw region
// output (or a detached flat view with grad); batches hold normalized xywh
// targets per image. Returns the detached (box, cls, obj) sums and the
// tracked total.
func (l *V2Loss) Loss(raw *gotorch.Tensor[float32], batches [][]Target) ([3]float64, *gotorch.Tensor[float32], error) {
	fail := func(err error) ([3]float64, *gotorch.Tensor[float32], error) {
		return [3]float64{}, nil, fmt.Errorf("goyolo/train: %w", err)
	}
	targetT, boxWT, clsWT, objWT, err := l.Planes(raw, batches)
	if err != nil {
		return fail(err)
	}
	B := len(batches)
	per := l.NumBoxes * (l.Classes + 5) * l.GW * l.GH
	raw2, verr := raw.View(B, per)
	if verr != nil {
		return fail(verr)
	}
	diff := tx{t: raw2}.sub(txx(targetT))
	sq := diff.mul(diff)
	lb := tx{t: boxWT}.mul(sq).sum()
	if !lb.ok() {
		return fail(lb.err)
	}
	lc := tx{t: clsWT}.mul(sq).sum()
	if !lc.ok() {
		return fail(lc.err)
	}
	lo := tx{t: objWT}.mul(sq).sum()
	if !lo.ok() {
		return fail(lo.err)
	}
	total := lb.add(lc).add(lo)
	if !total.ok() {
		return fail(total.err)
	}
	items := [3]float64{scalarOf(lb), scalarOf(lc), scalarOf(lo)}
	return items, total.t, nil
}
