package train

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
)

// V1Loss is the YOLOv1 detection loss transcribed from darknet's 2016
// detection_layer.c: sum-squared error over the [B, S·S·(classes+2·5)] raw
// FC output — per-location segment layout (classes | box confidences |
// coords). Every location's box confidences get the no-object term
// (weight 0.5, target 0); a location containing an object's center adds the
// one-hot class term (weight 1), its responsible box's confidence term
// (weight 1, target 1) and the coordinate term (weight 5, targets
// [x·7−col, y·7−row, √w, √h] — grid-unit x/y, sqrt w/h per the paper).
// The responsible box is the IoU-best of the two (min-RMSE when no box
// overlaps), decoded exactly like v1.DecodeDetection.
type V1Loss struct {
	Side, NumBoxes, Classes int
	CoordScale              float64
	ObjectScale             float64
	NoobjScale              float64
	ClassScale              float64
}

// NewV1Loss builds the loss for the released yolov1 configuration
// (7×7 grid, 2 boxes, 20 VOC classes, sqrt wh, paper scales).
func NewV1Loss(numBoxes int) *V1Loss {
	return &V1Loss{
		Side: 7, NumBoxes: numBoxes, Classes: 20,
		CoordScale: 5, ObjectScale: 1, NoobjScale: 0.5, ClassScale: 1,
	}
}

// v1Planes carries the constant target/weight planes over the raw output.
type v1Planes struct {
	Target []float32
	BoxW   []float32
	ClsW   []float32
	ObjW   []float32
	per    int
}

// Planes exposes the loss planes for gate diagnostics.
func (l *V1Loss) Planes(raw *gotorch.Tensor[float32], batches [][]Target) (*gotorch.Tensor[float32], *gotorch.Tensor[float32], *gotorch.Tensor[float32], *gotorch.Tensor[float32], error) {
	S, nb, cls := l.Side, l.NumBoxes, l.Classes
	locs := S * S
	per := locs * (cls + nb*5)
	B := len(batches)
	if raw.Numel() != B*per {
		return nil, nil, nil, nil, fmt.Errorf("goyolo/train: v1 raw %d elements, want %d", raw.Numel(), B*per)
	}
	rd := hostF32(raw)
	p := l.build(B)
	for b := range B {
		base := b * per
		for loc := range locs {
			for j := range nb {
				p.ObjW[base+locs*cls+loc*nb+j] = float32(l.NoobjScale)
			}
		}
	}
	for b, ts := range batches {
		base := b * per
		for _, t := range ts {
			col := int(t.X * float32(S))
			row := int(t.Y * float32(S))
			if col >= S {
				col = S - 1
			}
			if row >= S {
				row = S - 1
			}
			loc := row*S + col
			for c := range cls {
				p.ClsW[base+loc*cls+c] = float32(l.ClassScale)
			}
			p.Target[base+loc*cls+int(t.Cls)] = 1
			best, bestScore := 0, math.Inf(-1)
			for j := range nb {
				rx := rd[base+locs*cls+loc*nb+j]
				ry := rd[base+locs*cls+locs*nb+loc*nb+j]
				rw := rd[base+locs*(cls+nb)+(loc*nb+j)*4+2]
				rh := rd[base+locs*(cls+nb)+(loc*nb+j)*4+3]
				px := (float64(rx) + float64(col)) / float64(S)
				py := (float64(ry) + float64(row)) / float64(S)
				pw, ph := float64(rw)*float64(rw), float64(rh)*float64(rh)
				tx2, ty2 := float64(t.X), float64(t.Y)
				tw2, th2 := float64(t.W), float64(t.H)
				x1, y1 := max(px-pw/2, tx2-tw2/2), max(py-ph/2, ty2-th2/2)
				x2, y2 := min(px+pw/2, tx2+tw2/2), min(py+ph/2, ty2+th2/2)
				inter := max(x2-x1, 0) * max(y2-y1, 0)
				iou := inter / math.Max(pw*ph+tw2*th2-inter, 1e-9)
				score := iou
				if iou <= 0 {
					score = -((px-tx2)*(px-tx2) + (py-ty2)*(py-ty2) + (pw-tw2)*(pw-tw2) + (ph-th2)*(ph-th2))
				}
				if score > bestScore {
					bestScore, best = score, j
				}
			}
			confIdx := base + locs*cls + loc*nb + best
			p.ObjW[confIdx] = float32(l.ObjectScale)
			p.Target[confIdx] = 1
			boxBase := base + locs*(cls+nb) + (loc*nb+best)*4
			p.BoxW[boxBase+0], p.BoxW[boxBase+1] = float32(l.CoordScale), float32(l.CoordScale)
			p.BoxW[boxBase+2], p.BoxW[boxBase+3] = float32(l.CoordScale), float32(l.CoordScale)
			p.Target[boxBase+0] = t.X*float32(S) - float32(col)
			p.Target[boxBase+1] = t.Y*float32(S) - float32(row)
			p.Target[boxBase+2] = float32(math.Sqrt(float64(t.W)))
			p.Target[boxBase+3] = float32(math.Sqrt(float64(t.H)))
		}
	}
	tT, err := gotorch.TensorFrom(p.Target, []int{B, per})
	if err != nil {
		return nil, nil, nil, nil, err
	}
	bT, err := gotorch.TensorFrom(p.BoxW, []int{B, per})
	if err != nil {
		return nil, nil, nil, nil, err
	}
	cT, err := gotorch.TensorFrom(p.ClsW, []int{B, per})
	if err != nil {
		return nil, nil, nil, nil, err
	}
	oT, err := gotorch.TensorFrom(p.ObjW, []int{B, per})
	if err != nil {
		return nil, nil, nil, nil, err
	}
	return tT, bT, cT, oT, nil
}

func (l *V1Loss) build(B int) v1Planes {
	S, nb, cls := l.Side, l.NumBoxes, l.Classes
	locs := S * S
	per := locs * (cls + nb*5)
	return v1Planes{
		Target: make([]float32, B*locs*per),
		BoxW:   make([]float32, B*locs*per),
		ClsW:   make([]float32, B*locs*per),
		ObjW:   make([]float32, B*locs*per),
		per:    per,
	}
}

// Loss computes the v1 SSE loss. raw is the [B, S·S·(classes+numBoxes·5)]
// FC output; batches hold normalized xywh targets per image. Returns the
// detached (box, cls, obj) sums and the tracked total.
func (l *V1Loss) Loss(raw *gotorch.Tensor[float32], batches [][]Target) ([3]float64, *gotorch.Tensor[float32], error) {
	fail := func(err error) ([3]float64, *gotorch.Tensor[float32], error) {
		return [3]float64{}, nil, fmt.Errorf("goyolo/train: %w", err)
	}
	targetT, boxWT, clsWT, objWT, err := l.Planes(raw, batches)
	if err != nil {
		return fail(err)
	}
	locs := l.Side * l.Side
	per := locs * (l.Classes + l.NumBoxes*5)
	B := len(batches)
	raw2, verr := raw.View(B, per)
	if verr != nil {
		return fail(verr)
	}
	diff := tx{t: raw2}.sub(txx(targetT))
	sq := diff.mul(diff) // [B, per]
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
