// Package v7 implements WongKinYiu YOLOv7 (the v0.1 yolov7.pt release):
// the E-ELAN backbone/neck assembled from the checkpoint's layer table
// (Conv + MP + Upsample + Concat + one SPPCSPC + three fused RepConvs) and
// the anchor-based Detect head: (sigmoid·2−0.5+grid)·stride for the center,
// (sigmoid·2)²·anchor for the box size, anchors in grid units per level.
package v7

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"

	"github.com/aixfoundry/goyolo"
)

type rowKind int

const (
	rowConv rowKind = iota
	rowMP
	rowUp
	rowCat
	rowSPPCSPC
	rowRepConv
	rowDetect
)

type row struct {
	kind     rowKind
	from     []int
	out, cin int
	k, s, p  int
}

// layers mirrors the yolov7.pt graph (105 rows + Detect).
var layers = []row{
	{rowConv, []int{-1}, 32, 3, 3, 1, 1},
	{rowConv, []int{-1}, 64, 32, 3, 2, 1},
	{rowConv, []int{-1}, 64, 64, 3, 1, 1},
	{rowConv, []int{-1}, 128, 64, 3, 2, 1},
	{rowConv, []int{-1}, 64, 128, 1, 1, 0},
	{rowConv, []int{-2}, 64, 128, 1, 1, 0},
	{rowConv, []int{-1}, 64, 64, 3, 1, 1},
	{rowConv, []int{-1}, 64, 64, 3, 1, 1},
	{rowConv, []int{-1}, 64, 64, 3, 1, 1},
	{rowConv, []int{-1}, 64, 64, 3, 1, 1},
	{rowCat, []int{-1, -3, -5, -6}, 0, 0, 0, 0, 0},
	{rowConv, []int{-1}, 256, 256, 1, 1, 0},
	{rowMP, []int{-1}, 0, 0, 0, 0, 0},
	{rowConv, []int{-1}, 128, 256, 1, 1, 0},
	{rowConv, []int{-3}, 128, 256, 1, 1, 0},
	{rowConv, []int{-1}, 128, 128, 3, 2, 1},
	{rowCat, []int{-1, -3}, 0, 0, 0, 0, 0},
	{rowConv, []int{-1}, 128, 256, 1, 1, 0},
	{rowConv, []int{-2}, 128, 256, 1, 1, 0},
	{rowConv, []int{-1}, 128, 128, 3, 1, 1},
	{rowConv, []int{-1}, 128, 128, 3, 1, 1},
	{rowConv, []int{-1}, 128, 128, 3, 1, 1},
	{rowConv, []int{-1}, 128, 128, 3, 1, 1},
	{rowCat, []int{-1, -3, -5, -6}, 0, 0, 0, 0, 0},
	{rowConv, []int{-1}, 512, 512, 1, 1, 0},
	{rowMP, []int{-1}, 0, 0, 0, 0, 0},
	{rowConv, []int{-1}, 256, 512, 1, 1, 0},
	{rowConv, []int{-3}, 256, 512, 1, 1, 0},
	{rowConv, []int{-1}, 256, 256, 3, 2, 1},
	{rowCat, []int{-1, -3}, 0, 0, 0, 0, 0},
	{rowConv, []int{-1}, 256, 512, 1, 1, 0},
	{rowConv, []int{-2}, 256, 512, 1, 1, 0},
	{rowConv, []int{-1}, 256, 256, 3, 1, 1},
	{rowConv, []int{-1}, 256, 256, 3, 1, 1},
	{rowConv, []int{-1}, 256, 256, 3, 1, 1},
	{rowConv, []int{-1}, 256, 256, 3, 1, 1},
	{rowCat, []int{-1, -3, -5, -6}, 0, 0, 0, 0, 0},
	{rowConv, []int{-1}, 1024, 1024, 1, 1, 0},
	{rowMP, []int{-1}, 0, 0, 0, 0, 0},
	{rowConv, []int{-1}, 512, 1024, 1, 1, 0},
	{rowConv, []int{-3}, 512, 1024, 1, 1, 0},
	{rowConv, []int{-1}, 512, 512, 3, 2, 1},
	{rowCat, []int{-1, -3}, 0, 0, 0, 0, 0},
	{rowConv, []int{-1}, 256, 1024, 1, 1, 0},
	{rowConv, []int{-2}, 256, 1024, 1, 1, 0},
	{rowConv, []int{-1}, 256, 256, 3, 1, 1},
	{rowConv, []int{-1}, 256, 256, 3, 1, 1},
	{rowConv, []int{-1}, 256, 256, 3, 1, 1},
	{rowConv, []int{-1}, 256, 256, 3, 1, 1},
	{rowCat, []int{-1, -3, -5, -6}, 0, 0, 0, 0, 0},
	{rowConv, []int{-1}, 1024, 1024, 1, 1, 0},
	{rowSPPCSPC, []int{-1}, 512, 1024, 0, 0, 0},
	{rowConv, []int{-1}, 256, 512, 1, 1, 0},
	{rowUp, []int{-1}, 0, 0, 0, 0, 0},
	{rowConv, []int{37}, 256, 1024, 1, 1, 0},
	{rowCat, []int{-1, -2}, 0, 0, 0, 0, 0},
	{rowConv, []int{-1}, 256, 512, 1, 1, 0},
	{rowConv, []int{-2}, 256, 512, 1, 1, 0},
	{rowConv, []int{-1}, 128, 256, 3, 1, 1},
	{rowConv, []int{-1}, 128, 128, 3, 1, 1},
	{rowConv, []int{-1}, 128, 128, 3, 1, 1},
	{rowConv, []int{-1}, 128, 128, 3, 1, 1},
	{rowCat, []int{-1, -2, -3, -4, -5, -6}, 0, 0, 0, 0, 0},
	{rowConv, []int{-1}, 256, 1024, 1, 1, 0},
	{rowConv, []int{-1}, 128, 256, 1, 1, 0},
	{rowUp, []int{-1}, 0, 0, 0, 0, 0},
	{rowConv, []int{24}, 128, 512, 1, 1, 0},
	{rowCat, []int{-1, -2}, 0, 0, 0, 0, 0},
	{rowConv, []int{-1}, 128, 256, 1, 1, 0},
	{rowConv, []int{-2}, 128, 256, 1, 1, 0},
	{rowConv, []int{-1}, 64, 128, 3, 1, 1},
	{rowConv, []int{-1}, 64, 64, 3, 1, 1},
	{rowConv, []int{-1}, 64, 64, 3, 1, 1},
	{rowConv, []int{-1}, 64, 64, 3, 1, 1},
	{rowCat, []int{-1, -2, -3, -4, -5, -6}, 0, 0, 0, 0, 0},
	{rowConv, []int{-1}, 128, 512, 1, 1, 0},
	{rowMP, []int{-1}, 0, 0, 0, 0, 0},
	{rowConv, []int{-1}, 128, 128, 1, 1, 0},
	{rowConv, []int{-3}, 128, 128, 1, 1, 0},
	{rowConv, []int{-1}, 128, 128, 3, 2, 1},
	{rowCat, []int{-1, -3, 63}, 0, 0, 0, 0, 0},
	{rowConv, []int{-1}, 256, 512, 1, 1, 0},
	{rowConv, []int{-2}, 256, 512, 1, 1, 0},
	{rowConv, []int{-1}, 128, 256, 3, 1, 1},
	{rowConv, []int{-1}, 128, 128, 3, 1, 1},
	{rowConv, []int{-1}, 128, 128, 3, 1, 1},
	{rowConv, []int{-1}, 128, 128, 3, 1, 1},
	{rowCat, []int{-1, -2, -3, -4, -5, -6}, 0, 0, 0, 0, 0},
	{rowConv, []int{-1}, 256, 1024, 1, 1, 0},
	{rowMP, []int{-1}, 0, 0, 0, 0, 0},
	{rowConv, []int{-1}, 256, 256, 1, 1, 0},
	{rowConv, []int{-3}, 256, 256, 1, 1, 0},
	{rowConv, []int{-1}, 256, 256, 3, 2, 1},
	{rowCat, []int{-1, -3, 51}, 0, 0, 0, 0, 0},
	{rowConv, []int{-1}, 512, 1024, 1, 1, 0},
	{rowConv, []int{-2}, 512, 1024, 1, 1, 0},
	{rowConv, []int{-1}, 256, 512, 3, 1, 1},
	{rowConv, []int{-1}, 256, 256, 3, 1, 1},
	{rowConv, []int{-1}, 256, 256, 3, 1, 1},
	{rowConv, []int{-1}, 256, 256, 3, 1, 1},
	{rowCat, []int{-1, -2, -3, -4, -5, -6}, 0, 0, 0, 0, 0},
	{rowConv, []int{-1}, 512, 2048, 1, 1, 0},
	{rowRepConv, []int{75}, 256, 128, 3, 1, 1},
	{rowRepConv, []int{88}, 512, 256, 3, 1, 1},
	{rowRepConv, []int{101}, 1024, 512, 3, 1, 1},
	{rowDetect, []int{102, 103, 104}, 0, 0, 0, 0, 0},
}

var (
	strides = []int{8, 16, 32}
	anchors = [3][3][2]float64{
		{{1.5, 2.0}, {2.375, 4.5}, {5.0, 3.5}},
		{{2.25, 4.6875}, {4.75, 3.4375}, {4.5, 9.125}},
		{{4.4375, 3.4375}, {6.0, 7.59375}, {14.34375, 12.53125}},
	}
)

const (
	rowsN = 25200
	nCols = 85
	nClss = 80
)

// forwarder is the per-row forward contract.
type forwarder[T gotorch.DType] interface {
	Forward(*gotorch.Tensor[T]) (*gotorch.Tensor[T], error)
}

// forwarderConv adapts the three Detect head convs.
type forwarderConv[T gotorch.DType] struct {
	cv []*nn.Conv2d[T]
}

func (f forwarderConv[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	outs := make([]*gotorch.Tensor[T], len(f.cv))
	var err error
	for i, c := range f.cv {
		if outs[i], err = c.Forward(x); err != nil {
			return nil, err
		}
	}
	return outs[0], nil
}

// Model is a built v7 network.
type Model[T gotorch.DType] struct {
	nn.Module[T]
	mods    []forwarder[T]
	chs     []int
	det     [3]*nn.Conv2d[T]
	Debug   []*gotorch.Tensor[T] // per-row outputs, populated by Forward
	rawDims [][]int              // per-level [h, w] of the last ForwardRaw
}

// New builds the architecture (no weights).
func New[T gotorch.DType]() (*Model[T], error) {
	m := &Model[T]{chs: make([]int, len(layers))}
	m.mods = make([]forwarder[T], len(layers))
	ch := 3
	for i := range layers {
		r := &layers[i]
		var f forwarder[T]
		var mod *nn.Module[T]
		var err error
		switch r.kind {
		case rowConv:
			var cv *goyolo.Conv[T]
			if cv, err = goyolo.NewConv[T](r.cin, r.out, r.k, r.s, r.p, true); err != nil {
				return nil, fmt.Errorf("goyolo/v7: conv %d: %w", i, err)
			}
			f, mod = cv, goyolo.Base(cv)
		case rowMP:
			var mp *nn.MaxPool2d[T]
			if mp, err = nn.NewMaxPool2d[T]([2]int{2, 2}, [2]int{2, 2}, 0); err != nil {
				return nil, err
			}
			f, mod = mp, &mp.Module
		case rowUp:
			var up *goyolo.Upsample[T]
			if up, err = goyolo.NewUpsampleNearest[T](); err != nil {
				return nil, err
			}
			f, mod = up, goyolo.Base(up)
		case rowSPPCSPC:
			var sp *sppcspc[T]
			if sp, err = newSPPCSPC[T](r.cin, r.out); err != nil {
				return nil, err
			}
			f, mod = sp, &sp.Module
		case rowRepConv:
			var rc *repConv[T]
			if rc, err = newRepConv[T](r.cin, r.out); err != nil {
				return nil, err
			}
			f, mod = rc, &rc.Module
		case rowCat:
			n := 0
			for _, fr := range r.from {
				if fr >= 0 {
					n += m.chs[fr]
				} else {
					n += m.chs[i+fr]
				}
			}
			ch = n
		case rowDetect:
			dm := &nn.Module[T]{}
			mods := &nn.Module[T]{}
			for j, src := range r.from {
				cv, err := nn.NewConv2d[T](m.chs[src], (5+nClss)*3, [2]int{1, 1}, [2]int{1, 1}, [2]int{0, 0}, [2]int{1, 1}, true, 1)
				if err != nil {
					return nil, err
				}
				m.det[j] = cv
				if err = mods.RegisterModule(fmt.Sprint(j), &cv.Module); err != nil {
					return nil, err
				}
			}
			if err = dm.RegisterModule("m", mods); err != nil {
				return nil, err
			}
			// the checkpoint's anchors/anchor_grid buffers (the Go decode
			// carries the same values in the anchors var)
			av := make([]T, 18)
			flat := []float64{1.5, 2.0, 2.375, 4.5, 5.0, 3.5,
				2.25, 4.6875, 4.75, 3.4375, 4.5, 9.125,
				4.4375, 3.4375, 6.0, 7.59375, 14.34375, 12.53125}
			for j, v := range flat {
				av[j] = numF[T](v)
			}
			anchorsBuf, err := gotorch.New(av, 3, 3, 2)
			if err != nil {
				return nil, err
			}
			if err = dm.RegisterBuffer("anchors", anchorsBuf); err != nil {
				return nil, err
			}
			gridBuf, err := gotorch.New(av, 3, 1, 3, 1, 1, 2)
			if err != nil {
				return nil, err
			}
			if err = dm.RegisterBuffer("anchor_grid", gridBuf); err != nil {
				return nil, err
			}
			m.mods[i] = forwarderConv[T]{cv: m.det[:]}
			if err = m.RegisterModule(fmt.Sprint(i), dm); err != nil {
				return nil, err
			}
		}
		if mod != nil {
			m.mods[i] = f
			if err = m.RegisterModule(fmt.Sprint(i), mod); err != nil {
				return nil, err
			}
		}
		switch r.kind {
		case rowConv, rowSPPCSPC, rowRepConv:
			ch = r.out
		}
		m.chs[i] = ch
	}
	return m, nil
}

// sppcspc is the SPP+CSP stage: cv4(cv3(cv1)) pooled three ways, fused with
// the cv2 shortcut.
type sppcspc[T gotorch.DType] struct {
	nn.Module[T]
	cv1, cv2, cv3, cv4, cv5, cv6, cv7 *goyolo.Conv[T]
	m                                 []*nn.MaxPool2d[T]
}

func newSPPCSPC[T gotorch.DType](cin, cout int) (*sppcspc[T], error) {
	c := cout // e=0.5 → c_ = c2
	s := &sppcspc[T]{}
	var err error
	mk := func(ci, co, k, p int) (*goyolo.Conv[T], error) {
		return goyolo.NewConv[T](ci, co, k, 1, p, true)
	}
	if s.cv1, err = mk(cin, c, 1, 0); err != nil {
		return nil, err
	}
	if s.cv2, err = mk(cin, c, 1, 0); err != nil {
		return nil, err
	}
	if s.cv3, err = mk(c, c, 3, 1); err != nil {
		return nil, err
	}
	if s.cv4, err = mk(c, c, 1, 0); err != nil {
		return nil, err
	}
	for _, k := range []int{5, 9, 13} {
		mp, err := nn.NewMaxPool2d[T]([2]int{k, k}, [2]int{1, 1}, k/2)
		if err != nil {
			return nil, err
		}
		s.m = append(s.m, mp)
	}
	if s.cv5, err = mk(4*c, c, 1, 0); err != nil {
		return nil, err
	}
	if s.cv6, err = mk(c, c, 3, 1); err != nil {
		return nil, err
	}
	if s.cv7, err = mk(2*c, cout, 1, 0); err != nil {
		return nil, err
	}
	for _, e := range []struct {
		key string
		mod *goyolo.Conv[T]
	}{{"cv1", s.cv1}, {"cv2", s.cv2}, {"cv3", s.cv3}, {"cv4", s.cv4},
		{"cv5", s.cv5}, {"cv6", s.cv6}, {"cv7", s.cv7}} {
		if err = s.RegisterModule(e.key, goyolo.Base(e.mod)); err != nil {
			return nil, err
		}
	}
	for j, mp := range s.m {
		if err = s.RegisterModule(fmt.Sprint(j), &mp.Module); err != nil {
			return nil, err
		}
	}
	return s, nil
}

func (s *sppcspc[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	c1, err := s.cv1.Forward(x)
	if err != nil {
		return nil, err
	}
	c3, err := s.cv3.Forward(c1)
	if err != nil {
		return nil, err
	}
	x1, err := s.cv4.Forward(c3)
	if err != nil {
		return nil, err
	}
	// the three pools run in parallel on x1 (yolov7 SPPCSPC), not chained
	pools := make([]*gotorch.Tensor[T], 3)
	for i, mp := range s.m {
		if pools[i], err = mp.Forward(x1); err != nil {
			return nil, err
		}
	}
	cat, err := x1.Cat(pools, 1)
	if err != nil {
		return nil, err
	}
	c5, err := s.cv5.Forward(cat)
	if err != nil {
		return nil, err
	}
	y1, err := s.cv6.Forward(c5)
	if err != nil {
		return nil, err
	}
	y2, err := s.cv2.Forward(x)
	if err != nil {
		return nil, err
	}
	cat2, err := y1.Cat([]*gotorch.Tensor[T]{y2}, 1)
	if err != nil {
		return nil, err
	}
	return s.cv7.Forward(cat2)
}

// repConv is the deployed RepConv: one fused 3x3 conv with bias + SiLU
// under the checkpoint key "rbr_reparam".
type repConv[T gotorch.DType] struct {
	nn.Module[T]
	conv *nn.Conv2d[T]
}

func newRepConv[T gotorch.DType](cin, cout int) (*repConv[T], error) {
	cv, err := nn.NewConv2d[T](cin, cout, [2]int{3, 3}, [2]int{1, 1}, [2]int{1, 1}, [2]int{1, 1}, true, 1)
	if err != nil {
		return nil, err
	}
	r := &repConv[T]{conv: cv}
	if err := r.RegisterModule("rbr_reparam", &cv.Module); err != nil {
		return nil, err
	}
	return r, nil
}

func (r *repConv[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	o, err := r.conv.Forward(x)
	if err != nil {
		return nil, err
	}
	return o.SiLU()
}

// Forward runs the layer graph; returns the [1, 25200, 85] detection rows
// (level-major, then anchor, then grid j/i; xywh net pixels, obj, sigmoid
// class probabilities). Per-row outputs land in m.Debug.
// Forward runs the deployed network and returns the [1, 8400, 85] decoded
// detection rows (xywh net pixels, objectness, class probabilities).
func (m *Model[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	raw, err := m.ForwardRaw(x)
	if err != nil {
		return nil, err
	}
	return m.decodeRows255(raw)
}

// ForwardRaw runs the deployed network through the Detect heads and returns
// the packed raw predictions [1, 255, A] — 3 anchors × (5+nc) channels per
// level block, level spatial flattened, blocks in 8/16/32 order. Pure
// tensor ops end-to-end — safe on device-resident inputs; decode is the
// caller's job (Forward / DecodeRaw).
func (m *Model[T]) ForwardRaw(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return m.forward(x, true)
}

func (m *Model[T]) forward(x *gotorch.Tensor[T], raw bool) (*gotorch.Tensor[T], error) {
	outs := make([]*gotorch.Tensor[T], len(layers))
	var err error
	cur := x
	m.Debug = m.Debug[:0]
	detectFrom := layers[len(layers)-1].from
	for i := range layers {
		r := &layers[i]
		var in *gotorch.Tensor[T]
		if r.kind != rowDetect {
			switch f0 := r.from[0]; {
			case i == 0:
				in = x
			case f0 == -1:
				in = outs[i-1]
			case f0 < 0:
				in = outs[i+f0]
			default:
				in = outs[f0]
			}
		}
		switch r.kind {
		case rowConv, rowMP, rowUp, rowSPPCSPC, rowRepConv:
			if cur, err = m.mods[i].Forward(in); err != nil {
				return nil, fmt.Errorf("goyolo/v7: layer %d: %w", i, err)
			}
		case rowCat:
			srcs := make([]*gotorch.Tensor[T], len(r.from))
			for j, fr := range r.from {
				if fr >= 0 {
					srcs[j] = outs[fr]
				} else {
					srcs[j] = outs[i+fr]
				}
			}
			if cur, err = srcs[0].Cat(srcs[1:], 1); err != nil {
				return nil, err
			}
		case rowDetect:
			feats := make([]*gotorch.Tensor[T], len(detectFrom))
			for j, src := range detectFrom {
				if feats[j], err = m.det[j].Forward(outs[src]); err != nil {
					return nil, err
				}
			}
			if raw {
				// flatten each level to [1, 255, h*w] — the decode below
				// (and DecodeRows) already walks this channel-major layout
				flat := make([]*gotorch.Tensor[T], len(feats))
				m.rawDims = make([][]int, len(feats))
				for j, f := range feats {
					sd := f.Shape()
					m.rawDims[j] = []int{sd[2], sd[3]}
					if flat[j], err = f.View(sd[0], sd[1], sd[2]*sd[3]); err != nil {
						return nil, err
					}
				}
				if cur, err = flat[0].Cat(flat[1:], 2); err != nil {
					return nil, err
				}
			} else {
				if cur, err = m.decode(cur, detectFrom, feats); err != nil {
					return nil, err
				}
			}
			outs[i] = cur
			m.Debug = append(m.Debug, cur)
			continue
		}
		outs[i] = cur
		m.Debug = append(m.Debug, cur)
	}
	return cur, nil
}

// decode mirrors Detect.forward (eval): per level, sigmoid, center and size
// transforms, rows in level → anchor → grid-j → grid-i order.
func (m *Model[T]) decode(cur *gotorch.Tensor[T], from []int, outs []*gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	rows := make([]float32, rowsN*nCols)
	off := 0
	for lvl := range from {
		feat := outs[lvl]
		sd := feat.Shape()
		h, w := sd[2], sd[3]
		stride := float64(strides[lvl])
		d := feat.Data()
		for n := range 3 {
			aw, ah := anchors[lvl][n][0], anchors[lvl][n][1]
			for j := range h {
				for i := range w {
					at := func(a int) float64 {
						return atof64(d[(n*(5+nClss)+a)*h*w+j*w+i])
					}
					row := rows[off*nCols : (off+1)*nCols]
					sx := 1/(1+math.Exp(-at(0)))*2 - 0.5
					sy := 1/(1+math.Exp(-at(1)))*2 - 0.5
					sw := 1 / (1 + math.Exp(-at(2)))
					sh := 1 / (1 + math.Exp(-at(3)))
					row[0] = float32((sx + float64(i)) * stride)
					row[1] = float32((sy + float64(j)) * stride)
					// the runtime anchor_grid carries the yaml anchors in
					// net pixels (the registered buffers are divided by stride)
					row[2] = float32(sw * sw * 4 * aw * stride)
					row[3] = float32(sh * sh * 4 * ah * stride)
					row[4] = float32(1 / (1 + math.Exp(-at(4))))
					for c := range nClss {
						row[5+c] = float32(1 / (1 + math.Exp(-at(5+c))))
					}
					off++
				}
			}
		}
	}
	out, err := gotorch.New(rows, 1, rowsN, nCols)
	if err != nil {
		return nil, err
	}
	return any(out).(*gotorch.Tensor[T]), nil
}

// decodeRows255 turns the packed raw predictions ([1,255,A], ForwardRaw
// output) into the [1, 8400, 85] detection rows — the same sigmoid/center/
// anchor transforms as decode, reading the channel-major packed layout.
func (m *Model[T]) decodeRows255(raw *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	rows := make([]float32, rowsN*nCols)
	sd := raw.Shape()
	A := sd[2]
	d := raw.Data()
	if m.rawDims == nil {
		return nil, fmt.Errorf("goyolo/v7: decode before ForwardRaw")
	}
	off := 0
	batchOff := 0
	if sd[0] != 1 {
		// 推理解码按 batch 1 语义（batch>1 的 Forward 输出本就被训练门禁
		// 丢弃）；只解 batch 0
		batchOff = 255 * A
	}
	cellBase := 0 // 纯 cells 基址（锚点折叠在通道维，不占 A 维）
	for lvl, stride := range strides {
		dim := m.rawDims[lvl]
		h, w := dim[0], dim[1]
		base := cellBase
		cellBase += h * w
		for n := range 3 {
			aw, ah := anchors[lvl][n][0], anchors[lvl][n][1]
			for j := range h {
				for i := range w {
					idx := func(a int) int { return batchOff + (n*(5+nClss)+a)*A + base + j*w + i }
					row := rows[off*nCols : (off+1)*nCols]
					sx := 1/(1+math.Exp(-atof64(d[idx(0)])))*2 - 0.5
					sy := 1/(1+math.Exp(-atof64(d[idx(1)])))*2 - 0.5
					sw := 1 / (1 + math.Exp(-atof64(d[idx(2)])))
					sh := 1 / (1 + math.Exp(-atof64(d[idx(3)])))
					row[0] = float32((sx + float64(i)) * float64(stride))
					row[1] = float32((sy + float64(j)) * float64(stride))
					// the runtime anchor_grid carries the yaml anchors in
					// net pixels (the registered buffers are divided by stride)
					row[2] = float32(sw * sw * 4 * aw * float64(stride))
					row[3] = float32(sh * sh * 4 * ah * float64(stride))
					row[4] = float32(1 / (1 + math.Exp(-atof64(d[idx(4)]))))
					for c := range nClss {
						row[5+c] = float32(1 / (1 + math.Exp(-atof64(d[idx(5+c)]))))
					}
					off++
				}
			}
		}
	}
	out, err := gotorch.New(rows, 1, rowsN, nCols)
	if err != nil {
		return nil, err
	}
	return any(out).(*gotorch.Tensor[T]), nil
}

// DecodeRaw decodes packed raw predictions ([1,255,A], ForwardRaw output)
// into NMS'd detections. Requires the same Model instance that produced
// raw (it carries the per-level dims).
func (m *Model[T]) DecodeRaw(raw *gotorch.Tensor[T], confThres, iouThres float64) []goyolo.Det {
	rows, err := m.decodeRows255(raw)
	if err != nil {
		return nil
	}
	dets := DecodeRows(rows, confThres)
	return NmsSort(dets, iouThres)
}

// atof64 converts a tensor element to float64 without tripping over the
// bool member of DType.
// numF converts a float constant to the tensor dtype; DType includes bool,
// which blocks direct numeric conversion.
func numF[T gotorch.DType](v float64) T {
	var z T
	switch any(z).(type) {
	case float32:
		return any(float32(v)).(T)
	case float64:
		return any(v).(T)
	default:
		return any(v != 0).(T)
	}
}

func atof64[T gotorch.DType](v T) float64 {
	switch x := any(v).(type) {
	case float32:
		return float64(x)
	case float64:
		return x
	default:
		return 0
	}
}

// LoadWeights copies an exported fused state into the model by name.
func (m *Model[T]) LoadWeights(st map[string]any) error {
	return goyolo.LoadStateTensors(&m.Module, st)
}

// Load builds the model and loads an exported fused safetensors state.
func Load[T gotorch.DType](weightsPath string) (*Model[T], error) {
	m, err := New[T]()
	if err != nil {
		return nil, err
	}
	st, err := goyolo.LoadSafetensorsFile[T](weightsPath)
	if err != nil {
		return nil, err
	}
	if err := m.LoadWeights(st); err != nil {
		return nil, err
	}
	return m, nil
}

// DecodeRows turns the head rows into detections: per-row best class with
// score = obj·cls, boxes as net-input xyxy pixels (letterbox coords).
func DecodeRows[T gotorch.DType](y *gotorch.Tensor[T], confThres float64) []goyolo.Det {
	d := y.Data()
	s := y.Shape()
	var out []goyolo.Det
	for n := 0; n < s[1]; n++ {
		row := d[n*s[2] : (n+1)*s[2]]
		best, bestLogit := 0, math.Inf(-1)
		for c := range nClss {
			if v := atof64(row[5+c]); v > bestLogit {
				bestLogit, best = v, c
			}
		}
		prob := atof64(row[4]) * atof64(row[5+best])
		if prob < confThres {
			continue
		}
		x, yc, w, h := atof64(row[0]), atof64(row[1]), atof64(row[2]), atof64(row[3])
		out = append(out, goyolo.Det{
			Class: best,
			Score: float32(prob),
			X1:    float32(x - w/2),
			Y1:    float32(yc - h/2),
			X2:    float32(x + w/2),
			Y2:    float32(yc + h/2),
		})
	}
	return out
}

// NmsSort is per-class greedy suppression in score order.
func NmsSort(dets []goyolo.Det, thresh float64) []goyolo.Det {
	for i := 1; i < len(dets); i++ {
		for j := i; j > 0 && dets[j].Score > dets[j-1].Score; j-- {
			dets[j], dets[j-1] = dets[j-1], dets[j]
		}
	}
	sup := make([]bool, len(dets))
	var keep []goyolo.Det
	for i := range dets {
		if sup[i] {
			continue
		}
		keep = append(keep, dets[i])
		for j := i + 1; j < len(dets); j++ {
			if sup[j] || dets[j].Class != dets[i].Class {
				continue
			}
			ax1, ay1 := float64(dets[i].X1), float64(dets[i].Y1)
			ax2, ay2 := float64(dets[i].X2), float64(dets[i].Y2)
			bx1, by1 := float64(dets[j].X1), float64(dets[j].Y1)
			bx2, by2 := float64(dets[j].X2), float64(dets[j].Y2)
			inter := math.Max(0, math.Min(ax2, bx2)-math.Max(ax1, bx1)) * math.Max(0, math.Min(ay2, by2)-math.Max(ay1, by1))
			areaA := (ax2 - ax1) * (ay2 - ay1)
			areaB := (bx2 - bx1) * (by2 - by1)
			if inter/(areaA+areaB-inter) > thresh {
				sup[j] = true
			}
		}
	}
	return keep
}

// ForwardTrain returns the three raw IDetect outputs (the per-level
// (5+classes)·3-channel conv maps, strides 8/16/32 order) for the training
// loss. 与训练门禁同路径：ForwardRaw 的驻留特征经 det conv 直出，不走
// decodeRows255（那是推理解码面，读宿主数据）。
func (m *Model[T]) ForwardTrain(x *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
	if _, err := m.ForwardRaw(x); err != nil {
		return nil, err
	}
	from := layers[len(layers)-1].from
	feats := make([]*gotorch.Tensor[T], len(from))
	for j, src := range from {
		f, err := m.det[j].Forward(m.Debug[src])
		if err != nil {
			return nil, err
		}
		feats[j] = f
	}
	return feats, nil
}
