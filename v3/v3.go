// Package v3 assembles YOLOv3u (darknet-53 backbone re-expressed with the
// ultralytics module set) from the goyolo block library. The official
// yolov3u.pt checkpoint drives the table below: Conv/Bottleneck chains with
// the anchor-free Detect head, depth/width multiples fixed at 1.0 (the v3
// family has no compound scaling).
package v3

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"

	"github.com/aixfoundry/goyolo"
)

type layerSpec[T gotorch.DType] struct {
	from  []int
	build func(cin int) (module any, outCh int, err error)
}

// Model is a built v3 network.
type Model[T gotorch.DType] struct {
	nn.Module[T]
	g      *goyolo.Graph[T]
	det    *goyolo.Detect[T]
	headIn []int
}

// New builds the architecture for the class count (no weights). The size
// argument is accepted for CLI symmetry; yolov3 has no compound scaling.
func New[T gotorch.DType](_ string, nc int) (*Model[T], error) {
	conv := func(cout, k, s int) func(int) (any, int, error) {
		return func(cin int) (any, int, error) {
			m, err := goyolo.NewConv[T](cin, cout, k, s, k/2, true)
			return m, cout, err
		}
	}
	// chain is the darknet backbone pattern: n chained Bottlenecks (the
	// checkpoint uses 3×3/3×3 at e=0.5). Ultralytics wraps repeats in a
	// Sequential only when n>1 — a single bottleneck registers bare, so keys
	// read "2.cv1..." for n=1 and "4.0.cv1..." for n=2.
	chain := func(c, n int, shortcut bool) func(int) (any, int, error) {
		return func(int) (any, int, error) {
			stages := make([]nn.Forwarder[T], n)
			for i := range n {
				bn, err := goyolo.NewBottleneckE[T](c, c, 3, 3, 0.5, shortcut)
				if err != nil {
					return nil, 0, err
				}
				stages[i] = bn
			}
			if n == 1 {
				return stages[0], c, nil
			}
			seq, err := nn.NewSequential(stages...)
			return seq, c, err
		}
	}
	bn := func(c2 int, shortcut bool) func(int) (any, int, error) {
		return func(cin int) (any, int, error) {
			m, err := goyolo.NewBottleneckE[T](cin, c2, 3, 3, 0.5, shortcut)
			return m, c2, err
		}
	}
	up := func(int) (any, int, error) {
		m, err := goyolo.NewUpsampleNearest[T]()
		return m, 0, err
	}
	cat := func(int) (any, int, error) {
		m, err := goyolo.NewConcat[T](1)
		return m, 0, err
	}

	specs := []layerSpec[T]{
		{[]int{-1}, conv(32, 3, 1)},       // 0 (stem stride 1)
		{[]int{-1}, conv(64, 3, 2)},       // 1-P1/2
		{[]int{-1}, chain(64, 1, true)},   // 2
		{[]int{-1}, conv(128, 3, 2)},      // 3-P2/4
		{[]int{-1}, chain(128, 2, true)},  // 4
		{[]int{-1}, conv(256, 3, 2)},      // 5-P3/8
		{[]int{-1}, chain(256, 8, true)},  // 6
		{[]int{-1}, conv(512, 3, 2)},      // 7-P4/16
		{[]int{-1}, chain(512, 8, true)},  // 8
		{[]int{-1}, conv(1024, 3, 2)},     // 9-P5/32
		{[]int{-1}, chain(1024, 4, true)}, // 10
		{[]int{-1}, bn(1024, false)},      // 11
		{[]int{-1}, conv(512, 1, 1)},      // 12
		{[]int{-1}, conv(1024, 3, 1)},     // 13
		{[]int{-1}, conv(512, 1, 1)},      // 14
		{[]int{-1}, conv(1024, 3, 1)},     // 15 (P5/32-large)
		{[]int{-2}, conv(256, 1, 1)},      // 16 (from two back: L14)
		{[]int{-1}, up},                   // 17
		{[]int{-1, 8}, cat},               // 18 cat backbone P4
		{[]int{-1}, bn(512, false)},       // 19
		{[]int{-1}, bn(512, false)},       // 20
		{[]int{-1}, conv(256, 1, 1)},      // 21
		{[]int{-1}, conv(512, 3, 1)},      // 22 (P4/16-medium)
		{[]int{-2}, conv(128, 1, 1)},      // 23 (from two back: L21)
		{[]int{-1}, up},                   // 24
		{[]int{-1, 6}, cat},               // 25 cat backbone P3
		{[]int{-1}, bn(256, false)},       // 26
		{[]int{-1}, chain(256, 2, false)}, // 27 (P3/8-small)
	}

	var layers []goyolo.Layer[T]
	chs := make([]int, 0, len(specs)+1)
	ch := 3
	var ch27, ch22, ch15 int
	for i, sp := range specs {
		cin := ch // default: previous layer's width
		switch f0 := sp.from[0]; {
		case f0 == -1:
		case f0 < 0:
			cin = chs[i+f0]
		default:
			cin = chs[f0]
		}
		mod, out, err := sp.build(cin)
		if err != nil {
			return nil, fmt.Errorf("goyolo/v3: layer %d: %w", i, err)
		}
		if out == 0 { // upsample keeps the width; concat sums its sources
			out = ch
			for _, f := range sp.from {
				if f != -1 {
					out += chsAt(chs, i, f)
				}
			}
		}
		chs = append(chs, out)
		ch = out
		var base *nn.Module[T]
		switch t := mod.(type) {
		case interface{ Mod() *nn.Module[T] }:
			base = t.Mod()
		case *nn.Sequential[T]:
			base = &t.Module
		default:
			return nil, fmt.Errorf("goyolo/v3: layer %d: unhandled module type %T", i, mod)
		}
		l := goyolo.Layer[T]{From: sp.from, Module: base}
		if len(sp.from) == 1 {
			if f, ok := mod.(nn.Forwarder[T]); ok {
				l.Single = f
			} else {
				l.Multi = mod.(goyolo.ListForwarder[T])
			}
		} else {
			l.Multi = mod.(goyolo.ListForwarder[T])
		}
		layers = append(layers, l)
		switch i {
		case 15:
			ch15 = ch
		case 22:
			ch22 = ch
		case 27:
			ch27 = ch
		}
	}
	det, err := goyolo.NewDetect[T]([]int{ch27, ch22, ch15}, nc, []int{8, 16, 32}, false)
	if err != nil {
		return nil, err
	}
	layers = append(layers, goyolo.Layer[T]{From: []int{27, 22, 15}, Module: &det.Module, Multi: det})

	m := &Model[T]{g: goyolo.NewGraph(layers), det: det, headIn: []int{27, 22, 15}}
	for i := range layers {
		if err := m.RegisterModule(fmt.Sprint(i), layers[i].Module); err != nil {
			return nil, err
		}
	}
	return m, nil
}

// chsAt returns the recorded width of layer f (absolute, ≥0) relative to the
// current index i for negative sources.
func chsAt(chs []int, i, f int) int {
	if f < 0 {
		return chs[i+f]
	}
	return chs[f]
}

// Load builds the model and copies an exported safetensors state in by name.
// ForwardTrain runs to the raw head outputs for the training loss: box
// distribution logits [b, regMax*4, A], class logits [b, nc, A] and the
// per-level (h, w) feature shapes.
func (m *Model[T]) ForwardTrain(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], *gotorch.Tensor[T], [][2]int, error) {
	if _, err := m.g.ForwardN(x, m.g.Len()-1); err != nil {
		return nil, nil, nil, err
	}
	xs := make([]*gotorch.Tensor[T], len(m.headIn))
	for i, f := range m.headIn {
		xs[i] = m.g.Output(f)
	}
	return m.det.ForwardListTrain(xs)
}

func Load[T gotorch.DType](size string, nc int, weightsPath string) (*Model[T], error) {
	m, err := New[T](size, nc)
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

// LoadWeights copies an exported safetensors state into the model by name.
func (m *Model[T]) LoadWeights(st map[string]any) error {
	return goyolo.LoadStateTensors(&m.Module, st)
}

// Forward runs the full network; returns [1, 4+nc, anchors].
func (m *Model[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return m.g.Forward(x)
}

// LayerOutput exposes the cached output of layer i for parity debugging.
func (m *Model[T]) LayerOutput(i int) *gotorch.Tensor[T] { return m.g.Output(i) }
