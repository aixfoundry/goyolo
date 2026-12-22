// Package v5 assembles YOLOv5 n/s/m/l/x/u from the goyolo block library.
// The table mirrors ultralytics yolov5.yaml: k=6 stem Conv, C3 blocks, and
// the shared anchor-free Detect head (the "u" variant shipped in official
// yolov5nu.pt checkpoints; pre-u anchor-based v5 .pt files use a different
// head and are not covered here).
package v5

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"

	"github.com/aixfoundry/goyolo"
)

// scales mirrors the yaml [depth, width, max_channels] per size (note v5's
// x-depth 1.33, unlike v8's 1.0).
var scales = map[string][3]float64{
	"n": {0.33, 0.25, 1024},
	"s": {0.33, 0.50, 1024},
	"m": {0.67, 0.75, 1024},
	"l": {1.00, 1.00, 1024},
	"x": {1.33, 1.25, 1024},
}

type layerSpec[T gotorch.DType] struct {
	from  []int
	build func(cin int) (module any, outCh int, err error)
}

// Model is a built v5 network.
type Model[T gotorch.DType] struct {
	nn.Module[T]
	g      *goyolo.Graph[T]
	det    *goyolo.Detect[T]
	headIn []int
}

// New builds the architecture for size and class count (no weights).
func New[T gotorch.DType](size string, nc int) (*Model[T], error) {
	sc, ok := scales[size]
	if !ok {
		return nil, fmt.Errorf("goyolo/v5: unknown size %q", size)
	}
	depth, width, maxCh := sc[0], sc[1], sc[2]
	c := func(v float64) int { return makeDivisible(math.Min(v, maxCh)*width, 8) }
	r := func(n int) int {
		if n > 1 {
			return max(int(math.Round(float64(n)*depth)), 1)
		}
		return n
	}
	conv := func(cout, k, s, p int) func(int) (any, int, error) {
		return func(cin int) (any, int, error) {
			m, err := goyolo.NewConv[T](cin, cout, k, s, p, true)
			return m, cout, err
		}
	}
	c3 := func(cout, n int, shortcut bool) func(int) (any, int, error) {
		return func(cin int) (any, int, error) {
			m, err := goyolo.NewC3[T](cin, cout, n, shortcut)
			return m, cout, err
		}
	}
	headC3 := func(cout int) func(int) (any, int, error) { return c3(cout, r(3), false) }
	up := func(int) (any, int, error) {
		m, err := goyolo.NewUpsampleNearest[T]()
		return m, 0, err
	}
	cat := func(int) (any, int, error) {
		m, err := goyolo.NewConcat[T](1)
		return m, 0, err
	}

	specs := []layerSpec[T]{
		{[]int{-1}, conv(c(64), 6, 2, 2)},    // 0-P1/2 (stem k=6, p=2)
		{[]int{-1}, conv(c(128), 3, 2, 1)},   // 1-P2/4
		{[]int{-1}, c3(c(128), r(3), true)},  // 2
		{[]int{-1}, conv(c(256), 3, 2, 1)},   // 3-P3/8
		{[]int{-1}, c3(c(256), r(6), true)},  // 4
		{[]int{-1}, conv(c(512), 3, 2, 1)},   // 5-P4/16
		{[]int{-1}, c3(c(512), r(9), true)},  // 6
		{[]int{-1}, conv(c(1024), 3, 2, 1)},  // 7-P5/32
		{[]int{-1}, c3(c(1024), r(3), true)}, // 8
		{[]int{-1}, func(cin int) (any, int, error) { // 9 SPPF
			m, err := goyolo.NewSPPF[T](cin, c(1024), 5)
			return m, c(1024), err
		}},
		{[]int{-1}, conv(c(512), 1, 1, 0)}, // 10
		{[]int{-1}, up},                    // 11
		{[]int{-1, 6}, cat},                // 12 cat backbone P4
		{[]int{-1}, headC3(c(512))},        // 13
		{[]int{-1}, conv(c(256), 1, 1, 0)}, // 14
		{[]int{-1}, up},                    // 15
		{[]int{-1, 4}, cat},                // 16 cat backbone P3
		{[]int{-1}, headC3(c(256))},        // 17 (P3/8-small)
		{[]int{-1}, conv(c(256), 3, 2, 1)}, // 18
		{[]int{-1, 14}, cat},               // 19 cat head P4
		{[]int{-1}, headC3(c(512))},        // 20 (P4/16-medium)
		{[]int{-1}, conv(c(512), 3, 2, 1)}, // 21
		{[]int{-1, 10}, cat},               // 22 cat head P5
		{[]int{-1}, headC3(c(1024))},       // 23 (P5/32-large)
	}

	var layers []goyolo.Layer[T]
	chs := make([]int, 0, len(specs)+1)
	ch := 3
	var ch17, ch20, ch23 int
	for i, sp := range specs {
		mod, out, err := sp.build(ch)
		if err != nil {
			return nil, fmt.Errorf("goyolo/v5: layer %d: %w", i, err)
		}
		if out == 0 { // upsample keeps the width; concat sums its sources
			out = ch
			for _, f := range sp.from {
				if f != -1 {
					out += chs[f]
				}
			}
		}
		chs = append(chs, out)
		ch = out
		base := mod.(interface{ Mod() *nn.Module[T] }).Mod()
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
		case 17:
			ch17 = ch
		case 20:
			ch20 = ch
		case 23:
			ch23 = ch
		}
	}
	det, err := goyolo.NewDetect[T]([]int{ch17, ch20, ch23}, nc, []int{8, 16, 32}, false)
	if err != nil {
		return nil, err
	}
	layers = append(layers, goyolo.Layer[T]{From: []int{17, 20, 23}, Module: &det.Module, Multi: det})

	m := &Model[T]{g: goyolo.NewGraph(layers), det: det, headIn: []int{17, 20, 23}}
	for i := range layers {
		if err := m.RegisterModule(fmt.Sprint(i), layers[i].Module); err != nil {
			return nil, err
		}
	}
	return m, nil
}

// Load builds the model for size and copies an exported safetensors state in
// by exact name.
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

func makeDivisible(x float64, d int) int {
	return int(math.Ceil(x/float64(d))) * d
}
