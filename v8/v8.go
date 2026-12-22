// Package v8 assembles YOLOv8 n/s/m/l/x from the goyolo block library.
// The layer table mirrors ultralytics yolov8.yaml exactly; parameter names
// ("0.conv.weight", "22.cv2.0.0.conv.weight", …) match the checkpoints, so
// safetensors exported from .pt files load by name (see tools/export_weights.py).
package v8

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"

	"github.com/aixfoundry/goyolo"
)

// scales mirrors the yaml [depth, width, max_channels] per size.
var scales = map[string][3]float64{
	"n": {0.33, 0.25, 1024},
	"s": {0.33, 0.50, 1024},
	"m": {0.67, 0.75, 768},
	"l": {1.00, 1.00, 512},
	"x": {1.00, 1.25, 512},
}

// layerSpec is one yaml row: from-indices plus a builder over the current
// input channels, returning the module and its output channels.
type layerSpec[T gotorch.DType] struct {
	from  []int
	build func(cin int) (module any, outCh int, err error)
}

// Model is a built v8 network.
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
		return nil, fmt.Errorf("goyolo/v8: unknown size %q", size)
	}
	depth, width, maxCh := sc[0], sc[1], sc[2]
	c := func(v float64) int { return makeDivisible(math.Min(v, maxCh)*width, 8) }
	r := func(n int) int {
		if n > 1 {
			return max(int(math.Round(float64(n)*depth)), 1)
		}
		return n
	}
	conv := func(cout, k, s int) func(int) (any, int, error) {
		return func(cin int) (any, int, error) {
			m, err := goyolo.NewConv[T](cin, cout, k, s, k/2, true)
			return m, cout, err
		}
	}
	c2f := func(cout, n int, shortcut bool) func(int) (any, int, error) {
		return func(cin int) (any, int, error) {
			m, err := goyolo.NewC2f[T](cin, cout, n, shortcut)
			return m, cout, err
		}
	}

	headC2f := func(cout int) func(int) (any, int, error) { return c2f(cout, r(3), false) }
	specs := []layerSpec[T]{
		{[]int{-1}, conv(c(64), 3, 2)},        // 0-P1/2
		{[]int{-1}, conv(c(128), 3, 2)},       // 1-P2/4
		{[]int{-1}, c2f(c(128), r(3), true)},  // 2
		{[]int{-1}, conv(c(256), 3, 2)},       // 3-P3/8
		{[]int{-1}, c2f(c(256), r(6), true)},  // 4
		{[]int{-1}, conv(c(512), 3, 2)},       // 5-P4/16
		{[]int{-1}, c2f(c(512), r(6), true)},  // 6
		{[]int{-1}, conv(c(1024), 3, 2)},      // 7-P5/32
		{[]int{-1}, c2f(c(1024), r(3), true)}, // 8
		{[]int{-1}, func(cin int) (any, int, error) { // 9 SPPF
			m, err := goyolo.NewSPPF[T](cin, c(1024), 5)
			return m, c(1024), err
		}},
		{[]int{-1}, func(int) (any, int, error) { // 10 Upsample
			m, err := goyolo.NewUpsampleNearest[T]()
			return m, 0, err
		}},
		{[]int{-1, 6}, func(int) (any, int, error) { // 11 cat backbone P4
			m, err := goyolo.NewConcat[T](1)
			return m, 0, err
		}},
		{[]int{-1}, headC2f(c(512))}, // 12
		{[]int{-1}, func(int) (any, int, error) { // 13 Upsample
			m, err := goyolo.NewUpsampleNearest[T]()
			return m, 0, err
		}},
		{[]int{-1, 4}, func(int) (any, int, error) { // 14 cat backbone P3
			m, err := goyolo.NewConcat[T](1)
			return m, 0, err
		}},
		{[]int{-1}, headC2f(c(256))},    // 15 (P3/8-small)
		{[]int{-1}, conv(c(256), 3, 2)}, // 16
		{[]int{-1, 12}, func(int) (any, int, error) { // 17 cat head P4
			m, err := goyolo.NewConcat[T](1)
			return m, 0, err
		}},
		{[]int{-1}, headC2f(c(512))},    // 18 (P4/16-medium)
		{[]int{-1}, conv(c(512), 3, 2)}, // 19
		{[]int{-1, 9}, func(int) (any, int, error) { // 20 cat head P5
			m, err := goyolo.NewConcat[T](1)
			return m, 0, err
		}},
		{[]int{-1}, headC2f(c(1024))}, // 21 (P5/32-large)
	}

	var layers []goyolo.Layer[T]
	chs := make([]int, 0, len(specs)+1)
	ch := 3
	var ch15, ch18, ch21 int
	for i, sp := range specs {
		mod, out, err := sp.build(ch)
		if err != nil {
			return nil, fmt.Errorf("goyolo/v8: layer %d: %w", i, err)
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
		ch = out
		switch i {
		case 15:
			ch15 = ch
		case 18:
			ch18 = ch
		case 21:
			ch21 = ch
		}
	}
	det, err := goyolo.NewDetect[T]([]int{ch15, ch18, ch21}, nc, []int{8, 16, 32}, false)
	if err != nil {
		return nil, err
	}
	layers = append(layers, goyolo.Layer[T]{From: []int{15, 18, 21}, Module: &det.Module, Multi: det})

	m := &Model[T]{g: goyolo.NewGraph(layers), det: det, headIn: []int{15, 18, 21}}
	m.g = goyolo.NewGraph(layers)
	for i := range layers {
		if err := m.RegisterModule(fmt.Sprint(i), layers[i].Module); err != nil {
			return nil, err
		}
	}
	return m, nil
}

// Load builds the model for size and copies an exported safetensors state in
// by exact name (architecture drift fails loudly via LoadStateTensors).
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

// LayerOutput exposes the cached output of layer i for parity debugging.
func (m *Model[T]) LayerOutput(i int) *gotorch.Tensor[T] { return m.g.Output(i) }

// makeDivisible mirrors ultralytics make_divisible (default divisor 8).
func makeDivisible(x float64, d int) int {
	return int(math.Ceil(x/float64(d))) * d
}
