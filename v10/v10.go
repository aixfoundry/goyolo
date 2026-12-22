// Package v10 assembles YOLOv10 n/s/m/l/x from the goyolo block library.
// The table mirrors ultralytics yolov10.yaml: C2f stages with SCDown
// downsampling, SPPF + PSA, and the light DWConv v10Detect head (the
// one2one branch; the one2many training-only branch is skipped at
// inference). Parameter names match the official yolov10n.pt checkpoint.
package v10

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
	"x": {1.00, 1.50, 512},
}

type layerSpec[T gotorch.DType] struct {
	from  []int
	build func(cin int) (module any, outCh int, err error)
}

// Model is a built v10 network.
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
		return nil, fmt.Errorf("goyolo/v10: unknown size %q", size)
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
	scdown := func(cout int) func(int) (any, int, error) {
		return func(cin int) (any, int, error) {
			m, err := NewSCDown[T](cin, cout)
			return m, cout, err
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
		{[]int{-1}, conv(c(64), 3, 2)},        // 0-P1/2
		{[]int{-1}, conv(c(128), 3, 2)},       // 1-P2/4
		{[]int{-1}, c2f(c(128), r(3), true)},  // 2
		{[]int{-1}, conv(c(256), 3, 2)},       // 3-P3/8
		{[]int{-1}, c2f(c(256), r(6), true)},  // 4
		{[]int{-1}, scdown(c(512))},           // 5-P4/16
		{[]int{-1}, c2f(c(512), r(6), true)},  // 6
		{[]int{-1}, scdown(c(1024))},          // 7-P5/32
		{[]int{-1}, c2f(c(1024), r(3), true)}, // 8
		{[]int{-1}, func(cin int) (any, int, error) { // 9 SPPF
			m, err := goyolo.NewSPPF[T](cin, c(1024), 5)
			return m, c(1024), err
		}},
		{[]int{-1}, func(cin int) (any, int, error) { // 10 PSA
			m, err := NewPSA[T](cin, c(1024))
			return m, c(1024), err
		}},
		{[]int{-1}, up},                       // 11
		{[]int{-1, 6}, cat},                   // 12 cat backbone P4
		{[]int{-1}, c2f(c(512), r(3), false)}, // 13
		{[]int{-1}, up},                       // 14
		{[]int{-1, 4}, cat},                   // 15 cat backbone P3
		{[]int{-1}, c2f(c(256), r(3), false)}, // 16 (P3/8-small)
		{[]int{-1}, conv(c(256), 3, 2)},       // 17
		{[]int{-1, 13}, cat},                  // 18 cat head P4
		{[]int{-1}, c2f(c(512), r(3), false)}, // 19 (P4/16-medium)
		{[]int{-1}, scdown(c(512))},           // 20
		{[]int{-1, 10}, cat},                  // 21 cat head P5
		{[]int{-1}, func(cin int) (any, int, error) { // 22 C2fCIB (lk)
			m, err := NewC2fCIB[T](cin, c(1024), r(3), true, true)
			return m, c(1024), err
		}},
	}

	var layers []goyolo.Layer[T]
	chs := make([]int, 0, len(specs)+1)
	ch := 3
	var ch16, ch19, ch22 int
	for i, sp := range specs {
		mod, out, err := sp.build(ch)
		if err != nil {
			return nil, fmt.Errorf("goyolo/v10: layer %d: %w", i, err)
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
		case 16:
			ch16 = ch
		case 19:
			ch19 = ch
		case 22:
			ch22 = ch
		}
	}
	det, err := goyolo.NewDetectDual[T]([]int{ch16, ch19, ch22}, nc, []int{8, 16, 32}, true)
	if err != nil {
		return nil, err
	}
	layers = append(layers, goyolo.Layer[T]{From: []int{16, 19, 22}, Module: &det.Module, Multi: det})

	m := &Model[T]{g: goyolo.NewGraph(layers), det: det, headIn: []int{16, 19, 22}}
	for i := range layers {
		if err := m.RegisterModule(fmt.Sprint(i), layers[i].Module); err != nil {
			return nil, err
		}
	}
	return m, nil
}

// Load builds the model for size and copies an exported safetensors state in
// by exact name.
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

func makeDivisible(v float64, d int) int {
	return int(math.Ceil(v/float64(d))) * d
}

// ForwardTrainDual runs to the raw head outputs for the training loss: the
// one2many head outputs plus the one2one branch on detached features.
func (m *Model[T]) ForwardTrainDual(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], *gotorch.Tensor[T], *gotorch.Tensor[T], *gotorch.Tensor[T], [][2]int, error) {
	if _, err := m.g.ForwardN(x, m.g.Len()-1); err != nil {
		return nil, nil, nil, nil, nil, err
	}
	xs := make([]*gotorch.Tensor[T], len(m.headIn))
	for i, f := range m.headIn {
		xs[i] = m.g.Output(f)
	}
	return m.det.ForwardListTrainDual(xs)
}

// Forward runs the graph; output is the raw [B, 4+nc, A] head tensor (the
// one2one branch, as ultralytics serves it at inference).
func (m *Model[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return m.g.Forward(x)
}

// LoadWeights copies an exported safetensors state into the model by name.
func (m *Model[T]) LoadWeights(st map[string]any) error {
	return goyolo.LoadStateTensors(&m.Module, st)
}
