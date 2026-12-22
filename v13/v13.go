// Package v13 assembles YOLOv13 n/s/l/x from the goyolo block library.
// The table mirrors iMoonLab yolov13.yaml: a dilated-conv stem into
// DSConv/DSC3k2 stages, the v12 area-attention A2C2f stages, the HyperACE
// hypergraph correlation block feeding FullPAD gated tunnels at every
// scale, and the standard v8 Detect head. The n-scale checkpoint carries
// numHyperedges=4 (the disk yaml says 8 — the weights are the truth).
// Parameter names match the official yolov13n.pt checkpoint.
package v13

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"

	"github.com/aixfoundry/goyolo"
)

// scales mirrors the yaml [depth, width, max_channels] per size.
var scales = map[string][3]float64{
	"n": {0.50, 0.25, 1024},
	"s": {0.50, 0.50, 1024},
	"l": {1.00, 1.00, 512},
	"x": {1.00, 1.50, 512},
}

type layerSpec[T gotorch.DType] struct {
	from    []int
	build   func(cin int) (module any, outCh int, err error)
	passOut bool // tunnel: output width = first input's width
}

// Model is a built v13 network.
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
		return nil, fmt.Errorf("goyolo/v13: unknown size %q", size)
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
	convD := func(cout, k, s, g int) func(int) (any, int, error) {
		// grouped stem conv (yaml 5th arg = groups), autopad p = k/2.
		return func(cin int) (any, int, error) {
			m, err := goyolo.NewConvG[T](cin, cout, k, s, k/2, g, true)
			return m, cout, err
		}
	}
	dsc3k2 := func(cout, n int, dsc3k bool, e float64) func(int) (any, int, error) {
		return func(cin int) (any, int, error) {
			m, err := goyolo.NewDSC3k2[T](cin, cout, n, dsc3k, e, true)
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
	tunnel := func(from []int) layerSpec[T] {
		return layerSpec[T]{from, func(int) (any, int, error) {
			m, err := goyolo.NewFullPADTunnel[T]()
			return m, 0, err
		}, true}
	}

	specs := []layerSpec[T]{
		{from: []int{-1}, build: conv(c(64), 3, 2)},                 // 0-P1/2
		{from: []int{-1}, build: convD(c(128), 3, 2, 2)},            // 1-P2/4 (grouped)
		{from: []int{-1}, build: dsc3k2(c(256), r(2), false, 0.25)}, // 2
		{from: []int{-1}, build: convD(c(256), 3, 2, 4)},            // 3-P3/8 (grouped)
		{from: []int{-1}, build: dsc3k2(c(512), r(2), false, 0.25)}, // 4
		{from: []int{-1}, build: func(cin int) (any, int, error) { // 5 DSConv down
			m, err := goyolo.NewDSConv[T](cin, c(512), 3, 2, 1)
			return m, c(512), err
		}},
		{from: []int{-1}, build: func(cin int) (any, int, error) { // 6 A2C2f
			m, err := goyolo.NewA2C2f13[T](cin, c(512), r(4), 4)
			return m, c(512), err
		}},
		{from: []int{-1}, build: func(cin int) (any, int, error) { // 7 DSConv down
			m, err := goyolo.NewDSConv[T](cin, c(1024), 3, 2, 1)
			return m, c(1024), err
		}},
		{from: []int{-1}, build: func(cin int) (any, int, error) { // 8 A2C2f
			m, err := goyolo.NewA2C2f13[T](cin, c(1024), r(4), 1)
			return m, c(1024), err
		}},
		{from: []int{4, 6, 8}, build: func(int) (any, int, error) { // 9 HyperACE (c1 = P3 width)
			m, err := goyolo.NewHyperACE[T](c(512), c(512), r(2), 4, true, true, 0.5, 1, true)
			return m, c(512), err
		}},
		{from: []int{9}, build: up}, // 10 (from 9)
		{from: []int{9}, build: func(cin int) (any, int, error) { // 11 down-branch
			m, err := goyolo.NewDownsampleConv[T](cin, true)
			return m, cin * 2, err
		}},
		tunnel([]int{6, 9}),                                        // 12
		tunnel([]int{4, 10}),                                       // 13
		tunnel([]int{8, 11}),                                       // 14
		{from: []int{-1}, build: up},                               // 15 (ups 14, P5 branch)
		{from: []int{-1, 12}, build: cat},                          // 16 cat backbone P4
		{from: []int{-1}, build: dsc3k2(c(512), r(2), true, 0.5)},  // 17
		tunnel([]int{-1, 9}),                                       // 18
		{from: []int{17}, build: up},                               // 19
		{from: []int{-1, 13}, build: cat},                          // 20 cat backbone P3
		{from: []int{-1}, build: dsc3k2(c(256), r(2), true, 0.5)},  // 21 (P3/8-small)
		{from: []int{10}, build: conv(c(256), 1, 1)},               // 22 (from 10)
		tunnel([]int{21, 22}),                                      // 23
		{from: []int{-1}, build: conv(c(256), 3, 2)},               // 24
		{from: []int{-1, 18}, build: cat},                          // 25 cat head P4
		{from: []int{-1}, build: dsc3k2(c(512), r(2), true, 0.5)},  // 26 (P4/16-medium)
		tunnel([]int{-1, 9}),                                       // 27
		{from: []int{26}, build: conv(c(512), 3, 2)},               // 28 (from 26)
		{from: []int{-1, 14}, build: cat},                          // 29 cat head P5
		{from: []int{-1}, build: dsc3k2(c(1024), r(2), true, 0.5)}, // 30 (P5/32-large)
		tunnel([]int{-1, 11}),                                      // 31
	}

	var layers []goyolo.Layer[T]
	chs := make([]int, 0, len(specs)+1)
	ch := 3
	var ch23, ch27, ch31 int
	for i, sp := range specs {
		cin := ch
		if len(sp.from) == 1 && sp.from[0] >= 0 {
			cin = chs[sp.from[0]] // module consumes a cached layer's output
		}
		mod, out, err := sp.build(cin)
		if err != nil {
			return nil, fmt.Errorf("goyolo/v13: layer %d: %w", i, err)
		}
		if out == 0 || sp.passOut { // tunnels/upsample pass through, concat sums
			switch {
			case sp.passOut: // tunnel: first input's width
				if sp.from[0] == -1 {
					out = ch
				} else {
					out = chs[sp.from[0]]
				}
			case len(sp.from) == 1 && sp.from[0] >= 0: // passthrough source
				out = chs[sp.from[0]]
			default:
				out = ch
				for _, f := range sp.from {
					if f != -1 {
						out += chs[f]
					}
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
		case 23:
			ch23 = ch
		case 27:
			ch27 = ch
		case 31:
			ch31 = ch
		}
	}
	det, err := goyolo.NewDetect[T]([]int{ch23, ch27, ch31}, nc, []int{8, 16, 32}, true)
	if err != nil {
		return nil, err
	}
	layers = append(layers, goyolo.Layer[T]{From: []int{23, 27, 31}, Module: &det.Module, Multi: det})

	m := &Model[T]{g: goyolo.NewGraph(layers), det: det, headIn: []int{23, 27, 31}}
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
