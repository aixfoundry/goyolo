// Package v9 assembles YOLOv9-t from the goyolo block library. The table
// mirrors ultralytics yolov9t.yaml (absolute channel counts, no scales):
// ELAN-GELAN stages built from RepNCSPELAN4 (CSP-ELAN with re-parameterized
// bottlenecks), AConv downsamples and SPPELAN. Parameter names match the
// official yolov9t.pt checkpoint (converted by ultralytics, RepConv stored
// unfused as conv1/conv2).
package v9

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"

	"github.com/aixfoundry/goyolo"
)

// Model is a built v9 network.
type Model[T gotorch.DType] struct {
	nn.Module[T]
	g      *goyolo.Graph[T]
	det    *goyolo.Detect[T]
	headIn []int
}

// AConv is the v9 downsample: 2×2 avg-pool then 3×3 stride-2 conv
// (registered as cv1 to mirror the checkpoint keys).
type AConv[T gotorch.DType] struct {
	nn.Module[T]
	cv1 *goyolo.Conv[T]
}

// NewAConv builds the block.
func NewAConv[T gotorch.DType](c1, c2 int) (*AConv[T], error) {
	cv1, err := goyolo.NewConv[T](c1, c2, 3, 2, 1, true)
	if err != nil {
		return nil, err
	}
	a := &AConv[T]{cv1: cv1}
	if err := a.RegisterModule("cv1", &cv1.Module); err != nil {
		return nil, err
	}
	return a, nil
}

// Mod exposes the embedded module base for registration.
func (a *AConv[T]) Mod() *nn.Module[T] { return &a.Module }

// Forward average-pools then convolves.
func (a *AConv[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	p, err := x.AvgPool2d([]int{2, 2}, []int{1, 1}, 0, 1, true)
	if err != nil {
		return nil, err
	}
	return nn.Call(a.cv1, p)
}

// RepConv is the unfused re-parameterized conv: SiLU(3×3 + 1×1 branches
// summed). The checkpoint stores both branches; the 1×1 kernel padding
// mirrors ultralytics (p - k/2 = 0).
type RepConv[T gotorch.DType] struct {
	nn.Module[T]
	conv1 *goyolo.Conv[T]
	conv2 *goyolo.Conv[T]
}

// NewRepConv builds the dual-branch conv (k=3, s=1 for the v9 bottlenecks).
func NewRepConv[T gotorch.DType](c1, c2 int) (*RepConv[T], error) {
	conv1, err := goyolo.NewConv[T](c1, c2, 3, 1, 1, false)
	if err != nil {
		return nil, err
	}
	conv2, err := goyolo.NewConv[T](c1, c2, 1, 1, 0, false)
	if err != nil {
		return nil, err
	}
	r := &RepConv[T]{conv1: conv1, conv2: conv2}
	if err := r.RegisterModule("conv1", &conv1.Module); err != nil {
		return nil, err
	}
	if err := r.RegisterModule("conv2", &conv2.Module); err != nil {
		return nil, err
	}
	return r, nil
}

// Mod exposes the embedded module base for registration.
func (r *RepConv[T]) Mod() *nn.Module[T] { return &r.Module }

// Forward sums both branches and applies SiLU.
func (r *RepConv[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	a, err := nn.Call(r.conv1, x)
	if err != nil {
		return nil, err
	}
	b, err := nn.Call(r.conv2, x)
	if err != nil {
		return nil, err
	}
	s, err := a.Add(b)
	if err != nil {
		return nil, err
	}
	return s.SiLU()
}

// RepBottleneck is a Bottleneck whose cv1 is a RepConv.
type RepBottleneck[T gotorch.DType] struct {
	nn.Module[T]
	cv1 *RepConv[T]
	cv2 *goyolo.Conv[T]
}

// NewRepBottleneck builds cv1=RepConv, cv2=1×1 with residual.
func NewRepBottleneck[T gotorch.DType](c1, c2 int) (*RepBottleneck[T], error) {
	cv1, err := NewRepConv[T](c1, c2)
	if err != nil {
		return nil, err
	}
	cv2, err := goyolo.NewConv[T](c2, c2, 3, 1, 1, true)
	if err != nil {
		return nil, err
	}
	b := &RepBottleneck[T]{cv1: cv1, cv2: cv2}
	if err := b.RegisterModule("cv1", &cv1.Module); err != nil {
		return nil, err
	}
	if err := b.RegisterModule("cv2", &cv2.Module); err != nil {
		return nil, err
	}
	return b, nil
}

// Mod exposes the embedded module base for registration.
func (b *RepBottleneck[T]) Mod() *nn.Module[T] { return &b.Module }

// Forward runs the bottleneck with a residual.
func (b *RepBottleneck[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	y, err := nn.Call(b.cv1, x)
	if err != nil {
		return nil, err
	}
	y, err = nn.Call(b.cv2, y)
	if err != nil {
		return nil, err
	}
	return x.Add(y)
}

// RepCSP is the C3 container with RepBottlenecks (ultralytics RepCSP).
type RepCSP[T gotorch.DType] struct {
	nn.Module[T]
	cv1, cv2, cv3 *goyolo.Conv[T]
	m             []*RepBottleneck[T]
}

// NewRepCSP builds cv1/cv2 1×1, n RepBottlenecks, cv3 1×1.
func NewRepCSP[T gotorch.DType](c1, c2, n int) (*RepCSP[T], error) {
	hidden := c2 / 2
	cv1, err := goyolo.NewConv[T](c1, hidden, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	cv2, err := goyolo.NewConv[T](c1, hidden, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	cv3, err := goyolo.NewConv[T](2*hidden, c2, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	c := &RepCSP[T]{cv1: cv1, cv2: cv2, cv3: cv3}
	stages := make([]nn.Forwarder[T], n)
	for i := range n {
		b, err := NewRepBottleneck[T](hidden, hidden)
		if err != nil {
			return nil, err
		}
		c.m = append(c.m, b)
		stages[i] = b
	}
	seq, err := nn.NewSequential(stages...)
	if err != nil {
		return nil, err
	}
	if err := c.RegisterModule("cv1", &cv1.Module); err != nil {
		return nil, err
	}
	if err := c.RegisterModule("cv2", &cv2.Module); err != nil {
		return nil, err
	}
	if err := c.RegisterModule("cv3", &cv3.Module); err != nil {
		return nil, err
	}
	if err := c.RegisterModule("m", &seq.Module); err != nil {
		return nil, err
	}
	return c, nil
}

// Mod exposes the embedded module base for registration.
func (c *RepCSP[T]) Mod() *nn.Module[T] { return &c.Module }

// Forward runs the C3 pattern: bottlenecks on the cv1 branch, cv2 passes
// through, concat then cv3 (cv3(cat((m(cv1(x)), cv2(x)), 1))).
func (c *RepCSP[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	a, err := nn.Call(c.cv1, x)
	if err != nil {
		return nil, err
	}
	for _, m := range c.m {
		if a, err = m.Forward(a); err != nil {
			return nil, err
		}
	}
	b, err := nn.Call(c.cv2, x)
	if err != nil {
		return nil, err
	}
	cat, err := a.Cat([]*gotorch.Tensor[T]{b}, 1)
	if err != nil {
		return nil, err
	}
	return nn.Call(c.cv3, cat)
}

// ELAN1 is the v9 entry-stage ELAN: four plain convs (1×1 → 3×3 → 3×3 → 1×1)
// over the two cv1 halves — NOT a RepNCSPELAN4 variant (its checkpoints have
// no inner RepCSP keys).
type ELAN1[T gotorch.DType] struct {
	nn.Module[T]
	cv1, cv2, cv3, cv4 *goyolo.Conv[T]
}

// NewELAN1 builds the block.
func NewELAN1[T gotorch.DType](c1, c2, c3, c4 int) (*ELAN1[T], error) {
	cv1, err := goyolo.NewConv[T](c1, c3, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	cv2, err := goyolo.NewConv[T](c3/2, c3/2, 3, 1, 1, true)
	if err != nil {
		return nil, err
	}
	cv3, err := goyolo.NewConv[T](c3/2, c3/2, 3, 1, 1, true)
	if err != nil {
		return nil, err
	}
	cv4, err := goyolo.NewConv[T](c3+2*c4, c2, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	e := &ELAN1[T]{cv1: cv1, cv2: cv2, cv3: cv3, cv4: cv4}
	for name, m := range map[string]*goyolo.Conv[T]{"cv1": cv1, "cv2": cv2, "cv3": cv3, "cv4": cv4} {
		if err := e.RegisterModule(name, &m.Module); err != nil {
			return nil, err
		}
	}
	return e, nil
}

// Mod exposes the embedded module base for registration.
func (e *ELAN1[T]) Mod() *nn.Module[T] { return &e.Module }

// Forward runs cv1 halves through cv2/cv3 and projects with cv4.
func (e *ELAN1[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	halves, err := nn.Call(e.cv1, x)
	if err != nil {
		return nil, err
	}
	parts, err := halves.Chunk(2, 1)
	if err != nil {
		return nil, err
	}
	y2, err := nn.Call(e.cv2, parts[1])
	if err != nil {
		return nil, err
	}
	y3, err := nn.Call(e.cv3, y2)
	if err != nil {
		return nil, err
	}
	cat, err := parts[0].Cat([]*gotorch.Tensor[T]{parts[1], y2, y3}, 1)
	if err != nil {
		return nil, err
	}
	return nn.Call(e.cv4, cat)
}

// RepNCSPELAN4 is the CSP-ELAN block.
type RepNCSPELAN4[T gotorch.DType] struct {
	nn.Module[T]
	cv1   *goyolo.Conv[T]
	cv2   *nn.Sequential[T]
	cv3   *nn.Sequential[T]
	cv4   *goyolo.Conv[T]
	inner *RepCSP[T] // first arm's CSP block (cv2[0]); exposed for drill-down
}

// NewRepNCSPELAN4 builds cv1 → [RepCSP+Conv, RepCSP+Conv] → cv4 over the
// two cv1 halves.
func NewRepNCSPELAN4[T gotorch.DType](c1, c2, c3, c4, n int) (*RepNCSPELAN4[T], error) {
	cv1, err := goyolo.NewConv[T](c1, c3, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	inner1, err := NewRepCSP[T](c3/2, c4, n)
	if err != nil {
		return nil, err
	}
	tail1, err := goyolo.NewConv[T](c4, c4, 3, 1, 1, true)
	if err != nil {
		return nil, err
	}
	inner2, err := NewRepCSP[T](c4, c4, n)
	if err != nil {
		return nil, err
	}
	tail2, err := goyolo.NewConv[T](c4, c4, 3, 1, 1, true)
	if err != nil {
		return nil, err
	}
	cv2, err := nn.NewSequential(inner1, tail1)
	if err != nil {
		return nil, err
	}
	cv3, err := nn.NewSequential(inner2, tail2)
	if err != nil {
		return nil, err
	}
	cv4, err := goyolo.NewConv[T](c3+2*c4, c2, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	b := &RepNCSPELAN4[T]{cv1: cv1, cv2: cv2, cv3: cv3, cv4: cv4, inner: inner1}
	if err := b.RegisterModule("cv1", &cv1.Module); err != nil {
		return nil, err
	}
	if err := b.RegisterModule("cv2", &cv2.Module); err != nil {
		return nil, err
	}
	if err := b.RegisterModule("cv3", &cv3.Module); err != nil {
		return nil, err
	}
	if err := b.RegisterModule("cv4", &cv4.Module); err != nil {
		return nil, err
	}
	return b, nil
}

// Mod exposes the embedded module base for registration.
func (b *RepNCSPELAN4[T]) Mod() *nn.Module[T] { return &b.Module }

// Forward runs cv1 halves through the two CSP-ELAN arms and projects.
func (b *RepNCSPELAN4[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	halves, err := nn.Call(b.cv1, x)
	if err != nil {
		return nil, err
	}
	parts, err := halves.Chunk(2, 1)
	if err != nil {
		return nil, err
	}
	ys := []*gotorch.Tensor[T]{parts[0], parts[1]}
	for _, arm := range []nn.Forwarder[T]{b.cv2, b.cv3} {
		y, err := arm.Forward(ys[len(ys)-1])
		if err != nil {
			return nil, err
		}
		ys = append(ys, y)
	}
	cat, err := ys[0].Cat(ys[1:], 1)
	if err != nil {
		return nil, err
	}
	return nn.Call(b.cv4, cat)
}

// SPPELAN is the v9 spatial pyramid: 1×1 + three max-pools + 1×1.
type SPPELAN[T gotorch.DType] struct {
	nn.Module[T]
	cv1, cv5 *goyolo.Conv[T]
	m        []*gotorch.Tensor[T] // scratch, unused
	k        int
}

// NewSPPELAN builds the block (ultralytics k=5).
func NewSPPELAN[T gotorch.DType](c1, c3, k int) (*SPPELAN[T], error) {
	cv1, err := goyolo.NewConv[T](c1, c3, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	cv5, err := goyolo.NewConv[T](4*c3, c1, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	s := &SPPELAN[T]{cv1: cv1, cv5: cv5, k: k}
	if err := s.RegisterModule("cv1", &cv1.Module); err != nil {
		return nil, err
	}
	if err := s.RegisterModule("cv5", &cv5.Module); err != nil {
		return nil, err
	}
	return s, nil
}

// Mod exposes the embedded module base for registration.
func (s *SPPELAN[T]) Mod() *nn.Module[T] { return &s.Module }

// Forward chains cv1 through three max-pools and projects the concat.
func (s *SPPELAN[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	y, err := nn.Call(s.cv1, x)
	if err != nil {
		return nil, err
	}
	ys := []*gotorch.Tensor[T]{y}
	for range 3 {
		if y, err = y.MaxPool2d([]int{s.k, s.k}, []int{1, 1}, s.k/2, 1); err != nil {
			return nil, err
		}
		ys = append(ys, y)
	}
	cat, err := ys[0].Cat(ys[1:], 1)
	if err != nil {
		return nil, err
	}
	return nn.Call(s.cv5, cat)
}

// layerSpec mirrors v11's graph plan.
type layerSpec[T gotorch.DType] struct {
	from  []int
	build func(cin int) (module any, outCh int, err error)
}

// New builds the yolov9t network (absolute channels per the yaml).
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

func New[T gotorch.DType](nc int) (*Model[T], error) {
	conv := func(cout, k, s int) func(int) (any, int, error) {
		return func(cin int) (any, int, error) {
			m, err := goyolo.NewConv[T](cin, cout, k, s, k/2, true)
			return m, cout, err
		}
	}
	elan := func(c2, c3, c4, n int) func(int) (any, int, error) {
		return func(cin int) (any, int, error) {
			m, err := NewRepNCSPELAN4[T](cin, c2, c3, c4, n)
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
		{[]int{-1}, conv(16, 3, 2)}, // 0-P1/2
		{[]int{-1}, conv(32, 3, 2)}, // 1-P2/4
		{[]int{-1}, func(cin int) (any, int, error) { // 2 ELAN1
			m, err := NewELAN1[T](cin, 32, 32, 16)
			return m, 32, err
		}},
		{[]int{-1}, func(cin int) (any, int, error) { // 3 AConv
			m, err := NewAConv[T](cin, 64)
			return m, 64, err
		}},
		{[]int{-1}, elan(64, 64, 32, 3)}, // 4
		{[]int{-1}, func(cin int) (any, int, error) { // 5 AConv
			m, err := NewAConv[T](cin, 96)
			return m, 96, err
		}},
		{[]int{-1}, elan(96, 96, 48, 3)}, // 6
		{[]int{-1}, func(cin int) (any, int, error) { // 7 AConv
			m, err := NewAConv[T](cin, 128)
			return m, 128, err
		}},
		{[]int{-1}, elan(128, 128, 64, 3)}, // 8
		{[]int{-1}, func(cin int) (any, int, error) { // 9 SPPELAN
			m, err := NewSPPELAN[T](cin, 64, 5)
			return m, 128, err
		}},
		{[]int{-1}, up},                  // 10
		{[]int{-1, 6}, cat},              // 11 cat backbone P4
		{[]int{-1}, elan(96, 96, 48, 3)}, // 12
		{[]int{-1}, up},                  // 13
		{[]int{-1, 4}, cat},              // 14 cat backbone P3
		{[]int{-1}, elan(64, 64, 32, 3)}, // 15
		{[]int{-1}, func(cin int) (any, int, error) { // 16 AConv
			m, err := NewAConv[T](cin, 48)
			return m, 48, err
		}},
		{[]int{-1, 12}, cat},             // 17 cat head P4
		{[]int{-1}, elan(96, 96, 48, 3)}, // 18 (P4/16-medium)
		{[]int{-1}, func(cin int) (any, int, error) { // 19 AConv
			m, err := NewAConv[T](cin, 64)
			return m, 64, err
		}},
		{[]int{-1, 9}, cat},                // 20 cat head P5
		{[]int{-1}, elan(128, 128, 64, 3)}, // 21 (P5/32-large)
	}

	var layers []goyolo.Layer[T]
	chs := make([]int, 0, len(specs)+1)
	ch := 3
	var ch15, ch18, ch21 int
	for i, sp := range specs {
		mod, out, err := sp.build(ch)
		if err != nil {
			return nil, fmt.Errorf("goyolo/v9: layer %d: %w", i, err)
		}
		if out == 0 {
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
	for i := range layers {
		if err := m.RegisterModule(fmt.Sprint(i), layers[i].Module); err != nil {
			return nil, err
		}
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
