// Package v12 assembles YOLO12 n/s/m/l/x from the goyolo block library.
// The table mirrors ultralytics yolo12.yaml: the C3k2 stages, the
// area-attention A2C2f stages (head ones are structurally C3k2 with C3k
// modules), and the DWConv Detect head. Parameter names match the official
// yolo12n.pt checkpoints so exported safetensors load by name.
package v12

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
	"m": {0.50, 1.00, 512},
	"l": {1.00, 1.00, 512},
	"x": {1.00, 1.50, 512},
}

type layerSpec[T gotorch.DType] struct {
	from  []int
	build func(cin int) (module any, outCh int, err error)
}

// numF converts a float constant to the tensor dtype; DType includes bool,
// which blocks direct numeric conversion, so values route through any.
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

// Model is a built v12 network.
type Model[T gotorch.DType] struct {
	nn.Module[T]
	g *goyolo.Graph[T]
}

// AAttn is the ultralytics area-attention: fused qkv, per-head softmax over
// the (optionally area-partitioned) token sequence, DW positional encoding.
// Parameter names (qkv/proj/pe) mirror the yolo12 checkpoints.
type AAttn[T gotorch.DType] struct {
	nn.Module[T]
	qkv, proj, pe     *goyolo.Conv[T]
	numHeads, headDim int
	allHeadDim, area  int
}

// NewAAttn builds the module (numHeads = dim//32; area = number of token
// groups attention runs over).
func NewAAttn[T gotorch.DType](dim, numHeads, area int) (*AAttn[T], error) {
	qkv, err := goyolo.NewConv[T](dim, dim*3, 1, 1, 0, false)
	if err != nil {
		return nil, err
	}
	proj, err := goyolo.NewConv[T](dim, dim, 1, 1, 0, false)
	if err != nil {
		return nil, err
	}
	pe, err := goyolo.NewDWConvBias[T](dim, dim, 7, 1, 3, false)
	if err != nil {
		return nil, err
	}
	a := &AAttn[T]{qkv: qkv, proj: proj, pe: pe,
		numHeads: numHeads, headDim: dim / numHeads,
		allHeadDim: dim, area: area}
	for _, m := range []struct {
		key string
		mod *goyolo.Conv[T]
	}{{"qkv", qkv}, {"proj", proj}, {"pe", pe}} {
		if err := a.RegisterModule(m.key, &m.mod.Module); err != nil {
			return nil, err
		}
	}
	return a, nil
}

// Mod exposes the embedded module base for registration.
func (a *AAttn[T]) Mod() *nn.Module[T] { return &a.Module }

// Forward computes area-attention over the H·W token grid.
func (a *AAttn[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	s := x.Shape() // [B, C, H, W]
	b, h, w := s[0], s[2], s[3]
	n := h * w
	qkv, err := nn.Call[T](a.qkv, x)
	if err != nil {
		return nil, err
	}
	t, err := qkv.Reshape(b, a.allHeadDim*3, n) // flatten(2)
	if err != nil {
		return nil, err
	}
	t, err = t.Transpose(1, 2) // [B, N, 3A]
	if err != nil {
		return nil, err
	}
	if a.area > 1 {
		t, err = t.Reshape(b*a.area, n/a.area, a.allHeadDim*3)
		if err != nil {
			return nil, err
		}
		b, n = b*a.area, n/a.area
	}
	t, err = t.Reshape(b, n, a.numHeads, a.headDim*3)
	if err != nil {
		return nil, err
	}
	t, err = t.Permute(0, 2, 3, 1) // [B, heads, hd*3, N]
	if err != nil {
		return nil, err
	}
	parts, err := t.SplitWithSizes([]int{a.headDim, a.headDim, a.headDim}, 2)
	if err != nil {
		return nil, err
	}
	q, err := parts[0].MulS(numF[T](1 / math.Pow(float64(a.headDim), 0.5)))
	if err != nil {
		return nil, err
	}
	qt, err := q.Transpose(2, 3) // [B, heads, N, hd]
	if err != nil {
		return nil, err
	}
	attn, err := qt.MatMul(parts[1]) // [B, heads, N, N]
	if err != nil {
		return nil, err
	}
	if attn, err = attn.Softmax(3); err != nil {
		return nil, err
	}
	attnT, err := attn.Transpose(2, 3)
	if err != nil {
		return nil, err
	}
	out, err := parts[2].MatMul(attnT) // [B, heads, hd, N]
	if err != nil {
		return nil, err
	}
	out, err = out.Permute(0, 3, 1, 2) // [B, N, heads, hd]
	if err != nil {
		return nil, err
	}
	vt, err := parts[2].Permute(0, 3, 1, 2)
	if err != nil {
		return nil, err
	}
	if a.area > 1 {
		out, err = out.Reshape(s[0], n*a.area, a.allHeadDim)
		if err != nil {
			return nil, err
		}
		vt, err = vt.Reshape(s[0], n*a.area, a.allHeadDim)
		if err != nil {
			return nil, err
		}
		b, n = s[0], n*a.area
	}
	out, err = out.Reshape(b, h, w, a.allHeadDim)
	if err != nil {
		return nil, err
	}
	out, err = out.Permute(0, 3, 1, 2)
	if err != nil {
		return nil, err
	}
	vt, err = vt.Reshape(b, h, w, a.allHeadDim)
	if err != nil {
		return nil, err
	}
	vt, err = vt.Permute(0, 3, 1, 2)
	if err != nil {
		return nil, err
	}
	pe, err := nn.Call[T](a.pe, vt)
	if err != nil {
		return nil, err
	}
	sum, err := out.Add(pe)
	if err != nil {
		return nil, err
	}
	return nn.Call[T](a.proj, sum)
}

// ABlock is the v12 area-attention block: attn and an MLP, both with
// residuals.
type ABlock[T gotorch.DType] struct {
	nn.Module[T]
	attn *AAttn[T]
	mlp  *nn.Sequential[T]
}

// NewABlock builds attn + mlp (hidden = 2·dim, the A2C2f mlp_ratio=2.0).
func NewABlock[T gotorch.DType](dim, numHeads, area int) (*ABlock[T], error) {
	attn, err := NewAAttn[T](dim, numHeads, area)
	if err != nil {
		return nil, err
	}
	f1, err := goyolo.NewConv[T](dim, 2*dim, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	f2, err := goyolo.NewConv[T](2*dim, dim, 1, 1, 0, false)
	if err != nil {
		return nil, err
	}
	mlp, err := nn.NewSequential[T](f1, f2)
	if err != nil {
		return nil, err
	}
	b := &ABlock[T]{attn: attn, mlp: mlp}
	if err := b.RegisterModule("attn", &attn.Module); err != nil {
		return nil, err
	}
	if err := b.RegisterModule("mlp", &mlp.Module); err != nil {
		return nil, err
	}
	return b, nil
}

// Mod exposes the embedded module base for registration.
func (b *ABlock[T]) Mod() *nn.Module[T] { return &b.Module }

// Forward applies attention and mlp, each with a residual.
func (b *ABlock[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	a, err := nn.Call[T](b.attn, x)
	if err != nil {
		return nil, err
	}
	x, err = x.Add(a)
	if err != nil {
		return nil, err
	}
	f, err := nn.Call[T](b.mlp, x)
	if err != nil {
		return nil, err
	}
	return x.Add(f)
}

// A2C2f is the v12 area-attention C2f: chain cv1 output through n stages
// (paired ABlocks when a2, C3k modules otherwise), fuse with cv2. The
// yolo12 checkpoints carry no gamma scaling.
type A2C2f[T gotorch.DType] struct {
	nn.Module[T]
	cv1, cv2 *goyolo.Conv[T]
	stages   []nn.Forwarder[T]
	m        *nn.Sequential[T]
}

// NewA2C2f builds the block (e=0.5 hidden; a2=true gives two ABlocks per
// stage with numHeads=c_/32, a2=false gives one C3k per stage).
func NewA2C2f[T gotorch.DType](c1, c2, n int, a2 bool, area int) (*A2C2f[T], error) {
	c := c2 / 2
	if a2 && c%32 != 0 {
		return nil, fmt.Errorf("goyolo/v12: a2c2f hidden %d not a multiple of 32", c)
	}
	cv1, err := goyolo.NewConv[T](c1, c, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	cv2, err := goyolo.NewConv[T]((1+n)*c, c2, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	f := &A2C2f[T]{cv1: cv1, cv2: cv2}
	stageSeqs := make([]nn.Forwarder[T], n)
	for i := range n {
		if a2 {
			pair := make([]nn.Forwarder[T], 2)
			for j := range pair {
				blk, err := NewABlock[T](c, c/32, area)
				if err != nil {
					return nil, err
				}
				pair[j] = blk
			}
			st, err := nn.NewSequential[T](pair...)
			if err != nil {
				return nil, err
			}
			f.stages = append(f.stages, st)
			stageSeqs[i] = st
		} else {
			c3k, err := goyolo.NewC3k[T](c, c, 2, true)
			if err != nil {
				return nil, err
			}
			f.stages = append(f.stages, c3k)
			stageSeqs[i] = c3k
		}
	}
	f.m, err = nn.NewSequential[T](stageSeqs...)
	if err != nil {
		return nil, err
	}
	if err := f.RegisterModule("cv1", &cv1.Module); err != nil {
		return nil, err
	}
	if err := f.RegisterModule("cv2", &cv2.Module); err != nil {
		return nil, err
	}
	if err := f.RegisterModule("m", &f.m.Module); err != nil {
		return nil, err
	}
	return f, nil
}

// Mod exposes the embedded module base for registration.
func (f *A2C2f[T]) Mod() *nn.Module[T] { return &f.Module }

// Forward chains cv1 output through the stages, fuses with cv2.
func (f *A2C2f[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	h, err := nn.Call[T](f.cv1, x)
	if err != nil {
		return nil, err
	}
	ys := []*gotorch.Tensor[T]{h}
	for _, st := range f.stages {
		h, err = nn.Call[T](st, h)
		if err != nil {
			return nil, err
		}
		ys = append(ys, h)
	}
	cat, err := ys[0].Cat(ys[1:], 1)
	if err != nil {
		return nil, err
	}
	return nn.Call[T](f.cv2, cat)
}

// New builds the architecture for size and class count (no weights).
func New[T gotorch.DType](size string, nc int) (*Model[T], error) {
	sc, ok := scales[size]
	if !ok {
		return nil, fmt.Errorf("goyolo/v12: unknown size %q", size)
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
	c3k2 := func(cout, n int, c3k bool, e float64, shortcut bool) func(int) (any, int, error) {
		return func(cin int) (any, int, error) {
			m, err := goyolo.NewC3k2[T](cin, cout, n, c3k, e, shortcut)
			return m, cout, err
		}
	}
	a2 := func(cout, n, area int) func(int) (any, int, error) {
		return func(cin int) (any, int, error) {
			m, err := NewA2C2f[T](cin, cout, n, true, area)
			return m, cout, err
		}
	}
	// a2=False A2C2f runs C3k stages on the unsplit cv1 output.
	headA2 := func(cout, n int) func(int) (any, int, error) {
		return func(cin int) (any, int, error) {
			m, err := NewA2C2f[T](cin, cout, n, false, 0)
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
		{[]int{-1}, conv(c(64), 3, 2)},                     // 0-P1/2
		{[]int{-1}, conv(c(128), 3, 2)},                    // 1-P2/4
		{[]int{-1}, c3k2(c(256), r(2), false, 0.25, true)}, // 2
		{[]int{-1}, conv(c(256), 3, 2)},                    // 3-P3/8
		{[]int{-1}, c3k2(c(512), r(2), false, 0.25, true)}, // 4
		{[]int{-1}, conv(c(512), 3, 2)},                    // 5-P4/16
		{[]int{-1}, a2(c(512), r(4), 4)},                   // 6 area-attention
		{[]int{-1}, conv(c(1024), 3, 2)},                   // 7-P5/32
		{[]int{-1}, a2(c(1024), r(4), 1)},                  // 8
		{[]int{-1}, up},                                    // 9
		{[]int{-1, 6}, cat},                                // 10 cat backbone P4
		{[]int{-1}, headA2(c(512), r(2))},                  // 11
		{[]int{-1}, up},                                    // 12
		{[]int{-1, 4}, cat},                                // 13 cat backbone P3
		{[]int{-1}, headA2(c(256), r(2))},                  // 14 (P3/8-small)
		{[]int{-1}, conv(c(256), 3, 2)},                    // 15
		{[]int{-1, 11}, cat},                               // 16 cat head P4
		{[]int{-1}, headA2(c(512), r(2))},                  // 17 (P4/16-medium)
		{[]int{-1}, conv(c(512), 3, 2)},                    // 18
		{[]int{-1, 8}, cat},                                // 19 cat head P5
		{[]int{-1}, c3k2(c(1024), r(2), true, 0.5, true)},  // 20 (P5/32-large)
	}

	var layers []goyolo.Layer[T]
	chs := make([]int, 0, len(specs)+1)
	ch := 3
	var ch14, ch17, ch20 int
	for i, sp := range specs {
		mod, out, err := sp.build(ch)
		if err != nil {
			return nil, fmt.Errorf("goyolo/v12: layer %d: %w", i, err)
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
		if f, ok := mod.(nn.Forwarder[T]); ok {
			l.Single = f
		} else {
			l.Multi = mod.(goyolo.ListForwarder[T])
		}
		layers = append(layers, l)
		switch i {
		case 14:
			ch14 = ch
		case 17:
			ch17 = ch
		case 20:
			ch20 = ch
		}
	}
	det, err := goyolo.NewDetect[T]([]int{ch14, ch17, ch20}, nc, []int{8, 16, 32}, true)
	if err != nil {
		return nil, err
	}
	layers = append(layers, goyolo.Layer[T]{From: []int{14, 17, 20}, Module: &det.Module, Multi: det})

	m := &Model[T]{}
	m.g = goyolo.NewGraph[T](layers)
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

// LoadWeights copies an exported safetensors state into the model by name.
func (m *Model[T]) LoadWeights(st map[string]any) error {
	return goyolo.LoadStateTensors[T](&m.Module, st)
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
