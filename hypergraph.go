package goyolo

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
)

// AdaHGComputation is the v13 adaptive hypergraph computation: it flattens
// the [B,C,H,W] map into tokens and runs a two-stage hypergraph message
// pass (vertices→adaptive hyperedges→vertices) with a residual. The iMoonLab
// checkpoint nests it as m.hgnn.edge_generator / edge_proj / node_proj.
type AdaHGComputation[T gotorch.DType] struct {
	nn.Module[T]
	hgnn *AdaHGConv[T]
}

// NewAdaHGComputation builds the wrapper (dropout is inference-inert).
func NewAdaHGComputation[T gotorch.DType](embedDim, numHyperedges, numHeads int) (*AdaHGComputation[T], error) {
	hg, err := newAdaHGConv[T](embedDim, numHyperedges, numHeads)
	if err != nil {
		return nil, err
	}
	m := &AdaHGComputation[T]{hgnn: hg}
	if err := m.RegisterModule("hgnn", &hg.Module); err != nil {
		return nil, err
	}
	return m, nil
}

// Mod exposes the embedded module base for registration.
func (m *AdaHGComputation[T]) Mod() *nn.Module[T] { return &m.Module }

// Forward flattens to tokens, applies the hypergraph conv, restores shape.
func (m *AdaHGComputation[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	s := x.Shape()
	b, c, h, w := s[0], s[1], s[2], s[3]
	tok, err := x.Reshape(b, c, h*w)
	if err != nil {
		return nil, err
	}
	if tok, err = tok.Transpose(1, 2); err != nil {
		return nil, err
	}
	if tok, err = nn.Call(m.hgnn, tok); err != nil {
		return nil, err
	}
	if tok, err = tok.Transpose(1, 2); err != nil {
		return nil, err
	}
	return tok.Reshape(b, c, h, w)
}

// AdaHGConv is the two-stage message pass over the adaptive participation
// matrix A [B,N,E]: He = edgeProj(Aᵀ·X), X' = nodeProj(A·He) + X.
type AdaHGConv[T gotorch.DType] struct {
	nn.Module[T]
	gen                *AdaHyperedgeGen[T]
	edgeProj, nodeProj *nn.Sequential[T]
}

func newAdaHGConv[T gotorch.DType](embedDim, numHyperedges, numHeads int) (*AdaHGConv[T], error) {
	gen, err := newAdaHyperedgeGen[T](embedDim, numHyperedges, numHeads)
	if err != nil {
		return nil, err
	}
	mk := func() (*nn.Sequential[T], error) {
		l, err := nn.NewLinear[T](embedDim, embedDim, true)
		if err != nil {
			return nil, err
		}
		return nn.NewSequential(l, nn.NewGELU[T]())
	}
	edgeProj, err := mk()
	if err != nil {
		return nil, err
	}
	nodeProj, err := mk()
	if err != nil {
		return nil, err
	}
	m := &AdaHGConv[T]{gen: gen, edgeProj: edgeProj, nodeProj: nodeProj}
	for _, r := range []struct {
		key string
		mod *nn.Module[T]
	}{{"edge_generator", &gen.Module}, {"edge_proj", &edgeProj.Module}, {"node_proj", &nodeProj.Module}} {
		if err := m.RegisterModule(r.key, r.mod); err != nil {
			return nil, err
		}
	}
	return m, nil
}

// Forward runs the participation-matrix generation and both projections.
func (m *AdaHGConv[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	a, err := m.gen.Forward(x) // [B,N,E], softmax over N
	if err != nil {
		return nil, err
	}
	at, err := a.Transpose(1, 2) // [B,E,N]
	if err != nil {
		return nil, err
	}
	he, err := at.MatMul(x) // [B,E,D]
	if err != nil {
		return nil, err
	}
	if he, err = nn.Call(m.edgeProj, he); err != nil {
		return nil, err
	}
	xn, err := a.MatMul(he) // [B,N,D]
	if err != nil {
		return nil, err
	}
	if xn, err = nn.Call(m.nodeProj, xn); err != nil {
		return nil, err
	}
	return xn.Add(x)
}

// AdaHyperedgeGen generates the adaptive vertex→hyperedge participation
// matrix: context-conditioned prototype offsets, multi-head similarity to
// the prototypes, head mean, softmax over vertices. The checkpoint carries
// prototype_base as a raw parameter plus two Linear projections.
type AdaHyperedgeGen[T gotorch.DType] struct {
	nn.Module[T]
	prototypeBase *gotorch.Tensor[T]
	contextNet    *nn.Linear[T]
	preHeadProj   *nn.Linear[T]
	numHyperedges int
	numHeads      int
	headDim       int
	scaling       float64
}

func newAdaHyperedgeGen[T gotorch.DType](nodeDim, numHyperedges, numHeads int) (*AdaHyperedgeGen[T], error) {
	if nodeDim%numHeads != 0 {
		return nil, fmt.Errorf("goyolo: hyperedge nodeDim %d not divisible by heads %d", nodeDim, numHeads)
	}
	pb, err := gotorch.New(make([]T, numHyperedges*nodeDim), numHyperedges, nodeDim)
	if err != nil {
		return nil, fmt.Errorf("goyolo: prototype_base: %w", err)
	}
	if err := pb.SetRequiresGrad(true); err != nil {
		return nil, err
	}
	cn, err := nn.NewLinear[T](2*nodeDim, numHyperedges*nodeDim, true)
	if err != nil {
		return nil, err
	}
	pp, err := nn.NewLinear[T](nodeDim, nodeDim, true)
	if err != nil {
		return nil, err
	}
	g := &AdaHyperedgeGen[T]{prototypeBase: pb, contextNet: cn, preHeadProj: pp,
		numHyperedges: numHyperedges, numHeads: numHeads,
		headDim: nodeDim / numHeads, scaling: math.Sqrt(float64(nodeDim / numHeads))}
	if err := g.RegisterParameter("prototype_base", pb); err != nil {
		return nil, err
	}
	if err := g.RegisterModule("context_net", &cn.Module); err != nil {
		return nil, err
	}
	if err := g.RegisterModule("pre_head_proj", &pp.Module); err != nil {
		return nil, err
	}
	return g, nil
}

// Mod exposes the embedded module base for registration.
func (g *AdaHyperedgeGen[T]) Mod() *nn.Module[T] { return &g.Module }

// Forward computes A = softmax_N(mean_heads(Xh·Phᵀ/√d)) from "both" context.
func (g *AdaHyperedgeGen[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	s := x.Shape() // [B,N,D]
	b, n, d := s[0], s[1], s[2]
	// context "both": concat mean and max over the token dim.
	avg, err := x.Mean(1) // [B,D]
	if err != nil {
		return nil, err
	}
	mx, err := x.Amax([]int{1}, false) // [B,D]
	if err != nil {
		return nil, err
	}
	ctx, err := avg.Cat([]*gotorch.Tensor[T]{mx}, 1) // [B,2D]
	if err != nil {
		return nil, err
	}
	off, err := nn.Call(g.contextNet, ctx) // [B,E*D]
	if err != nil {
		return nil, err
	}
	if off, err = off.Reshape(b, g.numHyperedges, d); err != nil {
		return nil, err
	}
	protos, err := g.prototypeBase.Reshape(1, g.numHyperedges, d)
	if err != nil {
		return nil, err
	}
	if protos, err = protos.Add(off); err != nil { // broadcast [1,E,D]+[B,E,D]
		return nil, err
	}
	xp, err := nn.Call(g.preHeadProj, x) // [B,N,D]
	if err != nil {
		return nil, err
	}
	xh, err := xp.Reshape(b, n, g.numHeads, g.headDim)
	if err != nil {
		return nil, err
	}
	if xh, err = xh.Transpose(1, 2); err != nil { // [B,h,N,hd]
		return nil, err
	}
	ph, err := protos.Reshape(b, g.numHyperedges, g.numHeads, g.headDim)
	if err != nil {
		return nil, err
	}
	if ph, err = ph.Transpose(1, 2); err != nil { // [B,h,E,hd]
		return nil, err
	}
	if ph, err = ph.Transpose(2, 3); err != nil { // [B,h,hd,E]
		return nil, err
	}
	logits, err := xh.MatMul(ph) // [B,h,N,E]
	if err != nil {
		return nil, err
	}
	if logits, err = logits.DivS(num[T](g.scaling)); err != nil {
		return nil, err
	}
	if logits, err = logits.Mean(1); err != nil { // [B,N,E]
		return nil, err
	}
	return logits.Softmax(1) // torch: F.softmax(dim=1) over N
}

// C3AH is the CSP block around the hypergraph computation: one split half
// goes through AdaHGComputation, the other is a shortcut; concat + 1×1.
type C3AH[T gotorch.DType] struct {
	nn.Module[T]
	cv1, cv2, cv3 *Conv[T]
	hg            *AdaHGComputation[T]
}

// NewC3AH builds the block (e=1, numHeads = c/16 at every v13 call site).
func NewC3AH[T gotorch.DType](c1, c2, numHyperedges int) (*C3AH[T], error) {
	c := c2 // e=1.0
	if c%16 != 0 {
		return nil, fmt.Errorf("goyolo: c3ah dim %d not a multiple of 16", c)
	}
	cv1, err := NewConv[T](c1, c, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	cv2, err := NewConv[T](c1, c, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	cv3, err := NewConv[T](2*c, c2, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	hg, err := NewAdaHGComputation[T](c, numHyperedges, c/16)
	if err != nil {
		return nil, err
	}
	m := &C3AH[T]{cv1: cv1, cv2: cv2, cv3: cv3, hg: hg}
	for _, r := range []struct {
		key string
		mod *nn.Module[T]
	}{{"cv1", &cv1.Module}, {"cv2", &cv2.Module}, {"cv3", &cv3.Module}, {"m", &hg.Module}} {
		if err := m.RegisterModule(r.key, r.mod); err != nil {
			return nil, err
		}
	}
	return m, nil
}

// Mod exposes the embedded module base for registration.
func (m *C3AH[T]) Mod() *nn.Module[T] { return &m.Module }

// Forward runs cv3(cat(hg(cv1(x)), cv2(x))).
func (m *C3AH[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	y1, err := nn.Call(m.cv1, x)
	if err != nil {
		return nil, err
	}
	if y1, err = nn.Call(m.hg, y1); err != nil {
		return nil, err
	}
	y2, err := nn.Call(m.cv2, x)
	if err != nil {
		return nil, err
	}
	cat, err := y1.Cat([]*gotorch.Tensor[T]{y2}, 1)
	if err != nil {
		return nil, err
	}
	return nn.Call(m.cv3, cat)
}

// FuseModule aligns the three backbone stages to the middle resolution
// (avgpool down, nearest ×2 up), concatenates and fuses with a 1×1 Conv.
type FuseModule[T gotorch.DType] struct {
	nn.Module[T]
	pool    *nn.AvgPool2d[T]
	up      *nn.Upsample[T]
	convOut *Conv[T]
}

// NewFuseModule builds the module; channelAdjust mirrors the checkpoint's
// 4·c_in fused projection (the upsampled P5 keeps its doubled width).
func NewFuseModule[T gotorch.DType](cIn int, channelAdjust bool) (*FuseModule[T], error) {
	pool, err := nn.NewAvgPool2d[T]([2]int{2, 2}, [2]int{2, 2}, 0, true)
	if err != nil {
		return nil, err
	}
	up, err := nn.NewUpsample[T]("nearest", 0, 2, false)
	if err != nil {
		return nil, err
	}
	cin := 3 * cIn
	if channelAdjust {
		cin = 4 * cIn
	}
	out, err := NewConv[T](cin, cIn, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	m := &FuseModule[T]{pool: pool, up: up, convOut: out}
	if err := m.RegisterModule("downsample", &pool.Module); err != nil {
		return nil, err
	}
	if err := m.RegisterModule("upsample", &up.Module); err != nil {
		return nil, err
	}
	if err := m.RegisterModule("conv_out", &out.Module); err != nil {
		return nil, err
	}
	return m, nil
}

// Mod exposes the embedded module base for registration.
func (m *FuseModule[T]) Mod() *nn.Module[T] { return &m.Module }

// ForwardList fuses [P3, P4, P5] into one P4-resolution map.
func (m *FuseModule[T]) ForwardList(xs []*gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if len(xs) != 3 {
		return nil, fmt.Errorf("goyolo: fuse wants 3 inputs, got %d", len(xs))
	}
	x1, err := m.pool.Forward(xs[0])
	if err != nil {
		return nil, err
	}
	x3, err := nn.Call(m.up, xs[2])
	if err != nil {
		return nil, err
	}
	cat, err := x1.Cat([]*gotorch.Tensor[T]{xs[1], x3}, 1)
	if err != nil {
		return nil, err
	}
	return nn.Call(m.convOut, cat)
}

// HyperACE is the v13 core block: multi-scale fusion, a C2f-style split
// graph over DSC3k items, and two parallel C3AH high-order branches that
// replace the middle split half.
type HyperACE[T gotorch.DType] struct {
	nn.Module[T]
	fuse             *FuseModule[T]
	cv1, cv2         *Conv[T]
	items            []*DSC3k[T]
	seq              *nn.Sequential[T]
	branch1, branch2 *C3AH[T]
}

// NewHyperACE builds the block (dsc3k/shortcut/e1/e2/context per yaml;
// the n-scale checkpoint carries numHyperedges=4).
func NewHyperACE[T gotorch.DType](c1, c2, n, numHyperedges int, dsc3k, shortcut bool, e1, e2 float64, channelAdjust bool) (*HyperACE[T], error) {
	c := int(float64(c2) * e1)
	fuse, err := NewFuseModule[T](c1, channelAdjust)
	if err != nil {
		return nil, err
	}
	cv1, err := NewConv[T](c1, 3*c, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	cv2, err := NewConv[T]((4+n)*c, c2, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	h := &HyperACE[T]{fuse: fuse, cv1: cv1, cv2: cv2}
	stages := make([]nn.Forwarder[T], n)
	for i := range n {
		it, err := NewDSC3k[T](c, c, 2, shortcut, 0.5, 3, 7, 1)
		if err != nil {
			return nil, err
		}
		h.items = append(h.items, it)
		stages[i] = it
	}
	if h.seq, err = nn.NewSequential(stages...); err != nil {
		return nil, err
	}
	if h.branch1, err = NewC3AH[T](c, c, numHyperedges); err != nil {
		return nil, err
	}
	if h.branch2, err = NewC3AH[T](c, c, numHyperedges); err != nil {
		return nil, err
	}
	for _, r := range []struct {
		key string
		mod *nn.Module[T]
	}{{"fuse", &fuse.Module}, {"cv1", &cv1.Module}, {"cv2", &cv2.Module},
		{"m", &h.seq.Module}, {"branch1", &h.branch1.Module}, {"branch2", &h.branch2.Module}} {
		if err := h.RegisterModule(r.key, r.mod); err != nil {
			return nil, err
		}
	}
	return h, nil
}

// Mod exposes the embedded module base for registration.
func (h *HyperACE[T]) Mod() *nn.Module[T] { return &h.Module }

// ForwardList fuses the three scales, then runs the split graph with the
// two hypergraph branches replacing the middle half.
func (h *HyperACE[T]) ForwardList(xs []*gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	x, err := h.fuse.ForwardList(xs)
	if err != nil {
		return nil, err
	}
	parts, err := nn.Call(h.cv1, x)
	if err != nil {
		return nil, err
	}
	ys, err := parts.Chunk(3, 1)
	if err != nil {
		return nil, err
	}
	out1, err := nn.Call(h.branch1, ys[1])
	if err != nil {
		return nil, err
	}
	out2, err := nn.Call(h.branch2, ys[1])
	if err != nil {
		return nil, err
	}
	for _, it := range h.items {
		y, err := it.Forward(ys[len(ys)-1])
		if err != nil {
			return nil, err
		}
		ys = append(ys, y)
	}
	ys[1] = out1
	ys = append(ys, out2)
	cat, err := ys[0].Cat(ys[1:], 1)
	if err != nil {
		return nil, err
	}
	return nn.Call(h.cv2, cat)
}
