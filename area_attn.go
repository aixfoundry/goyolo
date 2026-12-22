package goyolo

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
)

// AAttn is the ultralytics area-attention: fused qkv, per-head softmax over
// the (optionally area-partitioned) token sequence, DW positional encoding.
// Parameter names (qkv/proj/pe) mirror the yolo12 checkpoints.
type AAttn[T gotorch.DType] struct {
	nn.Module[T]
	qkv, proj, pe     *Conv[T]
	numHeads, headDim int
	allHeadDim, area  int
}

// NewAAttn builds the module (numHeads = dim//32; area = number of token
// groups attention runs over).
func NewAAttn[T gotorch.DType](dim, numHeads, area int) (*AAttn[T], error) {
	qkv, err := NewConv[T](dim, dim*3, 1, 1, 0, false)
	if err != nil {
		return nil, err
	}
	proj, err := NewConv[T](dim, dim, 1, 1, 0, false)
	if err != nil {
		return nil, err
	}
	pe, err := NewDWConvBias[T](dim, dim, 7, 1, 3, false)
	if err != nil {
		return nil, err
	}
	a := &AAttn[T]{qkv: qkv, proj: proj, pe: pe,
		numHeads: numHeads, headDim: dim / numHeads,
		allHeadDim: dim, area: area}
	for _, m := range []struct {
		key string
		mod *Conv[T]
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
	qkv, err := nn.Call(a.qkv, x)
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
	q, err := parts[0].MulS(num[T](1 / math.Pow(float64(a.headDim), 0.5)))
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
	pe, err := nn.Call(a.pe, vt)
	if err != nil {
		return nil, err
	}
	sum, err := out.Add(pe)
	if err != nil {
		return nil, err
	}
	return nn.Call(a.proj, sum)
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
	f1, err := NewConv[T](dim, 2*dim, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	f2, err := NewConv[T](2*dim, dim, 1, 1, 0, false)
	if err != nil {
		return nil, err
	}
	mlp, err := nn.NewSequential(f1, f2)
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
	a, err := nn.Call(b.attn, x)
	if err != nil {
		return nil, err
	}
	x, err = x.Add(a)
	if err != nil {
		return nil, err
	}
	f, err := nn.Call(b.mlp, x)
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
	cv1, cv2 *Conv[T]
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
	cv1, err := NewConv[T](c1, c, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	cv2, err := NewConv[T]((1+n)*c, c2, 1, 1, 0, true)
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
			st, err := nn.NewSequential(pair...)
			if err != nil {
				return nil, err
			}
			f.stages = append(f.stages, st)
			stageSeqs[i] = st
		} else {
			c3k, err := NewC3k[T](c, c, 2, true)
			if err != nil {
				return nil, err
			}
			f.stages = append(f.stages, c3k)
			stageSeqs[i] = c3k
		}
	}
	f.m, err = nn.NewSequential(stageSeqs...)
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
	h, err := nn.Call(f.cv1, x)
	if err != nil {
		return nil, err
	}
	ys := []*gotorch.Tensor[T]{h}
	for _, st := range f.stages {
		h, err = nn.Call(st, h)
		if err != nil {
			return nil, err
		}
		ys = append(ys, h)
	}
	cat, err := ys[0].Cat(ys[1:], 1)
	if err != nil {
		return nil, err
	}
	return nn.Call(f.cv2, cat)
}

// AAttn13 is the iMoonLab yolov13 AAttn variant: separate qk and v
// projections, the DW positional encoding applied to v, and kernel 5
// (the yolo12 checkpoint has a fused qkv and kernel 7). Parameter names
// (qk/v/proj/pe) mirror the yolov13 checkpoints.
type AAttn13[T gotorch.DType] struct {
	nn.Module[T]
	qk, v, proj, pe   *Conv[T]
	numHeads, headDim int
	allHeadDim, area  int
}

// NewAAttn13 builds the split-projection area attention.
func NewAAttn13[T gotorch.DType](dim, numHeads, area int) (*AAttn13[T], error) {
	qk, err := NewConv[T](dim, dim*2, 1, 1, 0, false)
	if err != nil {
		return nil, err
	}
	v, err := NewConv[T](dim, dim, 1, 1, 0, false)
	if err != nil {
		return nil, err
	}
	proj, err := NewConv[T](dim, dim, 1, 1, 0, false)
	if err != nil {
		return nil, err
	}
	pe, err := NewDWConv[T](dim, dim, 5, 1, 2, false)
	if err != nil {
		return nil, err
	}
	a := &AAttn13[T]{qk: qk, v: v, proj: proj, pe: pe,
		numHeads: numHeads, headDim: dim / numHeads,
		allHeadDim: dim, area: area}
	for _, r := range []struct {
		key string
		mod *Conv[T]
	}{{"qk", qk}, {"v", v}, {"proj", proj}, {"pe", pe}} {
		if err := a.RegisterModule(r.key, &r.mod.Module); err != nil {
			return nil, err
		}
	}
	return a, nil
}

// Mod exposes the embedded module base for registration.
func (a *AAttn13[T]) Mod() *nn.Module[T] { return &a.Module }

// Forward computes area-attention over the H·W token grid.
func (a *AAttn13[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	s := x.Shape() // [B, C, H, W]
	b, c, h, w := s[0], s[1], s[2], s[3]
	n := h * w
	qkf, err := nn.Call(a.qk, x)
	if err != nil {
		return nil, err
	}
	qkf, err = qkf.Reshape(b, c*2, n)
	if err != nil {
		return nil, err
	}
	qkf, err = qkf.Transpose(1, 2) // [B, N, 2C]
	if err != nil {
		return nil, err
	}
	vf, err := nn.Call(a.v, x) // [B, C, H, W]
	if err != nil {
		return nil, err
	}
	pp, err := nn.Call(a.pe, vf)
	if err != nil {
		return nil, err
	}
	vf, err = vf.Reshape(b, c, n)
	if err != nil {
		return nil, err
	}
	vf, err = vf.Transpose(1, 2) // [B, N, C]
	if err != nil {
		return nil, err
	}
	if a.area > 1 {
		if qkf, err = qkf.Reshape(b*a.area, n/a.area, c*2); err != nil {
			return nil, err
		}
		if vf, err = vf.Reshape(b*a.area, n/a.area, c); err != nil {
			return nil, err
		}
		b, n = b*a.area, n/a.area
	}
	parts, err := qkf.SplitWithSizes([]int{c, c}, 2)
	if err != nil {
		return nil, err
	}
	q, err := parts[0].Transpose(1, 2) // [B, C, N]
	if err != nil {
		return nil, err
	}
	if q, err = q.Reshape(b, a.numHeads, a.headDim, n); err != nil {
		return nil, err
	}
	k, err := parts[1].Transpose(1, 2)
	if err != nil {
		return nil, err
	}
	if k, err = k.Reshape(b, a.numHeads, a.headDim, n); err != nil {
		return nil, err
	}
	if vf, err = vf.Transpose(1, 2); err != nil { // [B, C, N]
		return nil, err
	}
	if vf, err = vf.Reshape(b, a.numHeads, a.headDim, n); err != nil {
		return nil, err
	}
	qt, err := q.Transpose(2, 3) // [B, heads, N, hd]
	if err != nil {
		return nil, err
	}
	attn, err := qt.MatMul(k) // [B, heads, N, N]
	if err != nil {
		return nil, err
	}
	if attn, err = attn.MulS(num[T](1 / math.Pow(float64(a.headDim), 0.5))); err != nil {
		return nil, err
	}
	if attn, err = attn.Softmax(3); err != nil {
		return nil, err
	}
	attnT, err := attn.Transpose(2, 3)
	if err != nil {
		return nil, err
	}
	out, err := vf.MatMul(attnT) // [B, heads, hd, N]
	if err != nil {
		return nil, err
	}
	if out, err = out.Permute(0, 3, 1, 2); err != nil { // [B, N, hd]
		return nil, err
	}
	if a.area > 1 {
		if out, err = out.Reshape(b/a.area, n*a.area, a.allHeadDim); err != nil {
			return nil, err
		}
		b, n = b/a.area, n*a.area
	}
	if out, err = out.Reshape(b, h, w, a.allHeadDim); err != nil {
		return nil, err
	}
	if out, err = out.Permute(0, 3, 1, 2); err != nil { // [B, C, H, W]
		return nil, err
	}
	sum, err := out.Add(pp)
	if err != nil {
		return nil, err
	}
	return nn.Call(a.proj, sum)
}

// ABlock13 is the yolov13 area-attention block (split AAttn13 + MLP).
type ABlock13[T gotorch.DType] struct {
	nn.Module[T]
	attn *AAttn13[T]
	mlp  *nn.Sequential[T]
}

// NewABlock13 builds attn + mlp (hidden = 2·dim, mlp_ratio 2.0).
func NewABlock13[T gotorch.DType](dim, numHeads, area int) (*ABlock13[T], error) {
	attn, err := NewAAttn13[T](dim, numHeads, area)
	if err != nil {
		return nil, err
	}
	f1, err := NewConv[T](dim, 2*dim, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	f2, err := NewConv[T](2*dim, dim, 1, 1, 0, false)
	if err != nil {
		return nil, err
	}
	mlp, err := nn.NewSequential(f1, f2)
	if err != nil {
		return nil, err
	}
	b := &ABlock13[T]{attn: attn, mlp: mlp}
	if err := b.RegisterModule("attn", &attn.Module); err != nil {
		return nil, err
	}
	if err := b.RegisterModule("mlp", &mlp.Module); err != nil {
		return nil, err
	}
	return b, nil
}

// Mod exposes the embedded module base for registration.
func (b *ABlock13[T]) Mod() *nn.Module[T] { return &b.Module }

// Forward applies attention and mlp, each with a residual.
func (b *ABlock13[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	a, err := nn.Call(b.attn, x)
	if err != nil {
		return nil, err
	}
	if x, err = x.Add(a); err != nil {
		return nil, err
	}
	f, err := nn.Call(b.mlp, x)
	if err != nil {
		return nil, err
	}
	return x.Add(f)
}

// NewA2C2f13 builds the yolov13 R-ELAN A2C2f (split area attention,
// n paired ABlock13 stages; the v13 yaml always uses a2=true).
func NewA2C2f13[T gotorch.DType](c1, c2, n, area int) (*A2C2f[T], error) {
	c := c2 / 2
	if c%32 != 0 {
		return nil, fmt.Errorf("goyolo: a2c2f13 hidden %d not a multiple of 32", c)
	}
	cv1, err := NewConv[T](c1, c, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	cv2, err := NewConv[T]((1+n)*c, c2, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	f := &A2C2f[T]{cv1: cv1, cv2: cv2}
	stageSeqs := make([]nn.Forwarder[T], n)
	for i := range n {
		pair := make([]nn.Forwarder[T], 2)
		for j := range pair {
			blk, err := NewABlock13[T](c, c/32, area)
			if err != nil {
				return nil, err
			}
			pair[j] = blk
		}
		st, err := nn.NewSequential(pair...)
		if err != nil {
			return nil, err
		}
		f.stages = append(f.stages, st)
		stageSeqs[i] = st
	}
	if f.m, err = nn.NewSequential(stageSeqs...); err != nil {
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
