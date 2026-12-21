package goyolo

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
)

// Attention is the ultralytics multi-head attention over an (H,W) grid:
// fused qkv projection, per-head softmax attention, DW positional encoding.
// Parameter names (qkv/proj/pe) mirror the ultralytics C2PSA checkpoints.
type Attention[T gotorch.DType] struct {
	nn.Module[T]
	qkv, proj, pe *Conv[T]
	numHeads      int
	keyDim        int
	headDim       int
	scale         float64
}

// NewAttention builds the module (ultralytics defaults: attnRatio=0.5,
// numHeads=max(dim/64,1)).
func NewAttention[T gotorch.DType](dim, numHeads int, attnRatio float64) (*Attention[T], error) {
	headDim := dim / numHeads
	keyDim := int(float64(headDim) * attnRatio)
	qkv, err := NewConv[T](dim, dim+keyDim*numHeads*2, 1, 1, 0, false)
	if err != nil {
		return nil, err
	}
	proj, err := NewConv[T](dim, dim, 1, 1, 0, false)
	if err != nil {
		return nil, err
	}
	pe, err := NewDWConv[T](dim, dim, 3, 1, 1, false)
	if err != nil {
		return nil, err
	}
	a := &Attention[T]{qkv: qkv, proj: proj, pe: pe,
		numHeads: numHeads, keyDim: keyDim, headDim: headDim,
		scale: 1 / math.Pow(float64(keyDim), 0.5)}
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
func (a *Attention[T]) Mod() *nn.Module[T] { return &a.Module }

// Forward computes self-attention over the N=H·W spatial positions.
func (a *Attention[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	s := x.Shape() // [B, C, H, W]
	b, h, w := s[0], s[2], s[3]
	n := h * w
	perHead := a.keyDim*2 + a.headDim
	qkv, err := nn.Call[T](a.qkv, x)
	if err != nil {
		return nil, err
	}
	r, err := qkv.Reshape(b, a.numHeads, perHead, n)
	if err != nil {
		return nil, err
	}
	parts, err := r.SplitWithSizes([]int{a.keyDim, a.keyDim, a.headDim}, 2)
	if err != nil {
		return nil, err
	}
	q, err := parts[0].MulS(num[T](a.scale))
	if err != nil {
		return nil, err
	}
	qt, err := q.Transpose(2, 3) // [B, nh, N, kd]
	if err != nil {
		return nil, err
	}
	attn, err := qt.MatMul(parts[1]) // [B, nh, N, N]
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
	ctx, err := parts[2].MatMul(attnT) // [B, nh, hd, N]
	if err != nil {
		return nil, err
	}
	flat, err := ctx.Reshape(b, a.numHeads*a.headDim, h, w)
	if err != nil {
		return nil, err
	}
	vmap, err := parts[2].Reshape(b, a.numHeads*a.headDim, h, w)
	if err != nil {
		return nil, err
	}
	pe, err := nn.Call[T](a.pe, vmap)
	if err != nil {
		return nil, err
	}
	sum, err := flat.Add(pe)
	if err != nil {
		return nil, err
	}
	return nn.Call[T](a.proj, sum)
}

// PSABlock is the v11 Position-Sensitive Attention block: attention plus an
// MLP feed-forward, both with residuals.
type PSABlock[T gotorch.DType] struct {
	nn.Module[T]
	attn *Attention[T]
	ffn  *nn.Sequential[T]
}

// NewPSABlock builds attn + ffn (Conv dim→2·dim, Conv 2·dim→dim).
func NewPSABlock[T gotorch.DType](c int, attnRatio float64, numHeads int) (*PSABlock[T], error) {
	attn, err := NewAttention[T](c, numHeads, attnRatio)
	if err != nil {
		return nil, err
	}
	f1, err := NewConv[T](c, 2*c, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	f2, err := NewConv[T](2*c, c, 1, 1, 0, false)
	if err != nil {
		return nil, err
	}
	ffn, err := nn.NewSequential[T](f1, f2)
	if err != nil {
		return nil, err
	}
	p := &PSABlock[T]{attn: attn, ffn: ffn}
	if err := p.RegisterModule("attn", &attn.Module); err != nil {
		return nil, err
	}
	if err := p.RegisterModule("ffn", &ffn.Module); err != nil {
		return nil, err
	}
	return p, nil
}

// Mod exposes the embedded module base for registration.
func (p *PSABlock[T]) Mod() *nn.Module[T] { return &p.Module }

// Forward applies attention and ffn, each with a residual.
func (p *PSABlock[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	a, err := nn.Call[T](p.attn, x)
	if err != nil {
		return nil, err
	}
	x, err = x.Add(a)
	if err != nil {
		return nil, err
	}
	f, err := nn.Call[T](p.ffn, x)
	if err != nil {
		return nil, err
	}
	return x.Add(f)
}

// C2PSA is the v11 CSP-PSA block: split cv1 output, PSA blocks on one half,
// fuse with cv2. Parameter names mirror the ultralytics checkpoints.
type C2PSA[T gotorch.DType] struct {
	nn.Module[T]
	cv1, cv2 *Conv[T]
	blocks   []*PSABlock[T]
	seq      *nn.Sequential[T]
}

// NewC2PSA builds the block (e=0.5, one PSABlock per repeat).
func NewC2PSA[T gotorch.DType](c1, c2, n int) (*C2PSA[T], error) {
	if c1 != c2 {
		return nil, fmt.Errorf("goyolo: c2psa requires c1==c2, got %d/%d", c1, c2)
	}
	hidden := c2 / 2
	cv1, err := NewConv[T](c1, 2*hidden, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	cv2, err := NewConv[T](2*hidden, c2, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	p := &C2PSA[T]{cv1: cv1, cv2: cv2}
	stages := make([]nn.Forwarder[T], n)
	for i := range n {
		heads := max(hidden/64, 1)
		blk, err := NewPSABlock[T](hidden, 0.5, heads)
		if err != nil {
			return nil, err
		}
		p.blocks = append(p.blocks, blk)
		stages[i] = blk
	}
	p.seq, err = nn.NewSequential[T](stages...)
	if err != nil {
		return nil, err
	}
	if err := p.RegisterModule("cv1", &cv1.Module); err != nil {
		return nil, err
	}
	if err := p.RegisterModule("cv2", &cv2.Module); err != nil {
		return nil, err
	}
	if err := p.RegisterModule("m", &p.seq.Module); err != nil {
		return nil, err
	}
	return p, nil
}

// Mod exposes the embedded module base for registration.
func (p *C2PSA[T]) Mod() *nn.Module[T] { return &p.Module }

// Forward splits cv1 output, runs PSA on the second half, fuses.
func (p *C2PSA[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	halves, err := nn.Call[T](p.cv1, x)
	if err != nil {
		return nil, err
	}
	parts, err := halves.Chunk(2, 1)
	if err != nil {
		return nil, err
	}
	b := parts[1]
	for _, blk := range p.blocks {
		b, err = blk.Forward(b)
		if err != nil {
			return nil, err
		}
	}
	cat, err := parts[0].Cat([]*gotorch.Tensor[T]{b}, 1)
	if err != nil {
		return nil, err
	}
	return nn.Call[T](p.cv2, cat)
}

// AttnMod exposes the attention block for flat (non-list) registration,
// e.g. v10's PSA stage.
func (p *PSABlock[T]) AttnMod() *nn.Module[T] { return &p.attn.Module }

// FfnMod exposes the ffn block for flat (non-list) registration.
func (p *PSABlock[T]) FfnMod() *nn.Module[T] { return &p.ffn.Module }
