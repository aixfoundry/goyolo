package goyolo

import (
	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
)

// Bottleneck is the ultralytics Bottleneck: two Convs with an optional
// residual when shapes match and shortcut is requested. k1/k2 are the two
// conv kernels (v8 uses 3,3; v5u's C3 uses 1,3).
type Bottleneck[T gotorch.DType] struct {
	nn.Module[T]
	cv1, cv2 *Conv[T]
	add      bool
}

// NewBottleneck builds cv1→cv2 (both s1 SiLU, e=1.0 like the v8/v5 calls).
func NewBottleneck[T gotorch.DType](c1, c2, k1, k2 int, shortcut bool) (*Bottleneck[T], error) {
	return NewBottleneckE[T](c1, c2, k1, k2, 1.0, shortcut)
}

// NewBottleneckE builds the bottleneck with a custom width ratio (v11's C3k2
// uses the Bottleneck default e=0.5; v8's C2f passes e=1.0).
func NewBottleneckE[T gotorch.DType](c1, c2, k1, k2 int, e float64, shortcut bool) (*Bottleneck[T], error) {
	hidden := int(float64(c2) * e)
	cv1, err := NewConv[T](c1, hidden, k1, 1, k1/2, true)
	if err != nil {
		return nil, err
	}
	cv2, err := NewConv[T](hidden, c2, k2, 1, k2/2, true)
	if err != nil {
		return nil, err
	}
	b := &Bottleneck[T]{cv1: cv1, cv2: cv2, add: shortcut && c1 == c2}
	if err := b.RegisterModule("cv1", &cv1.Module); err != nil {
		return nil, err
	}
	if err := b.RegisterModule("cv2", &cv2.Module); err != nil {
		return nil, err
	}
	return b, nil
}

// Mod exposes the embedded module base for registration.
func (b *Bottleneck[T]) Mod() *nn.Module[T] { return &b.Module }

// Forward runs cv2(cv1(x)) plus the residual when add.
func (b *Bottleneck[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	y, err := nn.Call(b.cv1, x)
	if err != nil {
		return nil, err
	}
	y, err = nn.Call(b.cv2, y)
	if err != nil {
		return nil, err
	}
	if !b.add {
		return y, nil
	}
	return x.Add(y)
}

// C3k2 is the ultralytics CSP block family (v8's C2f and v11's C3k2 are the
// same graph; only the inner blocks and width ratio differ): split cv1
// output, thread through n inner blocks, concat everything, project with
// cv2. Inner blocks are Bottlenecks (c3k=false, v8/v5) or C3k composites
// (c3k=true, v11 wide rows).
type C3k2[T gotorch.DType] struct {
	nn.Module[T]
	cv1, cv2 *Conv[T]
	items    []nn.Forwarder[T]
	seq      *nn.Sequential[T]
}

// NewC2f builds the v8 C2f (plain full-width bottlenecks e=1.0).
func NewC2f[T gotorch.DType](c1, c2, n int, shortcut bool) (*C3k2[T], error) {
	return newC3k2[T](c1, c2, n, false, 0.5, 1.0, shortcut, false)
}

// NewC3k2 builds the v11 block; the plain-bottleneck path uses the
// Bottleneck default e=0.5 (n-size checkpoints), c3k rows embed C3k items.
func NewC3k2[T gotorch.DType](c1, c2, n int, c3k bool, e float64, shortcut bool) (*C3k2[T], error) {
	return newC3k2[T](c1, c2, n, c3k, e, 0.5, shortcut, false)
}

// NewC3k2Attn builds the v26 P5 block: inner items are a Bottleneck (full
// width e=1.0) chained with a PSABlock (attn_ratio 0.5) inside one
// Sequential, matching the checkpoint's m.N.0 / m.N.1 parameter names.
func NewC3k2Attn[T gotorch.DType](c1, c2, n int, c3k bool, e float64, shortcut bool) (*C3k2[T], error) {
	return newC3k2[T](c1, c2, n, c3k, e, 0.5, shortcut, true)
}

func newC3k2[T gotorch.DType](c1, c2, n int, c3k bool, e, be float64, shortcut, attn bool) (*C3k2[T], error) {
	return newC3k2G[T](c1, c2, n, e, func(hidden int) (nn.Forwarder[T], error) {
		switch {
		case attn:
			// ultralytics Bottleneck defaults to e=0.5 here (hidden = c/2).
			bn, err := NewBottleneckE[T](hidden, hidden, 3, 3, 0.5, shortcut)
			if err != nil {
				return nil, err
			}
			blk, err := NewPSABlock[T](hidden, 0.5, max(hidden/64, 1))
			if err != nil {
				return nil, err
			}
			return nn.NewSequential(bn, blk)
		case c3k:
			return NewC3k[T](hidden, hidden, 2, shortcut)
		default:
			return NewBottleneckE[T](hidden, hidden, 3, 3, be, shortcut)
		}
	})
}

// newC3k2G builds the C2f graph (split cv1, n caller-made inner blocks,
// full concat, cv2) shared by C3k2/C2f and the v13 DSC3k2.
func newC3k2G[T gotorch.DType](c1, c2, n int, e float64, mk func(hidden int) (nn.Forwarder[T], error)) (*C3k2[T], error) {
	hidden := int(float64(c2) * e)
	cv1, err := NewConv[T](c1, 2*hidden, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	cv2, err := NewConv[T]((2+n)*hidden, c2, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	b := &C3k2[T]{cv1: cv1, cv2: cv2}
	stages := make([]nn.Forwarder[T], n)
	for i := range n {
		item, err := mk(hidden)
		if err != nil {
			return nil, err
		}
		b.items = append(b.items, item)
		stages[i] = item
	}
	b.seq, err = nn.NewSequential(stages...)
	if err != nil {
		return nil, err
	}
	if err := b.RegisterModule("cv1", &cv1.Module); err != nil {
		return nil, err
	}
	if err := b.RegisterModule("cv2", &cv2.Module); err != nil {
		return nil, err
	}
	if err := b.RegisterModule("m", &b.seq.Module); err != nil {
		return nil, err
	}
	return b, nil
}

// Mod exposes the embedded module base for registration.
func (b *C3k2[T]) Mod() *nn.Module[T] { return &b.Module }

// Forward threads the cv1 halves through the inner blocks and projects.
func (b *C3k2[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	halves, err := nn.Call(b.cv1, x)
	if err != nil {
		return nil, err
	}
	parts, err := halves.Chunk(2, 1)
	if err != nil {
		return nil, err
	}
	ys := []*gotorch.Tensor[T]{parts[0], parts[1]}
	for _, item := range b.items {
		y, err := item.Forward(ys[len(ys)-1])
		if err != nil {
			return nil, err
		}
		ys = append(ys, y)
	}
	cat, err := ys[0].Cat(ys[1:], 1)
	if err != nil {
		return nil, err
	}
	return nn.Call(b.cv2, cat)
}

// C3k is the v11 inner composite: a C3 graph whose branches chain n
// 3×3 bottlenecks. Registered as cv1/cv2/cv3/m like the checkpoint.
type C3k[T gotorch.DType] struct {
	nn.Module[T]
	cv1, cv2, cv3 *Conv[T]
	botts         []*Bottleneck[T]
}

// NewC3k builds the block.
func NewC3k[T gotorch.DType](c1, c2, n int, shortcut bool) (*C3k[T], error) {
	hidden := c2 / 2
	cv1, err := NewConv[T](c1, hidden, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	cv2, err := NewConv[T](c1, hidden, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	cv3, err := NewConv[T](2*hidden, c2, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	c := &C3k[T]{cv1: cv1, cv2: cv2, cv3: cv3}
	stages := make([]nn.Forwarder[T], n)
	for i := range n {
		bn, err := NewBottleneck[T](hidden, hidden, 3, 3, shortcut)
		if err != nil {
			return nil, err
		}
		c.botts = append(c.botts, bn)
		stages[i] = bn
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
func (c *C3k[T]) Mod() *nn.Module[T] { return &c.Module }

// Forward runs cv3(cat(m(cv1(x)), cv2(x))).
func (c *C3k[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	y1, err := nn.Call(c.cv1, x)
	if err != nil {
		return nil, err
	}
	y2, err := nn.Call(c.cv2, x)
	if err != nil {
		return nil, err
	}
	for _, bn := range c.botts {
		y1, err = bn.Forward(y1)
		if err != nil {
			return nil, err
		}
	}
	cat, err := y1.Cat([]*gotorch.Tensor[T]{y2}, 1)
	if err != nil {
		return nil, err
	}
	return nn.Call(c.cv3, cat)
}

// C3 is the ultralytics v5-family CSP block: cv1/cv2 projections, n chained
// bottlenecks on the cv1 branch, cv3 fuse. Head variants pass shortcut=false.
type C3[T gotorch.DType] struct {
	nn.Module[T]
	cv1, cv2, cv3 *Conv[T]
	botts         []*Bottleneck[T]
	seq           *nn.Sequential[T]
}

// NewC3 builds the block; n is the depth-scaled repeat count.
func NewC3[T gotorch.DType](c1, c2, n int, shortcut bool) (*C3[T], error) {
	hidden := c2 / 2
	cv1, err := NewConv[T](c1, hidden, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	cv2, err := NewConv[T](c1, hidden, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	cv3, err := NewConv[T](2*hidden, c2, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	c := &C3[T]{cv1: cv1, cv2: cv2, cv3: cv3}
	stages := make([]nn.Forwarder[T], n)
	for i := range n {
		bn, err := NewBottleneck[T](hidden, hidden, 1, 3, shortcut)
		if err != nil {
			return nil, err
		}
		c.botts = append(c.botts, bn)
		stages[i] = bn
	}
	c.seq, err = nn.NewSequential(stages...)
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
	if err := c.RegisterModule("m", &c.seq.Module); err != nil {
		return nil, err
	}
	return c, nil
}

// Mod exposes the embedded module base for registration.
func (c *C3[T]) Mod() *nn.Module[T] { return &c.Module }

// Forward runs cv3(cat(m(cv1(x)), cv2(x))).
func (c *C3[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	y1, err := nn.Call(c.cv1, x)
	if err != nil {
		return nil, err
	}
	y2, err := nn.Call(c.cv2, x)
	if err != nil {
		return nil, err
	}
	for _, bn := range c.botts {
		y1, err = bn.Forward(y1)
		if err != nil {
			return nil, err
		}
	}
	cat, err := y1.Cat([]*gotorch.Tensor[T]{y2}, 1)
	if err != nil {
		return nil, err
	}
	return nn.Call(c.cv3, cat)
}

// SPPF is the ultralytics Spatial Pyramid Pooling-Fast: cv1, three stacked
// k×k max-pools feeding a concat, then cv2.
type SPPF[T gotorch.DType] struct {
	nn.Module[T]
	cv1, cv2 *Conv[T]
	k        int
	pools    int
	add      bool
}

// NewSPPF builds the block; k is the pooling kernel (5 in v8). cv1 keeps the
// checkpoint-era activation (official .pt files predate the act=False change
// in newer ultralytics sources — the pickle carries the original module).
func NewSPPF[T gotorch.DType](c1, c2, k int) (*SPPF[T], error) {
	s, err := NewSPPFExt[T](c1, c2, k, 3, true, false)
	if err != nil {
		return nil, err
	}
	return s, nil
}

// NewSPPFExt builds the pool-count/activation/shortcut-parameterized SPPF
// used by v26: cv1 carries no activation, and the block short-circuits
// x when input and output widths match.
func NewSPPFExt[T gotorch.DType](c1, c2, k, pools int, cv1Act, shortcut bool) (*SPPF[T], error) {
	hidden := c1 / 2
	cv1, err := NewConv[T](c1, hidden, 1, 1, 0, cv1Act)
	if err != nil {
		return nil, err
	}
	cv2, err := NewConv[T]((pools+1)*hidden, c2, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	s := &SPPF[T]{cv1: cv1, cv2: cv2, k: k, pools: pools, add: shortcut && c1 == c2}
	if err := s.RegisterModule("cv1", &cv1.Module); err != nil {
		return nil, err
	}
	if err := s.RegisterModule("cv2", &cv2.Module); err != nil {
		return nil, err
	}
	return s, nil
}

// Mod exposes the embedded module base for registration.
func (s *SPPF[T]) Mod() *nn.Module[T] { return &s.Module }

// Forward pools pools times and concatenates y0..yPools.
func (s *SPPF[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	y0, err := nn.Call(s.cv1, x)
	if err != nil {
		return nil, err
	}
	ys := []*gotorch.Tensor[T]{y0}
	prev := y0
	for range s.pools {
		p, err := prev.MaxPool2d([]int{s.k, s.k}, []int{1, 1}, s.k/2, 1)
		if err != nil {
			return nil, err
		}
		ys = append(ys, p)
		prev = p
	}
	cat, err := ys[0].Cat(ys[1:], 1)
	if err != nil {
		return nil, err
	}
	y, err := nn.Call(s.cv2, cat)
	if err != nil {
		return nil, err
	}
	if !s.add {
		return y, nil
	}
	return x.Add(y)
}
