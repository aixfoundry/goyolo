package goyolo

import (
	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
)

// Bottleneck is the ultralytics Bottleneck: two 3×3 Convs with an optional
// residual when shapes match and shortcut is requested.
type Bottleneck[T gotorch.DType] struct {
	nn.Module[T]
	cv1, cv2 *Conv[T]
	add      bool
}

// NewBottleneck builds cv1→cv2 (both 3×3 s1 p1 SiLU, e=1.0 like the v8 calls).
func NewBottleneck[T gotorch.DType](c1, c2 int, shortcut bool) (*Bottleneck[T], error) {
	cv1, err := NewConv[T](c1, c2, 3, 1, 1, true)
	if err != nil {
		return nil, err
	}
	cv2, err := NewConv[T](c2, c2, 3, 1, 1, true)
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
	y, err := nn.Call[T](b.cv1, x)
	if err != nil {
		return nil, err
	}
	y, err = nn.Call[T](b.cv2, y)
	if err != nil {
		return nil, err
	}
	if !b.add {
		return y, nil
	}
	return x.Add(y)
}

// C2f is the ultralytics C2f CSP block: split cv1 output, thread through n
// bottlenecks, concat everything, project with cv2.
type C2f[T gotorch.DType] struct {
	nn.Module[T]
	cv1, cv2 *Conv[T]
	botts    []*Bottleneck[T]
	seq      *nn.Sequential[T]
}

// NewC2f builds the block; n is the depth-scaled repeat count.
func NewC2f[T gotorch.DType](c1, c2, n int, shortcut bool) (*C2f[T], error) {
	hidden := c2 / 2 // e=0.5
	cv1, err := NewConv[T](c1, 2*hidden, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	cv2, err := NewConv[T]((2+n)*hidden, c2, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	b := &C2f[T]{cv1: cv1, cv2: cv2}
	stages := make([]nn.Forwarder[T], n)
	for i := range n {
		bn, err := NewBottleneck[T](hidden, hidden, shortcut)
		if err != nil {
			return nil, err
		}
		b.botts = append(b.botts, bn)
		stages[i] = bn
	}
	b.seq, err = nn.NewSequential[T](stages...)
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
func (b *C2f[T]) Mod() *nn.Module[T] { return &b.Module }

// Forward threads the cv1 halves through the bottlenecks and projects.
func (b *C2f[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	halves, err := nn.Call[T](b.cv1, x)
	if err != nil {
		return nil, err
	}
	parts, err := halves.Chunk(2, 1)
	if err != nil {
		return nil, err
	}
	ys := []*gotorch.Tensor[T]{parts[0], parts[1]}
	for _, bn := range b.botts {
		y, err := bn.Forward(ys[len(ys)-1])
		if err != nil {
			return nil, err
		}
		ys = append(ys, y)
	}
	cat, err := ys[0].Cat(ys[1:], 1)
	if err != nil {
		return nil, err
	}
	return nn.Call[T](b.cv2, cat)
}

// SPPF is the ultralytics Spatial Pyramid Pooling-Fast: cv1, three stacked
// k×k max-pools feeding a concat, then cv2.
type SPPF[T gotorch.DType] struct {
	nn.Module[T]
	cv1, cv2 *Conv[T]
	k        int
}

// NewSPPF builds the block; k is the pooling kernel (5 in v8). cv1 keeps the
// checkpoint-era activation (official .pt files predate the act=False change
// in newer ultralytics sources — the pickle carries the original module).
func NewSPPF[T gotorch.DType](c1, c2, k int) (*SPPF[T], error) {
	hidden := c1 / 2
	cv1, err := NewConv[T](c1, hidden, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	cv2, err := NewConv[T](4*hidden, c2, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	s := &SPPF[T]{cv1: cv1, cv2: cv2, k: k}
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

// Forward pools three times and concatenates y0..y3.
func (s *SPPF[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	y0, err := nn.Call[T](s.cv1, x)
	if err != nil {
		return nil, err
	}
	ys := []*gotorch.Tensor[T]{y0}
	prev := y0
	for range 3 {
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
	return nn.Call[T](s.cv2, cat)
}
