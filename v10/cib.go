package v10

import (
	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"

	"github.com/aixfoundry/goyolo"
)

// RepVGGDW is the unfused re-parameterizable depth-wise conv: SiLU(7×7dw + 3×3dw).
// The yolov10 checkpoints store both branches; parameter names conv/conv1
// mirror them (each branch is a Conv block, hence the conv.conv keys).
type RepVGGDW[T gotorch.DType] struct {
	nn.Module[T]
	conv, conv1 *goyolo.Conv[T]
}

// NewRepVGGDW builds the dual-branch depth-wise block for c channels.
func NewRepVGGDW[T gotorch.DType](c int) (*RepVGGDW[T], error) {
	conv, err := goyolo.NewDWConv[T](c, c, 7, 1, 3, false)
	if err != nil {
		return nil, err
	}
	conv1, err := goyolo.NewDWConv[T](c, c, 3, 1, 1, false)
	if err != nil {
		return nil, err
	}
	r := &RepVGGDW[T]{conv: conv, conv1: conv1}
	if err := r.RegisterModule("conv", &conv.Module); err != nil {
		return nil, err
	}
	if err := r.RegisterModule("conv1", &conv1.Module); err != nil {
		return nil, err
	}
	return r, nil
}

// Mod exposes the embedded module base for registration.
func (r *RepVGGDW[T]) Mod() *nn.Module[T] { return &r.Module }

// Forward adds both branches and applies SiLU.
func (r *RepVGGDW[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	a, err := nn.Call[T](r.conv, x)
	if err != nil {
		return nil, err
	}
	b, err := nn.Call[T](r.conv1, x)
	if err != nil {
		return nil, err
	}
	s, err := a.Add(b)
	if err != nil {
		return nil, err
	}
	return s.SiLU()
}

// CIB is the v10 compact inverted block: a stack of dw/pw convs with a
// residual connection.
type CIB[T gotorch.DType] struct {
	nn.Module[T]
	cv1 *nn.Sequential[T]
	add bool
}

// NewCIB builds the block; parameter names cv1 (sequential 0..4) and cv2
// mirror the yolov10 checkpoints. lk selects the RepVGGDW branch (true for
// the v10n head stage).
func NewCIB[T gotorch.DType](c1, c2 int, shortcut, lk bool) (*CIB[T], error) {
	d1, err := goyolo.NewDWConv[T](c1, c1, 3, 1, 1, true)
	if err != nil {
		return nil, err
	}
	pw1, err := goyolo.NewConv[T](c1, 2*c2, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	var rep nn.Forwarder[T]
	if lk {
		r, err := NewRepVGGDW[T](2 * c2)
		if err != nil {
			return nil, err
		}
		rep = r
	} else {
		d, err := goyolo.NewDWConv[T](2*c2, 2*c2, 3, 1, 1, true)
		if err != nil {
			return nil, err
		}
		rep = d
	}
	pw2, err := goyolo.NewConv[T](2*c2, c2, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	d2, err := goyolo.NewDWConv[T](c2, c2, 3, 1, 1, true)
	if err != nil {
		return nil, err
	}
	seq, err := nn.NewSequential[T](d1, pw1, rep, pw2, d2)
	if err != nil {
		return nil, err
	}
	b := &CIB[T]{cv1: seq, add: shortcut && c1 == c2}
	if err := b.RegisterModule("cv1", &seq.Module); err != nil {
		return nil, err
	}
	return b, nil
}

// Mod exposes the embedded module base for registration.
func (b *CIB[T]) Mod() *nn.Module[T] { return &b.Module }

// Forward runs the conv stack with an optional residual.
func (b *CIB[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	y, err := nn.Call[T](b.cv1, x)
	if err != nil {
		return nil, err
	}
	if !b.add {
		return y, nil
	}
	return x.Add(y)
}

// C2fCIB is the C2f container with CIB bottlenecks (the v10n P5 head stage).
type C2fCIB[T gotorch.DType] struct {
	nn.Module[T]
	cv1, cv2 *goyolo.Conv[T]
	items    []*CIB[T]
}

// NewC2fCIB builds the block (hidden = c2/2, one chunk through each CIB).
func NewC2fCIB[T gotorch.DType](c1, c2, n int, shortcut, lk bool) (*C2fCIB[T], error) {
	hidden := c2 / 2
	cv1, err := goyolo.NewConv[T](c1, 2*hidden, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	cv2, err := goyolo.NewConv[T]((2+n)*hidden, c2, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	b := &C2fCIB[T]{cv1: cv1, cv2: cv2}
	stages := make([]nn.Forwarder[T], n)
	for i := range n {
		item, err := NewCIB[T](hidden, hidden, shortcut, lk)
		if err != nil {
			return nil, err
		}
		b.items = append(b.items, item)
		stages[i] = item
	}
	seq, err := nn.NewSequential[T](stages...)
	if err != nil {
		return nil, err
	}
	if err := b.RegisterModule("cv1", &cv1.Module); err != nil {
		return nil, err
	}
	if err := b.RegisterModule("cv2", &cv2.Module); err != nil {
		return nil, err
	}
	if err := b.RegisterModule("m", &seq.Module); err != nil {
		return nil, err
	}
	return b, nil
}

// Mod exposes the embedded module base for registration.
func (b *C2fCIB[T]) Mod() *nn.Module[T] { return &b.Module }

// Forward threads the cv1 halves through the CIBs and projects.
func (b *C2fCIB[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	halves, err := nn.Call[T](b.cv1, x)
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
	return nn.Call[T](b.cv2, cat)
}
