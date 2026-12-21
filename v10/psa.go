package v10

import (
	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"

	"github.com/aixfoundry/goyolo"
)

// PSA is the v10 attention stage. Mathematically one PSABlock wrapped by two
// 1×1 convs (same as v11's C2PSA), but the v10 checkpoints name the inner
// blocks flat (10.attn.… / 10.ffn.…) without the m.0 list wrapper, so the
// registration here is flat to match.
type PSA[T gotorch.DType] struct {
	nn.Module[T]
	cv1, cv2 *goyolo.Conv[T]
	blk      *goyolo.PSABlock[T]
}

// NewPSA builds the stage: cv1 → split → attn+ffn (residuals) → concat → cv2.
func NewPSA[T gotorch.DType](c1, c2 int) (*PSA[T], error) {
	hidden := c2 / 2
	cv1, err := goyolo.NewConv[T](c1, 2*hidden, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	cv2, err := goyolo.NewConv[T](2*hidden, c2, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	heads := max(hidden/64, 1)
	blk, err := goyolo.NewPSABlock[T](hidden, 0.5, heads)
	if err != nil {
		return nil, err
	}
	p := &PSA[T]{cv1: cv1, cv2: cv2, blk: blk}
	if err := p.RegisterModule("cv1", &cv1.Module); err != nil {
		return nil, err
	}
	if err := p.RegisterModule("cv2", &cv2.Module); err != nil {
		return nil, err
	}
	if err := p.RegisterModule("attn", blk.AttnMod()); err != nil {
		return nil, err
	}
	if err := p.RegisterModule("ffn", blk.FfnMod()); err != nil {
		return nil, err
	}
	return p, nil
}

// Mod exposes the embedded module base for registration.
func (p *PSA[T]) Mod() *nn.Module[T] { return &p.Module }

// Forward runs cv1 → split → attention/ffn → concat → cv2.
func (p *PSA[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	halves, err := nn.Call[T](p.cv1, x)
	if err != nil {
		return nil, err
	}
	parts, err := halves.Chunk(2, 1)
	if err != nil {
		return nil, err
	}
	b, err := p.blk.Forward(parts[1])
	if err != nil {
		return nil, err
	}
	cat, err := parts[0].Cat([]*gotorch.Tensor[T]{b}, 1)
	if err != nil {
		return nil, err
	}
	return nn.Call[T](p.cv2, cat)
}
