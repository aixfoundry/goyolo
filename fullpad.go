package goyolo

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
)

// DownsampleConv halves the resolution (AvgPool 2×2) and doubles the
// channels with a 1×1 Conv — the v13 P4/P5 branch of the HyperACE output.
type DownsampleConv[T gotorch.DType] struct {
	nn.Module[T]
	pool          *nn.AvgPool2d[T]
	channelAdjust *Conv[T]
}

// NewDownsampleConv builds the block (channelAdjust doubles the width).
func NewDownsampleConv[T gotorch.DType](cIn int, channelAdjust bool) (*DownsampleConv[T], error) {
	pool, err := nn.NewAvgPool2d[T]([2]int{2, 2}, [2]int{2, 2}, 0, true)
	if err != nil {
		return nil, err
	}
	out := cIn
	if channelAdjust {
		out = cIn * 2
	}
	adj, err := NewConv[T](cIn, out, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	m := &DownsampleConv[T]{pool: pool, channelAdjust: adj}
	if err := m.RegisterModule("channel_adjust", &adj.Module); err != nil {
		return nil, err
	}
	return m, nil
}

// Mod exposes the embedded module base for registration.
func (m *DownsampleConv[T]) Mod() *nn.Module[T] { return &m.Module }

// Forward pools then adjusts channels.
func (m *DownsampleConv[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	y, err := m.pool.Forward(x)
	if err != nil {
		return nil, err
	}
	return nn.Call(m.channelAdjust, y)
}

// FullPAD_Tunnel is the FullPAD gated residual: out = x + gate·y, where
// gate is a learnable scalar (checkpoint "N.gate", init 0).
type FullPAD_Tunnel[T gotorch.DType] struct {
	nn.Module[T]
	gate *gotorch.Tensor[T]
}

// NewFullPADTunnel builds the tunnel with the checkpoint's zero-init gate.
func NewFullPADTunnel[T gotorch.DType]() (*FullPAD_Tunnel[T], error) {
	// 0-dim scalar, matching the checkpoint's gate parameter shape.
	g, err := gotorch.New([]T{num[T](0)})
	if err != nil {
		return nil, err
	}
	// torch nn.Parameter starts trainable; inference loading overwrites it.
	if err := g.SetRequiresGrad(true); err != nil {
		return nil, err
	}
	t := &FullPAD_Tunnel[T]{gate: g}
	if err := t.RegisterParameter("gate", g); err != nil {
		return nil, err
	}
	return t, nil
}

// Mod exposes the embedded module base for registration.
func (t *FullPAD_Tunnel[T]) Mod() *nn.Module[T] { return &t.Module }

// ForwardList computes x[0] + gate·x[1]. The gate multiplies as a 0-dim
// tensor (recorded op) so its gradient flows during training — a scalar
// read-out would silently detach the gate from the optimizer.
func (t *FullPAD_Tunnel[T]) ForwardList(xs []*gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if len(xs) != 2 || t.gate == nil || len(t.gate.Shape()) != 0 {
		return nil, fmt.Errorf("goyolo: fullpad tunnel wants 2 inputs and a scalar gate")
	}
	y, err := xs[1].Mul(t.gate)
	if err != nil {
		return nil, err
	}
	return xs[0].Add(y)
}
