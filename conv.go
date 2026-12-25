// Package goyolo is the shared block library for the YOLO version packages:
// ultralytics-family blocks (Conv, Bottleneck, C2f, SPPF, Detect/DFL), the
// from-index graph runner they assemble into, weight loading, NMS and
// letterbox preprocessing. Version packages (v1, v3, v8, …) wire these into
// concrete architectures; block/parameter names mirror the ultralytics
// checkpoints so safetensors exported from them load by name.
package goyolo

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
)

// Base extracts the registration handle of a block for version packages:
// every goyolo block embeds nn.Module and exposes it via Mod().
func Base[T gotorch.DType](m interface{ Mod() *nn.Module[T] }) *nn.Module[T] { return m.Mod() }

// num converts a float constant to the tensor dtype; DType includes bool,
// which blocks direct numeric conversion, so values route through any.
func num[T gotorch.DType](v float64) T {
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

// fnum is num's inverse: a dtype scalar to float64 (same any-switch).
func fnum[T gotorch.DType](v T) float64 {
	switch any(v).(type) {
	case float32:
		return float64(any(v).(float32))
	case float64:
		return any(v).(float64)
	default:
		return 0
	}
}

// Conv is the ultralytics Conv block: bias-free Conv2d + BatchNorm2d +
// SiLU (act=false keeps the block linear, e.g. SPPF's cv1).
type Conv[T gotorch.DType] struct {
	nn.Module[T]
	conv *nn.Conv2d[T]
	bn   *nn.BatchNorm2d[T]
	act  bool
}

// NewConv builds k×k stride-s Conv with "same" padding p and SiLU when act.
func NewConv[T gotorch.DType](inC, outC, k, s, p int, act bool) (*Conv[T], error) {
	return newConvG[T](inC, outC, k, s, p, 1, act, false)
}

// NewDWConv builds a depth-wise Conv (groups=inC), the ultralytics DWConv.
func NewDWConv[T gotorch.DType](inC, outC, k, s, p int, act bool) (*Conv[T], error) {
	return newConvG[T](inC, outC, k, s, p, inC, act, false)
}

// NewDWConvBias is NewDWConv with a conv bias term (the v12 AAttn pe).
func NewDWConvBias[T gotorch.DType](inC, outC, k, s, p int, act bool) (*Conv[T], error) {
	return newConvG[T](inC, outC, k, s, p, inC, act, true)
}

// NewConvG is NewConv with explicit groups (v13's grouped stem convs).
func NewConvG[T gotorch.DType](inC, outC, k, s, p, groups int, act bool) (*Conv[T], error) {
	return newConvG[T](inC, outC, k, s, p, groups, act, false)
}

func newConvG[T gotorch.DType](inC, outC, k, s, p, groups int, act, bias bool) (*Conv[T], error) {
	cv, err := nn.NewConv2d[T](inC, outC, [2]int{k, k}, [2]int{s, s}, [2]int{p, p}, [2]int{1, 1}, bias, groups)
	if err != nil {
		return nil, fmt.Errorf("goyolo: conv: %w", err)
	}
	// ultralytics Conv blocks use BN(eps=1e-3, momentum=0.03), not the torch
	// defaults — the checkpoint carries stats, not hyperparameters.
	bn, err := nn.NewBatchNorm2d[T](outC, 0.03, 1e-3)
	if err != nil {
		return nil, fmt.Errorf("goyolo: bn: %w", err)
	}
	c := &Conv[T]{conv: cv, bn: bn, act: act}
	if err := c.RegisterModule("conv", &cv.Module); err != nil {
		return nil, err
	}
	if err := c.RegisterModule("bn", &bn.Module); err != nil {
		return nil, err
	}
	return c, nil
}

// Mod exposes the embedded module base for registration.
func (c *Conv[T]) Mod() *nn.Module[T] { return &c.Module }

// Forward runs conv → bn → (SiLU when act).
func (c *Conv[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if c.act {
		if out, handled, err := nn.ConvBNSiluForward(c.conv, c.bn, x); err != nil {
			return nil, err
		} else if handled {
			return out, nil
		}
	}
	y, err := nn.Call(c.conv, x)
	if err != nil {
		return nil, err
	}
	y, err = nn.Call(c.bn, y)
	if err != nil {
		return nil, err
	}
	if !c.act {
		return y, nil
	}
	return y.SiLU()
}
