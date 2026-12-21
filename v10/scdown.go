package v10

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"

	"github.com/aixfoundry/goyolo"
)

// SCDown is the v10 spatial-channel decoupled downsample: a depth-wise
// stride-2 conv followed by a 1×1 projection (cv1(cv2(x))).
type SCDown[T gotorch.DType] struct {
	nn.Module[T]
	cv1, cv2 *goyolo.Conv[T]
}

// NewSCDown builds the block with parameters named cv1/cv2 to mirror the
// yolov10 checkpoints.
func NewSCDown[T gotorch.DType](c1, c2 int) (*SCDown[T], error) {
	cv2, err := goyolo.NewDWConv[T](c2, c2, 3, 2, 1, false) // act=False per ultralytics
	if err != nil {
		return nil, err
	}
	cv1, err := goyolo.NewConv[T](c1, c2, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	b := &SCDown[T]{cv1: cv1, cv2: cv2}
	if err := b.RegisterModule("cv1", &cv1.Module); err != nil {
		return nil, err
	}
	if err := b.RegisterModule("cv2", &cv2.Module); err != nil {
		return nil, err
	}
	return b, nil
}

// Mod exposes the embedded module base for registration.
func (b *SCDown[T]) Mod() *nn.Module[T] { return &b.Module }

// Forward projects then downsamples (cv2(cv1(x))).
func (b *SCDown[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	y, err := nn.Call[T](b.cv1, x)
	if err != nil {
		return nil, fmt.Errorf("goyolo/v10: scdown cv1: %w", err)
	}
	return nn.Call[T](b.cv2, y)
}
