package goyolo

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
)

// Layer is one graph node: the module plus the from-indices of its inputs
// (-1 meaning the previous layer's output, k≥0 a cached layer output),
// mirroring the from column of an ultralytics yaml.
type Layer[T gotorch.DType] struct {
	From   []int
	Single nn.Forwarder[T]  // exactly one input
	Multi  ListForwarder[T] // more than one input
	Module *nn.Module[T]    // registration handle for weight naming
}

// Graph is the layer sequence of a version-specific model.
type Graph[T gotorch.DType] struct {
	layers []Layer[T]
	cache  []*gotorch.Tensor[T] // output of each layer during the last forward
}

// NewGraph takes ownership of the layers.
func NewGraph[T gotorch.DType](layers []Layer[T]) *Graph[T] {
	return &Graph[T]{layers: layers, cache: make([]*gotorch.Tensor[T], len(layers))}
}

// Len reports the layer count.
func (g *Graph[T]) Len() int { return len(g.layers) }

// Forward runs the graph from x and returns the last layer's output.
func (g *Graph[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return g.ForwardN(x, len(g.layers))
}

// ForwardN runs layers [0, upto) and caches their outputs; used by the
// training path, which feeds cached backbone maps into the head's raw
// (pre-decode) outputs.
func (g *Graph[T]) ForwardN(x *gotorch.Tensor[T], upto int) (*gotorch.Tensor[T], error) {
	y := x // layer 0's from=-1 is the input, like ultralytics
	for i, l := range g.layers {
		if i >= upto {
			break
		}
		xs := make([]*gotorch.Tensor[T], len(l.From))
		for j, from := range l.From {
			switch {
			case from == -1:
				xs[j] = y
			case from < 0:
				xs[j] = g.cache[i+from] // ultralytics relative source (-2 = two back)
			default:
				xs[j] = g.cache[from]
			}
		}
		var lerr error
		switch {
		case l.Multi != nil:
			y, lerr = l.Multi.ForwardList(xs)
		default:
			y, lerr = nn.Call(l.Single, xs[0])
		}
		if lerr != nil {
			return nil, fmt.Errorf("goyolo: layer %d: %w", i, lerr)
		}
		g.cache[i] = y
	}
	return y, nil
}

// Output returns the cached output of layer i from the last forward.
func (g *Graph[T]) Output(i int) *gotorch.Tensor[T] { return g.cache[i] }
