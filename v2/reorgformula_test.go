package v2

import (
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// TestReorgFormulaPins the reorg gather against the darknet reorg_cpu
// index formula: out[i + w*(j + h*(k + c*b))] = x[(i*s+off%s) + W2*((j*s+
// off/s) + H2*(c2 + oc*b))], c2=k%oc, off=k/oc, stride=2. Even sizes only:
// the flat fill-order assumes h·w == 4·(h/2)·(w/2) (odd tails would write
// past the buffer — darknet itself shares this limitation; yolov2 always
// runs reorg on even 26×26).
func TestReorgFormulaPins(t *testing.T) {
	b, c, h, w := 2, 8, 26, 26
	in := make([]float32, b*c*h*w)
	for i := range in {
		in[i] = float32(i)
	}
	x, err := gotorch.New(in, b, c, h, w)
	if err != nil {
		t.Fatal(err)
	}
	got, err := reorg[float32](x)
	if err != nil {
		t.Fatal(err)
	}
	g := got.Data()
	if len(g) != b*c*4*(h/2)*(w/2) {
		t.Fatalf("out numel %d, want %d", len(g), b*c*4*(h/2)*(w/2))
	}
	stride, oc := 2, c/4
	H2, W2 := h*stride, w*stride
	bad, worst := 0, 0.0
	for bb := range b {
		for k := range c {
			c2, off := k%oc, k/oc
			for j := range h / stride {
				for i := range w / stride {
					outIdx := i + w*(j+h*(k+c*bb))
					inIdx := (i*stride + off%stride) + W2*((j*stride+off/stride)+H2*(c2+oc*bb))
					if d := math.Abs(float64(g[outIdx] - in[inIdx])); d > 0 {
						bad++
						worst = max(worst, d)
					}
				}
			}
		}
	}
	if bad > 0 {
		t.Fatalf("%d mismatched, worst %g", bad, worst)
	}
}
