package v4

import (
	"testing"

	"github.com/aixfoundry/goyolo"
)

func BenchmarkFwd(b *testing.B) {
	m, err := Load[float32]("../testdata/yolov4.weights")
	if err != nil {
		b.Skip("weights missing:", err)
	}
	m.Train(false)
	x, err := goyolo.LoadImageLetterbox("../testdata/dog.jpg", 608, 608)
	if err != nil {
		b.Skip("image missing:", err)
	}
	if _, err := m.Forward(x); err != nil {
		b.Fatal(err)
	}
	b.ResetTimer()
	for b.Loop() {
		if _, err := m.Forward(x); err != nil {
			b.Fatal(err)
		}
	}
}
