package v7

import (
	"fmt"
	"testing"

	"github.com/aixfoundry/goyolo"
)

func BenchmarkFwd(b *testing.B) {
	m, err := Load[float32]("../testdata/yolov7.safetensors")
	if err != nil {
		b.Skip("yolov7.safetensors not exported:", err)
	}
	m.Train(false)
	x, _, err := goyolo.LoadImageTensor("../testdata/bus.jpg", 640)
	if err != nil {
		b.Fatal(err)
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
	fmt.Println("done")
}
