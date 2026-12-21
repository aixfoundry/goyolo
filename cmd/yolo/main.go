// Command yolo runs YOLOv8 inference on an image using pure-Go gotorch.
//
//	go run ./cmd/yolo -weights yolov8n.safetensors -image bus.jpg
package main

import (
	"flag"
	"fmt"
	"os"
	"time"

	"github.com/aixfoundry/goyolo"
	"github.com/aixfoundry/goyolo/v8"
)

func main() {
	weights := flag.String("weights", "testdata/yolov8n.safetensors", "safetensors state file")
	image := flag.String("image", "", "input image (jpg/png)")
	size := flag.String("size", "n", "model size n|s|m|l|x")
	imgSize := flag.Int("imgsz", 640, "input square size")
	nc := flag.Int("nc", 80, "class count")
	conf := flag.Float64("conf", 0.25, "confidence threshold")
	iou := flag.Float64("iou", 0.45, "NMS IoU threshold")
	warmup := flag.Int("warmup", 1, "warmup forwards before timing")
	flag.Parse()

	m, err := v8.Load[float32](*size, *nc, *weights)
	if err != nil {
		fail(err)
	}
	m.Train(false)

	if *image == "" {
		fail(fmt.Errorf("-image is required"))
	}
	x, lb, err := goyolo.LoadImageTensor(*image, *imgSize)
	if err != nil {
		fail(err)
	}
	for range *warmup {
		if _, err := m.Forward(x); err != nil {
			fail(err)
		}
	}
	start := time.Now()
	y, err := m.Forward(x)
	if err != nil {
		fail(err)
	}
	infer := time.Since(start)

	dets, err := goyolo.PostProcess(y, *nc, *conf, *iou, 300)
	if err != nil {
		fail(err)
	}
	fmt.Printf("inference: %v  detections: %d\n", infer, len(dets))
	for _, d := range dets {
		x1, y1, x2, y2 := lb.ScaleRect(d)
		fmt.Printf("  class=%-2d score=%.3f box=(%.0f,%.0f,%.0f,%.0f)\n", d.Class, d.Score, x1, y1, x2, y2)
	}
}

func fail(err error) {
	fmt.Fprintln(os.Stderr, err)
	os.Exit(1)
}
