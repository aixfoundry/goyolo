// Command predict runs YOLO inference on an image using pure-Go gotorch.
//
//	go run ./cmd/predict -weights yolov8n.safetensors -image bus.jpg
package main

import (
	"flag"
	"fmt"
	"os"
	"time"

	"github.com/aixfoundry/gotorch"

	"github.com/aixfoundry/goyolo"
	"github.com/aixfoundry/goyolo/cmd/internal/reg"
	v1 "github.com/aixfoundry/goyolo/v1"
	v2 "github.com/aixfoundry/goyolo/v2"
	v4 "github.com/aixfoundry/goyolo/v4"
)

func main() {
	weights := flag.String("weights", "testdata/yolov8n.safetensors", "safetensors state file")
	model := flag.String("model", "v8", "registry key (v8n, v3u, v5nu, v9t, v10n, v11n, v12n, v13n, v26n, v6, v7) | v1, v2, v4 (darknet .weights)")
	image := flag.String("image", "", "input image (jpg/png)")
	size := flag.String("size", "n", "model size suffix when -model omits it")
	imgSize := flag.Int("imgsz", 640, "input square size")
	nc := flag.Int("nc", 80, "class count")
	conf := flag.Float64("conf", 0.25, "confidence threshold")
	iou := flag.Float64("iou", 0.45, "NMS IoU threshold")
	warmup := flag.Int("warmup", 1, "warmup forwards before timing")
	flag.Parse()

	type forwarder interface {
		Forward(*gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error)
	}
	if *model == "v1" || *model == "v2" || *model == "v4" {
		runDarknet(*model, *weights, *image, *conf, *iou, *warmup)
		return
	}

	key, ok := reg.ResolveKey(*model, *size)
	if !ok {
		fail(fmt.Errorf("unknown -model %q", *model))
	}
	b, err := reg.Registry()[key](*nc, *weights)
	if err != nil {
		fail(err)
	}
	b.M.Train(false)
	m, ok := any(b.M).(forwarder)
	if !ok {
		fail(fmt.Errorf("model %q has no Forward", key))
	}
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
	dets, err := reg.Decode(key, b.M, y, *nc, *conf, *iou)
	if err != nil {
		fail(err)
	}
	fmt.Printf("inference: %v  detections: %d\n", infer, len(dets))
	for _, d := range dets {
		x1, y1, x2, y2 := lb.ScaleRect(d)
		fmt.Printf("  class=%-2d score=%.3f box=(%.0f,%.0f,%.0f,%.0f)\n", d.Class, d.Score, x1, y1, x2, y2)
	}
}

func runDarknet(model, weightsPath, imagePath string, conf, iou float64, warmup int) {
	var names []string
	switch model {
	case "v4":
		names = cocoNames()
		mm, err := v4.Load[float32](weightsPath)
		if err != nil {
			fail(err)
		}
		mm.Train(false)
		x, err := goyolo.LoadImageLetterbox(imagePath, 608, 608)
		if err != nil {
			fail(err)
		}
		for range warmup {
			if _, err := mm.Forward(x); err != nil {
				fail(err)
			}
		}
		start := time.Now()
		if _, err := mm.Forward(x); err != nil {
			fail(err)
		}
		infer := time.Since(start)
		dets := mm.DecodeYolo(float64(conf), 768, 576)
		dets = v4.NmsSort(dets, iou)
		fmt.Printf("inference: %v  detections: %d\n", infer, len(dets))
		printDets(dets, func(d v4.Det) boxDet {
			return boxDet{d.X, d.Y, d.W, d.H, d.Score, d.Class}
		}, names, 768, 576)
	case "v1":
		names = vocNames()
		m, err := v1.Load[float32](weightsPath)
		if err != nil {
			fail(err)
		}
		m.Train(false)
		x, err := goyolo.LoadImageLetterbox(imagePath, 448, 448)
		if err != nil {
			fail(err)
		}
		for range warmup {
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
		dets := v1.DecodeDetection(y, 3, conf)
		dets = nmsCenter(dets, func(d v1.Det) boxDet {
			return boxDet{d.X, d.Y, d.W, d.H, d.Score, d.Class}
		}, iou)
		fmt.Printf("inference: %v  detections: %d\n", infer, len(dets))
		printDets(dets, func(d v1.Det) boxDet {
			return boxDet{d.X, d.Y, d.W, d.H, d.Score, d.Class}
		}, names, 448, 448)
	case "v2":
		names = vocNames()
		mm, err := v2.Load[float32](weightsPath)
		if err != nil {
			fail(err)
		}
		mm.Train(false)
		x, err := goyolo.LoadImageLetterbox(imagePath, 416, 416)
		if err != nil {
			fail(err)
		}
		for range warmup {
			if _, err := mm.Forward(x); err != nil {
				fail(err)
			}
		}
		start := time.Now()
		y, err := mm.Forward(x)
		if err != nil {
			fail(err)
		}
		infer := time.Since(start)
		dets := v2.DecodeRegion(y, conf, 768, 576)
		dets = nmsCenter(dets, func(d v2.Det) boxDet {
			return boxDet{d.X, d.Y, d.W, d.H, d.Score, d.Class}
		}, iou)
		fmt.Printf("inference: %v  detections: %d\n", infer, len(dets))
		printDets(dets, func(d v2.Det) boxDet {
			return boxDet{d.X, d.Y, d.W, d.H, d.Score, d.Class}
		}, names, 768, 576)
	}
}

func cocoNames() []string {
	return []string{"person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck",
		"boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird",
		"cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
		"umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
		"kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
		"bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
		"sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
		"sofa", "pottedplant", "bed", "diningtable", "toilet", "tvmonitor", "laptop", "mouse",
		"remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
		"book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"}
}

func vocNames() []string {
	return []string{"aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
		"chair", "cow", "diningtable", "dog", "horse", "motorbike", "person", "pottedplant",
		"sheep", "sofa", "train", "tvmonitor"}
}

// nmsClass is darknet's do_nms_sort: per-class greedy suppression by IoU
// over center-format boxes (v2.Det / v1.Det share the same field layout,
// handled via this small adapter).
type boxDet struct {
	X, Y, W, H, Score float64
	Class             int
}

func nmsCenter[T any](dets []T, get func(T) boxDet, iou float64) []T {
	toC := make([]boxDet, len(dets))
	for i, d := range dets {
		toC[i] = get(d)
	}
	kill := make([]bool, len(dets))
	idx := make([]int, len(dets))
	for i := range idx {
		idx[i] = i
	}
	for i := range idx {
		for j := i; j > 0 && toC[idx[j]].Score > toC[idx[j-1]].Score; j-- {
			idx[j], idx[j-1] = idx[j-1], idx[j]
		}
	}
	iouFn := func(a, b boxDet) float64 {
		ax1, ay1, ax2, ay2 := a.X-a.W/2, a.Y-a.H/2, a.X+a.W/2, a.Y+a.H/2
		bx1, by1, bx2, by2 := b.X-b.W/2, b.Y-b.H/2, b.X+b.W/2, b.Y+b.H/2
		ix := min(ax2, bx2) - max(ax1, bx1)
		iy := min(ay2, by2) - max(ay1, by1)
		if ix <= 0 || iy <= 0 {
			return 0
		}
		return ix * iy / (a.W*a.H + b.W*b.H - ix*iy)
	}
	var kept []T
	for _, i := range idx {
		if kill[i] {
			continue
		}
		kept = append(kept, dets[i])
		for _, j := range idx {
			if j == i || kill[j] || toC[j].Class != toC[i].Class {
				continue
			}
			if iouFn(toC[i], toC[j]) > iou {
				kill[j] = true
			}
		}
	}
	return kept
}

func printDets[T any](dets []T, get func(T) boxDet, names []string, netW, netH int) {
	for _, d := range dets {
		b := get(d)
		name := fmt.Sprintf("class=%d", b.Class)
		if b.Class < len(names) {
			name = names[b.Class]
		}
		// boxes are normalized source-image coords; print pixels
		fmt.Printf("  %s score=%.3f box=(%.0f,%.0f,%.0f,%.0f)\n", name, b.Score, (b.X-b.W/2)*float64(netW), (b.Y-b.H/2)*float64(netH), (b.X+b.W/2)*float64(netW), (b.Y+b.H/2)*float64(netH))
	}
}

func fail(err error) {
	fmt.Fprintln(os.Stderr, err)
	os.Exit(1)
}
