// Command eval runs a YOLO model over a COCO image subset and writes
// detections in COCO results format (for mAP evaluation with pycocotools).
//
//	go run ./cmd/eval -weights yolov8n.safetensors -model v8n \
//	  -images testdata/coco/images -anns testdata/coco/instances_val2017.json \
//	  -out go_dets.json
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"time"

	"github.com/aixfoundry/gotorch"

	"github.com/aixfoundry/goyolo"
	"github.com/aixfoundry/goyolo/cmd/internal/reg"
)

// coco91 maps the model's 0..79 classes to COCO category ids
// (ultralytics coco80_to_coco91_class).
var coco91 = [80]int{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90}

type cocoImage struct {
	ID       int    `json:"id"`
	FileName string `json:"file_name"`
}

type cocoResult struct {
	ImageID    int       `json:"image_id"`
	CategoryID int       `json:"category_id"`
	BBox       []float64 `json:"bbox"` // xywh, source pixels
	Score      float64   `json:"score"`
}

func main() {
	weights := flag.String("weights", "", "safetensors state file")
	model := flag.String("model", "v8n", "registry key (v8n, v3u, v5nu, v9t, v10n, v11n, v12n, v13n, v26n, v6, v7)")
	size := flag.String("size", "n", "model size suffix when -model omits it (v8 -size n)")
	images := flag.String("images", "", "image directory")
	anns := flag.String("anns", "", "instances_val2017.json")
	out := flag.String("out", "go_dets.json", "output COCO results json")
	imgSize := flag.Int("imgsz", 640, "input size")
	conf := flag.Float64("conf", 0.001, "confidence threshold")
	iou := flag.Float64("iou", 0.7, "NMS IoU threshold")
	flag.Parse()
	fail := func(err error) {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}

	key, ok := reg.ResolveKey(*model, *size)
	if !ok {
		fail(fmt.Errorf("unknown -model %q (darknet v1/v2/v4 evals through the legacy letterbox path and is not supported here)", *model))
	}
	build := reg.Registry()[key]
	b, err := build(80, *weights)
	if err != nil {
		fail(err)
	}
	b.M.Train(false)
	m, ok := any(b.M).(interface {
		Forward(*gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error)
	})
	if !ok {
		fail(fmt.Errorf("model %q has no Forward", key))
	}

	annData, err := os.ReadFile(*anns)
	if err != nil {
		fail(err)
	}
	var parsed struct {
		Images []cocoImage `json:"images"`
	}
	if err := json.Unmarshal(annData, &parsed); err != nil {
		fail(err)
	}
	imgs := parsed.Images
	sort.Slice(imgs, func(i, j int) bool { return imgs[i].ID < imgs[j].ID })

	var results []cocoResult
	var inferTotal time.Duration
	evaluated := 0
	for _, img := range imgs {
		path := filepath.Join(*images, img.FileName)
		if _, err := os.Stat(path); err != nil {
			continue // subset run: only downloaded images are evaluated
		}
		x, lb, err := goyolo.LoadImageTensor(path, *imgSize)
		if err != nil {
			fail(fmt.Errorf("%s: %w", img.FileName, err))
		}
		t0 := time.Now()
		y, err := m.Forward(x)
		if err != nil {
			fail(fmt.Errorf("%s: %w", img.FileName, err))
		}
		inferTotal += time.Since(t0)
		dets, err := reg.Decode(key, b.M, y, 80, *conf, *iou)
		if err != nil {
			fail(err)
		}
		for _, d := range dets {
			x1, y1, x2, y2 := lb.ScaleRect(d)
			results = append(results, cocoResult{
				ImageID:    img.ID,
				CategoryID: coco91[d.Class],
				BBox:       []float64{x1, y1, x2 - x1, y2 - y1},
				Score:      float64(d.Score),
			})
		}
		evaluated++
		if evaluated%50 == 0 {
			fmt.Printf("%d evaluated, %v/img\n", evaluated, inferTotal/time.Duration(evaluated))
		}
	}
	buf, err := json.Marshal(results)
	if err != nil {
		fail(err)
	}
	if err := os.WriteFile(*out, buf, 0o644); err != nil {
		fail(err)
	}
	fmt.Printf("%s: %d detections over %d images, mean %v/img\n", *out, len(results), evaluated, inferTotal/time.Duration(evaluated))
}
