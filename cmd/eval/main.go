// Command eval runs a YOLO model over a COCO image subset and writes
// detections in COCO results format (for mAP evaluation with pycocotools).
//
//	go run ./cmd/eval -weights yolov8n.safetensors -model v8n \
//	  -images testdata/coco/images -anns testdata/coco/instances_val2017.json \
//	  -out go_dets.json
package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"image"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/aixfoundry/gotorch"

	"github.com/aixfoundry/goyolo"
	"github.com/aixfoundry/goyolo/cmd/internal/reg"
	"github.com/aixfoundry/goyolo/v2"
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

var darknetLegacy = map[string]bool{"v1": true, "v2": true}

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
	labels := flag.String("labels", "", "YOLO labels dir (images' stems + .txt): with it, ultralytics-style mAP50/mAP50-95 is computed directly")
	ncFlag := flag.Int("nc", 80, "class count (0 = 80 COCO; nc20 checkpoints pass 20)")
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
	w := *weights
	if stripped, err := stripOptimizerState(w); err != nil {
		fail(err)
	} else if stripped != "" {
		w = stripped // 训练 checkpoint：opt.* 动量条目对推理不可见
	}
	b, err := build(*ncFlag, w)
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

	var imgs []cocoImage
	if *labels != "" && *anns == "" {
		// -labels 口径：直接枚举 images 目录（COCO128 无 instances json）
		entries, err := os.ReadDir(*images)
		if err != nil {
			fail(err)
		}
		for _, e := range entries {
			n := strings.ToLower(e.Name())
			if !e.IsDir() && (strings.HasSuffix(n, ".jpg") || strings.HasSuffix(n, ".jpeg") || strings.HasSuffix(n, ".png")) {
				imgs = append(imgs, cocoImage{FileName: e.Name()})
			}
		}
		sort.Slice(imgs, func(i, j int) bool { return imgs[i].FileName < imgs[j].FileName })
	} else {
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
		imgs = parsed.Images
		sort.Slice(imgs, func(i, j int) bool { return imgs[i].ID < imgs[j].ID })
	}

	var results []cocoResult
	var mapImgs []goyolo.MAPImage // -labels 口径的逐图评估输入
	var inferTotal time.Duration
	evaluated := 0
	for _, img := range imgs {
		path := filepath.Join(*images, img.FileName)
		if _, err := os.Stat(path); err != nil {
			continue // subset run: only downloaded images are evaluated
		}
		var x *gotorch.Tensor[float32]
		var lb goyolo.Letterbox
		if darknetLegacy[key] {
			// darknet v1/v2 训练口径 = 直接 resize 到模型尺寸（无
			// letterbox pad）：坐标映射为源→模型线性缩放
			src, err := goyolo.LoadImageStretch(path, *imgSize, *imgSize)
			if err != nil {
				fail(fmt.Errorf("%s: %w", img.FileName, err))
			}
			x = src
			f, err2 := os.Open(path)
			if err2 != nil {
				fail(err2)
			}
			cfgImg, _, err2 := image.DecodeConfig(f)
			f.Close()
			if err2 != nil {
				fail(err2)
			}
			lb = goyolo.Letterbox{SourceW: cfgImg.Width, SourceH: cfgImg.Height,
				ModelW: *imgSize, ModelH: *imgSize,
				Gain: min(float64(*imgSize)/float64(cfgImg.Width), float64(*imgSize)/float64(cfgImg.Height)),
				PadX: 0, PadY: 0}
		} else {
			var err error
			x, lb, err = goyolo.LoadImageTensor(path, *imgSize)
			if err != nil {
				fail(fmt.Errorf("%s: %w", img.FileName, err))
			}
		}
		t0 := time.Now()
		y, err := m.Forward(x)
		if err != nil {
			fail(fmt.Errorf("%s: %w", img.FileName, err))
		}
		inferTotal += time.Since(t0)
		var dets []goyolo.Det
		if key == "v2" {
			// darknet legacy decode：stretch resize 口径，源尺寸=图像实际尺寸
			dd := v2.DecodeRegion(y, *conf, lb.SourceW, lb.SourceH)
			for _, e := range dd {
				dets = append(dets, goyolo.Det{
					Class: e.Class, Score: float32(e.Score),
					X1: float32(e.X - e.W/2), Y1: float32(e.Y - e.H/2),
					X2: float32(e.X + e.W/2), Y2: float32(e.Y + e.H/2),
				})
			}
		} else {
			var err error
			dets, err = reg.Decode(key, b.M, y, *ncFlag, *conf, *iou)
			if err != nil {
				fail(err)
			}
		}
		mi := goyolo.MAPImage{W: float64(lb.SourceW), H: float64(lb.SourceH)}
		if *labels != "" {
			lbl, err := loadYoloLabels(filepath.Join(*labels, strings.TrimSuffix(img.FileName, filepath.Ext(img.FileName))+".txt"))
			if err != nil {
				fail(err)
			}
			mi.Labels = lbl
		}
		for _, d := range dets {
			x1, y1, x2, y2 := lb.ScaleRect(d)
			results = append(results, cocoResult{
				ImageID:    img.ID,
				CategoryID: coco91[d.Class],
				BBox:       []float64{x1, y1, x2 - x1, y2 - y1},
				Score:      float64(d.Score),
			})
			if *labels != "" {
				mi.Dets = append(mi.Dets, goyolo.MAPDet{Cls: d.Class, Score: d.Score, X1: x1, Y1: y1, X2: x2, Y2: y2})
			}
		}
		if *labels != "" {
			mapImgs = append(mapImgs, mi)
		}
		evaluated++
		if evaluated%50 == 0 {
			fmt.Printf("%d evaluated, %v/img\n", evaluated, inferTotal/time.Duration(evaluated))
		}
	}
	if *labels != "" {
		s := goyolo.EvaluateMAP(mapImgs)
		fmt.Printf("MAP nc=%d images=%d dets=%d labels=%d mAP50 %.4f mAP50-95 %.4f\n",
			s.NC, s.NImages, s.NDets, s.NLabels, s.MAP50, s.MAP5095)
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

// loadYoloLabels parses one ultralytics-convention label file (cls cx cy w h
// normalized rows); a missing file is a background image (zero labels).
func loadYoloLabels(path string) ([]goyolo.MAPLabel, error) {
	buf, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}
	var out []goyolo.MAPLabel
	for _, line := range strings.Split(strings.TrimSpace(string(buf)), "\n") {
		f := strings.Fields(line)
		if len(f) != 5 {
			continue
		}
		c, err := strconv.Atoi(f[0])
		if err != nil {
			return nil, fmt.Errorf("%s: %w", path, err)
		}
		v := make([]float64, 4)
		for i := range 4 {
			if v[i], err = strconv.ParseFloat(f[i+1], 64); err != nil {
				return nil, fmt.Errorf("%s: %w", path, err)
			}
		}
		out = append(out, goyolo.MAPLabel{Cls: c, X: v[0], Y: v[1], W: v[2], H: v[3]})
	}
	return out, nil
}

// stripOptimizerState detects a training checkpoint (opt.* momentum entries
// + layout marker) and writes a model-only copy next to it; plain weight
// files return "". eval 只读模型张量，优化器状态键会让严格装载拒绝。
func stripOptimizerState(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	// safetensors 头：前 8 字节小端长度 + JSON
	var n uint64
	if err := binary.Read(f, binary.LittleEndian, &n); err != nil {
		return "", err
	}
	if n > 1<<24 {
		return "", fmt.Errorf("%s: safetensors header too large", path)
	}
	header := make([]byte, n)
	if _, err := io.ReadFull(f, header); err != nil {
		return "", err
	}
	if !bytes.Contains(header, []byte(`"opt.`)) {
		return "", nil
	}
	st, err := goyolo.LoadSafetensorsFile[float32](path)
	if err != nil {
		return "", err
	}
	entries := map[string]any{}
	for k, v := range st {
		if strings.HasPrefix(k, "opt.") || k == "opt.layout" {
			continue
		}
		entries[k] = v
	}
	out := path + ".modelonly.safetensors"
	g, err := os.Create(out)
	if err != nil {
		return "", err
	}
	defer g.Close()
	if err := gotorch.SaveST(g, entries); err != nil {
		return "", err
	}
	return out, nil
}
