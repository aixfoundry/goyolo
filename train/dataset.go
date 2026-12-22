package train

import (
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/aixfoundry/gotorch"

	"github.com/aixfoundry/goyolo"
)

// Dataset is a YOLO-format detection dataset: root/images/*.{jpg,png} with
// matching root/labels/<name>.txt files ("cls x y w h" normalized xywh per
// line, the ultralytics label convention).
type Dataset struct {
	Root  string
	ImgSz int
	// one entry per image: original-image normalized xywh targets
	Samples []Sample
}

// Sample is one image and its ground-truth objects.
type Sample struct {
	ImagePath string
	Targets   []Target
}

// LoadYoloDataset reads the images/ + labels/ pair under root. Images
// without a label file (or with an empty one) are kept as pure-background
// samples — the loss handles an empty target list (zero foreground).
func LoadYoloDataset(root string, imgSz int) (*Dataset, error) {
	imgDir := filepath.Join(root, "images")
	entries, err := os.ReadDir(imgDir)
	if err != nil {
		return nil, fmt.Errorf("goyolo/train: read %s: %w", imgDir, err)
	}
	d := &Dataset{Root: root, ImgSz: imgSz}
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		name := e.Name()
		lower := strings.ToLower(name)
		if !strings.HasSuffix(lower, ".jpg") && !strings.HasSuffix(lower, ".jpeg") &&
			!strings.HasSuffix(lower, ".png") {
			continue
		}
		base := strings.TrimSuffix(name, filepath.Ext(name))
		sample := Sample{ImagePath: filepath.Join(imgDir, name)}
		if raw, err := os.ReadFile(filepath.Join(root, "labels", base+".txt")); err == nil {
			for _, line := range strings.Split(string(raw), "\n") {
				f := strings.Fields(strings.TrimSpace(line))
				if len(f) < 5 {
					continue
				}
				var v [5]float64
				ok := true
				for i := range 5 {
					if v[i], err = parseFloat(f[i]); err != nil {
						ok = false
						break
					}
				}
				if !ok {
					continue
				}
				sample.Targets = append(sample.Targets, Target{
					Cls: float32(v[0]),
					X:   float32(v[1]), Y: float32(v[2]),
					W: float32(v[3]), H: float32(v[4]),
				})
			}
		}
		d.Samples = append(d.Samples, sample)
	}
	if len(d.Samples) == 0 {
		return nil, fmt.Errorf("goyolo/train: no images under %s", imgDir)
	}
	sort.Slice(d.Samples, func(i, j int) bool {
		return d.Samples[i].ImagePath < d.Samples[j].ImagePath
	})
	return d, nil
}

func parseFloat(s string) (float64, error) {
	var v float64
	_, err := fmt.Sscanf(s, "%g", &v)
	return v, err
}

// LetterboxTargets maps targets from original-image normalized xywh into
// letterboxed-model-pixel normalized xywh — the space the loss preprocess
// multiplies by imgsz: centers and sizes scale by the letterbox gain and
// shift by the pad.
func LetterboxTargets(ts []Target, lb goyolo.Letterbox) []Target {
	out := make([]Target, len(ts))
	w, h := float32(lb.SourceW), float32(lb.SourceH)
	gain, padx, pady := float32(lb.Gain), float32(lb.PadX), float32(lb.PadY)
	for i, t := range ts {
		cx := t.X*w*gain + padx
		cy := t.Y*h*gain + pady
		out[i] = Target{
			Cls: t.Cls,
			X:   cx / float32(lb.ModelW),
			Y:   cy / float32(lb.ModelH),
			W:   t.W * w * gain / float32(lb.ModelW),
			H:   t.H * h * gain / float32(lb.ModelH),
		}
	}
	return out
}

// BatchOptions carries the per-batch knobs.
type BatchOptions struct {
	FlipP float64 // horizontal flip probability per image (0 disables)
	Seed  int64
}

// Batch builds one training batch: the stacked [B,3,imgsz,imgsz] letterboxed
// input and per-image targets in the letterboxed-pixel normalized space the
// loss expects.
func (d *Dataset) Batch(idx []int, opt BatchOptions) (*gotorch.Tensor[float32], [][]Target, error) {
	rng := rand.New(rand.NewSource(opt.Seed))
	n := d.ImgSz
	flat := make([]float32, 0, len(idx)*3*n*n)
	batches := make([][]Target, 0, len(idx))
	for _, i := range idx {
		if i < 0 || i >= len(d.Samples) {
			return nil, nil, fmt.Errorf("goyolo/train: index %d out of range", i)
		}
		s := d.Samples[i]
		x, lb, err := goyolo.LoadImageSquare(s.ImagePath, n)
		if err != nil {
			return nil, nil, fmt.Errorf("goyolo/train: %s: %w", s.ImagePath, err)
		}
		data := x.Data()
		flip := opt.FlipP > 0 && rng.Float64() < opt.FlipP
		if flip { // CHW: reverse the W dim of every (c, h) row
			for c := range 3 {
				for y := range n {
					row := data[(c*n*n)+y*n : (c*n*n)+y*n+n]
					for l, r := 0, n-1; l < r; l, r = l+1, r-1 {
						row[l], row[r] = row[r], row[l]
					}
				}
			}
		}
		flat = append(flat, data...)
		ts := LetterboxTargets(s.Targets, lb)
		if flip { // horizontal flip mirrors x centers
			for j := range ts {
				ts[j].X = 1 - ts[j].X
			}
		}
		batches = append(batches, ts)
	}
	x, err := gotorch.TensorFrom(flat, []int{len(batches), 3, n, n})
	if err != nil {
		return nil, nil, err
	}
	return x, batches, nil
}
