package train

import (
	"fmt"
	"image"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"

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

	// decoded-patch cache (mosaic reads three extra images per slot);
	// guarded by patchMu, bounded by patchCacheLimit
	patchMu    sync.Mutex
	patchCache map[string]patch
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
	d := &Dataset{Root: root, ImgSz: imgSz, patchCache: map[string]patch{}}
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
					warnLoad(sample.ImagePath, line, "unparsable label line")
					continue
				}
				sample.Targets = append(sample.Targets, Target{
					Cls: float32(v[0]),
					X:   float32(v[1]), Y: float32(v[2]),
					W: float32(v[3]), H: float32(v[4]),
				})
			}
			if len(sample.Targets) == 0 {
				warnLoad(sample.ImagePath, "", "empty labels (kept as background)")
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

// warnLoad writes one dataset-load WARN on the unified sink (bad image /
// empty label diagnosis; load continues — skip noise stays out of the
// error channel).
func warnLoad(path, line, why string) {
	fmt.Fprintf(gotorch.DebugSink(), "WARN dataset path=%s why=%q line=%q\n", path, why, line)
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

// BatchOptions carries the per-batch knobs (raw values: 0 disables each
// augmentation; the official-default application lives in Trainer.Fit,
// which passes its Config defaults here).
type BatchOptions struct {
	FlipP     float64 // horizontal flip probability per image (0 disables)
	FlipUDP   float64 // vertical flip probability per image (0 disables)
	MosaicP   float64 // 4-image mosaic probability (0 disables)
	Scale     float64 // random affine scale gain ± (0 = identity)
	Translate float64 // random affine translation fraction ± of imgsz (0 = identity)
	HSVH      float64 // hue jitter gain (0 disables)
	HSVS      float64 // saturation jitter gain (0 disables)
	HSVV      float64 // value jitter gain (0 disables)
	Seed      int64
}

// Batch builds one training batch: the stacked [B,3,imgsz,imgsz] input and
// per-image targets in the imgsz-pixel normalized space the loss expects.
// Pipeline per slot (ultralytics v8_transforms order): mosaic → affine
// scale/translate (114 border) → HSV → vertical flip → horizontal flip.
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
		// mosaic roll always consumes a draw (official random.uniform(0,1))
		base, err := d.loadPatch(s, n)
		if err != nil {
			return nil, nil, err
		}
		var img *image.RGBA
		var boxes []xyxyBox
		if opt.MosaicP > 0 && rng.Float64() < opt.MosaicP {
			img, boxes, err = d.mosaic(base, s, n, rng)
			if err != nil {
				return nil, nil, err
			}
		} else {
			img = base.img
			boxes = pixelTargets(s.Targets, base.w(), base.h())
		}
		// affine: scale then size-scaled translation, official draw order
		scale := 1 + (2*rng.Float64()-1)*opt.Scale
		tx := (0.5 + (2*rng.Float64()-1)*opt.Translate) * float64(n)
		ty := (0.5 + (2*rng.Float64()-1)*opt.Translate) * float64(n)
		cw, ch := img.Bounds().Dx(), img.Bounds().Dy()
		img = affine(img, n, scale, tx, ty)
		boxes = affineTargets(boxes, cw, ch, n, scale, tx, ty)
		applyHSV(img, opt.HSVH, opt.HSVS, opt.HSVV, rng)
		data := chwFloat(img, n, n)
		flipUD := opt.FlipUDP > 0 && rng.Float64() < opt.FlipUDP
		if flipUD { // CHW: reverse the H dim
			for c := range 3 {
				for l, r := 0, n-1; l < r; l, r = l+1, r-1 {
					top, bot := data[(c*n*n)+l*n:(c*n*n)+l*n+n], data[(c*n*n)+r*n:(c*n*n)+r*n+n]
					for x := range n {
						top[x], bot[x] = bot[x], top[x]
					}
				}
			}
		}
		flipLR := opt.FlipP > 0 && rng.Float64() < opt.FlipP
		if flipLR { // CHW: reverse the W dim of every (c, h) row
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
		ts := normBoxes(boxes, n)
		if flipUD { // vertical flip mirrors y centers
			for j := range ts {
				ts[j].Y = 1 - ts[j].Y
			}
		}
		if flipLR { // horizontal flip mirrors x centers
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

// pixelTargets converts normalized xywh targets (center form) into
// canvas-pixel xyxy.
func pixelTargets(ts []Target, w, h int) []xyxyBox {
	out := make([]xyxyBox, len(ts))
	for i, t := range ts {
		out[i] = xyxyBox{
			cls: t.Cls,
			x1:  float32((t.X - t.W/2) * float32(w)),
			y1:  float32((t.Y - t.H/2) * float32(h)),
			x2:  float32((t.X + t.W/2) * float32(w)),
			y2:  float32((t.Y + t.H/2) * float32(h)),
		}
	}
	return out
}

// normBoxes is the inverse of pixelTargets (the loss target space).
func normBoxes(boxes []xyxyBox, sz int) []Target {
	out := make([]Target, len(boxes))
	for i, b := range boxes {
		out[i] = Target{
			Cls: b.cls,
			X:   (b.x1 + b.x2) / 2 / float32(sz),
			Y:   (b.y1 + b.y2) / 2 / float32(sz),
			W:   (b.x2 - b.x1) / float32(sz),
			H:   (b.y2 - b.y1) / float32(sz),
		}
	}
	return out
}
