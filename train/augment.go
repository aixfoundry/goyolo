package train

import (
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"math"
	"math/rand"
	"os"

	"github.com/aixfoundry/gotorch"

	xdraw "golang.org/x/image/draw"
)

// Ultralytics-default train augmentation (ultralytics v8.4.x data/augment.py,
// cfg/default.yaml): 4-image mosaic (Mosaic, p 1.0), random affine scale
// 0.5 / translate 0.1 with 114-gray border (RandomPerspective, the
// degrees/shear/perspective terms are 0 by default), HSV jitter
// h 0.015 / s 0.7 / v 0.4 (RandomHSV), vertical flip 0.0. Horizontal flip
// lives in Dataset.Batch (RandomFlip p 0.5). close_mosaic=10 semantics:
// mosaic switches off once the remaining epochs (current one included) drop
// to the close count — engine/trainer.py "epoch == epochs - close_mosaic";
// a run of exactly close_mosaic epochs therefore trains mosaic-free (pass
// Config.CloseMosaic < 0 to keep mosaic on throughout).

// patch is one aspect-fit image tile (the ultralytics train-mode
// load_image resize: longest side to imgsz, aspect kept, no padding).
type patch struct {
	img *image.RGBA
}

func (p patch) w() int { return p.img.Bounds().Dx() }
func (p patch) h() int { return p.img.Bounds().Dy() }

// xyxyBox is a detection box in the absolute pixel coordinates of its
// canvas (mosaic/affine bookkeeping space; normalized at the end).
type xyxyBox struct {
	cls            float32
	x1, y1, x2, y2 float32
}

// patchCacheLimit bounds the decoded-patch RAM cache; mosaic reads three
// extra images per slot, so re-decoding would dominate the data pipeline.
// shortcut: full-map clear at the limit (no LRU), fine up to a few thousand
// tiles at ~1 MB each — revisit if large datasets train on small RAM.
const patchCacheLimit = 256

// loadPatch decodes a sample image and aspect-fits it to imgsz, with a
// bounded RAM cache of decoded patches.
func (d *Dataset) loadPatch(s Sample, imgsz int) (patch, error) {
	d.patchMu.Lock()
	if p, ok := d.patchCache[s.ImagePath]; ok {
		d.patchMu.Unlock()
		return p, nil
	}
	d.patchMu.Unlock()
	f, err := os.Open(s.ImagePath)
	if err != nil {
		return patch{}, fmt.Errorf("goyolo/train: open %s: %w", s.ImagePath, err)
	}
	defer f.Close()
	src, _, err := image.Decode(f)
	if err != nil {
		gotorchDebugWarn(s.ImagePath, err)
		return patch{}, fmt.Errorf("goyolo/train: decode %s: %w", s.ImagePath, err)
	}
	sb := src.Bounds()
	gain := min(float64(imgsz)/float64(sb.Dx()), float64(imgsz)/float64(sb.Dy()))
	nw := max(int(math.Round(float64(sb.Dx())*gain)), 1)
	nh := max(int(math.Round(float64(sb.Dy())*gain)), 1)
	dst := image.NewRGBA(image.Rect(0, 0, nw, nh))
	// draw.ApproxBiLinear keeps CPU resize cheap; same kernel the letterbox
	// path uses (cv2 INTER_LINEAR differs, shifting real-image scores ~0.01).
	xdraw.ApproxBiLinear.Scale(dst, dst.Bounds(), src, sb, xdraw.Over, nil)
	p := patch{img: dst}
	d.patchMu.Lock()
	if len(d.patchCache) >= patchCacheLimit {
		d.patchCache = map[string]patch{}
	}
	d.patchCache[s.ImagePath] = p
	d.patchMu.Unlock()
	return p, nil
}

// gotorchDebugWarn writes one bad-image WARN on the unified sink.
func gotorchDebugWarn(path string, err error) {
	fmt.Fprintf(gotorch.DebugSink(), "WARN dataset path=%s decode_err=%v\n", path, err)
}

// mosaic composes the base patch with three random samples on a
// 2·imgsz canvas at a random center (official Mosaic n=4) and returns the
// canvas plus labels shifted into canvas pixels.
func (d *Dataset) mosaic(base patch, s Sample, imgsz int, rng *rand.Rand) (*image.RGBA, []xyxyBox, error) {
	ps := [4]patch{base, {}, {}, {}}
	tg := [4][]Target{s.Targets, {}, {}, {}}
	for i := 1; i < 4; i++ { // official get_indexes: randint(0, len-1) inclusive
		j := rng.Intn(len(d.Samples))
		p, err := d.loadPatch(d.Samples[j], imgsz)
		if err != nil {
			return nil, nil, err
		}
		ps[i], tg[i] = p, d.Samples[j].Targets
	}
	// official get_params: yc,xc = int(uniform(-border, 2·imgsz+border)) with
	// border = −imgsz/2 → uniform(imgsz/2, 3·imgsz/2), yc drawn first
	yc := int(float64(imgsz)/2 + rng.Float64()*float64(imgsz))
	xc := int(float64(imgsz)/2 + rng.Float64()*float64(imgsz))
	canvas, boxes := mosaicCanvas(ps, tg, imgsz, yc, xc)
	return canvas, boxes, nil
}

// mosaicCanvas is the deterministic mosaic layout (official Mosaic.get_params
// n=4 quadrant table): paste each patch at its canvas window and shift its
// labels by the paste pad, clipping away boxes that leave the canvas.
func mosaicCanvas(ps [4]patch, tg [4][]Target, imgsz, yc, xc int) (*image.RGBA, []xyxyBox) {
	S := 2 * imgsz
	canvas := image.NewRGBA(image.Rect(0, 0, S, S))
	fillGray(canvas, 114)
	var boxes []xyxyBox
	for i := range 4 {
		w, h := ps[i].w(), ps[i].h()
		var x1a, y1a, x2a, y2a, x1b, y1b int
		switch i {
		case 0: // top left
			x1a, y1a, x2a, y2a = max(xc-w, 0), max(yc-h, 0), xc, yc
			x1b, y1b = w-(x2a-x1a), h-(y2a-y1a)
		case 1: // top right
			x1a, y1a, x2a, y2a = xc, max(yc-h, 0), min(xc+w, S), yc
			x1b, y1b = 0, h-(y2a-y1a)
		case 2: // bottom left
			x1a, y1a, x2a, y2a = max(xc-w, 0), yc, xc, min(S, yc+h)
			x1b, y1b = w-(x2a-x1a), 0
		case 3: // bottom right
			x1a, y1a, x2a, y2a = xc, yc, min(xc+w, S), min(S, yc+h)
			x1b, y1b = 0, 0
		}
		padw, padh := x1a-x1b, y1a-y1b
		for y := y1a; y < y2a; y++ {
			da := canvas.PixOffset(x1a, y)
			db := ps[i].img.PixOffset(x1b, y1b+(y-y1a))
			copy(canvas.Pix[da:da+(x2a-x1a)*4], ps[i].img.Pix[db:db+(x2a-x1a)*4])
		}
		for _, t := range tg[i] {
			b := xyxyBox{
				cls: t.Cls,
				x1:  float32(t.X-t.W/2)*float32(w) + float32(padw),
				y1:  float32(t.Y-t.H/2)*float32(h) + float32(padh),
				x2:  float32(t.X+t.W/2)*float32(w) + float32(padw),
				y2:  float32(t.Y+t.H/2)*float32(h) + float32(padh),
			}
			b.x1 = min(max(b.x1, 0), float32(S))
			b.y1 = min(max(b.y1, 0), float32(S))
			b.x2 = min(max(b.x2, 0), float32(S))
			b.y2 = min(max(b.y2, 0), float32(S))
			if b.x2 > b.x1 && b.y2 > b.y1 { // official remove_zero_area_boxes
				boxes = append(boxes, b)
			}
		}
	}
	return canvas, boxes
}

// affine warps canvas into the imgsz×imgsz output: p′ = scale·p +
// (t − scale·center) with t the size-scaled translation and center the
// canvas center — the scale/translate branch of official RandomPerspective
// (degrees/shear/perspective are 0 by default). Bilinear sampling, 114
// border, integer pixel-center convention (identity gains reproduce the
// centered letterbox embed).
func affine(canvas *image.RGBA, imgsz int, scale, tx, ty float64) *image.RGBA {
	out := image.NewRGBA(image.Rect(0, 0, imgsz, imgsz))
	fillGray(out, 114)
	cw, ch := canvas.Bounds().Dx(), canvas.Bounds().Dy()
	ox := tx - scale*float64(cw)/2
	oy := ty - scale*float64(ch)/2
	inv := 1 / scale
	ca := canvas.Pix
	v := func(in bool, off int) float64 {
		if in {
			return float64(ca[off])
		}
		return 114
	}
	for y := range imgsz {
		fy := (float64(y) - oy) * inv
		sy := int(math.Floor(fy))
		dy := fy - float64(sy)
		in0, in1 := sy >= 0 && sy < ch, sy+1 >= 0 && sy+1 < ch
		r0, r1 := sy*cw*4, (sy+1)*cw*4
		for x := range imgsz {
			fx := (float64(x) - ox) * inv
			sx := int(math.Floor(fx))
			dx := fx - float64(sx)
			inx, inx1 := sx >= 0 && sx < cw, sx+1 >= 0 && sx+1 < cw
			base := sx * 4
			w00, w10, w01, w11 := (1-dx)*(1-dy), dx*(1-dy), (1-dx)*dy, dx*dy
			for c := range 3 {
				sum := v(in0 && inx, r0+base+c)*w00 + v(in0 && inx1, r0+base+4+c)*w10 +
					v(in1 && inx, r1+base+c)*w01 + v(in1 && inx1, r1+base+4+c)*w11
				out.Pix[y*imgsz*4+x*4+c] = uint8(min(max(sum+0.5, 0), 255))
			}
		}
	}
	return out
}

// affineTargets maps canvas-pixel boxes through the forward affine — the
// same map the image warp applies (official apply_bboxes corner transform:
// p′ = scale·p + t − scale·center) — then clips to the output and filters
// with the official box_candidates thresholds (wh > 2 px, area ratio > 0.1
// against the pre-warp boxes scaled by the gain).
func affineTargets(boxes []xyxyBox, cw, ch, imgsz int, scale, tx, ty float64) []xyxyBox {
	ox := tx - scale*float64(cw)/2
	oy := ty - scale*float64(ch)/2
	S := float32(imgsz)
	out := make([]xyxyBox, 0, len(boxes))
	for _, b := range boxes {
		mx := func(px float64) float64 { return px*scale + ox }
		my := func(py float64) float64 { return py*scale + oy }
		nx1 := min(max(float32(min(mx(float64(b.x1)), mx(float64(b.x2)))), 0), S)
		nx2 := min(max(float32(max(mx(float64(b.x1)), mx(float64(b.x2)))), 0), S)
		ny1 := min(max(float32(min(my(float64(b.y1)), my(float64(b.y2)))), 0), S)
		ny2 := min(max(float32(max(my(float64(b.y1)), my(float64(b.y2)))), 0), S)
		w2, h2 := nx2-nx1, ny2-ny1
		w1 := (b.x2 - b.x1) * float32(scale)
		h1 := (b.y2 - b.y1) * float32(scale)
		if w2 <= 2 || h2 <= 2 || float64(w2*h2)/(float64(w1*h1)+1e-16) <= 0.1 {
			continue
		}
		out = append(out, xyxyBox{cls: b.cls, x1: nx1, y1: ny1, x2: nx2, y2: ny2})
	}
	return out
}

// applyHSV jitters hue/saturation/value per pixel — the official RandomHSV
// LUT semantics ((h + rH) mod 1, (1+rS)·s, (1+rV)·v, clamped). The torch
// LUT is uint8-quantized; float math here deviates by at most that
// quantization, which an augmentation need not reproduce bit-exactly.
func applyHSV(img *image.RGBA, hg, sg, vg float64, rng *rand.Rand) {
	if hg == 0 && sg == 0 && vg == 0 {
		return
	}
	rh := (2*rng.Float64() - 1) * hg
	rs := (2*rng.Float64() - 1) * sg
	rv := (2*rng.Float64() - 1) * vg
	pix := img.Pix
	for i := 0; i+3 < len(pix); i += 4 {
		h, s, v := rgbHSV(pix[i], pix[i+1], pix[i+2])
		h += rh
		h -= math.Floor(h)
		s = min(s*(1+rs), 1)
		v = min(v*(1+rv), 1)
		pix[i], pix[i+1], pix[i+2] = hsvRGB(h, s, v)
	}
}

// rgbHSV converts one RGB pixel to unit-interval HSV (0 hue for grays).
func rgbHSV(r, g, b uint8) (h, s, v float64) {
	fR, fG, fB := float64(r)/255, float64(g)/255, float64(b)/255
	mx := max(fR, fG, fB)
	mn := min(fR, fG, fB)
	v = mx
	if mx == mn {
		return 0, 0, v
	}
	d := mx - mn
	s = d / mx
	switch mx {
	case fR:
		h = (fG - fB) / d
	case fG:
		h = 2 + (fB-fR)/d
	default:
		h = 4 + (fR-fG)/d
	}
	h /= 6
	if h < 0 {
		h++
	}
	return h, s, v
}

// hsvRGB is the inverse of rgbHSV.
func hsvRGB(h, s, v float64) (uint8, uint8, uint8) {
	i := int(math.Floor(h * 6))
	f := h*6 - float64(i)
	p := v * (1 - s)
	q := v * (1 - f*s)
	t := v * (1 - (1-f)*s)
	var r, g, b float64
	switch ((i % 6) + 6) % 6 {
	case 0:
		r, g, b = v, t, p
	case 1:
		r, g, b = q, v, p
	case 2:
		r, g, b = p, v, t
	case 3:
		r, g, b = p, q, v
	case 4:
		r, g, b = t, p, v
	default:
		r, g, b = v, p, q
	}
	round := func(f float64) uint8 { return uint8(min(max(f*255+0.5, 0), 255)) }
	return round(r), round(g), round(b)
}

// chwFloat converts an RGBA tile to the [3,h,w] RGB/255 float layout.
func chwFloat(m *image.RGBA, w, h int) []float32 {
	out := make([]float32, 3*w*h)
	pix := m.Pix
	for y := range h {
		for x := range w {
			off := y*w*4 + x*4
			out[y*w+x] = float32(pix[off]) / 255
			out[w*h+y*w+x] = float32(pix[off+1]) / 255
			out[2*w*h+y*w+x] = float32(pix[off+2]) / 255
		}
	}
	return out
}

func fillGray(m *image.RGBA, v uint8) {
	b := m.Bounds()
	for y := b.Min.Y; y < b.Max.Y; y++ {
		off := m.PixOffset(b.Min.X, y)
		for x := b.Min.X; x < b.Max.X; x++ {
			m.Pix[off], m.Pix[off+1], m.Pix[off+2], m.Pix[off+3] = v, v, v, 255
			off += 4
		}
	}
}
