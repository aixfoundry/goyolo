package goyolo

import (
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"math"
	"os"

	"golang.org/x/image/draw"

	"github.com/aixfoundry/gotorch"
)

// Letterbox records the mapping between model-input pixels and source-image
// pixels for one LoadImage call.
type Letterbox struct {
	Gain    float64
	PadX    float64 // left padding in model pixels
	PadY    float64 // top padding in model pixels
	ModelW  int
	ModelH  int
	SourceW int
	SourceH int
}

// ScaleRect maps a detection back to source-image pixel coordinates.
func (lb Letterbox) ScaleRect(d Det) (x1, y1, x2, y2 float64) {
	toSrc := func(v, pad float64) float64 { return (v - pad) / lb.Gain }
	x1 = clamp(toSrc(float64(d.X1), lb.PadX), 0, float64(lb.SourceW))
	y1 = clamp(toSrc(float64(d.Y1), lb.PadY), 0, float64(lb.SourceH))
	x2 = clamp(toSrc(float64(d.X2), lb.PadX), 0, float64(lb.SourceW))
	y2 = clamp(toSrc(float64(d.Y2), lb.PadY), 0, float64(lb.SourceH))
	return x1, y1, x2, y2
}

func clamp(v, lo, hi float64) float64 { return min(hi, max(lo, v)) }

// LoadImageTensor decodes an image file, letterboxes it like ultralytics
// predict (fit within imgsz, pad to stride-32 multiples, gray 114) and
// returns the [1,3,H,W] RGB/255 CHW float32 input.
func LoadImageTensor(path string, imgsz int) (*gotorch.Tensor[float32], Letterbox, error) {
	src, err := loadImage(path)
	if err != nil {
		return nil, Letterbox{}, err
	}
	sb := src.Bounds()
	lb := Letterbox{SourceW: sb.Dx(), SourceH: sb.Dy()}
	lb.Gain = min(float64(imgsz)/float64(lb.SourceW), float64(imgsz)/float64(lb.SourceH))
	nw, nh := round(float64(lb.SourceW)*lb.Gain), round(float64(lb.SourceH)*lb.Gain)
	// auto=True pads only the stride-32 remainder, matching ultralytics.
	lb.ModelW = nw + (imgsz-nw)%32
	lb.ModelH = nh + (imgsz-nh)%32
	lb.PadX = float64(lb.ModelW-nw) / 2
	lb.PadY = float64(lb.ModelH-nh) / 2

	model := image.NewRGBA(image.Rect(0, 0, lb.ModelW, lb.ModelH))
	fillGray(model, 114)
	// draw.ApproxBiLinear keeps CPU resize cheap; the resize kernel differs
	// from cv2 INTER_LINEAR, which shifts real-image scores by ~0.01.
	draw.ApproxBiLinear.Scale(model, image.Rect(int(lb.PadX), int(lb.PadY), int(lb.PadX)+nw, int(lb.PadY)+nh), src, sb, draw.Over, nil)

	t, err := chwTensor(model, lb.ModelW, lb.ModelH)
	if err != nil {
		return nil, Letterbox{}, err
	}
	return t, lb, nil
}

// LoadImageSquare letterboxes like the training pipeline: fit within imgsz
// and pad to a square imgsz×imgsz canvas (gray 114) — the semantics the
// training target mapping assumes. Returns the [1,3,imgsz,imgsz] RGB/255
// CHW input.
func LoadImageSquare(path string, imgsz int) (*gotorch.Tensor[float32], Letterbox, error) {
	src, err := loadImage(path)
	if err != nil {
		return nil, Letterbox{}, err
	}
	sb := src.Bounds()
	lb := Letterbox{SourceW: sb.Dx(), SourceH: sb.Dy(), ModelW: imgsz, ModelH: imgsz}
	lb.Gain = min(float64(imgsz)/float64(lb.SourceW), float64(imgsz)/float64(lb.SourceH))
	nw, nh := round(float64(lb.SourceW)*lb.Gain), round(float64(lb.SourceH)*lb.Gain)
	lb.PadX = float64(imgsz-nw) / 2
	lb.PadY = float64(imgsz-nh) / 2

	model := image.NewRGBA(image.Rect(0, 0, imgsz, imgsz))
	fillGray(model, 114)
	draw.ApproxBiLinear.Scale(model, image.Rect(int(lb.PadX), int(lb.PadY), int(lb.PadX)+nw, int(lb.PadY)+nh),
		src, sb, draw.Over, nil)
	t, err := chwTensor(model, imgsz, imgsz)
	return t, lb, err
}

// LoadImageStretch decodes an image and stretches it to exactly w×h like
// darknet's detector test (resize_image, no letterbox), returning the
// [1,3,H,W] RGB/255 CHW input.
func LoadImageStretch(path string, w, h int) (*gotorch.Tensor[float32], error) {
	src, err := loadImage(path)
	if err != nil {
		return nil, err
	}
	dst := image.NewRGBA(image.Rect(0, 0, w, h))
	draw.BiLinear.Scale(dst, dst.Bounds(), src, src.Bounds(), draw.Over, nil)
	return chwTensor(dst, w, h)
}

func chwTensor(m *image.RGBA, w, h int) (*gotorch.Tensor[float32], error) {
	plane := func(c int) []float32 {
		buf := make([]float32, w*h)
		for y := range h {
			for x := range w {
				off := m.PixOffset(x, y)
				buf[y*w+x] = float32(m.Pix[off+c]) / 255
			}
		}
		return buf
	}
	chw := append(plane(0), append(plane(1), plane(2)...)...)
	return gotorch.New(chw, 1, 3, h, w)
}

func round(v float64) int { return int(math.Round(v)) }

func loadImage(path string) (image.Image, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("goyolo: open image: %w", err)
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	if err != nil {
		return nil, fmt.Errorf("goyolo: decode image: %w", err)
	}
	return img, nil
}

func fillGray(m *image.RGBA, v uint8) {
	b := m.Bounds()
	for y := b.Min.Y; y < b.Max.Y; y++ {
		for x := b.Min.X; x < b.Max.X; x++ {
			off := m.PixOffset(x, y)
			m.Pix[off], m.Pix[off+1], m.Pix[off+2], m.Pix[off+3] = v, v, v, 255
		}
	}
}

// LoadImageLetterbox decodes an image and letterboxes it to exactly w×h
// like darknet's detector test (letterbox_image: aspect-fit embed centered
// on gray .5, then resize_image's edge-aligned two-pass bilinear — no
// half-pixel center correction), returning the [1,3,H,W] RGB/255 CHW input.
func LoadImageLetterbox(path string, w, h int) (*gotorch.Tensor[float32], error) {
	src, err := loadImage(path)
	if err != nil {
		return nil, err
	}
	sb := src.Bounds()
	sw, sh := sb.Dx(), sb.Dy()
	nw, nh := sw, sh
	if float64(w)/float64(sw) < float64(h)/float64(sh) {
		nw, nh = w, sh*w/sw
	} else {
		nh, nw = h, sw*h/sh
	}
	plane := func(c int) func(x, y int) float32 {
		return func(x, y int) float32 {
			r, g, b, _ := src.At(sb.Min.X+x, sb.Min.Y+y).RGBA()
			return float32([]uint32{r, g, b}[c]>>8) / 255
		}
	}
	// pass 1: horizontal into [nw, sh]; pass 2: vertical into [nw, nh]
	ws, hs := float32(sw-1)/float32(nw-1), float32(sh-1)/float32(nh-1)
	part := make([]float32, nw*sh*3)
	for c := range 3 {
		get := plane(c)
		for y := range sh {
			for x := 0; x < nw; x++ {
				var v float32
				if x == nw-1 {
					v = get(sw-1, y)
				} else {
					sx := float32(x) * ws
					ix := int(sx)
					dx := sx - float32(ix)
					v = (1-dx)*get(ix, y) + dx*get(ix+1, y)
				}
				part[(c*sh+y)*nw+x] = v
			}
		}
	}
	out := make([]float32, 3*w*h)
	for c := range 3 {
		for y := range h {
			for x := range w {
				out[(c*h+y)*w+x] = 0.5 // letterbox_image pads gray .5
			}
		}
		for y := 0; y < nh; y++ {
			sy := float32(y) * hs
			iy := int(sy)
			dy := sy - float32(iy)
			// nw 列之外无有效数据（letterbox 灰边由上面的 0.5 填充承担）
			for x := 0; x < nw; x++ {
				out[(c*h+y)*w+x] = (1 - dy) * part[(c*sh+iy)*nw+x]
			}
			if y == nh-1 {
				continue
			}
			for x := 0; x < nw; x++ {
				out[(c*h+y)*w+x] += dy * part[(c*sh+iy+1)*nw+x]
			}
		}
	}
	// embed centered: darknet writes the resized block at ((w-nw)/2, (h-nh)/2)
	ox, oy := (w-nw)/2, (h-nh)/2
	final := make([]float32, 3*w*h)
	for c := range 3 {
		for y := range h {
			for x := range w {
				final[(c*h+y)*w+x] = 0.5 // letterbox_image pads gray .5
			}
		}
		for y := 0; y < nh; y++ {
			copy(final[(c*h+oy+y)*w+ox:], out[(c*h+y)*w+ox:(c*h+y)*w+ox+nw])
		}
	}
	return gotorch.New(final, 1, 3, h, w)
}
