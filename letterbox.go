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

	plane := func(c int) []float32 {
		buf := make([]float32, lb.ModelW*lb.ModelH)
		for y := range lb.ModelH {
			for x := range lb.ModelW {
				off := model.PixOffset(x, y)
				buf[y*lb.ModelW+x] = float32(model.Pix[off+c]) / 255
			}
		}
		return buf
	}
	chw := append(plane(0), append(plane(1), plane(2)...)...)
	t, err := gotorch.New(chw, 1, 3, lb.ModelH, lb.ModelW)
	if err != nil {
		return nil, Letterbox{}, err
	}
	return t, lb, nil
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
