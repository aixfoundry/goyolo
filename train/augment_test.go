package train

import (
	"image"
	"image/color"
	"image/png"
	"math/rand"
	"os"
	"path/filepath"
	"testing"
)

// solidPatch writes one solid-color PNG (imgsz×imgsz) with a single centered
// label box and returns the decoded patch plus its targets.
func solidPatch(t *testing.T, dir, name string, sz int, c color.RGBA) (patch, []Target) {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, sz, sz))
	for y := range sz {
		for x := range sz {
			img.Set(x, y, c)
		}
	}
	f, err := os.Create(filepath.Join(dir, name+".png"))
	if err != nil {
		t.Fatal(err)
	}
	if err := png.Encode(f, img); err != nil {
		t.Fatal(err)
	}
	f.Close()
	// centered half-size box in normalized xywh
	tg := []Target{{Cls: 1, X: 0.5, Y: 0.5, W: 0.5, H: 0.5}}
	return patch{img: img}, tg
}

// TestMosaicLayout pins the official n=4 quadrant table: with the mosaic
// center at (imgsz, imgsz) four full-size patches tile the 2·imgsz canvas
// exactly, and each label shifts into its quadrant.
func TestMosaicLayout(t *testing.T) {
	const sz = 64
	dir := t.TempDir()
	colors := [4]color.RGBA{
		{255, 0, 0, 255}, {0, 255, 0, 255}, {0, 0, 255, 255}, {255, 255, 0, 255},
	}
	var ps [4]patch
	var tg [4][]Target
	for i, c := range colors {
		p, g := solidPatch(t, dir, string(rune('a'+i)), sz, c)
		ps[i], tg[i] = p, g
	}
	S := 2 * sz
	canvas, boxes := mosaicCanvas(ps, tg, sz, sz, sz)
	if got := canvas.Bounds(); got.Dx() != S || got.Dy() != S {
		t.Fatalf("canvas %v, want %dx%d", got, S, S)
	}
	at := func(x, y int) color.RGBA {
		r, g, b, _ := canvas.At(x, y).RGBA()
		return color.RGBA{uint8(r >> 8), uint8(g >> 8), uint8(b >> 8), 255}
	}
	// one probe deep inside each quadrant (top-left, top-right, bottom-left, bottom-right)
	probes := [4][2]int{{8, 8}, {S - 9, 8}, {8, S - 9}, {S - 9, S - 9}}
	for i, pr := range probes {
		if got := at(pr[0], pr[1]); got != colors[i] {
			t.Errorf("quadrant %d at %v: got %v, want %v", i, pr, got, colors[i])
		}
	}
	// the four quadrant seams meet at the center: the crossing pixels must
	// be covered by patches, not by the 114 border fill
	if got := at(sz-1, sz-1); got != colors[0] {
		t.Errorf("seam pixel not covered: %v", got)
	}
	if len(boxes) != 4 {
		t.Fatalf("%d boxes, want 4", len(boxes))
	}
	for i, b := range boxes { // patch box = half-size centered → quadrant-centered on canvas
		cx := float32(b.x1+b.x2) / 2
		cy := float32(b.y1+b.y2) / 2
		qx, qy := sz*(i%2), sz*(i/2) // quadrant origin
		if cx != float32(qx+sz/2) || cy != float32(qy+sz/2) {
			t.Errorf("box %d center (%.0f,%.0f), want (%d,%d)", i, cx, cy, qx+sz/2, qy+sz/2)
		}
	}
}

// TestAffineIdentityLetterbox pins the identity-gain affine as the centered
// letterbox embed: a 320×240 canvas warped into 320×320 leaves 114-gray
// bars top and bottom (40 rows each) and the content untouched.
func TestAffineIdentityLetterbox(t *testing.T) {
	const w, h, sz = 320, 240, 320
	red := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			red.Set(x, y, color.RGBA{200, 10, 10, 255})
		}
	}
	// identity gains: scale 1, tx/ty at size/2 → ox=0, oy=(sz−h)/2 = 40
	out := affine(red, sz, 1, float64(sz)/2, float64(sz)/2)
	at := func(x, y int) (uint8, uint8, uint8) {
		off := out.PixOffset(x, y)
		return out.Pix[off], out.Pix[off+1], out.Pix[off+2]
	}
	if r, g, b := at(160, 120); r != 200 || g != 10 || b != 10 {
		t.Errorf("content pixel changed: %d %d %d", r, g, b)
	}
	if r, g, b := at(160, 20); r != 114 || g != 114 || b != 114 {
		t.Errorf("top bar not 114: %d %d %d", r, g, b)
	}
	if r, g, b := at(160, 300); r != 114 || g != 114 || b != 114 {
		t.Errorf("bottom bar not 114: %d %d %d", r, g, b)
	}
}

// TestAffineTargets pins the corner mapping and the box_candidates filter:
// a 0.5-scale warp about the center doubles canvas distances; boxes that
// fall below 2 px after clipping drop out.
func TestAffineTargets(t *testing.T) {
	const sz = 320
	boxes := []xyxyBox{
		{cls: 0, x1: 100, y1: 100, x2: 200, y2: 200}, // center-ish, survives
		{cls: 1, x1: 10, y1: 10, x2: 12, y2: 12},     // 2px box → w2 = 4 at 0.5 scale... tiny after candidates
	}
	// scale 0.5 about the 320² canvas: ox = 160 − 0.5·160 = 80; src→dst = 0.5·p + 80
	got := affineTargets(boxes, sz, sz, sz, 0.5, 160, 160)
	if len(got) != 1 {
		t.Fatalf("%d boxes survive, want 1 (tiny box rejected): %+v", len(got), got)
	}
	b := got[0]
	if b.x1 != 130 || b.y1 != 130 || b.x2 != 180 || b.y2 != 180 {
		t.Errorf("mapped box (%g,%g,%g,%g), want (130,130,180,180)", b.x1, b.y1, b.x2, b.y2)
	}
}

// TestHSV pins the channel semantics: grays keep zero saturation (only
// value jitters), saturated colors land back inside RGB, and zero gains
// leave the image byte-identical.
func TestHSV(t *testing.T) {
	img := image.NewRGBA(image.Rect(0, 0, 8, 8))
	for y := range 8 {
		for x := range 8 {
			if x < 4 {
				img.Set(x, y, color.RGBA{255, 255, 255, 255}) // white: s = 0
			} else {
				img.Set(x, y, color.RGBA{255, 0, 0, 255}) // red: s = 1
			}
		}
	}
	rng := rand.New(rand.NewSource(7))
	// red half with hue/saturation gains 0: hue and saturation unchanged →
	// stays pure red, value jitters in [0.6, 1]
	applyHSV(img, 0, 0, 0.4, rng)
	for y := range 8 {
		for x := range 8 {
			r, g, b, _ := img.At(x, y).RGBA()
			R, G, B := uint8(r>>8), uint8(g>>8), uint8(b>>8)
			if x < 4 { // white: s = 0 stays 0 → still gray, only value jittered
				if R != G || G != B {
					t.Fatalf("pixel (%d,%d) not gray after HSV: %d %d %d", x, y, R, G, B)
				}
				if R < 153 { // v ∈ [0.6, 1]
					t.Fatalf("pixel (%d,%d) value out of jitter range: %d", x, y, R)
				}
			} else if G != 0 || B != 0 || R < 153 {
				t.Fatalf("pixel (%d,%d) red drifted: %d %d %d", x, y, R, G, B)
			}
		}
	}
	// zero gains: byte-identical
	img2 := image.NewRGBA(image.Rect(0, 0, 4, 4))
	applyHSV(img2, 0, 0, 0, rng)
	before := append([]uint8(nil), img2.Pix...)
	applyHSV(img2, 0, 0, 0, rand.New(rand.NewSource(1)))
	for i := range before {
		if before[i] != img2.Pix[i] {
			t.Fatal("zero-gain HSV changed pixels")
		}
	}
}

// TestBatchAugDeterminism: identical options+seed reproduce the batch
// byte-for-byte (image data and targets); a different seed does not.
func TestBatchAugDeterminism(t *testing.T) {
	dir := t.TempDir()
	makeSyntheticDataset(t, dir, 6)
	ds, err := LoadYoloDataset(dir, 320)
	if err != nil {
		t.Fatal(err)
	}
	opt := BatchOptions{
		FlipP: 0.5, FlipUDP: 0.5, MosaicP: 1.0,
		Scale: 0.5, Translate: 0.1,
		HSVH: 0.015, HSVS: 0.7, HSVV: 0.4,
		Seed: 42,
	}
	x1, b1, err := ds.Batch([]int{0, 1, 2, 3}, opt)
	if err != nil {
		t.Fatal(err)
	}
	x2, b2, err := ds.Batch([]int{0, 1, 2, 3}, opt)
	if err != nil {
		t.Fatal(err)
	}
	d1, d2 := x1.Data(), x2.Data()
	for i := range d1 {
		if d1[i] != d2[i] {
			t.Fatalf("batch data differs at %d: %g vs %g", i, d1[i], d2[i])
		}
	}
	for i := range b1 {
		if len(b1[i]) != len(b2[i]) {
			t.Fatalf("target count differs at slot %d", i)
		}
		for j := range b1[i] {
			if b1[i][j] != b2[i][j] {
				t.Fatalf("target %d/%d differs: %+v vs %+v", i, j, b1[i][j], b2[i][j])
			}
		}
	}
	// every target lives in [0,1] with positive size
	for _, slot := range b1 {
		for _, tg := range slot {
			if tg.X < 0 || tg.X > 1 || tg.Y < 0 || tg.Y > 1 || tg.W <= 0 || tg.H <= 0 ||
				tg.X-tg.W/2 < 0 || tg.X+tg.W/2 > 1 || tg.Y-tg.H/2 < 0 || tg.Y+tg.H/2 > 1 {
				t.Fatalf("target out of range: %+v", tg)
			}
		}
	}
	opt.Seed = 43
	x3, _, err := ds.Batch([]int{0, 1, 2, 3}, opt)
	if err != nil {
		t.Fatal(err)
	}
	d3 := x3.Data()
	same := true
	for i := range d1 {
		if d1[i] != d3[i] {
			same = false
			break
		}
	}
	if same {
		t.Fatal("different seed produced identical data")
	}
}

// TestMosaicForEpoch pins the close_mosaic transcription: mosaic off once
// remaining epochs (current incl.) ≤ CloseMosaic; a run of exactly
// CloseMosaic epochs trains mosaic-free; negative keeps it on.
func TestMosaicForEpoch(t *testing.T) {
	cfg := Config{Mosaic: 1.0, CloseMosaic: 10, Epochs: 100}
	if mosaicForEpoch(cfg, 89) != 1.0 {
		t.Error("epoch 89/100 should keep mosaic")
	}
	if mosaicForEpoch(cfg, 90) != 0 {
		t.Error("epoch 90/100 should close mosaic")
	}
	cfg.Epochs = 10
	if mosaicForEpoch(cfg, 0) != 0 {
		t.Error("10-epoch run with close_mosaic 10 should be mosaic-free from the start")
	}
	cfg.CloseMosaic = -1
	if mosaicForEpoch(cfg, 0) != 1.0 {
		t.Error("CloseMosaic < 0 must keep mosaic on")
	}
}

// BenchmarkBatchAugmented measures the data pipeline per batch at the
// comparison protocol shape (batch 16, imgsz 640): mosaic+affine+HSV vs
// the flip-only baseline.
func BenchmarkBatchAugmented(b *testing.B) {
	dir := b.TempDir()
	makeSyntheticDataset(b, dir, 16)
	ds, err := LoadYoloDataset(dir, 640)
	if err != nil {
		b.Fatal(err)
	}
	idx := []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}
	for _, tc := range []struct {
		name string
		opt  BatchOptions
	}{
		{"flip-only", BatchOptions{FlipP: 0.5, Seed: 1}},
		{"full-aug", BatchOptions{FlipP: 0.5, MosaicP: 1.0, Scale: 0.5, Translate: 0.1,
			HSVH: 0.015, HSVS: 0.7, HSVV: 0.4, Seed: 1}},
	} {
		b.Run(tc.name, func(b *testing.B) {
			for b.Loop() {
				if _, _, err := ds.Batch(idx, tc.opt); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
