package train

import (
	"testing"
)

// TestLabelCheck: the letterboxed batch must actually contain the rectangle
// the mapped targets point at — pixel-probe the input around the target
// center and compare against the gray background.
func TestLabelCheck(t *testing.T) {
	dir := t.TempDir()
	makeSyntheticDataset(t, dir, 2)
	ds, err := LoadYoloDataset(dir, 320)
	if err != nil {
		t.Fatal(err)
	}
	x, batches, err := ds.Batch([]int{0}, BatchOptions{})
	if err != nil {
		t.Fatal(err)
	}
	ts := batches[0]
	if len(ts) == 0 {
		t.Fatal("no targets")
	}
	tgt := ts[0]
	t.Logf("mapped target: cls %.0f x %.3f y %.3f w %.3f h %.3f", tgt.Cls, tgt.X, tgt.Y, tgt.W, tgt.H)
	// probe: mean brightness inside the mapped box vs outside
	data := x.Data()
	n := 320
	at := func(px, py int) float32 {
		c := data[0*n*n+py*n+px] + data[1*n*n+py*n+px] + data[2*n*n+py*n+px]
		return c / 3
	}
	cx, cy := int(tgt.X*320), int(tgt.Y*320)
	w, h := int(tgt.W*320/2)-1, int(tgt.H*320/2)-1
	in, out := 0.0, 0.0
	for y := cy - h + 2; y <= cy+h-2; y++ {
		for xx := cx - w + 2; xx <= cx+w-2; xx++ {
			in += float64(at(xx, y))
		}
	}
	for _, off := range [][2]int{{-60, 0}, {60, 0}, {0, -60}, {0, 60}} {
		for y := -8; y <= 8; y++ {
			for xx := -8; xx <= 8; xx++ {
				out += float64(at(cx+off[0]+xx, cy+off[1]+y))
			}
		}
	}
	t.Logf("inside mean %.1f, outside mean %.1f", in/1, out/1)
	if in/100 <= out/100 {
		t.Errorf("mapped target does not land on the rectangle: in %.1f vs out %.1f", in/100, out/100)
	}
}
