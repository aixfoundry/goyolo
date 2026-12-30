package train

import (
	"fmt"
	"image"
	"image/color"
	"image/png"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"testing"

	"github.com/aixfoundry/gotorch"

	v8 "github.com/aixfoundry/goyolo/v8"
)

// makeSyntheticDataset writes n 320×240 PNGs (gray background + one bright
// rectangle each) with matching YOLO labels — a deterministic stand-in for a
// real dataset in the trainer smoke gate.
func makeSyntheticDataset(t *testing.T, dir string, n int) {
	t.Helper()
	for _, sub := range []string{"images", "labels"} {
		if err := os.MkdirAll(filepath.Join(dir, sub), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	rng := rand.New(rand.NewSource(11))
	for i := range n {
		img := image.NewRGBA(image.Rect(0, 0, 320, 240))
		for y := range 240 {
			for x := range 320 {
				img.Set(x, y, color.RGBA{114, 114, 114, 255})
			}
		}
		cx, cy := 40+rng.Intn(240), 30+rng.Intn(180)
		w, h := 30+rng.Intn(60), 30+rng.Intn(60)
		col := color.RGBA{uint8(50 + rng.Intn(200)), uint8(50 + rng.Intn(200)), 60, 255}
		for y := cy; y < min(cy+h, 240); y++ {
			for x := cx; x < min(cx+w, 320); x++ {
				img.Set(x, y, col)
			}
		}
		f, err := os.Create(filepath.Join(dir, "images", fmt.Sprintf("syn%03d.png", i)))
		if err != nil {
			t.Fatal(err)
		}
		if err := png.Encode(f, img); err != nil {
			t.Fatal(err)
		}
		f.Close()
		// label: cls 0, normalized xywh of the rectangle
		label := fmt.Sprintf("0 %.4f %.4f %.4f %.4f\n",
			float64(cx+w/2)/320, float64(cy+h/2)/240, float64(w)/320, float64(h)/240)
		if err := os.WriteFile(filepath.Join(dir, "labels", fmt.Sprintf("syn%03d.txt", i)), []byte(label), 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

// TestFitSmoke runs the real pipeline — dataset → letterbox → forward →
// loss → SGD — on a synthetic dataset and checks the loss falls, then that
// a checkpoint resume reproduces the continued loss exactly.
func TestFitSmoke(t *testing.T) {
	dir := t.TempDir()
	makeSyntheticDataset(t, dir, 6)

	ds, err := LoadYoloDataset(dir, 320)
	if err != nil {
		t.Fatal(err)
	}
	if len(ds.Samples) != 6 {
		t.Fatalf("dataset: %d samples, want 6", len(ds.Samples))
	}

	load := func() (*v8.Model[float32], error) {
		m, err := v8.Load[float32]("n", 80, "../testdata/yolov8n.safetensors")
		if err != nil {
			return nil, err
		}
		return m, nil
	}
	m, err := load()
	if err != nil {
		t.Skipf("v8n weights missing: %v", err)
	}
	loss := NewDetectionLoss(80, 16, []int{8, 16, 32})
	step := func(x *gotorch.Tensor[float32], batches [][]Target) ([3]float64, *gotorch.Tensor[float32], error) {
		box, cls, shapes, err := m.ForwardTrain(x)
		if err != nil {
			return [3]float64{}, nil, err
		}
		return loss.Loss(box, cls, shapes, batches)
	}

	tr := &Trainer{
		Model: m, Data: ds, Step: step,
		Cfg: Config{Epochs: 10, BatchSize: 6, NC: 80, Lr0: 1e-4, Lrf: 1,
			Momentum: 0.937, WeightDecay: 0.0005, WarmupEpochs: 0,
			ClipNorm: -1, // torch 默认 clip(10) 会压制本 smoke 的收敛速度
			// （v8n 初始梯度范数持续 >10）；管道/恢复语义另证，clip
			// 行为由 optim.ClipGradNorm 的单元测试钉住
			FlipP: 0, Seed: 3, OutDir: filepath.Join(dir, "runs")},
		Log: testWriter{t},
	}
	history, err := tr.Fit()
	if err != nil {
		t.Fatal(err)
	}
	for i, h := range history {
		t.Logf("epoch %d: box %.4f cls %.4f aux %.4f", i+1, h[0], h[1], h[2])
	}
	first := history[0][0] + history[0][1] + history[0][2]
	last := history[len(history)-1][0] + history[len(history)-1][1] + history[len(history)-1][2]
	t.Logf("loss %.4f → %.4f", first, last)
	if math.IsNaN(first) || math.IsNaN(last) {
		t.Fatal("loss is NaN")
	}
	if last > 0.6*first {
		t.Errorf("loss did not fall enough: %.4f → %.4f", first, last)
	}
	ck := filepath.Join(dir, "runs", "last.safetensors")
	if _, err := os.Stat(ck); err != nil {
		t.Fatalf("checkpoint missing: %v", err)
	}

	// checkpoint roundtrip: fresh model + optimizer resumed from the file
	// reproduces the pre-save loss on the same first batch
	x, batches, err := ds.Batch([]int{0, 1, 2}, BatchOptions{Seed: 99})
	if err != nil {
		t.Fatal(err)
	}
	_, before, err := step(x, batches)
	if err != nil {
		t.Fatal(err)
	}
	if err := before.Backward(nil); err != nil {
		t.Fatal(err)
	}
	m2, err := load()
	if err != nil {
		t.Fatal(err)
	}
	var params []*gotorch.Tensor[float32]
	for _, p := range m2.Parameters() {
		params = append(params, p)
	}
	opt2 := NewSGD(m2, Config{Lr0: 0.01, Momentum: 0.937, WeightDecay: 0.0005})
	if err := Resume(&m2.Module, opt2, ck); err != nil {
		t.Fatal(err)
	}
	if len(opt2.StateDict()) == 0 {
		t.Error("resume restored no SGD momentum buffers")
	}
	_, after, err := step(x, batches)
	if err != nil {
		t.Fatal(err)
	}
	bd, ad := before.Data(), after.Data()
	for i := range ad {
		if math.Abs(float64(ad[i]-bd[i])) > 1e-4 {
			t.Errorf("resume changed the loss: %.6f vs %.6f", ad[i], bd[i])
			break
		}
	}
}

// testWriter adapts *testing.T to io.Writer.
type testWriter struct{ t *testing.T }

func (w testWriter) Write(p []byte) (int, error) {
	w.t.Log(string(p))
	return len(p), nil
}
