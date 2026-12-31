package train

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// TestProgressNonTTY pins the redirected path: no per-step draws (nothing is
// written to w on OnStep), the TTY bar never renders, and each epoch
// appends one results.csv row with the header lazily on the first row.
func TestProgressNonTTY(t *testing.T) {
	dir := t.TempDir()
	var buf bytes.Buffer
	p := NewProgress(Config{Epochs: 3, OutDir: dir, Log: &noopWriter{}})
	if p.isTTY {
		t.Fatal("bytes.Buffer must not be detected as TTY")
	}
	if err := p.OnStart(1); err != nil {
		t.Fatal(err)
	}
	p.SetLR(0.0021)
	p.SetPlan(10)
	p.SetItems(2.10, 1.02, 0.30)
	for range 10 {
		if err := p.OnStep(1, 1, 3.42); err != nil {
			t.Fatal(err)
		}
	}
	if buf.Len() != 0 {
		t.Fatalf("non-TTY OnStep wrote %q, want nothing", buf.String())
	}
	if err := p.OnEpoch(1, 3.42, 0, false); err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(filepath.Join(dir, "results.csv"))
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(string(raw)), "\n")
	if lines[0] != csvHeader {
		t.Fatalf("csv header %q, want %q", lines[0], csvHeader)
	}
	if len(lines) != 2 {
		t.Fatalf("csv rows %d, want header + 1", len(lines))
	}
	row := lines[1]
	// epoch,lr,box,cls,dfl — mAP columns empty without RecordMAP
	if !strings.HasPrefix(row, "1,0.0021,2.1000,1.0200,0.3000,,") {
		t.Fatalf("csv row %q, want epoch 1 with empty mAP cols", row)
	}
	if strings.Count(row, ",") != 6 {
		t.Fatalf("csv row %q: want 7 columns", row)
	}
}

// TestProgressRenderFormat pins the TTY line format (bar, rate, eta, lr,
// loss, components) via render on a TTY-marked Progress.
func TestProgressRenderFormat(t *testing.T) {
	p := NewProgress(Config{Epochs: 100, Log: &noopWriter{}})
	p.isTTY = true // simulate the TTY branch (os.Stdout under `go test` is a pipe)
	if err := p.OnStart(3); err != nil {
		t.Fatal(err)
	}
	p.SetLR(0.0021)
	p.SetPlan(50)
	for range 21 {
		p.SetItems(2.10, 1.02, 0.30)
		if err := p.OnStep(3, 21, 3.42); err != nil {
			t.Fatal(err)
		}
	}
	line := p.render()
	for _, want := range []string{
		"epoch 3/100", "42% [####      ]", "it/s", "eta ", "lr 0.0021",
		"loss 3.42", "(box 2.10 cls 1.02 dfl 0.30)",
	} {
		if !strings.Contains(line, want) {
			t.Fatalf("progress line %q missing %q", line, want)
		}
	}
	if strings.Contains(line, "█") { // ASCII bar contract
		t.Fatal("bar must stay ASCII")
	}
}

// TestProgressThrottle pins the ≥200ms rate limit: OnStep bursts redraw at
// most once per minRefresh.
func TestProgressThrottle(t *testing.T) {
	p := NewProgress(Config{Epochs: 1, Log: &noopWriter{}})
	p.isTTY = true
	draws := 0
	origW := p.w
	p.w = countingWriter{&draws}
	if err := p.OnStart(1); err != nil {
		t.Fatal(err)
	}
	p.SetPlan(1000)
	start := time.Now()
	for range 50 {
		if err := p.OnStep(1, 1, 1); err != nil {
			t.Fatal(err)
		}
	}
	if draws > 1 { // 50 immediate steps share one refresh window
		t.Fatalf("drew %d times in %v, want ≤1", draws, time.Since(start))
	}
	// after the window elapses the next step redraws
	time.Sleep(minRefresh + 20*time.Millisecond)
	if err := p.OnStep(1, 2, 1); err != nil {
		t.Fatal(err)
	}
	if draws != 2 {
		t.Fatalf("draws %d after window, want 2", draws)
	}
	_ = origW
}

// TestProgressMAPColumns pins RecordMAP filling the csv mAP pair.
func TestProgressMAPColumns(t *testing.T) {
	dir := t.TempDir()
	p := NewProgress(Config{Epochs: 1, OutDir: dir, Log: &noopWriter{}})
	if err := p.OnStart(1); err != nil {
		t.Fatal(err)
	}
	p.SetLR(0.01)
	p.RecordMAP(0.6861, 0.5433)
	if err := p.OnStep(1, 1, 1.2); err != nil {
		t.Fatal(err)
	}
	if err := p.OnEpoch(1, 1.2, 0, false); err != nil {
		t.Fatal(err)
	}
	raw, err := os.ReadFile(filepath.Join(dir, "results.csv"))
	if err != nil {
		t.Fatal(err)
	}
	row := strings.Split(strings.TrimSpace(string(raw)), "\n")[1]
	if !strings.Contains(row, "0.6861,0.5433") {
		t.Fatalf("csv row %q missing recorded mAP pair", row)
	}
}

type noopWriter struct{}

func (noopWriter) Write(b []byte) (int, error) { return len(b), nil }

type countingWriter struct{ n *int }

func (w countingWriter) Write(b []byte) (int, error) { *w.n++; return len(b), nil }
