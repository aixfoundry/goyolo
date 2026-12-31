package train

import (
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

// minRefresh is the progress-line rate limit: OnStep fires per batch and can
// land many times within one human-perceptible interval, so the line
// re-renders at most once per this duration. Rate limiting lives here (the
// hook implementation), keeping the trainer loop free of display concerns.
const minRefresh = 200 * time.Millisecond

// csvHeader is the results.csv column set (ultralytics result.csv shape).
const csvHeader = "epoch,lr,box,cls,dfl,mAP50,mAP50-95"

// Progress is the trainer's FitHook: a single-line in-place progress bar on
// a TTY (carriage-return rewrite, throttled to minRefresh) and per-epoch
// lines otherwise (redirects / pipes). ASCII only, no third-party UI. The
// trainer keeps its legacy epoch log line; OnEpoch only finishes the TTY
// bar and maintains results.csv.
type Progress struct {
	w        io.Writer // line destination; nil renders nothing
	total    int       // epochs
	isTTY    bool
	lastDraw time.Time

	mu        sync.Mutex
	epoch     int // 1-based current epoch
	stepsDone int
	stepsPer  int
	epochLr   float64
	loss      float64
	items     [3]float64 // running means (box, cls, third)
	start     time.Time
	csvPath   string
	map50     float64
	map95     float64
	hasMAP    bool
}

// NewProgress wires a Progress hook: TTY detection on cfg.Log (the line
// refresh degrades to per-epoch output when Log is redirected), epoch
// aggregates appended to results.csv under cfg.OutDir ("" disables it).
func NewProgress(cfg Config) *Progress {
	p := &Progress{w: cfg.Log, total: cfg.Epochs}
	if f, ok := cfg.Log.(*os.File); ok && f == os.Stdout {
		fi, err := f.Stat()
		p.isTTY = err == nil && fi.Mode()&os.ModeCharDevice != 0
	}
	if cfg.OutDir != "" {
		p.csvPath = filepath.Join(cfg.OutDir, "results.csv")
	}
	return p
}

// OnStart opens the epoch: resets per-epoch accumulators.
func (p *Progress) OnStart(epoch int) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.epoch = epoch
	p.stepsDone = 0
	p.items = [3]float64{}
	p.start = time.Now()
	return nil
}

// OnStep folds one batch loss into the running scalar and redraws the line
// when the refresh window allows. High-frequency by design — rate limiting
// is the responsibility of this implementation, not the trainer loop.
func (p *Progress) OnStep(epoch, step int, loss float64) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.stepsDone++
	p.loss = loss
	if p.w == nil || !p.isTTY {
		return nil
	}
	if time.Since(p.lastDraw) < minRefresh {
		return nil
	}
	p.lastDraw = time.Now()
	fmt.Fprint(p.w, "\r"+p.render())
	return nil
}

// OnEpoch closes the epoch: clears the TTY bar (the trainer's epoch log
// line follows on the same terminal) and appends the results.csv row. The
// mAP columns come from RecordMAP; trainer eval values without a recorded
// mAP pair leave the columns empty (eval is a metric, not necessarily mAP).
func (p *Progress) OnEpoch(epoch int, trainLoss, eval float64, hasEval bool) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.w != nil && p.isTTY {
		fmt.Fprint(p.w, "\r"+strings.Repeat(" ", 120)+"\r")
	}
	return p.appendCSV(epochRow{
		epoch: epoch, lr: p.epochLr,
		box: p.items[0], cls: p.items[1], dfl: p.items[2],
	})
}

// RecordMAP stores the epoch's mAP pair for the csv row OnEpoch writes.
func (p *Progress) RecordMAP(mAP50, mAP5095 float64) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.map50, p.map95, p.hasMAP = mAP50, mAP5095, true
}

// SetItems records the per-batch loss components (box, cls, third) into the
// running means shown in the progress line and csv.
func (p *Progress) SetItems(box, cls, third float64) {
	p.mu.Lock()
	defer p.mu.Unlock()
	n := float64(max(p.stepsDone, 1))
	p.items[0] += (box - p.items[0]) / n
	p.items[1] += (cls - p.items[1]) / n
	p.items[2] += (third - p.items[2]) / n
}

// SetLR records the current learning rate for the line and the csv.
func (p *Progress) SetLR(lr float64) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.epochLr = lr
}

// SetPlan records steps per epoch (the bar denominator).
func (p *Progress) SetPlan(stepsPer int) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.stepsPer = stepsPer
}

// epochRow is one finished epoch's aggregate (the results.csv row).
type epochRow struct {
	epoch         int
	lr            float64
	box, cls, dfl float64
	mAP50, mAP95  float64
	hasMAP        bool
}

// render builds one progress line: epoch, bar, rate, eta, lr, loss.
func (p *Progress) render() string {
	done, total := p.stepsDone, max(p.stepsPer, 1)
	pct := min(100*done/total, 100)
	barW := 10
	filled := barW * pct / 100
	bar := strings.Repeat("#", filled) + strings.Repeat(" ", barW-filled)
	rate := float64(done) / max(time.Since(p.start).Seconds(), 1e-9)
	eta := time.Duration(float64(total-done) / max(rate, 1e-9) * float64(time.Second))
	var b strings.Builder
	fmt.Fprintf(&b, "epoch %d/%d  %3d%% [%s] %.1f it/s  eta %s  lr %.4g  loss %.2f",
		p.epoch, p.total, pct, bar, rate, eta, p.epochLr, p.loss)
	if p.items[0] > 0 || p.items[1] > 0 || p.items[2] > 0 {
		fmt.Fprintf(&b, " (box %.2f cls %.2f dfl %.2f)", p.items[0], p.items[1], p.items[2])
	}
	return b.String()
}

// appendCSV appends one epoch row; the header is written lazily on the
// first row so an empty run leaves no file. The mAP columns come from
// RecordMAP when an eval ran this epoch.
func (p *Progress) appendCSV(r epochRow) error {
	if p.csvPath == "" {
		return nil
	}
	map50, map95 := "", ""
	if p.hasMAP {
		map50 = fmt.Sprintf("%.4f", p.map50)
		map95 = fmt.Sprintf("%.4f", p.map95)
		p.hasMAP = false
	}
	if _, err := os.Stat(p.csvPath); err != nil {
		if err := os.WriteFile(p.csvPath, []byte(csvHeader+"\n"), 0o644); err != nil {
			return err
		}
	}
	f, err := os.OpenFile(p.csvPath, os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		return err
	}
	defer f.Close()
	_, err = fmt.Fprintf(f, "%d,%.4g,%.4f,%.4f,%.4f,%s,%s\n",
		r.epoch, r.lr, r.box, r.cls, r.dfl, map50, map95)
	return err
}
