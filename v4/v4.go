// Package v4 implements YOLOv4 from the AlexeyAB yolov4.cfg layer list:
// the CSPDarknet53 backbone (mish), the SPP stage (stride-1 same maxpools),
// the PANet neck (leaky), and three anchor-based [yolo] heads decoded per
// yolo_layer.c (logistic classes, anchors in net pixels, scale_x_y=1.2).
//
// The architecture is parsed from the embedded yolov4.cfg so darknet's row
// numbering — which route/shortcut relative sources depend on — stays exact;
// every section is a graph row. Weights load from the darknet .weights
// stream in cfg order (BN convs: biases, scales, running mean, running
// variance, weights; the three 255-filter head convs: biases, weights).
// tools/export_v4_golden.py provides the independent PyTorch parity gate and
// the darknet binary itself provides the detection-pairing reference.
package v4

import (
	_ "embed"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"

	"github.com/aixfoundry/goyolo"
)

// defaultCfg is the AlexeyAB yolov4.cfg the released yolov4.weights was
// trained with — embedded so Load needs a single weights file.
//
//go:embed yolov4.cfg
var defaultCfg []byte

type rowKind int

const (
	rowConv rowKind = iota
	rowMaxpool
	rowRoute
	rowUpsample
	rowShortcut
	rowYolo
)

type row struct {
	kind rowKind
	// conv
	out, k, s, p int
	cin          int
	act          string // mish | leaky | linear
	bn           bool
	// route / shortcut (darknet layer indices; negative = relative)
	from []int
	// upsample
	stride int
	// yolo
	mask    []int
	anchors []float64
	scaleXY float64
	ch      int // resolved output channels
}

func atoi(m map[string]string, key string, def int) int {
	if v, ok := m[key]; ok {
		if n, err := strconv.Atoi(strings.TrimSpace(v)); err == nil {
			return n
		}
	}
	return def
}

func atof(m map[string]string, key string, def float64) float64 {
	if v, ok := m[key]; ok {
		if f, err := strconv.ParseFloat(strings.TrimSpace(v), 64); err == nil {
			return f
		}
	}
	return def
}

func atois(m map[string]string, key string) []int {
	v, ok := m[key]
	if !ok {
		return nil
	}
	var out []int
	for part := range strings.SplitSeq(v, ",") {
		if n, err := strconv.Atoi(strings.TrimSpace(part)); err == nil {
			out = append(out, n)
		}
	}
	return out
}

// parseCfg turns the darknet cfg into graph rows; every section (including
// [yolo]) is one row so relative indices stay exact.
func parseCfg(path string) (rows []row, netW, netH int, err error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, 0, 0, fmt.Errorf("goyolo/v4: read cfg: %w", err)
	}
	return parseCfgBytes(raw)
}

func parseCfgBytes(raw []byte) (rows []row, netW, netH int, err error) {
	var cur map[string]string
	ch := 3 // [net] channels
	flush := func() {
		if cur == nil {
			return
		}
		r := row{act: "linear", scaleXY: 1}
		chPrev := ch
		switch cur["__kind"] {
		case "convolutional":
			r.kind = rowConv
			r.out = atoi(cur, "filters", 0)
			r.k = atoi(cur, "size", 1)
			r.s = atoi(cur, "stride", 1)
			if atoi(cur, "pad", 0) != 0 {
				r.p = r.k / 2
			} else {
				r.p = atoi(cur, "padding", 0)
			}
			r.act = strings.TrimSpace(cur["activation"])
			r.bn = atoi(cur, "batch_normalize", 0) != 0
			r.cin = chPrev
			r.ch = r.out
			ch = r.out
		case "maxpool":
			r.kind = rowMaxpool
			r.k = atoi(cur, "size", 2)
			r.s = atoi(cur, "stride", 1)
			r.p = atoi(cur, "padding", r.k-1)
			r.ch = chPrev
		case "route":
			r.kind = rowRoute
			r.from = atois(cur, "layers")
			n := 0
			for _, f := range r.from {
				src := chPrev
				if f >= 0 {
					src = rows[f].ch
				} else {
					src = rows[len(rows)+f].ch
				}
				n += src
			}
			r.ch = n
			ch = n
		case "upsample":
			r.kind = rowUpsample
			r.stride = atoi(cur, "stride", 2)
			r.ch = chPrev
		case "shortcut":
			r.kind = rowShortcut
			r.from = atois(cur, "from")
			r.ch = chPrev
		case "yolo":
			r.kind = rowYolo
			r.mask = atois(cur, "mask")
			for part := range strings.SplitSeq(cur["anchors"], ",") {
				if f, e := strconv.ParseFloat(strings.TrimSpace(part), 64); e == nil {
					r.anchors = append(r.anchors, f)
				}
			}
			r.scaleXY = atof(cur, "scale_x_y", 1)
			r.ch = chPrev
		default:
			cur = nil
			return
		}
		rows = append(rows, r)
		cur = nil
	}
	for line := range strings.SplitSeq(string(raw), "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") || strings.HasPrefix(line, ";") {
			continue
		}
		if strings.HasPrefix(line, "[") {
			flush()
			cur = map[string]string{"__kind": strings.Trim(line, "[]")}
			continue
		}
		if cur == nil {
			continue
		}
		if k, v, ok := strings.Cut(line, "="); ok {
			cur[strings.TrimSpace(k)] = v
		}
	}
	flush()
	// [net] section carries width/height but is not a graph row; it is the
	// first section, so it was dropped by the default case above.
	for line := range strings.SplitSeq(string(raw), "\n") {
		line = strings.TrimSpace(line)
		if strings.HasPrefix(line, "width=") {
			netW, _ = strconv.Atoi(line[6:])
		}
		if strings.HasPrefix(line, "height=") {
			netH, _ = strconv.Atoi(line[7:])
		}
	}
	if len(rows) == 0 || netW == 0 || netH == 0 {
		return nil, 0, 0, fmt.Errorf("goyolo/v4: cfg parse produced %d rows, net %dx%d", len(rows), netW, netH)
	}
	return rows, netW, netH, nil
}

// Model is a built v4 network.
type Model[T gotorch.DType] struct {
	nn.Module[T]
	rows       []row
	convs      []*nn.Conv2d[T]
	bns        []*nn.BatchNorm2d[T]
	pools      []*nn.MaxPool2d[T]
	ups        []*goyolo.Upsample[T]
	yoloRows   []int
	NetW, NetH int
	Debug      []*gotorch.Tensor[T] // per-row outputs, populated by Forward
	yoloOuts   []*gotorch.Tensor[T]
}

// New builds the architecture from the cfg (no weights).
func New[T gotorch.DType](cfgPath string) (*Model[T], error) {
	rows, w, h, err := parseCfg(cfgPath)
	if err != nil {
		return nil, err
	}
	return newModel[T](rows, w, h)
}

// Load assembles the embedded yolov4.cfg architecture and loads weights.
// .safetensors states load by dotted parameter name; darknet .weights load
// in cfg row order (the released checkpoint format).
func Load[T gotorch.DType](weightsPath string) (*Model[T], error) {
	rows, w, h, err := parseCfgBytes(defaultCfg)
	if err != nil {
		return nil, err
	}
	m, err := newModel[T](rows, w, h)
	if err != nil {
		return nil, err
	}
	if filepath.Ext(weightsPath) == ".safetensors" {
		st, err := goyolo.LoadSafetensorsFile[T](weightsPath)
		if err != nil {
			return nil, err
		}
		if err := goyolo.LoadStateTensors(&m.Module, st); err != nil {
			return nil, err
		}
		return m, nil
	}
	if err := m.LoadWeights(weightsPath); err != nil {
		return nil, err
	}
	return m, nil
}

func newModel[T gotorch.DType](rows []row, w, h int) (*Model[T], error) {
	m := &Model[T]{rows: rows, NetW: w, NetH: h}
	for i := range rows {
		r := &rows[i]
		switch r.kind {
		case rowConv:
			cv, err := nn.NewConv2d[T](r.cin, r.out, [2]int{r.k, r.k}, [2]int{r.s, r.s}, [2]int{r.p, r.p}, [2]int{1, 1}, !r.bn, 1)
			if err != nil {
				return nil, fmt.Errorf("goyolo/v4: conv %d: %w", i, err)
			}
			m.convs = append(m.convs, cv)
			if err := m.RegisterModule(fmt.Sprintf("conv%d", len(m.convs)-1), &cv.Module); err != nil {
				return nil, err
			}
			if r.bn {
				bn, err := nn.NewBatchNorm2d[T](r.out, 0.1, 1e-5)
				if err != nil {
					return nil, err
				}
				m.bns = append(m.bns, bn)
				if err := m.RegisterModule(fmt.Sprintf("bn%d", len(m.bns)-1), &bn.Module); err != nil {
					return nil, err
				}
			}
		case rowMaxpool:
			mp, err := nn.NewMaxPool2d[T]([2]int{r.k, r.k}, [2]int{r.s, r.s}, r.p/2)
			if err != nil {
				return nil, err
			}
			m.pools = append(m.pools, mp)
		case rowUpsample:
			up, err := goyolo.NewUpsampleNearest[T]()
			if err != nil {
				return nil, err
			}
			m.ups = append(m.ups, up)
		case rowYolo:
			m.yoloRows = append(m.yoloRows, i)
		}
	}
	return m, nil
}

// Mod exposes the embedded module base.
func (m *Model[T]) Mod() *nn.Module[T] { return &m.Module }

// Forward runs the row graph; per-row outputs land in m.Debug, the three
// raw [yolo] branch tensors in m.yoloOuts.
func (m *Model[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	outs := make([]*gotorch.Tensor[T], len(m.rows))
	var err error
	cur := x
	ci, bi, pi, ui := 0, 0, 0, 0
	m.Debug = m.Debug[:0]
	m.yoloOuts = m.yoloOuts[:0]
	for i := range m.rows {
		r := &m.rows[i]
		switch r.kind {
		case rowConv:
			cur, err = m.convs[ci].Forward(cur)
			if err != nil {
				return nil, fmt.Errorf("goyolo/v4: conv %d: %w", i, err)
			}
			if r.bn {
				if cur, err = m.bns[bi].Forward(cur); err != nil {
					return nil, err
				}
				bi++
			}
			switch r.act {
			case "mish":
				if cur, err = cur.Mish(); err != nil {
					return nil, err
				}
			case "leaky":
				if cur, err = cur.LeakyReLU(numF4[T](0.1)); err != nil {
					return nil, err
				}
			}
			ci++
		case rowMaxpool:
			if cur, err = m.pools[pi].Forward(cur); err != nil {
				return nil, err
			}
			pi++
		case rowRoute:
			if len(r.from) == 1 {
				f := r.from[0]
				if f >= 0 {
					cur = outs[f]
				} else {
					cur = outs[i+f]
				}
			} else {
				srcs := make([]*gotorch.Tensor[T], len(r.from))
				for j, f := range r.from {
					if f >= 0 {
						srcs[j] = outs[f]
					} else {
						srcs[j] = outs[i+f]
					}
				}
				if cur, err = srcs[0].Cat(srcs[1:], 1); err != nil {
					return nil, err
				}
			}
		case rowUpsample:
			if cur, err = m.ups[ui].Forward(cur); err != nil {
				return nil, err
			}
			ui++
		case rowShortcut:
			// from=-N: rows[i] + rows[i-N]
			if cur, err = outs[i-1].Add(outs[i+r.from[0]]); err != nil {
				return nil, err
			}
		case rowYolo:
			outs[i] = cur
			m.Debug = append(m.Debug, cur)
			m.yoloOuts = append(m.yoloOuts, cur)
			continue
		}
		outs[i] = cur
		m.Debug = append(m.Debug, cur)
	}
	return cur, nil
}

// LoadWeights reads a darknet .weights stream in cfg order into the convs
// and batch norms.
func (m *Model[T]) LoadWeights(path string) error {
	f, err := os.Open(path)
	if err != nil {
		return fmt.Errorf("goyolo/v4: open %s: %w", path, err)
	}
	defer f.Close()
	st, err := goyolo.ReadDarknetWeights(f)
	if err != nil {
		return err
	}
	cur := 0
	take := func(n int) ([]float32, error) {
		if cur+n > len(st) {
			return nil, fmt.Errorf("goyolo/v4: weights stream exhausted at %d (want %d more, have %d)", cur, n, len(st))
		}
		s := st[cur : cur+n]
		cur += n
		return s, nil
	}
	copyParam := func(name string, dst *gotorch.Tensor[T], vals []float32) error {
		shape := dst.Shape()
		numel := 1
		for _, d := range shape {
			numel *= d
		}
		if numel != len(vals) {
			return fmt.Errorf("goyolo/v4: %s wants %d values, got %d", name, numel, len(vals))
		}
		src, err := gotorch.New(toT4[T](vals), shape...)
		if err != nil {
			return err
		}
		_ = dst.SetRequiresGrad(false)
		if _, err := dst.CopyInplace(src); err != nil {
			return err
		}
		return nil
	}
	ci, bi := 0, 0
	for i := range m.rows {
		r := &m.rows[i]
		if r.kind != rowConv {
			continue
		}
		cv := m.convs[ci]
		cin := r.cin
		if r.bn {
			bn := m.bns[bi]
			bi++
			for _, tgt := range []struct {
				t *gotorch.Tensor[T]
			}{{bn.Bias()}, {bn.Weight()}, {bn.RunningMean()}, {bn.RunningVar()}} {
				v, err := take(r.out)
				if err != nil {
					return err
				}
				if err := copyParam("bn", tgt.t, v); err != nil {
					return err
				}
			}
		} else {
			v, err := take(r.out)
			if err != nil {
				return err
			}
			if err := copyParam("conv.bias", cv.Bias(), v); err != nil {
				return err
			}
		}
		wv, err := take(cin * r.out * r.k * r.k)
		if err != nil {
			return err
		}
		if err := copyParam("conv.weight", cv.Weight(), wv); err != nil {
			return err
		}
		ci++
	}
	if cur != len(st) {
		return fmt.Errorf("goyolo/v4: %d unconsumed weight values (cfg mismatch)", len(st)-cur)
	}
	return nil
}

// toT4 converts the fp32 weight stream to the model dtype.
func toT4[T gotorch.DType](vals []float32) []T {
	out := make([]T, len(vals))
	for i, v := range vals {
		switch any(out[i]).(type) {
		case float32:
			out[i] = any(v).(T)
		case float64:
			out[i] = any(float64(v)).(T)
		}
	}
	return out
}

// Det is one decoded detection in source-image pixel coordinates.
type Det struct {
	X, Y, W, H float64
	Class      int
	Score      float64
}

func sigmoid4[T float32 | float64](v T) float64 {
	return 1 / (1 + math.Exp(-float64(v)))
}

// numF4 converts a float constant to the tensor dtype; DType includes bool,
// which blocks direct numeric conversion.
func numF4[T gotorch.DType](v float64) T {
	var z T
	switch any(z).(type) {
	case float32:
		return any(float32(v)).(T)
	case float64:
		return any(v).(T)
	default:
		return any(v != 0).(T)
	}
}

// atof64 converts a tensor element to float64 without tripping over the
// bool member of DType.
func atof64[T gotorch.DType](v T) float64 {
	switch x := any(v).(type) {
	case float32:
		return float64(x)
	case float64:
		return x
	default:
		return 0
	}
}

// DecodeYolo transcribes darknet's forward_yolo_layer + get_yolo_boxes for
// the three raw head tensors ([B, 3*(4+1+nc), H, W], NCHW): logistic
// tx/ty/objectness/classes, exp tw/th, anchors in net pixels, scale_x_y on
// the box center. imW/imH>0 applies correct_yolo_boxes (letterbox inverse).
func (m *Model[T]) DecodeYolo(confThres float64, imW, imH int) []Det {
	classes := m.rows[m.yoloRows[0]].ch/3 - (4 + 1)
	var out []Det
	for _, ri := range m.yoloRows {
		y := m.Debug[ri]
		s := y.Shape()
		nc := 4 + 1 + classes
		w, h := float64(s[3]), float64(s[2])
		d := y.Data()
		hw := s[2] * s[3]
		r := m.rows[ri]
		for j := 0; j < s[2]; j++ {
			for i := 0; i < s[3]; i++ {
				for n, mi := range r.mask {
					at := func(c int) float64 {
						return atof64(d[(n*nc+c)*hw+j*s[3]+i])
					}
					tx := sigmoid4(at(0))*r.scaleXY - 0.5*(r.scaleXY-1)
					ty := sigmoid4(at(1))*r.scaleXY - 0.5*(r.scaleXY-1)
					obj := sigmoid4(at(4))
					if obj < confThres {
						continue
					}
					best, bestLogit := 0, math.Inf(-1)
					for c := range classes {
						if v := at(5 + c); v > bestLogit {
							bestLogit, best = v, c
						}
					}
					prob := obj * sigmoid4(at(5+best))
					if prob < confThres {
						continue
					}
					out = append(out, Det{
						X:     (float64(i) + tx) / w,
						Y:     (float64(j) + ty) / h,
						W:     math.Exp(at(2)) * r.anchors[2*mi] / float64(m.NetW),
						H:     math.Exp(at(3)) * r.anchors[2*mi+1] / float64(m.NetH),
						Class: best,
						Score: prob,
					})
				}
			}
		}
	}
	if imW > 0 && imH > 0 {
		// correct_yolo_boxes: map letterboxed net coords back to source-image
		// normalized coordinates (detector.c).
		netW, netH := float64(m.NetW), float64(m.NetH)
		newW, newH := imW, imH
		if netW/float64(imW) < netH/float64(imH) {
			newW, newH = int(netW), imH*int(netW)/imW
		} else {
			newW, newH = imW*int(netH)/imH, int(netH)
		}
		for i := range out {
			out[i].X = (out[i].X - (netW-float64(newW))/2/netW) / (float64(newW) / netW)
			out[i].Y = (out[i].Y - (netH-float64(newH))/2/netH) / (float64(newH) / netH)
			out[i].W *= netW / float64(newW)
			out[i].H *= netH / float64(newH)
		}
	}
	return out
}

// NmsSort is darknet's do_nms_sort: per-class greedy suppression in
// probability order.
func NmsSort(dets []Det, thresh float64) []Det {
	// sort by score descending
	for i := 1; i < len(dets); i++ {
		for j := i; j > 0 && dets[j].Score > dets[j-1].Score; j-- {
			dets[j], dets[j-1] = dets[j-1], dets[j]
		}
	}
	sup := make([]bool, len(dets))
	var keep []Det
	for i := range dets {
		if sup[i] {
			continue
		}
		keep = append(keep, dets[i])
		for j := i + 1; j < len(dets); j++ {
			if sup[j] || dets[j].Class != dets[i].Class {
				continue
			}
			if iou(dets[i], dets[j]) > thresh {
				sup[j] = true
			}
		}
	}
	return keep
}

func iou(a, b Det) float64 {
	x1 := math.Max(a.X, b.X)
	y1 := math.Max(a.Y, b.Y)
	x2 := math.Min(a.X+a.W, b.X+b.W)
	y2 := math.Min(a.Y+a.H, b.Y+b.H)
	inter := math.Max(0, x2-x1) * math.Max(0, y2-y1)
	return inter / (a.W*a.H + b.W*b.H - inter)
}

// ForwardTrain returns the three [yolo] head outputs (yoloOuts order) for
// the training loss.
func (m *Model[T]) ForwardTrain(x *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
	if _, err := m.Forward(x); err != nil {
		return nil, err
	}
	return m.yoloOuts, nil
}
