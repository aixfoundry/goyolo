// Package v2 implements YOLOv2 from the darknet yolov2-voc.cfg layer list:
// the darknet-19 backbone, the [reorg] passthrough (space-to-depth with
// darknet's channel-interleave ordering, transcribed line-by-line from
// reorg_cpu), and the anchor-based [region] head decoded per
// get_region_box. VOC classes (20).
//
// Maxpool layers are graph rows (not folded into convs) so darknet's row
// numbering — which route/reorg relative sources depend on — stays exact.
//
// Weights load from a darknet .weights stream in cfg order (BN convs:
// biases, scales, running mean, running variance, weights; the final
// linear conv: biases, weights). The official pjreddie.com download is
// dead; tools/make_v2_weights.py synthesizes a format-correct file and
// tools/export_v2_golden.py provides the independent PyTorch parity gate.
package v2

import (
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/gpu"
	"github.com/aixfoundry/gotorch/nn"

	"github.com/aixfoundry/goyolo"
)

type convSpec struct{ out, k, s int }

// convTable mirrors yolov2-voc.cfg: 22 [convolutional] layers in order, all
// but the last carrying batch-norm.
var convTable = []convSpec{
	{32, 3, 1}, {64, 3, 1},
	{128, 3, 1}, {64, 1, 1}, {128, 3, 1},
	{256, 3, 1}, {128, 1, 1}, {256, 3, 1},
	{512, 3, 1}, {256, 1, 1}, {512, 3, 1}, {256, 1, 1}, {512, 3, 1},
	{1024, 3, 1}, {512, 1, 1}, {1024, 3, 1}, {512, 1, 1}, {1024, 3, 1}, {1024, 3, 1}, {1024, 3, 1},
	{64, 1, 1},
	{1024, 3, 1},
	{125, 1, 1},
}

const (
	classes     = 20
	numBoxes    = 5
	numVals     = 25 // 4 coords + 1 objectness + classes
	leakySlope2 = 0.1
)

// anchors from the cfg [region] section, in grid units.
var anchors = [10]float64{1.3221, 1.73145, 3.19275, 4.00944, 5.05587, 8.09892, 9.47112, 4.84053, 11.2364, 10.0071}

// convCin is the explicit input-channel table; conv 20 takes the route(-9)
// passthrough (512ch) and conv 21 takes the reorg+route concat (1280ch).
var convCin = [23]int{3, 32, 64, 128, 64, 128, 256, 128, 256, 512, 256, 512, 256, 512, 1024, 512, 1024, 512, 1024, 1024, 512, 1280, 1024}

// Model is a built v2 network.
type Model[T gotorch.DType] struct {
	nn.Module[T]
	convs []*nn.Conv2d[T]
	bns   []*nn.BatchNorm2d[T]
	Debug []*gotorch.Tensor[T] // per-row outputs, populated by Forward
}

// New builds the architecture (no weights).
func New[T gotorch.DType]() (*Model[T], error) {
	m := &Model[T]{}
	for i, sp := range convTable {
		cin := convCin[i]
		last := i == len(convTable)-1
		cv, err := nn.NewConv2d[T](cin, sp.out, [2]int{sp.k, sp.k}, [2]int{sp.s, sp.s}, [2]int{sp.k / 2, sp.k / 2}, [2]int{1, 1}, last, 1)
		if err != nil {
			return nil, fmt.Errorf("goyolo/v2: conv %d: %w", i, err)
		}
		m.convs = append(m.convs, cv)
		if err := m.RegisterModule(fmt.Sprintf("conv%d", i), &cv.Module); err != nil {
			return nil, err
		}
		if last {
			break
		}
		bn, err := nn.NewBatchNorm2d[T](sp.out, 0.1, 1e-5)
		if err != nil {
			return nil, err
		}
		m.bns = append(m.bns, bn)
		if err := m.RegisterModule(fmt.Sprintf("bn%d", len(m.bns)-1), &bn.Module); err != nil {
			return nil, err
		}
	}
	return m, nil
}

// Mod exposes the embedded module base.
func (m *Model[T]) Mod() *nn.Module[T] { return &m.Module }

// Load builds the yolov2 architecture and loads weights.
// .safetensors states load by dotted parameter name; darknet .weights load
// in layer order (the released checkpoint format).
func Load[T gotorch.DType](weightsPath string) (*Model[T], error) {
	m, err := New[T]()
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
	if err := LoadV2Weights(m, weightsPath); err != nil {
		return nil, err
	}
	return m, nil
}

// LoadV2Weights consumes a darknet .weights stream (in cfg order) into the model.
func LoadV2Weights[T gotorch.DType](m *Model[T], path string) error {
	f, err := os.Open(path)
	if err != nil {
		return fmt.Errorf("goyolo/v2: open %s: %w", path, err)
	}
	defer f.Close()
	st, err := goyolo.ReadDarknetWeights(f)
	if err != nil {
		return err
	}
	cur := 0
	take := func(n int) ([]float32, error) {
		if cur+n > len(st) {
			return nil, fmt.Errorf("goyolo/v2: weights stream exhausted at %d (want %d more, have %d)", cur, n, len(st))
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
			return fmt.Errorf("goyolo/v2: %s wants %d values, got %d", name, numel, len(vals))
		}
		src, err := gotorch.New(toT2[T](vals), shape...)
		if err != nil {
			return err
		}
		_ = dst.SetRequiresGrad(false)
		if _, err := dst.CopyInplace(src); err != nil {
			return err
		}
		return nil
	}
	bi := 0
	for i, sp := range convTable {
		last := i == len(convTable)-1
		if last {
			v, err := take(sp.out)
			if err != nil {
				return err
			}
			if err := copyParam(fmt.Sprintf("conv%d.bias", i), m.convs[i].Bias(), v); err != nil {
				return err
			}
		} else {
			n := sp.out
			for _, tgt := range []struct {
				name string
				t    *gotorch.Tensor[T]
			}{{fmt.Sprintf("bn%d.bias", bi), m.bns[bi].Bias()}, {fmt.Sprintf("bn%d.weight", bi), m.bns[bi].Weight()},
				{fmt.Sprintf("bn%d.mean", bi), m.bns[bi].RunningMean()}, {fmt.Sprintf("bn%d.var", bi), m.bns[bi].RunningVar()}} {
				v, err := take(n)
				if err != nil {
					return err
				}
				if err := copyParam(tgt.name, tgt.t, v); err != nil {
					return err
				}
			}
			bi++
		}
		w, err := take(convCin[i] * sp.out * sp.k * sp.k)
		if err != nil {
			return err
		}
		if err := copyParam(fmt.Sprintf("conv%d.weight", i), m.convs[i].Weight(), w); err != nil {
			return err
		}
	}
	if cur != len(st) {
		return fmt.Errorf("goyolo/v2: %d unconsumed weight values (cfg mismatch)", len(st)-cur)
	}
	return nil
}

// toT2 converts the fp32 weight stream to the model dtype.
func toT2[T gotorch.DType](vals []float32) []T {
	out := make([]T, len(vals))
	for i, v := range vals {
		out[i] = numV2[T](float64(v))
	}
	return out
}

// numV2 is the fp32→dtype conversion helper (local copy; DType includes bool
// which blocks direct numeric conversion).
func numV2[T gotorch.DType](v float64) T {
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

// Forward returns the raw [B, 125, 13, 13] region input tensor. Rows follow
// darknet's model indexing (pools are rows too), so the route(-9)/(-1,-4)
// and reorg relative sources resolve exactly as darknet resolves them.
func (m *Model[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	m.Debug = m.Debug[:0]
	type rowPlan struct {
		conv  int // conv-table index, -1 for pool/route/reorg rows
		pool  bool
		from  []int // route sources: -1 = previous row, k = absolute row
		reorg bool
	}
	pools := map[int]bool{1: true, 3: true, 7: true, 11: true, 17: true}
	plan := make([]rowPlan, 31)
	for r := range 31 {
		plan[r] = rowPlan{conv: -1, pool: pools[r]}
	}
	convRows := map[int]int{0: 0, 2: 1, 4: 2, 5: 3, 6: 4, 8: 5, 9: 6, 10: 7, 12: 8, 13: 9, 14: 10, 15: 11, 16: 12, 18: 13, 19: 14, 20: 15, 21: 16, 22: 17, 23: 18, 24: 19, 26: 20, 29: 21, 30: 22}
	for r, ci := range convRows {
		plan[r].conv = ci
	}
	plan[25].from = []int{-9}
	plan[27].reorg = true
	plan[28].from = []int{-1, -4}

	rows := make([]*gotorch.Tensor[T], 31)
	y := x
	for r, pl := range plan {
		var out *gotorch.Tensor[T]
		var err error
		switch {
		case pl.conv >= 0:
			y, err = nn.Call(m.convs[pl.conv], y)
			if err != nil {
				return nil, fmt.Errorf("goyolo/v2: row %d: %w", r, err)
			}
			if pl.conv < len(m.bns) {
				if y, err = nn.Call(m.bns[pl.conv], y); err != nil {
					return nil, fmt.Errorf("goyolo/v2: row %d: %w", r, err)
				}
				out, err = y.LeakyReLU(numV2[T](leakySlope2))
			} else {
				// the final 125-filter conv is activation=linear per cfg;
				// leaky here would squash the region logits and halve
				// detection scores.
				out = y
			}
		case pl.pool:
			out, err = y.MaxPool2d([]int{2, 2}, []int{2, 2}, 0, 1)
		case pl.reorg:
			out, err = reorg(y)
		default: // route
			if len(pl.from) == 1 {
				out, err = rows[r+pl.from[0]], nil
			} else {
				ins := make([]*gotorch.Tensor[T], len(pl.from))
				for j, f := range pl.from {
					src := y
					if f != -1 {
						src = rows[r+f]
					}
					ins[j] = src
				}
				out, err = ins[0].Cat(ins[1:], 1)
			}
		}
		if err != nil {
			return nil, fmt.Errorf("goyolo/v2: row %d: %w", r, err)
		}
		rows[r] = out
		m.Debug = append(m.Debug, out)
		y = out
	}
	return y, nil
}

// reorg transcribes darknet's [reorg] layer exactly as the reference binary
// runs it: reorg_cpu(net.input, w, h, c, batch, stride, forward=0) writes
// out[i + w*(j + h*(k + c*b))] = x[w2 + W2*(h2 + H2*(c2 + oc*b))] with
// c2 = k%oc, off = k/oc, w2 = i*s + off%s, h2 = j*s + off/s (the flat
// fill-order couples the off split with the spatial interleave — not
// expressible as permute/reshape views, so resident inputs take a host
// round-trip through the gpu hooks; output stays resident for the next
// layer). Inference-only: backward on a resident grad is rejected
// explicitly (training runs on host tensors).
func reorg[T gotorch.DType](x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	s := x.Shape()
	b, c, h, w := s[0], s[1], s[2], s[3]
	stride := 2
	oc := c / (stride * stride)
	W2, H2 := w*stride, h*stride
	outN := b * (c * stride * stride) * (h / stride) * (w / stride)
	inIdx := make([]int, outN) // output position → input position
	for bb := range b {
		for k := range c {
			c2, off := k%oc, k/oc
			for j := range h {
				for i := range w {
					outIdx := i + w*(j+h*(k+c*bb))
					inIdx[outIdx] = (i*stride + off%stride) + W2*((j*stride+off/stride)+H2*(c2+oc*bb))
				}
			}
		}
	}
	outShape := []int{b, c * stride * stride, h / stride, w / stride}
	return gotorch.Custom("goyolo.v2reorg", []*gotorch.Tensor[T]{x},
		func() (*gotorch.Tensor[T], error) {
			if x.Impl.Dev != nil {
				// 驻留前向：索引 gather 内核（单 D2D，无宿主 round-trip，
				// CUDA Graph 捕获窗内合法）
				if gotorch.GPUHook == nil || gotorch.GPUHook.IndexGather == nil {
					return nil, fmt.Errorf("goyolo/v2: resident reorg needs gpu hooks (f32): %w", gpu.ErrUnsupported)
				}
				xf, ok := any(x).(*gotorch.Tensor[float32])
				if !ok {
					return nil, fmt.Errorf("goyolo/v2: resident reorg is f32-only")
				}
				idx64 := make([]int64, len(inIdx))
				for o, ii := range inIdx {
					idx64[o] = int64(ii)
				}
				o, handled, err := gotorch.GPUHook.IndexGather(xf, idx64, outShape)
				if err != nil {
					return nil, err
				}
				if !handled {
					return nil, fmt.Errorf("goyolo/v2: reorg gather hook did not handle")
				}
				return any(o).(*gotorch.Tensor[T]), nil
			}
			in := x.Data()
			out := make([]T, outN)
			for o, ii := range inIdx {
				out[o] = in[ii]
			}
			return gotorch.New(out, b, c*stride*stride, h/stride, w/stride)
		},
		func(g, _ *gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
			if g.Impl.Dev != nil {
				// 驻留梯度：索引散布累加内核（reorg 索引单射，原子退化
				// 为普通写；dst 预清零语义与宿主路径累加一致）
				if gotorch.GPUHook == nil || gotorch.GPUHook.IndexScatterAdd == nil {
					return nil, fmt.Errorf("goyolo/v2: reorg backward needs gpu hooks (f32): %w", gpu.ErrUnsupported)
				}
				gf, ok := any(g.ContiguousInto()).(*gotorch.Tensor[float32])
				if !ok {
					return nil, fmt.Errorf("goyolo/v2: reorg backward is f32-only")
				}
				idx64 := make([]int64, len(inIdx))
				for o, ii := range inIdx {
					idx64[o] = int64(ii)
				}
				o, handled, err := gotorch.GPUHook.IndexScatterAdd(gf, idx64, s)
				if err != nil {
					return nil, err
				}
				if !handled {
					return nil, fmt.Errorf("goyolo/v2: reorg scatter hook did not handle")
				}
				return []*gotorch.Tensor[T]{any(o).(*gotorch.Tensor[T])}, nil
			}
			gd := g.Data()
			gin := make([]T, b*c*h*w)
			for o, ii := range inIdx {
				gin[ii] = addV2(gin[ii], gd[o])
			}
			gt, err := gotorch.New(gin, s...)
			if err != nil {
				return nil, err
			}
			return []*gotorch.Tensor[T]{gt}, nil
		})
}

// addV2 adds two DType values via float64 (DType has no arithmetic).
func addV2[T gotorch.DType](a, b T) T {
	var z T
	switch any(z).(type) {
	case float32:
		return any(float32(float64(any(a).(float32)) + float64(any(b).(float32)))).(T)
	case float64:
		return any(any(a).(float64) + any(b).(float64)).(T)
	default:
		return any(any(a).(bool) || any(b).(bool)).(T)
	}
}

// Det is one decoded v2 detection in normalized [0,1] image coordinates.
type Det struct {
	X, Y, W, H float64
	Class      int
	Score      float64
}

func sigmoid[T float32 | float64](v T) T { return 1 / (1 + T(math.Exp(-float64(v)))) }

// DecodeRegion transcribes darknet's get_region_boxes + class softmax for
// the raw [B, 125, 13, 13] region tensor: 5 anchors per cell, entry
// ((n*25 + c)*H + row)*W + col. imW/imH (the source image size) trigger
// correct_region_boxes — the letterbox inverse mapping darknet applies so
// boxes come back in normalized source-image coordinates.
func DecodeRegion[T float32 | float64](y *gotorch.Tensor[T], confThres float64, imW, imH int) []Det {
	s := y.Shape()
	b, hw := s[0], s[2]*s[3]
	w, h := float64(s[3]), float64(s[2])
	d := y.Data()
	var out []Det
	for bb := range b {
		base := bb * numVals * hw
		for j := 0; j < s[2]; j++ {
			for i := 0; i < s[3]; i++ {
				for n := range numBoxes {
					at := func(c int) float64 { return float64(d[base+(n*numVals+c)*hw+j*s[3]+i]) }
					obj := float64(sigmoid(at(4)))
					if obj < confThres {
						continue
					}
					best, bestLogit := 0, math.Inf(-1)
					for c := range classes {
						if v := at(5 + c); float64(v) > bestLogit {
							bestLogit, best = float64(v), c
						}
					}
					sum := 0.0
					for c := range classes {
						sum += math.Exp(at(5+c) - bestLogit)
					}
					clsScore := math.Exp(at(5+best)-bestLogit) / sum
					score := obj * clsScore
					if score < confThres {
						continue
					}
					out = append(out, Det{
						X:     (float64(i) + float64(sigmoid(T(at(0))))) / w,
						Y:     (float64(j) + float64(sigmoid(T(at(1))))) / h,
						W:     math.Exp(at(2)) * anchors[2*n] / w,
						H:     math.Exp(at(3)) * anchors[2*n+1] / h,
						Class: best,
						Score: score,
					})
				}
			}
		}
	}
	if imW > 0 && imH > 0 {
		// correct_region_boxes (region_layer.c): map letterboxed net coords
		// back to source-image coordinates.
		netW, netH := float64(s[3]*32), float64(s[2]*32)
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
