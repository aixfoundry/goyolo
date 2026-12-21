// Package v1 implements YOLOv1 from the darknet yolov1.cfg layer list:
// 24 conv+BN+LeakyReLU layers, the unshared-weight [local] layer, and the
// final connected layer producing S*S*(B*5+C) = 7*7*35 raw predictions at
// 448×448 input.
//
// Weights load from a darknet .weights float stream in cfg order (the
// official pjreddie.com download is dead; tools/make_v1_weights.py
// synthesizes a format-correct file, and any real mirror works too).
// Golden parity is verified against tools/export_v1_golden.py, an
// independent PyTorch transcription of the same cfg.
package v1

import (
	"fmt"
	"os"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"

	"github.com/aixfoundry/goyolo"
)

type convSpec struct{ out, k, s int }

// convTable mirrors yolov1.cfg in order; pools follow convs 0, 1, 5, 15.
var convTable = []convSpec{
	{64, 7, 2}, {192, 3, 1},
	{128, 1, 1}, {256, 3, 1}, {256, 1, 1}, {512, 3, 1},
	{256, 1, 1}, {512, 3, 1}, {256, 1, 1}, {512, 3, 1},
	{256, 1, 1}, {512, 3, 1}, {256, 1, 1}, {512, 3, 1},
	{512, 1, 1}, {1024, 3, 1},
	{512, 1, 1}, {1024, 3, 1}, {512, 1, 1}, {1024, 3, 1},
	{1024, 3, 1}, {1024, 3, 2}, {1024, 3, 1}, {1024, 3, 1},
}

var poolAfter = map[int]bool{0: true, 1: true, 5: true, 15: true}

const (
	localLocs   = 49 // local layer grid: 7×7
	localIn     = 1024
	localC      = 256
	fcIn        = 12544 // 7*7*256
	fcOut       = 1715  // 7*7*(20+3*5)
	leakySlope  = 0.1
	localKernel = 3
)

// Model is a built v1 network.
type Model[T gotorch.DType] struct {
	nn.Module[T]
	convs []*nn.Conv2d[T]
	bns   []*nn.BatchNorm2d[T]
	fc    *nn.Linear[T]

	localW    *gotorch.Tensor[T] // [196, localC, 9216] darknet [loc, n, k*k*c] darknet [loc, n, k*k*c]
	localBias *gotorch.Tensor[T]
}

// New builds the architecture for the class count (no weights). The v1
// head is fixed to VOC's 20 classes by the cfg-derived fcOut.
func New[T gotorch.DType]() (*Model[T], error) {
	m := &Model[T]{}
	cin := 3
	for i, sp := range convTable {
		cv, err := nn.NewConv2d[T](cin, sp.out, [2]int{sp.k, sp.k}, [2]int{sp.s, sp.s}, [2]int{sp.k / 2, sp.k / 2}, [2]int{1, 1}, false, 1)
		if err != nil {
			return nil, fmt.Errorf("goyolo/v1: conv %d: %w", i, err)
		}
		bn, err := nn.NewBatchNorm2d[T](sp.out, 0.1, 1e-5)
		if err != nil {
			return nil, err
		}
		m.convs = append(m.convs, cv)
		m.bns = append(m.bns, bn)
		if err := m.RegisterModule(fmt.Sprintf("conv%d", i), &cv.Module); err != nil {
			return nil, err
		}
		if err := m.RegisterModule(fmt.Sprintf("bn%d", i), &bn.Module); err != nil {
			return nil, err
		}
		cin = sp.out
	}
	lw := make([]T, localLocs*localC*localKernel*localKernel*localIn)
	lwT, err := gotorch.New(lw, localLocs, localKernel*localKernel*localIn, localC)
	if err != nil {
		return nil, fmt.Errorf("goyolo/v1: local weight: %w", err)
	}
	m.localW = lwT // darknet [loc, n, kkc] loaded transposed to [loc, kkc, n]
	m.localBias, err = gotorch.New(make([]T, localC), localC)
	if err != nil {
		return nil, fmt.Errorf("goyolo/v1: local bias: %w", err)
	}
	if err := m.RegisterParameter("local.weight", m.localW); err != nil {
		return nil, err
	}
	if err := m.RegisterParameter("local.bias", m.localBias); err != nil {
		return nil, err
	}
	fc, err := nn.NewLinear[T](fcIn, fcOut, true)
	if err != nil {
		return nil, fmt.Errorf("goyolo/v1: fc: %w", err)
	}
	m.fc = fc
	if err := m.RegisterModule("fc", &fc.Module); err != nil {
		return nil, err
	}
	return m, nil
}

// Mod exposes the embedded module base.
func (m *Model[T]) Mod() *nn.Module[T] { return &m.Module }

// LoadV1Weights consumes a darknet .weights file (header + float stream in
// cfg order) into the model.
func LoadV1Weights[T gotorch.DType](m *Model[T], path string) error {
	f, err := os.Open(path)
	if err != nil {
		return fmt.Errorf("goyolo/v1: open %s: %w", path, err)
	}
	defer f.Close()
	st, err := goyolo.ReadDarknetWeights(f)
	if err != nil {
		return err
	}
	cur := 0
	take := func(n int) ([]float32, error) {
		if cur+n > len(st) {
			return nil, fmt.Errorf("goyolo/v1: weights stream exhausted at %d (want %d more, have %d)", cur, n, len(st))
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
			return fmt.Errorf("goyolo/v1: %s wants %d values, got %d", name, numel, len(vals))
		}
		src, err := gotorch.New(toT[T](vals), shape...)
		if err != nil {
			return err
		}
		_ = dst.SetRequiresGrad(false)
		if _, err := dst.CopyInplace(src); err != nil {
			return err
		}
		return nil
	}
	cin := 3
	for i, sp := range convTable {
		n := sp.out
		for _, tgt := range []struct {
			name string
			t    *gotorch.Tensor[T]
		}{{fmt.Sprintf("bn%d.bias", i), m.bns[i].Bias()}, {fmt.Sprintf("bn%d.weight", i), m.bns[i].Weight()},
			{fmt.Sprintf("bn%d.mean", i), m.bns[i].RunningMean()}, {fmt.Sprintf("bn%d.var", i), m.bns[i].RunningVar()}} {
			v, err := take(n)
			if err != nil {
				return err
			}
			if err := copyParam(tgt.name, tgt.t, v); err != nil {
				return err
			}
		}
		w, err := take(n * cin * sp.k * sp.k)
		if err != nil {
			return err
		}
		if err := copyParam(fmt.Sprintf("conv%d.weight", i), m.convs[i].Weight(), w); err != nil {
			return err
		}
		cin = sp.out
	}
	// local: biases then weights in darknet [loc, n, k*k*c] order.
	lb, err := take(localC)
	if err != nil {
		return err
	}
	if err := copyParam("local.bias", m.localBias, lb); err != nil {
		return err
	}
	lw, err := take(localLocs * localC * localKernel * localKernel * localIn)
	if err != nil {
		return err
	}
	// stream is [loc, n, k*k*c]; the matmul wants [loc, k*k*c, n] — transpose.
	lwSrc, err := gotorch.New(toT[T](lw), localLocs, localC, localKernel*localKernel*localIn)
	if err != nil {
		return err
	}
	lwT, err := lwSrc.Transpose(1, 2)
	if err != nil {
		return err
	}
	_ = m.localW.SetRequiresGrad(false)
	if _, err := m.localW.CopyInplace(lwT.Contiguous()); err != nil {
		return err
	}
	// connected: biases then weights in [in, out] darknet order.
	fb, err := take(fcOut)
	if err != nil {
		return err
	}
	if err := copyParam("fc.bias", m.fc.Bias(), fb); err != nil {
		return err
	}
	fw, err := take(fcIn * fcOut)
	if err != nil {
		return err
	}
	// darknet stores [in, out]; Linear wants [out, in] — transpose on load.
	wr, err := gotorch.New(toT[T](fw), fcIn, fcOut)
	if err != nil {
		return err
	}
	wt, err := wr.Transpose(0, 1)
	if err != nil {
		return err
	}
	wt = wt.Contiguous()
	_ = m.fc.Weight().SetRequiresGrad(false)
	if _, err := m.fc.Weight().CopyInplace(wt); err != nil {
		return err
	}
	if cur != len(st) {
		return fmt.Errorf("goyolo/v1: %d unconsumed weight values (cfg mismatch)", len(st)-cur)
	}
	return nil
}

// num converts a float constant to the tensor dtype (local copy of the
// goyolo helper; DType includes bool which blocks direct conversion).
func num[T gotorch.DType](v float64) T {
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

// toT converts the fp32 weight stream to the model dtype (v1 checkpoints
// are always fp32 on disk).
func toT[T gotorch.DType](vals []float32) []T {
	out := make([]T, len(vals))
	for i, v := range vals {
		out[i] = num[T](float64(v))
	}
	return out
}

// Forward returns the raw [B, 1715] prediction tensor (7*7*(20+15)).
func (m *Model[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	for i, cv := range m.convs {
		y, err := nn.Call[T](cv, x)
		if err != nil {
			return nil, err
		}
		y, err = nn.Call[T](m.bns[i], y)
		if err != nil {
			return nil, err
		}
		if x, err = y.LeakyReLU(num[T](leakySlope)); err != nil {
			return nil, err
		}
		if poolAfter[i] {
			if x, err = x.MaxPool2d([]int{2, 2}, []int{2, 2}, 0, 1); err != nil {
				return nil, err
			}
		}
	}
	// [local]: per-location weights — im2col then one batched matmul.
	p, err := x.ConstantPadNd([]int{1, 1, 1, 1}, num[T](0))
	if err != nil {
		return nil, err
	}
	u, err := p.Unfold(2, localKernel, 1)
	if err != nil {
		return nil, err
	}
	u, err = u.Unfold(3, localKernel, 1)
	if err != nil {
		return nil, err
	}
	// u: [B, C, Ho, Wo, kh, kw] → [B, C*kh*kw, Ho*Wo]
	u, err = u.Transpose(2, 4)
	if err != nil {
		return nil, err
	}
	u, err = u.Transpose(3, 5)
	if err != nil {
		return nil, err
	}
	s := u.Shape()
	col, err := u.Contiguous().Reshape(s[0], s[1]*s[2]*s[3], s[4]*s[5])
	if err != nil {
		return nil, err
	}
	colT, err := col.Transpose(0, 2) // [loc, k, B]
	if err != nil {
		return nil, err
	}
	colT, err = colT.Transpose(1, 2) // [loc, B, k]
	if err != nil {
		return nil, err
	}
	local, err := colT.MatMul(m.localW) // [loc, B, n]
	if err != nil {
		return nil, err
	}
	local, err = local.Transpose(0, 1) // [B, loc, n]
	if err != nil {
		return nil, err
	}
	local, err = local.Add(m.localBias)
	if err != nil {
		return nil, err
	}
	s = local.Shape()
	outShape := []int{s[0], s[2], 7, 7}
	local, err = local.Contiguous().Reshape(outShape...)
	if err != nil {
		return nil, err
	}
	if local, err = local.LeakyReLU(num[T](leakySlope)); err != nil {
		return nil, err
	}
	s = local.Shape()
	flat, err := local.Reshape(s[0], s[1]*s[2]*s[3])
	if err != nil {
		return nil, err
	}
	return nn.Call[T](m.fc, flat)
}
