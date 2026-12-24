package v1

import (
	"fmt"
	"os"
	"path/filepath"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"

	"github.com/aixfoundry/goyolo"
)

type convSpec struct{ out, k, s int }

// convTable mirrors yolov1.cfg in order; pools follow convs 0, 1, 5, 15.
var convTable = []convSpec{
	{64, 7, 2}, {192, 3, 1},
	{128, 1, 1}, {256, 3, 1}, {256, 1, 1}, {512, 3, 1},
	{256, 1, 1}, {512, 3, 1}, {256, 1, 1}, {512, 3, 1}, {256, 1, 1}, {512, 3, 1}, {256, 1, 1}, {512, 3, 1},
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
	classes     = 20    // [detection] classes (VOC)
	leakySlope  = 0.1
	localKernel = 3
)

// Model is a built v1 network.
type Model[T gotorch.DType] struct {
	nn.Module[T]
	convs []*nn.Conv2d[T]
	bns   []*nn.BatchNorm2d[T]
	fc    *nn.Linear[T]

	localW    *gotorch.Tensor[T] // [49, 9216, 256] matmul layout (darknet stream transposed on load)
	localBias *gotorch.Tensor[T]
	Debug     []*gotorch.Tensor[T] // post-pool conv-block outputs, populated by Forward
}

// New builds the architecture (no weights). numBoxes is the [detection]
// num: the released yolov1.weights was trained with 2, repo cfg/yolov1.cfg
// says 3.
func New[T gotorch.DType](numBoxes int) (*Model[T], error) {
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
	m.localW, _ = gotorch.New(lw, localLocs, localKernel*localKernel*localIn, localC)
	m.localBias, _ = gotorch.New(make([]T, localC*localLocs), localC, localLocs)
	if err := m.RegisterParameter("local.weight", m.localW); err != nil {
		return nil, err
	}
	if err := m.RegisterParameter("local.bias", m.localBias); err != nil {
		return nil, err
	}
	fc, err := nn.NewLinear[T](fcIn, localLocs*(classes+numBoxes*5), true)
	if err != nil {
		return nil, fmt.Errorf("goyolo/v1: fc: %w", err)
	}
	m.fc = fc
	if err := m.RegisterModule("fc", &fc.Module); err != nil {
		return nil, err
	}
	return m, nil
}

// Load builds the yolov1 architecture (repo cfg num=3) and loads weights.
// .safetensors states load by dotted parameter name; darknet .weights load
// in layer order (the released checkpoint format).
func Load[T gotorch.DType](weightsPath string) (*Model[T], error) {
	m, err := New[T](3)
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
	if err := LoadV1Weights(m, weightsPath); err != nil {
		return nil, err
	}
	return m, nil
}

// Mod exposes the embedded module base.
func (m *Model[T]) Mod() *nn.Module[T] { return &m.Module }

// num1s converts an fp32 slice to the model dtype slice.
func num1s[T gotorch.DType](v []float32) []T {
	out := make([]T, len(v))
	for i, x := range v {
		out[i] = num1[T](float64(x))
	}
	return out
}

// num converts a float constant to the tensor dtype (local copy; DType
// includes bool which blocks direct numeric conversion).
func num1[T gotorch.DType](v float64) T {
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
		src, err := gotorch.New(num1s[T](vals), shape...)
		if err != nil {
			return err
		}
		_ = dst.SetRequiresGrad(false)
		if _, err := dst.CopyInplace(src); err != nil {
			return fmt.Errorf("goyolo/v1: %s: %w", name, err)
		}
		return nil
	}
	cin := 3
	for i, sp := range convTable {
		b, err := take(sp.out)
		if err != nil {
			return err
		}
		sc, err := take(sp.out)
		if err != nil {
			return err
		}
		mn, err := take(sp.out)
		if err != nil {
			return err
		}
		vr, err := take(sp.out)
		if err != nil {
			return err
		}
		w, err := take(cin * sp.out * sp.k * sp.k)
		if err != nil {
			return err
		}
		bn := m.bns[i]
		if err := copyParam(fmt.Sprintf("bn%d.bias", i), bn.Bias(), b); err != nil {
			return err
		}
		if err := copyParam(fmt.Sprintf("bn%d.weight", i), bn.Weight(), sc); err != nil {
			return err
		}
		if err := copyParam(fmt.Sprintf("bn%d.mean", i), bn.RunningMean(), mn); err != nil {
			return err
		}
		if err := copyParam(fmt.Sprintf("bn%d.var", i), bn.RunningVar(), vr); err != nil {
			return err
		}
		if err := copyParam(fmt.Sprintf("conv%d.weight", i), m.convs[i].Weight(), w); err != nil {
			return err
		}
		cin = sp.out
	}
	// [local]: per-location biases [n, loc], then weights [loc, n, k*k*c].
	lb, err := take(localC * localLocs)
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
	lwSrc, err := gotorch.New(lw, localLocs, localC, localKernel*localKernel*localIn)
	if err != nil {
		return err
	}
	lwT, err := lwSrc.Transpose(1, 2)
	if err != nil {
		return err
	}
	lwFlat, err := lwT.Contiguous().Reshape(lwT.Contiguous().Numel())
	if err != nil {
		return err
	}
	if err := copyParam("local.weight", m.localW, lwFlat.Data()); err != nil {
		return err
	}
	// [connected]: biases then weights; darknet stores [out, in] = Linear layout.
	fcOut := m.fc.Weight().Shape()[0]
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
	if err := copyParam("fc.weight", m.fc.Weight(), fw); err != nil {
		return err
	}
	if cur != len(st) {
		return fmt.Errorf("goyolo/v1: %d unconsumed weight values (cfg mismatch)", len(st)-cur)
	}
	return nil
}

// Forward returns the raw [B, 1715] prediction tensor (7*7*(20+3*5)).
func (m *Model[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	m.Debug = m.Debug[:0]
	for i, cv := range m.convs {
		y, err := nn.Call(cv, x)
		if err != nil {
			return nil, err
		}
		y, err = nn.Call(m.bns[i], y)
		if err != nil {
			return nil, err
		}
		if x, err = y.LeakyReLU(num1[T](leakySlope)); err != nil {
			return nil, err
		}
		m.Debug = append(m.Debug, x)
		if poolAfter[i] {
			if x, err = x.MaxPool2d([]int{2, 2}, []int{2, 2}, 0, 1); err != nil {
				return nil, err
			}
		}
	}
	// [local]: per-location weights — im2col then one batched matmul.
	p, err := x.ConstantPadNd([]int{1, 1, 1, 1}, num1[T](0))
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
	local, err = local.Transpose(1, 2) // [B, n, loc] — darknet local output layout
	if err != nil {
		return nil, err
	}
	local, err = local.Add(m.localBias) // [n, loc] per-location biases
	if err != nil {
		return nil, err
	}
	if local, err = local.LeakyReLU(num1[T](leakySlope)); err != nil {
		return nil, err
	}
	s = local.Shape()
	flat, err := local.Contiguous().Reshape(s[0], s[1]*s[2])
	if err != nil {
		return nil, err
	}
	m.Debug = append(m.Debug, flat) // fc input, for golden drill-down
	return nn.Call(m.fc, flat)
}

// Det is one decoded v1 detection in normalized image coordinates (darknet
// box semantics: center x/y).
type Det struct {
	X, Y, W, H float64
	Class      int
	Score      float64
}

// DecodeDetection transcribes darknet's 2016 get_detection_boxes for the raw
// [B, 49*(20+num*5)] prediction: segment layout (classes | box confidences |
// coords), linear x/y, squared w/h (cfg sqrt=1), plain class probs (cfg
// softmax=0) scaled by the per-box objectness.
func DecodeDetection[T float32 | float64](y *gotorch.Tensor[T], numBoxes int, confThres float64) []Det {
	s := y.Shape()
	locs := 7 * 7
	offConf := locs * classes
	offBox := locs * (classes + numBoxes)
	d := y.Data()
	var out []Det
	for bb := 0; bb < s[0]; bb++ {
		base := bb * s[1]
		for i := range locs {
			row, col := i/7, i%7
			for n := range numBoxes {
				conf := float64(d[base+offConf+i*numBoxes+n])
				xy := func(k int) float64 { return float64(d[base+offBox+(i*numBoxes+n)*4+k]) }
				best, bestScore := 0, confThres
				for c := range classes {
					if sc := conf * float64(d[base+i*classes+c]); sc > bestScore {
						bestScore, best = sc, c
					}
				}
				if bestScore <= confThres {
					continue
				}
				out = append(out, Det{
					X:     (xy(0) + float64(col)) / 7,
					Y:     (xy(1) + float64(row)) / 7,
					W:     xy(2) * xy(2),
					H:     xy(3) * xy(3),
					Class: best,
					Score: bestScore,
				})
			}
		}
	}
	return out
}
