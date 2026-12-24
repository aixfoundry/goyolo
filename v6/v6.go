// Package v6 implements meituan YOLOv6 (n size, the 0.4.0 release
// checkpoint): the deployed EfficientRep backbone (RepVGG blocks fused to
// single 3x3 convs — the upstream switch_to_deploy mis-handles bias-less
// ConvModules, so the exporter fuses them itself), the RepBiFPANNeck with
// learned ConvTranspose upsampling, and the Efficient Decoupled Head
// (sigmoid classes, DFL box distribution projected by proj_conv).
//
// The head returns [1, 8400, 85] rows (xywh net pixels, conf 1, 80 class
// probabilities) level-major over anchor points (i+0.5, j+0.5); boxes use
// dist2bbox: center = anchor + (rb−lt)/2, wh = lt+rb, scaled by stride.
package v6

import (
	"fmt"
	"math"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"

	"github.com/aixfoundry/goyolo"
)

// numF converts a float constant to the tensor dtype; DType includes bool,
// which blocks direct numeric conversion.
func numF[T gotorch.DType](v float64) T {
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

// convModule is the darknet-style ConvModule: bias-free conv + BN (the
// activation is applied by the owner: ReLU in the neck/backbone, SiLU in
// the head). Checkpoint keys: block.conv.weight, block.bn.*.
type convModule[T gotorch.DType] struct {
	nn.Module[T]
	conv *nn.Conv2d[T]
	bn   *nn.BatchNorm2d[T]
}

func newConvModule[T gotorch.DType](cin, cout, k, s, p int) (*convModule[T], error) {
	cv, err := nn.NewConv2d[T](cin, cout, [2]int{k, k}, [2]int{s, s}, [2]int{p, p}, [2]int{1, 1}, false, 1)
	if err != nil {
		return nil, err
	}
	bn, err := nn.NewBatchNorm2d[T](cout, 0.03, 1e-3)
	if err != nil {
		return nil, err
	}
	c := &convModule[T]{conv: cv, bn: bn}
	if err := c.RegisterModule("conv", &cv.Module); err != nil {
		return nil, err
	}
	if err := c.RegisterModule("bn", &bn.Module); err != nil {
		return nil, err
	}
	return c, nil
}

func (c *convModule[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	o, err := c.conv.Forward(x)
	if err != nil {
		return nil, err
	}
	return c.bn.Forward(o)
}

// convBNAct wraps convModule under the "block" key with ReLU or SiLU.
type convBNAct[T gotorch.DType] struct {
	nn.Module[T]
	block *convModule[T]
	silu  bool
}

func newConvBNAct[T gotorch.DType](cin, cout, k, s, p int, silu bool) (*convBNAct[T], error) {
	b, err := newConvModule[T](cin, cout, k, s, p)
	if err != nil {
		return nil, err
	}
	c := &convBNAct[T]{block: b, silu: silu}
	if err := c.RegisterModule("block", &b.Module); err != nil {
		return nil, err
	}
	return c, nil
}

func (c *convBNAct[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	o, err := c.block.Forward(x)
	if err != nil {
		return nil, err
	}
	if c.silu {
		return o.SiLU()
	}
	return o.Relu()
}

// Mod exposes the embedded module base.
func (c *convBNAct[T]) Mod() *nn.Module[T] { return &c.Module }

// repVGG is the deployed RepVGGBlock: one 3x3 conv with bias + ReLU under
// the checkpoint key "rbr_reparam".
type repVGG[T gotorch.DType] struct {
	nn.Module[T]
	conv *nn.Conv2d[T]
}

func newRepVGG[T gotorch.DType](cin, cout, s int) (*repVGG[T], error) {
	cv, err := nn.NewConv2d[T](cin, cout, [2]int{3, 3}, [2]int{s, s}, [2]int{1, 1}, [2]int{1, 1}, true, 1)
	if err != nil {
		return nil, err
	}
	r := &repVGG[T]{conv: cv}
	if err := r.RegisterModule("rbr_reparam", &cv.Module); err != nil {
		return nil, err
	}
	return r, nil
}

func (r *repVGG[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	o, err := r.conv.Forward(x)
	if err != nil {
		return nil, err
	}
	return o.Relu()
}

// Mod exposes the embedded module base.
func (r *repVGG[T]) Mod() *nn.Module[T] { return &r.Module }

// repBlock is conv1 followed by (optional) sibling blocks.
type repBlock[T gotorch.DType] struct {
	nn.Module[T]
	conv1 *repVGG[T]
	block *stageList[T]
}

func newRepBlock[T gotorch.DType](cin, cout, n int) (*repBlock[T], error) {
	c1, err := newRepVGG[T](cin, cout, 1)
	if err != nil {
		return nil, err
	}
	r := &repBlock[T]{conv1: c1}
	if err := r.RegisterModule("conv1", &c1.Module); err != nil {
		return nil, err
	}
	if n > 1 {
		blocks := make([]*repVGG[T], n-1)
		bases := make([]*nn.Module[T], n-1)
		fwd := make([]nn.Forwarder[T], n-1)
		for i := range blocks {
			b, err := newRepVGG[T](cout, cout, 1)
			if err != nil {
				return nil, err
			}
			blocks[i], bases[i], fwd[i] = b, &b.Module, b
		}
		r.block, err = newStageList[T](fwd, bases)
		if err != nil {
			return nil, err
		}
		if err := r.RegisterModule("block", &r.block.Module); err != nil {
			return nil, err
		}
	}
	return r, nil
}

func (r *repBlock[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	o, err := r.conv1.Forward(x)
	if err != nil {
		return nil, err
	}
	if r.block != nil {
		return r.block.Forward(o)
	}
	return o, nil
}

// Mod exposes the embedded module base.
func (r *repBlock[T]) Mod() *nn.Module[T] { return &r.Module }

// biFusion is the neck's three-input fusion with learned transpose
// upsampling: cv3(cat(upsample(x0), cv1(x1), downsample(cv2(x2)))).
type biFusion[T gotorch.DType] struct {
	nn.Module[T]
	cv1, cv2, cv3 *convBNAct[T]
	up            *nn.ConvTranspose2d[T]
	down          *convBNAct[T]
}

func newBiFusion[T gotorch.DType](cin0, cin1, cin2, cout int) (*biFusion[T], error) {
	cv1, err := newConvBNAct[T](cin1, cout, 1, 1, 0, false)
	if err != nil {
		return nil, err
	}
	cv2, err := newConvBNAct[T](cin2, cout, 1, 1, 0, false)
	if err != nil {
		return nil, err
	}
	cv3, err := newConvBNAct[T](cout*3, cout, 1, 1, 0, false)
	if err != nil {
		return nil, err
	}
	up, err := nn.NewConvTranspose2d[T](cout, cout, [2]int{2, 2}, [2]int{2, 2}, [2]int{0, 0}, [2]int{1, 1}, [2]int{0, 0}, true)
	if err != nil {
		return nil, err
	}
	down, err := newConvBNAct[T](cout, cout, 3, 2, 1, false)
	if err != nil {
		return nil, err
	}
	b := &biFusion[T]{cv1: cv1, cv2: cv2, cv3: cv3, up: up, down: down}
	for _, e := range []struct {
		key string
		mod *convBNAct[T]
	}{{"cv1", cv1}, {"cv2", cv2}, {"cv3", cv3}, {"downsample", down}} {
		if err := b.RegisterModule(e.key, &e.mod.Module); err != nil {
			return nil, err
		}
	}
	// the checkpoint nests the transpose under upsample.upsample_transpose
	tr := &nn.Module[T]{}
	if err := tr.RegisterModule("upsample_transpose", &up.Module); err != nil {
		return nil, err
	}
	if err := b.RegisterModule("upsample", tr); err != nil {
		return nil, err
	}
	return b, nil
}

func (b *biFusion[T]) Forward(x0, x1, x2 *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	u, err := b.up.Forward(x0)
	if err != nil {
		return nil, err
	}
	a, err := b.cv1.Forward(x1)
	if err != nil {
		return nil, err
	}
	c2, err := b.cv2.Forward(x2)
	if err != nil {
		return nil, err
	}
	d, err := b.down.Forward(c2)
	if err != nil {
		return nil, err
	}
	cat, err := u.Cat([]*gotorch.Tensor[T]{a, d}, 1)
	if err != nil {
		return nil, err
	}
	return b.cv3.Forward(cat)
}

// Mod exposes the embedded module base.
func (b *biFusion[T]) Mod() *nn.Module[T] { return &b.Module }

// cspsppf is SimCSPSPPF under the checkpoint key "cspsppf".
type cspsppf[T gotorch.DType] struct {
	nn.Module[T]
	cv1, cv2, cv3, cv4, cv5, cv6, cv7 *convBNAct[T]
	mp                                *nn.MaxPool2d[T]
}

func newCSPSPPF[T gotorch.DType](cin, cout int) (*cspsppf[T], error) {
	c := int(cout / 2)
	mk := func(ci, co, k, p int) (*convBNAct[T], error) {
		return newConvBNAct[T](ci, co, k, 1, p, false)
	}
	var err error
	s := &cspsppf[T]{}
	if s.cv1, err = mk(cin, c, 1, 0); err != nil {
		return nil, err
	}
	if s.cv2, err = mk(cin, c, 1, 0); err != nil {
		return nil, err
	}
	if s.cv3, err = mk(c, c, 3, 1); err != nil {
		return nil, err
	}
	if s.cv4, err = mk(c, c, 1, 0); err != nil {
		return nil, err
	}
	if s.cv5, err = mk(4*c, c, 1, 0); err != nil {
		return nil, err
	}
	if s.cv6, err = mk(c, c, 3, 1); err != nil {
		return nil, err
	}
	if s.cv7, err = mk(2*c, cout, 1, 0); err != nil {
		return nil, err
	}
	if s.mp, err = nn.NewMaxPool2d[T]([2]int{5, 5}, [2]int{1, 1}, 2); err != nil {
		return nil, err
	}
	inner := &nn.Module[T]{}
	for _, e := range []struct {
		key string
		mod *convBNAct[T]
	}{{"cv1", s.cv1}, {"cv2", s.cv2}, {"cv3", s.cv3}, {"cv4", s.cv4},
		{"cv5", s.cv5}, {"cv6", s.cv6}, {"cv7", s.cv7}} {
		if err := inner.RegisterModule(e.key, &e.mod.Module); err != nil {
			return nil, err
		}
	}
	if err := inner.RegisterModule("m", &s.mp.Module); err != nil {
		return nil, err
	}
	if err := s.RegisterModule("cspsppf", inner); err != nil {
		return nil, err
	}
	return s, nil
}

func (s *cspsppf[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	c1, err := s.cv1.Forward(x)
	if err != nil {
		return nil, err
	}
	c3, err := s.cv3.Forward(c1)
	if err != nil {
		return nil, err
	}
	x1, err := s.cv4.Forward(c3)
	if err != nil {
		return nil, err
	}
	y0, err := s.cv2.Forward(x)
	if err != nil {
		return nil, err
	}
	y1, err := s.mp.Forward(x1)
	if err != nil {
		return nil, err
	}
	y2, err := s.mp.Forward(y1)
	if err != nil {
		return nil, err
	}
	y3, err := s.mp.Forward(y2)
	if err != nil {
		return nil, err
	}
	cat, err := x1.Cat([]*gotorch.Tensor[T]{y1, y2, y3}, 1)
	if err != nil {
		return nil, err
	}
	c5, err := s.cv5.Forward(cat)
	if err != nil {
		return nil, err
	}
	y3c, err := s.cv6.Forward(c5)
	if err != nil {
		return nil, err
	}
	cat2, err := y0.Cat([]*gotorch.Tensor[T]{y3c}, 1)
	if err != nil {
		return nil, err
	}
	return s.cv7.Forward(cat2)
}

// Mod exposes the embedded module base.
func (s *cspsppf[T]) Mod() *nn.Module[T] { return &s.Module }

// stageList mirrors torch nn.ModuleList: children under "0","1",…
type stageList[T gotorch.DType] struct {
	nn.Module[T]
	stages []nn.Forwarder[T]
}

func newStageList[T gotorch.DType](mods []nn.Forwarder[T], bases []*nn.Module[T]) (*stageList[T], error) {
	if len(mods) != len(bases) {
		return nil, fmt.Errorf("goyolo/v6: stage list length mismatch")
	}
	l := &stageList[T]{stages: mods}
	for i, base := range bases {
		if err := l.RegisterModule(fmt.Sprint(i), base); err != nil {
			return nil, err
		}
	}
	return l, nil
}

func (l *stageList[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	var err error
	for _, s := range l.stages {
		if x, err = s.Forward(x); err != nil {
			return nil, err
		}
	}
	return x, nil
}

// Mod exposes the embedded module base.
func (l *stageList[T]) Mod() *nn.Module[T] { return &l.Module }

// Model is a built v6 network.
type Model[T gotorch.DType] struct {
	nn.Module[T]
	bStem                  *repVGG[T]
	bEr2, bEr3, bEr4, bEr5 *stageList[T]
	nRed0                  *convBNAct[T]
	nBf0                   *biFusion[T]
	nRp4                   *repBlock[T]
	nRed1                  *convBNAct[T]
	nBf1                   *biFusion[T]
	nRp3                   *repBlock[T]
	nDs2                   *convBNAct[T]
	nRn3                   *repBlock[T]
	nDs1                   *convBNAct[T]
	nRn4                   *repBlock[T]
	hStems, hClsC, hRegC   *stageList[T]
	hClsP, hRegD, hRegP    *stageList[T]
	hProj                  *nn.Conv2d[T]
	bb, nk                 []*gotorch.Tensor[T]
}

// New builds the deployed architecture (no weights).
func New[T gotorch.DType]() (*Model[T], error) {
	m := &Model[T]{}
	reg := func(parent *nn.Module[T], key string, mod *nn.Module[T]) error {
		return parent.RegisterModule(key, mod)
	}

	// backbone
	var err error
	if m.bStem, err = newRepVGG[T](3, 16, 2); err != nil {
		return nil, err
	}
	bbModule := &nn.Module[T]{}
	mkER := func(cin, cout, n int) (*stageList[T], error) {
		s0, err := newRepVGG[T](cin, cout, 2)
		if err != nil {
			return nil, err
		}
		rb, err := newRepBlock[T](cout, cout, n)
		if err != nil {
			return nil, err
		}
		return newStageList[T]([]nn.Forwarder[T]{s0, rb}, []*nn.Module[T]{&s0.Module, &rb.Module})
	}
	if m.bEr2, err = mkER(16, 32, 2); err != nil {
		return nil, err
	}
	if m.bEr3, err = mkER(32, 64, 4); err != nil {
		return nil, err
	}
	if m.bEr4, err = mkER(64, 128, 6); err != nil {
		return nil, err
	}
	var sp *cspsppf[T]
	if sp, err = newCSPSPPF[T](256, 256); err != nil {
		return nil, err
	}
	var r5 *repBlock[T]
	if r5, err = newRepBlock[T](256, 256, 2); err != nil {
		return nil, err
	}
	s5, err := newRepVGG[T](128, 256, 2)
	if err != nil {
		return nil, err
	}
	if m.bEr5, err = newStageList[T]([]nn.Forwarder[T]{s5, r5, sp}, []*nn.Module[T]{&s5.Module, &r5.Module, sp.Mod()}); err != nil {
		return nil, err
	}
	for _, e := range []struct {
		key string
		mod *nn.Module[T]
	}{{"stem", &m.bStem.Module}, {"ERBlock_2", &m.bEr2.Module}, {"ERBlock_3", &m.bEr3.Module},
		{"ERBlock_4", &m.bEr4.Module}, {"ERBlock_5", &m.bEr5.Module}} {
		if err = reg(bbModule, e.key, e.mod); err != nil {
			return nil, err
		}
	}
	if err = m.RegisterModule("backbone", bbModule); err != nil {
		return nil, err
	}

	// neck
	if m.nRed0, err = newConvBNAct[T](256, 64, 1, 1, 0, false); err != nil {
		return nil, err
	}
	if m.nBf0, err = newBiFusion[T](64, 128, 64, 64); err != nil {
		return nil, err
	}
	if m.nRp4, err = newRepBlock[T](64, 64, 4); err != nil {
		return nil, err
	}
	if m.nRed1, err = newConvBNAct[T](64, 32, 1, 1, 0, false); err != nil {
		return nil, err
	}
	if m.nBf1, err = newBiFusion[T](32, 64, 32, 32); err != nil {
		return nil, err
	}
	if m.nRp3, err = newRepBlock[T](32, 32, 4); err != nil {
		return nil, err
	}
	if m.nDs2, err = newConvBNAct[T](32, 32, 3, 2, 1, false); err != nil {
		return nil, err
	}
	if m.nRn3, err = newRepBlock[T](64, 64, 4); err != nil {
		return nil, err
	}
	if m.nDs1, err = newConvBNAct[T](64, 64, 3, 2, 1, false); err != nil {
		return nil, err
	}
	if m.nRn4, err = newRepBlock[T](128, 128, 4); err != nil {
		return nil, err
	}
	nkModule := &nn.Module[T]{}
	for _, e := range []struct {
		key string
		mod *nn.Module[T]
	}{{"reduce_layer0", &m.nRed0.Module}, {"Bifusion0", &m.nBf0.Module}, {"Rep_p4", &m.nRp4.Module},
		{"reduce_layer1", &m.nRed1.Module}, {"Bifusion1", &m.nBf1.Module}, {"Rep_p3", &m.nRp3.Module},
		{"downsample2", &m.nDs2.Module}, {"Rep_n3", &m.nRn3.Module},
		{"downsample1", &m.nDs1.Module}, {"Rep_n4", &m.nRn4.Module}} {
		if err = reg(nkModule, e.key, e.mod); err != nil {
			return nil, err
		}
	}
	if err = m.RegisterModule("neck", nkModule); err != nil {
		return nil, err
	}

	// head
	ch := []int{32, 64, 128}
	mkHead := func(build func(c int) (nn.Forwarder[T], *nn.Module[T], error)) (*stageList[T], error) {
		mods := make([]nn.Forwarder[T], 3)
		bases := make([]*nn.Module[T], 3)
		for i, c := range ch {
			var err error
			if mods[i], bases[i], err = build(c); err != nil {
				return nil, err
			}
		}
		return newStageList[T](mods, bases)
	}
	if m.hStems, err = mkHead(func(c int) (nn.Forwarder[T], *nn.Module[T], error) {
		s, err := newConvBNAct[T](c, c, 1, 1, 0, true)
		return s, &s.Module, err
	}); err != nil {
		return nil, err
	}
	if m.hClsC, err = mkHead(func(c int) (nn.Forwarder[T], *nn.Module[T], error) {
		s, err := newConvBNAct[T](c, c, 3, 1, 1, true)
		return s, &s.Module, err
	}); err != nil {
		return nil, err
	}
	if m.hRegC, err = mkHead(func(c int) (nn.Forwarder[T], *nn.Module[T], error) {
		s, err := newConvBNAct[T](c, c, 3, 1, 1, true)
		return s, &s.Module, err
	}); err != nil {
		return nil, err
	}
	plain := func(cin, cout int) (nn.Forwarder[T], *nn.Module[T], error) {
		cv, err := nn.NewConv2d[T](cin, cout, [2]int{1, 1}, [2]int{1, 1}, [2]int{0, 0}, [2]int{1, 1}, true, 1)
		if err != nil {
			return nil, nil, err
		}
		return cv, &cv.Module, nil
	}
	if m.hClsP, err = mkHead(func(c int) (nn.Forwarder[T], *nn.Module[T], error) { return plain(c, 80) }); err != nil {
		return nil, err
	}
	if m.hRegD, err = mkHead(func(c int) (nn.Forwarder[T], *nn.Module[T], error) { return plain(c, 68) }); err != nil {
		return nil, err
	}
	if m.hRegP, err = mkHead(func(c int) (nn.Forwarder[T], *nn.Module[T], error) { return plain(c, 4) }); err != nil {
		return nil, err
	}
	if m.hProj, err = nn.NewConv2d[T](17, 1, [2]int{1, 1}, [2]int{1, 1}, [2]int{0, 0}, [2]int{1, 1}, false, 1); err != nil {
		return nil, err
	}
	detect := &nn.Module[T]{}
	for _, e := range []struct {
		key string
		mod *nn.Module[T]
	}{{"stems", &m.hStems.Module}, {"cls_convs", &m.hClsC.Module}, {"reg_convs", &m.hRegC.Module},
		{"cls_preds", &m.hClsP.Module}, {"reg_preds_dist", &m.hRegD.Module}, {"reg_preds", &m.hRegP.Module},
		{"proj_conv", &m.hProj.Module}} {
		if err = reg(detect, e.key, e.mod); err != nil {
			return nil, err
		}
	}
	// the checkpoint's detect.proj vector (unused by the graph) is carried
	// as a buffer so strict loading consumes it
	projLinspace := make([]T, 17)
	for i := range projLinspace {
		projLinspace[i] = numF[T](float64(i))
	}
	projBuf, err := gotorch.New(projLinspace, 17)
	if err != nil {
		return nil, err
	}
	if err = detect.RegisterBuffer("proj", projBuf); err != nil {
		return nil, err
	}
	if err = m.RegisterModule("detect", detect); err != nil {
		return nil, err
	}
	return m, nil
}

// Mod exposes the embedded module base.
func (m *Model[T]) Mod() *nn.Module[T] { return &m.Module }

// ForwardRaw runs the deployed network through the reg_preds/cls_preds
// heads and returns the packed raw predictions [1, 84, A]: rows [0:4] are
// the ltrb reg_preds in grid-cell units, rows [4:84] the class logits
// (pre-sigmoid), level blocks in 8/16/32 order (6400/1600/400 at 640²).
// Pure tensor ops end-to-end — safe on device-resident inputs; decode is
// the caller's job (Forward / DecodeRaw). Per-stage features land in
// m.bb / m.nk for parity drills.
func (m *Model[T]) ForwardRaw(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	m.bb = m.bb[:0]
	m.nk = m.nk[:0]

	b1, err := m.bStem.Forward(x)
	if err != nil {
		return nil, fmt.Errorf("goyolo/v6: stage stem: %w", err)
	}
	b2, err := m.bEr2.Forward(b1)
	if err != nil {
		return nil, fmt.Errorf("goyolo/v6: stage ER2: %w", err)
	}
	b3, err := m.bEr3.Forward(b2)
	if err != nil {
		return nil, fmt.Errorf("goyolo/v6: stage ER3: %w", err)
	}
	b4, err := m.bEr4.Forward(b3)
	if err != nil {
		return nil, fmt.Errorf("goyolo/v6: stage ER4: %w", err)
	}
	b5, err := m.bEr5.Forward(b4)
	if err != nil {
		return nil, fmt.Errorf("goyolo/v6: stage ER5: %w", err)
	}
	m.bb = append(m.bb, b2, b3, b4, b5)

	n0, err := m.nRed0.Forward(b5)
	if err != nil {
		return nil, fmt.Errorf("goyolo/v6: stage red0: %w", err)
	}
	bf0, err := m.nBf0.Forward(n0, b4, b3)
	if err != nil {
		return nil, fmt.Errorf("goyolo/v6: stage bf0: %w", err)
	}
	f0, err := m.nRp4.Forward(bf0)
	if err != nil {
		return nil, fmt.Errorf("goyolo/v6: stage rp4: %w", err)
	}
	n1, err := m.nRed1.Forward(f0)
	if err != nil {
		return nil, fmt.Errorf("goyolo/v6: stage red1: %w", err)
	}
	bf1, err := m.nBf1.Forward(n1, b3, b2)
	if err != nil {
		return nil, fmt.Errorf("goyolo/v6: stage bf1: %w", err)
	}
	p2, err := m.nRp3.Forward(bf1)
	if err != nil {
		return nil, fmt.Errorf("goyolo/v6: stage rp3: %w", err)
	}
	d1, err := m.nDs2.Forward(p2)
	if err != nil {
		return nil, fmt.Errorf("goyolo/v6: stage ds2: %w", err)
	}
	c1, err := d1.Cat([]*gotorch.Tensor[T]{n1}, 1)
	if err != nil {
		return nil, err
	}
	p1, err := m.nRn3.Forward(c1)
	if err != nil {
		return nil, fmt.Errorf("goyolo/v6: stage rn3: %w", err)
	}
	d0, err := m.nDs1.Forward(p1)
	if err != nil {
		return nil, fmt.Errorf("goyolo/v6: stage ds1: %w", err)
	}
	c0, err := d0.Cat([]*gotorch.Tensor[T]{n0}, 1)
	if err != nil {
		return nil, err
	}
	p0, err := m.nRn4.Forward(c0)
	if err != nil {
		return nil, fmt.Errorf("goyolo/v6: stage rn4: %w", err)
	}
	m.nk = append(m.nk, p2, p1, p0)

	feats := []*gotorch.Tensor[T]{p2, p1, p0}
	var regs, clss []*gotorch.Tensor[T]
	for lvl, f := range feats {
		s, err := m.hStems.stages[lvl].Forward(f)
		if err != nil {
			return nil, fmt.Errorf("goyolo/v6: stems.%d: %w", lvl, err)
		}
		clf, err := m.hClsC.stages[lvl].Forward(s)
		if err != nil {
			return nil, fmt.Errorf("goyolo/v6: cls_convs.%d: %w", lvl, err)
		}
		cls, err := m.hClsP.stages[lvl].Forward(clf)
		if err != nil {
			return nil, fmt.Errorf("goyolo/v6: cls_preds.%d: %w", lvl, err)
		}
		regf, err := m.hRegC.stages[lvl].Forward(s)
		if err != nil {
			return nil, fmt.Errorf("goyolo/v6: reg_convs.%d: %w", lvl, err)
		}
		// the distill_ns head skips DFL: reg_preds emits the ltrb distances
		// directly, in grid-cell units
		reg, err := m.hRegP.stages[lvl].Forward(regf)
		if err != nil {
			return nil, fmt.Errorf("goyolo/v6: reg_preds.%d: %w", lvl, err)
		}
		sd := reg.Shape()
		l := sd[2] * sd[3]
		// flatten to [1, C, l] — the decode's cell indexing already walks
		// this channel-major layout
		if regs, err = appendFlat(regs, reg, 4, l); err != nil {
			return nil, err
		}
		if clss, err = appendFlat(clss, cls, 80, l); err != nil {
			return nil, err
		}
	}
	regAll, err := regs[0].Cat(regs[1:], 2)
	if err != nil {
		return nil, err
	}
	clsAll, err := clss[0].Cat(clss[1:], 2)
	if err != nil {
		return nil, err
	}
	return regAll.Cat([]*gotorch.Tensor[T]{clsAll}, 1)
}

// appendFlat flattens a [B, C, h, w] head output to [B, C, h*w].
func appendFlat[T gotorch.DType](dst []*gotorch.Tensor[T], t *gotorch.Tensor[T], c, l int) ([]*gotorch.Tensor[T], error) {
	f, err := t.View(t.Shape()[0], c, l)
	if err != nil {
		return nil, fmt.Errorf("goyolo/v6: flatten head: %w", err)
	}
	return append(dst, f), nil
}

// decodeRows turns the packed raw predictions into the [1, 8400, 85]
// detection rows (xywh net pixels, conf 1, class probabilities).
func (m *Model[T]) decodeRows(raw *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	const N = 8400
	rows := make([]float32, N*85)
	sd := raw.Shape()
	a := sd[2]
	d := raw.Data()
	off := 0
	strides := []int{8, 16, 32}
	for lvl, feat := range m.nk {
		sfd := feat.Shape()
		h, wd := sfd[2], sfd[3]
		stride := float64(strides[lvl])
		base := off
		for j := range h {
			for i := range wd {
				cell := base + j*wd + i
				row := rows[off*85 : (off+1)*85]
				lt0 := atof64(d[cell])
				lt1 := atof64(d[a+cell])
				rb0 := atof64(d[2*a+cell])
				rb1 := atof64(d[3*a+cell])
				row[0] = float32((float64(i) + 0.5 + (rb0-lt0)/2) * stride)
				row[1] = float32((float64(j) + 0.5 + (rb1-lt1)/2) * stride)
				row[2] = float32((lt0 + rb0) * stride)
				row[3] = float32((lt1 + rb1) * stride)
				row[4] = 1
				for c := range 80 {
					row[5+c] = float32(1 / (1 + math.Exp(-float64(atof64(d[(4+c)*a+cell])))))
				}
				off++
			}
		}
	}
	out, err := gotorch.New(rows, 1, N, 85)
	if err != nil {
		return nil, err
	}
	return any(out).(*gotorch.Tensor[T]), nil
}

// Forward runs the deployed network and returns the [1, 8400, 85] detection
// rows (xywh net pixels, conf 1, class probabilities).
func (m *Model[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	raw, err := m.ForwardRaw(x)
	if err != nil {
		return nil, err
	}
	return m.decodeRows(raw)
}

// DecodeRaw decodes packed raw predictions ([1,84,A], ForwardRaw output)
// into NMS'd detections. Requires the same Model instance that produced
// raw (it carries the per-level dims in m.nk).
func (m *Model[T]) DecodeRaw(raw *gotorch.Tensor[T], confThres, iouThres float64) []goyolo.Det {
	rows, err := m.decodeRows(raw)
	if err != nil {
		return nil
	}
	dets := DecodeRows(rows, confThres)
	return NmsSort(dets, iouThres)
}

// ForwardTrain returns the raw training head outputs: the class logits
// [B, A, 80] (pre-sigmoid, A = 8400 anchors in level order 8/16/32) and the
// reg_preds_dist distribution logits [B, A, 68] (4 ltrb × 17 bins), exactly
// what ComputeLoss consumes (the deployed Forward decodes via reg_preds
// instead; the two reg branches are trained jointly in the distill_ns head).
func (m *Model[T]) ForwardTrain(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], *gotorch.Tensor[T], error) {
	b1, err := m.bStem.Forward(x)
	if err != nil {
		return nil, nil, fmt.Errorf("goyolo/v6: stage stem: %w", err)
	}
	b2, err := m.bEr2.Forward(b1)
	if err != nil {
		return nil, nil, fmt.Errorf("goyolo/v6: stage ER2: %w", err)
	}
	b3, err := m.bEr3.Forward(b2)
	if err != nil {
		return nil, nil, fmt.Errorf("goyolo/v6: stage ER3: %w", err)
	}
	b4, err := m.bEr4.Forward(b3)
	if err != nil {
		return nil, nil, fmt.Errorf("goyolo/v6: stage ER4: %w", err)
	}
	b5, err := m.bEr5.Forward(b4)
	if err != nil {
		return nil, nil, fmt.Errorf("goyolo/v6: stage ER5: %w", err)
	}
	n0, err := m.nRed0.Forward(b5)
	if err != nil {
		return nil, nil, fmt.Errorf("goyolo/v6: stage red0: %w", err)
	}
	bf0, err := m.nBf0.Forward(n0, b4, b3)
	if err != nil {
		return nil, nil, fmt.Errorf("goyolo/v6: stage bf0: %w", err)
	}
	f0, err := m.nRp4.Forward(bf0)
	if err != nil {
		return nil, nil, fmt.Errorf("goyolo/v6: stage rp4: %w", err)
	}
	n1, err := m.nRed1.Forward(f0)
	if err != nil {
		return nil, nil, fmt.Errorf("goyolo/v6: stage red1: %w", err)
	}
	bf1, err := m.nBf1.Forward(n1, b3, b2)
	if err != nil {
		return nil, nil, fmt.Errorf("goyolo/v6: stage bf1: %w", err)
	}
	p2, err := m.nRp3.Forward(bf1)
	if err != nil {
		return nil, nil, fmt.Errorf("goyolo/v6: stage rp3: %w", err)
	}
	d1, err := m.nDs2.Forward(p2)
	if err != nil {
		return nil, nil, fmt.Errorf("goyolo/v6: stage ds2: %w", err)
	}
	c1, err := d1.Cat([]*gotorch.Tensor[T]{n1}, 1)
	if err != nil {
		return nil, nil, err
	}
	p1, err := m.nRn3.Forward(c1)
	if err != nil {
		return nil, nil, fmt.Errorf("goyolo/v6: stage rn3: %w", err)
	}
	d0, err := m.nDs1.Forward(p1)
	if err != nil {
		return nil, nil, fmt.Errorf("goyolo/v6: stage ds1: %w", err)
	}
	c0, err := d0.Cat([]*gotorch.Tensor[T]{n0}, 1)
	if err != nil {
		return nil, nil, err
	}
	p0, err := m.nRn4.Forward(c0)
	if err != nil {
		return nil, nil, fmt.Errorf("goyolo/v6: stage rn4: %w", err)
	}
	feats := []*gotorch.Tensor[T]{p2, p1, p0}
	var clsParts, disParts []*gotorch.Tensor[T]
	for lvl, f := range feats {
		s, err := m.hStems.stages[lvl].Forward(f)
		if err != nil {
			return nil, nil, fmt.Errorf("goyolo/v6: stems.%d: %w", lvl, err)
		}
		clf, err := m.hClsC.stages[lvl].Forward(s)
		if err != nil {
			return nil, nil, fmt.Errorf("goyolo/v6: cls_convs.%d: %w", lvl, err)
		}
		cls, err := m.hClsP.stages[lvl].Forward(clf)
		if err != nil {
			return nil, nil, fmt.Errorf("goyolo/v6: cls_preds.%d: %w", lvl, err)
		}
		regf, err := m.hRegC.stages[lvl].Forward(s)
		if err != nil {
			return nil, nil, fmt.Errorf("goyolo/v6: reg_convs.%d: %w", lvl, err)
		}
		dis, err := m.hRegD.stages[lvl].Forward(regf)
		if err != nil {
			return nil, nil, fmt.Errorf("goyolo/v6: reg_preds_dist.%d: %w", lvl, err)
		}
		sd := dis.Shape()
		l := sd[2] * sd[3]
		// flatten(2).permute(0, 2, 1) inside the graph
		clf2, err := cls.Reshape(sd[0], 80, l)
		if err != nil {
			return nil, nil, err
		}
		clfT, err := clf2.Transpose(1, 2)
		if err != nil {
			return nil, nil, err
		}
		dis2, err := dis.Reshape(sd[0], 68, l)
		if err != nil {
			return nil, nil, err
		}
		disT, err := dis2.Transpose(1, 2)
		if err != nil {
			return nil, nil, err
		}
		clsParts = append(clsParts, clfT.Contiguous())
		disParts = append(disParts, disT.Contiguous())
	}
	clsOut, err := clsParts[0].Cat(clsParts[1:], 1)
	if err != nil {
		return nil, nil, err
	}
	disOut, err := disParts[0].Cat(disParts[1:], 1)
	if err != nil {
		return nil, nil, err
	}
	return any(clsOut).(*gotorch.Tensor[T]), any(disOut).(*gotorch.Tensor[T]), nil
}

// LoadWeights copies an exported deployed state into the model by name.
func (m *Model[T]) LoadWeights(st map[string]any) error {
	return goyolo.LoadStateTensors(&m.Module, st)
}

// Load builds the model and loads an exported deployed safetensors state.
func Load[T gotorch.DType](weightsPath string) (*Model[T], error) {
	m, err := New[T]()
	if err != nil {
		return nil, err
	}
	st, err := goyolo.LoadSafetensorsFile[T](weightsPath)
	if err != nil {
		return nil, err
	}
	if err := m.LoadWeights(st); err != nil {
		return nil, err
	}
	return m, nil
}

// DecodeRows turns the head rows into detections: per-row best class with
// conf threshold, boxes as net-input xyxy pixels (letterbox coords).
func DecodeRows[T gotorch.DType](y *gotorch.Tensor[T], confThres float64) []goyolo.Det {
	d := y.Data()
	s := y.Shape()
	var out []goyolo.Det
	for n := 0; n < s[1]; n++ {
		row := d[n*s[2] : (n+1)*s[2]]
		best, bestLogit := 0, math.Inf(-1)
		for c := 0; c < s[2]-5; c++ {
			if v := atof64(row[5+c]); v > bestLogit {
				bestLogit, best = v, c
			}
		}
		prob := atof64(row[5+best]) // already sigmoided by the head
		if prob < confThres {
			continue
		}
		x, yc, w, h := atof64(row[0]), atof64(row[1]), atof64(row[2]), atof64(row[3])
		out = append(out, goyolo.Det{
			Class: best,
			Score: float32(prob),
			X1:    float32(x - w/2),
			Y1:    float32(yc - h/2),
			X2:    float32(x + w/2),
			Y2:    float32(yc + h/2),
		})
	}
	return out
}

// NmsSort is per-class greedy suppression in score order.
func NmsSort(dets []goyolo.Det, thresh float64) []goyolo.Det {
	for i := 1; i < len(dets); i++ {
		for j := i; j > 0 && dets[j].Score > dets[j-1].Score; j-- {
			dets[j], dets[j-1] = dets[j-1], dets[j]
		}
	}
	sup := make([]bool, len(dets))
	var keep []goyolo.Det
	for i := range dets {
		if sup[i] {
			continue
		}
		keep = append(keep, dets[i])
		for j := i + 1; j < len(dets); j++ {
			if sup[j] || dets[j].Class != dets[i].Class {
				continue
			}
			ax1, ay1 := float64(dets[i].X1), float64(dets[i].Y1)
			ax2, ay2 := float64(dets[i].X2), float64(dets[i].Y2)
			bx1, by1 := float64(dets[j].X1), float64(dets[j].Y1)
			bx2, by2 := float64(dets[j].X2), float64(dets[j].Y2)
			inter := math.Max(0, math.Min(ax2, bx2)-math.Max(ax1, bx1)) * math.Max(0, math.Min(ay2, by2)-math.Max(ay1, by1))
			areaA := (ax2 - ax1) * (ay2 - ay1)
			areaB := (bx2 - bx1) * (by2 - by1)
			if inter/(areaA+areaB-inter) > thresh {
				sup[j] = true
			}
		}
	}
	return keep
}
