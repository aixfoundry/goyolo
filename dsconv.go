package goyolo

import (
	"fmt"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
)

// DSConv is the v13 basic depthwise-separable block: dw (depthwise, no
// bias/BN), pw (1×1, no bias), shared BN, SiLU. The iMoonLab checkpoint
// registers the two convs and one BN as "dw"/"pw"/"bn".
type DSConv[T gotorch.DType] struct {
	nn.Module[T]
	dw, pw *nn.Conv2d[T]
	bn     *nn.BatchNorm2d[T]
}

// NewDSConv builds the block; padding follows the ultralytics DSConv default
// p = d*(k-1)/2 when the caller passes p < 0.
func NewDSConv[T gotorch.DType](c1, c2, k, s, d int) (*DSConv[T], error) {
	p := (d * (k - 1)) / 2
	dw, err := nn.NewConv2d[T](c1, c1, [2]int{k, k}, [2]int{s, s}, [2]int{p, p}, [2]int{d, d}, false, c1)
	if err != nil {
		return nil, fmt.Errorf("goyolo: dsconv dw: %w", err)
	}
	pw, err := nn.NewConv2d[T](c1, c2, [2]int{1, 1}, [2]int{1, 1}, [2]int{0, 0}, [2]int{1, 1}, false, 1)
	if err != nil {
		return nil, fmt.Errorf("goyolo: dsconv pw: %w", err)
	}
	bn, err := nn.NewBatchNorm2d[T](c2, 0.03, 1e-3)
	if err != nil {
		return nil, fmt.Errorf("goyolo: dsconv bn: %w", err)
	}
	m := &DSConv[T]{dw: dw, pw: pw, bn: bn}
	for _, r := range []struct {
		key string
		mod *nn.Module[T]
	}{{"dw", &dw.Module}, {"pw", &pw.Module}, {"bn", &bn.Module}} {
		if err := m.RegisterModule(r.key, r.mod); err != nil {
			return nil, err
		}
	}
	return m, nil
}

// Mod exposes the embedded module base for registration.
func (m *DSConv[T]) Mod() *nn.Module[T] { return &m.Module }

// Forward runs SiLU(BN(pw(dw(x)))).
func (m *DSConv[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	y, err := m.dw.Forward(x)
	if err != nil {
		return nil, err
	}
	if y, err = m.pw.Forward(y); err != nil {
		return nil, err
	}
	if y, err = m.bn.Forward(y); err != nil {
		return nil, err
	}
	return y.SiLU()
}

// DSBottleneck is the v13 lightweight bottleneck: two DSConvs (k1 then
// dilated k2) with an optional residual.
type DSBottleneck[T gotorch.DType] struct {
	nn.Module[T]
	cv1, cv2 *DSConv[T]
	add      bool
}

// NewDSBottleneck builds cv1→cv2; hidden = c2*e (e=1.0 at every v13 call
// site). The residual only applies when shapes match and shortcut is set.
func NewDSBottleneck[T gotorch.DType](c1, c2, k1, k2, d2 int, e float64, shortcut bool) (*DSBottleneck[T], error) {
	hidden := int(float64(c2) * e)
	cv1, err := NewDSConv[T](c1, hidden, k1, 1, 1)
	if err != nil {
		return nil, err
	}
	cv2, err := NewDSConv[T](hidden, c2, k2, 1, d2)
	if err != nil {
		return nil, err
	}
	b := &DSBottleneck[T]{cv1: cv1, cv2: cv2, add: shortcut && c1 == c2}
	if err := b.RegisterModule("cv1", &cv1.Module); err != nil {
		return nil, err
	}
	if err := b.RegisterModule("cv2", &cv2.Module); err != nil {
		return nil, err
	}
	return b, nil
}

// Mod exposes the embedded module base for registration.
func (b *DSBottleneck[T]) Mod() *nn.Module[T] { return &b.Module }

// Forward runs cv2(cv1(x)) plus the residual when add.
func (b *DSBottleneck[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	y, err := nn.Call(b.cv1, x)
	if err != nil {
		return nil, err
	}
	if y, err = nn.Call(b.cv2, y); err != nil {
		return nil, err
	}
	if !b.add {
		return y, nil
	}
	return x.Add(y)
}

// DSC3k is the v13 C3 graph whose branch chains n DSBottlenecks. Same
// cv1/cv2/cv3/m names as the plain C3k composite in the checkpoint.
type DSC3k[T gotorch.DType] struct {
	nn.Module[T]
	cv1, cv2, cv3 *Conv[T]
	botts         []*DSBottleneck[T]
}

// NewDSC3k builds the block (plain Convs outside, DSBottlenecks inside).
func NewDSC3k[T gotorch.DType](c1, c2, n int, shortcut bool, e float64, k1, k2, d2 int) (*DSC3k[T], error) {
	hidden := int(float64(c2) * e)
	cv1, err := NewConv[T](c1, hidden, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	cv2, err := NewConv[T](c1, hidden, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	cv3, err := NewConv[T](2*hidden, c2, 1, 1, 0, true)
	if err != nil {
		return nil, err
	}
	c := &DSC3k[T]{cv1: cv1, cv2: cv2, cv3: cv3}
	stages := make([]nn.Forwarder[T], n)
	for i := range n {
		bn, err := NewDSBottleneck[T](hidden, hidden, k1, k2, d2, 1.0, shortcut)
		if err != nil {
			return nil, err
		}
		c.botts = append(c.botts, bn)
		stages[i] = bn
	}
	seq, err := nn.NewSequential(stages...)
	if err != nil {
		return nil, err
	}
	for _, r := range []struct {
		key string
		mod *nn.Module[T]
	}{{"cv1", &cv1.Module}, {"cv2", &cv2.Module}, {"cv3", &cv3.Module}, {"m", &seq.Module}} {
		if err := c.RegisterModule(r.key, r.mod); err != nil {
			return nil, err
		}
	}
	return c, nil
}

// Mod exposes the embedded module base for registration.
func (c *DSC3k[T]) Mod() *nn.Module[T] { return &c.Module }

// Forward runs cv3(cat(m(cv1(x)), cv2(x))).
func (c *DSC3k[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	y1, err := nn.Call(c.cv1, x)
	if err != nil {
		return nil, err
	}
	y2, err := nn.Call(c.cv2, x)
	if err != nil {
		return nil, err
	}
	for _, bn := range c.botts {
		if y1, err = bn.Forward(y1); err != nil {
			return nil, err
		}
	}
	cat, err := y1.Cat([]*gotorch.Tensor[T]{y2}, 1)
	if err != nil {
		return nil, err
	}
	return nn.Call(c.cv3, cat)
}

// NewDSC3k2 builds the v13 C2f graph with DS inner blocks: DSBottlenecks
// (dsc3k=false, k1/k2 kernels) or a DSC3k composite (dsc3k=true).
func NewDSC3k2[T gotorch.DType](c1, c2, n int, dsc3k bool, e float64, shortcut bool) (*C3k2[T], error) {
	return newC3k2G[T](c1, c2, n, e, func(hidden int) (nn.Forwarder[T], error) {
		if dsc3k {
			return NewDSC3k[T](hidden, hidden, 2, shortcut, 1.0, 3, 7, 1)
		}
		return NewDSBottleneck[T](hidden, hidden, 3, 7, 1, 1.0, shortcut)
	})
}
