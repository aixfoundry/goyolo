package goyolo

import (
	"os"

	"fmt"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
)

// ListForwarder is the contract for graph layers taking multiple inputs
// (Concat, Detect).
type ListForwarder[T gotorch.DType] interface {
	ForwardList(xs []*gotorch.Tensor[T]) (*gotorch.Tensor[T], error)
}

// Concat joins its inputs along dim; mirrors the yaml Concat layer.
type Concat[T gotorch.DType] struct {
	nn.Module[T]
	dim int
}

// NewConcat builds the layer for channel dim.
func NewConcat[T gotorch.DType](dim int) (*Concat[T], error) {
	return &Concat[T]{dim: dim}, nil
}

// Mod exposes the embedded module base for registration.
func (c *Concat[T]) Mod() *nn.Module[T] { return &c.Module }

// ForwardList concatenates all inputs.
func (c *Concat[T]) ForwardList(xs []*gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	return xs[0].Cat(xs[1:], c.dim)
}

// Upsample is the yaml nn.Upsample nearest ×2 passthrough to the gotorch module.
type Upsample[T gotorch.DType] struct {
	*nn.Upsample[T]
}

// NewUpsampleNearest builds the ×2 nearest module.
func NewUpsampleNearest[T gotorch.DType]() (*Upsample[T], error) {
	u, err := nn.NewUpsample[T]("nearest", 0, 2, false)
	if err != nil {
		return nil, err
	}
	return &Upsample[T]{u}, nil
}

// Mod exposes the gotorch module base for registration.
func (u *Upsample[T]) Mod() *nn.Module[T] { return &u.Upsample.Module }

// ModuleList mirrors torch nn.ModuleList: children registered under
// "0".."n-1" for checkpoint-compatible names, applied elementwise (each
// branch consumes its own input; Sequential would chain them instead).
type ModuleList[T gotorch.DType] struct {
	nn.Module[T]
	items []*nn.Sequential[T]
}

// NewModuleList registers the stages in order.
func NewModuleList[T gotorch.DType](items []*nn.Sequential[T]) (*ModuleList[T], error) {
	m := &ModuleList[T]{items: items}
	for i, it := range items {
		if err := m.RegisterModule(fmt.Sprint(i), &it.Module); err != nil {
			return nil, err
		}
	}
	return m, nil
}

// ForwardList applies stage i to xs[i]; Detect uses this per head branch.
func (m *ModuleList[T]) ForwardList(xs []*gotorch.Tensor[T]) ([]*gotorch.Tensor[T], error) {
	if len(xs) != len(m.items) {
		return nil, fmt.Errorf("goyolo: modulelist wants %d inputs, got %d", len(m.items), len(xs))
	}
	ys := make([]*gotorch.Tensor[T], len(xs))
	for i, x := range xs {
		y, err := nn.Call(m.items[i], x)
		if err != nil {
			return nil, err
		}
		ys[i] = y
	}
	return ys, nil
}

// DFL is the ultralytics Distribution Focal Loss integral module: a fixed
// arange conv reducing 4×regMax distribution channels to 4 box distances.
type DFL[T gotorch.DType] struct {
	nn.Module[T]
	conv *nn.Conv2d[T]
	c1   int
}

// NewDFL builds the module with weight = arange(c1) as [1,c1,1,1].
func NewDFL[T gotorch.DType](c1 int) (*DFL[T], error) {
	cv, err := nn.NewConv2d[T](c1, 1, [2]int{1, 1}, [2]int{1, 1}, [2]int{0, 0}, [2]int{1, 1}, false, 1)
	if err != nil {
		return nil, fmt.Errorf("goyolo: dfl conv: %w", err)
	}
	ar := make([]T, c1)
	for i := range ar {
		ar[i] = num[T](float64(i))
	}
	w, err := gotorch.New(ar, 1, c1, 1, 1)
	if err != nil {
		return nil, err
	}
	// ultralytics marks the fixed integral conv requires_grad_(False).
	if err := cv.Weight().SetRequiresGrad(false); err != nil {
		return nil, err
	}
	if _, err := cv.Weight().CopyInplace(w); err != nil {
		return nil, err
	}
	d := &DFL[T]{conv: cv, c1: c1}
	if err := d.RegisterModule("conv", &cv.Module); err != nil {
		return nil, err
	}
	return d, nil
}

// Forward decodes [b, 4*c1, a] distributions into [b, 4, a] distances.
func (d *DFL[T]) Forward(x *gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	s := x.Shape()
	if len(s) != 3 {
		return nil, fmt.Errorf("goyolo: dfl expects [b,4*c1,a], got %v", s)
	}
	b, a := s[0], s[2]
	r, err := x.Reshape(b, 4, d.c1, a)
	if err != nil {
		return nil, err
	}
	t, err := r.Transpose(2, 1)
	if err != nil {
		return nil, err
	}
	sm, err := t.Softmax(1)
	if err != nil {
		return nil, err
	}
	y, err := nn.Call(d.conv, sm)
	if err != nil {
		return nil, err
	}
	return y.Reshape(b, 4, a)
}

// debugShapes prints Detect input shapes when set (temporary aid).
var debugShapes = os.Getenv("GOYOLO_DEBUG_SHAPES") != ""

// Detect is the ultralytics v8-family anchor-free head: per-scale box (cv2)
// and class (cv3) branches, DFL decode, anchor decode to xywh×stride.
type Detect[T gotorch.DType] struct {
	nn.Module[T]
	cv2, cv3 *ModuleList[T]
	dfl      *DFL[T]
	// one2one branch of the end-to-end heads (YOLO26): structurally identical
	// deep copies of cv2/cv3, trained on detached features
	ooCV2, ooCV3 *ModuleList[T]
	nc           int
	strides      []int

	anchors *gotorch.Tensor[T] // [1,2,A] cached per shape key
	strideT *gotorch.Tensor[T] // [1,1,A]
	key     string
}

// NewDetect builds the head over per-level input channels and strides.
// dw selects the v11-style cv3 branch (DWConv+Conv pairs instead of two
// plain Convs); the box branch (cv2) is identical either way, matching the
// official checkpoints.
func NewDetect[T gotorch.DType](ch []int, nc int, strides []int, dw bool) (*Detect[T], error) {
	return newDetect[T](ch, nc, strides, dw, false, 16, false)
}

// NewDetectReg builds the head with an explicit reg_max: v26 checkpoints
// carry reg_max=1 — the box branch regresses 4 distances directly and the
// DFL integral disappears (the checkpoint stores no dfl parameters).
func NewDetectReg[T gotorch.DType](ch []int, nc int, strides []int, dw bool, regMax int) (*Detect[T], error) {
	return newDetect[T](ch, nc, strides, dw, false, regMax, false)
}

// NewDetectDual is NewDetect with the one2one training branch of the
// end-to-end heads built and registered (reg_max 16, DFL path).
func NewDetectDual[T gotorch.DType](ch []int, nc int, strides []int, dw bool) (*Detect[T], error) {
	return newDetect[T](ch, nc, strides, dw, false, 16, true)
}

// NewDetectRegDual is NewDetectReg with the one2one training branch of the
// end-to-end heads (torch one2one_cv2/one2one_cv3) built and registered, so
// a full-checkpoint state loads by name.
func NewDetectRegDual[T gotorch.DType](ch []int, nc int, strides []int, dw bool, regMax int) (*Detect[T], error) {
	return newDetect[T](ch, nc, strides, dw, false, regMax, true)
}

func newDetect[T gotorch.DType](ch []int, nc int, strides []int, dw, e2e bool, regMax int, dual bool) (*Detect[T], error) {
	d := &Detect[T]{nc: nc, strides: strides}
	c2 := max(16, ch[0]/4, regMax*4)
	c3 := max(ch[0], min(nc, 100))

	build := func(cout, mid int, branchDW bool) (*ModuleList[T], error) {
		stages := make([]*nn.Sequential[T], len(ch))
		for i, x := range ch {
			var head, tail nn.Forwarder[T]
			var err error
			if branchDW {
				var d1 *Conv[T]
				d1, err = NewDWConv[T](x, x, 3, 1, 1, true)
				if err != nil {
					return nil, err
				}
				head, err = NewConv[T](x, mid, 1, 1, 0, true)
				if err != nil {
					return nil, err
				}
				d2, err := NewDWConv[T](mid, mid, 3, 1, 1, true)
				if err != nil {
					return nil, err
				}
				tail, err = NewConv[T](mid, mid, 1, 1, 0, true)
				if err != nil {
					return nil, err
				}
				inner2, err := nn.NewSequential(d2, tail)
				if err != nil {
					return nil, err
				}
				inner1, err := nn.NewSequential(d1, head)
				if err != nil {
					return nil, err
				}
				last, err := nn.NewConv2d[T](mid, cout, [2]int{1, 1}, [2]int{1, 1}, [2]int{0, 0}, [2]int{1, 1}, true, 1)
				if err != nil {
					return nil, err
				}
				stages[i], err = nn.NewSequential(inner1, inner2, last)
				if err != nil {
					return nil, err
				}
				continue
			}
			head, err = NewConv[T](x, mid, 3, 1, 1, true)
			if err != nil {
				return nil, err
			}
			tail, err = NewConv[T](mid, mid, 3, 1, 1, true)
			if err != nil {
				return nil, err
			}
			last, err := nn.NewConv2d[T](mid, cout, [2]int{1, 1}, [2]int{1, 1}, [2]int{0, 0}, [2]int{1, 1}, true, 1)
			if err != nil {
				return nil, err
			}
			stages[i], err = nn.NewSequential(head, tail, last)
			if err != nil {
				return nil, err
			}
		}
		return NewModuleList(stages)
	}
	var err error
	branchNames := [2]string{"cv2", "cv3"}
	if e2e {
		branchNames = [2]string{"one2one_cv2", "one2one_cv3"}
	}
	if d.cv2, err = build(4*regMax, c2, false); err != nil { // box branch stays legacy
		return nil, err
	}
	if d.cv3, err = build(nc, c3, dw); err != nil {
		return nil, err
	}
	if regMax > 1 {
		if d.dfl, err = NewDFL[T](regMax); err != nil {
			return nil, err
		}
		if err := d.RegisterModule("dfl", &d.dfl.Module); err != nil {
			return nil, err
		}
	}
	if err := d.RegisterModule(branchNames[0], &d.cv2.Module); err != nil {
		return nil, err
	}
	if err := d.RegisterModule(branchNames[1], &d.cv3.Module); err != nil {
		return nil, err
	}
	if dual { // end-to-end heads: the one2one branch trains on detached features
		if d.ooCV2, err = build(4*regMax, c2, false); err != nil {
			return nil, err
		}
		if d.ooCV3, err = build(nc, c3, dw); err != nil {
			return nil, err
		}
		if err := d.RegisterModule("one2one_cv2", &d.ooCV2.Module); err != nil {
			return nil, err
		}
		if err := d.RegisterModule("one2one_cv3", &d.ooCV3.Module); err != nil {
			return nil, err
		}
	}
	return d, nil
}

// Mod exposes the embedded module base for registration.
func (d *Detect[T]) Mod() *nn.Module[T] { return &d.Module }

// ForwardList decodes the three levels into [b, 4+nc, sum(anchors)].
// ForwardListTrain returns the raw head outputs for the training loss: box
// distribution logits [b, regMax*4, A] and class logits [b, nc, A], both
// pre-DFL / pre-sigmoid, plus the per-level (h, w) feature shapes.
func (d *Detect[T]) ForwardListTrain(xs []*gotorch.Tensor[T]) (*gotorch.Tensor[T], *gotorch.Tensor[T], [][2]int, error) {
	box, shapes, err := catList(xs, d.cv2)
	if err != nil {
		return nil, nil, nil, err
	}
	cls, _, err := catList(xs, d.cv3)
	if err != nil {
		return nil, nil, nil, err
	}
	return box, cls, shapes, nil
}

// ForwardListTrainDual additionally runs the one2one branch on detached
// features (torch: x_detach keeps the one2one loss out of the backbone
// graph); box2/cls2 are nil on single-head heads.
func (d *Detect[T]) ForwardListTrainDual(xs []*gotorch.Tensor[T]) (*gotorch.Tensor[T], *gotorch.Tensor[T], *gotorch.Tensor[T], *gotorch.Tensor[T], [][2]int, error) {
	box, cls, shapes, err := d.ForwardListTrain(xs)
	if err != nil {
		return nil, nil, nil, nil, nil, err
	}
	if d.ooCV2 == nil {
		return box, cls, nil, nil, shapes, nil
	}
	detached := make([]*gotorch.Tensor[T], len(xs))
	for i, x := range xs {
		detached[i] = x.Detach()
	}
	box2, shapes2, err := catList(detached, d.ooCV2)
	if err != nil {
		return nil, nil, nil, nil, nil, err
	}
	cls2, _, err := catList(detached, d.ooCV3)
	if err != nil {
		return nil, nil, nil, nil, nil, err
	}
	if len(shapes2) != 0 {
		shapes = shapes2
	}
	return box, cls, box2, cls2, shapes, nil
}

// catList flattens the per-level head outputs to [b, c, A].
func catList[T gotorch.DType](xs []*gotorch.Tensor[T], head *ModuleList[T]) (*gotorch.Tensor[T], [][2]int, error) {
	ys, err := head.ForwardList(xs)
	if err != nil {
		return nil, nil, err
	}
	parts := make([]*gotorch.Tensor[T], len(ys))
	shapes := make([][2]int, len(ys))
	for i, y := range ys {
		s := y.Shape() // [b, c, h, w]
		shapes[i] = [2]int{s[2], s[3]}
		f, err := y.Reshape(s[0], s[1], s[2]*s[3])
		if err != nil {
			return nil, nil, err
		}
		parts[i] = f
	}
	out, err := parts[0].Cat(parts[1:], 2)
	return out, shapes, err
}

func (d *Detect[T]) ForwardList(xs []*gotorch.Tensor[T]) (*gotorch.Tensor[T], error) {
	if debugShapes {
		for i, x := range xs {
			fmt.Println("detect in", i, x.Shape())
		}
	}
	box, cls, _, err := d.ForwardListTrain(xs)
	if err != nil {
		return nil, err
	}
	dist := box
	if d.dfl != nil {
		if dist, err = d.dfl.Forward(box); err != nil {
			return nil, err
		}
	}
	a := dist.Shape()[2]
	key := fmt.Sprint(a, xs[0].Shape()[2], xs[0].Shape()[3])
	if d.key != key {
		if err := d.buildAnchors(xs, a); err != nil {
			return nil, err
		}
		d.key = key
	}
	// dist2bbox xywh: lt/rb = chunk(dist); x1y1 = anchor-lt; x2y2 = anchor+rb.
	parts, err := dist.Chunk(2, 1)
	if err != nil {
		return nil, err
	}
	lt, rb := parts[0], parts[1]
	x1y1, err := d.anchors.Sub(lt)
	if err != nil {
		return nil, err
	}
	x2y2, err := d.anchors.Add(rb)
	if err != nil {
		return nil, err
	}
	cxy, err := x1y1.Add(x2y2)
	if err != nil {
		return nil, err
	}
	if cxy, err = cxy.DivS(num[T](2)); err != nil {
		return nil, err
	}
	wh, err := x2y2.Sub(x1y1)
	if err != nil {
		return nil, err
	}
	boxes, err := cxy.Cat([]*gotorch.Tensor[T]{wh}, 1)
	if err != nil {
		return nil, err
	}
	boxes, err = boxes.Mul(d.strideT)
	if err != nil {
		return nil, err
	}
	cls, err = cls.Sigmoid()
	if err != nil {
		return nil, err
	}
	return boxes.Cat([]*gotorch.Tensor[T]{cls}, 1)
}

// buildAnchors caches anchor points [1,2,A] and strides [1,1,A] for the
// current level sizes, grid cell offset 0.5 (ultralytics make_anchors).
func (d *Detect[T]) buildAnchors(xs []*gotorch.Tensor[T], a int) error {
	// planar layout: [1,2,A] row 0 = all x, row 1 = all y (interleaved appends
	// would scramble the reshape).
	px := make([]T, 0, a)
	py := make([]T, 0, a)
	str := make([]T, 0, a)
	for i, x := range xs {
		s := x.Shape()
		h, w := s[2], s[3]
		for r := range h {
			for c := range w {
				px = append(px, num[T](float64(c)+0.5))
				py = append(py, num[T](float64(r)+0.5))
				str = append(str, num[T](float64(d.strides[i])))
			}
		}
	}
	pts := append(append(make([]T, 0, 2*a), px...), py...)
	ap, err := gotorch.New(pts, 1, 2, a)
	if err != nil {
		return err
	}
	st, err := gotorch.New(str, 1, 1, a)
	if err != nil {
		return err
	}
	d.anchors, d.strideT = ap, st
	return nil
}
