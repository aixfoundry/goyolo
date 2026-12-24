package goyolo

import (
	"fmt"
	"os"
	"slices"
	"strings"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"
)

// LoadStateTensors copies a name→tensor state (e.g. safetensors exported from
// an ultralytics checkpoint) into the module tree by exact dotted name.
// num_batches_tracked entries are accepted but ignored (content-free at
// inference); any state key with no module counterpart is an error, so
// architecture drift fails loudly instead of silently degrading.
func LoadStateTensors[T gotorch.DType](root *nn.Module[T], st map[string]any) error {
	used := make(map[string]bool)
	copyIn := func(name string, dst *gotorch.Tensor[T]) error {
		srcAny, ok := st[name]
		if !ok {
			return fmt.Errorf("goyolo: state missing %q", name)
		}
		src, ok := srcAny.(*gotorch.Tensor[T])
		if !ok {
			if strings.HasSuffix(name, "num_batches_tracked") {
				used[name] = true
				return nil
			}
			return fmt.Errorf("goyolo: state %q has dtype %T, want %T", name, srcAny, dst)
		}
		if !slices.Equal(dst.Shape(), src.Shape()) {
			return fmt.Errorf("goyolo: state %q shape %v, want %v", name, src.Shape(), dst.Shape())
		}
		// load_state_dict semantics: inference loading leaves no graph.
		if err := dst.SetRequiresGrad(false); err != nil {
			return fmt.Errorf("goyolo: state %q: %w", name, err)
		}
		if _, err := dst.CopyInplace(src); err != nil {
			return fmt.Errorf("goyolo: state %q: %w", name, err)
		}
		used[name] = true
		return nil
	}
	for name, p := range root.Parameters() {
		if err := copyIn(name, p); err != nil {
			return err
		}
	}
	for name, b := range root.Buffers() {
		if strings.HasSuffix(name, "num_batches_tracked") {
			used[name] = true
			continue
		}
		if err := copyIn(name, b); err != nil {
			return err
		}
	}
	for k := range st {
		if !used[k] && !strings.HasSuffix(k, "num_batches_tracked") {
			return fmt.Errorf("goyolo: state has unconsumed key %q (architecture mismatch)", k)
		}
	}
	return nil
}

// LoadStateTensorsLenient is LoadStateTensors tolerating missing entries:
// optional branches (the v26 one2one training head is absent from deploy
// exports) stay at their constructed values; unconsumed keys still error.
func LoadStateTensorsLenient[T gotorch.DType](root *nn.Module[T], st map[string]any) error {
	used := make(map[string]bool)
	missing := make(map[string]bool)
	for name, p := range root.Parameters() {
		if err := loadOne(st, used, missing, name, p); err != nil {
			return err
		}
	}
	for name, b := range root.Buffers() {
		if strings.HasSuffix(name, "num_batches_tracked") {
			continue
		}
		if err := loadOne(st, used, missing, name, b); err != nil {
			return err
		}
	}
	// every missing entry must belong to a uniformly-absent optional branch:
	// if any sibling of the branch loaded, partial states are a drift error
	branch := map[string]bool{}
	for name := range missing {
		branch[branchRoot(name)] = true
	}
	for name := range used {
		if r := branchRoot(name); branch[r] {
			return fmt.Errorf("goyolo: state partially covers optional branch %q", r)
		}
	}
	return nil
}

// branchRoot is the identity of the module subtree a state name belongs to:
// the first two dotted segments (e.g. "23.one2one_cv2") — top-level layer
// indexes host several independent branches.
func branchRoot(name string) string {
	d1 := strings.IndexByte(name, '.')
	if d1 < 0 {
		return name
	}
	d2 := strings.IndexByte(name[d1+1:], '.')
	if d2 < 0 {
		return name
	}
	return name[:d1+1+d2]
}

// loadOne copies one state entry, recording (instead of failing on) misses.
func loadOne[T gotorch.DType](st map[string]any, used, missing map[string]bool, name string, dst *gotorch.Tensor[T]) error {
	srcAny, ok := st[name]
	if !ok {
		missing[name] = true
		return nil
	}
	src, ok := srcAny.(*gotorch.Tensor[T])
	if !ok {
		if strings.HasSuffix(name, "num_batches_tracked") {
			used[name] = true
			return nil
		}
		return fmt.Errorf("goyolo: state %q has dtype %T, want %T", name, srcAny, dst)
	}
	if !slices.Equal(dst.Shape(), src.Shape()) {
		return fmt.Errorf("goyolo: state %q shape %v, want %v", name, src.Shape(), dst.Shape())
	}
	if err := dst.SetRequiresGrad(false); err != nil {
		return fmt.Errorf("goyolo: state %q: %w", name, err)
	}
	if _, err := dst.CopyInplace(src); err != nil {
		return fmt.Errorf("goyolo: state %q: %w", name, err)
	}
	used[name] = true
	return nil
}

// LoadSafetensorsFile reads a safetensors file into the map LoadST produces.
func LoadSafetensorsFile[T gotorch.DType](path string) (map[string]any, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("goyolo: open %s: %w", path, err)
	}
	defer f.Close()
	st, err := gotorch.LoadST(f)
	if err != nil {
		return nil, fmt.Errorf("goyolo: load %s: %w", path, err)
	}
	return st, nil
}

// SaveSafetensorsFile writes a name→tensor state as a safetensors file
// (the counterpart of LoadSafetensorsFile; tensors must be float32).
func SaveSafetensorsFile(path string, entries map[string]any) error {
	f, err := os.Create(path)
	if err != nil {
		return fmt.Errorf("goyolo: create %s: %w", path, err)
	}
	defer f.Close()
	if err := gotorch.SaveST(f, entries); err != nil {
		return fmt.Errorf("goyolo: save %s: %w", path, err)
	}
	return nil
}
