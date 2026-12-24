package goyolo

import (
	"path/filepath"
	"slices"
	"testing"

	"github.com/aixfoundry/gotorch"
)

func TestSaveLoadSafetensorsRoundTrip(t *testing.T) {
	tests := []struct {
		key   string
		shape []int
	}{
		{"weight", []int{2, 3}},
		{"bias", []int{3}},
		{"nested.dot.name", []int{1, 1, 2}},
	}
	entries := map[string]any{}
	want := map[string][]float32{}
	for _, tc := range tests {
		n := 1
		for _, d := range tc.shape {
			n *= d
		}
		data := make([]float32, n)
		for i := range data {
			data[i] = float32(i)*0.5 - 1.25
		}
		tensor, err := gotorch.New(data, tc.shape...)
		if err != nil {
			t.Fatal(err)
		}
		entries[tc.key] = tensor
		want[tc.key] = data
	}
	path := filepath.Join(t.TempDir(), "state.safetensors")
	if err := SaveSafetensorsFile(path, entries); err != nil {
		t.Fatal(err)
	}
	got, err := LoadSafetensorsFile[float32](path)
	if err != nil {
		t.Fatal(err)
	}
	for key, wdata := range want {
		src, ok := got[key].(*gotorch.Tensor[float32])
		if !ok {
			t.Fatalf("key %q missing or wrong dtype", key)
		}
		if !slices.Equal(src.Data(), wdata) {
			t.Fatalf("key %q: data mismatch", key)
		}
	}
}
