package v2

import (
	"encoding/binary"
	"math"
	"os"
	"testing"

	"github.com/aixfoundry/gotorch"
)

// TestReorgAgainstDarknet feeds darknet's own layer-26 output (dumped from
// the reference binary) through the Go reorg and compares with darknet's
// layer-27 output. Pure-function level: no conv, no BN, no weights.
func TestReorgAgainstDarknet(t *testing.T) {
	in := readF32(t, "/tmp/opencode/dk_l26.bin")
	want := readF32(t, "/tmp/opencode/dk_l27.bin")
	x, err := gotorch.New(in, 1, 64, 26, 26)
	if err != nil {
		t.Fatal(err)
	}
	got, err := reorg[float32](x)
	if err != nil {
		t.Fatal(err)
	}
	g := got.Data()
	worst, bad := 0.0, 0
	for i := range g {
		if math.IsNaN(float64(g[i])) || math.Abs(float64(g[i]-want[i])) > 1e-6 {
			bad++
			if math.Abs(float64(g[i]-want[i])) > worst {
				worst = math.Abs(float64(g[i] - want[i]))
			}
		}
	}
	t.Logf("reorg: %d/%d mismatched, worst %g", bad, len(g), worst)
	if bad > 0 {
		t.Fatalf("reorg layout diverges from darknet")
	}
}

func readF32(t *testing.T, path string) []float32 {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Skipf("dump missing: %v", err)
	}
	out := make([]float32, len(b)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return out
}
