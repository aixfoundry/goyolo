package v11

import (
	"fmt"
	"math"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"

	"github.com/aixfoundry/goyolo"
)

func refT(m map[string]any, k string) *gotorch.Tensor[float32] {
	return m[k].(*gotorch.Tensor[float32])
}

func cmp(name string, got, want *gotorch.Tensor[float32]) {
	g, w := got.Data(), want.Data()
	worst, at := 0.0, 0
	for i := range g {
		if d := math.Abs(float64(g[i] - w[i])); d > worst {
			worst, at = d, i
		}
	}
	fmt.Printf("%s: max abs %g at %d (got %g want %g)\n", name, worst, at, g[at], w[at])
}

func prefixStrip(st map[string]any, p string) map[string]any {
	out := make(map[string]any)
	for k, v := range st {
		if len(k) > len(p) && k[:len(p)] == p {
			out[k[len(p):]] = v
		}
	}
	return out
}

func TestC2PSASteps(t *testing.T) {
	golden, err := goyolo.LoadSafetensorsFile[float32]("../testdata/yolo11n_golden.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	ref, err := goyolo.LoadSafetensorsFile[float32]("../testdata/c2psa_ref.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	st, err := goyolo.LoadSafetensorsFile[float32]("../testdata/yolo11n.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	cv1, err := goyolo.NewConv[float32](256, 256, 1, 1, 0, true)
	if err != nil {
		t.Fatal(err)
	}
	if err := goyolo.LoadStateTensors[float32](&cv1.Module, prefixStrip(st, "10.cv1.")); err != nil {
		t.Fatal(err)
	}
	cv1.Train(false)
	y, err := nn.Call(cv1, refT(golden, "l9"))
	if err != nil {
		t.Fatal(err)
	}
	cmp("cv1_out", y, refT(ref, "a_c2psa_cv1"))
	parts, err := y.Chunk(2, 1)
	if err != nil {
		t.Fatal(err)
	}
	cmp("split_b", parts[1], refT(ref, "b_split"))

	qkvC, err := goyolo.NewConv[float32](128, 256, 1, 1, 0, false)
	if err != nil {
		t.Fatal(err)
	}
	if err := goyolo.LoadStateTensors[float32](&qkvC.Module, prefixStrip(st, "10.m.0.attn.qkv.")); err != nil {
		t.Fatal(err)
	}
	qkvC.Train(false)
	const nh, kd, hd = 2, 32, 64
	qkv, err := nn.Call(qkvC, refT(ref, "b_split"))
	if err != nil {
		t.Fatal(err)
	}
	cmp("qkv", qkv, refT(ref, "attn_qkv"))
	qkvR, err := qkv.Reshape(1, nh, kd*2+hd, 400)
	if err != nil {
		t.Fatal(err)
	}
	ps3, err := qkvR.SplitWithSizes([]int{kd, kd, hd}, 2)
	if err != nil {
		t.Fatal(err)
	}
	cmp("q", ps3[0], refT(ref, "attn_q"))
	cmp("v", ps3[2], refT(ref, "attn_v"))
	scale := math.Pow(float64(kd), -0.5)
	qScaled, err := ps3[0].MulS(float32(scale))
	if err != nil {
		t.Fatal(err)
	}
	qT, err := qScaled.Transpose(2, 3)
	if err != nil {
		t.Fatal(err)
	}
	mat, err := qT.MatMul(ps3[1])
	if err != nil {
		t.Fatal(err)
	}
	mat, err = mat.Softmax(3)
	if err != nil {
		t.Fatal(err)
	}
	cmp("attn_mat", mat, refT(ref, "attn_mat"))
	matT, err := mat.Transpose(2, 3)
	if err != nil {
		t.Fatal(err)
	}
	ctx, err := ps3[2].MatMul(matT)
	if err != nil {
		t.Fatal(err)
	}
	ctxF, err := ctx.Reshape(1, 128, 20, 20)
	if err != nil {
		t.Fatal(err)
	}
	cmp("ctx", ctxF, refT(ref, "attn_ctx"))
}
