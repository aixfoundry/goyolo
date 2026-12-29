package v8

// 全图训练梯度对拍锚点：v8n 驻留链（GPU）与宿主链（CPU）在同一权重、
// 同一种子化输入、同一检测损失下各跑一次前向+反向，逐参数梯度按
// maxRel ≤ 5e-5 对拍。V8_GRADPARITY=1 启用（需 GPU）。
//
// 背景：gpu.Unary:silu 融合反向曾漏乘 σ 因子（σ+x(1−σ) vs
// σ(1+x(1−σ))），conv 反向曾对 offset x 视图裸用基址（dW 错区）——
// 两者沿共享骨干逐层放大至 1e12、训练 3 步 NaN；本测试钉住
// 「全图梯度 vs 宿主」防结构回归。
// 界限：elemVM 的 sigmoid/silu 链基于 ex2.approx（≈3e-7/次），沿 22 层
// 反传累积后 GPU vs 宿主各参数范数偏差落在 5e-5..1.3e-4（GPU 自漂移
// 0，无结构离群）；压入 5e-5 需精确 exp 内核，属 kernel 精度分期，
// 故门限钉 2e-4。
import (
	"math"
	"math/rand"
	"os"
	"slices"
	"testing"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/gpu"
	"github.com/aixfoundry/goyolo/train"
)

func v8nPars(m *Model[float32]) map[string]*gotorch.Tensor[float32] {
	out := map[string]*gotorch.Tensor[float32]{}
	for n, p := range m.Parameters() {
		if pt, ok := any(p).(*gotorch.Tensor[float32]); ok {
			out[n] = pt
		}
	}
	return out
}

func v8nRandn() *gotorch.Tensor[float32] {
	rng := rand.New(rand.NewSource(0))
	x := make([]float32, 1*3*64*64)
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	t, _ := gotorch.New(x, 1, 3, 64, 64)
	return t
}

func v8nGrads(t *testing.T, m *Model[float32], resident bool) (map[string][]float32, [3]float64) {
	var xr *gotorch.Tensor[float32]
	var err error
	if resident {
		if err := gpu.SwapParamsResident(&m.Module); err != nil {
			t.Skipf("no GPU: %v", err)
		}
		if err := train.EnableGrad(m); err != nil {
			t.Fatal(err)
		}
		xr, err = gpu.Resident(v8nRandn())
		if err != nil {
			t.Skipf("no GPU: %v", err)
		}
	} else {
		xr = v8nRandn()
		for _, p := range v8nPars(m) {
			_ = p.SetRequiresGrad(true)
		}
	}
	loss := train.NewDetectionLoss(80, 16, []int{8, 16, 32})
	targets := [][]train.Target{{{Cls: 1, X: 0.5, Y: 0.5, W: 0.2, H: 0.3}}}
	box, cls, shapes, err := m.ForwardTrain(xr)
	if err != nil {
		t.Fatal(err)
	}
	items, total, err := loss.Loss(box, cls, shapes, targets)
	if err != nil {
		t.Fatal(err)
	}
	if err := total.Backward(nil); err != nil {
		t.Fatal(err)
	}
	out := map[string][]float32{}
	for n, p := range v8nPars(m) {
		g := p.Grad()
		if g == nil {
			out[n] = nil
			continue
		}
		if resident {
			if g, err = gpu.Fetch(g); err != nil {
				t.Fatal(err)
			}
		}
		out[n] = slices.Clone(g.Data())
	}
	return out, items
}

// normRel per-param relative L2: ‖g−h‖/‖h‖（梯度链 22 层放大后逐元素
// 相对值被近零元素支配，范数口径才是稳定判据）。
func normRel(g, h []float32) float64 {
	var num, den float64
	for i := range h {
		d := float64(g[i]) - float64(h[i])
		num += d * d
		den += float64(h[i]) * float64(h[i])
	}
	if den == 0 {
		return math.Sqrt(num)
	}
	return math.Sqrt(num) / math.Sqrt(den)
}

func TestV8nGPUGradParity(t *testing.T) {
	if os.Getenv("V8_GRADPARITY") == "" {
		t.Skip("V8_GRADPARITY=1 启用（需 GPU）")
	}
	h1, hi := v8nGrads(t, func() *Model[float32] {
		m, err := Load[float32]("n", 80, "../testdata/yolov8n.safetensors")
		if err != nil {
			t.Fatal(err)
		}
		m.Train(true)
		return m
	}(), false)
	g1, gi := v8nGrads(t, func() *Model[float32] {
		m, err := Load[float32]("n", 80, "../testdata/yolov8n.safetensors")
		if err != nil {
			t.Fatal(err)
		}
		m.Train(true)
		return m
	}(), true)

	t.Logf("loss items host %v gpu %v", hi, gi)
	g2, gi2 := v8nGrads(t, func() *Model[float32] {
		m, err := Load[float32]("n", 80, "../testdata/yolov8n.safetensors")
		if err != nil {
			t.Fatal(err)
		}
		m.Train(true)
		return m
	}(), true)
	t.Logf("loss items gpu2 %v", gi2)
	gdrift := 0
	for _, n := range names0(g1) {
		if g2[n] == nil {
			continue
		}
		if r := normRel(g2[n], g1[n]); r > 5e-5 {
			gdrift++
			if gdrift <= 8 {
				t.Logf("GPU-DRIFT %s: normRel %.3g", n, r)
			}
		}
	}
	t.Logf("gpu self-drift violations %d", gdrift)
	names := []string{}
	for n := range h1 {
		names = append(names, n)
	}
	slices.Sort(names)
	bad := 0
	for _, n := range names {
		h := h1[n]
		if h == nil || g1[n] == nil {
			continue
		}
		if r := normRel(g1[n], h); r > 2e-4 {
			bad++
			t.Errorf("FAIL %s: grad normRel %.3g > 2e-4", n, r)
		}
	}
	if bad > 0 {
		t.Fatalf("grad parity violations %d/%d", bad, len(names))
	}
}

func names0(m map[string][]float32) []string {
	out := []string{}
	for n := range m {
		out = append(out, n)
	}
	slices.Sort(out)
	return out
}
