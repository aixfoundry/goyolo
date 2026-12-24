// Command convert 把 v1/v2/v4 的 darknet .weights 转成 safetensors（无损，
// 纯 fp32 重排版），并内置验证：转换结果经各版本 Load(safetensors) 重载后
// 与 darknet 版前向逐位一致，不一致即拒绝写出。
//
//	go run ./cmd/convert -model v4 -weights testdata/yolov4.weights \
//	  -out testdata/yolov4.safetensors
package main

import (
	"flag"
	"fmt"
	"os"
	"slices"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/nn"

	"github.com/aixfoundry/goyolo"
	"github.com/aixfoundry/goyolo/v1"
	"github.com/aixfoundry/goyolo/v2"
	"github.com/aixfoundry/goyolo/v4"
)

// cand is one assembled model: its parameter root and inference forward.
type cand struct {
	root *nn.Module[float32]
	fwd  func(*gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error)
}

func build(name, weights string) *cand {
	switch name {
	case "v1":
		m, err := v1.Load[float32](weights)
		if err != nil {
			fail(err)
		}
		m.Train(false)
		return &cand{&m.Module, m.Forward}
	case "v2":
		m, err := v2.Load[float32](weights)
		if err != nil {
			fail(err)
		}
		m.Train(false)
		return &cand{&m.Module, m.Forward}
	case "v4":
		m, err := v4.Load[float32](weights)
		if err != nil {
			fail(err)
		}
		m.Train(false)
		return &cand{&m.Module, m.Forward}
	}
	fail(fmt.Errorf("unknown model %q", name))
	return nil
}

func main() {
	model := flag.String("model", "", "v1|v2|v4")
	weights := flag.String("weights", "", "darknet .weights source")
	out := flag.String("out", "", "safetensors output")
	flag.Parse()
	if *model == "" || *weights == "" || *out == "" {
		flag.Usage()
		os.Exit(2)
	}

	// 1) darknet 装配 + 加载（仓库既有路径）
	dark := build(*model, *weights)

	// 2) 命名参数 → safetensors
	entries := map[string]any{}
	for _, p := range nn.NamedParameters[float32](dark.root) {
		entries[p.Name] = p.Tensor
	}
	for name, b := range dark.root.Buffers() {
		entries[name] = b
	}
	// 临时文件保留 .safetensors 后缀：验证路径靠扩展名分发加载器
	tmp := *out + ".tmp.safetensors"
	if err := goyolo.SaveSafetensorsFile(tmp, entries); err != nil {
		fail(err)
	}

	// 3) 验证：safetensors 重载 + 前向逐位比对
	safe := build(*model, tmp)
	imgsz := map[string]int{"v1": 448, "v2": 416, "v4": 608}[*model]
	data := make([]float32, 1*3*imgsz*imgsz)
	for i := range data {
		data[i] = float32(i%97)*0.01 - 0.48
	}
	x, err := gotorch.New(data, 1, 3, imgsz, imgsz)
	if err != nil {
		fail(err)
	}
	yd, err := dark.fwd(x)
	if err != nil {
		fail(err)
	}
	ys, err := safe.fwd(x)
	if err != nil {
		fail(err)
	}
	if !slices.Equal(yd.Data(), ys.Data()) {
		fail(fmt.Errorf("bitwise mismatch: darknet vs safetensors forward differ"))
	}
	if err := os.Rename(tmp, *out); err != nil {
		fail(err)
	}
	fmt.Printf("converted %s → %s (%d tensors, forward bitwise-identical)\n", *weights, *out, len(entries))
}

func fail(err error) {
	fmt.Fprintln(os.Stderr, "convert:", err)
	os.Exit(1)
}
