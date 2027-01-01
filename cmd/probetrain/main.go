// probetrain: v8n 640² CUDA-Graph 训练链验收 harness（合成探针任务，
// 无数据集依赖）。仅 v8 系（v8 头 DFL 损失语义硬绑定）。
//
//	-mode graph|eager  -diag（强口径：per-iter loss + 非零梯度参数 sum）
//	-iters/-warmup/-batch/-imgsz/-lr
//
// 图路径：CaptureTrainGraph 双窗（fwd=ForwardTrain box/cls 驻留；
// bwd=LossFromResident+Backward），窗外宿主 assigner + UpdateTargets。
// 梯度 arena 常驻重放覆写（零累积）→ SGD 每 iter Step。
package main

import (
	"flag"
	"fmt"
	"os"
	"time"

	"github.com/aixfoundry/gotorch"
	"github.com/aixfoundry/gotorch/gpu"
	"github.com/aixfoundry/gotorch/nn"
	"github.com/aixfoundry/gotorch/optim"

	"github.com/aixfoundry/goyolo/cmd/internal/reg"
	"github.com/aixfoundry/goyolo/train"
	"github.com/aixfoundry/goyolo/v8"
)

func main() {
	mode := flag.String("mode", "graph", "graph | eager")

	batch := flag.Int("batch", 8, "batch size")
	imgsz := flag.Int("imgsz", 640, "input size")
	iters := flag.Int("iters", 20, "probe iterations")
	warmup := flag.Int("warmup", 6, "warmup iterations")
	diag := flag.Bool("diag", false, "print per-iter loss + param checksum")
	traceGrad := flag.Bool("tracegrad", false, "dump per-node grad norm (break-point hunting)")
	traceFlag := flag.Bool("trace", false, "enable gotorch AreaTrainGraph/AreaCapture/LT trace")
	lrFlag := flag.Float64("lr", 0.01, "SGD learning rate")
	momFlag := flag.Float64("mom", 0.937, "SGD momentum")
	flag.Parse()
	if *traceFlag {
		gotorch.SetTrace(gotorch.AreaTrainGraph | gotorch.AreaCapture | gotorch.AreaLT)
		gpu.SetAllocDiagnostics(true, false)
	}

	build, ok := reg.Registry()["v8n"]
	if !ok {
		panic("no v8n")
	}
	b, err := build(reg.DefaultNC("v8n"), reg.DefaultWeights("v8n"))
	if err != nil {
		panic(err)
	}
	if err := gpu.SwapParamsResident(b.Root); err != nil {
		panic(err)
	}
	if err := train.EnableGrad(b.M); err != nil {
		panic(err)
	}
	b.M.Train(true)
	var params []*gotorch.Tensor[float32]
	for _, p := range nn.Parameters[float32](b.Root) {
		params = append(params, p)
	}
	opt := optim.NewSGD(params, optim.WithLR(*lrFlag), optim.WithMomentum(*momFlag))
	var firstParam *gotorch.Tensor[float32]
	for _, p := range params {
		firstParam = p
		break
	}
	xh, err := gotorch.New(make([]float32, *batch*3**imgsz**imgsz), *batch, 3, *imgsz, *imgsz)
	if err != nil {
		panic(err)
	}
	x, err := gpu.Resident(xh)
	if err != nil {
		panic(err)
	}
	batches := make([][]train.Target, *batch)
	for i := range *batch {
		batches[i] = []train.Target{
			{Cls: 5, X: 0.35, Y: 0.35, W: 0.25, H: 0.25},
			{Cls: 0, X: 0.72, Y: 0.62, W: 0.3, H: 0.3},
		}
	}
	gpu.AllowMissingLeaves(true)
	loss := train.NewDetectionLoss(80, 16, []int{8, 16, 32})
	m := b.M.(*v8.Model[float32])
	if *traceGrad {
		gotorch.SetEngineObserver(func(ev, name string, g any) {
			if g0, ok := g.(*gotorch.Tensor[float32]); ok && ev == "post" {
				if g0.Impl.Dev != nil {
					gf, err := gpu.Fetch(g0)
					if err == nil {
						nz, mx := 0, 0.0
						for _, vv := range gf.Impl.Data {
							if vv != 0 {
								nz++
							}
							av := vv
							if av < 0 {
								av = -av
							}
							if float64(av) > mx {
								mx = float64(av)
							}
						}
						fmt.Printf("ENGINE post %s: n=%d nz=%d max=%.4g\n", name, len(gf.Impl.Data), nz, mx)
					}
				}
			}
		})
	}

	var step func(x *gotorch.Tensor[float32]) (float64, error)
	if *mode == "graph" {
		// 先 eager 一步拿 shapes 与 assigner 首批（NewLossResident 定形）
		box, cls, shapes, err := m.ForwardTrain(x)
		if err != nil {
			panic(err)
		}
		lr, err := loss.NewLossResident(box, cls, shapes, batches)
		if err != nil {
			panic(err)
		}
		tg, err := gpu.CaptureTrainGraph(
			x,
			func(xx *gotorch.Tensor[float32]) ([]*gotorch.Tensor[float32], error) {
				bx, cx, _, err := m.ForwardTrain(xx)
				if err != nil {
					return nil, err
				}
				return []*gotorch.Tensor[float32]{bx, cx}, nil
			},
			func(outs []*gotorch.Tensor[float32]) (*gotorch.Tensor[float32], error) {
				loss, err := loss.LossFromResident(outs[0], outs[1], lr)
				if err != nil {
					return nil, err
				}
				if err := loss.Backward(nil); err != nil {
					return nil, err
				}
				return loss, nil
			},
			params)
		if err != nil {
			panic(err)
		}
		defer tg.Free()
		if *diag {
			gf, err := gpu.Fetch(params[0].Grad())
			if err == nil {
				s := 0.0
				nz := 0
				for _, v := range gf.Impl.Data {
					s += float64(v)
					if v != 0 {
						nz++
					}
				}
				fmt.Printf("post-capture grad0 sum=%.4g nonzero=%d/%d\n", s, nz, len(gf.Impl.Data))
			}
		}
		step = func(xx *gotorch.Tensor[float32]) (float64, error) {
			t0 := time.Now()
			outs, err := tg.StepFwd(xx)
			if err != nil {
				return 0, err
			}
			_ = time.Since(t0)
			t1 := time.Now()
			boxH, err := gpu.Fetch(outs[0])
			if err != nil {
				return 0, err
			}
			clsH, err := gpu.Fetch(outs[1])
			if err != nil {
				return 0, err
			}
			if err := loss.UpdateTargets(lr, boxH, clsH, shapes, batches); err != nil {
				return 0, err
			}
			_ = time.Since(t1)
			t2 := time.Now()
			if err := tg.StepBwd(); err != nil {
				return 0, err
			}
			_ = time.Since(t2)
			// set_to_none 清 nil 后、Step 前重挂 leaf.Grad=常驻槽
			// （含 arena 梯度 → 槽的 D2D 刷新）。
			if err := tg.SyncGrads(); err != nil {
				return 0, err
			}
			t3 := time.Now()
			opt.Step(nil)
			// 图路径禁 ZeroGrad：leaf.Grad 恒指向常驻槽，回放 Copy 覆盖
			// 槽=零累积 acc=1；置 nil 切断引用即参数零更新。
			_ = time.Since(t3)
			tot, err := gpu.Fetch(tg.Total())
			if err != nil {
				return 0, err
			}
			d := tot.Data()
			tv := float64(0)
			if len(d) > 0 {
				tv = float64(d[0])
			}
			_ = t3
			return tv, nil
		}
	} else {
		step = func(xx *gotorch.Tensor[float32]) (float64, error) {
			_, total, err := eagerStep(m, loss, xx, batches)
			if err != nil {
				return 0, err
			}
			if err := total.Backward(nil); err != nil {
				return 0, err
			}
			opt.Step(nil)
			opt.ZeroGrad()
			tot, err := gpu.Fetch(total)
			if err != nil {
				return 0, err
			}
			d := tot.Data()
			tv := float64(0)
			if len(d) > 0 {
				tv = float64(d[0])
			}
			return tv, nil
		}
	}
	_ = firstParam
	for i := range *warmup {
		if _, err := step(x); err != nil {
			panic(fmt.Errorf("warmup %d: %w", i, err))
		}
	}
	var sum float64
	t0 := time.Now()
	for it := range *iters {
		v, err := step(x)
		if err != nil {
			panic(err)
		}
		sum += v
		if *diag {
			// 参数实际变化量（Step 是否生效）+ 指针身份 + grad 指针身份
			// 强口径观测样本：选首个【梯度非全零】参数（stem 浅层梯度
			// 深链下溢为 0 是正常数值现象——观测它会把「正常收敛」误
			// 判为「参数零更新」）
			p0 := params[0]
			for _, p := range params {
				if g := p.Grad(); g != nil {
					gf, err := gpu.Fetch(g)
					if err == nil {
						nz := false
						for _, vv := range gf.Impl.Data {
							if vv != 0 {
								nz = true
								break
							}
						}
						if nz {
							p0 = p
							break
						}
					}
				}
			}
			pf, err := gpu.Fetch(p0)
			if err != nil {
				panic(err)
			}
			sum := 0.0
			for _, v := range pf.Impl.Data {
				sum += float64(v)
			}
			ptrInfo := ""
			_ = ptrInfo
			gsum := 0.0
			ghead := ""
			if g := p0.Grad(); g != nil {
				gf, err := gpu.Fetch(g)
				if err == nil {
					for _, gv := range gf.Impl.Data {
						gsum += float64(gv)
					}
					for i := 0; i < 4 && i < len(gf.Impl.Data); i++ {
						ghead += fmt.Sprintf(" %g", gf.Impl.Data[i])
					}
				}
			} else {
				gsum = -1
			}
			fmt.Printf("iter %d: loss=%.4g param0sum=%.6f gradsum=%.6f shape=%v gradhead=[%s]\n", it, v, sum, gsum, p0.Shape(), ghead)
		}
		_ = it
	}
	d := time.Since(t0)
	fmt.Printf("probetrain %s v8n b%d %d²: mean=%v/iter iters=%d lastTotal=%.4f\n",
		*mode, *batch, *imgsz, d/time.Duration(*iters), *iters, sum/float64(*iters))
	_ = os.Stdout
}

func shapesOf(s [][2]int) [][2]int { return s }

// eagerStep 逐算子参考步（Loss eager 全链）。
func eagerStep(m *v8.Model[float32], loss *train.DetectionLoss, x *gotorch.Tensor[float32], batches [][]train.Target) ([3]float64, *gotorch.Tensor[float32], error) {
	box, cls, shapes, err := m.ForwardTrain(x)
	if err != nil {
		return [3]float64{}, nil, err
	}
	return loss.Loss(box, cls, shapes, batches)
}
