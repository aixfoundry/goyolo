package goyolo

import (
	"github.com/aixfoundry/gotorch"
)

// debug.go：诊断开关薄封装——复用 gotorch 的 debug API 与统一 sink，包内
// 不设 env。slog 化映射（severity 主轴 Trace=流量行 / Debug=值摘要 /
// Info=生命周期 / Warn=降级）：
//   - SetDebugShapes → SetTrace(AreaTraceShapes) 流量行（Trace 级）
//   - GateVerbose / GateDump → 训练门测试面，bool API 保留
//   - SetV7LossTrace → SetTrace(AreaTraceAssigner) assigner 统计行
//
// SetDebugShapes/SetV7LossTrace 折叠进 gotorch.SetTrace 区域位——调用方
// 只面对一个开关模型（gotorch.SetTrace）；bool setter 保留为兼容 shim。

var (
	gateVerboseOn bool
	gateDumpOn    bool
)

// TraceShapes / TraceAssigner 是 goyolo 的区域位（占位 gotorch 位掩码
// 高位；语义=流量行过滤，不参与 gotorch 内部区域）。
const (
	TraceShapes   gotorch.TraceArea = 1 << 16
	TraceAssigner gotorch.TraceArea = 1 << 17
)

// SetDebugShapes toggles the Detect input-shape line (Trace-tier flow
// line; folded into the gotorch.SetTrace mask).
func SetDebugShapes(on bool) {
	if on {
		gotorch.SetTrace(gotorch.TraceAreas() | TraceShapes)
	} else {
		gotorch.SetTrace(gotorch.TraceAreas() &^ TraceShapes)
	}
}

// DebugShapes reports the switch.
func DebugShapes() bool { return gotorch.TraceOn(TraceShapes) }

// SetGateVerbose toggles the training-gate verbose golden dump.
func SetGateVerbose(on bool) { gateVerboseOn = on }

// GateVerbose reports the switch.
func GateVerbose() bool { return gateVerboseOn }

// SetGateDump toggles the gate final-state safetensors dump.
func SetGateDump(on bool) { gateDumpOn = on }

// GateDump reports the switch.
func GateDump() bool { return gateDumpOn }

// SetV7LossTrace toggles the v7 assigner statistics line (Trace-tier flow
// line; folded into the gotorch.SetTrace mask).
func SetV7LossTrace(on bool) {
	if on {
		gotorch.SetTrace(gotorch.TraceAreas() | TraceAssigner)
	} else {
		gotorch.SetTrace(gotorch.TraceAreas() &^ TraceAssigner)
	}
}

// V7LossTrace reports the switch.
func V7LossTrace() bool { return gotorch.TraceOn(TraceAssigner) }

// debugShapes is the package-internal spelling (detect.go call site).
func debugShapes() bool { return DebugShapes() }
