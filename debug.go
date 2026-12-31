package goyolo

// debug.go：诊断开关薄封装——复用 gotorch 的 debug API 与统一 sink，包内
// 不设 env。各开关映射：
//   - DebugShapes   → Detect 逐输入形状行（TRACE 级，gotorch.SetSink 出口）
//   - GateVerbose   → 训练门 verbose golden dump（测试面，bool API）
//   - GateDump      → 门最终 state safetensors 落盘（bool API）
//   - V7LossTrace   → v7 assigner 统计行（TRACE 级，gotorch.SetSink 出口）

var (
	debugShapesOn bool
	gateVerboseOn bool
	gateDumpOn    bool
	v7TraceOn     bool
)

// SetDebugShapes toggles the Detect input-shape line.
func SetDebugShapes(on bool) { debugShapesOn = on }

// DebugShapes reports the switch.
func DebugShapes() bool { return debugShapesOn }

// SetGateVerbose toggles the training-gate verbose golden dump.
func SetGateVerbose(on bool) { gateVerboseOn = on }

// GateVerbose reports the switch.
func GateVerbose() bool { return gateVerboseOn }

// SetGateDump toggles the gate final-state safetensors dump.
func SetGateDump(on bool) { gateDumpOn = on }

// GateDump reports the switch.
func GateDump() bool { return gateDumpOn }

// SetV7LossTrace toggles the v7 assigner statistics line.
func SetV7LossTrace(on bool) { v7TraceOn = on }

// V7LossTrace reports the switch.
func V7LossTrace() bool { return v7TraceOn }

// debugShapes is the package-internal spelling (detect.go call site).
func debugShapes() bool { return debugShapesOn }
