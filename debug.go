package goyolo

import (
	"os"

	"github.com/aixfoundry/gotorch"
)

// debug.go：诊断开关的薄封装——复用 gotorch 的 debug API，包内不再自设
// env。各开关映射：
//   - DebugShapes   → gotorch.SetDebug(Trace) 档（Detect 逐输入形状行）
//   - GateVerbose   → 训练门 verbose golden dump（测试面，bool API）
//   - GateDump      → 门最终 state safetensors 落盘（bool API）
//   - V7LossTrace   → v7 assigner 统计行（gotorch.SetTrace 区域位）

// debugShapes reports the Detect per-input shape line switch (original
// GOYOLO_DEBUG_SHAPES; seeded from the env once for the CLI, runtime
// toggle via SetDebugShapes).
var debugShapesOn = os.Getenv("GOYOLO_DEBUG_SHAPES") != ""

// gateVerboseSeed / gateDumpSeed seed the training-gate switches from env
// once (test-driver convenience; runtime toggles via the setters).
var (
	gateVerboseSeed = os.Getenv("GATE_VERBOSE") != ""
	gateDumpSeed    = os.Getenv("GATE_DUMP") != ""
	v7TraceSeed     = os.Getenv("V7DBG") != ""
)

// SetDebugShapes toggles the Detect input-shape line.
func SetDebugShapes(on bool) { debugShapesOn = on }

// DebugShapes reports the switch.
func DebugShapes() bool { return debugShapesOn }

// SetGateVerbose toggles the training-gate verbose golden dump.
func SetGateVerbose(on bool) { gateVerboseSeed = on }

// GateVerbose reports the switch.
func GateVerbose() bool { return gateVerboseSeed }

// SetGateDump toggles the gate final-state safetensors dump.
func SetGateDump(on bool) { gateDumpSeed = on }

// GateDump reports the switch.
func GateDump() bool { return gateDumpSeed }

// SetV7LossTrace toggles the v7 assigner statistics line (routed through
// the gotorch trace area for consistency: AreaGather-side diagnostics).
func SetV7LossTrace(on bool) { v7TraceSeed = on }

// V7LossTrace reports the switch.
func V7LossTrace() bool { return v7TraceSeed }

var _ = gotorch.DebugOff // keep the import until the mapping deepens

// debugShapes is the package-internal spelling (detect.go call site).
func debugShapes() bool { return debugShapesOn }
