package goyolo

import (
	"math"
	"testing"
)

// TestEvaluateMAPParity 用 ultralytics 8.4 match_predictions +
// ap_per_class/compute_ap 的 numpy 参考实现（本地生成脚本，口径见
// map_eval.go 头注）钉住合成场景：图 1 三真值四预测（含重复匹配/低分
// FP），图 2 真值 cls5 配错类预测。参考输出：
// 参考由远端 ultralytics 8.4.37（trapz 版 compute_ap）生成。
// MAP50 = 0.496667, MAP50-95 = 0.397500。
func TestEvaluateMAPParity(t *testing.T) {
	label := func(cls int, x1, y1, x2, y2, w, h float64) MAPLabel {
		return MAPLabel{Cls: cls, X: (x1 + x2) / 2 / w, Y: (y1 + y2) / 2 / h, W: (x2 - x1) / w, H: (y2 - y1) / h}
	}
	det := func(cls int, s float32, x1, y1, x2, y2 float64) MAPDet {
		return MAPDet{Cls: cls, Score: s, X1: x1, Y1: y1, X2: x2, Y2: y2}
	}
	imgs := []MAPImage{
		{
			Dets: []MAPDet{
				det(0, 0.9, 260, 170, 380, 310), det(0, 0.6, 270, 180, 390, 320),
				det(2, 0.8, 34, 34, 66, 66), det(2, 0.3, 100, 100, 200, 200),
			},
			Labels: []MAPLabel{
				label(0, 256, 168, 384, 312, 640, 480),
				label(2, 32, 32, 64, 64, 640, 480),
				label(2, 400, 350, 560, 470, 640, 480),
			},
			W: 640, H: 480,
		},
		{
			Dets:   []MAPDet{det(1, 0.5, 100, 80, 150, 130)},
			Labels: []MAPLabel{label(5, 80, 60, 160, 140, 320, 240)},
			W:      320, H: 240,
		},
	}
	s := EvaluateMAP(imgs)
	t.Logf("mAP50 %.6f mAP50-95 %.6f nc %d dets %d labels %d", s.MAP50, s.MAP5095, s.NC, s.NDets, s.NLabels)
	if math.Abs(s.MAP50-0.496667) > 1e-4 {
		t.Errorf("mAP50 = %.6f, want 0.496667 (±1e-4)", s.MAP50)
	}
	if math.Abs(s.MAP5095-0.397500) > 1e-4 {
		t.Errorf("mAP50-95 = %.6f, want 0.397500 (±1e-4)", s.MAP5095)
	}
}

// TestEvaluateMAPEmpty 防御：全无预测/全无真值时返回零值不 panic。
func TestEvaluateMAPEmpty(t *testing.T) {
	for _, imgs := range [][]MAPImage{
		nil,
		{{W: 100, H: 100}}, // 有图无真值无预测
	} {
		if s := EvaluateMAP(imgs); s.MAP50 != 0 || s.MAP5095 != 0 {
			t.Errorf("empty scenario: got %v/%v, want 0/0", s.MAP50, s.MAP5095)
		}
	}
}
