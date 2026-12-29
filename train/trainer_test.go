package train

import (
	"math"
	"testing"
)

// TestE2EGain checks the official E2ELoss gain schedule against loss.py
// decay() numbers (epoch 0 at the init 0.8/0.2, linear decay to 0.1).
func TestE2EGain(t *testing.T) {
	tests := []struct {
		epochs, epoch int
		o2m, o2o      float64
	}{
		{100, 0, 0.8, 0.2},
		{100, 50, (1-50.0/99)*0.7 + 0.1, 1 - ((1-50.0/99)*0.7 + 0.1)},
		{100, 99, 0.1, 0.9},
		{3, 1, 0.45, 0.55}, // max(1-1/2,0)·0.7+0.1
		{3, 2, 0.1, 0.9},
	}
	for _, tt := range tests {
		g := &E2EGain{Epochs: tt.epochs}
		for range tt.epoch {
			g.Update()
		}
		o2m, o2o := g.Weights()
		if math.Abs(o2m-tt.o2m) > 1e-12 || math.Abs(o2o-tt.o2o) > 1e-12 {
			t.Errorf("epochs %d epoch %d: o2m %g o2o %g, want %g %g", tt.epochs, tt.epoch, o2m, o2o, tt.o2m, tt.o2o)
		}
	}
}
