// Package v1 implements YOLOv1 from the darknet yolov1.cfg layer list:
// 24 conv+BN+LeakyReLU layers, the unshared-weight [local] layer, and the
// final connected layer producing the raw 7*7*(20+3*5) = 1715 predictions
// at 448×448 input.
//
// Weights load from a darknet .weights float stream in cfg order (see
// ReadDarknetWeights). The official pjreddie.com download is dead; the
// parity gate runs on tools/make_v1_weights.py's format-correct synthetic
// file and any real mirror works identically. Golden parity is verified
// against tools/export_v1_golden.py, an independent PyTorch transcription
// of the same cfg — structural drift (weight order, shapes, math) fails it.
package v1
