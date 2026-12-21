package goyolo

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
)

// ReadDarknetWeights reads a darknet .weights file: the version header
// (int32 major/minor/revision, then the seen counter as int64 on current
// versions or int32 on legacy ones) followed by a little-endian float32
// stream laid out in cfg layer order (per convolutional layer with
// batch-norm: biases, scales, running mean, running variance, then weights;
// without batch-norm: biases, weights).
func ReadDarknetWeights(r io.Reader) ([]float32, error) {
	var hdr [3]int32 // major, minor, revision
	if err := binary.Read(r, binary.LittleEndian, &hdr); err != nil {
		return nil, fmt.Errorf("goyolo: darknet header: %w", err)
	}
	major, minor := hdr[0], hdr[1]
	if major*10+minor >= 2 && major < 1000 && minor < 1000 {
		var seen int64
		if err := binary.Read(r, binary.LittleEndian, &seen); err != nil {
			return nil, fmt.Errorf("goyolo: darknet header: %w", err)
		}
	} else {
		var seen int32
		if err := binary.Read(r, binary.LittleEndian, &seen); err != nil {
			return nil, fmt.Errorf("goyolo: darknet header: %w", err)
		}
	}
	body, err := io.ReadAll(r)
	if err != nil {
		return nil, fmt.Errorf("goyolo: darknet body: %w", err)
	}
	if len(body)%4 != 0 {
		return nil, fmt.Errorf("goyolo: darknet body %d bytes not float32-aligned", len(body))
	}
	out := make([]float32, len(body)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(body[i*4:]))
	}
	return out, nil
}
