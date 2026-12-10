// Letterbox preprocessing on the GPU (CUDA kernel in preprocess_cuda.cu).
#pragma once

namespace ev {

// src: BGR uint8 image on the GPU (src_step bytes per row). dst: CHW float RGB tensor on the GPU, size x size.
// The image is resized to new_w x new_h (bilinear, pixel-centre convention as OpenCV INTER_LINEAR),
// placed at (left, top) and surrounded by grey 114. Values are scaled to 0..1.
void launch_letterbox(const unsigned char* src, int src_w, int src_h, int src_step, float* dst, int size,
                      float scale, int left, int top, int new_w, int new_h);

}  // namespace ev