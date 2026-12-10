// CUDA kernel: one thread per output pixel does letterbox padding, resize, BGR -> RGB, 0..1 and HWC -> CHW.
// Replaces the OpenCV steps that run on the ARM CPU (copyMakeBorder, cvtColor, convertTo, split).
#include "preprocess_cuda.h"

#include <cuda_runtime.h>

namespace ev {

__global__ void letterbox_kernel(const unsigned char* src, int src_w, int src_h, int src_step, float* dst, int size,
                                 float inv_scale, int left, int top, int new_w, int new_h) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= size || y >= size) return;

    const int plane = size * size;
    const int idx = y * size + x;
    const int rx = x - left, ry = y - top;
    if (rx < 0 || ry < 0 || rx >= new_w || ry >= new_h) {   // grey border
        const float pad = 114.0f * (1.0f / 255.0f);
        dst[idx] = pad;
        dst[plane + idx] = pad;
        dst[2 * plane + idx] = pad;
        return;
    }

    // Position in the source image (pixel centres, as OpenCV INTER_LINEAR); exact pixels when scale is 1
    float sx = (rx + 0.5f) * inv_scale - 0.5f;
    float sy = (ry + 0.5f) * inv_scale - 0.5f;
    sx = fminf(fmaxf(sx, 0.0f), src_w - 1.0f);
    sy = fminf(fmaxf(sy, 0.0f), src_h - 1.0f);
    const int x0 = static_cast<int>(sx), y0 = static_cast<int>(sy);
    const int x1 = min(x0 + 1, src_w - 1), y1 = min(y0 + 1, src_h - 1);
    const float fx = sx - x0, fy = sy - y0;

    const unsigned char* p00 = src + y0 * src_step + x0 * 3;
    const unsigned char* p01 = src + y0 * src_step + x1 * 3;
    const unsigned char* p10 = src + y1 * src_step + x0 * 3;
    const unsigned char* p11 = src + y1 * src_step + x1 * 3;

    for (int c = 0; c < 3; ++c) {   // c = 0 blue, 1 green, 2 red in the source
        const float top_row = (1.0f - fx) * p00[c] + fx * p01[c];
        const float bottom_row = (1.0f - fx) * p10[c] + fx * p11[c];
        const float v = (1.0f - fy) * top_row + fy * bottom_row;
        dst[(2 - c) * plane + idx] = v * (1.0f / 255.0f);   // BGR -> RGB: red goes to plane 0
    }
}

void launch_letterbox(const unsigned char* src, int src_w, int src_h, int src_step, float* dst, int size,
                      float scale, int left, int top, int new_w, int new_h) {
    const dim3 block(16, 16);   // 256 threads per block
    const dim3 grid((size + block.x - 1) / block.x, (size + block.y - 1) / block.y);
    letterbox_kernel<<<grid, block>>>(src, src_w, src_h, src_step, dst, size, 1.0f / scale, left, top, new_w,
                                      new_h);
}

}  // namespace ev