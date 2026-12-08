// SenseNova-Loop mHC router — CUDA kernels, peer of ../cpu/mhc.cpp.
//
// Numerics mirror ggml_compute_forward_mhc_route / _merge exactly. The RMS sum
// and each of the eight logit dot products are accumulated sequentially in
// increasing i by a SINGLE thread (no parallel reduction), because FP32
// addition is not associative and a tree reduction would not reproduce the
// reference bit pattern. Parallelism is: one block per token, plus one lane per
// logit for the eight independent dot products.

#include "cuda_mhc.h"

#ifdef USE_CUDA

#    include <cuda_runtime.h>

#    include "forge/cuda_stream_route.h"

namespace forge {
namespace cuda {

// One warp per token (grid == seq). Only lanes 0..7 participate in the logit
// phase; lane 0 finishes the gates/Sinkhorn and writes the packed row.
__global__ void mhc_route_kernel(const float* a, const float* b, const float* w, const float* bias,
                                 float* packed, int d) {
    const int t = blockIdx.x;
    const float* va = a + static_cast<int64_t>(t) * d;
    const float* vb = b + static_cast<int64_t>(t) * d;
    float* po = packed + static_cast<int64_t>(t) * (d + 6);

    __shared__ float s_rms;
    __shared__ float s_lg[8];

    // ---- RMS: sequential accumulation in the reference's index order ----
    if (threadIdx.x == 0) {
        float ss = 0.0f;
        for (int i = 0; i < d; ++i) {
            ss += va[i] * va[i] + vb[i] * vb[i];
        }
        s_rms = 1.0f / sqrtf(ss / (2.0f * d) + 1e-6f);
    }
    __syncthreads();

    // ---- Eight logits: one lane per k, each reducing d sequentially ----
    if (threadIdx.x < 8) {
        const float* wk = w + static_cast<int64_t>(threadIdx.x) * 2 * d;
        float acc = 0.0f;
        for (int i = 0; i < d; ++i) {
            acc += wk[i] * va[i] + wk[d + i] * vb[i];
        }
        s_lg[threadIdx.x] = acc * s_rms + bias[threadIdx.x];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        const float pre0 = 1.0f / (1.0f + expf(-s_lg[0]));
        const float pre1 = 1.0f / (1.0f + expf(-s_lg[1]));
        const float post0 = 2.0f / (1.0f + expf(-s_lg[2]));
        const float post1 = 2.0f / (1.0f + expf(-s_lg[3]));

        float m[2][2] = {{s_lg[4], s_lg[5]}, {s_lg[6], s_lg[7]}};
        for (int it = 0; it < 20; ++it) {
            for (int r = 0; r < 2; ++r) {
                const float mx = m[r][0] > m[r][1] ? m[r][0] : m[r][1];
                const float lse = mx + logf(expf(m[r][0] - mx) + expf(m[r][1] - mx));
                m[r][0] -= lse;
                m[r][1] -= lse;
            }
            for (int c = 0; c < 2; ++c) {
                const float mx = m[0][c] > m[1][c] ? m[0][c] : m[1][c];
                const float lse = mx + logf(expf(m[0][c] - mx) + expf(m[1][c] - mx));
                m[0][c] -= lse;
                m[1][c] -= lse;
            }
        }

        for (int i = 0; i < d; ++i) {
            po[i] = pre0 * va[i] + pre1 * vb[i];
        }
        po[d + 0] = post0;
        po[d + 1] = post1;
        po[d + 2] = expf(m[0][0]);
        po[d + 3] = expf(m[0][1]);
        po[d + 4] = expf(m[1][0]);
        po[d + 5] = expf(m[1][1]);
    }
}

// One block per token, 256 threads; the d loop is unrolled across the block.
// The merge is purely elementwise, so the split cannot affect the result.
__global__ void mhc_merge_kernel(const float* a, const float* b, const float* x,
                                 const float* packed, float* merged, int d) {
    const int t = blockIdx.x;
    const float* va = a + static_cast<int64_t>(t) * d;
    const float* vb = b + static_cast<int64_t>(t) * d;
    const float* vx = x + static_cast<int64_t>(t) * d;
    const float* vp = packed + static_cast<int64_t>(t) * (d + 6);
    float* vo = merged + static_cast<int64_t>(t) * 2 * d;

    const float post0 = vp[d + 0];
    const float post1 = vp[d + 1];
    const float m00 = vp[d + 2];
    const float m01 = vp[d + 3];
    const float m10 = vp[d + 4];
    const float m11 = vp[d + 5];

    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        const float vav = va[i];
        const float vbv = vb[i];
        const float vxv = vx[i];
        vo[i] = m00 * vav + m01 * vbv + post0 * vxv;
        vo[d + i] = m10 * vav + m11 * vbv + post1 * vxv;
    }
}

void mhc_route_launch(const float* a, const float* b, const float* w, const float* bias,
                      float* packed, int seq, int d, cudaStream_t stream) {
    if (seq <= 0 || d <= 0)
        return;
    stream = forge::cuda::route(stream);
    mhc_route_kernel<<<seq, 32, 0, stream>>>(a, b, w, bias, packed, d);
}

void mhc_merge_launch(const float* a, const float* b, const float* x, const float* packed,
                      float* merged, int seq, int d, cudaStream_t stream) {
    if (seq <= 0 || d <= 0)
        return;
    stream = forge::cuda::route(stream);
    mhc_merge_kernel<<<seq, 256, 0, stream>>>(a, b, x, packed, merged, d);
}

}  // namespace cuda
}  // namespace forge

#endif  // USE_CUDA
