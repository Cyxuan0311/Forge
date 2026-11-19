// SenseNova-Loop mHC router — CPU kernels + DeviceType dispatch.
//
// Direct port of llama.cpp's fused operators:
//   ggml_compute_forward_mhc_route  (ggml/src/ggml-cpu/ops.cpp:12526)
//   ggml_compute_forward_mhc_merge  (ggml/src/ggml-cpu/ops.cpp:12607)
//
// Bit-exactness note: every FP32 reduction (the RMS sum and each of the eight
// logit dot products) runs strictly sequentially in increasing index order,
// exactly like the reference. Overflow to a thread pool is per TOKEN only, so
// each token's arithmetic is untouched. sqrtf/expf/logf are the same float
// libm calls ggml uses -- do not replace them with double-precision overloads.

#include "mhc.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>

#include "cpu/common/thread_pool.h"
#include "forge/operator_mhc.h"

#ifdef USE_CUDA
#    include "../cuda/cuda_mhc.h"
#endif

namespace forge {
namespace cpu {

void mhc_route_cpu(const float* a, const float* b, const float* w, const float* bias,
                   float* packed, int seq, int d) {
    if (seq <= 0 || d <= 0) return;

    const int sink_iters = 20;
    const int row_stride = d + 6;

    parallel_for(seq, [&](int t) {
        const float* va = a + static_cast<int64_t>(t) * d;
        const float* vb = b + static_cast<int64_t>(t) * d;
        float* po = packed + static_cast<int64_t>(t) * row_stride;

        // ---- RMS over the two streams flattened together ----
        float ss = 0.0f;
        for (int i = 0; i < d; ++i) {
            ss += va[i] * va[i] + vb[i] * vb[i];
        }
        const float rms = 1.0f / sqrtf(ss / (2.0f * d) + 1e-6f);

        // ---- Eight logits: w[k] = [w_a(k) | w_b(k)], dot with [a|b] ----
        float lg[8];
        for (int k = 0; k < 8; ++k) {
            const float* wk = w + static_cast<int64_t>(k) * 2 * d;
            float acc = 0.0f;
            for (int i = 0; i < d; ++i) {
                acc += wk[i] * va[i] + wk[d + i] * vb[i];
            }
            lg[k] = acc * rms + bias[k];
        }

        // ---- Gates ----
        const float pre0  = 1.0f / (1.0f + expf(-lg[0]));
        const float pre1  = 1.0f / (1.0f + expf(-lg[1]));
        const float post0 = 2.0f / (1.0f + expf(-lg[2]));
        const float post1 = 2.0f / (1.0f + expf(-lg[3]));

        // ---- 2x2 Sinkhorn in log space: 20 passes, row then column ----
        float m[2][2] = {{lg[4], lg[5]}, {lg[6], lg[7]}};
        for (int it = 0; it < sink_iters; ++it) {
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

        // ---- Pack ----
        for (int i = 0; i < d; ++i) {
            po[i] = pre0 * va[i] + pre1 * vb[i];
        }
        po[d + 0] = post0;
        po[d + 1] = post1;
        po[d + 2] = expf(m[0][0]);
        po[d + 3] = expf(m[0][1]);
        po[d + 4] = expf(m[1][0]);
        po[d + 5] = expf(m[1][1]);
    });
}

void mhc_merge_cpu(const float* a, const float* b, const float* x, const float* packed,
                   float* merged, int seq, int d) {
    if (seq <= 0 || d <= 0) return;

    const int packed_stride = d + 6;
    const int out_stride = 2 * d;

    parallel_for(seq, [&](int t) {
        const float* va = a + static_cast<int64_t>(t) * d;
        const float* vb = b + static_cast<int64_t>(t) * d;
        const float* vx = x + static_cast<int64_t>(t) * d;
        const float* vp = packed + static_cast<int64_t>(t) * packed_stride;
        float* vo = merged + static_cast<int64_t>(t) * out_stride;

        const float post0 = vp[d + 0];
        const float post1 = vp[d + 1];
        const float m00   = vp[d + 2];
        const float m01   = vp[d + 3];
        const float m10   = vp[d + 4];
        const float m11   = vp[d + 5];

        for (int i = 0; i < d; ++i) {
            const float vav = va[i];
            const float vbv = vb[i];
            const float vxv = vx[i];
            vo[i]     = m00 * vav + m01 * vbv + post0 * vxv;
            vo[d + i] = m10 * vav + m11 * vbv + post1 * vxv;
        }
    });
}

}  // namespace cpu

namespace ops {

void mhc_route(const float* a, const float* b, const float* w, const float* bias, float* packed,
               int seq, int d, DeviceType dev) {
    if (dev == DeviceType::CUDA) {
#ifdef USE_CUDA
        cuda::mhc_route_launch(a, b, w, bias, packed, seq, d);
        return;
#else
        throw std::runtime_error("forge::ops::mhc_route: CUDA device requested in a "
                                 "non-CUDA build");
#endif
    }
    cpu::mhc_route_cpu(a, b, w, bias, packed, seq, d);
}

void mhc_merge(const float* a, const float* b, const float* x, const float* packed, float* merged,
               int seq, int d, DeviceType dev) {
    if (dev == DeviceType::CUDA) {
#ifdef USE_CUDA
        cuda::mhc_merge_launch(a, b, x, packed, merged, seq, d);
        return;
#else
        throw std::runtime_error("forge::ops::mhc_merge: CUDA device requested in a "
                                 "non-CUDA build");
#endif
    }
    cpu::mhc_merge_cpu(a, b, x, packed, merged, seq, d);
}

}  // namespace ops
}  // namespace forge
