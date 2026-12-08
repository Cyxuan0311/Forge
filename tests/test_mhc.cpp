// Manual / regression test for the SenseNova-Loop mHC router.
//
// Compares the production CPU kernels (forge::ops::mhc_route / mhc_merge with
// DeviceType::CPU) against a direct, single-threaded port of the llama.cpp
// reference math (ggml_compute_forward_mhc_route / _merge). Every output float
// is compared BIT-FOR-BIT -- not with a tolerance -- because this operator is a
// numerically critical part of the model.
//
// Build (host-only, no model needed):
//   g++ -std=c++17 -O2 -I include -I src/operators -I src/operators/cpu \
//       tests/test_mhc.cpp src/operators/cpu/mhc.cpp -o /tmp/test_mhc -pthread
//   /tmp/test_mhc
// Or via CMake with -DFORGE_BUILD_TESTS=ON (target forge-mhc-test).

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "cpu/common/thread_pool.h"
#include "forge/operator_mhc.h"

namespace {

// ---- Direct port of the reference math (single-threaded, sequential) --------

void naive_route(const float* a, const float* b, const float* w, const float* bias, float* packed,
                 int seq, int d) {
    const int sink_iters = 20;
    const int row_stride = d + 6;

    for (int t = 0; t < seq; ++t) {
        const float* va = a + static_cast<int64_t>(t) * d;
        const float* vb = b + static_cast<int64_t>(t) * d;
        float* po = packed + static_cast<int64_t>(t) * row_stride;

        float ss = 0.0f;
        for (int i = 0; i < d; ++i) {
            ss += va[i] * va[i] + vb[i] * vb[i];
        }
        const float rms = 1.0f / sqrtf(ss / (2.0f * d) + 1e-6f);

        float lg[8];
        for (int k = 0; k < 8; ++k) {
            const float* wk = w + static_cast<int64_t>(k) * 2 * d;
            float acc = 0.0f;
            for (int i = 0; i < d; ++i) {
                acc += wk[i] * va[i] + wk[d + i] * vb[i];
            }
            lg[k] = acc * rms + bias[k];
        }

        const float pre0 = 1.0f / (1.0f + expf(-lg[0]));
        const float pre1 = 1.0f / (1.0f + expf(-lg[1]));
        const float post0 = 2.0f / (1.0f + expf(-lg[2]));
        const float post1 = 2.0f / (1.0f + expf(-lg[3]));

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

void naive_merge(const float* a, const float* b, const float* x, const float* packed, float* merged,
                 int seq, int d) {
    const int packed_stride = d + 6;
    const int out_stride = 2 * d;

    for (int t = 0; t < seq; ++t) {
        const float* va = a + static_cast<int64_t>(t) * d;
        const float* vb = b + static_cast<int64_t>(t) * d;
        const float* vx = x + static_cast<int64_t>(t) * d;
        const float* vp = packed + static_cast<int64_t>(t) * packed_stride;
        float* vo = merged + static_cast<int64_t>(t) * out_stride;

        const float post0 = vp[d + 0];
        const float post1 = vp[d + 1];
        const float m00 = vp[d + 2];
        const float m01 = vp[d + 3];
        const float m10 = vp[d + 4];
        const float m11 = vp[d + 5];

        for (int i = 0; i < d; ++i) {
            const float vav = va[i];
            const float vbv = vb[i];
            const float vxv = vx[i];
            vo[i] = m00 * vav + m01 * vbv + post0 * vxv;
            vo[d + i] = m10 * vav + m11 * vbv + post1 * vxv;
        }
    }
}

// ---- Bitwise comparison helpers --------------------------------------------

uint32_t fbits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

bool bit_equal(const float* got, const float* ref, size_t n, const char* what) {
    for (size_t i = 0; i < n; ++i) {
        if (fbits(got[i]) != fbits(ref[i])) {
            std::printf("  FAIL %s: idx %zu: got %.9g (0x%08x) ref %.9g (0x%08x)\n", what, i,
                        got[i], fbits(got[i]), ref[i], fbits(ref[i]));
            return false;
        }
    }
    std::printf("  PASS %s: %zu floats bit-identical\n", what, n);
    return true;
}

// ---- One end-to-end case ----------------------------------------------------

bool run_case(int seq, int d, uint32_t seed, int nthreads) {
    std::printf("case: seq=%d d=%d seed=%u threads=%d\n", seq, d, seed, nthreads);
    forge::cpu::set_num_threads(nthreads);

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> wdist(-0.1f, 0.1f);

    std::vector<float> a(seq * d), b(seq * d), x(seq * d);
    std::vector<float> w(2 * d * 8), bias(8);
    for (float& v : a)
        v = dist(rng);
    for (float& v : b)
        v = dist(rng);
    for (float& v : x)
        v = dist(rng);
    for (float& v : w)
        v = wdist(rng);
    for (float& v : bias)
        v = dist(rng) * 0.5f;

    const int pstride = d + 6;
    const int mstride = 2 * d;
    std::vector<float> packed_got(seq * pstride), packed_ref(seq * pstride);
    std::vector<float> merged_got(seq * mstride), merged_ref(seq * mstride);

    // ---- route ----
    naive_route(a.data(), b.data(), w.data(), bias.data(), packed_ref.data(), seq, d);
    forge::ops::mhc_route(a.data(), b.data(), w.data(), bias.data(), packed_got.data(), seq, d,
                          forge::DeviceType::CPU);
    if (!bit_equal(packed_got.data(), packed_ref.data(), packed_got.size(), "route"))
        return false;

    // ---- merge (feed the routed packed row + arbitrary sublayer output x) ----
    naive_merge(a.data(), b.data(), x.data(), packed_ref.data(), merged_ref.data(), seq, d);
    forge::ops::mhc_merge(a.data(), b.data(), x.data(), packed_got.data(), merged_got.data(), seq,
                          d, forge::DeviceType::CPU);
    if (!bit_equal(merged_got.data(), merged_ref.data(), merged_got.size(), "merge"))
        return false;

    return true;
}

}  // namespace

int main() {
    bool ok = true;
    // Production shape (d=4096), single and multi token, across thread counts.
    ok &= run_case(1, 4096, 0x1234abcd, 1);
    ok &= run_case(5, 4096, 0x99aabbcc, 4);
    ok &= run_case(16, 4096, 0xdeadbeef, 8);
    // Small d to exercise a different inner-loop length / Sinkhorn input scale.
    ok &= run_case(7, 256, 0x13579bdf, 4);
    ok &= run_case(3, 64, 0x2468ace0, 2);

    if (ok) {
        std::printf("\nALL mHC TESTS PASSED (bit-exact with reference)\n");
        return 0;
    }
    std::printf("\nmHC TEST FAILED\n");
    return 1;
}
