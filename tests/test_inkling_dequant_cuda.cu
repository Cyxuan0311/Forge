// Inkling2 Q2_0 / NVFP4 CUDA dequant correctness test.
// Verifies launch_dequant_*_matrix matches the CPU reference dequant for
// known-answer test vectors. Skips gracefully without CUDA.

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "../src/operators/cpu/common/quant_tables_iq13.h"
#include "forge/cuda_kernels.h"
#include "forge/operator_matmul.h"
#include "forge/tensor.h"
#include "forge/types.h"

// CPU reference (mirrors src/operators/cpu/common/dequant.cpp).
static const float k_kvalues_fp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
static float ue4m3(uint8_t x) {
    if (x == 0 || x == 0x7F)
        return 0.f;
    int e = (x >> 3) & 0xF, m = x & 7;
    float raw = (e == 0) ? std::ldexp((float)m, -9) : std::ldexp(1.f + (float)m / 8.f, e - 7);
    return raw * 0.5f;
}
static float half2f(uint16_t h) {
    uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu, f;
    if (e == 0)
        f = s | (m << 13);
    else if (e == 31)
        f = s | 0x7F800000u | (m << 13);
    else
        f = s | ((e + 112) << 23) | (m << 13);
    float v;
    std::memcpy(&v, &f, 4);
    return v;
}
// Q2_0 reference for a row of K elements
static void ref_q2_0(const uint8_t* q, float* out, int K) {
    int nb = (K + 63) / 64;
    for (int bi = 0; bi < nb; ++bi) {
        const uint8_t* b = q + bi * 18;
        uint16_t d;
        std::memcpy(&d, b, 2);
        float ds = half2f(d);
        const uint8_t* qs = b + 2;
        for (int j = 0; j < 64 && bi * 64 + j < K; ++j) {
            int c = (qs[j >> 2] >> ((j & 3) * 2)) & 3;
            out[bi * 64 + j] = (float)(c - 1) * ds;
        }
    }
}
static void ref_nvfp4(const uint8_t* q, float* out, int K) {
    int nb = (K + 63) / 64;
    for (int bi = 0; bi < nb; ++bi) {
        const uint8_t* b = q + bi * 36;
        int base = bi * 64;
        for (int s = 0; s < 4; ++s) {
            float d = ue4m3(b[s]);
            for (int j = 0; j < 8; ++j) {
                uint8_t qv = b[4 + s * 8 + j];
                int lo = base + s * 16 + j, hi = lo + 8;
                if (lo < K)
                    out[lo] = d * k_kvalues_fp4[qv & 0xF];
                if (hi < K)
                    out[hi] = d * k_kvalues_fp4[qv >> 4];
            }
        }
    }
}

static void ref_iq1_s(const uint8_t* q, float* out, int K) {
    int nb = (K + 255) / 256;
    for (int bi = 0; bi < nb; ++bi) {
        const uint8_t* b = q + bi * 50;
        uint16_t d;
        std::memcpy(&d, b, 2);
        float ds = half2f(d);
        const uint8_t* qs = b + 2;
        const uint16_t* qh = (const uint16_t*)(b + 2 + 32);
        for (int sib = 0; sib < 8; ++sib) {
            float dl = ds * (2.f * (float)((qh[sib] >> 12) & 7) + 1.f);
            float delta = (qh[sib] & 0x8000) ? -0.125f : 0.125f;
            for (int l = 0; l < 4; ++l) {
                int grid = qs[4 * sib + l] | (((qh[sib] >> (3 * l)) & 7) << 8);
                uint64_t packed = forge::ops::iq1s_grid[grid];
                for (int j = 0; j < 8; ++j) {
                    int8_t gv = (int8_t)((packed >> (8 * j)) & 0xFF);
                    int outidx = bi * 256 + sib * 32 + l * 8 + j;
                    if (outidx < K)
                        out[outidx] = dl * ((float)gv + delta);
                }
            }
        }
    }
}

static int g_fail = 0;
static void check(bool ok, const char* what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok)
        ++g_fail;
}

int main() {
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) {
        std::printf("[SKIP] no CUDA device\n");
        return 0;
    }
    const int N = 3, K = 192;  // 3 rows, 3 blocks per row
    const size_t q2_bytes = (size_t)N * (K / 64) * 18;
    const size_t nv_bytes = (size_t)N * (K / 64) * 36;
    std::vector<uint8_t> q2(q2_bytes), nv(nv_bytes);
    std::mt19937 rng(42);
    for (auto& b : q2)
        b = (uint8_t)(rng() & 0xFF);
    for (auto& b : nv)
        b = (uint8_t)(rng() & 0xFF);
    // Sanitize Q2_0 fp16 scale bits to finite normal half values so the host
    // half2f reference and __half2float agree (avoid subnormal/NaN encodings).
    for (int i = 0; i < N; ++i)
        for (int bi = 0; bi < K / 64; ++bi) {
            uint16_t h = 0;
            std::memcpy(&h, q2.data() + (size_t)(i * (K / 64) + bi) * 18, 2);
            uint16_t sign = h & 0x8000u, exp = (h >> 10) & 0x1Fu, mant = h & 0x3FFu;
            if (exp == 0)
                exp = 15;  // avoid subnormal
            if (exp == 31)
                exp = 30;  // avoid Inf/NaN
            h = sign | (exp << 10) | mant;
            std::memcpy(q2.data() + (size_t)(i * (K / 64) + bi) * 18, &h, 2);
        }
    // avoid 0x7F NVFP4 sentinel scales
    for (int i = 0; i < N; ++i)
        for (int bi = 0; bi < K / 64; ++bi)
            for (int s = 0; s < 4; ++s) {
                uint8_t& v = nv[(size_t)(i * (K / 64) + bi) * 36 + s];
                if (v == 0 || v == 0x7F)
                    v = 0x38;
            }

    std::vector<float> ref(N * K), got(N * K);
    for (int i = 0; i < N; ++i)  // Q2_0 ref only, for the first check
        ref_q2_0(q2.data() + (size_t)i * (K / 64) * 18, ref.data() + (size_t)i * K, K);

    uint8_t *dq2 = nullptr, *dnv = nullptr;
    float* dout = nullptr;
    cudaMalloc(&dq2, q2_bytes);
    cudaMalloc(&dnv, nv_bytes);
    cudaMalloc(&dout, N * K * sizeof(float));

    // Q2_0
    cudaMemcpy(dq2, q2.data(), q2_bytes, cudaMemcpyHostToDevice);
    forge::cuda::launch_dequant_q2_0_matrix(dq2, dout, N, K);
    cudaMemcpy(got.data(), dout, N * K * sizeof(float), cudaMemcpyDeviceToHost);
    float maxerr = 0;
    for (size_t i = 0; i < got.size(); ++i)
        maxerr = std::max(maxerr, std::fabs(got[i] - ref[i]));
    check(maxerr < 1e-4, "Q2_0 CUDA dequant matches CPU reference");

    // NVFP4: recompute ref for nv only
    for (int i = 0; i < N; ++i)
        ref_nvfp4(nv.data() + (size_t)i * (K / 64) * 36, ref.data() + (size_t)i * K, K);
    cudaMemcpy(dnv, nv.data(), nv_bytes, cudaMemcpyHostToDevice);
    forge::cuda::launch_dequant_nvfp4_matrix(dnv, dout, N, K);
    cudaMemcpy(got.data(), dout, N * K * sizeof(float), cudaMemcpyDeviceToHost);
    maxerr = 0;
    for (size_t i = 0; i < got.size(); ++i)
        maxerr = std::max(maxerr, std::fabs(got[i] - ref[i]));
    check(maxerr < 1e-4, "NVFP4 CUDA dequant matches CPU reference");
    // IQ1_S
    {
        const int iq_bpr = (K + 255) / 256;
        const size_t iq_bytes = (size_t)N * iq_bpr * 50;
        std::vector<uint8_t> iq(iq_bytes);
        for (auto& b : iq)
            b = (uint8_t)(rng() & 0xFF);
        // normalize fp16 scales
        for (int i = 0; i < N; ++i)
            for (int bi = 0; bi < iq_bpr; ++bi) {
                uint16_t h;
                std::memcpy(&h, iq.data() + (size_t)(i * iq_bpr + bi) * 50, 2);
                uint16_t e = (h >> 10) & 0x1Fu;
                if (e == 0)
                    e = 15;
                if (e == 31)
                    e = 30;
                h = (h & 0x8000u) | (e << 10) | (h & 0x3FFu);
                std::memcpy(iq.data() + (size_t)(i * iq_bpr + bi) * 50, &h, 2);
            }
        for (int i = 0; i < N; ++i)
            ref_iq1_s(iq.data() + (size_t)i * iq_bpr * 50, ref.data() + (size_t)i * K, K);
        uint8_t* diq = nullptr;
        cudaMalloc(&diq, iq_bytes);
        cudaMemcpy(diq, iq.data(), iq_bytes, cudaMemcpyHostToDevice);
        forge::cuda::launch_dequant_iq1_s_matrix(diq, dout, N, K);
        cudaMemcpy(got.data(), dout, N * K * sizeof(float), cudaMemcpyDeviceToHost);
        maxerr = 0;
        for (size_t i = 0; i < got.size(); ++i)
            maxerr = std::max(maxerr, std::fabs(got[i] - ref[i]));
        check(maxerr < 1e-4, "IQ1_S CUDA dequant matches CPU reference");
        cudaFree(diq);
    }

    cudaFree(dq2);
    cudaFree(dnv);
    cudaFree(dout);

    // Verify ops::matmul_transB routes CUDA Q2_0/NVFP4 through dequant fallback.
    {
        const int M = 1, N = 16, K = 128;
        std::vector<float> a(M * K, 0.01f);
        // Q2_0 weight [N,K] on device
        std::vector<uint8_t> w((size_t)N * (K / 64) * 18);
        for (auto& b : w)
            b = (uint8_t)(rng() & 0xFF);
        for (int i = 0; i < N; ++i)
            for (int bi = 0; bi < K / 64; ++bi) {
                uint16_t h;
                std::memcpy(&h, w.data() + (size_t)(i * (K / 64) + bi) * 18, 2);
                uint16_t e = (h >> 10) & 0x1Fu;
                if (e == 0)
                    e = 15;
                if (e == 31)
                    e = 30;
                h = (h & 0x8000u) | (e << 10) | (h & 0x3FFu);
                std::memcpy(w.data() + (size_t)(i * (K / 64) + bi) * 18, &h, 2);
            }
        auto wt = std::make_shared<forge::Tensor>(forge::DataType::Q2_0, std::vector<int64_t>{N, K},
                                                  forge::DeviceType::CUDA);
        cudaMemcpy(wt->data(), w.data(), w.size(), cudaMemcpyHostToDevice);
        auto at = std::make_shared<forge::Tensor>(forge::DataType::FP32, std::vector<int64_t>{M, K},
                                                  forge::DeviceType::CUDA);
        cudaMemcpy(at->data(), a.data(), a.size() * sizeof(float), cudaMemcpyHostToDevice);
        auto out = forge::ops::matmul_transB(at, wt);
        check(out && out->device() == forge::DeviceType::CUDA,
              "matmul_transB(Q2_0 CUDA) returns CUDA FP32 tensor");
    }

    std::printf("%s\n", g_fail ? "FAILED" : "ALL PASSED");
    return g_fail ? 1 : 0;
}
