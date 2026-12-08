// IQ1_S decode GEMV correctness audit (M == 1 + batch).
//
// IQ1_S is a 256-element / 50-byte block: fp16 d + qs[32] + qh[8 x uint16].
// Each block carries 8 x 32-element sub-blocks, and sub-block iqs reads
// qs[4*iqs..4*iqs+3] plus qh[iqs] (3 grid bits per 8-element grid, 3-bit
// scale in bits 12..14, delta sign in bit 15). The CUDA MoE/plain GEMV paths
// previously assumed an 8 x 50-byte "superblock" layout, which over-read a row
// by 8x and produced illegal memory accesses once an IQ1_S expert layer was
// placed on the GPU. This test pins the layout and the dp4a numerics against
// forge::ops::dequantize_iq1_s_row on the SAME bytes, so a future layout or
// table-index regression fails here instead of silently corrupting logits.
//
// The golden is computed from the CPU dequantizer (independent of the CUDA
// kernel under test); x is quantized to Q8_1 inside the kernel, so we compare
// with a cosine/relative-error gate rather than bit equality. Skips gracefully
// when no CUDA device is available.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "cuda/cuda_gemv.h"  // forge::cuda::launch_gemv_iq1_s_q8_1(_batch)

namespace forge {
namespace ops {
// Defined in common/dequant.cpp; not declared in dequant.h (it is wired
// through quant_traits.cpp), so declare the exact prototype here.
void dequantize_iq1_s_row(const uint8_t* q_data, float* out, int K, int row);
}  // namespace ops
}  // namespace forge

using namespace forge;

static bool device_ok() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess)
        return false;
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, dev) != cudaSuccess)
        return false;
    return p.major > 8 || (p.major == 8 && p.minor >= 9);
}

// Random IQ1_S rows with a tame fp16 scale, so random qh bytes never blow the
// golden up into inf/NaN while still exercising every scale/delta/grid branch.
static void fill_iq1s(std::vector<uint8_t>& buf, int blocks_per_row, int N, std::mt19937& rng) {
    std::uniform_int_distribution<int> u8(0, 255);
    std::uniform_int_distribution<int> dsel(0, 7);
    static const uint16_t d_bits[8] = {0x1C00, 0x2400, 0x2800, 0x2C00,
                                       0x3000, 0x3400, 0x3800, 0x3C00};
    for (int r = 0; r < N; ++r) {
        uint8_t* row = buf.data() + (size_t)r * blocks_per_row * 50;
        for (int b = 0; b < blocks_per_row; ++b) {
            uint8_t* blk = row + b * 50;
            for (int j = 0; j < 50; ++j)
                blk[j] = (uint8_t)u8(rng);
            const uint16_t d = d_bits[dsel(rng)];
            blk[0] = (uint8_t)(d & 0xFF);
            blk[1] = (uint8_t)(d >> 8);
        }
    }
}

// Double-precision dot of the CPU-dequantized row with x.
static double dot_golden(const std::vector<uint8_t>& w, int K, int row,
                         const std::vector<float>& x) {
    std::vector<float> wd((size_t)K);
    ops::dequantize_iq1_s_row(w.data(), wd.data(), K, row);
    double acc = 0.0;
    for (int k = 0; k < K; ++k)
        acc += (double)wd[k] * (double)x[k];
    return acc;
}

static int run_case(int K, int N, int M) {
    std::mt19937 rng(1234);
    const int nb = (K + 255) / 256;
    std::vector<uint8_t> w((size_t)N * nb * 50);
    fill_iq1s(w, nb, N, rng);

    std::vector<float> x((size_t)M * K);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto& v : x)
        v = nd(rng);

    // Golden for every (row, token) pair.
    std::vector<double> gold((size_t)M * N);
    for (int m = 0; m < M; ++m) {
        std::vector<float> xm(x.begin() + (size_t)m * K, x.begin() + (size_t)(m + 1) * K);
        for (int n = 0; n < N; ++n)
            gold[(size_t)m * N + n] = dot_golden(w, K, n, xm);
    }

    void* d_w = nullptr;
    void* d_x = nullptr;
    void* d_out = nullptr;
    cudaMalloc(&d_w, w.size());
    cudaMalloc(&d_x, x.size() * sizeof(float));
    cudaMalloc(&d_out, (size_t)M * N * sizeof(float));
    cudaMemcpy(d_w, w.data(), w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_out, 0, (size_t)M * N * sizeof(float));

    if (M == 1) {
        cuda::launch_gemv_iq1_s_q8_1((const float*)d_x, d_w, (float*)d_out, K, N, 0);
    } else {
        cuda::launch_gemv_iq1_s_q8_1_batch((const float*)d_x, d_w, (float*)d_out, M, K, N, 0);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::printf("  [FAIL] K=%d N=%d M=%d kernel error: %s\n", K, N, M, cudaGetErrorString(err));
        cudaFree(d_w);
        cudaFree(d_x);
        cudaFree(d_out);
        return 1;
    }

    std::vector<float> out((size_t)M * N);
    cudaMemcpy(out.data(), d_out, out.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_out);

    // Cosine + max normalized error. A layout/index bug shows up as cosine far
    // below 1; Q8_1 activation quantization costs ~1e-3.
    double worst_cos = 1.0, worst_rel = 0.0;
    for (int m = 0; m < M; ++m) {
        double gnorm2 = 0.0, onorm2 = 0.0, gdot = 0.0, diff2 = 0.0;
        for (int n = 0; n < N; ++n) {
            double g = gold[(size_t)m * N + n];
            double o = (double)out[(size_t)m * N + n];
            gnorm2 += g * g;
            onorm2 += o * o;
            gdot += g * o;
            diff2 += (g - o) * (g - o);
        }
        double cos = (gnorm2 > 0 && onorm2 > 0) ? gdot / std::sqrt(gnorm2 * onorm2) : 0.0;
        double rel = std::sqrt(diff2 / (gnorm2 > 0 ? gnorm2 : 1.0));
        if (cos < worst_cos)
            worst_cos = cos;
        if (rel > worst_rel)
            worst_rel = rel;
    }
    const bool ok = worst_cos > 0.999 && worst_rel < 2e-2;
    std::printf("  [%s] K=%d N=%d M=%d cos=%.6f rel=%.2e\n", ok ? " OK " : "FAIL", K, N, M,
                worst_cos, worst_rel);
    return ok ? 0 : 1;
}

int main() {
    if (!device_ok()) {
        std::printf("test_iq1s_gemv_cuda: no compatible CUDA device, skipping\n");
        return 0;
    }
    std::printf("IQ1_S GEMV correctness (golden: dequantize_iq1_s_row + double dot)\n");
    int fails = 0;
    fails += run_case(2048, 64, 1);   // flint decode shape (K=hidden)
    fails += run_case(2048, 512, 1);  // flint expert FFN width
    fails += run_case(2048, 64, 5);   // prefill / batch M>1
    fails += run_case(1024, 128, 3);  // non-multiple-of-256 tail handled
    if (fails == 0)
        std::printf("PASS\n");
    else
        std::printf("FAILED (%d case(s))\n", fails);
    return fails == 0 ? 0 : 1;
}
