// Fused TQ1_0 x FP32 GEMV: numerical parity against a scalar reference.
//
// TQ1_0 (Maple/Mellum MoE) is a ternary format, so d * trit is exact in FP32
// for every finite fp16 scale: a correct fused kernel differs from
// dequantize-then-dot only by summation order. That makes a tight tolerance
// meaningful, and it catches the two failure modes that still produce
// plausible-looking output text:
//
//   - a wrong level/byte mapping (the block is level-major, not element-major),
//     which scrambles which activation each trit multiplies, and
//   - reading qs[48..51] with a 16-byte load, which runs past the 54-byte block
//     and silently pulls in the next block's bytes.
//
// So the test covers a partial final block (K % 256 != 0) and both the raw
// kernel and the matmul_transB dispatch. Run it with FORGE_NO_TQ1_FUSED=1 to
// validate the generic fallback against the same reference.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "forge/operator_matmul.h"
#include "forge/tensor.h"

#ifdef USE_AVX2
#    include "src/operators/cpu/arch/x86/gemv.h"
#    include "src/operators/cpu/arch/x86/repack.h"
#endif

namespace {

int g_pass = 0, g_fail = 0;

void check(bool ok, const char* what) {
    if (ok) {
        ++g_pass;
        std::printf("  ok   %s\n", what);
    } else {
        ++g_fail;
        std::printf("  FAIL %s\n", what);
    }
}

// Deterministic xorshift stream so every run sees identical blocks.
uint32_t g_rng = 0x9E3779B9u;
uint8_t next_byte() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return static_cast<uint8_t>(g_rng >> 24);
}
float next_float() {
    // Uniform in [-1, 1).
    return static_cast<float>(next_byte()) / 128.0f - 1.0f;
}

// Independent fp16 -> fp32 (llama.cpp GGML_FP16_TO_FP32).
float fp16_to_fp32_ref(uint16_t bits) {
    const uint32_t sign = (bits >> 15) & 1;
    const uint32_t exponent = (bits >> 10) & 0x1F;
    const uint32_t mantissa = bits & 0x3FF;
    if (exponent == 0) {
        if (mantissa == 0)
            return 0.0f;
        const float v = std::ldexp(static_cast<float>(mantissa) / 1024.0f, -14);
        return sign ? -v : v;
    }
    const float v =
        std::ldexp(1.0f + static_cast<float>(mantissa) / 1024.0f, static_cast<int>(exponent) - 15);
    return sign ? -v : v;
}

// Reference decode: one trit from llama.cpp's fixed-point rule.
float ref_trit(uint8_t b, int level) {
    static const int kPow3[6] = {1, 3, 9, 27, 81, 243};
    const uint8_t q = static_cast<uint8_t>(static_cast<int>(b) * kPow3[level]);
    return static_cast<float>(static_cast<int>((static_cast<uint16_t>(q) * 3u) >> 8) - 1);
}

// Scalar reference for one row: element-major loop over the level-major block,
// double accumulation so the comparison is not limited by the reference.
double ref_row_dot(const uint8_t* row, const float* x, int K) {
    constexpr int BE = 256, BS = 54;
    const int blocks_per_row = (K + BE - 1) / BE;
    double sum = 0.0;
    for (int bi = 0; bi < blocks_per_row; ++bi) {
        const uint8_t* b = row + bi * BS;
        uint16_t d_bits;
        std::memcpy(&d_bits, b + 52, sizeof(d_bits));
        const double d = fp16_to_fp32_ref(d_bits);
        const int base = bi * BE;
        for (int n = 0; n < 5; ++n)
            for (int m = 0; m < 32 && base + n * 32 + m < K; ++m)
                sum += d * ref_trit(b[m], n) * x[base + n * 32 + m];
        for (int n = 0; n < 5; ++n)
            for (int m = 0; m < 16 && base + 160 + n * 16 + m < K; ++m)
                sum += d * ref_trit(b[32 + m], n) * x[base + 160 + n * 16 + m];
        for (int n = 0; n < 4; ++n)
            for (int j = 0; j < 4 && base + 240 + n * 4 + j < K; ++j)
                sum += d * ref_trit(b[48 + j], n) * x[base + 240 + n * 4 + j];
    }
    return sum;
}

// Build N rows of random TQ1_0 blocks (random trits, moderate fp16 scales).
std::vector<uint8_t> make_weights(int N, int K) {
    constexpr int BE = 256, BS = 54;
    const int blocks_per_row = (K + BE - 1) / BE;
    std::vector<uint8_t> w(static_cast<size_t>(N) * blocks_per_row * BS);
    for (int n = 0; n < N; ++n) {
        uint8_t* row = w.data() + static_cast<size_t>(n) * blocks_per_row * BS;
        for (int bi = 0; bi < blocks_per_row; ++bi) {
            uint8_t* blk = row + bi * BS;
            for (int j = 0; j < 52; ++j)
                blk[j] = next_byte();
            // Normal fp16 with exponent 7..12 (2^-8 .. 2^-3): keeps the dot
            // magnitude reasonable without any inf/nan scale surprises.
            const uint16_t d_bits = static_cast<uint16_t>(0x1C00u | (next_byte() & 0x3FFu));
            std::memcpy(blk + 52, &d_bits, sizeof(d_bits));
        }
    }
    return w;
}

bool close_enough(double got, double ref) {
    return std::fabs(got - ref) <= 1e-5 * (1.0 + std::fabs(ref));
}

// Reference trit for element j of a native 54-byte block (level-major layout).
int ref_trit_at(const uint8_t* b, int j) {
    if (j < 160)
        return static_cast<int>(ref_trit(b[j % 32], j / 32));
    if (j < 240)
        return static_cast<int>(ref_trit(b[32 + (j - 160) % 16], (j - 160) / 16));
    return static_cast<int>(ref_trit(b[48 + (j - 240) % 4], (j - 240) / 4));
}

// Reference for the 2-bit/int8 path: x is quantized per 256-element block with
// the same absmax/127 rule the kernel uses, so the comparison is exact up to
// float rounding rather than limited by quantization error.
double ref_row_dot_q8(const uint8_t* row, const float* x, int K) {
    constexpr int BE = 256, BS = 54;
    const int blocks_per_row = (K + BE - 1) / BE;
    double sum = 0.0;
    std::vector<int> q(BE);
    for (int bi = 0; bi < blocks_per_row; ++bi) {
        const uint8_t* b = row + bi * BS;
        uint16_t d_bits;
        std::memcpy(&d_bits, b + 52, sizeof(d_bits));
        const double d = fp16_to_fp32_ref(d_bits);
        const float* xb = x + bi * BE;
        float amax = 0.0f;
        for (int j = 0; j < BE; ++j)
            amax = std::max(amax, std::fabs(xb[j]));
        const float s = amax > 0.0f ? amax / 127.0f : 0.0f;
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        for (int j = 0; j < BE; ++j) {
            int v = static_cast<int>(std::lrintf(xb[j] * inv));
            v = std::max(-127, std::min(127, v));
            q[j] = v;
        }
        double block = 0.0;
        for (int j = 0; j < BE; ++j)
            block += static_cast<double>(ref_trit_at(b, j)) * q[j];
        sum += d * static_cast<double>(s) * block;
    }
    return sum;
}

}  // namespace

int main() {
    std::printf("== fused TQ1_0 x FP32 GEMV (CPU) ==\n");

#ifndef USE_AVX2
    std::printf("built without AVX2; skipping\n");
    return 0;
#else
    // ---- 1. raw kernel parity, including the K % 256 tail ----
    for (int N : {1, 4, 17}) {
        for (int K : {256, 2048, 2048 + 64}) {
            for (int M : {1, 3}) {
                const std::vector<uint8_t> w = make_weights(N, K);
                std::vector<float> a(static_cast<size_t>(M) * K);
                for (auto& v : a)
                    v = next_float();

                std::vector<float> out(static_cast<size_t>(M) * N, 0.0f);
                forge::cpu::gemv_tq1_0_transB_avx2(a.data(), w.data(), out.data(), M, K, N);

                constexpr int BE = 256, BS = 54;
                const int blocks_per_row = (K + BE - 1) / BE;
                double worst = 0.0;
                for (int m = 0; m < M; ++m)
                    for (int n = 0; n < N; ++n) {
                        const double ref =
                            ref_row_dot(w.data() + static_cast<size_t>(n) * blocks_per_row * BS,
                                        a.data() + static_cast<size_t>(m) * K, K);
                        worst =
                            std::max(worst, std::fabs(out[static_cast<size_t>(m) * N + n] - ref));
                    }
                char buf[160];
                std::snprintf(buf, sizeof(buf),
                              "kernel N=%d K=%d M=%d matches reference (max |err| %.2e)", N, K, M,
                              worst);
                check(worst < 1e-4, buf);
            }
        }
    }

    // ---- 2. 2-bit repack: codes decode back to the reference trits exactly ----
    {
        constexpr int N = 3, K = 2048;
        const std::vector<uint8_t> w = make_weights(N, K);
        const uint8_t* rep = forge::ops::get_repacked_tq1_0(w.data(), K, N);
        check(rep != nullptr, "repack available for K % 256 == 0");
        check(forge::ops::get_repacked_tq1_0(w.data(), K + 64, N) == nullptr,
              "repack declines K % 256 != 0");
        if (rep) {
            const int bpr = K / 256;
            long bad = 0;
            for (int n = 0; n < N; ++n)
                for (int bi = 0; bi < bpr; ++bi) {
                    const uint8_t* src = w.data() + static_cast<size_t>(n * bpr + bi) * 54;
                    const uint8_t* blk = rep + static_cast<size_t>(n * bpr + bi) * 66;
                    for (int j = 0; j < 256; ++j) {
                        const int code = static_cast<int>((blk[j >> 2] >> (2 * (j & 3))) & 3);
                        if (code != ref_trit_at(src, j) + 1)
                            ++bad;
                    }
                    uint16_t d_rep, d_src;
                    std::memcpy(&d_rep, blk + 64, sizeof(d_rep));
                    std::memcpy(&d_src, src + 52, sizeof(d_src));
                    if (d_rep != d_src)
                        ++bad;
                }
            char buf[128];
            std::snprintf(buf, sizeof(buf), "repack codes match reference trits (%ld mismatches)",
                          bad);
            check(bad == 0, buf);
        }
    }

    // ---- 3. v2 kernel parity against a Q8-activation reference ----
    for (int N : {1, 4, 17}) {
        for (int M : {1, 3}) {
            constexpr int K = 2048;
            const std::vector<uint8_t> w = make_weights(N, K);
            const uint8_t* rep = forge::ops::get_repacked_tq1_0(w.data(), K, N);
            if (!rep) {
                check(false, "v2 kernel setup repack");
                continue;
            }
            std::vector<float> a(static_cast<size_t>(M) * K);
            for (auto& v : a)
                v = next_float();
            std::vector<float> out(static_cast<size_t>(M) * N, 0.0f);
            forge::cpu::gemv_tq1_0_2bit_transB_avx2(a.data(), rep, out.data(), M, K, N);

            const int bpr = K / 256;
            double worst = 0.0;
            for (int m = 0; m < M; ++m)
                for (int n = 0; n < N; ++n) {
                    const double ref = ref_row_dot_q8(w.data() + static_cast<size_t>(n) * bpr * 54,
                                                      a.data() + static_cast<size_t>(m) * K, K);
                    worst = std::max(worst, std::fabs(out[static_cast<size_t>(m) * N + n] - ref));
                }
            char buf[160];
            std::snprintf(buf, sizeof(buf),
                          "2bit kernel N=%d M=%d matches q8 reference (max |err| %.2e)", N, M,
                          worst);
            check(worst < 1e-4, buf);
        }
    }

    // ---- 4. matmul_transB dispatch parity (and the env fallbacks) ----
    const bool repack_active = std::getenv("FORGE_NO_TQ1_REPACK") == nullptr &&
                               std::getenv("FORGE_NO_TQ1_FUSED") == nullptr;
    std::printf("  dispatch path: %s\n",
                repack_active ? "2-bit repack + int8" : "FP32 fused/generic");
    for (int M : {1, 4}) {
        constexpr int N = 7, K = 2048;
        const std::vector<uint8_t> w = make_weights(N, K);
        std::vector<float> a(static_cast<size_t>(M) * K);
        for (auto& v : a)
            v = next_float();

        auto w_t = std::make_shared<forge::Tensor>(
            forge::DataType::TQ1_0, std::vector<int64_t>{N, K}, forge::DeviceType::CPU);
        auto a_t = std::make_shared<forge::Tensor>(
            forge::DataType::FP32, std::vector<int64_t>{M, K}, forge::DeviceType::CPU);
        std::memcpy(w_t->data(), w.data(), w.size());
        std::memcpy(a_t->data(), a.data(), a.size() * sizeof(float));

        auto out_t = forge::ops::matmul_transB(a_t, w_t);
        const float* out = static_cast<const float*>(out_t->data());

        constexpr int BE = 256, BS = 54;
        const int blocks_per_row = (K + BE - 1) / BE;
        double worst = 0.0;
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                const uint8_t* row = w.data() + static_cast<size_t>(n) * blocks_per_row * BS;
                const float* x = a.data() + static_cast<size_t>(m) * K;
                const double ref =
                    repack_active ? ref_row_dot_q8(row, x, K) : ref_row_dot(row, x, K);
                worst = std::max(worst, std::fabs(out[static_cast<size_t>(m) * N + n] - ref));
            }
        char buf[176];
        std::snprintf(buf, sizeof(buf), "matmul_transB M=%d matches %s reference (max |err| %.2e)",
                      M, repack_active ? "q8" : "fp32", worst);
        check(worst < 1e-4, buf);
    }

    std::printf("== %d passed, %d failed ==\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
#endif
}
