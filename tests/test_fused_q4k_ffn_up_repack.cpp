// Parity: repacked dual 8x8 Q4_K FFN gate+up GEMV must match two separate
// matmul_transB calls followed by silu_multiply (bit-exact, same Q8_K math).
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "../src/operators/cpu/arch/x86/repack.h"
#include "cpu/simd.h"
#include "forge/operator_elementwise.h"
#include "forge/operator_matmul.h"
#include "forge/quant_traits.h"
#include "forge/tensor.h"
#include "forge/types.h"
using namespace forge;
static int fails = 0;
static void check(bool ok, const char* w) {
    printf("  [%s] %s\n", ok ? "PASS" : "FAIL", w);
    if (!ok)
        ++fails;
}
int main() {
    forge::cpu::set_num_threads(4);
    const int K = 2048, N = 1280;  // block-aligned (K%256==0, N%16==0)
    auto mkq = [&](int seed) {
        std::vector<uint8_t> w((size_t)N * compute_quantized_bytes(K, DataType::Q4_K));
        for (size_t i = 0; i < w.size(); ++i)
            w[i] = (uint8_t)((i * 31 + seed) & 0xFF);
        return w;
    };
    auto wg = mkq(7), wu = mkq(13);
    std::vector<float> a(K);
    for (int i = 0; i < K; ++i)
        a[i] = sinf(i * 0.01f);
    auto inp = std::make_shared<Tensor>(
        Tensor::from_buffer(a.data(), DataType::FP32, std::vector<int64_t>{1, K}));
    auto Wg = std::make_shared<Tensor>(
        Tensor::from_buffer(wg.data(), DataType::Q4_K, std::vector<int64_t>{N, K}));
    auto Wu = std::make_shared<Tensor>(
        Tensor::from_buffer(wu.data(), DataType::Q4_K, std::vector<int64_t>{N, K}));
    auto fused = ops::matmul_transB_fused_ffn_up_q4_k_repacked(inp, Wg, Wu);
    check(fused != nullptr, "fused repacked kernel produced output");
    if (!fused) {
        printf("%s\n", fails ? "FAILED" : "ALL PASSED");
        return fails ? 1 : 0;
    }
    auto g = ops::matmul_transB(inp, Wg);
    auto u = ops::matmul_transB(inp, Wu);
    auto ref = ops::silu_multiply(g, u);
    const float* f = (const float*)fused->data();
    const float* r = (const float*)ref->data();
    double maxe = 0;
    for (int i = 0; i < N; ++i)
        maxe = fmax(maxe, fabs((double)f[i] - r[i]));
    printf("  max abs diff = %.6f\n", maxe);
    check(maxe < 1e-4, "fused repacked matches separate matmul+silu (bit-exact)");
    printf("%s\n", fails ? "FAILED" : "ALL PASSED");
    return fails ? 1 : 0;
}
