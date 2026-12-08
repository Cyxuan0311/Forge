#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "forge/operator_elementwise.h"
#include "forge/operator_matmul.h"
#include "forge/tensor.h"

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok)
        ++failures;
}

std::vector<uint8_t> make_iq4_xs(int K, int N, uint32_t seed) {
    constexpr int kBlockSize = 136;
    const int nb = K / 256;
    std::vector<uint8_t> w(static_cast<size_t>(N) * nb * kBlockSize);
    for (int n = 0; n < N; ++n) {
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = w.data() + (static_cast<size_t>(n) * nb + b) * kBlockSize;
            uint16_t d = 0x3C00;  // 1.0
            uint16_t h = 0x0000;
            std::memcpy(blk, &d, 2);
            std::memcpy(blk + 2, &h, 2);
            for (int g = 0; g < 4; ++g)
                blk[4 + g] = 0x11;  // all sub-scales = d*(1-32)
            for (int i = 8; i < kBlockSize; ++i) {
                seed = seed * 1103515245u + 12345u;
                blk[i] = static_cast<uint8_t>(seed >> 16);
            }
        }
    }
    return w;
}

bool close(const forge::TensorPtr& a, const forge::TensorPtr& b) {
    if (a->shape() != b->shape() || a->numel() != b->numel())
        return false;
    const float* x = static_cast<const float*>(a->data());
    const float* y = static_cast<const float*>(b->data());
    for (int64_t i = 0; i < a->numel(); ++i) {
        const float tol = 2e-4f * std::max(1.0f, std::fabs(y[i]));
        if (!std::isfinite(x[i]) || std::fabs(x[i] - y[i]) > tol) {
            std::printf("  i=%lld fused=%.6f ref=%.6f\n", (long long)i, x[i], y[i]);
            return false;
        }
    }
    return true;
}

}  // namespace

int main() {
#ifndef USE_AVX2
    std::printf("skip: IQ4_XS fused FFN up requires AVX2\n");
    return 0;
#else
    constexpr int K = 2048, N = 512;
    std::vector<float> a(K);
    for (int i = 0; i < K; ++i)
        a[i] = std::sin(0.07f * i) * 0.5f;

    auto x = std::make_shared<forge::Tensor>(
        forge::Tensor::from_buffer(a.data(), forge::DataType::FP32, std::vector<int64_t>{1, K},
                                   forge::DeviceType::CPU, false));

    auto gate_w = make_iq4_xs(K, N, 13579);
    auto up_w = make_iq4_xs(K, N, 24680);
    auto gate = std::make_shared<forge::Tensor>(
        forge::Tensor::from_buffer(gate_w.data(), forge::DataType::IQ4_XS,
                                   std::vector<int64_t>{N, K}, forge::DeviceType::CPU, false));
    auto up = std::make_shared<forge::Tensor>(
        forge::Tensor::from_buffer(up_w.data(), forge::DataType::IQ4_XS, std::vector<int64_t>{N, K},
                                   forge::DeviceType::CPU, false));

    auto fused = forge::ops::matmul_transB_fused_ffn_up_iq4_xs(x, gate, up);
    auto ref_gate = forge::ops::matmul_transB(x, gate);
    auto ref_up = forge::ops::matmul_transB(x, up);
    auto ref = forge::ops::silu_multiply(ref_gate, ref_up);

    check(fused && ref, "fused and reference outputs available");
    if (fused && ref)
        check(close(fused, ref), "IQ4_XS fused FFN up parity");

    std::printf("\n%d failures\n", failures);
    return failures == 0 ? 0 : 1;
#endif
}
