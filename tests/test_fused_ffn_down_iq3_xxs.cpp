// Correctness gate for IQ3_XXS fused FFN down + residual / postnorm + residual.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "forge/operator_elementwise.h"
#include "forge/operator_matmul.h"
#include "forge/operator_norm.h"
#include "forge/tensor.h"

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const char* what) {
    if (ok)
        ++g_pass;
    else {
        ++g_fail;
        std::printf("FAIL: %s\n", what);
    }
}

std::vector<uint8_t> make_iq3_xxs(int K, int N) {
    const int nb = K / 256;
    std::vector<uint8_t> w(static_cast<size_t>(N) * nb * 98);
    uint32_t seed = 4242;
    for (size_t off = 0; off < w.size(); off += 98) {
        const uint16_t d = 0x3C00;  // fp16 1.0
        std::memcpy(w.data() + off, &d, 2);
        for (size_t i = 2; i < 98; ++i) {
            seed = seed * 1103515245u + 12345u;
            w[off + i] = static_cast<uint8_t>(seed >> 16);
        }
    }
    return w;
}

bool close(const forge::TensorPtr& a, const forge::TensorPtr& b) {
    if (a->shape() != b->shape())
        return false;
    const float* x = static_cast<const float*>(a->data());
    const float* y = static_cast<const float*>(b->data());
    for (int64_t i = 0; i < a->numel(); ++i) {
        if (!std::isfinite(x[i]) || std::fabs(x[i] - y[i]) > 2e-3f) {
            std::printf("  i=%lld fused=%.6f ref=%.6f\n", (long long)i, x[i], y[i]);
            return false;
        }
    }
    return true;
}

}  // namespace

int main() {
    constexpr int K = 512, N = 64;
    std::vector<float> a(K), residual(N), nw(N);
    for (int i = 0; i < K; ++i)
        a[i] = std::sin(0.1f * i);
    for (int i = 0; i < N; ++i) {
        residual[i] = 0.25f * std::cos(0.2f * i);
        nw[i] = 0.8f + 0.2f * std::sin(0.05f * i);
    }
    auto w = make_iq3_xxs(K, N);

    auto x = std::make_shared<forge::Tensor>(
        forge::Tensor::from_buffer(a.data(), forge::DataType::FP32, std::vector<int64_t>{1, K},
                                   forge::DeviceType::CPU, false));
    auto gw = std::make_shared<forge::Tensor>(
        forge::Tensor::from_buffer(w.data(), forge::DataType::IQ3_XXS, std::vector<int64_t>{N, K},
                                   forge::DeviceType::CPU, false));
    auto gr = std::make_shared<forge::Tensor>(
        forge::Tensor::from_buffer(residual.data(), forge::DataType::FP32,
                                   std::vector<int64_t>{1, N}, forge::DeviceType::CPU, false));
    auto gn = std::make_shared<forge::Tensor>(forge::Tensor::from_buffer(
        nw.data(), forge::DataType::FP32, std::vector<int64_t>{N}, forge::DeviceType::CPU, false));

    auto fused = forge::ops::matmul_transB_fused_ffn_down_residual_iq3_xxs(x, gw, gr);
    auto ref = forge::ops::add(gr, forge::ops::matmul_transB(x, gw));
    check(close(fused, ref), "IQ3_XXS fused down + residual matches separate ops");

    constexpr float eps = 1e-5f;
    auto fused_pn =
        forge::ops::matmul_transB_fused_ffn_down_postnorm_residual_iq3_xxs(x, gw, gr, gn, eps);
    auto raw = forge::ops::matmul_transB(x, gw);
    auto normed = forge::ops::rms_norm(raw, gn, eps);
    auto ref_pn = forge::ops::add(gr, normed);
    check(close(fused_pn, ref_pn), "IQ3_XXS fused postnorm + residual matches separate ops");

    std::printf("\n=== %d/%d checks passed ===\n", g_pass, g_pass + g_fail);
    return g_fail == 0 ? 0 : 1;
}
