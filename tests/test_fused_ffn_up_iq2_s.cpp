// Correctness gate for the opt-in fused IQ2_S FFN gate+up operator.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "forge/operator_elementwise.h"
#include "forge/operator_matmul.h"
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

std::vector<uint8_t> make_iq2_s(int K, int N) {
    const int nb = K / 256;
    std::vector<uint8_t> w(static_cast<size_t>(N) * nb * 82);
    uint32_t seed = 9876;
    for (size_t off = 0; off < w.size(); off += 82) {
        const uint16_t d = 0x3C00;
        std::memcpy(w.data() + off, &d, 2);
        for (int i = 2; i < 82; ++i) {
            seed = seed * 1103515245u + 12345u;
            w[off + i] = static_cast<uint8_t>(seed >> 16);
        }
    }
    return w;
}

}  // namespace

int main() {
    constexpr int K = 512, N = 64;
    std::vector<float> a(K);
    for (int i = 0; i < K; ++i)
        a[i] = std::sin(0.1f * i);
    auto wg = make_iq2_s(K, N), wu = make_iq2_s(K, N);

    auto x = std::make_shared<forge::Tensor>(
        forge::Tensor::from_buffer(a.data(), forge::DataType::FP32, std::vector<int64_t>{1, K},
                                   forge::DeviceType::CPU, false));
    auto gw = std::make_shared<forge::Tensor>(
        forge::Tensor::from_buffer(wg.data(), forge::DataType::IQ2_S, std::vector<int64_t>{N, K},
                                   forge::DeviceType::CPU, false));
    auto uw = std::make_shared<forge::Tensor>(
        forge::Tensor::from_buffer(wu.data(), forge::DataType::IQ2_S, std::vector<int64_t>{N, K},
                                   forge::DeviceType::CPU, false));

    auto fused = forge::ops::matmul_transB_fused_ffn_up_iq2_s(x, gw, uw);
    auto gate = forge::ops::matmul_transB(x, gw);
    auto up = forge::ops::matmul_transB(x, uw);
    auto ref = forge::ops::silu_multiply(gate, up);

    check(fused->shape() == ref->shape(), "fused output shape");
    const float* f = static_cast<const float*>(fused->data());
    const float* r = static_cast<const float*>(ref->data());
    bool ok = true;
    for (int64_t i = 0; i < fused->numel(); ++i) {
        if (!std::isfinite(f[i]) || std::fabs(f[i] - r[i]) > 2e-3f) {
            std::printf("  i=%lld fused=%.6f ref=%.6f\n", (long long)i, f[i], r[i]);
            ok = false;
            break;
        }
    }
    check(ok, "fused IQ2_S gate+up matches separate matmul + silu_multiply");

    std::printf("\n=== %d/%d checks passed ===\n", g_pass, g_pass + g_fail);
    return g_fail == 0 ? 0 : 1;
}
