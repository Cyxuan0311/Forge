// Correctness gate for IQ2_XXS fused attention Q + output-gate projection.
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

std::vector<uint8_t> make_iq2_xxs(int K, int N) {
    const int nb = K / 256;
    std::vector<uint8_t> w(static_cast<size_t>(N) * nb * 66);
    uint32_t seed = 7788;
    for (size_t off = 0; off < w.size(); off += 66) {
        const uint16_t d = 0x3C00;  // fp16 1.0
        std::memcpy(w.data() + off, &d, 2);
        for (size_t i = 2; i < 66; ++i) {
            seed = seed * 1103515245u + 12345u;
            w[off + i] = static_cast<uint8_t>(seed >> 16);
        }
    }
    return w;
}

bool close_range(const float* fused, const float* ref, int n, const char* what) {
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(fused[i]) || std::fabs(fused[i] - ref[i]) > 2e-3f) {
            std::printf("  %s i=%d fused=%.6f ref=%.6f\n", what, i, fused[i], ref[i]);
            return false;
        }
    }
    return true;
}

}  // namespace

int main() {
    constexpr int K = 512, Nq = 64, Ng = 32;
    std::vector<float> a(K);
    for (int i = 0; i < K; ++i)
        a[i] = std::sin(0.1f * i);
    auto wq = make_iq2_xxs(K, Nq);
    auto wg = make_iq2_xxs(K, Ng);

    auto x = std::make_shared<forge::Tensor>(
        forge::Tensor::from_buffer(a.data(), forge::DataType::FP32, std::vector<int64_t>{1, K},
                                   forge::DeviceType::CPU, false));
    auto tq = std::make_shared<forge::Tensor>(
        forge::Tensor::from_buffer(wq.data(), forge::DataType::IQ2_XXS, std::vector<int64_t>{Nq, K},
                                   forge::DeviceType::CPU, false));
    auto tg = std::make_shared<forge::Tensor>(
        forge::Tensor::from_buffer(wg.data(), forge::DataType::IQ2_XXS, std::vector<int64_t>{Ng, K},
                                   forge::DeviceType::CPU, false));

    auto fused = forge::ops::matmul_transB_fused_q_gate_iq2_xxs(x, tq, tg);
    auto q = forge::ops::matmul_transB(x, tq);
    auto g = forge::ops::matmul_transB(x, tg);
    const float* f = static_cast<const float*>(fused->data());
    const float* rq = static_cast<const float*>(q->data());
    const float* rg = static_cast<const float*>(g->data());

    check(fused->shape() == std::vector<int64_t>{1, Nq + Ng}, "fused output shape");
    check(close_range(f, rq, Nq, "q"), "Q portion matches separate matmul");
    check(close_range(f + Nq, rg, Ng, "gate"), "gate portion matches separate matmul");

    std::printf("\n=== %d/%d checks passed ===\n", g_pass, g_pass + g_fail);
    return g_fail == 0 ? 0 : 1;
}
