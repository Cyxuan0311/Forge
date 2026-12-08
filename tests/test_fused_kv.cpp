// Correctness gate for fused IQ4_XS K + Q5_K V projection.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "forge/operator_matmul.h"
#include "forge/tensor.h"

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (ok)
        std::printf("ok   %s\n", what);
    else {
        ++g_fail;
        std::printf("FAIL %s\n", what);
    }
}

std::vector<uint8_t> make_iq4_xs(int K, int N) {
    const int nb = K / 256;
    std::vector<uint8_t> w(static_cast<size_t>(N) * nb * 136);
    uint32_t seed = 13579;
    for (size_t off = 0; off < w.size(); off += 136) {
        const uint16_t d = 0x3C00;
        std::memcpy(w.data() + off, &d, 2);
        for (size_t i = 2; i < 136; ++i) {
            seed = seed * 1103515245u + 12345u;
            w[off + i] = static_cast<uint8_t>(seed >> 16);
        }
    }
    return w;
}

std::vector<uint8_t> make_q5_k(int K, int N) {
    const int nb = K / 256;
    std::vector<uint8_t> w(static_cast<size_t>(N) * nb * 176);
    uint32_t seed = 24680;
    for (size_t off = 0; off < w.size(); off += 176) {
        const uint16_t d = 0x3C00, dmin = 0x2800;
        std::memcpy(w.data() + off, &d, 2);
        std::memcpy(w.data() + off + 2, &dmin, 2);
        for (size_t i = 4; i < 176; ++i) {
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
    constexpr int K = 512, Nk = 64, Nv = 32;
    std::vector<float> a(K);
    for (int i = 0; i < K; ++i)
        a[i] = std::sin(0.1f * i);
    auto wk = make_iq4_xs(K, Nk);
    auto wv = make_q5_k(K, Nv);

    auto x = std::make_shared<forge::Tensor>(
        forge::Tensor::from_buffer(a.data(), forge::DataType::FP32, std::vector<int64_t>{1, K},
                                   forge::DeviceType::CPU, false));
    auto tk = std::make_shared<forge::Tensor>(
        forge::Tensor::from_buffer(wk.data(), forge::DataType::IQ4_XS, std::vector<int64_t>{Nk, K},
                                   forge::DeviceType::CPU, false));
    auto tv = std::make_shared<forge::Tensor>(
        forge::Tensor::from_buffer(wv.data(), forge::DataType::Q5_K, std::vector<int64_t>{Nv, K},
                                   forge::DeviceType::CPU, false));

    auto fused = forge::ops::matmul_transB_fused_kv_iq4_xs_q5_k(x, tk, tv);
    auto k = forge::ops::matmul_transB(x, tk);
    auto v = forge::ops::matmul_transB(x, tv);
    const float* f = static_cast<const float*>(fused->data());
    const float* rk = static_cast<const float*>(k->data());
    const float* rv = static_cast<const float*>(v->data());

    check(fused->shape() == std::vector<int64_t>{1, Nk + Nv}, "fused KV output shape");
    check(close_range(f, rk, Nk, "k"), "K portion matches separate matmul");
    check(close_range(f + Nk, rv, Nv, "v"), "V portion matches separate matmul");

    std::printf("\n%d failures\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
