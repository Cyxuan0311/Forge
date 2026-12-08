#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "cpu/arch/x86/repack.h"
#include "forge/operator_matmul.h"
#include "forge/tensor.h"

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok)
        ++failures;
}

std::vector<uint8_t> make_qk(int block_bytes, int K, int N) {
    const int nb = K / 256;
    std::vector<uint8_t> w(static_cast<size_t>(N) * nb * block_bytes);
    for (size_t off = 0; off < w.size(); off += block_bytes) {
        uint16_t d = 0x3C00;
        std::memcpy(w.data() + off, &d, 2);
    }
    return w;
}

bool close(const forge::TensorPtr& a, const forge::TensorPtr& b) {
    if (a->shape() != b->shape())
        return false;
    const float* x = static_cast<const float*>(a->data());
    const float* y = static_cast<const float*>(b->data());
    for (int64_t i = 0; i < a->numel(); ++i) {
        if (!std::isfinite(x[i]) || std::fabs(x[i] - y[i]) > 1e-5f) {
            std::printf("  i=%lld direct=%.6f ref=%.6f\n", (long long)i, x[i], y[i]);
            return false;
        }
    }
    return true;
}

}  // namespace

int main() {
#ifndef USE_AVX2
    std::printf("skip: pre-repacked GEMV requires AVX2\n");
    return 0;
#else
    constexpr int K = 2048, N = 512;
    std::vector<float> a(K);
    for (int i = 0; i < K; ++i)
        a[i] = std::sin(0.1f * i);
    auto x = std::make_shared<forge::Tensor>(
        forge::Tensor::from_buffer(a.data(), forge::DataType::FP32, std::vector<int64_t>{1, K},
                                   forge::DeviceType::CPU, false));

    auto q4 = make_qk(144, K, N);
    auto q6 = make_qk(210, K, N);
    auto t4 = std::make_shared<forge::Tensor>(
        forge::Tensor::from_buffer(q4.data(), forge::DataType::Q4_K, std::vector<int64_t>{N, K},
                                   forge::DeviceType::CPU, false));
    auto t6 = std::make_shared<forge::Tensor>(
        forge::Tensor::from_buffer(q6.data(), forge::DataType::Q6_K, std::vector<int64_t>{N, K},
                                   forge::DeviceType::CPU, false));

    const uint8_t* r4 = forge::ops::get_repacked_q4_K(t4->data(), K, N);
    const uint8_t* r6 = forge::ops::get_repacked_q6_K(t6->data(), K, N);
    check(r4 != nullptr && r6 != nullptr, "repack pointers available");
    if (!r4 || !r6)
        return 1;

    auto d4 = forge::ops::matmul_transB_prepacked_q4_k(x, r4, K, N);
    check(close(d4, forge::ops::matmul_transB(x, t4)), "Q4_K pre-repacked GEMV parity");
    auto d6 = forge::ops::matmul_transB_prepacked_q6_k(x, r6, K, N);
    check(close(d6, forge::ops::matmul_transB(x, t6)), "Q6_K pre-repacked GEMV parity");

    std::printf("\n%d failures\n", failures);
    return failures == 0 ? 0 : 1;
#endif
}
