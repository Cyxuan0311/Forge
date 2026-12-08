// Numerical gate for paired Q/K RMSNorm.
#include <cmath>
#include <cstdio>
#include <vector>

#include "forge/inference/layers/norm_executor.h"
#include "forge/tensor.h"

namespace {

bool close(const forge::TensorPtr& a, const forge::TensorPtr& b) {
    if (a->shape() != b->shape() || a->dtype() != b->dtype())
        return false;
    const float* x = static_cast<const float*>(a->data());
    const float* y = static_cast<const float*>(b->data());
    for (int64_t i = 0; i < a->numel(); ++i) {
        if (!std::isfinite(x[i]) || std::fabs(x[i] - y[i]) > 1e-5f) {
            std::printf("  i=%lld pair=%.6f single=%.6f\n", (long long)i, x[i], y[i]);
            return false;
        }
    }
    return true;
}

}  // namespace

int main() {
    constexpr int seq = 3, nq = 8, nkv = 2, hd = 16;
    std::vector<float> q(seq * nq * hd), k(seq * nkv * hd);
    std::vector<float> qw(hd), kw(hd);
    for (size_t i = 0; i < q.size(); ++i)
        q[i] = std::sin(0.13f * (float)i);
    for (size_t i = 0; i < k.size(); ++i)
        k[i] = std::cos(0.11f * (float)i);
    for (int i = 0; i < hd; ++i) {
        qw[i] = 0.8f + 0.2f * std::sin(0.1f * i);
        kw[i] = 1.1f + 0.3f * std::cos(0.1f * i);
    }

    auto tq = std::make_shared<forge::Tensor>(forge::Tensor::from_buffer(
        q.data(), forge::DataType::FP32, std::vector<int64_t>{seq, nq * hd}, forge::DeviceType::CPU,
        false));
    auto tk = std::make_shared<forge::Tensor>(forge::Tensor::from_buffer(
        k.data(), forge::DataType::FP32, std::vector<int64_t>{seq, nkv * hd},
        forge::DeviceType::CPU, false));
    auto tqw = std::make_shared<forge::Tensor>(forge::Tensor::from_buffer(
        qw.data(), forge::DataType::FP32, std::vector<int64_t>{hd}, forge::DeviceType::CPU, false));
    auto tkw = std::make_shared<forge::Tensor>(forge::Tensor::from_buffer(
        kw.data(), forge::DataType::FP32, std::vector<int64_t>{hd}, forge::DeviceType::CPU, false));

    constexpr float eps = 1e-5f;
    auto pair = forge::NormExecutor::apply_qk_norm_pair(tq, tk, tqw, tkw, nq, nkv, hd, eps,
                                                        forge::DeviceType::CPU);
    auto q_ref = forge::NormExecutor::apply_qk_norm(tq, tqw, nq, hd, eps, forge::DeviceType::CPU);
    auto k_ref = forge::NormExecutor::apply_qk_norm(tk, tkw, nkv, hd, eps, forge::DeviceType::CPU);

    bool ok = close(pair.q, q_ref) && close(pair.k, k_ref);
    std::printf("%s\n", ok ? "qk_norm pair OK" : "FAIL: qk_norm pair mismatch");
    return ok ? 0 : 1;
}
