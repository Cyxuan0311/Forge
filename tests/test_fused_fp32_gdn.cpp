// Parity test: matmul_transB_fused_qkv_z_ab_fp32 vs 4 separate matmul_transB.
#include <cmath>
#include <cstdio>
#include <vector>

#include "forge/operator_matmul.h"
#include "forge/tensor.h"
using namespace forge;
#include "forge/types.h"
static int g_fail = 0;
static void check(bool ok, const char* w) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", w);
    if (!ok)
        ++g_fail;
}
static float maxerr(const std::vector<float>& a, const std::vector<float>& b) {
    float e = 0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i)
        e = fmaxf(e, fabsf(a[i] - b[i]));
    return e;
}
int main() {
    const int K = 256, Nq = 512, Nz = 256, Na = 32, Nb = 32;
    std::vector<float> a(K), wq(Nq * K), wz(Nz * K), wa(Na * K), wb(Nb * K);
    for (int i = 0; i < K; ++i)
        a[i] = sinf(i * 0.11f);
    for (int i = 0; i < Nq * K; ++i)
        wq[i] = cosf(i * 0.07f) * 0.5f;
    for (int i = 0; i < Nz * K; ++i)
        wz[i] = sinf(i * 0.13f) * 0.4f;
    for (int i = 0; i < Na * K; ++i)
        wa[i] = cosf(i * 0.17f) * 0.3f;
    for (int i = 0; i < Nb * K; ++i)
        wb[i] = sinf(i * 0.19f) * 0.3f;
    auto inp = std::make_shared<Tensor>(
        Tensor::from_buffer(a.data(), DataType::FP32, std::vector<int64_t>{1, K}));
    auto Q = std::make_shared<Tensor>(
        Tensor::from_buffer(wq.data(), DataType::FP32, std::vector<int64_t>{Nq, K}));
    auto Z = std::make_shared<Tensor>(
        Tensor::from_buffer(wz.data(), DataType::FP32, std::vector<int64_t>{Nz, K}));
    auto A = std::make_shared<Tensor>(
        Tensor::from_buffer(wa.data(), DataType::FP32, std::vector<int64_t>{Na, K}));
    auto B = std::make_shared<Tensor>(
        Tensor::from_buffer(wb.data(), DataType::FP32, std::vector<int64_t>{Nb, K}));
    auto f = forge::ops::matmul_transB_fused_qkv_z_ab_fp32(inp, Q, Z, A, B);
    auto q0 = forge::ops::matmul_transB(inp, Q), z0 = forge::ops::matmul_transB(inp, Z);
    auto a0 = forge::ops::matmul_transB(inp, A), b0 = forge::ops::matmul_transB(inp, B);
    std::vector<float> fq((float*)f.qkv->data(), (float*)f.qkv->data() + Nq),
        fz((float*)f.z->data(), (float*)f.z->data() + Nz),
        fa((float*)f.alpha->data(), (float*)f.alpha->data() + Na),
        fb((float*)f.beta->data(), (float*)f.beta->data() + Nb);
    std::vector<float> q0v((float*)q0->data(), (float*)q0->data() + Nq),
        z0v((float*)z0->data(), (float*)z0->data() + Nz),
        a0v((float*)a0->data(), (float*)a0->data() + Na),
        b0v((float*)b0->data(), (float*)b0->data() + Nb);
    check(maxerr(fq, q0v) < 1e-4, "fused fp32 qkv matches separate");
    check(maxerr(fz, z0v) < 1e-4, "fused fp32 z matches separate");
    check(maxerr(fa, a0v) < 1e-4, "fused fp32 alpha matches separate");
    check(maxerr(fb, b0v) < 1e-4, "fused fp32 beta matches separate");
    std::printf("%s\n", g_fail ? "FAILED" : "ALL PASSED");
    return g_fail ? 1 : 0;
}
