// Prefill A/B for the hd>64 TensorCore widening (WP3 optimization 3).
//
// Compares the frozen 6-A-7.2 vectorized FP16 prefill against the explicit wmma
// winner config (Br=64/Bc=16/4 warps) at head_dim 96/128, which is exactly the
// pair the production entry switches between when FORGE_MMA_PREFILL_HD=1.
// Uses CUDA events over back-to-back launches, interleaved best-of-N, matching
// the methodology of bench_fp16_baseline.cpp and roadmap section 9.4.
//
// NOT registered as a ctest: timing is noisy and must not gate CI. Correctness
// is gated by mma-prefill-ref / attn-fp16 instead.
//
// Usage: ./bench_mma_prefill_hd [rounds]   (default 5)
// Requires CUDA; skips gracefully without a device.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "forge/cuda_kernels.h"

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "[CUDA] %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <typename Fn>
float time_ms(Fn&& fn, int iters) {
    cudaEvent_t s, e;
    ck(cudaEventCreate(&s), "eventCreate");
    ck(cudaEventCreate(&e), "eventCreate");
    fn();
    ck(cudaDeviceSynchronize(), "sync(warmup)");
    ck(cudaEventRecord(s), "record");
    for (int i = 0; i < iters; ++i)
        fn();
    ck(cudaEventRecord(e), "record");
    ck(cudaDeviceSynchronize(), "sync");
    float ms = 0;
    ck(cudaEventElapsedTime(&ms, s, e), "elapsed");
    cudaEventDestroy(s);
    cudaEventDestroy(e);
    return ms / iters;
}

struct Buf {
    void* p = nullptr;
    explicit Buf(size_t b) { ck(cudaMalloc(&p, b), "cudaMalloc"); }
    ~Buf() { cudaFree(p); }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    __half* h() const { return static_cast<__half*>(p); }
};

struct Case {
    int q, iters;
};

void run(int hd, int nh, int nkv, const Case& c, int rounds, std::mt19937& g) {
    const size_t nq = (size_t)c.q * nh * hd, nkv_bytes = (size_t)c.q * nkv * hd;
    Buf q(nq * 2), k(nkv_bytes * 2), v(nkv_bytes * 2), o_vec(nq * 2), o_mma(nq * 2);
    std::uniform_real_distribution<float> d(-1.f, 1.f);
    auto to_u16 = [](float x) { return __half_as_ushort(__float2half(x)); };
    std::vector<uint16_t> tmp(std::max(nq, nkv_bytes));
    for (size_t i = 0; i < nq; ++i)
        tmp[i] = to_u16(d(g));
    ck(cudaMemcpy(q.p, tmp.data(), nq * 2, cudaMemcpyHostToDevice), "q H2D");
    for (size_t i = 0; i < nkv_bytes; ++i)
        tmp[i] = to_u16(d(g));
    ck(cudaMemcpy(k.p, tmp.data(), nkv_bytes * 2, cudaMemcpyHostToDevice), "k H2D");
    for (size_t i = 0; i < nkv_bytes; ++i)
        tmp[i] = to_u16(d(g));
    ck(cudaMemcpy(v.p, tmp.data(), nkv_bytes * 2, cudaMemcpyHostToDevice), "v H2D");

    auto base_fn = [&] {
        forge::cuda::launch_flash_attention_gqa_prefill_fp16_vectorized(
            q.h(), k.h(), v.h(), o_vec.h(), c.q, c.q, nh, nkv, hd, nullptr, true, 0);
    };
    auto mma_fn = [&] {
        forge::cuda::launch_flash_attention_gqa_prefill_mma_cfg(
            q.h(), k.h(), v.h(), o_mma.h(), c.q, c.q, nh, nkv, hd, true, 64, 16, 4, 0);
    };

    // Numerical sanity for this same shape (independent of timing).
    base_fn();
    mma_fn();
    ck(cudaDeviceSynchronize(), "sync(correctness)");
    std::vector<uint16_t> a(nq), b(nq);
    ck(cudaMemcpy(a.data(), o_vec.p, nq * 2, cudaMemcpyDeviceToHost), "o_vec D2H");
    ck(cudaMemcpy(b.data(), o_mma.p, nq * 2, cudaMemcpyDeviceToHost), "o_mma D2H");
    float maxdiff = 0.f;
    for (size_t i = 0; i < nq; ++i)
        maxdiff = std::max(maxdiff, std::fabs(__half2float(*reinterpret_cast<__half*>(&a[i])) -
                                              __half2float(*reinterpret_cast<__half*>(&b[i]))));

    float best_base = 1e30f, best_mma = 1e30f;
    for (int r = 0; r < rounds; ++r) {  // interleaved to share clock state
        best_base = std::min(best_base, time_ms(base_fn, c.iters));
        best_mma = std::min(best_mma, time_ms(mma_fn, c.iters));
    }
    std::printf(
        "  hd=%-3d q=%-4d : vectorized %8.4f ms | wmma %8.4f ms | %.3fx  "
        "(max|o_vec-o_mma|=%.2e)\n",
        hd, c.q, best_base, best_mma, best_base / best_mma, maxdiff);
}

}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("SKIP: no CUDA device available (bench_mma_prefill_hd)\n");
        return 0;
    }
    const int rounds = argc > 1 ? std::atoi(argv[1]) : 5;
    std::printf("=== FP16 prefill A/B: vectorized vs wmma(64,16,4), best-of-%d interleaved ===\n",
                rounds);
    std::printf("  GQA nh=8 nkv=2, q=kv, causal, no mask\n");
    const Case cases[] = {{64, 300}, {256, 100}, {1024, 30}};
    std::mt19937 g(0x51A7E);
    for (int hd : {96, 128})
        for (const auto& c : cases)
            run(hd, 8, 2, c, rounds, g);
    return 0;
}
