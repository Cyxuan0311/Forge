// Host launcher for the llama.cpp-style stream-k mul_mat_q Q8_0 kernel.
// Kept in its own translation unit (per-format), mirroring the mmq_llama/
// header split: mmq_mma.cuh + mmq_q8_1.cuh + mmq_q8_0.cuh + mmq_kernel.cuh.

#include "mmq_kernel.cuh"
#include "forge/cuda_kernels.h"
#include "../cuda_common.h"

#include <cstdlib>

namespace forge {
namespace cuda {
namespace mmq_llama {
namespace {

int sm_count() {
    static int nsm = [] {
        int v = 0;
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, 0);
        return v > 0 ? v : 1;
    }();
    return nsm;
}

bool ampere_ok() {
    static bool ok = [] {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0) != cudaSuccess)
            return false;
        return major >= 8;
    }();
    return ok;
}

template <int J>
size_t smem_bytes() {
    return (size_t)(MMQ_PAD(J * MMQ_TILE_Y_K, MMQ_NWARPS * MMQ_WARP_SIZE) +
                    MMQ_I * MMQ_SRAM_STRIDE) * sizeof(int);
}

template <int J>
bool set_smem_attr() {
    static bool done = false;
    if (!done) {
        if (cudaFuncSetAttribute(mul_mat_q_kernel<J>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int)smem_bytes<J>()) != cudaSuccess)
            return false;
        done = true;
    }
    return true;
}

template <int J>
void run_kernel(const uint8_t* W, const void* y, float* C, float* tmp_fixup, int N, int M, int K,
                int stride_row_x, int stride_col_dst, int G, cudaStream_t stream) {
    if (!set_smem_attr<J>())
        return;
    constexpr int blocks_per_iter = MMQ_ITER_K / 32;
    const int total = ((N + MMQ_I - 1) / MMQ_I) * ((M + J - 1) / J) * (K / 32);
    const int effective_G =
        G < 1 ? 1 : (G > total / blocks_per_iter + 1 ? total / blocks_per_iter + 1 : G);
    mul_mat_q_kernel<J><<<effective_G, dim3(MMQ_WARP_SIZE, MMQ_NWARPS), smem_bytes<J>(), stream>>>(
        W, reinterpret_cast<const int*>(y), C, tmp_fixup, N, M, K, stride_row_x, stride_col_dst,
        effective_G);
    if (effective_G > 1)
        mul_mat_q_fixup_kernel<J><<<dim3(effective_G, MMQ_I / MMQ_WARP_SIZE),
                                    dim3(MMQ_WARP_SIZE, 4), 0, stream>>>(
            C, tmp_fixup, N, M, K, stride_col_dst, effective_G);
}

CudaScratchPool& llama_q8_0_pool() {
    static thread_local CudaScratchPool pool;
    return pool;
}

template <int J>
void dispatch_j(const float* A, const uint8_t* W, float* C, int M, int K, int N, int G,
                cudaStream_t stream) {
    const int M_pad = ((M + J - 1) / J) * J;
    const int k_blocks = K / 32;
    const size_t y_bytes = (size_t)M_pad * (k_blocks / 4) * sizeof(block_q8_1_mmq);
    const size_t fixup_bytes = (size_t)G * J * MMQ_I * sizeof(float);
    uint8_t* scratch = static_cast<uint8_t*>(llama_q8_0_pool().ensure(y_bytes + fixup_bytes));
    if (!scratch)
        return;
    void* y = scratch;
    float* tmp_fixup = reinterpret_cast<float*>(scratch + y_bytes);

    launch_quantize_mmq_q8_1_d4(A, y, K, M, M_pad, stream);
    run_kernel<J>(W, y, C, tmp_fixup, N, M, K, (K / 32) * (int)sizeof(block_q8_0), N, G, stream);
}

}  // namespace

bool supported(int K) {
    return ampere_ok() && K > 0 && K % MMQ_ITER_K == 0 &&
           std::getenv("FORGE_NO_LLAMA_MMQ") == nullptr;
}

bool launch(const float* A, const void* W, float* C, int M, int K, int N, cudaStream_t stream) {
    if (!supported(K) || M <= 0 || N <= 0)
        return false;
    constexpr int blocks_per_iter = MMQ_ITER_K / 32;
    const int total = ((N + MMQ_I - 1) / MMQ_I) * ((M + 128 - 1) / 128) * (K / 32);
    const int G = sm_count() < total / blocks_per_iter + 1 ? sm_count()
                                                          : total / blocks_per_iter + 1;

    // Pick the smallest J >= M (capped at 128, multiple of 8) to minimize the
    // number of M-tiles, matching llama.cpp ggml_cuda_mmq_get_J_best.
    if (M <= 8)       dispatch_j<8>(A, (const uint8_t*)W, C, M, K, N, G, stream);
    else if (M <= 16) dispatch_j<16>(A, (const uint8_t*)W, C, M, K, N, G, stream);
    else if (M <= 32) dispatch_j<32>(A, (const uint8_t*)W, C, M, K, N, G, stream);
    else if (M <= 48) dispatch_j<48>(A, (const uint8_t*)W, C, M, K, N, G, stream);
    else if (M <= 64) dispatch_j<64>(A, (const uint8_t*)W, C, M, K, N, G, stream);
    else if (M <= 96) dispatch_j<96>(A, (const uint8_t*)W, C, M, K, N, G, stream);
    else              dispatch_j<128>(A, (const uint8_t*)W, C, M, K, N, G, stream);
    return true;
}

}  // namespace mmq_llama

bool mmq_q8_0_llama_supported(int K) { return mmq_llama::supported(K); }

bool launch_mmq_q8_0_llama(const float* A, const void* W, float* C, int M, int K, int N,
                           cudaStream_t stream) {
    return mmq_llama::launch(A, W, C, M, K, N, stream);
}

}  // namespace cuda
}  // namespace forge
