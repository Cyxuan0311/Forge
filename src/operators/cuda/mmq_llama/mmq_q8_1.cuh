#pragma once

// Activation quantization for llama.cpp-style MMQ, D4 layout (used by Q8_0
// weights). Activations FP32 [M, K] are quantized to Q8_1 with one fp32 scale
// per 32 values and transposed into [K/128, M] blocks of block_q8_1_mmq so
// that each (token, 128-K-block) is a contiguous 144-byte copy into shared
// memory. Adapted from llama.cpp ggml-cuda/quantize.cu:quantize_mmq_q8_1<D4>.

#include <cuda_runtime.h>
#include <cstdint>

namespace forge {
namespace cuda {
namespace mmq_llama {

static constexpr int QK8_1 = 32;
static constexpr int QI8_1 = 8;              // 32 int8 values per int32 word
static constexpr int QK8_1_MMQ = 4 * QK8_1;  // 128
static constexpr int MMQ_TILE_NE_K = 32;
static constexpr int MMQ_TILE_Y_K = MMQ_TILE_NE_K + MMQ_TILE_NE_K / QI8_1;  // 36

struct block_q8_1_mmq {
    union {
        float d4[4];  // one fp32 scale per 32 values
        half2 ds4[4];
    };
    int8_t qs[QK8_1_MMQ];
};
static_assert(sizeof(block_q8_1_mmq) == 144, "Unexpected block_q8_1_mmq size");

// grid = (M_padded, K_padded/512), block = 128 threads. Each thread quantizes 4
// consecutive K values; 8 consecutive threads (32 values) share one scale.
// Output y is indexed as y[(k_block * M_padded + token)] in block_q8_1_mmq units.
// Tokens in [M, M_padded) are zero-filled so the MMQ kernel can read full J-tiles
// without out-of-bounds accesses.
__global__ void quantize_mmq_q8_1_d4_kernel(const float* __restrict__ x, void* __restrict__ vy,
                                            int K, int M, int M_padded, int K_padded) {
    constexpr int block_size = 128;
    const int i0 = (blockDim.x * blockIdx.y + threadIdx.x) * 4;
    if (i0 >= K_padded)
        return;

    const int token = blockIdx.x;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    block_q8_1_mmq* y = reinterpret_cast<block_q8_1_mmq*>(vy);

    const int k_block = i0 / QK8_1_MMQ;
    const int iqs = i0 % QK8_1_MMQ;

    float4 xi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (token < M && i0 < K)
        xi = x4[(int64_t)token * (K / 4) + i0 / 4];

    float amax = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, 32));

    const float d_inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    const float d = amax > 0.0f ? 1.0f / d_inv : 0.0f;
    char4 q;
    q.x = (char)__float2int_rn(fminf(fmaxf(xi.x * d_inv, -127.0f), 127.0f));
    q.y = (char)__float2int_rn(fminf(fmaxf(xi.y * d_inv, -127.0f), 127.0f));
    q.z = (char)__float2int_rn(fminf(fmaxf(xi.z * d_inv, -127.0f), 127.0f));
    q.w = (char)__float2int_rn(fminf(fmaxf(xi.w * d_inv, -127.0f), 127.0f));

    block_q8_1_mmq& b = y[(int64_t)k_block * M_padded + token];
    if (iqs % 32 == 0)
        b.d4[iqs / 32] = d;
    reinterpret_cast<char4*>(b.qs)[iqs / 4] = q;
}

inline void launch_quantize_mmq_q8_1_d4(const float* A, void* y, int K, int M, int M_padded,
                                        cudaStream_t stream) {
    const int K_padded = ((K + QK8_1_MMQ - 1) / QK8_1_MMQ) * QK8_1_MMQ;
    const dim3 grid(M_padded, (K_padded + 511) / 512);
    quantize_mmq_q8_1_d4_kernel<<<grid, 128, 0, stream>>>(A, y, K, M, M_padded, K_padded);
}

}  // namespace mmq_llama
}  // namespace cuda
}  // namespace forge
