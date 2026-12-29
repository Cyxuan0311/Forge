#pragma once

// Ampere (sm80+) INT8 TensorCore MMA primitives, adapted from llama.cpp's
// ggml-cuda/mma.cuh. Shared by all quantized MMQ formats under mmq_llama/.
// Only the Ampere m16n8k32 path is kept (Forge targets sm80+ for MMQ).

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace forge {
namespace cuda {
namespace mmq_llama {

#define MMQ_PAD(X, N) (((X) + (N) - 1) / (N) * (N))

// Fragment of an (I x J) tile of 32-bit words held by one warp.
// Ampere: ne = I*J/32 registers per thread.
template <int I_, int J_>
struct tile {
    static constexpr int I = I_;
    static constexpr int J = J_;
    static constexpr int ne = I * J / 32;
    int x[ne] = {0};

    static __device__ __forceinline__ int get_i(const int l) {
        if constexpr (I == 16 && J == 8) {
            return ((l / 2) * 8) + (threadIdx.x / 4);
        } else if constexpr (I == 8 && J == 8) {
            return threadIdx.x / 4;
        } else {
            return -1;
        }
    }

    static __device__ __forceinline__ int get_j(const int l) {
        if constexpr (I == 16 && J == 8) {
            return ((threadIdx.x % 4) * 2) + (l % 2);
        } else if constexpr (I == 8 && J == 8) {
            return (l * 4) + (threadIdx.x % 4);
        } else {
            return -1;
        }
    }
};

__device__ __forceinline__ void load_generic(tile<8, 8>& t, const int* __restrict__ xs0,
                                             const int stride) {
#pragma unroll
    for (int l = 0; l < t.ne; ++l)
        t.x[l] = xs0[t.get_i(l) * stride + t.get_j(l)];
}

// ldmatrix.sync.aligned.m8n8.x4.b16 loads a 16x8 tile of 32-bit words (the
// Q8_0 weight A-operand of mma.m16n8k32) from shared memory.
__device__ __forceinline__ void load_ldmatrix(tile<16, 8>& t, const int* __restrict__ xs0,
                                              const int stride) {
    int* xi = (int*)t.x;
    const int* xs = xs0 + (threadIdx.x % 16) * stride + (threadIdx.x / 16) * 4;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(xi[0]), "=r"(xi[1]), "=r"(xi[2]), "=r"(xi[3])
                 : "l"(xs));
}

__device__ __forceinline__ void mma_m16n8k32(tile<16, 8>& D, const tile<16, 8>& A,
                                             const tile<8, 8>& B) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(D.x[0]), "+r"(D.x[1]), "+r"(D.x[2]), "+r"(D.x[3])
        : "r"(A.x[0]), "r"(A.x[1]), "r"(A.x[2]), "r"(A.x[3]), "r"(B.x[0]), "r"(B.x[1]));
}

// Read a 32-bit word of a Q8_0/Q8_1 qs array at 16-bit word index i32.
// 16-bit alignment is sufficient for quantized blocks.
__device__ __forceinline__ int get_int_b2(const void* x, const int& i32) {
    const uint16_t* x16 = (const uint16_t*)x;
    int x32 = x16[2 * i32 + 0] << 0;
    x32 |= x16[2 * i32 + 1] << 16;
    return x32;
}

}  // namespace mmq_llama
}  // namespace cuda
}  // namespace forge
