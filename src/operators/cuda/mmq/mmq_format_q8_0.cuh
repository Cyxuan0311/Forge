#pragma once

// Q8_0-specific weight tile loader and INT8 MMA dot product for the
// llama.cpp-style mul_mat_q kernel. Adapted from llama.cpp ggml-cuda
// mmq-load-tiles.cuh:ggml_cuda_mmq_load_tiles_q8_0 and mmq-vec-dot.cuh
// (Ampere mma.sync.m16n8k32 path). Kept separate so additional quantized
// weight formats only need their own mmq_format_<format>.cuh plus a matching
// launch_stream_k_<format>.cu (see mmq_stream_k.cuh for the architecture).

#include "mmq_mma.cuh"
#include "mmq_quant_q8_1.cuh"

namespace forge {
namespace cuda {
namespace mmq {

static constexpr int QI8_0 = 8;  // 32 int8 values per int32 word
struct block_q8_0 {
    half d;
    int8_t qs[32];
};
static_assert(sizeof(block_q8_0) == 34, "Unexpected block_q8_0 size");

static constexpr int MMQ_I = 128;
static constexpr int MMQ_NWARPS = 8;
static constexpr int MMQ_WARP_SIZE = 32;
static constexpr int MMQ_ITER_K = 256;
// sram_stride = 2*32 qs ints + 2*32/8 = 8 scale floats + 4 padding ints = 76
static constexpr int MMQ_SRAM_STRIDE = 2 * MMQ_TILE_NE_K + 2 * MMQ_TILE_NE_K / QI8_0 + 4;

static constexpr __host__ __device__ int mmq_rows_per_warp(int J) {
    return J >= 48 && J % 16 == 0 ? 32 : 16;
}

// Row pointer for weight tile row i. With has_fusion the 128 tile rows hold
// 8-row chunks of the up weight (even chunks) and gate weight (odd chunks),
// matching llama.cpp ggml_cuda_mmq_x_row<block_t, true>.
template <bool has_fusion>
__device__ __forceinline__ const uint8_t* q8_0_weight_row(const uint8_t* __restrict__ W,
                                                          const uint8_t* __restrict__ W_gate,
                                                          const int offset_x, const int i,
                                                          const int row_stride) {
    if constexpr (has_fusion) {
        constexpr int R = 8;
        const uint8_t* src = ((i / R) % 2 == 0) ? W : W_gate;
        const int row = (i / (2 * R)) * R + (i % R);
        return src + offset_x + (int64_t)row * row_stride;
    } else {
        (void)W_gate;
        return W + offset_x + (int64_t)i * row_stride;
    }
}

// Load I=128 rows x 256 K-elements of Q8_0 weights into shared memory tile_x
// in the ldmatrix-friendly layout: per row, x_qs[0..63] holds 256 int8 qs
// words (two halves of 32 ints) and x_df[0..7] holds 8 fp16->float scales.
// offset_x is the byte offset of the current (it, kb0) weight tile.
template <int J, bool has_fusion = false>
__device__ __forceinline__ void load_tiles_q8_0(const uint8_t* __restrict__ W,
                                                const uint8_t* __restrict__ W_gate,
                                                const int offset_x, int* __restrict__ x_tile,
                                                const int i_max, const int row_stride) {
    int* x_qs = (int*)x_tile;
    float* x_df = (float*)(x_tile + 2 * MMQ_TILE_NE_K);

    constexpr int threads_per_row = 32;
    constexpr int nrows = MMQ_WARP_SIZE / threads_per_row;  // 1
    const int txi = threadIdx.x % threads_per_row;
    const int kbx = txi / QI8_0;
    const int kqsx = txi % QI8_0;

#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += nrows * MMQ_NWARPS) {
        int i = i0 + (nrows == 1 ? threadIdx.y : threadIdx.y * nrows + threadIdx.x / threads_per_row);
        if constexpr (!has_fusion)
            i = min(i, i_max);
        const block_q8_0* bxi = reinterpret_cast<const block_q8_0*>(
                                    q8_0_weight_row<has_fusion>(W, W_gate, offset_x, i, row_stride)) +
                                kbx;
        x_qs[i * MMQ_SRAM_STRIDE + 0 + txi] = get_int_b2(bxi[0].qs, kqsx);
        x_qs[i * MMQ_SRAM_STRIDE + MMQ_TILE_NE_K + txi] =
            get_int_b2(bxi[MMQ_TILE_NE_K / QI8_0].qs, kqsx);
    }

    constexpr int blocks_per_tile_x_row = 2 * MMQ_TILE_NE_K / QI8_0;  // 8
    constexpr int rows_per_warp = MMQ_WARP_SIZE / blocks_per_tile_x_row;  // 4
    const int kbxd = threadIdx.x % blocks_per_tile_x_row;

#pragma unroll
    for (int i0 = 0; i0 < MMQ_I; i0 += MMQ_NWARPS * rows_per_warp) {
        int i = i0 + threadIdx.y * rows_per_warp + threadIdx.x / blocks_per_tile_x_row;
        if constexpr (!has_fusion)
            i = min(i, i_max);
        const block_q8_0* bxi = reinterpret_cast<const block_q8_0*>(
                                    q8_0_weight_row<has_fusion>(W, W_gate, offset_x, i, row_stride)) +
                                kbxd;
        x_df[i * MMQ_SRAM_STRIDE + kbxd] = __half2float(bxi->d);
    }
}

// Accumulate dot(tile_x[128, 32 ints], tile_y[J, 36 ints]) into thread-local
// sum[]. k00 is 0 or MMQ_TILE_NE_K selecting one of the two halves of tile_x.
// The y activation uses the D4 layout (one fp32 scale per 32 values).
template <int J>
__device__ __forceinline__ void vec_dot_q8_0_q8_1_mma(const int* __restrict__ x,
                                                      const int* __restrict__ y,
                                                      float* __restrict__ sum, const int k00) {
    using tile_A = tile<16, 8>;
    using tile_B = tile<8, 8>;
    using tile_C = tile<16, 8>;

    constexpr int rows_per_warp = mmq_rows_per_warp(J);
    constexpr int ntx = rows_per_warp / tile_C::I;

    y += (threadIdx.y % ntx) * (tile_C::J * MMQ_TILE_Y_K);

    const int* x_qs = (const int*)x;
    const float* x_df = (const float*)(x_qs + 2 * MMQ_TILE_NE_K);
    const int* y_qs = (const int*)y + 4;
    const float* y_df = (const float*)y;

    tile_A A[ntx][MMQ_TILE_NE_K / QI8_0];
    float dA[ntx][tile_C::ne / 2][MMQ_TILE_NE_K / QI8_0];

    const int i0 = (threadIdx.y / ntx) * rows_per_warp;

#pragma unroll
    for (int n = 0; n < ntx; ++n) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
            const int k0 = k00 + k01;
            load_ldmatrix(A[n][k01 / QI8_0], x_qs + (i0 + n * tile_A::I) * MMQ_SRAM_STRIDE + k0,
                          MMQ_SRAM_STRIDE);
        }
#pragma unroll
        for (int l = 0; l < tile_C::ne / 2; ++l) {
            const int i = i0 + n * tile_A::I + tile_C::get_i(2 * l);
#pragma unroll
            for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
                const int k0 = k00 + k01;
                dA[n][l][k01 / QI8_0] = x_df[i * MMQ_SRAM_STRIDE + k0 / QI8_0];
            }
        }
    }

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx * tile_C::J) {
#pragma unroll
        for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QI8_0) {
            tile_B B;
            float dB[tile_C::ne / 2];
            load_generic(B, y_qs + j0 * MMQ_TILE_Y_K + k01, MMQ_TILE_Y_K);
#pragma unroll
            for (int l = 0; l < tile_C::ne / 2; ++l) {
                const int j = j0 + tile_C::get_j(l);
                dB[l] = y_df[j * MMQ_TILE_Y_K + k01 / QI8_1];
            }
#pragma unroll
            for (int n = 0; n < ntx; ++n) {
                tile_C C;
                mma_m16n8k32(C, A[n][k01 / QI8_0], B);
#pragma unroll
                for (int l = 0; l < tile_C::ne; ++l) {
                    sum[(j0 / tile_C::J + n) * tile_C::ne + l] +=
                        C.x[l] * dA[n][l / 2][k01 / QI8_0] * dB[l % 2];
                }
            }
        }
    }
}

}  // namespace mmq
}  // namespace cuda
}  // namespace forge
