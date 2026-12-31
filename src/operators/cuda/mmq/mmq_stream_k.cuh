#pragma once

// llama.cpp-style stream-k mul_mat_q kernel for 2D GEMM:
//   C[M, N] = A[M, K] (quantized to Q8_1 D4) * W[N, K]^T (Q8_0)
// W is stored row-major [N, K], A is FP32 row-major [M, K], C is FP32 [M, N].
// Adapted from llama.cpp ggml-cuda/mmq.cuh (mul_mat_q_process_tile,
// ggml_cuda_mmq_write_back_mma, mul_mat_q, mul_mat_q_stream_k_fixup),
// specialized to Q8_0 weights and the Ampere mma.sync path.
//
// Directory convention (src/operators/cuda/mmq/):
//   mmq_mma.cuh          shared m16n8k32 MMA primitives (no format dependency)
//   mmq_quant_q8_1.cuh   activation quantizer (D4 / DS4 / D2S6 per ds_layout)
//   mmq_format_<fmt>.cuh per-weight-format tile loader + vec_dot
//   mmq_stream_k.cuh     format-agnostic stream-k / fixup kernel skeleton
//   launch_stream_k_<fmt>.cu  per-format host launcher + J/G dispatch
//   launch_ampere_<fmt>.cu
//                        self-contained 128x128 double-buffered Ampere MMA path,
//                        one file per quantized format
// To add a new quantized format: add mmq_format_<fmt>.cuh (load_tiles +
// vec_dot + sram_stride) and launch_stream_k_<fmt>.cu, then hook it into
// matmul_cuda.cpp.

#include "mmq_format_q8_0.cuh"
#include "mmq_quant_q8_1.cuh"

namespace forge {
namespace cuda {
namespace mmq {

template <int J, bool has_fusion = false>
__device__ __forceinline__ void write_back_mma(const float* __restrict__ sum, float* __restrict__ dst,
                                              const int stride, const int i_max, const int j_max) {
    using tile_C = tile<16, 8>;
    constexpr int rows_per_warp = mmq_rows_per_warp(J);
    constexpr int ntx = rows_per_warp / tile_C::I;
    const int i0 = (threadIdx.y / ntx) * (ntx * tile_C::I);

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx * tile_C::J) {
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
#pragma unroll
            for (int l = 0; l < (has_fusion ? tile_C::ne / 2 : tile_C::ne); ++l) {
                const int j = j0 + (threadIdx.y % ntx) * tile_C::J + tile_C::get_j(l);
                if (j > j_max)
                    continue;
                if constexpr (has_fusion) {
                    const int i = (i0 + n * tile_C::I) / 2 + tile_C::get_i(l);
                    if (i > i_max)
                        continue;
                    const int si = (j0 / tile_C::J + n) * tile_C::ne + l;
                    const float gate = sum[si + tile_C::ne / 2];
                    const float up = sum[si];
                    dst[j * stride + i] = (gate / (1.0f + expf(-gate))) * up;
                } else {
                    const int i = i0 + n * tile_C::I + tile_C::get_i(l);
                    if (i > i_max)
                        continue;
                    dst[j * stride + i] = sum[(j0 / tile_C::J + n) * tile_C::ne + l];
                }
            }
        }
    }
}

// Compute one output tile [I, J] over K range [kb0_start, kb0_stop) of 32-element
// Q8_0 blocks. If fixup is true, write the partial sum into the contiguous
// per-block fixup buffer instead of dst (to avoid races with other CTAs).
template <int J, bool fixup, bool has_fusion = false>
__device__ __forceinline__ void process_tile(const uint8_t* __restrict__ W,
                                             const uint8_t* __restrict__ W_gate,
                                             const int* __restrict__ y, float* __restrict__ dst,
                                             float* __restrict__ tmp_fixup, const int offset_x,
                                             const int offset_y, const int offset_dst,
                                             const int stride_row_x, const int stride_col_dst,
                                             const int tile_x_max_i, const int tile_y_max_j,
                                             const int kb0_start, const int kb0_stop,
                                             const int M_pad) {
    extern __shared__ int data_mul_mat_q[];
    int* tile_y = data_mul_mat_q;
    int* tile_x = tile_y + MMQ_PAD(J * MMQ_TILE_Y_K, MMQ_NWARPS * MMQ_WARP_SIZE);

    constexpr int sz = sizeof(block_q8_1_mmq) / sizeof(int);  // 36
    constexpr int blocks_per_iter = MMQ_ITER_K / 32;          // 8
    float sum[J * MMQ_I / (MMQ_NWARPS * MMQ_WARP_SIZE)] = {0.0f};

    for (int kb0 = kb0_start; kb0 < kb0_stop; kb0 += blocks_per_iter) {
        load_tiles_q8_0<J, has_fusion>(W, W_gate, offset_x + kb0 * (int)sizeof(block_q8_0),
                                       tile_x, tile_x_max_i, stride_row_x);
        {
            const int* by0 = y + offset_y + M_pad * (kb0 / 4) * sz;
#pragma unroll
            for (int l0 = 0; l0 < J * MMQ_TILE_Y_K; l0 += MMQ_NWARPS * MMQ_WARP_SIZE) {
                const int l = l0 + threadIdx.y * MMQ_WARP_SIZE + threadIdx.x;
                tile_y[l] = by0[l];
            }
        }

        __syncthreads();
        vec_dot_q8_0_q8_1_mma<J>(tile_x, tile_y, sum, 0);
        __syncthreads();

        {
            const int* by0 = y + offset_y + M_pad * ((kb0 / 4) * sz + sz);
#pragma unroll
            for (int l0 = 0; l0 < J * MMQ_TILE_Y_K; l0 += MMQ_NWARPS * MMQ_WARP_SIZE) {
                const int l = l0 + threadIdx.y * MMQ_WARP_SIZE + threadIdx.x;
                tile_y[l] = by0[l];
            }
        }

        __syncthreads();
        vec_dot_q8_0_q8_1_mma<J>(tile_x, tile_y, sum, MMQ_TILE_NE_K);
        __syncthreads();
    }

    if (fixup) {
        write_back_mma<J, has_fusion>(sum, tmp_fixup, MMQ_I, MMQ_I - 1, J - 1);
    } else {
        write_back_mma<J, has_fusion>(sum, dst, stride_col_dst, tile_x_max_i, tile_y_max_j);
    }
}

// Shared host/device stream-k CTA boundaries for a 2D problem.
__host__ __device__ __forceinline__ void stream_k_bounds(int b, int G, int total, int blocks_per_ne00,
                                                         int blocks_per_iter, int& kbc,
                                                         int& kbc_stop) {
    kbc = (int)((int64_t)b * total / G);
    kbc_stop = (int)((int64_t)(b + 1) * total / G);
    kbc -= (kbc % blocks_per_ne00) % blocks_per_iter;
    kbc_stop -= (kbc_stop % blocks_per_ne00) % blocks_per_iter;
}

template <int J, bool has_fusion = false>
__global__ void __launch_bounds__(MMQ_NWARPS * MMQ_WARP_SIZE, 1) mul_mat_q_kernel(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ W_gate,
    const int* __restrict__ y, float* __restrict__ dst, float* __restrict__ tmp_fixup,
    const int N, const int M, const int K, const int stride_row_x, const int stride_col_dst,
    const int G) {
    constexpr int sz = sizeof(block_q8_1_mmq) / sizeof(int);
    constexpr int blocks_per_iter = MMQ_ITER_K / 32;
    constexpr int I_dst = has_fusion ? MMQ_I / 2 : MMQ_I;
    const int blocks_per_ne00 = K / 32;
    const int ntx = (N + I_dst - 1) / I_dst;
    const int nty = (M + J - 1) / J;
    const int M_pad = nty * J;
    const int total = ntx * nty * blocks_per_ne00;

    int kbc, kbc_stop;
    stream_k_bounds(blockIdx.x, G, total, blocks_per_ne00, blocks_per_iter, kbc, kbc_stop);
    int kb0_start = kbc % blocks_per_ne00;
    int kb0_stop = min(blocks_per_ne00, uint32_t(kb0_start + kbc_stop - kbc));

    // Column (M/J) tiles innermost, matching llama.cpp launch_mul_mat_q's
    // block_nums_xy_tiling(ntx, nty): consecutive CTAs share the same weight
    // tile `it` and read it from L2 instead of streaming distinct weights.
    while (kbc < kbc_stop && kb0_stop == blocks_per_ne00) {
        const int tmp = kbc / blocks_per_ne00;
        const int jt = tmp % nty;
        const int it = tmp / nty;
        const int offset_x = it * I_dst * stride_row_x;
        const int offset_y = jt * J * sz;
        const int offset_dst = jt * J * stride_col_dst + it * I_dst;
        const int tile_x_max_i = N - it * I_dst - 1;
        const int tile_y_max_j = M - jt * J - 1;

        process_tile<J, false, has_fusion>(W, W_gate, y, dst + offset_dst, tmp_fixup, offset_x,
                                           offset_y, offset_dst, stride_row_x, stride_col_dst,
                                           tile_x_max_i, tile_y_max_j, kb0_start, kb0_stop, M_pad);

        kbc += blocks_per_ne00;
        kbc -= (kbc % blocks_per_ne00);
        kb0_start = 0;
        kb0_stop = min(blocks_per_ne00, uint32_t(kbc_stop - kbc));
    }

    if (kbc >= kbc_stop)
        return;

    if constexpr (!has_fusion) {
        const int tmp = kbc / blocks_per_ne00;
        const int jt = tmp % nty;
        const int it = tmp / nty;
        const int offset_x = it * I_dst * stride_row_x;
        const int offset_y = jt * J * sz;
        const int offset_dst = jt * J * stride_col_dst + it * I_dst;
        const int tile_x_max_i = N - it * I_dst - 1;
        const int tile_y_max_j = M - jt * J - 1;

        process_tile<J, true>(W, W_gate, y, dst + offset_dst,
                              tmp_fixup + blockIdx.x * (J * MMQ_I), offset_x, offset_y, offset_dst,
                              stride_row_x, stride_col_dst, tile_x_max_i, tile_y_max_j, kb0_start,
                              kb0_stop, M_pad);
    }
}

// Combine partial sums written by earlier CTAs into the output tile that the
// current CTA finished. Grid = (G, MMQ_I/32), block = (32, 4).
template <int J>
__global__ void mul_mat_q_fixup_kernel(float* __restrict__ dst,
                                       const float* __restrict__ tmp_last_tile, const int N,
                                       const int M, const int K, const int stride_col_dst,
                                       const int G) {
    constexpr int nwarps = 4;
    constexpr int blocks_per_iter = MMQ_ITER_K / 32;
    const int blocks_per_ne00 = K / 32;
    const int ntx = (N + MMQ_I - 1) / MMQ_I;
    const int nty = (M + J - 1) / J;
    const int total = ntx * nty * blocks_per_ne00;

    float sum[J / nwarps] = {0.0f};
    const int i = blockIdx.y * MMQ_WARP_SIZE + threadIdx.x;
    const int bidx0 = blockIdx.x;

    int kbc0, kbc0_stop;
    stream_k_bounds(bidx0, G, total, blocks_per_ne00, blocks_per_iter, kbc0, kbc0_stop);

    const bool did_not_have_any_data = kbc0 == kbc0_stop;
    const bool wrote_beginning_of_tile = (kbc0 % blocks_per_ne00) == 0;
    const bool did_not_write_last =
        (kbc0 / blocks_per_ne00 == kbc0_stop / blocks_per_ne00) && (kbc0_stop % blocks_per_ne00 != 0);
    if (did_not_have_any_data || wrote_beginning_of_tile || did_not_write_last)
        return;

    bool any_fixup = false;
    int bidx = bidx0 - 1;
    int kbc_stop = kbc0;
    while (true) {
        int kbc, kb_stop;
        stream_k_bounds(bidx, G, total, blocks_per_ne00, blocks_per_iter, kbc, kb_stop);
        (void)kb_stop;
        if (kbc == kbc_stop) {
            bidx--;
            kbc_stop = kbc;
            continue;
        }
        any_fixup = true;
#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps)
            sum[j0 / nwarps] += tmp_last_tile[bidx * (J * MMQ_I) + (j0 + threadIdx.y) * MMQ_I + i];

        if ((kbc % blocks_per_ne00) == 0 || (kbc / blocks_per_ne00) < (kbc0 / blocks_per_ne00))
            break;
        bidx--;
        kbc_stop = kbc;
    }
    if (!any_fixup)
        return;

    const int tile = kbc0 / blocks_per_ne00;
    const int jt = tile % nty;
    const int it = tile / nty;
    const int i_max = N - it * MMQ_I - 1;
    const int j_max = M - jt * J - 1;
    if (i > i_max)
        return;

    float* dst_tile = dst + jt * J * stride_col_dst + it * MMQ_I;
#pragma unroll
    for (int j0 = 0; j0 < J; j0 += nwarps) {
        const int j = j0 + threadIdx.y;
        if (j > j_max)
            return;
        dst_tile[j * stride_col_dst + i] += sum[j0 / nwarps];
    }
}

}  // namespace mmq
}  // namespace cuda
}  // namespace forge
