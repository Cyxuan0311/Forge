#include <cstdlib>  // getenv/atoi (A/B 调试开关)
#include <mutex>    // TQ1_0 2-bit attention repack cache
#include <unordered_map>

#include "../cpu/common/quant_tables_iq13.h"  // iq1s_grid, iq3xxs_grid (host)
#include "cuda_common.h"
#include "cuda_gemv.h"
#include "cuda_gemv_common.cuh"
#include "forge/cuda_kernels.h"
#include "forge/cuda_stream_route.h"  // CUDA Graph capture stream routing

// IQ-type constant tables.
// NOTE: extern __constant__ does NOT reliably link across TUs with NVCC
// separable compilation — nvcc treats the extern declaration as a per-TU
// static definition, leaving the tables all-zeros here.  Define local static
// copies for ALL I-quant GEMV kernels and upload the data from this TU.
static __constant__ uint8_t c_kmask_iq2xs[8];
// IQ2_XXS / IQ2_S grid tables are indexed by DATA (per-lane divergent): querying
// them through __constant__ serializes the 32 distinct addresses of a warp.
// Keep them in global memory instead (L1-resident, 2KB / 8KB); the decode GEMV
// kernels additionally stage the table into shared memory.
static __device__ uint64_t d_iq2xxs_grid[256];
static __device__ uint64_t d_iq2s_grid[1024];
static __constant__ uint32_t c_iq3s_grid[512];
static __device__ uint32_t d_iq3xxs_grid[256];
static __constant__ uint64_t c_iq1s_grid[2048];

// IQ1_M delta correction (matches llama.cpp IQ1M_DELTA = 0.125f).
static constexpr float FORGE_IQ1M_DELTA = 0.125f;

static const uint8_t h_kmask_iq2xs_gemv[8] = {1, 2, 4, 8, 16, 32, 64, 128};

// Host-side table data (defined in cpu/matmul.cpp)
namespace forge {
namespace ops {
extern const uint64_t iq2s_grid[1024];
extern const uint64_t iq2xxs_grid[256];
extern const int8_t kvalues_iq4nl[16];
extern const uint64_t iq2xs_grid[512];
extern const uint32_t iq3s_grid[512];
}  // namespace ops
}  // namespace forge

static bool gemv_iq_tables_uploaded = false;

static void ensure_gemv_iq_tables() {
    if (gemv_iq_tables_uploaded)
        return;
    cudaMemcpyToSymbol(c_kmask_iq2xs, h_kmask_iq2xs_gemv, sizeof(h_kmask_iq2xs_gemv));
    cudaMemcpyToSymbol(d_iq2xxs_grid, forge::ops::iq2xxs_grid, sizeof(uint64_t) * 256);
    cudaMemcpyToSymbol(d_iq2s_grid, forge::ops::iq2s_grid, sizeof(uint64_t) * 1024);
    cudaMemcpyToSymbol(c_kvalues_iq4nl, forge::ops::kvalues_iq4nl, sizeof(int8_t) * 16);
    cudaMemcpyToSymbol(c_ksigns_iq2xs, h_ksigns_iq2xs_gemv, sizeof(h_ksigns_iq2xs_gemv));
    cudaMemcpyToSymbol(c_iq2xs_grid, forge::ops::iq2xs_grid, sizeof(uint64_t) * 512);
    cudaMemcpyToSymbol(c_iq3s_grid, forge::ops::iq3s_grid, sizeof(uint32_t) * 512);
    cudaMemcpyToSymbol(d_iq3xxs_grid, forge::ops::iq3xxs_grid, sizeof(uint32_t) * 256);
    cudaMemcpyToSymbol(c_iq1s_grid, forge::ops::iq1s_grid, sizeof(uint64_t) * 2048);
    gemv_iq_tables_uploaded = true;
}

namespace forge {
namespace cuda {

namespace {
// FORGE_FFN_OLD_MAP=1 保留旧的 block-per-lane 任务映射, 用于全 dtype A/B。
inline bool ffn_old_task_map() {
    static const bool v = (std::getenv("FORGE_FFN_OLD_MAP") != nullptr);
    return v;
}
}  // namespace

// ---- FP32 GEMV (M=1, decode) ----

__global__ void gemv_transB_kernel(const float* __restrict__ x, const float* __restrict__ W,
                                   float* __restrict__ out, int K, int N) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = (blockIdx.x * blockDim.x + threadIdx.x) % 32;

    if (warp_id >= N)
        return;

    float sum = 0.0f;
    const float* row = W + warp_id * K;

    for (int k = lane; k < K; k += 32) {
        sum += x[k] * row[k];
    }

    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);

    if (lane == 0)
        out[warp_id] = sum;
}

void launch_gemv_transB(const float* x, const float* W, float* out, int K, int N,
                        cudaStream_t stream) {
    int warps_per_block = 8;
    int threads = warps_per_block * 32;
    int blocks = (N + warps_per_block - 1) / warps_per_block;
    gemv_transB_kernel<<<blocks, threads, 0, stream>>>(x, W, out, K, N);
}

__global__ void gemv_kernel(const float* x, const float* W, float* out, int K, int N) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N)
        return;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += x[k] * W[k * N + n];
    }
    out[n] = sum;
}

void launch_gemv(const float* x, const float* W, float* out, int K, int N, cudaStream_t stream) {
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    gemv_kernel<<<blocks, threads, 0, stream>>>(x, W, out, K, N);
}

// ---- Q3_K GEMV (M=1, decode) - Optimized with Q8_1 pre-quantization + dp4a ----
//
// Architecture (following llama.cpp's mmvq approach):
// 1. In the launch function: quantize FP32 x to Q8_1 format (one-time cost)
//    Q8_1 block: half2 ds + int8_t qs[32] = 36 bytes (same layout as llama.cpp)
// 2. In the GEMV kernel: each warp computes one row using vec_dot_q3_K_q8_1
//    - Q3_K low bits read as packed 2-bit via get_int_b2 (4 values at once)
//    - Q3_K high mask read as packed 2-bit via get_int_b2
//    - __vsubss4 for 4-way int8 subtraction (replaces per-element dequant)
//    - __dp4a for 4-way int8 dot product
//    - Q8_1 read as 32-bit aligned int via get_int_b4 (4 int8 at once)

// ---- Q3_K × Q8_1 dot product for one iqs position (ported from llama.cpp) ----
// Processes QR3_K=4 groups of 4 int8 values = 16 elements per call
static __device__ __forceinline__ float vec_dot_q3_K_q8_1(const void* __restrict__ vbq,
                                                          const block_q8_1_gemv* __restrict__ bq8_1,
                                                          const int& kbx, const int& iqs) {
    // Q3_K block layout: hmask[32] + qs[64] + scales[12] + d[2]
    const uint8_t* bq3_K = (const uint8_t*)vbq + kbx * 110;

    const int bq8_offset = GEMV_QR3_K * (iqs / (GEMV_QI3_K / 2));
    const int scale_offset = iqs - iqs % GEMV_QI8_1 + (iqs % GEMV_QI8_1) / (GEMV_QI8_1 / 2);

    // Read d (last 2 bytes of Q3_K block)
    uint16_t d_bits;
    memcpy(&d_bits, bq3_K + 108, 2);
    const float d = __half2float(reinterpret_cast<const __half&>(d_bits));

    // Read packed 2-bit low values from qs (offset 32 in Q3_K block)
    const int vl = get_int_b2(bq3_K + 32, iqs);

    // Read packed 2-bit high mask from hmask (offset 0), invert, shift
    const int vh = ~get_int_b2(bq3_K, iqs % (GEMV_QI3_K / 2)) >> bq8_offset;

    int u[GEMV_QR3_K];
    float d8[GEMV_QR3_K];

#pragma unroll
    for (int i = 0; i < GEMV_QR3_K; ++i) {
        u[i] = get_int_b4(bq8_1[bq8_offset + i].qs, iqs % GEMV_QI8_1);
        d8[i] = bq8_1[bq8_offset + i].ds.x;
    }

    // ---- vec_dot_q3_K_q8_1_impl_mmvq (inlined) ----
    float sumf = 0.0f;

#pragma unroll
    for (int i = 0; i < GEMV_QR3_K; ++i) {
        const int isc = scale_offset + 2 * i;

        // Unpack 6-bit scales (same as q3_k_unpack_scales but inline)
        const int isc_low = isc % (GEMV_QK_K / 32);
        const int sc_shift_low = 4 * (isc / (GEMV_QK_K / 32));
        const int sc_low = (bq3_K[96 + isc_low] >> sc_shift_low) & 0xF;

        const int isc_high = isc % (GEMV_QK_K / 64);
        const int sc_shift_high = 2 * (isc / (GEMV_QK_K / 64));
        const int sc_high = ((bq3_K[96 + GEMV_QK_K / 32 + isc_high] >> sc_shift_high) & 3) << 4;

        const int sc = (sc_low | sc_high) - 32;

        // Extract 4 × 2-bit values, replicate to 4 bytes
        const int vil = (vl >> (2 * i)) & 0x03030303;
        // Extract 4 × 1-bit mask values, shift to bit position 2, replicate
        const int vih = ((vh >> i) << 2) & 0x04040404;
        // 4-way int8 saturated subtraction: vi = vil - vih
        const int vi = __vsubss4(vil, vih);

        sumf += d8[i] * (forge_dp4a(vi, u[i], 0) * sc);
    }

    return d * sumf;
}

// Quantize FP32 x to the GEMV Q8 activation format.
// Numerics intentionally mirror the CPU quantize_row_q8_K exactly: one fp32
// scale per 256-element group, iscale = -127/max (signed max-|x| element,
// first-strictly-greater scan), single-multiply rounding via RNE, d = 1/iscale
// stored in fp32 (block_q8_1_gemv.ds.x, shared by all 8 sub-blocks of the
// group). Per-32 llama.cpp-style Q8_1 scales or fp16 scale storage would
// inject a per-layer CPU-vs-GPU drift that GDN recurrence amplifies until the
// DFlash2 drafter (CPU replay of the same weights) conditions on a diverged
// state — seen as an acceptance-rate collapse with -ngl > 0.
// All 8 sub-blocks of a group share the group scale; sub-blocks/tail elements
// beyond K stay zero (buffer is pre-zeroed), matching CPU tail semantics.
//
// Parallel layout: one 8-lane warp segment cooperates on one 256-element group
// (lane s owns the 32-element sub-block s). The earlier one-thread-per-group
// kernel serialized 256 dependent global loads on a single thread and cost
// 11-49 us per activation on the decode path (~2 ms/token for a 7B model); the
// 8-lane version loads float4s in parallel and combines per-sub-block
// (amax, max) in ascending sub-block order, so the signed-max selection stays
// bit-identical to the CPU reference (strict '>' keeps the first maximal
// element). Grid-stride over groups keeps every existing launch geometry
// valid.
__global__ void quantize_q8_1_kernel(const float* __restrict__ x, block_q8_1_gemv* __restrict__ q8,
                                     int K, int M) {
    const int groups_per_row = (K + 255) / 256;
    const int total_groups = M * groups_per_row;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int groups_per_iter = (gridDim.x * blockDim.x) >> 3;
    if (groups_per_iter <= 0)
        return;
    const int sub = tid & 7;
    const unsigned seg_mask = 0xFFu << ((threadIdx.x & 31) & 24);

    for (int gid = tid >> 3; gid < total_groups; gid += groups_per_iter) {
        const int row = gid / groups_per_row;
        const int g = gid - row * groups_per_row;
        const int base = g * 256 + sub * 32;
        const int n_el = max(0, min(32, K - base));
        const float* xp = x + (size_t)row * K + base;
        const bool aligned16 = ((reinterpret_cast<uintptr_t>(xp) & 15) == 0);

        float vals[32];
        float amax = 0.0f;
        float mx = 0.0f;
        if (n_el == 32 && aligned16) {
            const float4* p4 = reinterpret_cast<const float4*>(xp);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float4 v = p4[j];
                vals[4 * j + 0] = v.x;
                vals[4 * j + 1] = v.y;
                vals[4 * j + 2] = v.z;
                vals[4 * j + 3] = v.w;
            }
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                float ax = fabsf(vals[j]);
                if (ax > amax) {
                    amax = ax;
                    mx = vals[j];
                }
            }
        } else {
            for (int j = 0; j < n_el; ++j) {
                float v = xp[j];
                vals[j] = v;
                float ax = fabsf(v);
                if (ax > amax) {
                    amax = ax;
                    mx = v;
                }
            }
        }

        // Combine the 8 sub-blocks in ascending order; strict '>' preserves
        // the first-maximal-element tie-break of the CPU reference.
        float gamax = 0.0f;
        float gmx = 0.0f;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            float oa = __shfl_sync(seg_mask, amax, s, 8);
            float om = __shfl_sync(seg_mask, mx, s, 8);
            if (oa > gamax) {
                gamax = oa;
                gmx = om;
            }
        }

        block_q8_1_gemv& blk = q8[gid * 8 + sub];
        if (n_el == 0 || gamax == 0.0f) {
            // CPU semantics: d = 0, qs = 0. Phase 11-B3: write the zeros here
            // instead of relying on the caller cudaMemsetAsync-ing the whole
            // scratch buffer before every GEMV (112 extra launches per decode
            // token). Only taken for an all-zero 256-element group or tail
            // sub-blocks beyond K, so the hot path is untouched.
            blk.ds = make_float2(0.0f, 0.0f);
#pragma unroll
            for (int j = 0; j < 8; ++j)
                reinterpret_cast<int*>(blk.qs)[j] = 0;
            continue;
        }

        const float iscale = -127.0f / gmx;
        const float d = 1.0f / iscale;
        // IQ1_S 的 vec_dot 需要 llama.cpp block_q8_1.ds.y 语义:
        // s = 本 32 元素子块的 x 求和 (delta 校正项 d * ds.y * delta 用它重建
        // 1-bit 网格的均值偏移)。其余所有 kernel 只读 ds.x, 这里回填 ds.y 是
        // 纯增量改动, 不影响既有数值路径。
        float xsum = 0.0f;
        if (n_el == 32) {
            int* qw = reinterpret_cast<int*>(blk.qs);
#pragma unroll
            for (int j = 0; j < 32; j += 4) {
                float v0 = fminf(fmaxf(iscale * vals[j + 0], -127.0f), 127.0f);
                float v1 = fminf(fmaxf(iscale * vals[j + 1], -127.0f), 127.0f);
                float v2 = fminf(fmaxf(iscale * vals[j + 2], -127.0f), 127.0f);
                float v3 = fminf(fmaxf(iscale * vals[j + 3], -127.0f), 127.0f);
                int b0 = __float2int_rn(v0) & 0xff;
                int b1 = __float2int_rn(v1) & 0xff;
                int b2 = __float2int_rn(v2) & 0xff;
                int b3 = __float2int_rn(v3) & 0xff;
                qw[j >> 2] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                xsum += vals[j + 0];
                xsum += vals[j + 1];
                xsum += vals[j + 2];
                xsum += vals[j + 3];
            }
        } else {
            for (int j = 0; j < 32; ++j) {
                if (j < n_el) {
                    float v = fminf(fmaxf(iscale * vals[j], -127.0f), 127.0f);
                    blk.qs[j] = static_cast<int8_t>(__float2int_rn(v));
                    xsum += vals[j];
                } else {
                    blk.qs[j] = 0;
                }
            }
        }
        blk.ds = make_float2(d, xsum);
    }
}

// ---- Fused RMSNorm + Q8_1 quantization (decode GEMV input) ----
// One block computes the weighted RMSNorm of a single row and immediately
// writes both the normed FP32 row and its Q8_1 quantization into the GEMV
// scratch slot. The reduction order matches rms_norm_kernel exactly and the
// per-group amax / quantization matches quantize_q8_1_kernel exactly, so the
// output is bit-identical to running the two kernels back to back while
// saving one launch and one full read of the normed row.
__global__ void rms_norm_quantize_q8_1_kernel(const float* __restrict__ x,
                                              const float* __restrict__ weight,
                                              float* __restrict__ out,
                                              block_q8_1_gemv* __restrict__ q8, int cols,
                                              float eps) {
    // The raw input is staged in shared memory with one float of padding per
    // 32-element sub-block (physical = logical + (logical >> 5)): phase 2 then
    // reads it bank-conflict-free and never re-reads x from global memory.
    extern __shared__ float s_xp[];
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float v = x[i];
        s_xp[i + (i >> 5)] = v;
        sum_sq += v * v;
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_down_sync(0xFFFFFFFF, sum_sq, offset);
    }

    __shared__ float s_sums[32];
    int warp_id = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    if (lane == 0) {
        s_sums[warp_id] = sum_sq;
    }
    __syncthreads();

    float final_sum = (threadIdx.x < blockDim.x / 32) ? s_sums[threadIdx.x] : 0.0f;
    for (int offset = 16; offset > 0; offset >>= 1) {
        final_sum += __shfl_down_sync(0xFFFFFFFF, final_sum, offset);
    }

    __shared__ float s_rms;
    if (threadIdx.x == 0) {
        s_rms = rsqrtf(final_sum / cols + eps);
    }
    __syncthreads();
    const float rms = s_rms;

    const int groups = (cols + 255) / 256;
    const int tid = threadIdx.x;
    const int sub = tid & 7;
    const unsigned seg_mask = 0xFFu << ((threadIdx.x & 31) & 24);
    const int stride_groups = blockDim.x >> 3;

    for (int g = tid >> 3; g < groups; g += stride_groups) {
        const int base = g * 256 + sub * 32;
        const int n_el = max(0, min(32, cols - base));
        const float* wp = weight + base;
        float* out_p = out + base;
        const float* sx = &s_xp[base + (base >> 5)];
        float vals[32];
        float amax = 0.0f;
        float mx = 0.0f;
        const bool aligned16 = ((reinterpret_cast<uintptr_t>(wp) & 15) == 0) &&
                               ((reinterpret_cast<uintptr_t>(out_p) & 15) == 0);
        if (n_el == 32 && aligned16) {
            const float4* w4 = reinterpret_cast<const float4*>(wp);
            float4* o4 = reinterpret_cast<float4*>(out_p);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float4 wv = w4[j];
                float4 ov;
                ov.x = sx[4 * j + 0] * rms * wv.x;
                ov.y = sx[4 * j + 1] * rms * wv.y;
                ov.z = sx[4 * j + 2] * rms * wv.z;
                ov.w = sx[4 * j + 3] * rms * wv.w;
                vals[4 * j + 0] = ov.x;
                vals[4 * j + 1] = ov.y;
                vals[4 * j + 2] = ov.z;
                vals[4 * j + 3] = ov.w;
                o4[j] = ov;
            }
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                float ax = fabsf(vals[j]);
                if (ax > amax) {
                    amax = ax;
                    mx = vals[j];
                }
            }
        } else {
            for (int j = 0; j < n_el; ++j) {
                float v = sx[j] * rms * wp[j];
                vals[j] = v;
                out_p[j] = v;
                float ax = fabsf(v);
                if (ax > amax) {
                    amax = ax;
                    mx = v;
                }
            }
        }

        float gamax = 0.0f;
        float gmx = 0.0f;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            float oa = __shfl_sync(seg_mask, amax, s, 8);
            float om = __shfl_sync(seg_mask, mx, s, 8);
            if (oa > gamax) {
                gamax = oa;
                gmx = om;
            }
        }

        block_q8_1_gemv& blk = q8[g * 8 + sub];
        if (n_el == 0 || gamax == 0.0f) {
            blk.ds = make_float2(0.0f, 0.0f);
#pragma unroll
            for (int j = 0; j < 8; ++j)
                reinterpret_cast<int*>(blk.qs)[j] = 0;
            continue;
        }

        const float iscale = -127.0f / gmx;
        const float d = 1.0f / iscale;
        float xsum = 0.0f;
        if (n_el == 32) {
            int* qw = reinterpret_cast<int*>(blk.qs);
#pragma unroll
            for (int j = 0; j < 32; j += 4) {
                float v0 = fminf(fmaxf(iscale * vals[j + 0], -127.0f), 127.0f);
                float v1 = fminf(fmaxf(iscale * vals[j + 1], -127.0f), 127.0f);
                float v2 = fminf(fmaxf(iscale * vals[j + 2], -127.0f), 127.0f);
                float v3 = fminf(fmaxf(iscale * vals[j + 3], -127.0f), 127.0f);
                int b0 = __float2int_rn(v0) & 0xff;
                int b1 = __float2int_rn(v1) & 0xff;
                int b2 = __float2int_rn(v2) & 0xff;
                int b3 = __float2int_rn(v3) & 0xff;
                qw[j >> 2] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                xsum += vals[j + 0];
                xsum += vals[j + 1];
                xsum += vals[j + 2];
                xsum += vals[j + 3];
            }
        } else {
            for (int j = 0; j < 32; ++j) {
                if (j < n_el) {
                    float v = fminf(fmaxf(iscale * vals[j], -127.0f), 127.0f);
                    blk.qs[j] = static_cast<int8_t>(__float2int_rn(v));
                    xsum += vals[j];
                } else {
                    blk.qs[j] = 0;
                }
            }
        }
        blk.ds = make_float2(d, xsum);
    }
}

// ---- Two-component int8 activation (opt-in attention 2-bit path) ----
// One Q8_1 plane keeps only ~8 bits of the activation (relative error ~1e-2),
// which visibly degraded greedy output on Maple. Splitting x into
// s_hi*q_hi + s_lo*q_lo (the second plane captures the first plane's rounding
// residual) brings the per-element reconstruction error down to
// ~max|x|/(127*508) (~1.5e-5) while keeping the dot on the dp4a fast path.
// Both planes use one scale per 32 values and the same signed-max convention
// as quantize_q8_1_kernel.
__global__ void quantize_q8_1_i8x2_kernel(const float* __restrict__ x,
                                          block_q8_1_gemv* __restrict__ hi,
                                          block_q8_1_gemv* __restrict__ lo, int K, int M) {
    const int subs = (K + 31) / 32;
    const int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= M * subs)
        return;
    const int row = bi / subs;
    const int s = bi - row * subs;
    const int base = s * 32;
    const int n_el = min(32, K - base);
    const float* xr = x + (size_t)row * K + base;

    float amax = 0.0f, mx = 0.0f;
    for (int j = 0; j < n_el; ++j) {
        const float ax = fabsf(xr[j]);
        if (ax > amax) {
            amax = ax;
            mx = xr[j];
        }
    }
    block_q8_1_gemv& hb = hi[bi];
    block_q8_1_gemv& lb = lo[bi];
    if (amax == 0.0f) {
        hb.ds = make_float2(0.0f, 0.0f);
        lb.ds = make_float2(0.0f, 0.0f);
        for (int j = 0; j < 32; ++j) {
            hb.qs[j] = 0;
            lb.qs[j] = 0;
        }
        return;
    }

    const float isc = -127.0f / mx;
    const float dh = 1.0f / isc;
    float rmax = 0.0f, rmx = 0.0f;
    for (int j = 0; j < 32; ++j) {
        if (j < n_el) {
            const int q = __float2int_rn(fminf(fmaxf(isc * xr[j], -127.0f), 127.0f));
            hb.qs[j] = static_cast<int8_t>(q);
            const float r = xr[j] - dh * static_cast<float>(q);
            const float ar = fabsf(r);
            if (ar > rmax) {
                rmax = ar;
                rmx = r;
            }
        } else {
            hb.qs[j] = 0;
        }
    }
    hb.ds = make_float2(dh, 0.0f);
    if (rmax == 0.0f) {
        lb.ds = make_float2(0.0f, 0.0f);
        for (int j = 0; j < 32; ++j)
            lb.qs[j] = 0;
        return;
    }
    const float isl = -127.0f / rmx;
    const float dl = 1.0f / isl;
    for (int j = 0; j < 32; ++j) {
        if (j < n_el) {
            const int q = __float2int_rn(fminf(fmaxf(isc * xr[j], -127.0f), 127.0f));
            const float r = xr[j] - dh * static_cast<float>(q);
            lb.qs[j] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(isl * r, -127.0f), 127.0f)));
        } else {
            lb.qs[j] = 0;
        }
    }
    lb.ds = make_float2(dl, 0.0f);
}

// ============================================================================
// Phase 11-B4: shared-x quantization slot
// ============================================================================
// q/k/v projections all read the SAME normalized hidden state, but each GEMV
// launcher quantizes it into its own scratch buffer, so one decode step runs
// 3 quantize launches per layer (84 per token on a 28-layer model) for
// identical input. The slot lets a caller quantize once and let the next N
// gemv calls reuse it.
//
// Safety: the slot is consumed by a use counter and invalidated by ANY
// mismatched gemv (different source pointer / K / M) or once the count runs
// out, so a later unrelated matmul can never pick up a stale buffer even when
// the memory planner hands two different tensors the same address.
namespace {

struct SharedXSlot {
    const float* src = nullptr;
    int K = 0;
    int M = 0;
    int uses_left = 0;
    block_q8_1_gemv* q8 = nullptr;
};

SharedXSlot g_shared_x;

// Two-plane int8 activation slot for the opt-in attention 2-bit path. Draws
// from the same scratch block as g_shared_x, so preparing either one
// invalidates the other.
struct I8X2Slot {
    const float* src = nullptr;
    int K = 0;
    int M = 0;
    int uses_left = 0;
    block_q8_1_gemv* hi = nullptr;
    block_q8_1_gemv* lo = nullptr;
};
I8X2Slot g_shared_x_i8x2;

}  // namespace

void gemv_prepare_shared_x(const float* x, int K, int M, int uses, cudaStream_t stream) {
    const int groups_per_row = (K + 255) / 256;
    const size_t q8_bytes = static_cast<size_t>(M) * groups_per_row * 8 * sizeof(block_q8_1_gemv);
    auto* buf = static_cast<block_q8_1_gemv*>(scratch_pool().ensure(q8_bytes));
    if (M == 1) {
        // One warp per 4 groups spreads small decode activations over more SMs.
        const int q8_blocks = (groups_per_row + 3) / 4;
        quantize_q8_1_kernel<<<q8_blocks, 32, 0, stream>>>(x, buf, K, 1);
    } else {
        const int q8_threads = 256;
        const int total_groups = M * groups_per_row;
        const int q8_blocks = (total_groups + q8_threads - 1) / q8_threads;
        quantize_q8_1_kernel<<<q8_blocks, q8_threads, 0, stream>>>(x, buf, K, M);
    }
    g_shared_x.src = x;
    g_shared_x.K = K;
    g_shared_x.M = M;
    g_shared_x.uses_left = uses;
    g_shared_x.q8 = buf;
    g_shared_x_i8x2.uses_left = 0;  // scratch buffer was rewritten
    g_shared_x_i8x2.src = nullptr;
}

// Returns the quantized x for this launcher: either the shared slot (consuming
// one use) or a freshly quantized scratch buffer. Any mismatch invalidates the
// slot, which is what keeps an unrelated matmul from reusing a stale buffer.
block_q8_1_gemv* gemv_take_x_q8(const float* x, int K, int M, cudaStream_t stream) {
    if (g_shared_x.uses_left > 0 && g_shared_x.src == x && g_shared_x.K == K && g_shared_x.M == M) {
        --g_shared_x.uses_left;
        if (g_shared_x.uses_left == 0)
            g_shared_x.src = nullptr;
        return g_shared_x.q8;
    }
    g_shared_x.uses_left = 0;
    g_shared_x.src = nullptr;
    g_shared_x_i8x2.uses_left = 0;
    g_shared_x_i8x2.src = nullptr;

    const int num_q8_blocks = (K + 31) / 32;
    const int nb = (K + 255) / 256;
    const size_t q8_bytes = static_cast<size_t>(M) * nb * 8 * sizeof(block_q8_1_gemv);
    void* q8_buf = scratch_pool().ensure(q8_bytes);
    auto* x_q8 = static_cast<block_q8_1_gemv*>(q8_buf);
    if (M == 1) {
        const int groups = (K + 255) / 256;
        const int q8_blocks = (groups + 3) / 4;
        quantize_q8_1_kernel<<<q8_blocks, 32, 0, stream>>>(x, x_q8, K, 1);
    } else {
        const int q8_threads = 256;
        const int q8_blocks = (num_q8_blocks + q8_threads - 1) / q8_threads;
        quantize_q8_1_kernel<<<q8_blocks, q8_threads, 0, stream>>>(x, x_q8, K, M);
    }
    return x_q8;
}


// Multi-block pipeline for large hidden sizes (K > 4096), where the single-block
// fused kernel above is DRAM-bandwidth bound on one SM. The reduction phase
// keeps the exact 1024-thread ordering of rms_norm_kernel (32 warps spread over
// 8 blocks), the combine phase reproduces the cross-warp shuffle tree, and the
// normalize+quantize phase fans out over one warp per 4 groups across many SMs.
// Result is bit-identical to launch_rms_norm + quantize, measured 10.3 -> 6.2 us
// at K=18944 (including the extra graph node).
__global__ void rms_norm_reduce_warp_sums_kernel(const float* __restrict__ x,
                                                 float* __restrict__ warp_sums, int cols) {
    const int gt = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = gridDim.x * blockDim.x;
    float sum_sq = 0.0f;
    for (int i = gt; i < cols; i += total)
        sum_sq += x[i] * x[i];
    for (int offset = 16; offset > 0; offset >>= 1)
        sum_sq += __shfl_down_sync(0xFFFFFFFF, sum_sq, offset);
    const int gwarp = gt >> 5;
    if ((threadIdx.x & 31) == 0)
        warp_sums[gwarp] = sum_sq;
}

__global__ void rms_norm_combine_rstd_kernel(const float* __restrict__ warp_sums,
                                             float* __restrict__ rstd_out, int cols, float eps) {
    float final_sum = (threadIdx.x < 32) ? warp_sums[threadIdx.x] : 0.0f;
    for (int offset = 16; offset > 0; offset >>= 1)
        final_sum += __shfl_down_sync(0xFFFFFFFF, final_sum, offset);
    if (threadIdx.x == 0)
        *rstd_out = rsqrtf(final_sum / cols + eps);
}

__global__ void rms_norm_norm_quantize_kernel(const float* __restrict__ x,
                                              const float* __restrict__ weight,
                                              const float* __restrict__ rstd_p,
                                              float* __restrict__ out,
                                              block_q8_1_gemv* __restrict__ q8, int cols) {
    const float rms = *rstd_p;
    const int groups = (cols + 255) / 256;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int sub = tid & 7;
    const unsigned seg_mask = 0xFFu << ((threadIdx.x & 31) & 24);
    const int stride_groups = (gridDim.x * blockDim.x) >> 3;
    for (int g = tid >> 3; g < groups; g += stride_groups) {
        const int base = g * 256 + sub * 32;
        const int n_el = max(0, min(32, cols - base));
        const float* xp = x + base;
        const float* wp = weight + base;
        float* out_p = out + base;
        float vals[32];
        float amax = 0.0f;
        float mx = 0.0f;
        const bool aligned16 = ((reinterpret_cast<uintptr_t>(xp) & 15) == 0) &&
                               ((reinterpret_cast<uintptr_t>(wp) & 15) == 0) &&
                               ((reinterpret_cast<uintptr_t>(out_p) & 15) == 0);
        if (n_el == 32 && aligned16) {
            const float4* x4 = reinterpret_cast<const float4*>(xp);
            const float4* w4 = reinterpret_cast<const float4*>(wp);
            float4* o4 = reinterpret_cast<float4*>(out_p);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float4 xv = x4[j];
                float4 wv = w4[j];
                float4 ov;
                ov.x = xv.x * rms * wv.x;
                ov.y = xv.y * rms * wv.y;
                ov.z = xv.z * rms * wv.z;
                ov.w = xv.w * rms * wv.w;
                vals[4 * j + 0] = ov.x;
                vals[4 * j + 1] = ov.y;
                vals[4 * j + 2] = ov.z;
                vals[4 * j + 3] = ov.w;
                o4[j] = ov;
            }
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                float ax = fabsf(vals[j]);
                if (ax > amax) {
                    amax = ax;
                    mx = vals[j];
                }
            }
        } else {
            for (int j = 0; j < n_el; ++j) {
                float v = xp[j] * rms * wp[j];
                vals[j] = v;
                out_p[j] = v;
                float ax = fabsf(v);
                if (ax > amax) {
                    amax = ax;
                    mx = v;
                }
            }
        }

        float gamax = 0.0f;
        float gmx = 0.0f;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            float oa = __shfl_sync(seg_mask, amax, s, 8);
            float om = __shfl_sync(seg_mask, mx, s, 8);
            if (oa > gamax) {
                gamax = oa;
                gmx = om;
            }
        }

        block_q8_1_gemv& blk = q8[g * 8 + sub];
        if (n_el == 0 || gamax == 0.0f) {
            blk.ds = make_float2(0.0f, 0.0f);
#pragma unroll
            for (int j = 0; j < 8; ++j)
                reinterpret_cast<int*>(blk.qs)[j] = 0;
            continue;
        }

        const float iscale = -127.0f / gmx;
        const float d = 1.0f / iscale;
        float xsum = 0.0f;
        if (n_el == 32) {
            int* qw = reinterpret_cast<int*>(blk.qs);
#pragma unroll
            for (int j = 0; j < 32; j += 4) {
                float v0 = fminf(fmaxf(iscale * vals[j + 0], -127.0f), 127.0f);
                float v1 = fminf(fmaxf(iscale * vals[j + 1], -127.0f), 127.0f);
                float v2 = fminf(fmaxf(iscale * vals[j + 2], -127.0f), 127.0f);
                float v3 = fminf(fmaxf(iscale * vals[j + 3], -127.0f), 127.0f);
                int b0 = __float2int_rn(v0) & 0xff;
                int b1 = __float2int_rn(v1) & 0xff;
                int b2 = __float2int_rn(v2) & 0xff;
                int b3 = __float2int_rn(v3) & 0xff;
                qw[j >> 2] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                xsum += vals[j + 0];
                xsum += vals[j + 1];
                xsum += vals[j + 2];
                xsum += vals[j + 3];
            }
        } else {
            for (int j = 0; j < 32; ++j) {
                if (j < n_el) {
                    float v = fminf(fmaxf(iscale * vals[j], -127.0f), 127.0f);
                    blk.qs[j] = static_cast<int8_t>(__float2int_rn(v));
                    xsum += vals[j];
                } else {
                    blk.qs[j] = 0;
                }
            }
        }
        blk.ds = make_float2(d, xsum);
    }
}

float* get_norm_split_scratch(cudaStream_t stream) {
    static float* bufs[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16)
        return nullptr;
    if (bufs[dev] != nullptr)
        return bufs[dev];
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone)
        return nullptr;
    float* p = nullptr;
    if (cudaMalloc(&p, 64 * sizeof(float)) != cudaSuccess)
        return nullptr;
    bufs[dev] = p;
    return p;
}

bool launch_rms_norm_quantize_q8_1(const float* x, const float* weight, float* out, int cols,
                                   float eps, int uses, cudaStream_t stream) {
    if (uses <= 0 || !x || !weight || !out || cols <= 0 || (cols & 255) != 0)
        return false;
    if (std::getenv("FORGE_NO_NORM_Q8_FUSED"))
        return false;
    stream = ::forge::cuda::route(stream);
    const int groups = cols / 256;
    const size_t q8_bytes = static_cast<size_t>(groups) * 8 * sizeof(block_q8_1_gemv);
    auto* buf = static_cast<block_q8_1_gemv*>(scratch_pool().ensure(q8_bytes));
    if (cols <= 4096) {
        // Small hidden: one fused block (also avoids a third launch).
        const int threads = cols < 1024 ? cols : 1024;
        const size_t shared_bytes = static_cast<size_t>(cols + (cols >> 5)) * sizeof(float);
        rms_norm_quantize_q8_1_kernel<<<1, threads, shared_bytes, stream>>>(x, weight, out, buf,
                                                                            cols, eps);
    } else {
        // Large hidden: multi-block reduce -> combine -> normalize+quantize.
        float* scratch = get_norm_split_scratch(stream);
        if (scratch == nullptr)
            return false;
        const int blocks = (groups + 3) / 4;
        rms_norm_reduce_warp_sums_kernel<<<8, 128, 0, stream>>>(x, scratch, cols);
        rms_norm_combine_rstd_kernel<<<1, 32, 0, stream>>>(scratch, scratch + 32, cols, eps);
        rms_norm_norm_quantize_kernel<<<blocks, 32, 0, stream>>>(x, weight, scratch + 32, out,
                                                                 buf, cols);
    }
    g_shared_x.src = out;
    g_shared_x.K = cols;
    g_shared_x.M = 1;
    g_shared_x.uses_left = uses;
    g_shared_x.q8 = buf;
    g_shared_x_i8x2.uses_left = 0;
    g_shared_x_i8x2.src = nullptr;
    return true;
}

void gemv_prepare_shared_x_i8x2(const float* x, int K, int M, int uses, cudaStream_t stream) {
    const int subs = (K + 31) / 32;
    const size_t nblk = static_cast<size_t>(M) * subs;
    auto* base =
        static_cast<block_q8_1_gemv*>(scratch_pool().ensure(2 * nblk * sizeof(block_q8_1_gemv)));
    auto* hi = base;
    auto* lo = base + nblk;
    const int q8_threads = 256;
    const int blocks = (static_cast<int>(nblk) + q8_threads - 1) / q8_threads;
    quantize_q8_1_i8x2_kernel<<<blocks, q8_threads, 0, stream>>>(x, hi, lo, K, M);
    g_shared_x.uses_left = 0;  // scratch buffer was rewritten
    g_shared_x.src = nullptr;
    g_shared_x_i8x2.src = x;
    g_shared_x_i8x2.K = K;
    g_shared_x_i8x2.M = M;
    g_shared_x_i8x2.uses_left = uses;
    g_shared_x_i8x2.hi = hi;
    g_shared_x_i8x2.lo = lo;
}

// Returns the two activation planes for this launcher: the shared slot (when it
// matches and still has uses left) or a fresh quantization of x.
static void take_x_i8x2(const float* x, int K, int M, cudaStream_t stream,
                        const block_q8_1_gemv** hi, const block_q8_1_gemv** lo) {
    if (g_shared_x_i8x2.uses_left > 0 && g_shared_x_i8x2.src == x && g_shared_x_i8x2.K == K &&
        g_shared_x_i8x2.M == M) {
        --g_shared_x_i8x2.uses_left;
        if (g_shared_x_i8x2.uses_left == 0)
            g_shared_x_i8x2.src = nullptr;
    } else {
        g_shared_x_i8x2.uses_left = 0;
        g_shared_x_i8x2.src = nullptr;
        gemv_prepare_shared_x_i8x2(x, K, M, 0, stream);
    }
    *hi = g_shared_x_i8x2.hi;
    *lo = g_shared_x_i8x2.lo;
}

// Q3_K × Q8_1 GEMV kernel: one warp per output row
// Each thread processes a subset of Q3_K blocks using vec_dot_q3_K_q8_1
__global__ void gemv_q3_k_q8_1_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                      const uint8_t* __restrict__ q_weight, float* __restrict__ out,
                                      int K, int N) {
    constexpr int Q3K_BE = 256;  // Q3_K block elements
    constexpr int Q3K_BS = 110;  // Q3_K block bytes
    int num_blocks_row = (K + Q3K_BE - 1) / Q3K_BE;

    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;

    if (warp_id >= N)
        return;

    const uint8_t* row_ptr = q_weight + (size_t)warp_id * num_blocks_row * Q3K_BS;

    // Q8_1 blocks: each Q3_K block (256 elems) maps to QR3_K * QI3_K / QI8_1 = 8 Q8_1 blocks
    // Total Q8_1 blocks for K elements: K / 32
    const int q8_stride_per_q3k = GEMV_QR3_K * GEMV_QI3_K / GEMV_QI8_1;  // = 8

    float sum = 0.0f;
    // Distribute (block, iqs) dot tasks across all 32 lanes. The legacy
    // block-per-lane mapping left most lanes idle for small K (K=2048 → 8
    // blocks → 24/32 lanes idle), making decode GEMV issue-bound.
    const int tasks_per_block = GEMV_QI3_K;  // iqs step is 1
    const int total_tasks = num_blocks_row * tasks_per_block;
    for (int t = lane; t < total_tasks; t += 32) {
        int bi = t / tasks_per_block;
        int iqs = t % tasks_per_block;
        const block_q8_1_gemv* row_q8 = x_q8 + (size_t)bi * q8_stride_per_q3k;
        sum += vec_dot_q3_K_q8_1(row_ptr, row_q8, bi, iqs);
    }

    // Warp reduce
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);

    if (lane == 0)
        out[warp_id] = sum;
}

// ---- Q3_K prepared-layout GEMV (decode, M=1) ----
// The canonical 110-byte Q3_K block packs 16 six-bit scales into 12 bytes, so
// every 16-element dot re-reads those bytes and re-does the nibble/extra-bit
// unpack (~40 instructions per warp iteration). Profiling shows that makes the
// Q3_K GEMV ~2x slower per byte than Q4_K/Q5_K/Q6_K (92 vs ~172 GB/s on the
// same shape). Repacking each block to 114 bytes with the 16 scales pre-decoded
// to int8 removes the unpack from the hot loop while keeping the weight values
// bit-identical (same int8 scales, same 2-bit quants, same hmask, same fp16 d).
// Layout: scales[16] | qs[64] | hmask[32] | d(2) -- every 2-byte access stays
// 2-byte aligned because 114 is even. Only the decode GEMV uses this copy; the
// canonical tensor is untouched for prefill/MMQ.
namespace {

constexpr int kQ3kGemvBS = 114;

__global__ void q3k_gemv_repack_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
                                       int64_t nblocks) {
    const int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= nblocks)
        return;
    const uint8_t* in = src + b * 110;
    uint8_t* out = dst + b * kQ3kGemvBS;
#pragma unroll
    for (int isc = 0; isc < 16; ++isc) {
        const int lo = (in[96 + (isc & 7)] >> (4 * (isc >> 3))) & 0xF;
        const int hi = ((in[104 + (isc & 3)] >> (2 * (isc >> 2))) & 3) << 4;
        out[isc] = static_cast<uint8_t>(static_cast<int8_t>((lo | hi) - 32));
    }
    for (int i = 0; i < 64; i += 2) {
        uint16_t t;
        memcpy(&t, in + 32 + i, 2);
        memcpy(out + 16 + i, &t, 2);
    }
    for (int i = 0; i < 32; i += 2) {
        uint16_t t;
        memcpy(&t, in + i, 2);
        memcpy(out + 80 + i, &t, 2);
    }
    uint16_t d;
    memcpy(&d, in + 108, 2);
    memcpy(out + 112, &d, 2);
}

std::mutex g_q3k_prep_mu;
std::unordered_map<const void*, void*> g_q3k_preps;
size_t g_q3k_prep_bytes = 0;
constexpr size_t kQ3kPrepCapBytes = size_t(768) << 20;

// Returns the prepared copy for `weight` (2048/8192-column Q3_K tensors used by
// the decode GEMV), building it on first use. Never allocates during graph
// capture: the first eager decode step populates the cache, later replays hit.
const void* q3k_gemv_prepared(const void* weight, size_t nblocks, cudaStream_t stream) {
    static const bool enabled = (std::getenv("FORGE_NO_Q3K_PREP") == nullptr);
    if (!enabled || !weight || nblocks == 0)
        return nullptr;
    std::lock_guard<std::mutex> lock(g_q3k_prep_mu);
    auto it = g_q3k_preps.find(weight);
    if (it != g_q3k_preps.end())
        return it->second;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    const size_t bytes = nblocks * kQ3kGemvBS;
    if (g_q3k_prep_bytes + bytes > kQ3kPrepCapBytes)
        return nullptr;
    void* buf = nullptr;
    if (cudaMalloc(&buf, bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    const int threads = 128;
    const int64_t nb = static_cast<int64_t>(nblocks);
    const unsigned grid = static_cast<unsigned>((nb + threads - 1) / threads);
    q3k_gemv_repack_kernel<<<grid, threads, 0, stream>>>(static_cast<const uint8_t*>(weight),
                                                         static_cast<uint8_t*>(buf), nb);
    if (cudaGetLastError() != cudaSuccess) {
        cudaFree(buf);
        (void)cudaGetLastError();
        return nullptr;
    }
    g_q3k_preps.emplace(weight, buf);
    g_q3k_prep_bytes += bytes;
    return buf;
}

__device__ __forceinline__ float vec_dot_q3k_prep(const uint8_t* __restrict__ b,
                                                  const block_q8_1_gemv* __restrict__ bq8_1,
                                                  const int& iqs) {
    const int bq8_offset = GEMV_QR3_K * (iqs / (GEMV_QI3_K / 2));
    const int scale_offset = iqs - iqs % GEMV_QI8_1 + (iqs % GEMV_QI8_1) / (GEMV_QI8_1 / 2);

    uint16_t d_bits;
    memcpy(&d_bits, b + 112, 2);
    const float d = __half2float(reinterpret_cast<const __half&>(d_bits));

    const int vl = get_int_b2(b + 16, iqs);
    const int vh = ~get_int_b2(b + 80, iqs % (GEMV_QI3_K / 2)) >> bq8_offset;

    int u[GEMV_QR3_K];
    float d8[GEMV_QR3_K];
#pragma unroll
    for (int i = 0; i < GEMV_QR3_K; ++i) {
        u[i] = get_int_b4(bq8_1[bq8_offset + i].qs, iqs % GEMV_QI8_1);
        d8[i] = bq8_1[bq8_offset + i].ds.x;
    }

    const int8_t* scales = reinterpret_cast<const int8_t*>(b);
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < GEMV_QR3_K; ++i) {
        const int sc = static_cast<int>(scales[scale_offset + 2 * i]);
        const int vil = (vl >> (2 * i)) & 0x03030303;
        const int vih = ((vh >> i) << 2) & 0x04040404;
        const int vi = __vsubss4(vil, vih);
        sumf += d8[i] * (forge_dp4a(vi, u[i], 0) * sc);
    }
    return d * sumf;
}

__global__ void gemv_q3k_prep_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                     const uint8_t* __restrict__ q_weight, float* __restrict__ out,
                                     int K, int N) {
    constexpr int BE = 256;
    int num_blocks_row = (K + BE - 1) / BE;

    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (warp_id >= N)
        return;

    const uint8_t* row_ptr = q_weight + (size_t)warp_id * num_blocks_row * kQ3kGemvBS;
    const int q8_stride = GEMV_QR3_K * GEMV_QI3_K / GEMV_QI8_1;

    float sum = 0.0f;
    const int tasks_per_block = GEMV_QI3_K;
    const int total_tasks = num_blocks_row * tasks_per_block;
    for (int t = lane; t < total_tasks; t += 32) {
        int bi = t / tasks_per_block;
        int iqs = t % tasks_per_block;
        const block_q8_1_gemv* row_q8 = x_q8 + (size_t)bi * q8_stride;
        sum += vec_dot_q3k_prep(row_ptr + (size_t)bi * kQ3kGemvBS, row_q8, iqs);
    }

    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);

    if (lane == 0)
        out[warp_id] = sum;
}

}  // namespace

void launch_gemv_q3_k_smem(const float* x, const void* q_weight, float* out, int K, int N,
                           cudaStream_t stream) {
    // Step 1: Quantize x to Q8_1 (shared-x slot aware; self-quantizes on miss)
    auto* x_q8 = gemv_take_x_q8(x, K, 1, stream);

    // Step 2: Launch Q3_K × Q8_1 GEMV kernel
    int warps_per_block = 8;
    int threads = warps_per_block * 32;
    int grid_blocks = (N + warps_per_block - 1) / warps_per_block;
    const int nb = (K + 255) / 256;
    const void* prepared = q3k_gemv_prepared(q_weight, (size_t)N * nb, stream);
    if (prepared) {
        gemv_q3k_prep_kernel<<<grid_blocks, threads, 0, stream>>>(
            x_q8, static_cast<const uint8_t*>(prepared), out, K, N);
    } else {
        gemv_q3_k_q8_1_kernel<<<grid_blocks, threads, 0, stream>>>(
            x_q8, static_cast<const uint8_t*>(q_weight), out, K, N);
    }
}

// ============================================================================
// Q2_K GEMV (M=1, decode) - Q8_1 pre-quantization + dp4a
// ============================================================================
//
// Q2_K block layout:
//   scales[16] + qs[64] + d(f16,2B) + dmin(f16,2B) = 84 bytes, 256 elements
//   weight = d * d_scale * q2_val - dmin * min_scale
//   scales[i]: lo nibble = d_scale, hi nibble = min_scale
//
// QR2_K = 4 (4 × 2-bit values per byte, 4 Q8_1 blocks per iqs step)
// QI2_K = 16 (QK_K / (4 * QR2_K))
// Each iqs processes QR2_K * 4 = 16 elements

#define GEMV_QR2_K 4
#define GEMV_QI2_K (GEMV_QK_K / (4 * GEMV_QR2_K))  // 16

// ---- Q2_K × Q8_1 dot product for one iqs position ----
// Processes QR2_K=4 groups of 4 int8 values = 16 elements per call
static __device__ __forceinline__ float vec_dot_q2_K_q8_1(const void* __restrict__ vbq,
                                                          const block_q8_1_gemv* __restrict__ bq8_1,
                                                          const int& kbx, const int& iqs) {
    // Q2_K block layout: scales[16] + qs[64] + d[2] + dmin[2] = 84 bytes
    const uint8_t* bq2_K = (const uint8_t*)vbq + kbx * 84;

    const int bq8_offset = GEMV_QR2_K * (iqs / (GEMV_QI2_K / 2));  // 4 * (iqs / 8)

    // Read d and dmin (bytes 80-83 of Q2_K block)
    uint16_t d_bits, dmin_bits;
    memcpy(&d_bits, bq2_K + 80, 2);
    memcpy(&dmin_bits, bq2_K + 82, 2);
    const float d = __half2float(reinterpret_cast<const __half&>(d_bits));
    const float dmin = __half2float(reinterpret_cast<const __half&>(dmin_bits));

    // Read packed 2-bit values from qs (offset 16): 4 bytes = 16 × 2-bit values
    const int vq = get_int_b2(bq2_K + 16, iqs);

    int u[GEMV_QR2_K];
    float d8[GEMV_QR2_K];

#pragma unroll
    for (int i = 0; i < GEMV_QR2_K; ++i) {
        u[i] = get_int_b4(bq8_1[bq8_offset + i].qs, iqs % GEMV_QI8_1);
        d8[i] = bq8_1[bq8_offset + i].ds.x;
    }

    // Scale index base: h (0 or 8) + l_sub_group (0 or 1)
    const int sc_base = (iqs & 8) + ((iqs & 4) >> 2);  // {0, 1, 8, 9}

    float sumf_d = 0.0f;
    float sumf_m = 0.0f;

#pragma unroll
    for (int i = 0; i < GEMV_QR2_K; ++i) {
        // Extract 4 × 2-bit values from the i-th shift, replicate to 4 bytes
        const int vqi = (vq >> (2 * i)) & 0x03030303;

        // Scale index for this shift: byte offset into scales[16]
        const int sc_idx = sc_base + i * 2;  // {0,2,4,6} or {1,3,5,7} or +8

        // d_scale = lo nibble, min_scale = hi nibble
        const uint8_t sc_byte = bq2_K[sc_idx];
        const int d_scale = sc_byte & 0xF;
        const int min_scale = (sc_byte >> 4) & 0xF;

        // Weighted dot: d_scale * sum(q2_val * q8_val)
        sumf_d += d8[i] * (forge_dp4a(vqi, u[i], 0) * d_scale);

        // Min offset: min_scale * sum(q8_val)
        sumf_m += d8[i] * (forge_dp4a(0x01010101, u[i], 0) * min_scale);
    }

    return d * sumf_d - dmin * sumf_m;
}

// ---- Q2_K × Q8_1 dot product for a whole 256-element block ----
// d / dmin are constant across a Q2_K block, so hoisting them out of the iqs
// loop removes 32 redundant __half2float conversions (and 64 redundant byte
// loads) per block that vec_dot_q2_K_q8_1 pays per iqs position.
static __device__ __forceinline__ float vec_dot_q2_K_block_q8_1(
    const uint8_t* __restrict__ blk, const block_q8_1_gemv* __restrict__ bq8_1) {
    // Q2_K block layout: scales[16] + qs[64] + d[2] + dmin[2] = 84 bytes
    uint16_t d_bits, dmin_bits;
    memcpy(&d_bits, blk + 80, 2);
    memcpy(&dmin_bits, blk + 82, 2);
    const float d = __half2float(reinterpret_cast<const __half&>(d_bits));
    const float dmin = __half2float(reinterpret_cast<const __half&>(dmin_bits));

    float sumf_d = 0.0f;
    float sumf_m = 0.0f;

#pragma unroll
    for (int iqs = 0; iqs < GEMV_QI2_K; ++iqs) {
        const int vq = get_int_b2(blk + 16, iqs);
        const int bq8_offset = GEMV_QR2_K * (iqs / (GEMV_QI2_K / 2));  // 4 * (iqs / 8)
        const int sc_base = (iqs & 8) + ((iqs & 4) >> 2);              // {0, 1, 8, 9}

#pragma unroll
        for (int i = 0; i < GEMV_QR2_K; ++i) {
            const int u = get_int_b4(bq8_1[bq8_offset + i].qs, iqs % GEMV_QI8_1);
            const float d8 = bq8_1[bq8_offset + i].ds.x;
            // 4 x 2-bit values from this shift, replicated to 4 bytes
            const int vqi = (vq >> (2 * i)) & 0x03030303;
            const uint8_t sc = blk[sc_base + i * 2];  // lo = d_scale, hi = min_scale
            sumf_d += d8 * (forge_dp4a(vqi, u, 0) * (sc & 0xF));
            sumf_m += d8 * (forge_dp4a(0x01010101, u, 0) * ((sc >> 4) & 0xF));
        }
    }
    return d * sumf_d - dmin * sumf_m;
}

// ---- TQ1_0 × FP32 GEMV (Maple attention projections) ----
// One warp handles 4 output rows; 8 lanes cooperate on a row, each lane
// working on one 256-trit block. This keeps all 32 lanes busy at K=2048
// (8 blocks/row) instead of leaving 24 of them idle. Weights are decoded
// directly from the level-major ternary layout -- no FP32 weight matrix.
constexpr int kTQ1RowsPerWarp = 4;
constexpr int kTQ1LanesPerRow = 32 / kTQ1RowsPerWarp;  // 8

__global__ void gemv_tq1_0_kernel(const float* __restrict__ x, const uint8_t* __restrict__ q_weight,
                                  float* __restrict__ out, int K, int N, int M) {
    constexpr int BE = 256, BS = 54;
    constexpr int kPow3[6] = {1, 3, 9, 27, 81, 243};
    const int num_blocks = (K + BE - 1) / BE;
    const int lane = threadIdx.x & 31;
    const int row_in_warp = lane / kTQ1LanesPerRow;
    const int lane_in_row = lane % kTQ1LanesPerRow;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int row = warp * kTQ1RowsPerWarp + row_in_warp;
    if (row >= N || blockIdx.y >= M)
        return;
    const int m = blockIdx.y;

    const float* x_row = x + (size_t)m * K;
    const uint8_t* row_ptr = q_weight + (size_t)row * num_blocks * BS;
    const unsigned mask = 0xFFFFu << (row_in_warp * kTQ1LanesPerRow);
    float sum = 0.0f;
    for (int bi = lane_in_row; bi < num_blocks; bi += kTQ1LanesPerRow) {
        const uint8_t* blk = row_ptr + (size_t)bi * BS;
        uint16_t d_bits;
        memcpy(&d_bits, blk + 52, 2);
        const float d = __half2float(reinterpret_cast<const __half&>(d_bits));
        const float* xb = x_row + (size_t)bi * BE;
        float bs = 0.0f;
#pragma unroll 16
        for (int j = 0; j < BE; ++j) {
            int byte, level;
            if (j < 160) {
                byte = j % 32;
                level = j / 32;
            } else if (j < 240) {
                const int r = j - 160;
                byte = 32 + r % 16;
                level = r / 16;
            } else {
                const int r = j - 240;
                byte = 48 + r % 4;
                level = r / 4;
            }
            const uint8_t q = static_cast<uint8_t>(static_cast<int>(blk[byte]) * kPow3[level]);
            const int trit = static_cast<int>((static_cast<uint16_t>(q) * 3u) >> 8) - 1;
            bs += static_cast<float>(trit) * xb[j];
        }
        sum += d * bs;
    }
#pragma unroll
    for (int off = kTQ1LanesPerRow / 2; off > 0; off >>= 1)
        sum += __shfl_down_sync(mask, sum, off, kTQ1LanesPerRow);
    if (lane_in_row == 0)
        out[(size_t)m * N + row] = sum;
}

void launch_gemv_tq1_0(const float* x, const void* q_weight, float* out, int K, int N,
                       cudaStream_t stream) {
    launch_gemv_tq1_0_batch(x, q_weight, out, 1, K, N, stream);
}

void launch_gemv_tq1_0_batch(const float* x, const void* q_weight, float* out, int M, int K, int N,
                             cudaStream_t stream) {
    stream = ::forge::cuda::route(stream);
    constexpr int warps_per_block = 8;
    const int threads = warps_per_block * 32;
    const int warps = (N + kTQ1RowsPerWarp - 1) / kTQ1RowsPerWarp;
    const int blocks = (warps + warps_per_block - 1) / warps_per_block;
    gemv_tq1_0_kernel<<<dim3(blocks, M), threads, 0, stream>>>(
        x, static_cast<const uint8_t*>(q_weight), out, K, N, M);
}

// ---- TQ1_0 2-bit repack + two-plane int8 GEMV (Maple attention projections)
// ----
// Native TQ1_0 blocks are base-3 packed (52 digit bytes + fp16 scale), which
// costs ~5 instructions per weight element. At -ngl 99 the attention
// projections are the largest remaining decode kernel, and their weights are
// only ~53 MB, so repacking JUST them to 2-bit codes (68 B per 256 weights)
// costs ~67 MB of VRAM instead of the ~900 MB a full-model repack needs.
// Layout per 256-trit block: 64 code bytes + fp16 scale + 2 pad bytes (keeps
// every uint32 load 4-byte aligned). Within a 32-trit sub-block, byte m holds
// the trits {16*(m/4) + 4*p + (m%4)} in code field p, so `((word >> 2p) &
// 0x03030303) - 1` expands to four consecutive trits and maps directly to the
// natural-order activation sub-block. The dot runs on dp4a against two int8
// activation planes (see quantize_q8_1_i8x2_kernel) so the short decode feeds
// the 4-way MAC instead of a scalar FP32 multiply-add.
// Packs are cached per device weight pointer and built on first use.
namespace {

__device__ __forceinline__ int tq1_trit_ref(const uint8_t* __restrict__ blk, int j) {
    const int kPow3[6] = {1, 3, 9, 27, 81, 243};
    int byte, level;
    if (j < 160) {
        byte = j & 31;
        level = j >> 5;
    } else if (j < 240) {
        const int r = j - 160;
        byte = 32 + (r & 15);
        level = r >> 4;
    } else {
        const int r = j - 240;
        byte = 48 + (r & 3);
        level = r >> 2;
    }
    const uint8_t q = static_cast<uint8_t>(blk[byte] * kPow3[level]);
    return static_cast<int>((static_cast<uint16_t>(q) * 3u) >> 8) - 1;
}

constexpr int kTq1PackedBS = 68;  // 64 code bytes + fp16 scale + 2 pad
constexpr size_t kTq1PackCapBytes = size_t(96) << 20;
constexpr int64_t kTq1PackMaxElems = int64_t(8) << 20;  // per-tensor guard

__global__ void tq1_0_repack_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
                                    int64_t nblocks) {
    const int64_t b = static_cast<int64_t>(blockIdx.x);
    if (b >= nblocks)
        return;
    const uint8_t* blk = src + b * 54;
    uint8_t* out = dst + b * kTq1PackedBS;
    for (int t = threadIdx.x; t < 64; t += blockDim.x) {
        const int sub = t >> 3;
        const int m = t & 7;
        const int base = (m >> 2) * 16 + (m & 3);  // word half + byte position
        int code = 0;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int trit = tq1_trit_ref(blk, sub * 32 + base + 4 * p);
            code |= (trit + 1) << (2 * p);
        }
        out[t] = static_cast<uint8_t>(code);
    }
    if (threadIdx.x == 0) {
        memcpy(out + 64, blk + 52, 2);
        out[66] = 0;
        out[67] = 0;
    }
}

std::mutex g_tq1_pack_mu;
std::unordered_map<const void*, void*> g_tq1_packs;
size_t g_tq1_pack_bytes = 0;

}  // namespace

const void* tq1_0_2bit_get(const void* weight, int64_t numel, int K, cudaStream_t stream) {
    if (!weight || numel <= 0 || numel > kTq1PackMaxElems || K % 256 != 0 || numel % 256 != 0)
        return nullptr;
    // Opt-in: the pack is exact (trit values + fp16 scale copied verbatim) and
    // the two int8 activation planes are close enough to FP32 to keep greedy
    // output aligned in practice, but the pack costs ~67 MB of VRAM and is
    // built on first use. Gated until the default-on VRAM budget is settled.
    static const bool enabled = (std::getenv("FORGE_ATTN_REPACK") != nullptr);
    if (!enabled)
        return nullptr;

    const int64_t nblocks = numel / 256;
    const size_t bytes = static_cast<size_t>(nblocks) * kTq1PackedBS;
    std::lock_guard<std::mutex> lock(g_tq1_pack_mu);
    auto it = g_tq1_packs.find(weight);
    if (it != g_tq1_packs.end())
        return it->second;
    if (g_tq1_pack_bytes + bytes > kTq1PackCapBytes)
        return nullptr;

    void* buf = nullptr;
    if (cudaMalloc(&buf, bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    stream = ::forge::cuda::route(stream);
    tq1_0_repack_kernel<<<static_cast<unsigned>(nblocks), 64, 0, stream>>>(
        static_cast<const uint8_t*>(weight), static_cast<uint8_t*>(buf), nblocks);
    if (cudaGetLastError() != cudaSuccess) {
        cudaFree(buf);
        (void)cudaGetLastError();
        return nullptr;
    }
    g_tq1_packs.emplace(weight, buf);
    g_tq1_pack_bytes += bytes;
    return buf;
}

__global__ void gemv_tq1_0_2bit_i8x2_kernel(const block_q8_1_gemv* __restrict__ hi,
                                            const block_q8_1_gemv* __restrict__ lo,
                                            const uint8_t* __restrict__ q_weight,
                                            float* __restrict__ out, int M, int K, int N) {
    constexpr int BE = 256;
    const int num_blocks = (K + BE - 1) / BE;
    const int m = blockIdx.y;
    if (m >= M)
        return;
    const int lane = threadIdx.x & 31;
    const int row_in_warp = lane / kTQ1LanesPerRow;
    const int lane_in_row = lane % kTQ1LanesPerRow;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int row = warp * kTQ1RowsPerWarp + row_in_warp;
    if (row >= N)
        return;  // whole 8-lane subgroup shares one row

    const unsigned mask = ((1u << kTQ1LanesPerRow) - 1u) << (row_in_warp * kTQ1LanesPerRow);
    const uint8_t* row_ptr = q_weight + (size_t)row * num_blocks * kTq1PackedBS;
    // Activation planes are laid out row-major [M][K/32] like the slot.
    const size_t m_off = (size_t)m * ((K + 31) / 32);
    float sum = 0.0f;
    for (int bi = lane_in_row; bi < num_blocks; bi += kTQ1LanesPerRow) {
        const uint8_t* blk = row_ptr + (size_t)bi * kTq1PackedBS;
        uint16_t d_bits;
        memcpy(&d_bits, blk + 64, 2);
        const float d = __half2float(reinterpret_cast<const __half&>(d_bits));
        const block_q8_1_gemv* hb = hi + m_off + (size_t)bi * 8;
        const block_q8_1_gemv* lb = lo + m_off + (size_t)bi * 8;
        float bs = 0.0f;
#pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            const uint32_t w0 = *reinterpret_cast<const uint32_t*>(blk + sub * 8);
            const uint32_t w1 = *reinterpret_cast<const uint32_t*>(blk + sub * 8 + 4);
            const int* ah = reinterpret_cast<const int*>(hb[sub].qs);
            const int* al = reinterpret_cast<const int*>(lb[sub].qs);
            const float dh = hb[sub].ds.x;
            const float dl = lb[sub].ds.x;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int t0 =
                    __vsubss4(static_cast<int>((w0 >> (2 * p)) & 0x03030303u), 0x01010101);
                const int t1 =
                    __vsubss4(static_cast<int>((w1 >> (2 * p)) & 0x03030303u), 0x01010101);
                const int dot_h = __dp4a(t0, ah[p], __dp4a(t1, ah[4 + p], 0));
                const int dot_l = __dp4a(t0, al[p], __dp4a(t1, al[4 + p], 0));
                bs += dh * static_cast<float>(dot_h) + dl * static_cast<float>(dot_l);
            }
        }
        sum += d * bs;
    }
#pragma unroll
    for (int off = kTQ1LanesPerRow / 2; off > 0; off >>= 1)
        sum += __shfl_down_sync(mask, sum, off, kTQ1LanesPerRow);
    if (lane_in_row == 0)
        out[(size_t)m * N + row] = sum;
}

void launch_gemv_tq1_0_2bit(const float* x, const void* packed, float* out, int M, int K, int N,
                            cudaStream_t stream) {
    stream = ::forge::cuda::route(stream);
    const block_q8_1_gemv* hi = nullptr;
    const block_q8_1_gemv* lo = nullptr;
    take_x_i8x2(x, K, M, stream, &hi, &lo);
    constexpr int warps_per_block = 8;
    const int warps = (N + kTQ1RowsPerWarp - 1) / kTQ1RowsPerWarp;
    const int blocks = (warps + warps_per_block - 1) / warps_per_block;
    gemv_tq1_0_2bit_i8x2_kernel<<<dim3(blocks, M), warps_per_block * 32, 0, stream>>>(
        hi, lo, static_cast<const uint8_t*>(packed), out, M, K, N);
}

// Q2_K × Q8_1 GEMV kernel: one warp handles TWO output rows (16 lanes each).
//
// A warp-per-row mapping was the main throughput limiter: K = 3072 is 12 Q2_K
// blocks, so only 12 of 32 lanes did work (37.5%) while the whole warp paid for
// the block loop and the reduction. Splitting the warp in half retires twice the
// rows per issued instruction (12/16 lanes busy), and the strided block loop
// keeps the mapping generic: at K = 4096 / 8192 the halves are 100% busy.
constexpr int kQ2KRowsPerWarp = 2;

__global__ void gemv_q2_k_q8_1_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                      const uint8_t* __restrict__ q_weight, float* __restrict__ out,
                                      int K, int N) {
    constexpr int Q2K_BE = 256;
    constexpr int Q2K_BS = 84;
    constexpr int kRowsPerWarp = 2;  // keep in sync with launcher
    constexpr int kLanesPerRow = 32 / kRowsPerWarp;
    const int num_blocks_row = (K + Q2K_BE - 1) / Q2K_BE;

    const int lane = threadIdx.x % 32;
    const int row_in_warp = lane / kLanesPerRow;  // which half of the warp
    const int lane_in_row = lane % kLanesPerRow;  // lane inside that half
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int row = warp * kRowsPerWarp + row_in_warp;
    if (row >= N)
        return;

    const uint8_t* row_ptr = q_weight + (size_t)row * num_blocks_row * Q2K_BS;
    // Each Q2_K block (256 elems) maps to QR2_K * QI2_K / QI8_1 = 8 Q8_1 blocks.
    const int q8_stride_per_q2k = GEMV_QR2_K * GEMV_QI2_K / GEMV_QI8_1;  // = 8

    float sum = 0.0f;
    for (int bi = lane_in_row; bi < num_blocks_row; bi += kLanesPerRow) {
        sum += vec_dot_q2_K_block_q8_1(row_ptr + (size_t)bi * Q2K_BS,
                                       x_q8 + (size_t)bi * q8_stride_per_q2k);
    }

    // Reduce inside this row's half only (width confines the shuffle).
    const unsigned mask = 0xFFFFu << (row_in_warp * kLanesPerRow);
    sum += __shfl_down_sync(mask, sum, 8, kLanesPerRow);
    sum += __shfl_down_sync(mask, sum, 4, kLanesPerRow);
    sum += __shfl_down_sync(mask, sum, 2, kLanesPerRow);
    sum += __shfl_down_sync(mask, sum, 1, kLanesPerRow);

    if (lane_in_row == 0)
        out[row] = sum;
}

void launch_gemv_q2_k_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                           cudaStream_t stream) {
    // Step 1: Quantize x to Q8_1 (shared-x slot aware; self-quantizes on miss)
    auto* x_q8 = gemv_take_x_q8(x, K, 1, stream);

    // Step 2: Launch Q2_K × Q8_1 GEMV kernel (kQ2KRowsPerWarp rows per warp)
    int warps_per_block = 8;
    int threads = warps_per_block * 32;
    const int rows_per_block = warps_per_block * kQ2KRowsPerWarp;
    int grid_blocks = (N + rows_per_block - 1) / rows_per_block;
    gemv_q2_k_q8_1_kernel<<<grid_blocks, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), out, K, N);
}

// ============================================================================
// Q4_K GEMV (M=1, decode) - Q8_1 pre-quantization + dp4a
// ============================================================================
//
// Q4_K block layout (same as llama.cpp):
//   half2 dm (d + dmin) + scales[12] + qs[128] = 144 bytes, 256 elements
//   weight = d * scale * qs_nibble - dmin * min
//
// Q4_K has QR4_K=2 Q8_1 blocks per iqs step, iqs in 0,2..30 (16 steps total)
// Each iqs step processes 2*8 = 16 Q8_1 int32 values = 64 elements

#define GEMV_QR4_K 2
#define GEMV_QI4_K (GEMV_QK_K / (4 * GEMV_QR4_K))  // 32

#define GEMV_QR5_K 2
#define GEMV_QI5_K (GEMV_QK_K / (4 * GEMV_QR5_K))  // 32

#define GEMV_QR6_K 2
#define GEMV_QI6_K (GEMV_QK_K / (4 * GEMV_QR6_K))  // 32

// Q4_K × Q8_1 GEMV kernel: one warp per output row
__global__ void gemv_q4_k_q8_1_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                      const uint8_t* __restrict__ q_weight, float* __restrict__ out,
                                      int K, int N) {
    constexpr int Q4K_BE = 256;
    constexpr int Q4K_BS = 144;
    int num_blocks_row = (K + Q4K_BE - 1) / Q4K_BE;

    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;

    if (warp_id >= N)
        return;

    const uint8_t* row_ptr = q_weight + (size_t)warp_id * num_blocks_row * Q4K_BS;

    // Q8_1 blocks: each Q4_K block (256 elems) maps to QR4_K * QI4_K / QI8_1 = 8 Q8_1 blocks
    const int q8_stride_per_q4k = GEMV_QR4_K * GEMV_QI4_K / GEMV_QI8_1;  // = 8

    float sum = 0.0f;

    // Distribute (block, iqs) dot tasks across all 32 lanes. The old
    // block-per-lane mapping idled most lanes for small K (e.g. K=1536 → 6
    // blocks → 26/32 lanes idle) and unbalanced work for K=6144/12288.
    const int tasks_per_block = GEMV_QI4_K / 2;  // iqs step is 2
    const int total_tasks = num_blocks_row * tasks_per_block;
    for (int t = lane; t < total_tasks; t += 32) {
        int bi = t / tasks_per_block;
        int iqs = (t % tasks_per_block) * 2;
        const block_q8_1_gemv* row_q8 = x_q8 + (size_t)bi * q8_stride_per_q4k;
        sum += vec_dot_q4_K_q8_1(row_ptr, row_q8, bi, iqs);
    }

    // Warp reduce
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);

    if (lane == 0)
        out[warp_id] = sum;
}

void launch_gemv_q4_k_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                           cudaStream_t stream) {
    // Step 1: Quantize x to Q8_1 format (or reuse the shared-x slot, B4)
    auto* x_q8 = gemv_take_x_q8(x, K, 1, stream);

    // Step 2: Launch Q4_K × Q8_1 GEMV kernel
    int warps_per_block = 8;
    int threads = warps_per_block * 32;
    int grid_blocks = (N + warps_per_block - 1) / warps_per_block;
    gemv_q4_k_q8_1_kernel<<<grid_blocks, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), out, K, N);
}

// ============================================================================
// Q4_0 GEMV (M=1, decode) - Q8_1 pre-quantization + dp4a
// ============================================================================
//
// Replaces the old FP32-domain smem/splitK kernels with int8 dp4a.
// Strategy: quantize FP32 x → Q8_1 once, then use dp4a for int8×int8 dot product.
//
// Q4_0 block: 2 bytes fp16 scale + 16 bytes qs (4-bit packed, 2 nibbles/byte) = 18 bytes/32 elems
// Q8_1 block: 4 bytes half2 ds + 32 bytes int8 qs = 36 bytes/32 elems
//
// For each Q4_0 block:
//   qs[j] byte = low_nibble | (high_nibble << 4)
//   weight[j*2+0] = low_nibble - 8,  weight[j*2+1] = high_nibble - 8
//   dot = scale * (sum(low_nibble * q8[j]) + sum(high_nibble * q8[j+16]) - 8 * sum(q8))
//
// With dp4a:
//   dot = scale * d8 * (dp4a(packed_low, q8_packed) + dp4a(packed_high, q8_packed+16)
//                        - 8 * dp4a(0x01010101, all_q8_packed))

// residual may be null; when non-null the epilogue fuses `+ residual[row]`
// (used for attn_proj + residual in one launch, matching the CPU fused path).
__global__ void gemv_q4_0_q8_1_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                      const uint8_t* __restrict__ q_weight,
                                      const float* __restrict__ residual, float* __restrict__ out,
                                      int K, int N) {
    constexpr int Q4_0_BLOCK_SIZE = 18;
    constexpr int BLOCK_ELEMS = 32;
    int num_blocks_row = (K + BLOCK_ELEMS - 1) / BLOCK_ELEMS;

    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;

    if (warp_id >= N)
        return;

    const uint8_t* row_ptr = q_weight + (size_t)warp_id * num_blocks_row * Q4_0_BLOCK_SIZE;

    float sum = 0.0f;
    int blocks_per_thread = (num_blocks_row + 31) / 32;

    for (int b = 0; b < blocks_per_thread; ++b) {
        int bi = b * 32 + lane;
        if (bi >= num_blocks_row)
            break;

        q8_1_preloaded q8;
        load_q8_1_block(x_q8 + bi, q8);
        sum += vec_dot_q4_0_q8_1_preloaded(row_ptr + (size_t)bi * Q4_0_BLOCK_SIZE, q8);
    }

    // Warp reduce
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);

    if (lane == 0)
        out[warp_id] = residual ? sum + residual[warp_id] : sum;
}

// ============================================================================
// Phase 11-B2: split-K variant for small N (FORGE_GEMV_SPLITK override)
// ============================================================================
// The baseline above launches EXACTLY N warps (one per output row), which
// starves the GPU when N is small: N=512 (k/v projections) is 64 blocks on
// ~20 SMs = ~3 blocks/SM, measured 21-23 GB/s, while the same arithmetic at
// N=18944 (FFN, 2368 blocks) reaches 135-149 GB/s. llama.cpp fixes this in
// mmvq.cu with calc_nwarps()/rows_per_cuda_block: several warps cooperate on
// ONE row and split K. Same idea here (and the same trick
// launch_output_proj_q4_0_q8_1 already uses for the lm_head).
//
// Numerics: each lane still accumulates its blocks in ascending order and the
// butterfly warp reduction is unchanged; only the K range assigned to a warp
// changes, so results may shift by ~1 ulp vs the old binary. Both the
// imperative and the graph path go through launch_gemv_q4_0_q8_1, so they stay
// consistent with each other.
template <int WARPS_PER_BLOCK, int SPLIT_K>
__global__ void gemv_q4_0_q8_1_splitk_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                             const uint8_t* __restrict__ q_weight,
                                             float* __restrict__ out, int K, int N) {
    constexpr int Q4_0_BLOCK_SIZE = 18;
    constexpr int ROWS_PER_BLOCK = WARPS_PER_BLOCK / SPLIT_K;
    static_assert(ROWS_PER_BLOCK >= 1, "SPLIT_K must not exceed warps per block");

    const int num_blocks_row = (K + 31) / 32;
    const int warp_in_block = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int row = blockIdx.x * ROWS_PER_BLOCK + warp_in_block / SPLIT_K;
    const int slice = warp_in_block % SPLIT_K;

    __shared__ float partial[WARPS_PER_BLOCK];

    float sum = 0.0f;
    if (row < N) {
        const uint8_t* row_ptr = q_weight + (size_t)row * num_blocks_row * Q4_0_BLOCK_SIZE;
        const int bps = (num_blocks_row + SPLIT_K - 1) / SPLIT_K;
        const int s0 = slice * bps;
        const int s1 = (s0 + bps < num_blocks_row) ? (s0 + bps) : num_blocks_row;
        if (s0 < s1) {
            const int len = s1 - s0;
            const int blocks_per_thread = (len + 31) / 32;
            for (int b = 0; b < blocks_per_thread; ++b) {
                const int bi = s0 + b * 32 + lane;
                if (bi >= s1)
                    break;
                sum += vec_dot_q4_0_q8_1(row_ptr + (size_t)bi * Q4_0_BLOCK_SIZE, x_q8 + bi);
            }
        }
        // Warp reduce (identical order to the baseline kernel)
        sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
        sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
        sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
        sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
        sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);
        if (lane == 0)
            partial[warp_in_block] = sum;
    } else {
        partial[warp_in_block] = 0.0f;
    }

    __syncthreads();

    // First warp of each row-group combines the SPLIT_K slice partials.
    if (warp_in_block % SPLIT_K == 0) {
        float total = 0.0f;
#pragma unroll
        for (int s = 0; s < SPLIT_K; ++s)
            total += partial[warp_in_block + s];
        if (lane == 0 && row < N)
            out[row] = total;
    }
}

// 0 = auto (by N), otherwise force 1/2/4/8 for A/B.
static int gemv_splitk_mode() {
    static const int mode = [] {
        const char* e = std::getenv("FORGE_GEMV_SPLITK");
        return e ? std::atoi(e) : 0;
    }();
    return mode;
}

void launch_gemv_q4_0_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                           cudaStream_t stream) {
    // Step 1: Quantize x to Q8_1 format (or reuse the shared-x slot, B4)
    auto* x_q8 = gemv_take_x_q8(x, K, 1, stream);

    // Step 2: Launch Q4_0 x Q8_1 GEMV kernel
    constexpr int warps_per_block = 8;
    constexpr int threads = warps_per_block * 32;

    // Phase 11-B2 (measured on RTX 4050 Laptop, Qwen2.5-7B-Q4_0 decode):
    // split-K is NEUTRAL at best -- k/v_proj -2..6%, out_proj +6%, wall clock
    // unchanged. The small GEMVs are dominated by the 3-launch pattern
    // (memset + quantize + gemv), not by occupancy, so extra warps per row do
    // not pay for the extra __syncthreads + reduce. Default stays 1 (the
    // original single-warp-per-row path); set FORGE_GEMV_SPLITK=2|4|8 to A/B.
    int split_k = 1;
    if (gemv_splitk_mode() >= 1 && gemv_splitk_mode() <= 8)
        split_k = gemv_splitk_mode();

    const uint8_t* qw = static_cast<const uint8_t*>(q_weight);
#define FORGE_GEMV_SPLITK_CASE(SK)                               \
    case SK: {                                                   \
        constexpr int rpb = warps_per_block / SK;                \
        const int grid = (N + rpb - 1) / rpb;                    \
        gemv_q4_0_q8_1_splitk_kernel<warps_per_block, SK>        \
            <<<grid, threads, 0, stream>>>(x_q8, qw, out, K, N); \
        break;                                                   \
    }
    switch (split_k) {
        FORGE_GEMV_SPLITK_CASE(1)
        FORGE_GEMV_SPLITK_CASE(2)
        FORGE_GEMV_SPLITK_CASE(4)
        FORGE_GEMV_SPLITK_CASE(8)
    default:
        gemv_q4_0_q8_1_kernel<<<(N + warps_per_block - 1) / warps_per_block, threads, 0, stream>>>(
            x_q8, qw, nullptr, out, K, N);
        break;
    }
#undef FORGE_GEMV_SPLITK_CASE
}

void launch_gemv_q4_0_q8_1_residual(const float* x, const void* q_weight, const float* residual,
                                    float* out, int K, int N, cudaStream_t stream) {
    auto* x_q8 = gemv_take_x_q8(x, K, 1, stream);
    constexpr int warps_per_block = 8;
    constexpr int threads = warps_per_block * 32;
    const int grid = (N + warps_per_block - 1) / warps_per_block;
    gemv_q4_0_q8_1_kernel<<<grid, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), residual, out, K, N);
}

// ---- Q4_0 × Q8_1 batched GEMV (M>1, e.g. prefill / small batch) ----
// Phase 5: upgrades the batch path from FP32 scalar dequant to Q8_1 + dp4a.
// Each warp computes one (m, n) output element; x is quantized to Q8_1 once.

__global__ void gemv_q4_0_q8_1_batch_kernel(
    const block_q8_1_gemv* __restrict__ x_q8,  // [M, num_blocks_row]
    const uint8_t* __restrict__ q_weight,      // [N, num_blocks_row * Q4_0_BLOCK_SIZE]
    float* __restrict__ out, int M, int K, int N) {
    constexpr int Q4_0_BLOCK_SIZE = 18;
    constexpr int BLOCK_ELEMS = 32;
    int num_blocks_row = (K + BLOCK_ELEMS - 1) / BLOCK_ELEMS;

    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;

    int total_warps = M * N;
    if (warp_id >= total_warps)
        return;

    int m = warp_id / N;
    int n = warp_id % N;

    const block_q8_1_gemv* x_row = x_q8 + (size_t)m * num_blocks_row;
    const uint8_t* w_row = q_weight + (size_t)n * num_blocks_row * Q4_0_BLOCK_SIZE;

    float sum = 0.0f;
    int blocks_per_thread = (num_blocks_row + 31) / 32;

    for (int b = 0; b < blocks_per_thread; ++b) {
        int bi = b * 32 + lane;
        if (bi >= num_blocks_row)
            break;

        sum += vec_dot_q4_0_q8_1(w_row + (size_t)bi * Q4_0_BLOCK_SIZE, x_row + bi);
    }

    // Warp reduce
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);

    if (lane == 0)
        out[m * N + n] = sum;
}

void launch_gemv_q4_0_q8_1_batch(const float* x, const void* q_weight, float* out, int M, int K,
                                 int N, cudaStream_t stream) {
    // Step 1: Quantize x to Q8_1 format (all M rows at once, row-major)
    int nb = (K + 255) / 256;
    int num_q8_blocks = M * ((K + 31) / 32);
    size_t q8_bytes = (size_t)M * nb * 8 * sizeof(block_q8_1_gemv);
    void* q8_buf = scratch_pool().ensure(q8_bytes);
    auto* x_q8 = static_cast<block_q8_1_gemv*>(q8_buf);

    int q8_threads = 256;
    int q8_blocks = (num_q8_blocks + q8_threads - 1) / q8_threads;
    quantize_q8_1_kernel<<<q8_blocks, q8_threads, 0, stream>>>(x, x_q8, K, M);

    // Step 2: Launch batched Q4_0 × Q8_1 GEMV kernel
    int warps_per_block = 8;
    int threads = warps_per_block * 32;
    int total_warps = M * N;
    int grid_blocks = (total_warps + warps_per_block - 1) / warps_per_block;
    gemv_q4_0_q8_1_batch_kernel<<<grid_blocks, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), out, M, K, N);
}

// ---- Q2_K × Q8_1 batched GEMV (M>1) ----
// Phase 5: upgrades the batch path from FP32 template to Q8_1 + dp4a.

__global__ void gemv_q2_k_q8_1_batch_kernel(
    const block_q8_1_gemv* __restrict__ x_q8,  // [M, K/32] row-major
    const uint8_t* __restrict__ q_weight,      // [N, num_blocks_row * Q2K_BS]
    float* __restrict__ out, int M, int K, int N) {
    constexpr int Q2K_BE = 256;
    constexpr int Q2K_BS = 84;
    int num_blocks_row = (K + Q2K_BE - 1) / Q2K_BE;
    const int q8_stride = GEMV_QR2_K * GEMV_QI2_K / GEMV_QI8_1;  // = 8

    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;

    int total_warps = M * N;
    if (warp_id >= total_warps)
        return;

    int m = warp_id / N;
    int n = warp_id % N;

    const block_q8_1_gemv* x_row = x_q8 + (size_t)m * num_blocks_row * q8_stride;
    const uint8_t* w_row = q_weight + (size_t)n * num_blocks_row * Q2K_BS;

    float sum = 0.0f;
    int blocks_per_thread = (num_blocks_row + 31) / 32;

    for (int b = 0; b < blocks_per_thread; ++b) {
        int bi = b * 32 + lane;
        if (bi >= num_blocks_row)
            break;

        const block_q8_1_gemv* row_q8 = x_row + (size_t)bi * q8_stride;

#pragma unroll
        for (int iqs = 0; iqs < GEMV_QI2_K; ++iqs) {
            sum += vec_dot_q2_K_q8_1(w_row, row_q8, bi, iqs);
        }
    }

    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);

    if (lane == 0)
        out[m * N + n] = sum;
}

void launch_gemv_q2_k_q8_1_batch(const float* x, const void* q_weight, float* out, int M, int K,
                                 int N, cudaStream_t stream) {
    int k_per_row = (K + 31) / 32;
    int num_q8_blocks = M * k_per_row;
    int nb = (K + 255) / 256;
    size_t q8_bytes = (size_t)M * nb * 8 * sizeof(block_q8_1_gemv);
    void* q8_buf = scratch_pool().ensure(q8_bytes);
    auto* x_q8 = static_cast<block_q8_1_gemv*>(q8_buf);

    int q8_threads = 256;
    int q8_blocks = (num_q8_blocks + q8_threads - 1) / q8_threads;
    quantize_q8_1_kernel<<<q8_blocks, q8_threads, 0, stream>>>(x, x_q8, K, M);

    int warps_per_block = 8;
    int threads = warps_per_block * 32;
    int total_warps = M * N;
    int grid_blocks = (total_warps + warps_per_block - 1) / warps_per_block;
    gemv_q2_k_q8_1_batch_kernel<<<grid_blocks, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), out, M, K, N);
}

// ---- Q3_K × Q8_1 batched GEMV (M>1) ----
// Phase 5: upgrades the batch path from FP32 template to Q8_1 + dp4a.

__global__ void gemv_q3_k_q8_1_batch_kernel(
    const block_q8_1_gemv* __restrict__ x_q8,  // [M, K/32] row-major
    const uint8_t* __restrict__ q_weight,      // [N, num_blocks_row * Q3K_BS]
    float* __restrict__ out, int M, int K, int N) {
    constexpr int Q3K_BE = 256;
    constexpr int Q3K_BS = 110;
    int num_blocks_row = (K + Q3K_BE - 1) / Q3K_BE;
    const int q8_stride = GEMV_QR3_K * GEMV_QI3_K / GEMV_QI8_1;  // = 8

    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;

    int total_warps = M * N;
    if (warp_id >= total_warps)
        return;

    int m = warp_id / N;
    int n = warp_id % N;

    const block_q8_1_gemv* x_row = x_q8 + (size_t)m * num_blocks_row * q8_stride;
    const uint8_t* w_row = q_weight + (size_t)n * num_blocks_row * Q3K_BS;

    float sum = 0.0f;
    int blocks_per_thread = (num_blocks_row + 31) / 32;

    for (int b = 0; b < blocks_per_thread; ++b) {
        int bi = b * 32 + lane;
        if (bi >= num_blocks_row)
            break;

        const block_q8_1_gemv* row_q8 = x_row + (size_t)bi * q8_stride;

#pragma unroll
        for (int iqs = 0; iqs < GEMV_QI3_K; ++iqs) {
            sum += vec_dot_q3_K_q8_1(w_row, row_q8, bi, iqs);
        }
    }

    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);

    if (lane == 0)
        out[m * N + n] = sum;
}

void launch_gemv_q3_k_q8_1_batch(const float* x, const void* q_weight, float* out, int M, int K,
                                 int N, cudaStream_t stream) {
    int k_per_row = (K + 31) / 32;
    int num_q8_blocks = M * k_per_row;
    int nb = (K + 255) / 256;
    size_t q8_bytes = (size_t)M * nb * 8 * sizeof(block_q8_1_gemv);
    void* q8_buf = scratch_pool().ensure(q8_bytes);
    auto* x_q8 = static_cast<block_q8_1_gemv*>(q8_buf);

    int q8_threads = 256;
    int q8_blocks = (num_q8_blocks + q8_threads - 1) / q8_threads;
    quantize_q8_1_kernel<<<q8_blocks, q8_threads, 0, stream>>>(x, x_q8, K, M);

    int warps_per_block = 8;
    int threads = warps_per_block * 32;
    int total_warps = M * N;
    int grid_blocks = (total_warps + warps_per_block - 1) / warps_per_block;
    gemv_q3_k_q8_1_batch_kernel<<<grid_blocks, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), out, M, K, N);
}

// ---- Q4_K × Q8_1 batched GEMV (M>1) ----
// Phase 5: upgrades the batch path from FP32 template to Q8_1 + dp4a.

__global__ void gemv_q4_k_q8_1_batch_kernel(
    const block_q8_1_gemv* __restrict__ x_q8,  // [M, K/32] row-major
    const uint8_t* __restrict__ q_weight,      // [N, num_blocks_row * Q4K_BS]
    float* __restrict__ out, int M, int K, int N) {
    constexpr int Q4K_BE = 256;
    constexpr int Q4K_BS = 144;
    int num_blocks_row = (K + Q4K_BE - 1) / Q4K_BE;
    const int q8_stride = GEMV_QR4_K * GEMV_QI4_K / GEMV_QI8_1;  // = 8

    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;

    int total_warps = M * N;
    if (warp_id >= total_warps)
        return;

    int m = warp_id / N;
    int n = warp_id % N;

    const block_q8_1_gemv* x_row = x_q8 + (size_t)m * num_blocks_row * q8_stride;
    const uint8_t* w_row = q_weight + (size_t)n * num_blocks_row * Q4K_BS;

    float sum = 0.0f;
    int blocks_per_thread = (num_blocks_row + 31) / 32;

    for (int b = 0; b < blocks_per_thread; ++b) {
        int bi = b * 32 + lane;
        if (bi >= num_blocks_row)
            break;

        const block_q8_1_gemv* row_q8 = x_row + (size_t)bi * q8_stride;

#pragma unroll
        for (int iqs = 0; iqs < GEMV_QI4_K; iqs += 2) {
            sum += vec_dot_q4_K_q8_1(w_row, row_q8, bi, iqs);
        }
    }

    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);

    if (lane == 0)
        out[m * N + n] = sum;
}

void launch_gemv_q4_k_q8_1_batch(const float* x, const void* q_weight, float* out, int M, int K,
                                 int N, cudaStream_t stream) {
    int k_per_row = (K + 31) / 32;
    int num_q8_blocks = M * k_per_row;
    int nb = (K + 255) / 256;
    size_t q8_bytes = (size_t)M * nb * 8 * sizeof(block_q8_1_gemv);
    void* q8_buf = scratch_pool().ensure(q8_bytes);
    auto* x_q8 = static_cast<block_q8_1_gemv*>(q8_buf);

    int q8_threads = 256;
    int q8_blocks = (num_q8_blocks + q8_threads - 1) / q8_threads;
    quantize_q8_1_kernel<<<q8_blocks, q8_threads, 0, stream>>>(x, x_q8, K, M);

    int warps_per_block = 8;
    int threads = warps_per_block * 32;
    int total_warps = M * N;
    int grid_blocks = (total_warps + warps_per_block - 1) / warps_per_block;
    gemv_q4_k_q8_1_batch_kernel<<<grid_blocks, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), out, M, K, N);
}

// ============================================================================
// Q4_1 GEMV (M=1 + M>1) - Q8_1 pre-quantization + dp4a (Phase 5)
// Block: d(f16,2B) + m(f16,2B) + qs[16] = 20 bytes, 32 elements
// Weight = unsigned_nibble * d + m
// ============================================================================

// Q4_1 block (20B): d(f16) + m(f16) + qs[16]; 20 is a multiple of 4, so both
// the half2 scale pair and qs are 4-byte aligned -> single aligned loads.
static __device__ __forceinline__ float vec_dot_q4_1_q8_1_preloaded(
    const uint8_t* __restrict__ block_ptr, const q8_1_preloaded& s) {
    const __half2 dm4 = *reinterpret_cast<const __half2*>(block_ptr);
    const float2 dm = __half22float2(dm4);

    const int* qs = reinterpret_cast<const int*>(block_ptr + 4);

    float block_sum = 0.0f;

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int qs4 = qs[j];
        block_sum += (float)(forge_dp4a(qs4 & 0x0F0F0F0F, s.q[j], 0) +
                             forge_dp4a((qs4 >> 4) & 0x0F0F0F0F, s.q[j + 4], 0));
    }

    return dm.x * s.d8 * block_sum + dm.y * s.d8 * (float)s.bsum;
}

static __device__ __forceinline__ float vec_dot_q4_1_q8_1(
    const uint8_t* __restrict__ block_ptr, const block_q8_1_gemv* __restrict__ q8_blk) {
    q8_1_preloaded s;
    load_q8_1_block(q8_blk, s);
    return vec_dot_q4_1_q8_1_preloaded(block_ptr, s);
}

__global__ void gemv_q4_1_q8_1_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                      const uint8_t* __restrict__ q_weight, float* __restrict__ out,
                                      int K, int N) {
    constexpr int BS = 20, BE = 32;
    int num_blocks_row = (K + BE - 1) / BE;
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (warp_id >= N)
        return;
    const uint8_t* row_ptr = q_weight + (size_t)warp_id * num_blocks_row * BS;
    float sum = 0.0f;
    int blocks_per_thread = (num_blocks_row + 31) / 32;
    for (int b = 0; b < blocks_per_thread; ++b) {
        int bi = b * 32 + lane;
        if (bi >= num_blocks_row)
            break;
        sum += vec_dot_q4_1_q8_1(row_ptr + (size_t)bi * BS, x_q8 + bi);
    }
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);
    if (lane == 0)
        out[warp_id] = sum;
}

void launch_gemv_q4_1_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                           cudaStream_t stream) {
    auto* x_q8 = gemv_take_x_q8(x, K, 1, stream);
    int warps_per_block = 8, threads = warps_per_block * 32;
    int grid_blocks = (N + warps_per_block - 1) / warps_per_block;
    gemv_q4_1_q8_1_kernel<<<grid_blocks, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), out, K, N);
}

__global__ void gemv_q4_1_q8_1_batch_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                            const uint8_t* __restrict__ q_weight,
                                            float* __restrict__ out, int M, int K, int N) {
    constexpr int BS = 20, BE = 32;
    int num_blocks_row = (K + BE - 1) / BE;
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    int total_warps = M * N;
    if (warp_id >= total_warps)
        return;
    int m = warp_id / N, n = warp_id % N;
    const block_q8_1_gemv* x_row = x_q8 + (size_t)m * num_blocks_row;
    const uint8_t* w_row = q_weight + (size_t)n * num_blocks_row * BS;
    float sum = 0.0f;
    int blocks_per_thread = (num_blocks_row + 31) / 32;
    for (int b = 0; b < blocks_per_thread; ++b) {
        int bi = b * 32 + lane;
        if (bi >= num_blocks_row)
            break;
        sum += vec_dot_q4_1_q8_1(w_row + (size_t)bi * BS, x_row + bi);
    }
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);
    if (lane == 0)
        out[m * N + n] = sum;
}

void launch_gemv_q4_1_q8_1_batch(const float* x, const void* q_weight, float* out, int M, int K,
                                 int N, cudaStream_t stream) {
    int k_per_row = (K + 31) / 32;
    int num_q8_blocks = M * k_per_row;
    int nb = (K + 255) / 256;
    size_t q8_bytes = (size_t)M * nb * 8 * sizeof(block_q8_1_gemv);
    void* q8_buf = scratch_pool().ensure(q8_bytes);
    auto* x_q8 = static_cast<block_q8_1_gemv*>(q8_buf);
    int q8_threads = 256, q8_blocks = (num_q8_blocks + q8_threads - 1) / q8_threads;
    quantize_q8_1_kernel<<<q8_blocks, q8_threads, 0, stream>>>(x, x_q8, K, M);
    int warps_per_block = 8, threads = warps_per_block * 32;
    int total_warps = M * N;
    int grid_blocks = (total_warps + warps_per_block - 1) / warps_per_block;
    gemv_q4_1_q8_1_batch_kernel<<<grid_blocks, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), out, M, K, N);
}

// ============================================================================
// Q8_0 GEMV (M=1 + M>1) - Q8_1 pre-quantization + dp4a (Phase 5)
// Block: d(f16,2B) + qs[32](int8) = 34 bytes, 32 elements
// Weight = qs[i] * d  (signed int8, no bias)
// ============================================================================

__global__ void gemv_q8_0_q8_1_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                      const uint8_t* __restrict__ q_weight, float* __restrict__ out,
                                      int K, int N) {
    constexpr int BS = 34, BE = 32;
    int num_blocks_row = (K + BE - 1) / BE;
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (warp_id >= N)
        return;
    const uint8_t* row_ptr = q_weight + (size_t)warp_id * num_blocks_row * BS;
    float sum = 0.0f;
    int blocks_per_thread = (num_blocks_row + 31) / 32;
    for (int b = 0; b < blocks_per_thread; ++b) {
        int bi = b * 32 + lane;
        if (bi >= num_blocks_row)
            break;
        sum += vec_dot_q8_0_q8_1(row_ptr + (size_t)bi * BS, x_q8 + bi);
    }
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);
    if (lane == 0)
        out[warp_id] = sum;
}

void launch_gemv_q8_0_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                           cudaStream_t stream) {
    // Step 1: Quantize x to Q8_1 format (or reuse the shared-x slot, B4)
    auto* x_q8 = gemv_take_x_q8(x, K, 1, stream);
    if (x_q8 == nullptr) {
        int num_q8_blocks = (K + 31) / 32;
        int nb = (K + 255) / 256;
        size_t q8_bytes = (size_t)nb * 8 * sizeof(block_q8_1_gemv);
        void* q8_buf = scratch_pool().ensure(q8_bytes);
        x_q8 = static_cast<block_q8_1_gemv*>(q8_buf);
        int q8_threads = 256, q8_blocks = (num_q8_blocks + q8_threads - 1) / q8_threads;
        quantize_q8_1_kernel<<<q8_blocks, q8_threads, 0, stream>>>(x, x_q8, K, 1);
    }

    // Step 2: Launch Q8_0 x Q8_1 GEMV kernel
    int warps_per_block = 8, threads = warps_per_block * 32;
    int grid_blocks = (N + warps_per_block - 1) / warps_per_block;
    gemv_q8_0_q8_1_kernel<<<grid_blocks, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), out, K, N);
}

// ---- Fused Q8_0 QKV GEMV (M=1 decode) ----
// Hy-MT3 (hunyuan-dense) stores Q/K/V as Q8_0. Without fusion project_qkv
// launches 3 separate GEMVs (each with its own x quantization / cache lookup).
// This kernel quantizes x ONCE and dispatches one warp per output row across
// the concatenated Q/K/V weight stacks, saving 2 launches + 2 cache lookups
// per layer per token.
__global__ void qkv_fused_q8_0_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                      const uint8_t* __restrict__ q_wq, int N_q,
                                      const uint8_t* __restrict__ q_wk, int N_k,
                                      const uint8_t* __restrict__ q_wv, int N_v,
                                      float* __restrict__ out_q, float* __restrict__ out_k,
                                      float* __restrict__ out_v, int K) {
    constexpr int BS = 34, BE = 32;
    int num_blocks_row = (K + BE - 1) / BE;
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    int total_N = N_q + N_k + N_v;
    if (warp_id >= total_N)
        return;

    const uint8_t* row_ptr;
    float* out_ptr;
    if (warp_id < N_q) {
        row_ptr = q_wq + (size_t)warp_id * num_blocks_row * BS;
        out_ptr = out_q + warp_id;
    } else if (warp_id < N_q + N_k) {
        int row = warp_id - N_q;
        row_ptr = q_wk + (size_t)row * num_blocks_row * BS;
        out_ptr = out_k + row;
    } else {
        int row = warp_id - N_q - N_k;
        row_ptr = q_wv + (size_t)row * num_blocks_row * BS;
        out_ptr = out_v + row;
    }

    float sum = 0.0f;
    int blocks_per_thread = (num_blocks_row + 31) / 32;
    for (int b = 0; b < blocks_per_thread; ++b) {
        int bi = b * 32 + lane;
        if (bi >= num_blocks_row)
            break;
        sum += vec_dot_q8_0_q8_1(row_ptr + (size_t)bi * BS, x_q8 + bi);
    }
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);
    if (lane == 0)
        *out_ptr = sum;
}

void launch_qkv_fused_q8_0(const float* x, const void* q_wq, int N_q, const void* q_wk, int N_k,
                           const void* q_wv, int N_v, float* out_q, float* out_k, float* out_v,
                           int K, cudaStream_t stream) {
    auto* x_q8 = gemv_take_x_q8(x, K, 1, stream);
    if (x_q8 == nullptr) {
        int num_q8_blocks = (K + 31) / 32;
        int nb = (K + 255) / 256;
        size_t q8_bytes = (size_t)nb * 8 * sizeof(block_q8_1_gemv);
        void* q8_buf = scratch_pool().ensure(q8_bytes);
        x_q8 = static_cast<block_q8_1_gemv*>(q8_buf);
        int q8_threads = 256, q8_blocks = (num_q8_blocks + q8_threads - 1) / q8_threads;
        quantize_q8_1_kernel<<<q8_blocks, q8_threads, 0, stream>>>(x, x_q8, K, 1);
    }
    int warps_per_block = 8, threads = warps_per_block * 32;
    int total_N = N_q + N_k + N_v;
    int grid_blocks = (total_N + warps_per_block - 1) / warps_per_block;
    qkv_fused_q8_0_kernel<<<grid_blocks, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_wq), N_q, static_cast<const uint8_t*>(q_wk), N_k,
        static_cast<const uint8_t*>(q_wv), N_v, out_q, out_k, out_v, K);
}

__global__ void gemv_q8_0_q8_1_batch_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                            const uint8_t* __restrict__ q_weight,
                                            float* __restrict__ out, int M, int K, int N) {
    constexpr int BS = 34, BE = 32;
    int num_blocks_row = (K + BE - 1) / BE;
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    int total_warps = M * N;
    if (warp_id >= total_warps)
        return;
    int m = warp_id / N, n = warp_id % N;
    const block_q8_1_gemv* x_row = x_q8 + (size_t)m * num_blocks_row;
    const uint8_t* w_row = q_weight + (size_t)n * num_blocks_row * BS;
    float sum = 0.0f;
    int blocks_per_thread = (num_blocks_row + 31) / 32;
    for (int b = 0; b < blocks_per_thread; ++b) {
        int bi = b * 32 + lane;
        if (bi >= num_blocks_row)
            break;
        sum += vec_dot_q8_0_q8_1(w_row + (size_t)bi * BS, x_row + bi);
    }
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);
    if (lane == 0)
        out[m * N + n] = sum;
}

void launch_gemv_q8_0_q8_1_batch(const float* x, const void* q_weight, float* out, int M, int K,
                                 int N, cudaStream_t stream) {
    int k_per_row = (K + 31) / 32;
    int num_q8_blocks = M * k_per_row;
    int nb = (K + 255) / 256;
    size_t q8_bytes = (size_t)M * nb * 8 * sizeof(block_q8_1_gemv);
    void* q8_buf = scratch_pool().ensure(q8_bytes);
    auto* x_q8 = static_cast<block_q8_1_gemv*>(q8_buf);
    int q8_threads = 256, q8_blocks = (num_q8_blocks + q8_threads - 1) / q8_threads;
    quantize_q8_1_kernel<<<q8_blocks, q8_threads, 0, stream>>>(x, x_q8, K, M);
    int warps_per_block = 8, threads = warps_per_block * 32;
    int total_warps = M * N;
    int grid_blocks = (total_warps + warps_per_block - 1) / warps_per_block;
    gemv_q8_0_q8_1_batch_kernel<<<grid_blocks, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), out, M, K, N);
}

// ============================================================================
// Q5_K GEMV (M=1 + M>1) - Q8_1 pre-quantization + dp4a (Phase 5)
// Block: d(f16,2B) + dmin(f16,2B) + scales[12] + qh[32] + ql[128] = 176 bytes, 256 elements
// Weight = d * scale * (low_nibble + high_bit*16) - dmin * min
// ============================================================================

// vec_dot_q5_K_q8_1 now lives in cuda_gemv_common.cuh (shared with MoE slots).
// 4 lanes cooperate on one 256-element quant block:
// K=1536 has 6 blocks, so the legacy kernel only activates 6/32 lanes and
// each lane walks all 16 sub-groups. Here 24 lanes are active and each does
// 4 sub-groups, then a two-stage shuffle reduces lanes and blocks.
__global__ void gemv_q5_k_q8_1_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                      const uint8_t* __restrict__ q_weight, float* __restrict__ out,
                                      int K, int N) {
    constexpr int BE = 256, BS = 176;
    const int num_blocks_row = (K + BE - 1) / BE;
    const int q8_stride = GEMV_QR5_K * GEMV_QI5_K / GEMV_QI8_1;
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x & 31;
    if (warp_id >= N)
        return;
    const uint8_t* row_ptr = q_weight + (size_t)warp_id * num_blocks_row * BS;
    const int g = lane & 3;    // sub-group within one K block
    const int bi = lane >> 2;  // K block index (0..7)
    float sum = 0.0f;
    if (bi < num_blocks_row) {
        const block_q8_1_gemv* row_q8 = x_q8 + (size_t)bi * q8_stride;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            sum += vec_dot_q5_K_q8_1(row_ptr, row_q8, bi, 8 * g + 2 * j);
    }
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum = (g == 0) ? sum : 0.0f;
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    if (lane == 0)
        out[warp_id] = sum;
}

void launch_gemv_q5_k_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                           cudaStream_t stream) {
    auto* x_q8 = gemv_take_x_q8(x, K, 1, stream);
    int warps_per_block = 8, threads = warps_per_block * 32;
    int grid_blocks = (N + warps_per_block - 1) / warps_per_block;
    gemv_q5_k_q8_1_kernel<<<grid_blocks, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), out, K, N);
}

__global__ void gemv_q5_k_q8_1_batch_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                            const uint8_t* __restrict__ q_weight,
                                            float* __restrict__ out, int M, int K, int N) {
    constexpr int BE = 256, BS = 176;
    int num_blocks_row = (K + BE - 1) / BE;
    const int q8_stride = GEMV_QR5_K * GEMV_QI5_K / GEMV_QI8_1;
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    int total_warps = M * N;
    if (warp_id >= total_warps)
        return;
    int m = warp_id / N, n = warp_id % N;
    const block_q8_1_gemv* x_row = x_q8 + (size_t)m * num_blocks_row * q8_stride;
    const uint8_t* w_row = q_weight + (size_t)n * num_blocks_row * BS;
    float sum = 0.0f;
    int blocks_per_thread = (num_blocks_row + 31) / 32;
    for (int b = 0; b < blocks_per_thread; ++b) {
        int bi = b * 32 + lane;
        if (bi >= num_blocks_row)
            break;
        const block_q8_1_gemv* row_q8 = x_row + (size_t)bi * q8_stride;
#pragma unroll
        for (int iqs = 0; iqs < GEMV_QI5_K; iqs += 2) {
            sum += vec_dot_q5_K_q8_1(w_row, row_q8, bi, iqs);
        }
    }
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);
    if (lane == 0)
        out[m * N + n] = sum;
}

void launch_gemv_q5_k_q8_1_batch(const float* x, const void* q_weight, float* out, int M, int K,
                                 int N, cudaStream_t stream) {
    int k_per_row = (K + 31) / 32;
    int num_q8_blocks = M * k_per_row;
    int nb = (K + 255) / 256;
    size_t q8_bytes = (size_t)M * nb * 8 * sizeof(block_q8_1_gemv);
    void* q8_buf = scratch_pool().ensure(q8_bytes);
    auto* x_q8 = static_cast<block_q8_1_gemv*>(q8_buf);
    int q8_threads = 256, q8_blocks = (num_q8_blocks + q8_threads - 1) / q8_threads;
    quantize_q8_1_kernel<<<q8_blocks, q8_threads, 0, stream>>>(x, x_q8, K, M);
    int warps_per_block = 8, threads = warps_per_block * 32;
    int total_warps = M * N;
    int grid_blocks = (total_warps + warps_per_block - 1) / warps_per_block;
    gemv_q5_k_q8_1_batch_kernel<<<grid_blocks, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), out, M, K, N);
}

// ============================================================================
// Q6_K GEMV (M=1 + M>1) - Q8_1 pre-quantization + dp4a (Phase 5)
// Block: ql[128] + qh[64] + sc[16] + d(f16,2B) = 210 bytes, 256 elements
// Weight = d * scale * (6bit_val - 32)
// ============================================================================

__global__ void gemv_q6_k_q8_1_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                      const uint8_t* __restrict__ q_weight, float* __restrict__ out,
                                      int K, int N) {
    constexpr int BE = 256, BS = 210;
    int num_blocks_row = (K + BE - 1) / BE;
    const int q8_stride = GEMV_QR6_K * GEMV_QI6_K / GEMV_QI8_1;
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (warp_id >= N)
        return;
    const uint8_t* row_ptr = q_weight + (size_t)warp_id * num_blocks_row * BS;
    float sum = 0.0f;
    // Same lane-balancing as the Q4_K GEMV: K=2048 has only 8 Q6_K blocks, so
    // the legacy block-per-lane loop used 8/32 lanes (issue-bound lm_head).
    const int tasks_per_block = GEMV_QI6_K;  // iqs step is 1
    const int total_tasks = num_blocks_row * tasks_per_block;
    for (int t = lane; t < total_tasks; t += 32) {
        int bi = t / tasks_per_block;
        int iqs = t % tasks_per_block;
        const block_q8_1_gemv* row_q8 = x_q8 + (size_t)bi * q8_stride;
        sum += vec_dot_q6_K_q8_1(row_ptr, row_q8, bi, iqs);
    }
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);
    if (lane == 0)
        out[warp_id] = sum;
}

void launch_gemv_q6_k_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                           cudaStream_t stream) {
    auto* x_q8 = gemv_take_x_q8(x, K, 1, stream);
    int warps_per_block = 8, threads = warps_per_block * 32;
    int grid_blocks = (N + warps_per_block - 1) / warps_per_block;
    gemv_q6_k_q8_1_kernel<<<grid_blocks, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), out, K, N);
}

__global__ void gemv_q6_k_q8_1_batch_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                            const uint8_t* __restrict__ q_weight,
                                            float* __restrict__ out, int M, int K, int N) {
    constexpr int BE = 256, BS = 210;
    int num_blocks_row = (K + BE - 1) / BE;
    const int q8_stride = GEMV_QR6_K * GEMV_QI6_K / GEMV_QI8_1;
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    int total_warps = M * N;
    if (warp_id >= total_warps)
        return;
    int m = warp_id / N, n = warp_id % N;
    const block_q8_1_gemv* x_row = x_q8 + (size_t)m * num_blocks_row * q8_stride;
    const uint8_t* w_row = q_weight + (size_t)n * num_blocks_row * BS;
    float sum = 0.0f;
    int blocks_per_thread = (num_blocks_row + 31) / 32;
    for (int b = 0; b < blocks_per_thread; ++b) {
        int bi = b * 32 + lane;
        if (bi >= num_blocks_row)
            break;
        const block_q8_1_gemv* row_q8 = x_row + (size_t)bi * q8_stride;
#pragma unroll
        for (int iqs = 0; iqs < GEMV_QI6_K; ++iqs) {
            sum += vec_dot_q6_K_q8_1(w_row, row_q8, bi, iqs);
        }
    }
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);
    if (lane == 0)
        out[m * N + n] = sum;
}

void launch_gemv_q6_k_q8_1_batch(const float* x, const void* q_weight, float* out, int M, int K,
                                 int N, cudaStream_t stream) {
    int k_per_row = (K + 31) / 32;
    int num_q8_blocks = M * k_per_row;
    int nb = (K + 255) / 256;
    size_t q8_bytes = (size_t)M * nb * 8 * sizeof(block_q8_1_gemv);
    void* q8_buf = scratch_pool().ensure(q8_bytes);
    auto* x_q8 = static_cast<block_q8_1_gemv*>(q8_buf);
    int q8_threads = 256, q8_blocks = (num_q8_blocks + q8_threads - 1) / q8_threads;
    quantize_q8_1_kernel<<<q8_blocks, q8_threads, 0, stream>>>(x, x_q8, K, M);
    int warps_per_block = 8, threads = warps_per_block * 32;
    int total_warps = M * N;
    int grid_blocks = (total_warps + warps_per_block - 1) / warps_per_block;
    gemv_q6_k_q8_1_batch_kernel<<<grid_blocks, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), out, M, K, N);
}

// ============================================================================
// Output Proj Q6_K (M=1 decode lm_head) - Q8_1 + dp4a, 2 rows per warp
// ============================================================================
// Same numerics/accumulation order as gemv_q6_k_q8_1_kernel (bit-identical
// per row), but each warp handles two output rows so the scattered Q8_1
// activation loads (u[2] + d8[2] per iqs step) are amortized across both rows;
// measured 160 -> 168 GB/s on a 152064x3584 Q6_K head. Replaces the scalar
// cooperative output_proj_q6_k kernel on the imperative decode path, which
// dequantizes each weight element in FP32 and reached only ~129 GB/s.
constexpr int kQ6KHeadRowsPerWarp = 2;

__global__ void output_proj_q6_k_q8_1_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                             const uint8_t* __restrict__ q_weight,
                                             float* __restrict__ out, int K, int N) {
    constexpr int BE = 256, BS = 210;
    constexpr int ROWS = kQ6KHeadRowsPerWarp;
    constexpr int QR = 2, QI = 32;
    const int num_blocks_row = (K + BE - 1) / BE;
    const int q8_stride = QR * QI / GEMV_QI8_1;  // 8 Q8_1 blocks per Q6_K block
    const int lane = threadIdx.x % 32;          // lane == iqs task
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int first_row = warp_id * ROWS;
    if (first_row >= N)
        return;

    const int iqs = lane;
    const int bq8_offset = 2 * QR * (iqs / (QI / 2)) + (iqs % (QI / 2)) / (QI / 4);
    const int scale_offset = (QI / 4) * (iqs / (QI / 2)) + (iqs % (QI / 2)) / (QI / 8);
    const int vh_shift = 2 * ((iqs % (QI / 2)) / (QI / 4));
    const int vh_idx = (QI / 4) * (iqs / (QI / 2)) + iqs % (QI / 4);
    const int q8_word = iqs % GEMV_QI8_1;

    const size_t row_bytes = (size_t)num_blocks_row * BS;
    int nrows = N - first_row;
    if (nrows > ROWS)
        nrows = ROWS;
    const uint8_t* rows[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
        rows[r] = q_weight + (size_t)(first_row + (r < nrows ? r : 0)) * row_bytes;

    float sums[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
        sums[r] = 0.0f;

    for (int bi = 0; bi < num_blocks_row; ++bi) {
        const block_q8_1_gemv* row_q8 = x_q8 + (size_t)bi * q8_stride;
        int u[QR];
        float d8[QR];
#pragma unroll
        for (int i = 0; i < QR; ++i) {
            u[i] = get_int_b4(row_q8[bq8_offset + 2 * i].qs, q8_word);
            d8[i] = row_q8[bq8_offset + 2 * i].ds.x;
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            if (r >= nrows)
                break;
            const uint8_t* bq6_K = rows[r] + (size_t)bi * BS;
            const int vl = get_int_b2(bq6_K, iqs);
            const int vh = get_int_b2(bq6_K + 128, vh_idx) >> vh_shift;
            uint16_t d_bits;
            memcpy(&d_bits, bq6_K + 208, 2);
            const float d = __half2float(reinterpret_cast<const __half&>(d_bits));
            const int8_t* scales = reinterpret_cast<const int8_t*>(bq6_K + 192) + scale_offset;
            float sumf = 0.0f;
#pragma unroll
            for (int i = 0; i < QR; ++i) {
                const int sc = scales[4 * i];
                const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
                const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
                const int vi = __vsubss4((vil | vih), 0x20202020);
                sumf += d8[i] * (forge_dp4a(vi, u[i], 0) * sc);
            }
            sums[r] += d * sumf;
        }
    }

#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        if (r >= nrows)
            break;
        float s = sums[r];
        s += __shfl_down_sync(0xFFFFFFFF, s, 16);
        s += __shfl_down_sync(0xFFFFFFFF, s, 8);
        s += __shfl_down_sync(0xFFFFFFFF, s, 4);
        s += __shfl_down_sync(0xFFFFFFFF, s, 2);
        s += __shfl_down_sync(0xFFFFFFFF, s, 1);
        if (lane == 0)
            out[first_row + r] = s;
    }
}

void launch_output_proj_q6_k_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                                  cudaStream_t stream) {
    stream = ::forge::cuda::route(stream);
    if (K % 256 != 0) {
        // Q6_K weights are stored in 256-element super-blocks; the canonical
        // GEMV handles any row geometry that does exist.
        launch_gemv_q6_k_q8_1(x, q_weight, out, K, N, stream);
        return;
    }
    auto* x_q8 = gemv_take_x_q8(x, K, 1, stream);
    const int warps = (N + kQ6KHeadRowsPerWarp - 1) / kQ6KHeadRowsPerWarp;
    constexpr int warps_per_block = 8;
    const int blocks = (warps + warps_per_block - 1) / warps_per_block;
    output_proj_q6_k_q8_1_kernel<<<blocks, warps_per_block * 32, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), out, K, N);
}

// ============================================================================
// Q5_0 GEMV - Q8_1 pre-quantization (32 elem/block, 22 bytes)
// vec_dot_q5_0_q8_1 lives in cuda_gemv_common.cuh (shared with the MoE kernel).
// ============================================================================

__global__ void gemv_q5_0_q8_1_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                      const uint8_t* __restrict__ q_weight, float* __restrict__ out,
                                      int K, int N) {
    constexpr int BS = 22, BE = 32;
    int num_blocks_row = (K + BE - 1) / BE;
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (warp_id >= N)
        return;
    const uint8_t* row_ptr = q_weight + (size_t)warp_id * num_blocks_row * BS;
    float sum = 0.0f;
    int blocks_per_thread = (num_blocks_row + 31) / 32;
    for (int b = 0; b < blocks_per_thread; ++b) {
        int bi = b * 32 + lane;
        if (bi >= num_blocks_row)
            break;
        sum += vec_dot_q5_0_q8_1(row_ptr + (size_t)bi * BS, x_q8 + bi);
    }
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);
    if (lane == 0)
        out[warp_id] = sum;
}

void launch_gemv_q5_0_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                           cudaStream_t stream) {
    auto* x_q8 = gemv_take_x_q8(x, K, 1, stream);
    int warps_per_block = 8, threads = warps_per_block * 32;
    int grid_blocks = (N + warps_per_block - 1) / warps_per_block;
    gemv_q5_0_q8_1_kernel<<<grid_blocks, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), out, K, N);
}

__global__ void gemv_q5_0_q8_1_batch_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                            const uint8_t* __restrict__ q_weight,
                                            float* __restrict__ out, int M, int K, int N) {
    constexpr int BS = 22, BE = 32;
    int num_blocks_row = (K + BE - 1) / BE;
    // quantize_q8_1_kernel writes rows with PADDED 256-element groups (8
    // sub-blocks each), so the row stride is ceil(K/256)*8 blocks -- NOT the
    // compact K/32. The two differ whenever K % 256 != 0 (e.g. GLM-4.6 FFN
    // down: K = 13696), and using the compact count here shifted every row
    // after the first, corrupting M>1 prefill while M=1 (single-row buffer)
    // stayed correct.
    int q8_row_stride = ((K + 255) / 256) * 8;
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    int total_warps = M * N;
    if (warp_id >= total_warps)
        return;
    int m = warp_id / N, n = warp_id % N;
    const block_q8_1_gemv* x_row = x_q8 + (size_t)m * q8_row_stride;
    const uint8_t* w_row = q_weight + (size_t)n * num_blocks_row * BS;
    float sum = 0.0f;
    int blocks_per_thread = (num_blocks_row + 31) / 32;
    for (int b = 0; b < blocks_per_thread; ++b) {
        int bi = b * 32 + lane;
        if (bi >= num_blocks_row)
            break;
        sum += vec_dot_q5_0_q8_1(w_row + (size_t)bi * BS, x_row + bi);
    }
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);
    if (lane == 0)
        out[m * N + n] = sum;
}

void launch_gemv_q5_0_q8_1_batch(const float* x, const void* q_weight, float* out, int M, int K,
                                 int N, cudaStream_t stream) {
    int k_per_row = (K + 31) / 32;
    int num_q8_blocks = M * k_per_row;
    int nb = (K + 255) / 256;
    size_t q8_bytes = (size_t)M * nb * 8 * sizeof(block_q8_1_gemv);
    void* q8_buf = scratch_pool().ensure(q8_bytes);
    auto* x_q8 = static_cast<block_q8_1_gemv*>(q8_buf);
    int q8_threads = 256, q8_blocks = (num_q8_blocks + q8_threads - 1) / q8_threads;
    quantize_q8_1_kernel<<<q8_blocks, q8_threads, 0, stream>>>(x, x_q8, K, M);
    int warps_per_block = 8, threads = warps_per_block * 32;
    int total_warps = M * N;
    int grid_blocks = (total_warps + warps_per_block - 1) / warps_per_block;
    gemv_q5_0_q8_1_batch_kernel<<<grid_blocks, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), out, M, K, N);
}

// ============================================================================
// Q5_1 GEMV - Q8_1 pre-quantization (32 elem/block, 24 bytes)
// ============================================================================

static __device__ __forceinline__ float vec_dot_q5_1_q8_1(
    const uint8_t* __restrict__ block_ptr, const block_q8_1_gemv* __restrict__ q8_blk) {
    float d = __half2float(reinterpret_cast<const __half&>(*(const uint16_t*)block_ptr));
    float m = __half2float(reinterpret_cast<const __half&>(*(const uint16_t*)(block_ptr + 2)));
    float d8 = q8_blk->ds.x;

    uint32_t qh;
    memcpy(&qh, block_ptr + 4, 4);
    const uint8_t* qs = block_ptr + 8;
    const int8_t* q8 = reinterpret_cast<const int8_t*>(q8_blk->qs);

    float sum = 0.0f, sum_q8 = 0.0f;
    for (int i = 0; i < 16; ++i) {
        int x0 = (qs[i] & 0x0F) | (((qh >> i) & 1) << 4);
        int x1 = (qs[i] >> 4) | (((qh >> (i + 16)) & 1) << 4);
        sum += (float)x0 * (float)q8[i] + (float)x1 * (float)q8[i + 16];
        sum_q8 += (float)q8[i] + (float)q8[i + 16];
    }
    return d * d8 * sum + m * d8 * sum_q8;
}

__global__ void gemv_q5_1_q8_1_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                      const uint8_t* __restrict__ q_weight, float* __restrict__ out,
                                      int K, int N) {
    constexpr int BS = 24, BE = 32;
    int num_blocks_row = (K + BE - 1) / BE;
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (warp_id >= N)
        return;
    const uint8_t* row_ptr = q_weight + (size_t)warp_id * num_blocks_row * BS;
    float sum = 0.0f;
    int blocks_per_thread = (num_blocks_row + 31) / 32;
    for (int b = 0; b < blocks_per_thread; ++b) {
        int bi = b * 32 + lane;
        if (bi >= num_blocks_row)
            break;
        sum += vec_dot_q5_1_q8_1(row_ptr + (size_t)bi * BS, x_q8 + bi);
    }
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);
    if (lane == 0)
        out[warp_id] = sum;
}

void launch_gemv_q5_1_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                           cudaStream_t stream) {
    auto* x_q8 = gemv_take_x_q8(x, K, 1, stream);
    int warps_per_block = 8, threads = warps_per_block * 32;
    int grid_blocks = (N + warps_per_block - 1) / warps_per_block;
    gemv_q5_1_q8_1_kernel<<<grid_blocks, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), out, K, N);
}

__global__ void gemv_q5_1_q8_1_batch_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                            const uint8_t* __restrict__ q_weight,
                                            float* __restrict__ out, int M, int K, int N) {
    constexpr int BS = 24, BE = 32;
    int num_blocks_row = (K + BE - 1) / BE;
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    int total_warps = M * N;
    if (warp_id >= total_warps)
        return;
    int m = warp_id / N, n = warp_id % N;
    const block_q8_1_gemv* x_row = x_q8 + (size_t)m * num_blocks_row;
    const uint8_t* w_row = q_weight + (size_t)n * num_blocks_row * BS;
    float sum = 0.0f;
    int blocks_per_thread = (num_blocks_row + 31) / 32;
    for (int b = 0; b < blocks_per_thread; ++b) {
        int bi = b * 32 + lane;
        if (bi >= num_blocks_row)
            break;
        sum += vec_dot_q5_1_q8_1(w_row + (size_t)bi * BS, x_row + bi);
    }
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);
    if (lane == 0)
        out[m * N + n] = sum;
}

void launch_gemv_q5_1_q8_1_batch(const float* x, const void* q_weight, float* out, int M, int K,
                                 int N, cudaStream_t stream) {
    int k_per_row = (K + 31) / 32;
    int num_q8_blocks = M * k_per_row;
    int nb = (K + 255) / 256;
    size_t q8_bytes = (size_t)M * nb * 8 * sizeof(block_q8_1_gemv);
    void* q8_buf = scratch_pool().ensure(q8_bytes);
    auto* x_q8 = static_cast<block_q8_1_gemv*>(q8_buf);
    int q8_threads = 256, q8_blocks = (num_q8_blocks + q8_threads - 1) / q8_threads;
    quantize_q8_1_kernel<<<q8_blocks, q8_threads, 0, stream>>>(x, x_q8, K, M);
    int warps_per_block = 8, threads = warps_per_block * 32;
    int total_warps = M * N;
    int grid_blocks = (total_warps + warps_per_block - 1) / warps_per_block;
    gemv_q5_1_q8_1_batch_kernel<<<grid_blocks, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), out, M, K, N);
}

// ============================================================================
// IQ4_NL GEMV - Q8_1 + table lookup (32 elem/block, 18 bytes)
// ============================================================================

__global__ void gemv_iq4_nl_q8_1_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                        const uint8_t* __restrict__ q_weight,
                                        float* __restrict__ out, int K, int N) {
    constexpr int BS = 18, BE = 32;
    int num_blocks_row = (K + BE - 1) / BE;
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (warp_id >= N)
        return;
    const uint8_t* row_ptr = q_weight + (size_t)warp_id * num_blocks_row * BS;
    float sum = 0.0f;
    int blocks_per_thread = (num_blocks_row + 31) / 32;
    for (int b = 0; b < blocks_per_thread; ++b) {
        int bi = b * 32 + lane;
        if (bi >= num_blocks_row)
            break;
        sum += vec_dot_iq4_nl_q8_1(row_ptr + (size_t)bi * BS, x_q8 + bi);
    }
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);
    if (lane == 0)
        out[warp_id] = sum;
}

void launch_gemv_iq4_nl_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                             cudaStream_t stream) {
    ensure_gemv_iq_tables();
    auto* x_q8 = gemv_take_x_q8(x, K, 1, stream);
    int warps_per_block = 8, threads = warps_per_block * 32;
    int grid_blocks = (N + warps_per_block - 1) / warps_per_block;
    gemv_iq4_nl_q8_1_kernel<<<grid_blocks, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), out, K, N);
}

__global__ void gemv_iq4_nl_q8_1_batch_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                              const uint8_t* __restrict__ q_weight,
                                              float* __restrict__ out, int M, int K, int N) {
    constexpr int BS = 18, BE = 32;
    int num_blocks_row = (K + BE - 1) / BE;
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    int total_warps = M * N;
    if (warp_id >= total_warps)
        return;
    int m = warp_id / N, n = warp_id % N;
    const block_q8_1_gemv* x_row = x_q8 + (size_t)m * num_blocks_row;
    const uint8_t* w_row = q_weight + (size_t)n * num_blocks_row * BS;
    float sum = 0.0f;
    int blocks_per_thread = (num_blocks_row + 31) / 32;
    for (int b = 0; b < blocks_per_thread; ++b) {
        int bi = b * 32 + lane;
        if (bi >= num_blocks_row)
            break;
        sum += vec_dot_iq4_nl_q8_1(w_row + (size_t)bi * BS, x_row + bi);
    }
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);
    if (lane == 0)
        out[m * N + n] = sum;
}

void launch_gemv_iq4_nl_q8_1_batch(const float* x, const void* q_weight, float* out, int M, int K,
                                   int N, cudaStream_t stream) {
    ensure_gemv_iq_tables();
    int k_per_row = (K + 31) / 32;
    int num_q8_blocks = M * k_per_row;
    int nb = (K + 255) / 256;
    size_t q8_bytes = (size_t)M * nb * 8 * sizeof(block_q8_1_gemv);
    void* q8_buf = scratch_pool().ensure(q8_bytes);
    auto* x_q8 = static_cast<block_q8_1_gemv*>(q8_buf);
    int q8_threads = 256, q8_blocks = (num_q8_blocks + q8_threads - 1) / q8_threads;
    quantize_q8_1_kernel<<<q8_blocks, q8_threads, 0, stream>>>(x, x_q8, K, M);
    int warps_per_block = 8, threads = warps_per_block * 32;
    int total_warps = M * N;
    int grid_blocks = (total_warps + warps_per_block - 1) / warps_per_block;
    gemv_iq4_nl_q8_1_batch_kernel<<<grid_blocks, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), out, M, K, N);
}

// ============================================================================
// IQ4_XS GEMV - Q8_1 + table lookup (256 elem/block, 136 bytes)
// Block layout (llama.cpp compatible, matches cpu dequantize_iq4_xs_row):
//   [0..1]  d   (fp16)         master scale
//   [2..3]  h   (uint16)       8 sub-block 2-bit high parts of the 6-bit scale
//   [4..7]  scales_l (4B)      8 sub-blocks, 4 bits each (2 sub-blocks / byte)
//   [8..135] qs (128B)         256 4-bit weights (8 sub-blocks x 32)
//   Sub-block g 6-bit scale = ((scales_l[g/2] >> ((g&1)*4)) & 0xf) | (((h>>(2*g))&3)<<4)
//   Each sub-block (32 elements) dot-products against its own Q8_1 block.
// ============================================================================

static __device__ __forceinline__ float vec_dot_iq4_xs_q8_1(
    const uint8_t* __restrict__ block_ptr, const block_q8_1_gemv* __restrict__ q8_base) {
    float d = __half2float(reinterpret_cast<const __half&>(*(const uint16_t*)block_ptr));
    uint16_t h = *(const uint16_t*)(block_ptr + 2);
    const uint8_t* scales_l = block_ptr + 4;
    const uint8_t* qs = block_ptr + 8;

    float acc = 0.0f;
    for (int g = 0; g < 8; ++g) {
        int hidx = 2 * g;  // scales_h >> 2*ib, matches llama.cpp (shifts 0,2,4,...,14)
        int hbits = (h >> hidx) & 0x3;
        uint8_t ls_byte = scales_l[g / 2];
        int ls_low = (g & 1) ? (ls_byte >> 4) : (ls_byte & 0xf);
        int ls6 = ls_low | (hbits << 4);  // 6-bit signed sub-block scale
        float d_s = d * (float)(ls6 - 32);

        const int* qs_g = (const int*)(qs + (size_t)g * 16);  // 32 4-bit weights (16B)
        const block_q8_1_gemv* q8b = q8_base + g;             // its Q8_1 block (32 int8)
        const int* q8i = (const int*)q8b->qs;
        float d8 = q8b->ds.x;

        int dot = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int2 v = get_int_from_table_16(qs_g[j], c_kvalues_iq4nl);
            dot = forge_dp4a(v.x, q8i[j], dot);
            dot = forge_dp4a(v.y, q8i[j + 4], dot);
        }
        acc += d_s * d8 * (float)dot;
    }
    return acc;
}

// MoE DT 泛型内核用的 iq4_xs 适配形式: 子块级 (kbx=超块索引 0..7, iqs=32 元素
// 子块 0..7)。数值与上面的整块形式逐位一致 (同一 scale/表格语义)。
static __device__ __forceinline__ float vec_dot_iq4_xs_q8_1_moe(
    const void* __restrict__ vbq, const block_q8_1_gemv* __restrict__ bq8_1, const int& kbx,
    const int& iqs) {
    const uint8_t* block_ptr = (const uint8_t*)vbq + kbx * 136;
    float d = __half2float(reinterpret_cast<const __half&>(*(const uint16_t*)block_ptr));
    uint16_t h = *(const uint16_t*)(block_ptr + 2);
    const uint8_t* scales_l = block_ptr + 4;
    const uint8_t* qs = block_ptr + 8;

    int g = iqs;
    int hbits = (h >> (2 * g)) & 0x3;
    uint8_t ls_byte = scales_l[g / 2];
    int ls_low = (g & 1) ? (ls_byte >> 4) : (ls_byte & 0xf);
    int ls6 = ls_low | (hbits << 4);

    const int* qs_g = (const int*)(qs + (size_t)g * 16);
    const block_q8_1_gemv* q8b = bq8_1 + g;  // row_q8 已定位到本超块的 8 个子块
    const int* q8i = (const int*)q8b->qs;
    float d8 = q8b->ds.x;

    int dot = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int2 v = get_int_from_table_16(qs_g[j], c_kvalues_iq4nl);
        dot = forge_dp4a(v.x, q8i[j], dot);
        dot = forge_dp4a(v.y, q8i[j + 4], dot);
    }
    return d * (float)(ls6 - 32) * d8 * (float)dot;
}

__global__ void gemv_iq4_xs_q8_1_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                        const uint8_t* __restrict__ q_weight,
                                        float* __restrict__ out, int K, int N) {
    constexpr int BS = 136, BE = 256;
    int num_blocks_row = (K + BE - 1) / BE;
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (warp_id >= N)
        return;
    const uint8_t* row_ptr = q_weight + (size_t)warp_id * num_blocks_row * BS;
    float sum = 0.0f;
    int blocks_per_thread = (num_blocks_row + 31) / 32;
    for (int b = 0; b < blocks_per_thread; ++b) {
        int bi = b * 32 + lane;
        if (bi >= num_blocks_row)
            break;
        sum += vec_dot_iq4_xs_q8_1(row_ptr + (size_t)bi * BS, x_q8 + bi * 8);
    }
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);
    if (lane == 0)
        out[warp_id] = sum;
}

void launch_gemv_iq4_xs_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                             cudaStream_t stream) {
    ensure_gemv_iq_tables();
    auto* x_q8 = gemv_take_x_q8(x, K, 1, stream);
    int warps_per_block = 8, threads = warps_per_block * 32;
    int grid_blocks = (N + warps_per_block - 1) / warps_per_block;
    gemv_iq4_xs_q8_1_kernel<<<grid_blocks, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), out, K, N);
}

__global__ void gemv_iq4_xs_q8_1_batch_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                              const uint8_t* __restrict__ q_weight,
                                              float* __restrict__ out, int M, int K, int N) {
    constexpr int BS = 136, BE = 256;
    int num_blocks_row = (K + BE - 1) / BE;
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    int total_warps = M * N;
    if (warp_id >= total_warps)
        return;
    int m = warp_id / N, n = warp_id % N;
    const block_q8_1_gemv* x_row = x_q8 + (size_t)m * num_blocks_row * 8;
    const uint8_t* w_row = q_weight + (size_t)n * num_blocks_row * BS;
    float sum = 0.0f;
    int blocks_per_thread = (num_blocks_row + 31) / 32;
    for (int b = 0; b < blocks_per_thread; ++b) {
        int bi = b * 32 + lane;
        if (bi >= num_blocks_row)
            break;
        sum += vec_dot_iq4_xs_q8_1(w_row + (size_t)bi * BS, x_row + bi * 8);
    }
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);
    if (lane == 0)
        out[m * N + n] = sum;
}

void launch_gemv_iq4_xs_q8_1_batch(const float* x, const void* q_weight, float* out, int M, int K,
                                   int N, cudaStream_t stream) {
    ensure_gemv_iq_tables();
    int k_per_row = (K + 31) / 32;
    int num_q8_blocks = M * k_per_row;
    int nb = (K + 255) / 256;
    size_t q8_bytes = (size_t)M * nb * 8 * sizeof(block_q8_1_gemv);
    void* q8_buf = scratch_pool().ensure(q8_bytes);
    auto* x_q8 = static_cast<block_q8_1_gemv*>(q8_buf);
    int q8_threads = 256, q8_blocks = (num_q8_blocks + q8_threads - 1) / q8_threads;
    quantize_q8_1_kernel<<<q8_blocks, q8_threads, 0, stream>>>(x, x_q8, K, M);
    int warps_per_block = 8, threads = warps_per_block * 32;
    int total_warps = M * N;
    int grid_blocks = (total_warps + warps_per_block - 1) / warps_per_block;
    gemv_iq4_xs_q8_1_batch_kernel<<<grid_blocks, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), out, M, K, N);
}

// ============================================================================
// IQ2_XXS GEMV - Q8_1 + 2-bit table lookup (256 elem/block, 66 bytes)
// ============================================================================

static __device__ __forceinline__ float vec_dot_iq2_xxs_q8_1(
    const void* __restrict__ vbq, const block_q8_1_gemv* __restrict__ bq8_1, const int& kbx,
    const int& iqs, const uint64_t* __restrict__ grid) {
    const uint8_t* bq2 = (const uint8_t*)vbq + kbx * 66;

    const int q2 = get_int_b2(bq2 + 2, iqs);
    const uint8_t* aux8 = (const uint8_t*)&q2;
    const uint32_t aux32 = get_int_b2(bq2 + 2, iqs + 1);

    int sumi = 0;
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += 2) {
        const uint2 grid_pos = ((const uint2*)grid)[aux8[k0 / 2]];
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));

        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid0 = __vsub4(grid_pos.x ^ signs0, signs0);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 0);
        sumi = forge_dp4a(grid0, u0, sumi);

        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid1 = __vsub4(grid_pos.y ^ signs1, signs1);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 1);
        sumi = forge_dp4a(grid1, u1, sumi);
    }

    const int ls = aux32 >> 27 | 1;
    sumi = sumi * ls / 8;
    const float d =
        __half2float(reinterpret_cast<const __half&>(*(const uint16_t*)bq2)) * bq8_1[iqs / 2].ds.x;
    return d * sumi;
}

__global__ void gemv_iq2_xxs_q8_1_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                         const uint8_t* __restrict__ q_weight,
                                         float* __restrict__ out, int K, int N) {
    constexpr int BE = 256, BS = 66;
    int num_blocks_row = (K + BE - 1) / BE;
    const int q8_stride = 8;
    // Data-dependent (divergent) grid lookup: __constant__ serializes a warp's
    // 32 distinct addresses, so stage the 2KB table in shared memory first.
    // Must run before the early return to keep __syncthreads uniform.
    __shared__ uint64_t s_iq2xxs_grid[256];
    for (int t = threadIdx.x; t < 256; t += blockDim.x)
        s_iq2xxs_grid[t] = d_iq2xxs_grid[t];
    __syncthreads();

    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (warp_id >= N)
        return;
    const uint8_t* row_ptr = q_weight + (size_t)warp_id * num_blocks_row * BS;
    float sum = 0.0f;
    // 8 vec_dot tasks per super-block (iqs = 0,2,..,14). Spread them over the
    // warp as (bi, iqs): the 8 tasks of one block land on adjacent lanes so the
    // block's 66 bytes are read in coalesced chunks. The old lane-per-block map
    // put adjacent lanes 66B apart (~30 GB/s measured).
    const int total_tasks = num_blocks_row * 8;
    for (int t = lane; t < total_tasks; t += 32) {
        const int bi = t >> 3;
        const int iqs = (t & 7) * 2;
        const block_q8_1_gemv* row_q8 = x_q8 + (size_t)bi * q8_stride;
        sum += vec_dot_iq2_xxs_q8_1(row_ptr, row_q8, bi, iqs, s_iq2xxs_grid);
    }
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);
    if (lane == 0)
        out[warp_id] = sum;
}

void launch_gemv_iq2_xxs_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                              cudaStream_t stream) {
    ensure_gemv_iq_tables();
    auto* x_q8 = gemv_take_x_q8(x, K, 1, stream);
    int warps_per_block = 8, threads = warps_per_block * 32;
    int grid_blocks = (N + warps_per_block - 1) / warps_per_block;
    gemv_iq2_xxs_q8_1_kernel<<<grid_blocks, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), out, K, N);
}

__global__ void gemv_iq2_xxs_q8_1_batch_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                               const uint8_t* __restrict__ q_weight,
                                               float* __restrict__ out, int M, int K, int N) {
    constexpr int BE = 256, BS = 66, QI = 16;
    int num_blocks_row = (K + BE - 1) / BE;
    const int q8_stride = 8;
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    int total_warps = M * N;
    if (warp_id >= total_warps)
        return;
    int m = warp_id / N, n = warp_id % N;
    const block_q8_1_gemv* x_row = x_q8 + (size_t)m * num_blocks_row * q8_stride;
    const uint8_t* w_row = q_weight + (size_t)n * num_blocks_row * BS;
    float sum = 0.0f;
    int blocks_per_thread = (num_blocks_row + 31) / 32;
    for (int b = 0; b < blocks_per_thread; ++b) {
        int bi = b * 32 + lane;
        if (bi >= num_blocks_row)
            break;
        const block_q8_1_gemv* row_q8 = x_row + (size_t)bi * q8_stride;
#pragma unroll
        for (int iqs = 0; iqs < QI; iqs += 2) {
            sum += vec_dot_iq2_xxs_q8_1(w_row, row_q8, bi, iqs, d_iq2xxs_grid);
        }
    }
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);
    if (lane == 0)
        out[m * N + n] = sum;
}

void launch_gemv_iq2_xxs_q8_1_batch(const float* x, const void* q_weight, float* out, int M, int K,
                                    int N, cudaStream_t stream) {
    ensure_gemv_iq_tables();
    int k_per_row = (K + 31) / 32;
    int num_q8_blocks = M * k_per_row;
    int nb = (K + 255) / 256;
    size_t q8_bytes = (size_t)M * nb * 8 * sizeof(block_q8_1_gemv);
    void* q8_buf = scratch_pool().ensure(q8_bytes);
    auto* x_q8 = static_cast<block_q8_1_gemv*>(q8_buf);
    int q8_threads = 256, q8_blocks = (num_q8_blocks + q8_threads - 1) / q8_threads;
    quantize_q8_1_kernel<<<q8_blocks, q8_threads, 0, stream>>>(x, x_q8, K, M);
    int warps_per_block = 8, threads = warps_per_block * 32;
    int total_warps = M * N;
    int grid_blocks = (total_warps + warps_per_block - 1) / warps_per_block;
    gemv_iq2_xxs_q8_1_batch_kernel<<<grid_blocks, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), out, M, K, N);
}

// ============================================================================
// IQ2_S GEMV - Q8_1 + 2-bit table lookup (256 elem/block, 82 bytes)
// ============================================================================

static __device__ __forceinline__ float vec_dot_iq2_s_q8_1(
    const void* __restrict__ vbq, const block_q8_1_gemv* __restrict__ bq8_1, const int& kbx,
    const int& iqs, const uint64_t* __restrict__ grid) {
    const uint8_t* bq2 = (const uint8_t*)vbq + kbx * 82;

    const int qs_packed = get_int_b2(bq2 + 2, iqs / 2);
    const uint8_t* qs = (const uint8_t*)&qs_packed;
    const int qh = bq2[2 + 64 + iqs / 2];

    const int signs_packed = get_int_b2(bq2 + 2, GEMV_QK_K / 32 + iqs / 2);
    const uint8_t* signs_packed_8 = (const uint8_t*)&signs_packed;

    const int ls0 = bq2[2 + 72 + iqs / 2] & 0x0F;
    const int ls1 = bq2[2 + 72 + iqs / 2] >> 4;

    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int* grid_pos = (const int*)(grid + (qs[l0 / 2] | ((qh << (8 - l0)) & 0x300)));

        const int signs0 = __vcmpne4(
            ((signs_packed_8[l0 / 2] & 0x03) << 7) | ((signs_packed_8[l0 / 2] & 0x0C) << 21), 0);
        const int signs1 = __vcmpne4(
            ((signs_packed_8[l0 / 2] & 0x30) << 3) | ((signs_packed_8[l0 / 2] & 0xC0) << 17), 0);

        const int grid_l = __vsub4(grid_pos[0] ^ signs0, signs0);
        const int grid_h = __vsub4(grid_pos[1] ^ signs1, signs1);

        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);

        if (l0 < 4) {
            sumi0 = forge_dp4a(grid_l, u0, sumi0);
            sumi0 = forge_dp4a(grid_h, u1, sumi0);
        } else {
            sumi1 = forge_dp4a(grid_l, u0, sumi1);
            sumi1 = forge_dp4a(grid_h, u1, sumi1);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;

    const float d =
        __half2float(reinterpret_cast<const __half&>(*(const uint16_t*)bq2)) * bq8_1[iqs / 2].ds.x;
    return d * sumi;
}

__global__ void gemv_iq2_s_q8_1_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                       const uint8_t* __restrict__ q_weight,
                                       float* __restrict__ out, int K, int N) {
    constexpr int BE = 256, BS = 82;
    int num_blocks_row = (K + BE - 1) / BE;
    const int q8_stride = 8;
    // Data-dependent (divergent) grid lookup: __constant__ serializes a warp's
    // 32 distinct addresses, so stage the 8KB table in shared memory first.
    // Must run before the early return to keep __syncthreads uniform.
    __shared__ uint64_t s_iq2s_grid[1024];
    for (int t = threadIdx.x; t < 1024; t += blockDim.x)
        s_iq2s_grid[t] = d_iq2s_grid[t];
    __syncthreads();

    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (warp_id >= N)
        return;
    const uint8_t* row_ptr = q_weight + (size_t)warp_id * num_blocks_row * BS;
    float sum = 0.0f;
    // 8 vec_dot tasks per super-block (iqs = 0,2,..,14). Spread them over the
    // warp as (bi, iqs): the 8 tasks of one block land on adjacent lanes so the
    // block's 82 bytes are read in coalesced chunks. The old lane-per-block map
    // put adjacent lanes 82B apart (~15 GB/s measured on the 4050).
    const int total_tasks = num_blocks_row * 8;
    for (int t = lane; t < total_tasks; t += 32) {
        const int bi = t >> 3;
        const int iqs = (t & 7) * 2;
        const block_q8_1_gemv* row_q8 = x_q8 + (size_t)bi * q8_stride;
        sum += vec_dot_iq2_s_q8_1(row_ptr, row_q8, bi, iqs, s_iq2s_grid);
    }
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);
    if (lane == 0)
        out[warp_id] = sum;
}

void launch_gemv_iq2_s_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                            cudaStream_t stream) {
    ensure_gemv_iq_tables();
    auto* x_q8 = gemv_take_x_q8(x, K, 1, stream);
    int warps_per_block = 8, threads = warps_per_block * 32;
    int grid_blocks = (N + warps_per_block - 1) / warps_per_block;
    gemv_iq2_s_q8_1_kernel<<<grid_blocks, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), out, K, N);
}

__global__ void gemv_iq2_s_q8_1_batch_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                             const uint8_t* __restrict__ q_weight,
                                             float* __restrict__ out, int M, int K, int N) {
    constexpr int BE = 256, BS = 82, QI = 16;
    int num_blocks_row = (K + BE - 1) / BE;
    const int q8_stride = 8;
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    int total_warps = M * N;
    if (warp_id >= total_warps)
        return;
    int m = warp_id / N, n = warp_id % N;
    const block_q8_1_gemv* x_row = x_q8 + (size_t)m * num_blocks_row * q8_stride;
    const uint8_t* w_row = q_weight + (size_t)n * num_blocks_row * BS;
    float sum = 0.0f;
    int blocks_per_thread = (num_blocks_row + 31) / 32;
    for (int b = 0; b < blocks_per_thread; ++b) {
        int bi = b * 32 + lane;
        if (bi >= num_blocks_row)
            break;
        const block_q8_1_gemv* row_q8 = x_row + (size_t)bi * q8_stride;
#pragma unroll
        for (int iqs = 0; iqs < QI; iqs += 2) {
            sum += vec_dot_iq2_s_q8_1(w_row, row_q8, bi, iqs, d_iq2s_grid);
        }
    }
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);
    if (lane == 0)
        out[m * N + n] = sum;
}

void launch_gemv_iq2_s_q8_1_batch(const float* x, const void* q_weight, float* out, int M, int K,
                                  int N, cudaStream_t stream) {
    ensure_gemv_iq_tables();
    int k_per_row = (K + 31) / 32;
    int num_q8_blocks = M * k_per_row;
    int nb = (K + 255) / 256;
    size_t q8_bytes = (size_t)M * nb * 8 * sizeof(block_q8_1_gemv);
    void* q8_buf = scratch_pool().ensure(q8_bytes);
    auto* x_q8 = static_cast<block_q8_1_gemv*>(q8_buf);
    int q8_threads = 256, q8_blocks = (num_q8_blocks + q8_threads - 1) / q8_threads;
    quantize_q8_1_kernel<<<q8_blocks, q8_threads, 0, stream>>>(x, x_q8, K, M);
    int warps_per_block = 8, threads = warps_per_block * 32;
    int total_warps = M * N;
    int grid_blocks = (total_warps + warps_per_block - 1) / warps_per_block;
    gemv_iq2_s_q8_1_batch_kernel<<<grid_blocks, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), out, M, K, N);
}

// ============================================================================
// Phimoe grouped IQ2_S MoE (slot-strided, all-device)
// ============================================================================
// Weight layout: axis-0 expert slabs, [n_expert, N, K] quantized IQ2_S blocks.
//   expert e slab starts at q_w + e * N * num_blocks_row * BS
// x is pre-quantized to Q8_1 once per token: [n_tokens, (K+31)/32] blocks.
//
// gateup:  out[(token*k+kk)*N + n] = x·gate_e^T (unscaled) and x·up_e^T
// down:    out[token*N + n] += w * x·down_e^T  (deterministic slot order)
// Each block handles one slot (gateup) or one token with all slots in order
// (down), processing a chunk of N rows with warps. No atomics -> exact FP
// order matches the sequential per-expert reference path.

__global__ void moe_expert_iq2_s_gateup_kernel(
    const block_q8_1_gemv* __restrict__ x_q8,  // [n_tokens, (K+31)/32]
    const uint8_t* __restrict__ q_gate,        // [n_expert, N, K]
    const uint8_t* __restrict__ q_up,          // [n_expert, N, K]
    float* __restrict__ out_gate,              // [n_tokens*k, N]
    float* __restrict__ out_up,                // [n_tokens*k, N]
    const int* __restrict__ expert_indices,    // [n_tokens*k]
    int K, int N, int n_expert, int n_expert_used, int n_tokens, int rows_per_block) {
    constexpr int BE = 256, BS = 82, QI = 16;
    int num_blocks_row = (K + BE - 1) / BE;
    int q8_blocks_row = (K + 31) / 32;

    int slot = blockIdx.x;
    int chunk = blockIdx.y;
    int token = slot / n_expert_used;
    int expert = expert_indices[slot];

    const block_q8_1_gemv* x_row = x_q8 + (size_t)token * q8_blocks_row;
    const uint8_t* gate_base = q_gate + (size_t)expert * N * num_blocks_row * BS;
    const uint8_t* up_base = q_up + (size_t)expert * N * num_blocks_row * BS;

    int tid = threadIdx.x;
    int lane = tid % 32;
    int warp_in_block = tid / 32;
    int warps_per_block = blockDim.x / 32;

    int row_start = chunk * rows_per_block;
    int row_end = min(row_start + rows_per_block, N);
    for (int row = row_start + warp_in_block; row < row_end; row += warps_per_block) {
        const uint8_t* g_row = gate_base + (size_t)row * num_blocks_row * BS;
        const uint8_t* u_row = up_base + (size_t)row * num_blocks_row * BS;
        float sg = 0.0f, su = 0.0f;
        int blocks_per_thread = (num_blocks_row + 31) / 32;
        for (int b = 0; b < blocks_per_thread; ++b) {
            int bi = b * 32 + lane;
            if (bi >= num_blocks_row)
                break;
            const block_q8_1_gemv* row_q8 = x_row + (size_t)bi * 8;
#pragma unroll
            for (int iqs = 0; iqs < QI; iqs += 2) {
                sg += vec_dot_iq2_s_q8_1(g_row, row_q8, bi, iqs, d_iq2s_grid);
                su += vec_dot_iq2_s_q8_1(u_row, row_q8, bi, iqs, d_iq2s_grid);
            }
        }
        sg += __shfl_down_sync(0xFFFFFFFF, sg, 16);
        sg += __shfl_down_sync(0xFFFFFFFF, sg, 8);
        sg += __shfl_down_sync(0xFFFFFFFF, sg, 4);
        sg += __shfl_down_sync(0xFFFFFFFF, sg, 2);
        sg += __shfl_down_sync(0xFFFFFFFF, sg, 1);
        su += __shfl_down_sync(0xFFFFFFFF, su, 16);
        su += __shfl_down_sync(0xFFFFFFFF, su, 8);
        su += __shfl_down_sync(0xFFFFFFFF, su, 4);
        su += __shfl_down_sync(0xFFFFFFFF, su, 2);
        su += __shfl_down_sync(0xFFFFFFFF, su, 1);
        if (lane == 0) {
            out_gate[(size_t)slot * N + row] = sg;
            out_up[(size_t)slot * N + row] = su;
        }
    }
}

__global__ void moe_expert_iq2_s_down_kernel(
    const block_q8_1_gemv* __restrict__ x_q8,  // [n_tokens*k, (K+31)/32]
    const uint8_t* __restrict__ q_down,        // [n_expert, N, K]
    float* __restrict__ out,                   // [n_tokens, N]
    const int* __restrict__ expert_indices,    // [n_tokens*k]
    const float* __restrict__ expert_weights,  // [n_tokens*k]
    int K, int N, int n_expert, int n_expert_used, int n_tokens, int rows_per_block) {
    constexpr int BE = 256, BS = 82, QI = 16;
    int num_blocks_row = (K + BE - 1) / BE;
    int q8_blocks_row = (K + 31) / 32;

    int token = blockIdx.x;
    int chunk = blockIdx.y;

    int tid = threadIdx.x;
    int lane = tid % 32;
    int warp_in_block = tid / 32;
    int warps_per_block = blockDim.x / 32;

    int row_start = chunk * rows_per_block;
    int row_end = min(row_start + rows_per_block, N);
    float* out_token = out + (size_t)token * N;

    for (int row = row_start + warp_in_block; row < row_end; row += warps_per_block) {
        float acc = 0.0f;
        for (int kk = 0; kk < n_expert_used; ++kk) {
            int slot = token * n_expert_used + kk;
            int expert = expert_indices[slot];
            float weight = expert_weights[slot];
            const block_q8_1_gemv* x_row = x_q8 + (size_t)slot * q8_blocks_row;
            const uint8_t* d_row = q_down + (size_t)expert * N * num_blocks_row * BS +
                                   (size_t)row * num_blocks_row * BS;
            float sd = 0.0f;
            int blocks_per_thread = (num_blocks_row + 31) / 32;
            for (int b = 0; b < blocks_per_thread; ++b) {
                int bi = b * 32 + lane;
                if (bi >= num_blocks_row)
                    break;
                const block_q8_1_gemv* row_q8 = x_row + (size_t)bi * 8;
#pragma unroll
                for (int iqs = 0; iqs < QI; iqs += 2) {
                    sd += vec_dot_iq2_s_q8_1(d_row, row_q8, bi, iqs, d_iq2s_grid);
                }
            }
            sd += __shfl_down_sync(0xFFFFFFFF, sd, 16);
            sd += __shfl_down_sync(0xFFFFFFFF, sd, 8);
            sd += __shfl_down_sync(0xFFFFFFFF, sd, 4);
            sd += __shfl_down_sync(0xFFFFFFFF, sd, 2);
            sd += __shfl_down_sync(0xFFFFFFFF, sd, 1);
            acc += weight * sd;
        }
        if (lane == 0)
            out_token[row] = acc;
    }
}

void launch_moe_expert_iq2_s_gateup(const float* x, const void* q_gate, const void* q_up,
                                    float* out_gate, float* out_up, const int* expert_indices,
                                    int K, int N, int n_expert, int n_expert_used, int n_tokens,
                                    cudaStream_t stream) {
    ensure_gemv_iq_tables();
    int q8_blocks_row = (K + 31) / 32;
    size_t q8_bytes = (size_t)n_tokens * q8_blocks_row * sizeof(block_q8_1_gemv);
    void* q8_buf = scratch_pool().ensure(q8_bytes);
    auto* x_q8 = static_cast<block_q8_1_gemv*>(q8_buf);
    int num_q8_blocks = n_tokens * q8_blocks_row;
    int q8_threads = 256, q8_blocks = (num_q8_blocks + q8_threads - 1) / q8_threads;
    quantize_q8_1_kernel<<<q8_blocks, q8_threads, 0, stream>>>(x, x_q8, K, n_tokens);

    int warps_per_block = 8;
    int rows_per_block = 128;
    int threads = warps_per_block * 32;
    int chunks = (N + rows_per_block - 1) / rows_per_block;
    dim3 grid(n_tokens * n_expert_used, chunks);
    moe_expert_iq2_s_gateup_kernel<<<grid, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_gate), static_cast<const uint8_t*>(q_up), out_gate,
        out_up, expert_indices, K, N, n_expert, n_expert_used, n_tokens, rows_per_block);
}

void launch_moe_expert_iq2_s_down(const float* x, const void* q_down, float* out,
                                  const int* expert_indices, const float* expert_weights, int K,
                                  int N, int n_expert, int n_expert_used, int n_tokens,
                                  cudaStream_t stream) {
    ensure_gemv_iq_tables();
    int q8_blocks_row = (K + 31) / 32;
    size_t q8_bytes = (size_t)n_tokens * n_expert_used * q8_blocks_row * sizeof(block_q8_1_gemv);
    void* q8_buf = scratch_pool().ensure(q8_bytes);
    auto* x_q8 = static_cast<block_q8_1_gemv*>(q8_buf);
    int num_q8_blocks = n_tokens * n_expert_used * q8_blocks_row;
    int q8_threads = 256, q8_blocks = (num_q8_blocks + q8_threads - 1) / q8_threads;
    quantize_q8_1_kernel<<<q8_blocks, q8_threads, 0, stream>>>(x, x_q8, K,
                                                               n_tokens * n_expert_used);

    int warps_per_block = 8;
    int rows_per_block = 128;
    int threads = warps_per_block * 32;
    int chunks = (N + rows_per_block - 1) / rows_per_block;
    dim3 grid(n_tokens, chunks);
    moe_expert_iq2_s_down_kernel<<<grid, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_down), out, expert_indices, expert_weights, K, N,
        n_expert, n_expert_used, n_tokens, rows_per_block);
}

// ============================================================================
// Grouped IQ MoE (slot-strided, all-device) — DT-generic version of the
// IQ2_S kernels above, instantiated for IQ2_XXS / IQ2_S / IQ3_XXS / IQ1_M.
// Mirrors llama.cpp's mul_mat_id semantics: one launch covers every
// (token, expert-slot) pair; the per-(row, block) dot reuses the decode
// GEMV vec_dot_iq*_q8_1 primitives (same numerics, same tables).
// ============================================================================

template <DataType DT>
struct MoeIqTraits;

template <>
struct MoeIqTraits<DataType::IQ2_XXS> {
    static constexpr int BS = 66;  // 2 + 64
    static constexpr int QI = 16;  // iqs stride 2
};
template <>
struct MoeIqTraits<DataType::IQ2_S> {
    static constexpr int BS = 82;  // 2 + 64 + 8 + 8
    static constexpr int QI = 16;
};
template <>
struct MoeIqTraits<DataType::IQ3_XXS> {
    static constexpr int BS = 98;  // 2 + 64 + 32
    static constexpr int QI = 16;
};
template <>
struct MoeIqTraits<DataType::IQ1_M> {
    static constexpr int BS = 56;  // 32 + 16 + 8
    static constexpr int QI = 8;   // iqs stride 1
};
template <>
struct MoeIqTraits<DataType::IQ1_S> {
    static constexpr int BS = 50;  // 50 bytes per 256-element block (8 × 32-elem sub-blocks)
    static constexpr int QI = 8;   // iqs stride 1
};
template <>
struct MoeIqTraits<DataType::IQ4_XS> {
    static constexpr int BS = 136;  // 2 + 2 + 4 + 128
    static constexpr int QI = 8;    // iqs stride 1 (32-element sub-blocks)
};

// A/B 调试用: FORGE_MOE_RPB 覆盖每 warp 输出行数 (默认 16)。
static inline int moe_rows_per_block_env() {
    const char* e = getenv("FORGE_MOE_RPB");
    if (!e)
        return 16;
    int v = atoi(e);
    return v > 0 ? v : 16;
}

// One (weight row, activation row) dot for a single sub-block index iqs.
// Forward decls: iq3_xxs / iq1_m definitions live further down in this TU.
static __device__ __forceinline__ float vec_dot_iq3_xxs_q8_1(
    const void* __restrict__ vbq, const block_q8_1_gemv* __restrict__ bq8_1, const int& kbx,
    const int& iqs, const uint32_t* __restrict__ grid);
static __device__ __forceinline__ float vec_dot_iq1_m_q8_1(
    const void* __restrict__ vbq, const block_q8_1_gemv* __restrict__ bq8_1, const int& kbx,
    const int& iqs);
static __device__ __forceinline__ float vec_dot_iq1_s_q8_1(
    const void* __restrict__ vbq, const block_q8_1_gemv* __restrict__ bq8_1, const int& kbx,
    const int& iqs);
static __device__ __forceinline__ float vec_dot_iq4_xs_q8_1_moe(
    const void* __restrict__ vbq, const block_q8_1_gemv* __restrict__ bq8_1, const int& kbx,
    const int& iqs);

template <DataType DT>
__device__ __forceinline__ float moe_iq_vec_dot(const uint8_t* __restrict__ w_row,
                                                const block_q8_1_gemv* __restrict__ row_q8,
                                                const int& bi, const int& iqs) {
    if constexpr (DT == DataType::IQ2_XXS)
        return vec_dot_iq2_xxs_q8_1(w_row, row_q8, bi, iqs, d_iq2xxs_grid);
    else if constexpr (DT == DataType::IQ2_S)
        return vec_dot_iq2_s_q8_1(w_row, row_q8, bi, iqs, d_iq2s_grid);
    else if constexpr (DT == DataType::IQ3_XXS)
        return vec_dot_iq3_xxs_q8_1(w_row, row_q8, bi, iqs, d_iq3xxs_grid);
    else if constexpr (DT == DataType::IQ1_S)
        return vec_dot_iq1_s_q8_1(w_row, row_q8, bi, iqs);
    else if constexpr (DT == DataType::IQ4_XS)
        return vec_dot_iq4_xs_q8_1_moe(w_row, row_q8, bi, iqs);
    else
        return vec_dot_iq1_m_q8_1(w_row, row_q8, bi, iqs);
}

template <DataType DT>
__global__ void moe_expert_iq_gateup_kernel(
    const block_q8_1_gemv* __restrict__ x_q8,  // [n_tokens, (K+31)/32]
    const uint8_t* __restrict__ q_gate,        // [n_expert, N, K]
    const uint8_t* __restrict__ q_up,          // [n_expert, N, K]
    float* __restrict__ out_gate,              // [n_tokens*k, N]
    float* __restrict__ out_up,                // [n_tokens*k, N]
    const int* __restrict__ expert_indices,    // [n_tokens*k]
    int K, int N, int n_expert, int n_expert_used, int n_tokens, int rows_per_block) {
    constexpr int BS = MoeIqTraits<DT>::BS;
    constexpr int QI = MoeIqTraits<DT>::QI;
    constexpr int STEP =
        (DT == DataType::IQ1_M || DT == DataType::IQ1_S || DT == DataType::IQ4_XS) ? 1 : 2;
    int num_blocks_row = (K + 255) / 256;
    int q8_blocks_row = (K + 31) / 32;

    int slot = blockIdx.x;
    int chunk = blockIdx.y;
    int token = slot / n_expert_used;
    int expert = expert_indices[slot];

    const block_q8_1_gemv* x_row = x_q8 + (size_t)token * q8_blocks_row;
    const uint8_t* gate_base = q_gate + (size_t)expert * N * num_blocks_row * BS;
    const uint8_t* up_base = q_up + (size_t)expert * N * num_blocks_row * BS;

    int tid = threadIdx.x;
    int lane = tid % 32;
    int warp_in_block = tid / 32;
    int warps_per_block = blockDim.x / 32;

    int row_start = chunk * rows_per_block;
    int row_end = min(row_start + rows_per_block, N);
    for (int row = row_start + warp_in_block; row < row_end; row += warps_per_block) {
        const uint8_t* g_row = gate_base + (size_t)row * num_blocks_row * BS;
        const uint8_t* u_row = up_base + (size_t)row * num_blocks_row * BS;
        float sg = 0.0f, su = 0.0f;
        int blocks_per_thread = (num_blocks_row + 31) / 32;
        for (int b = 0; b < blocks_per_thread; ++b) {
            int bi = b * 32 + lane;
            if (bi >= num_blocks_row)
                break;
            const block_q8_1_gemv* row_q8 = x_row + (size_t)bi * 8;
#pragma unroll
            for (int iqs = 0; iqs < QI; iqs += STEP) {
                sg += moe_iq_vec_dot<DT>(g_row, row_q8, bi, iqs);
                su += moe_iq_vec_dot<DT>(u_row, row_q8, bi, iqs);
            }
        }
        sg += __shfl_down_sync(0xFFFFFFFF, sg, 16);
        sg += __shfl_down_sync(0xFFFFFFFF, sg, 8);
        sg += __shfl_down_sync(0xFFFFFFFF, sg, 4);
        sg += __shfl_down_sync(0xFFFFFFFF, sg, 2);
        sg += __shfl_down_sync(0xFFFFFFFF, sg, 1);
        su += __shfl_down_sync(0xFFFFFFFF, su, 16);
        su += __shfl_down_sync(0xFFFFFFFF, su, 8);
        su += __shfl_down_sync(0xFFFFFFFF, su, 4);
        su += __shfl_down_sync(0xFFFFFFFF, su, 2);
        su += __shfl_down_sync(0xFFFFFFFF, su, 1);
        if (lane == 0) {
            out_gate[(size_t)slot * N + row] = sg;
            out_up[(size_t)slot * N + row] = su;
        }
    }
}

template <DataType DT>
__global__ void moe_expert_iq_down_kernel(
    const block_q8_1_gemv* __restrict__ x_q8,  // [n_tokens, (K+31)/32]
    const uint8_t* __restrict__ q_down,        // [n_expert, N, K]
    float* __restrict__ out,                   // [n_tokens, N]
    const int* __restrict__ expert_indices,    // [n_tokens*k]
    const float* __restrict__ expert_weights,  // [n_tokens*k]
    int K, int N, int n_expert, int n_expert_used, int n_tokens, int rows_per_block) {
    constexpr int BS = MoeIqTraits<DT>::BS;
    constexpr int QI = MoeIqTraits<DT>::QI;
    constexpr int STEP =
        (DT == DataType::IQ1_M || DT == DataType::IQ1_S || DT == DataType::IQ4_XS) ? 1 : 2;
    int num_blocks_row = (K + 255) / 256;
    int q8_blocks_row = (K + 31) / 32;

    int token = blockIdx.x;
    int chunk = blockIdx.y;

    int tid = threadIdx.x;
    int lane = tid % 32;
    int warp_in_block = tid / 32;
    int warps_per_block = blockDim.x / 32;

    int row_start = chunk * rows_per_block;
    int row_end = min(row_start + rows_per_block, N);
    float* out_token = out + (size_t)token * N;

    // K=2048 -> num_blocks_row=8: 单行点积只需 8 lane。把 warp 拆成 4 个
    // 8-lane 子组, 每组并行算不同专家, 消除原实现 lane 8..31 空转 (利用率 25%)。
    int group = lane / 8;  // 0..3
    int slane = lane % 8;  // 0..7
    unsigned group_mask = 0xFFu << (group * 8);

    for (int row = row_start + warp_in_block; row < row_end; row += warps_per_block) {
        float acc = 0.0f;
        for (int kk = 0; kk < n_expert_used; kk += 4) {
            int k = kk + group;
            float sd = 0.0f;
            if (k < n_expert_used) {
                int slot = token * n_expert_used + k;
                int expert = expert_indices[slot];
                float weight = expert_weights[slot];
                const uint8_t* d_row = q_down + (size_t)expert * N * num_blocks_row * BS +
                                       (size_t)row * num_blocks_row * BS;
                // gated_out 按 slot 布局 [n_tokens*k, n_ff], 每个 slot 是各自专家
                // gate/up 投影的乘积, 数值互不相同: 必须按 slot 索引 x_q8。
                const block_q8_1_gemv* x_row = x_q8 + (size_t)slot * q8_blocks_row;
                for (int bi = slane; bi < num_blocks_row; bi += 8) {
                    const block_q8_1_gemv* row_q8 = x_row + (size_t)bi * 8;
#pragma unroll
                    for (int iqs = 0; iqs < QI; iqs += STEP) {
                        sd += moe_iq_vec_dot<DT>(d_row, row_q8, bi, iqs);
                    }
                }
                // 子组内 8 lane 归约 -> 组内所有 lane 持整行点积
                sd += __shfl_xor_sync(group_mask, sd, 4);
                sd += __shfl_xor_sync(group_mask, sd, 2);
                sd += __shfl_xor_sync(group_mask, sd, 1);
                // 各子组代表 lane (0,8,16,24) 加权; 跨子组归约收拢到 lane 0/16
                float wsd = (slane == 0) ? weight * sd : 0.0f;
                wsd += __shfl_xor_sync(0xFFFFFFFF, wsd, 8);
                wsd += __shfl_xor_sync(0xFFFFFFFF, wsd, 16);
                if (lane == 0)
                    acc += wsd;
            }
        }
        if (lane == 0)
            out_token[row] = acc;
    }
}

// Slot-count-aware grid sizing shared by the launch wrappers below.
template <DataType DT>
static void launch_moe_expert_iq_gateup_impl(const float* x, const void* q_gate, const void* q_up,
                                             float* out_gate, float* out_up,
                                             const int* expert_indices, int K, int N, int n_expert,
                                             int n_expert_used, int n_tokens, cudaStream_t stream) {
    ensure_gemv_iq_tables();
    int q8_blocks_row = (K + 31) / 32;
    size_t q8_bytes = (size_t)n_tokens * q8_blocks_row * sizeof(block_q8_1_gemv);
    void* q8_buf = scratch_pool().ensure(q8_bytes);
    auto* x_q8 = static_cast<block_q8_1_gemv*>(q8_buf);
    int num_q8_blocks = n_tokens * q8_blocks_row;
    int q8_threads = 256, q8_blocks = (num_q8_blocks + q8_threads - 1) / q8_threads;
    quantize_q8_1_kernel<<<q8_blocks, q8_threads, 0, stream>>>(x, x_q8, K, n_tokens);

    int warps_per_block = 8;
    static const int rows_per_block = moe_rows_per_block_env();
    int threads = warps_per_block * 32;
    int chunks = (N + rows_per_block - 1) / rows_per_block;
    dim3 grid(n_tokens * n_expert_used, chunks);
    moe_expert_iq_gateup_kernel<DT><<<grid, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_gate), static_cast<const uint8_t*>(q_up), out_gate,
        out_up, expert_indices, K, N, n_expert, n_expert_used, n_tokens, rows_per_block);
}

template <DataType DT>
static void launch_moe_expert_iq_down_impl(const float* x, const void* q_down, float* out,
                                           const int* expert_indices, const float* expert_weights,
                                           int K, int N, int n_expert, int n_expert_used,
                                           int n_tokens, cudaStream_t stream) {
    ensure_gemv_iq_tables();
    int q8_blocks_row = (K + 31) / 32;
    // gated_out 按 slot 布局 [n_tokens*k, n_ff]: 每个 slot 的 gated 激活互不相同
    // (各自专家的 gate/up 投影乘积), 必须按 slot 逐个量化, 无共享语义。
    size_t q8_bytes = (size_t)n_tokens * n_expert_used * q8_blocks_row * sizeof(block_q8_1_gemv);
    void* q8_buf = scratch_pool().ensure(q8_bytes);
    auto* x_q8 = static_cast<block_q8_1_gemv*>(q8_buf);
    int num_q8_blocks = n_tokens * n_expert_used * q8_blocks_row;
    int q8_threads = 256, q8_blocks = (num_q8_blocks + q8_threads - 1) / q8_threads;
    quantize_q8_1_kernel<<<q8_blocks, q8_threads, 0, stream>>>(x, x_q8, K,
                                                               n_tokens * n_expert_used);

    int warps_per_block = 8;
    static const int rows_per_block = moe_rows_per_block_env();
    int threads = warps_per_block * 32;
    int chunks = (N + rows_per_block - 1) / rows_per_block;
    dim3 grid(n_tokens, chunks);
    moe_expert_iq_down_kernel<DT><<<grid, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_down), out, expert_indices, expert_weights, K, N,
        n_expert, n_expert_used, n_tokens, rows_per_block);
}

void launch_moe_expert_iq_gateup_dt(DataType dt, const float* x, const void* q_gate,
                                    const void* q_up, float* out_gate, float* out_up,
                                    const int* expert_indices, int K, int N, int n_expert,
                                    int n_expert_used, int n_tokens, cudaStream_t stream) {
    stream = ::forge::cuda::route(stream);  // CUDA Graph capture routing
    switch (dt) {
    case DataType::IQ2_XXS:
        launch_moe_expert_iq_gateup_impl<DataType::IQ2_XXS>(x, q_gate, q_up, out_gate, out_up,
                                                            expert_indices, K, N, n_expert,
                                                            n_expert_used, n_tokens, stream);
        break;
    case DataType::IQ2_S:
        launch_moe_expert_iq_gateup_impl<DataType::IQ2_S>(x, q_gate, q_up, out_gate, out_up,
                                                          expert_indices, K, N, n_expert,
                                                          n_expert_used, n_tokens, stream);
        break;
    case DataType::IQ3_XXS:
        launch_moe_expert_iq_gateup_impl<DataType::IQ3_XXS>(x, q_gate, q_up, out_gate, out_up,
                                                            expert_indices, K, N, n_expert,
                                                            n_expert_used, n_tokens, stream);
        break;
    case DataType::IQ1_M:
        launch_moe_expert_iq_gateup_impl<DataType::IQ1_M>(x, q_gate, q_up, out_gate, out_up,
                                                          expert_indices, K, N, n_expert,
                                                          n_expert_used, n_tokens, stream);
        break;
    case DataType::IQ1_S:
        launch_moe_expert_iq_gateup_impl<DataType::IQ1_S>(x, q_gate, q_up, out_gate, out_up,
                                                          expert_indices, K, N, n_expert,
                                                          n_expert_used, n_tokens, stream);
        break;
    case DataType::IQ4_XS:
        launch_moe_expert_iq_gateup_impl<DataType::IQ4_XS>(x, q_gate, q_up, out_gate, out_up,
                                                           expert_indices, K, N, n_expert,
                                                           n_expert_used, n_tokens, stream);
        break;
    default:
        // Caller must fall back to the per-expert path for other dtypes.
        break;
    }
}

void launch_moe_expert_iq_down_dt(DataType dt, const float* x, const void* q_down, float* out,
                                  const int* expert_indices, const float* expert_weights, int K,
                                  int N, int n_expert, int n_expert_used, int n_tokens,
                                  cudaStream_t stream) {
    stream = ::forge::cuda::route(stream);  // CUDA Graph capture routing
    switch (dt) {
    case DataType::IQ2_XXS:
        launch_moe_expert_iq_down_impl<DataType::IQ2_XXS>(x, q_down, out, expert_indices,
                                                          expert_weights, K, N, n_expert,
                                                          n_expert_used, n_tokens, stream);
        break;
    case DataType::IQ2_S:
        launch_moe_expert_iq_down_impl<DataType::IQ2_S>(x, q_down, out, expert_indices,
                                                        expert_weights, K, N, n_expert,
                                                        n_expert_used, n_tokens, stream);
        break;
    case DataType::IQ3_XXS:
        launch_moe_expert_iq_down_impl<DataType::IQ3_XXS>(x, q_down, out, expert_indices,
                                                          expert_weights, K, N, n_expert,
                                                          n_expert_used, n_tokens, stream);
        break;
    case DataType::IQ1_M:
        launch_moe_expert_iq_down_impl<DataType::IQ1_M>(x, q_down, out, expert_indices,
                                                        expert_weights, K, N, n_expert,
                                                        n_expert_used, n_tokens, stream);
        break;
    case DataType::IQ1_S:
        launch_moe_expert_iq_down_impl<DataType::IQ1_S>(x, q_down, out, expert_indices,
                                                        expert_weights, K, N, n_expert,
                                                        n_expert_used, n_tokens, stream);
        break;
    case DataType::IQ4_XS:
        launch_moe_expert_iq_down_impl<DataType::IQ4_XS>(x, q_down, out, expert_indices,
                                                         expert_weights, K, N, n_expert,
                                                         n_expert_used, n_tokens, stream);
        break;
    default:
        break;
    }
}

// ============================================================================
// IQ2_XS GEMV - Q8_1 + 2-bit table lookup (256 elem/block, 74 bytes)
// block_iq2_xs: fp16 d (2B) + 32*uint16_t qs (64B) + 8B scales = 74B
// Each uint16_t qs: low 9 bits = iq2xs_grid index, high 7 bits = ksigns index
// ============================================================================

// Expand 4 sign bits (low nibble of sb) into 4 byte-wide masks (0xFF per set bit).
__global__ void gemv_iq2_xs_q8_1_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                        const uint8_t* __restrict__ q_weight,
                                        float* __restrict__ out, int K, int N) {
    constexpr int BE = 256, BS = 74, QI = 8;
    int num_blocks_row = (K + BE - 1) / BE;
    const int q8_stride = 8;
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (warp_id >= N)
        return;
    const uint8_t* row_ptr = q_weight + (size_t)warp_id * num_blocks_row * BS;
    float sum = 0.0f;
    int blocks_per_thread = (num_blocks_row + 31) / 32;
    for (int b = 0; b < blocks_per_thread; ++b) {
        int bi = b * 32 + lane;
        if (bi >= num_blocks_row)
            break;
        const block_q8_1_gemv* row_q8 = x_q8 + (size_t)bi * q8_stride;
#pragma unroll
        for (int iqs = 0; iqs < QI; ++iqs) {
            sum += vec_dot_iq2_xs_q8_1(row_ptr, row_q8, bi, iqs);
        }
    }
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);
    if (lane == 0)
        out[warp_id] = sum;
}

void launch_gemv_iq2_xs_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                             cudaStream_t stream) {
    ensure_gemv_iq_tables();
    auto* x_q8 = gemv_take_x_q8(x, K, 1, stream);
    int warps_per_block = 8, threads = warps_per_block * 32;
    int grid_blocks = (N + warps_per_block - 1) / warps_per_block;
    gemv_iq2_xs_q8_1_kernel<<<grid_blocks, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), out, K, N);
}

__global__ void gemv_iq2_xs_q8_1_batch_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                              const uint8_t* __restrict__ q_weight,
                                              float* __restrict__ out, int M, int K, int N) {
    constexpr int BE = 256, BS = 74, QI = 8;
    int num_blocks_row = (K + BE - 1) / BE;
    const int q8_stride = 8;
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    int total_warps = M * N;
    if (warp_id >= total_warps)
        return;
    int m = warp_id / N, n = warp_id % N;
    const block_q8_1_gemv* x_row = x_q8 + (size_t)m * num_blocks_row * q8_stride;
    const uint8_t* w_row = q_weight + (size_t)n * num_blocks_row * BS;
    float sum = 0.0f;
    int blocks_per_thread = (num_blocks_row + 31) / 32;
    for (int b = 0; b < blocks_per_thread; ++b) {
        int bi = b * 32 + lane;
        if (bi >= num_blocks_row)
            break;
        const block_q8_1_gemv* row_q8 = x_row + (size_t)bi * q8_stride;
#pragma unroll
        for (int iqs = 0; iqs < QI; ++iqs) {
            sum += vec_dot_iq2_xs_q8_1(w_row, row_q8, bi, iqs);
        }
    }
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);
    if (lane == 0)
        out[m * N + n] = sum;
}

void launch_gemv_iq2_xs_q8_1_batch(const float* x, const void* q_weight, float* out, int M, int K,
                                   int N, cudaStream_t stream) {
    ensure_gemv_iq_tables();
    int k_per_row = (K + 31) / 32;
    int num_q8_blocks = M * k_per_row;
    int nb = (K + 255) / 256;
    size_t q8_bytes = (size_t)M * nb * 8 * sizeof(block_q8_1_gemv);
    void* q8_buf = scratch_pool().ensure(q8_bytes);
    auto* x_q8 = static_cast<block_q8_1_gemv*>(q8_buf);
    int q8_threads = 256, q8_blocks = (num_q8_blocks + q8_threads - 1) / q8_threads;
    quantize_q8_1_kernel<<<q8_blocks, q8_threads, 0, stream>>>(x, x_q8, K, M);
    int warps_per_block = 8, threads = warps_per_block * 32;
    int total_warps = M * N;
    int grid_blocks = (total_warps + warps_per_block - 1) / warps_per_block;
    gemv_iq2_xs_q8_1_batch_kernel<<<grid_blocks, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), out, M, K, N);
}

// ============================================================================
// IQ3_S GEMV - Q8_1 + 3-bit table lookup (256 elem/block, 110 bytes)
// block_iq3_s: fp16 d (2B) + qs[64B] + qh[8B] + signs[32B] + scales[4B] = 110B
// 8 sub-blocks (iqs=0..7), each 32 elems. pair=iqs/2, half=iqs%2.
// qs advances 8B/sub, signs 4B/sub, qh 2B/pair, scales 1B/pair.
// ============================================================================

static __device__ __forceinline__ float vec_dot_iq3_s_q8_1(
    const void* __restrict__ vbq, const block_q8_1_gemv* __restrict__ bq8_1, const int& kbx,
    const int& iqs, const uint32_t* __restrict__ grid = c_iq3s_grid) {
    const uint8_t* bq3 = (const uint8_t*)vbq + kbx * 110;
    const float d = __half2float(reinterpret_cast<const __half&>(*(const uint16_t*)bq3));
    const int pair = iqs / 2;
    const int half = iqs & 1;
    const uint8_t* qs = bq3 + 2 + iqs * 8;  // 8 bytes for this sub
    const uint8_t qh_byte = bq3[2 + 64 + pair * 2 + half];
    const uint8_t* signs = bq3 + 2 + 64 + 8 + iqs * 4;  // 4 bytes for this sub
    const uint8_t scales_byte = bq3[2 + 64 + 8 + 32 + pair];
    const float db_f =
        (half == 0) ? (float)(1 + 2 * (scales_byte & 0xF)) : (float)(1 + 2 * (scales_byte >> 4));

    const block_q8_1_gemv& q8 = bq8_1[iqs];
    const float d_q8 = q8.ds.x;

    int s_all = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int idx1 = qs[2 * l + 0] | ((qh_byte << (8 - 2 * l)) & 256);
        const int idx2 = qs[2 * l + 1] | ((qh_byte << (7 - 2 * l)) & 256);
        const int grid1 = (int)grid[idx1];
        const int grid2 = (int)grid[idx2];
        const uint8_t sb = signs[l];
        const int smask_lo = expand_sign_mask_4(sb, 0);
        const int smask_hi = expand_sign_mask_4(sb, 4);
        const int sgrid1 = __vsub4(grid1 ^ smask_lo, smask_lo);
        const int sgrid2 = __vsub4(grid2 ^ smask_hi, smask_hi);
        const int u_lo = get_int_b4(q8.qs, l * 2 + 0);
        const int u_hi = get_int_b4(q8.qs, l * 2 + 1);
        s_all += forge_dp4a(sgrid1, u_lo, 0) + forge_dp4a(sgrid2, u_hi, 0);
    }
    return d * d_q8 * (float)s_all * db_f;
}

__global__ void gemv_iq3_s_q8_1_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                       const uint8_t* __restrict__ q_weight,
                                       float* __restrict__ out, int K, int N) {
    constexpr int BE = 256, BS = 110, QI = 8;
    int num_blocks_row = (K + BE - 1) / BE;
    const int q8_stride = 8;
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    // IQ3_S 的 grid 查表是数据相关索引 (0..511)：放在 __constant__ 里时同一
    // warp 内 32 个不同地址会被串行化, 把 2KB 表搬到 shared 后只剩 bank 冲突。
    // 必须在 early-return 之前完成加载和 __syncthreads。
    __shared__ uint32_t s_iq3s_grid[512];
    for (int t = threadIdx.x; t < 512; t += blockDim.x)
        s_iq3s_grid[t] = c_iq3s_grid[t];
    __syncthreads();
    if (warp_id >= N)
        return;
    const uint8_t* row_ptr = q_weight + (size_t)warp_id * num_blocks_row * BS;
    float sum = 0.0f;
    if (num_blocks_row <= 32) {
        // 每个 super-block 的 8 个 32 元子块铺满 32 lanes。旧映射是
        // lane-per-super-block: K=2048 时只有 8/32 lane 有活, 且相邻 lane
        // 相隔 110B -> 实测只有 ~30 GB/s。按 (bi, iqs) 二维铺开既满 lane,
        // 又让相邻 lane 读到连续的 qs/signs 字节。
        const int total_tasks = num_blocks_row * QI;
        for (int t = lane; t < total_tasks; t += 32) {
            const int bi = t / QI;
            const int iqs = t % QI;
            sum += vec_dot_iq3_s_q8_1(row_ptr, x_q8 + (size_t)bi * q8_stride, bi, iqs, s_iq3s_grid);
        }
    } else {
        int blocks_per_thread = (num_blocks_row + 31) / 32;
        for (int b = 0; b < blocks_per_thread; ++b) {
            int bi = b * 32 + lane;
            if (bi >= num_blocks_row)
                break;
            const block_q8_1_gemv* row_q8 = x_q8 + (size_t)bi * q8_stride;
#pragma unroll
            for (int iqs = 0; iqs < QI; ++iqs) {
                sum += vec_dot_iq3_s_q8_1(row_ptr, row_q8, bi, iqs, s_iq3s_grid);
            }
        }
    }
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);
    if (lane == 0)
        out[warp_id] = sum;
}

void launch_gemv_iq3_s_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                            cudaStream_t stream) {
    ensure_gemv_iq_tables();
    auto* x_q8 = gemv_take_x_q8(x, K, 1, stream);
    int warps_per_block = 8, threads = warps_per_block * 32;
    int grid_blocks = (N + warps_per_block - 1) / warps_per_block;
    gemv_iq3_s_q8_1_kernel<<<grid_blocks, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), out, K, N);
}

__global__ void gemv_iq3_s_q8_1_batch_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                             const uint8_t* __restrict__ q_weight,
                                             float* __restrict__ out, int M, int K, int N) {
    constexpr int BE = 256, BS = 110, QI = 8;
    int num_blocks_row = (K + BE - 1) / BE;
    const int q8_stride = 8;
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    int total_warps = M * N;
    if (warp_id >= total_warps)
        return;
    int m = warp_id / N, n = warp_id % N;
    const block_q8_1_gemv* x_row = x_q8 + (size_t)m * num_blocks_row * q8_stride;
    const uint8_t* w_row = q_weight + (size_t)n * num_blocks_row * BS;
    float sum = 0.0f;
    int blocks_per_thread = (num_blocks_row + 31) / 32;
    for (int b = 0; b < blocks_per_thread; ++b) {
        int bi = b * 32 + lane;
        if (bi >= num_blocks_row)
            break;
        const block_q8_1_gemv* row_q8 = x_row + (size_t)bi * q8_stride;
#pragma unroll
        for (int iqs = 0; iqs < QI; ++iqs) {
            sum += vec_dot_iq3_s_q8_1(w_row, row_q8, bi, iqs);
        }
    }
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);
    if (lane == 0)
        out[m * N + n] = sum;
}

void launch_gemv_iq3_s_q8_1_batch(const float* x, const void* q_weight, float* out, int M, int K,
                                  int N, cudaStream_t stream) {
    ensure_gemv_iq_tables();
    int k_per_row = (K + 31) / 32;
    int num_q8_blocks = M * k_per_row;
    int nb = (K + 255) / 256;
    size_t q8_bytes = (size_t)M * nb * 8 * sizeof(block_q8_1_gemv);
    void* q8_buf = scratch_pool().ensure(q8_bytes);
    auto* x_q8 = static_cast<block_q8_1_gemv*>(q8_buf);
    int q8_threads = 256, q8_blocks = (num_q8_blocks + q8_threads - 1) / q8_threads;
    quantize_q8_1_kernel<<<q8_blocks, q8_threads, 0, stream>>>(x, x_q8, K, M);
    int warps_per_block = 8, threads = warps_per_block * 32;
    int total_warps = M * N;
    int grid_blocks = (total_warps + warps_per_block - 1) / warps_per_block;
    gemv_iq3_s_q8_1_batch_kernel<<<grid_blocks, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), out, M, K, N);
}

// ============================================================================
// IQ3_XXS GEMV - Q8_1 + 3-bit table lookup (256 elem/block, 98 bytes)
// block_iq3_xxs: fp16 d (2B) + qs[64B] + scales[32B].
// 8 sub-blocks (iqs=0..7), each 32 elems. Per sub-block: 8 grid bytes (qs),
// one 4-byte aux word holding the scale nibble (top 4 bits) + 4x7-bit sign
// groups (bits 0..27). Ported from llama.cpp ggml_vec_dot_iq3_xxs_q8_K_generic.
// ============================================================================

static __device__ __forceinline__ float vec_dot_iq3_xxs_q8_1(
    const void* __restrict__ vbq, const block_q8_1_gemv* __restrict__ bq8_1, const int& kbx,
    const int& iqs, const uint32_t* __restrict__ grid) {
    const uint8_t* bq3 = (const uint8_t*)vbq + kbx * 98;
    const int2 q3_packed = make_int2(get_int_b2(bq3 + 2, iqs), get_int_b2(bq3 + 2, iqs + 1));
    const uint8_t* q3 = (const uint8_t*)&q3_packed;
    const uint32_t aux32 = get_int_b2(bq3 + 2, GEMV_QK_K / 16 + iqs / 2);

    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2((int)grid[q3[l0 + 0]], (int)grid[q3[l0 + 1]]);
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));
        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        sumi = forge_dp4a(grid_l, u0, sumi);
        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        sumi = forge_dp4a(grid_h, u1, sumi);
    }
    const int ls = aux32 >> 28;
    sumi = (ls * sumi + sumi / 2) / 2;
    const float d =
        __half2float(reinterpret_cast<const __half&>(*(const uint16_t*)bq3)) * bq8_1[iqs / 2].ds.x;
    return d * sumi;
}

__global__ void gemv_iq3_xxs_q8_1_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                         const uint8_t* __restrict__ q_weight,
                                         float* __restrict__ out, int K, int N) {
    constexpr int BE = 256, BS = 98;
    int num_blocks_row = (K + BE - 1) / BE;
    const int q8_stride = 8;
    // Data-dependent (divergent) grid lookup: __constant__ serializes a warp's
    // 32 distinct addresses, so stage the 1KB table in shared memory first.
    // Must run before the early return to keep __syncthreads uniform.
    __shared__ uint32_t s_iq3xxs_grid[256];
    for (int t = threadIdx.x; t < 256; t += blockDim.x)
        s_iq3xxs_grid[t] = d_iq3xxs_grid[t];
    __syncthreads();

    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (warp_id >= N)
        return;
    const uint8_t* row_ptr = q_weight + (size_t)warp_id * num_blocks_row * BS;
    float sum = 0.0f;
    // 8 vec_dot tasks per super-block (iqs = 0,2,..,14), spread over the warp
    // as (bi, iqs) so one block's 98 bytes are read in coalesced chunks.
    const int total_tasks = num_blocks_row * 8;
    for (int t = lane; t < total_tasks; t += 32) {
        const int bi = t >> 3;
        const int iqs = (t & 7) * 2;
        const block_q8_1_gemv* row_q8 = x_q8 + (size_t)bi * q8_stride;
        sum += vec_dot_iq3_xxs_q8_1(row_ptr, row_q8, bi, iqs, s_iq3xxs_grid);
    }
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);
    if (lane == 0)
        out[warp_id] = sum;
}

void launch_gemv_iq3_xxs_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                              cudaStream_t stream) {
    ensure_gemv_iq_tables();
    auto* x_q8 = gemv_take_x_q8(x, K, 1, stream);
    int warps_per_block = 8, threads = warps_per_block * 32;
    int grid_blocks = (N + warps_per_block - 1) / warps_per_block;
    gemv_iq3_xxs_q8_1_kernel<<<grid_blocks, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), out, K, N);
}

__global__ void gemv_iq3_xxs_q8_1_batch_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                               const uint8_t* __restrict__ q_weight,
                                               float* __restrict__ out, int M, int K, int N) {
    constexpr int BE = 256, BS = 98, QI = 16;
    int num_blocks_row = (K + BE - 1) / BE;
    const int q8_stride = 8;
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    int total_warps = M * N;
    if (warp_id >= total_warps)
        return;
    int m = warp_id / N, n = warp_id % N;
    const block_q8_1_gemv* x_row = x_q8 + (size_t)m * num_blocks_row * q8_stride;
    const uint8_t* w_row = q_weight + (size_t)n * num_blocks_row * BS;
    float sum = 0.0f;
    int blocks_per_thread = (num_blocks_row + 31) / 32;
    for (int b = 0; b < blocks_per_thread; ++b) {
        int bi = b * 32 + lane;
        if (bi >= num_blocks_row)
            break;
        const block_q8_1_gemv* row_q8 = x_row + (size_t)bi * q8_stride;
#pragma unroll
        for (int iqs = 0; iqs < QI; iqs += 2) {
            sum += vec_dot_iq3_xxs_q8_1(w_row, row_q8, bi, iqs, d_iq3xxs_grid);
        }
    }
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);
    if (lane == 0)
        out[m * N + n] = sum;
}

void launch_gemv_iq3_xxs_q8_1_batch(const float* x, const void* q_weight, float* out, int M, int K,
                                    int N, cudaStream_t stream) {
    ensure_gemv_iq_tables();
    int k_per_row = (K + 31) / 32;
    int num_q8_blocks = M * k_per_row;
    int nb = (K + 255) / 256;
    size_t q8_bytes = (size_t)M * nb * 8 * sizeof(block_q8_1_gemv);
    void* q8_buf = scratch_pool().ensure(q8_bytes);
    auto* x_q8 = static_cast<block_q8_1_gemv*>(q8_buf);
    int q8_threads = 256, q8_blocks = (num_q8_blocks + q8_threads - 1) / q8_threads;
    quantize_q8_1_kernel<<<q8_blocks, q8_threads, 0, stream>>>(x, x_q8, K, M);
    int warps_per_block = 8, threads = warps_per_block * 32;
    int total_warps = M * N;
    int grid_blocks = (total_warps + warps_per_block - 1) / warps_per_block;
    gemv_iq3_xxs_q8_1_batch_kernel<<<grid_blocks, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), out, M, K, N);
}

// ============================================================================
// IQ1_M GEMV - Q8_1 + 1-bit table lookup (256 elem/block, 56 bytes)
// block_iq1_m: qs[32B] + qh[16B] + scales uint16[4].
// 8 sub-blocks (iqs=0..7), each 32 elems. Per sub-block: 4 grid bytes (qs),
// 2 qh bytes (sign extras + delta), one uint16 of 3-bit scales (ls1/ls2).
// Ported from llama.cpp ggml_vec_dot_iq1_m_q8_K_generic.
// ============================================================================

static __device__ __forceinline__ float vec_dot_iq1_m_q8_1(
    const void* __restrict__ vbq, const block_q8_1_gemv* __restrict__ bq8_1, const int& kbx,
    const int& iqs) {
    const uint8_t* bq1 = (const uint8_t*)vbq + kbx * 56;
    const int qs_packed = get_int_b4(bq1, iqs);
    const uint8_t* qs = (const uint8_t*)&qs_packed;
    const uint8_t* qh = bq1 + 32;
    float sumf[2] = {0.0f, 0.0f};
    int sumi[2] = {0, 0};
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int qhl = qh[2 * iqs + l0 / 4] >> (4 * ((l0 / 2) % 2));
        const uint64_t grid = c_iq1s_grid[qs[l0 / 2] | ((qhl & 0x07) << 8)];
        const int grid0 = static_cast<int>(grid);
        const int grid1 = static_cast<int>(grid >> 32);
        const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
        sumi[l0 / 4] = forge_dp4a(grid0, u0, sumi[l0 / 4]);
        sumi[l0 / 4] = forge_dp4a(grid1, u1, sumi[l0 / 4]);
        const float delta = (qhl & 0x08) ? -FORGE_IQ1M_DELTA : FORGE_IQ1M_DELTA;
        int sumy = forge_dp4a(u0, 0x01010101, 0);
        sumy = forge_dp4a(u1, 0x01010101, sumy);
        sumf[l0 / 4] += delta * sumy;
    }
    const uint16_t* sc = (const uint16_t*)(bq1 + 48);
    uint16_t scale_bits = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) |
                                     ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000));
    const float d = __half2float(reinterpret_cast<const __half&>(scale_bits)) * bq8_1[iqs].ds.x;
    const int tmp = sc[iqs / 2] >> (6 * (iqs % 2));
    const int sc0 = 2 * ((tmp >> 0) & 0x07) + 1;
    const int sc1 = 2 * ((tmp >> 3) & 0x07) + 1;
    return d * ((sumi[0] + sumf[0]) * sc0 + (sumi[1] + sumf[1]) * sc1);
}

// ============================================================================
// IQ1_S: 50 bytes per 256 elements (fp16 d + qs[32] + qh[8 x uint16]). One
// block carries 8 x 32-element sub-blocks; sub-block iqs reads qs[4*iqs..+3]
// and qh[iqs] (3 grid bits per 8-element grid + 3-bit scale in bits 12..14 +
// delta sign in bit 15). Grid values come from the CPU iq1s_grid table, whose
// bytes are int8 (-1/0/1) - dp4a consumes them two ints at a time just like
// the IQ1_M path. delta is reconstructed as
//   dot = d*scale*(ds.x*sum(v*q) + delta*ds.y)   with ds.y = sum(x).
// ============================================================================
static constexpr float FORGE_IQ1S_DELTA = 0.125f;

static __device__ __forceinline__ float vec_dot_iq1_s_q8_1(
    const void* __restrict__ vbq, const block_q8_1_gemv* __restrict__ bq8_1, const int& kbx,
    const int& iqs) {
    const uint8_t* bq1 = (const uint8_t*)vbq + kbx * 50;

    const int qs_packed = get_int_b2(bq1 + 2, iqs);  // qs[4*iqs .. 4*iqs+3]
    const uint8_t* qs = (const uint8_t*)&qs_packed;
    const int qh = ((const uint16_t*)(bq1 + 2 + 32))[iqs];

    int sumi = 0;
    int sumy = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint64_t grid = c_iq1s_grid[qs[l0 / 2] | (((qh >> 3 * (l0 / 2)) & 0x07) << 8)];
        const int grid0 = static_cast<int>(grid);
        const int grid1 = static_cast<int>(grid >> 32);
        const int u0 = get_int_b4(bq8_1[iqs].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs].qs, l0 + 1);
        sumi = forge_dp4a(grid0, u0, sumi);
        sumi = forge_dp4a(grid1, u1, sumi);
        sumy = forge_dp4a(u0, 0x01010101, sumy);
        sumy = forge_dp4a(u1, 0x01010101, sumy);
    }

    const float d =
        __half2float(reinterpret_cast<const __half&>(*(const uint16_t*)bq1)) * bq8_1[iqs].ds.x;
    const float dl = d * (2.0f * ((qh >> 12) & 0x07) + 1.0f);
    const float delta = (qh & 0x8000) ? -FORGE_IQ1S_DELTA : FORGE_IQ1S_DELTA;
    return dl * (sumi + delta * sumy);
}

__global__ void gemv_iq1_m_q8_1_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                       const uint8_t* __restrict__ q_weight,
                                       float* __restrict__ out, int K, int N) {
    constexpr int BE = 256, BS = 56, QI = 8;
    int num_blocks_row = (K + BE - 1) / BE;
    const int q8_stride = 8;
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (warp_id >= N)
        return;
    const uint8_t* row_ptr = q_weight + (size_t)warp_id * num_blocks_row * BS;
    float sum = 0.0f;
    int blocks_per_thread = (num_blocks_row + 31) / 32;
    for (int b = 0; b < blocks_per_thread; ++b) {
        int bi = b * 32 + lane;
        if (bi >= num_blocks_row)
            break;
        const block_q8_1_gemv* row_q8 = x_q8 + (size_t)bi * q8_stride;
#pragma unroll
        for (int iqs = 0; iqs < QI; ++iqs) {
            sum += vec_dot_iq1_m_q8_1(row_ptr, row_q8, bi, iqs);
        }
    }
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);
    if (lane == 0)
        out[warp_id] = sum;
}

void launch_gemv_iq1_m_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                            cudaStream_t stream) {
    ensure_gemv_iq_tables();
    auto* x_q8 = gemv_take_x_q8(x, K, 1, stream);
    int warps_per_block = 8, threads = warps_per_block * 32;
    int grid_blocks = (N + warps_per_block - 1) / warps_per_block;
    gemv_iq1_m_q8_1_kernel<<<grid_blocks, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), out, K, N);
}

__global__ void gemv_iq1_m_q8_1_batch_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                             const uint8_t* __restrict__ q_weight,
                                             float* __restrict__ out, int M, int K, int N) {
    constexpr int BE = 256, BS = 56, QI = 8;
    int num_blocks_row = (K + BE - 1) / BE;
    const int q8_stride = 8;
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    int total_warps = M * N;
    if (warp_id >= total_warps)
        return;
    int m = warp_id / N, n = warp_id % N;
    const block_q8_1_gemv* x_row = x_q8 + (size_t)m * num_blocks_row * q8_stride;
    const uint8_t* w_row = q_weight + (size_t)n * num_blocks_row * BS;
    float sum = 0.0f;
    int blocks_per_thread = (num_blocks_row + 31) / 32;
    for (int b = 0; b < blocks_per_thread; ++b) {
        int bi = b * 32 + lane;
        if (bi >= num_blocks_row)
            break;
        const block_q8_1_gemv* row_q8 = x_row + (size_t)bi * q8_stride;
#pragma unroll
        for (int iqs = 0; iqs < QI; ++iqs) {
            sum += vec_dot_iq1_m_q8_1(w_row, row_q8, bi, iqs);
        }
    }
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);
    if (lane == 0)
        out[m * N + n] = sum;
}

void launch_gemv_iq1_m_q8_1_batch(const float* x, const void* q_weight, float* out, int M, int K,
                                  int N, cudaStream_t stream) {
    ensure_gemv_iq_tables();
    int k_per_row = (K + 31) / 32;
    int num_q8_blocks = M * k_per_row;
    int nb = (K + 255) / 256;
    size_t q8_bytes = (size_t)M * nb * 8 * sizeof(block_q8_1_gemv);
    void* q8_buf = scratch_pool().ensure(q8_bytes);
    auto* x_q8 = static_cast<block_q8_1_gemv*>(q8_buf);
    int q8_threads = 256, q8_blocks = (num_q8_blocks + q8_threads - 1) / q8_threads;
    quantize_q8_1_kernel<<<q8_blocks, q8_threads, 0, stream>>>(x, x_q8, K, M);
    int warps_per_block = 8, threads = warps_per_block * 32;
    int total_warps = M * N;
    int grid_blocks = (total_warps + warps_per_block - 1) / warps_per_block;
    gemv_iq1_m_q8_1_batch_kernel<<<grid_blocks, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), out, M, K, N);
}

// ============================================================================
// Q2_0 GEMV — fused dequant + dot for inkling2 MoE down experts.
// Q2_0 block: 64 elements, 18 bytes = fp16 d + 16 bytes of 2-bit codes.
// Each warp handles one output row; lanes iterate over 64-element blocks.
// No FP32 weight materialization: values (code-1)*d are computed on the fly.
// ============================================================================
__global__ void gemv_q2_0_kernel(const float* __restrict__ x, const uint8_t* __restrict__ q_weight,
                                 float* __restrict__ out, int K, int N) {
    constexpr int BLK = 64, BLK_BYTES = 18;
    int num_blocks_row = (K + BLK - 1) / BLK;
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (warp_id >= N)
        return;
    const uint8_t* row = q_weight + (size_t)warp_id * num_blocks_row * BLK_BYTES;
    float sum = 0.f;
    int blocks_per_thread = (num_blocks_row + 31) / 32;
    for (int b = 0; b < blocks_per_thread; ++b) {
        int bi = b * 32 + lane;
        if (bi >= num_blocks_row)
            break;
        const uint8_t* bp = row + (size_t)bi * BLK_BYTES;
        uint16_t db;
        memcpy(&db, bp, 2);
        float d = __half2float(reinterpret_cast<const __half&>(db));
        const uint8_t* qs = bp + 2;
        const float* xb = x + (size_t)bi * BLK;
        for (int j = 0; j < BLK; ++j) {
            int code = (qs[j >> 2] >> ((j & 3) * 2)) & 3;
            sum += xb[j] * ((float)(code - 1) * d);
        }
    }
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);
    if (lane == 0)
        out[warp_id] = sum;
}

void launch_gemv_q2_0(const float* x, const void* q_weight, float* out, int K, int N,
                      cudaStream_t stream) {
    int warps_per_block = 8, threads = warps_per_block * 32;
    int grid_blocks = (N + warps_per_block - 1) / warps_per_block;
    gemv_q2_0_kernel<<<grid_blocks, threads, 0, stream>>>(x, static_cast<const uint8_t*>(q_weight),
                                                          out, K, N);
}

void launch_gemv_q2_0_batch(const float* x, const void* q_weight, float* out, int M, int K, int N,
                            cudaStream_t stream) {
    for (int m = 0; m < M; ++m)
        launch_gemv_q2_0(x + (size_t)m * K, q_weight, out + (size_t)m * N, K, N, stream);
}

// ============================================================================
// IQ1_S GEMV — Q8_1 + 1-bit grid lookup (256 elem/block, 50 bytes). One
// 50-byte block = 8 × 32-element sub-blocks (iqs 0..7); no cross-block scale
// sharing, so each sub-block uses qh[iqs] for its own scale/delta.
// NOTE: requires quantize_q8_1_kernel to fill block_q8_1_gemv.ds.y with the
// 32-element sub-block sum of x (llama.cpp block_q8_1.s semantics).
// ============================================================================

__global__ void gemv_iq1_s_q8_1_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                       const uint8_t* __restrict__ q_weight,
                                       float* __restrict__ out, int K, int N) {
    constexpr int BE = 256, BS = 50, QI = 8;
    int num_blocks_row = (K + BE - 1) / BE;
    const int q8_stride = 8;
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (warp_id >= N)
        return;
    const uint8_t* row_ptr = q_weight + (size_t)warp_id * num_blocks_row * BS;
    float sum = 0.0f;
    int blocks_per_thread = (num_blocks_row + 31) / 32;
    for (int b = 0; b < blocks_per_thread; ++b) {
        int bi = b * 32 + lane;
        if (bi >= num_blocks_row)
            break;
        const block_q8_1_gemv* row_q8 = x_q8 + (size_t)bi * q8_stride;
#pragma unroll
        for (int iqs = 0; iqs < QI; ++iqs) {
            sum += vec_dot_iq1_s_q8_1(row_ptr, row_q8, bi, iqs);
        }
    }
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);
    if (lane == 0)
        out[warp_id] = sum;
}

void launch_gemv_iq1_s_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                            cudaStream_t stream) {
    ensure_gemv_iq_tables();
    auto* x_q8 = gemv_take_x_q8(x, K, 1, stream);
    int warps_per_block = 8, threads = warps_per_block * 32;
    int grid_blocks = (N + warps_per_block - 1) / warps_per_block;
    gemv_iq1_s_q8_1_kernel<<<grid_blocks, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), out, K, N);
}

__global__ void gemv_iq1_s_q8_1_batch_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                             const uint8_t* __restrict__ q_weight,
                                             float* __restrict__ out, int M, int K, int N) {
    constexpr int BE = 256, BS = 50, QI = 8;
    int num_blocks_row = (K + BE - 1) / BE;
    const int q8_stride = 8;
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    int total_warps = M * N;
    if (warp_id >= total_warps)
        return;
    int m = warp_id / N, n = warp_id % N;
    const block_q8_1_gemv* x_row = x_q8 + (size_t)m * num_blocks_row * q8_stride;
    const uint8_t* w_row = q_weight + (size_t)n * num_blocks_row * BS;
    float sum = 0.0f;
    int blocks_per_thread = (num_blocks_row + 31) / 32;
    for (int b = 0; b < blocks_per_thread; ++b) {
        int bi = b * 32 + lane;
        if (bi >= num_blocks_row)
            break;
        const block_q8_1_gemv* row_q8 = x_row + (size_t)bi * q8_stride;
#pragma unroll
        for (int iqs = 0; iqs < QI; ++iqs) {
            sum += vec_dot_iq1_s_q8_1(w_row, row_q8, bi, iqs);
        }
    }
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);
    if (lane == 0)
        out[m * N + n] = sum;
}

void launch_gemv_iq1_s_q8_1_batch(const float* x, const void* q_weight, float* out, int M, int K,
                                  int N, cudaStream_t stream) {
    ensure_gemv_iq_tables();
    int k_per_row = (K + 31) / 32;
    int num_q8_blocks = M * k_per_row;
    int nb = (K + 255) / 256;
    size_t q8_bytes = (size_t)M * nb * 8 * sizeof(block_q8_1_gemv);
    void* q8_buf = scratch_pool().ensure(q8_bytes);
    auto* x_q8 = static_cast<block_q8_1_gemv*>(q8_buf);
    int q8_threads = 256, q8_blocks = (num_q8_blocks + q8_threads - 1) / q8_threads;
    quantize_q8_1_kernel<<<q8_blocks, q8_threads, 0, stream>>>(x, x_q8, K, M);
    int warps_per_block = 8, threads = warps_per_block * 32;
    int total_warps = M * N;
    int grid_blocks = (total_warps + warps_per_block - 1) / warps_per_block;
    gemv_iq1_s_q8_1_batch_kernel<<<grid_blocks, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), out, M, K, N);
}

// ============================================================================
// FFN Up Fused: Q3_K gate + Q4_K up (M=1, decode) - Q8_1 pre-quantization + dp4a
// ============================================================================
// Computes: out[i] = SiLU(x @ gate_row_i) * (x @ up_row_i)
// Key optimization: quantize x to Q8_1 only once, shared between gate and up.
// Gate weights are Q3_K, up weights are Q4_K (Q3_K_M mixed quantization).

template <bool BALANCED>
__global__ void ffn_up_fused_q3k_q4k_kernel(
    const block_q8_1_gemv* __restrict__ x_q8,
    const uint8_t* __restrict__ q_gate,  // Q3_K weights [N, K]
    const uint8_t* __restrict__ q_up,    // Q4_K weights [N, K]
    float* __restrict__ out, int K, int N) {
    constexpr int Q3K_BE = 256;
    constexpr int Q3K_BS = 110;
    constexpr int Q4K_BS = 144;
    int num_blocks_row = (K + Q3K_BE - 1) / Q3K_BE;

    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;

    if (warp_id >= N)
        return;

    // Row pointers for gate (Q3_K) and up (Q4_K)
    const uint8_t* gate_row = q_gate + (size_t)warp_id * num_blocks_row * Q3K_BS;
    const uint8_t* up_row = q_up + (size_t)warp_id * num_blocks_row * Q4K_BS;

    // Q8_1 strides per super-block
    const int q8_stride_q3k = GEMV_QR3_K * GEMV_QI3_K / GEMV_QI8_1;  // = 8
    const int q8_stride_q4k = GEMV_QR4_K * GEMV_QI4_K / GEMV_QI8_1;  // = 8

    float gate_sum = 0.0f;
    float up_sum = 0.0f;

    if (BALANCED) {
        // (super-block, iqs) 二维任务铺满 32 lanes。Q3_K 的 QI=16 (step 1)
        // 与 Q4_K 的 QI=32 (step 2) 任务数同为 16, 可共用同一 t 索引。
        constexpr int TPB = GEMV_QI3_K;
        const int total_tasks = num_blocks_row * TPB;
        for (int t = lane; t < total_tasks; t += 32) {
            const int bi = t / TPB;
            const int i = t % TPB;
            const block_q8_1_gemv* row_q8 = x_q8 + (size_t)bi * q8_stride_q3k;
            const block_q8_1_gemv* up_q8 = x_q8 + (size_t)bi * q8_stride_q4k;
            gate_sum += vec_dot_q3_K_q8_1(gate_row, row_q8, bi, i);
            up_sum += vec_dot_q4_K_q8_1(up_row, up_q8, bi, i * 2);
        }
    } else {
        int blocks_per_thread = (num_blocks_row + 31) / 32;
        for (int b = 0; b < blocks_per_thread; ++b) {
            int bi = b * 32 + lane;
            if (bi >= num_blocks_row)
                break;
            const block_q8_1_gemv* row_q8 = x_q8 + (size_t)bi * q8_stride_q3k;
#pragma unroll
            for (int iqs = 0; iqs < GEMV_QI3_K; ++iqs)
                gate_sum += vec_dot_q3_K_q8_1(gate_row, row_q8, bi, iqs);
            const block_q8_1_gemv* up_q8 = x_q8 + (size_t)bi * q8_stride_q4k;
#pragma unroll
            for (int iqs = 0; iqs < GEMV_QI4_K; iqs += 2)
                up_sum += vec_dot_q4_K_q8_1(up_row, up_q8, bi, iqs);
        }
    }

    // Warp reduce both sums
    gate_sum += __shfl_down_sync(0xFFFFFFFF, gate_sum, 16);
    gate_sum += __shfl_down_sync(0xFFFFFFFF, gate_sum, 8);
    gate_sum += __shfl_down_sync(0xFFFFFFFF, gate_sum, 4);
    gate_sum += __shfl_down_sync(0xFFFFFFFF, gate_sum, 2);
    gate_sum += __shfl_down_sync(0xFFFFFFFF, gate_sum, 1);

    up_sum += __shfl_down_sync(0xFFFFFFFF, up_sum, 16);
    up_sum += __shfl_down_sync(0xFFFFFFFF, up_sum, 8);
    up_sum += __shfl_down_sync(0xFFFFFFFF, up_sum, 4);
    up_sum += __shfl_down_sync(0xFFFFFFFF, up_sum, 2);
    up_sum += __shfl_down_sync(0xFFFFFFFF, up_sum, 1);

    if (lane == 0) {
        float silu_gate = gate_sum / (1.0f + __expf(-gate_sum));
        out[warp_id] = silu_gate * up_sum;
    }
}

void launch_ffn_up_fused_q3k_q4k(const float* x, const void* q_gate, const void* q_up, float* out,
                                 int K, int intermediate_dim, cudaStream_t stream) {
    stream = ::forge::cuda::route(stream);  // CUDA Graph capture routing
    // Step 1: Quantize x to Q8_1 ONCE (shared by both gate and up)
    auto* x_q8 = gemv_take_x_q8(x, K, 1, stream);

    // Step 2: Launch fused gate+up kernel
    int warps_per_block = 8;
    int threads = warps_per_block * 32;
    int grid_blocks = (intermediate_dim + warps_per_block - 1) / warps_per_block;
    if (ffn_old_task_map())
        ffn_up_fused_q3k_q4k_kernel<false><<<grid_blocks, threads, 0, stream>>>(
            x_q8, static_cast<const uint8_t*>(q_gate), static_cast<const uint8_t*>(q_up), out, K,
            intermediate_dim);
    else
        ffn_up_fused_q3k_q4k_kernel<true><<<grid_blocks, threads, 0, stream>>>(
            x_q8, static_cast<const uint8_t*>(q_gate), static_cast<const uint8_t*>(q_up), out, K,
            intermediate_dim);
}

// ============================================================================
// FFN Up Fused: Q3_K gate + Q3_K up (M=1, decode) - Q8_1 pre-quantization + dp4a
// ============================================================================
// Computes: out[i] = SiLU(x @ gate_row_i) * (x @ up_row_i)
// Key optimization: quantize x to Q8_1 only once, shared between gate and up.
// Both gate and up weights are Q3_K.

template <bool BALANCED>
__global__ void ffn_up_fused_q3k_q3k_kernel(
    const block_q8_1_gemv* __restrict__ x_q8,
    const uint8_t* __restrict__ q_gate,  // Q3_K weights [N, K]
    const uint8_t* __restrict__ q_up,    // Q3_K weights [N, K]
    float* __restrict__ out, int K, int N) {
    constexpr int Q3K_BE = 256;
    constexpr int Q3K_BS = 110;
    int num_blocks_row = (K + Q3K_BE - 1) / Q3K_BE;

    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;

    if (warp_id >= N)
        return;

    // Row pointers for gate and up (both Q3_K)
    const uint8_t* gate_row = q_gate + (size_t)warp_id * num_blocks_row * Q3K_BS;
    const uint8_t* up_row = q_up + (size_t)warp_id * num_blocks_row * Q3K_BS;

    const int q8_stride = GEMV_QR3_K * GEMV_QI3_K / GEMV_QI8_1;  // = 8

    float gate_sum = 0.0f;
    float up_sum = 0.0f;

    if (BALANCED) {
        constexpr int TPB = GEMV_QI3_K;
        const int total_tasks = num_blocks_row * TPB;
        for (int t = lane; t < total_tasks; t += 32) {
            const int bi = t / TPB;
            const int iqs = t % TPB;
            const block_q8_1_gemv* row_q8 = x_q8 + (size_t)bi * q8_stride;
            gate_sum += vec_dot_q3_K_q8_1(gate_row, row_q8, bi, iqs);
            up_sum += vec_dot_q3_K_q8_1(up_row, row_q8, bi, iqs);
        }
    } else {
        int blocks_per_thread = (num_blocks_row + 31) / 32;
        for (int b = 0; b < blocks_per_thread; ++b) {
            int bi = b * 32 + lane;
            if (bi >= num_blocks_row)
                break;
            const block_q8_1_gemv* row_q8 = x_q8 + (size_t)bi * q8_stride;
#pragma unroll
            for (int iqs = 0; iqs < GEMV_QI3_K; ++iqs)
                gate_sum += vec_dot_q3_K_q8_1(gate_row, row_q8, bi, iqs);
#pragma unroll
            for (int iqs = 0; iqs < GEMV_QI3_K; ++iqs)
                up_sum += vec_dot_q3_K_q8_1(up_row, row_q8, bi, iqs);
        }
    }

    // Warp reduce both sums
    gate_sum += __shfl_down_sync(0xFFFFFFFF, gate_sum, 16);
    gate_sum += __shfl_down_sync(0xFFFFFFFF, gate_sum, 8);
    gate_sum += __shfl_down_sync(0xFFFFFFFF, gate_sum, 4);
    gate_sum += __shfl_down_sync(0xFFFFFFFF, gate_sum, 2);
    gate_sum += __shfl_down_sync(0xFFFFFFFF, gate_sum, 1);

    up_sum += __shfl_down_sync(0xFFFFFFFF, up_sum, 16);
    up_sum += __shfl_down_sync(0xFFFFFFFF, up_sum, 8);
    up_sum += __shfl_down_sync(0xFFFFFFFF, up_sum, 4);
    up_sum += __shfl_down_sync(0xFFFFFFFF, up_sum, 2);
    up_sum += __shfl_down_sync(0xFFFFFFFF, up_sum, 1);

    if (lane == 0) {
        float silu_gate = gate_sum / (1.0f + __expf(-gate_sum));
        out[warp_id] = silu_gate * up_sum;
    }
}

void launch_ffn_up_fused_q3k_q3k(const float* x, const void* q_gate, const void* q_up, float* out,
                                 int K, int intermediate_dim, cudaStream_t stream) {
    stream = ::forge::cuda::route(stream);  // CUDA Graph capture routing
    // Step 1: Quantize x to Q8_1 ONCE (shared by both gate and up)
    auto* x_q8 = gemv_take_x_q8(x, K, 1, stream);

    // Step 2: Launch fused gate+up kernel
    int warps_per_block = 8;
    int threads = warps_per_block * 32;
    int grid_blocks = (intermediate_dim + warps_per_block - 1) / warps_per_block;
    if (ffn_old_task_map())
        ffn_up_fused_q3k_q3k_kernel<false><<<grid_blocks, threads, 0, stream>>>(
            x_q8, static_cast<const uint8_t*>(q_gate), static_cast<const uint8_t*>(q_up), out, K,
            intermediate_dim);
    else
        ffn_up_fused_q3k_q3k_kernel<true><<<grid_blocks, threads, 0, stream>>>(
            x_q8, static_cast<const uint8_t*>(q_gate), static_cast<const uint8_t*>(q_up), out, K,
            intermediate_dim);
}

// ============================================================================
// FFN Up Fused Q2_K (M=1, decode) - Q8_1 pre-quantization + dp4a
// ============================================================================
// Computes: out[i] = SiLU(x @ gate_row_i) * (x @ up_row_i)
// Key optimization: quantize x to Q8_1 only once, shared between gate and up.

template <bool BALANCED>
__global__ void ffn_up_fused_q2k_q2k_kernel(
    const block_q8_1_gemv* __restrict__ x_q8,
    const uint8_t* __restrict__ q_gate,  // Q2_K weights [N, K]
    const uint8_t* __restrict__ q_up,    // Q2_K weights [N, K]
    float* __restrict__ out, int K, int N) {
    constexpr int Q2K_BE = 256;  // elements per super-block
    constexpr int Q2K_BS = 84;   // bytes per Q2_K block
    int num_blocks_row = (K + Q2K_BE - 1) / Q2K_BE;

    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;

    if (warp_id >= N)
        return;

    const uint8_t* gate_row = q_gate + (size_t)warp_id * num_blocks_row * Q2K_BS;
    const uint8_t* up_row = q_up + (size_t)warp_id * num_blocks_row * Q2K_BS;

    const int q8_stride = GEMV_QR2_K * GEMV_QI2_K / GEMV_QI8_1;  // = 8

    float gate_sum = 0.0f;
    float up_sum = 0.0f;

    if (BALANCED) {
        constexpr int TPB = GEMV_QI2_K;
        const int total_tasks = num_blocks_row * TPB;
        for (int t = lane; t < total_tasks; t += 32) {
            const int bi = t / TPB;
            const int iqs = t % TPB;
            const block_q8_1_gemv* row_q8 = x_q8 + (size_t)bi * q8_stride;
            gate_sum += vec_dot_q2_K_q8_1(gate_row, row_q8, bi, iqs);
            up_sum += vec_dot_q2_K_q8_1(up_row, row_q8, bi, iqs);
        }
    } else {
        int blocks_per_thread = (num_blocks_row + 31) / 32;
        for (int b = 0; b < blocks_per_thread; ++b) {
            int bi = b * 32 + lane;
            if (bi >= num_blocks_row)
                break;
            const block_q8_1_gemv* row_q8 = x_q8 + (size_t)bi * q8_stride;
#pragma unroll
            for (int iqs = 0; iqs < GEMV_QI2_K; ++iqs)
                gate_sum += vec_dot_q2_K_q8_1(gate_row, row_q8, bi, iqs);
#pragma unroll
            for (int iqs = 0; iqs < GEMV_QI2_K; ++iqs)
                up_sum += vec_dot_q2_K_q8_1(up_row, row_q8, bi, iqs);
        }
    }

    // Warp reduce both sums
    gate_sum += __shfl_down_sync(0xFFFFFFFF, gate_sum, 16);
    gate_sum += __shfl_down_sync(0xFFFFFFFF, gate_sum, 8);
    gate_sum += __shfl_down_sync(0xFFFFFFFF, gate_sum, 4);
    gate_sum += __shfl_down_sync(0xFFFFFFFF, gate_sum, 2);
    gate_sum += __shfl_down_sync(0xFFFFFFFF, gate_sum, 1);

    up_sum += __shfl_down_sync(0xFFFFFFFF, up_sum, 16);
    up_sum += __shfl_down_sync(0xFFFFFFFF, up_sum, 8);
    up_sum += __shfl_down_sync(0xFFFFFFFF, up_sum, 4);
    up_sum += __shfl_down_sync(0xFFFFFFFF, up_sum, 2);
    up_sum += __shfl_down_sync(0xFFFFFFFF, up_sum, 1);

    if (lane == 0) {
        float silu_gate = gate_sum / (1.0f + __expf(-gate_sum));
        out[warp_id] = silu_gate * up_sum;
    }
}

void launch_ffn_up_fused_q2k_q2k(const float* x, const void* q_gate, const void* q_up, float* out,
                                 int K, int intermediate_dim, cudaStream_t stream) {
    stream = ::forge::cuda::route(stream);  // CUDA Graph capture routing
    // Step 1: Quantize x to Q8_1 ONCE (shared by both gate and up)
    auto* x_q8 = gemv_take_x_q8(x, K, 1, stream);

    // Step 2: Launch fused gate+up kernel
    int warps_per_block = 8;
    int threads = warps_per_block * 32;
    int grid_blocks = (intermediate_dim + warps_per_block - 1) / warps_per_block;
    if (ffn_old_task_map())
        ffn_up_fused_q2k_q2k_kernel<false><<<grid_blocks, threads, 0, stream>>>(
            x_q8, static_cast<const uint8_t*>(q_gate), static_cast<const uint8_t*>(q_up), out, K,
            intermediate_dim);
    else
        ffn_up_fused_q2k_q2k_kernel<true><<<grid_blocks, threads, 0, stream>>>(
            x_q8, static_cast<const uint8_t*>(q_gate), static_cast<const uint8_t*>(q_up), out, K,
            intermediate_dim);
}

// ============================================================================
// FFN Up Fused Q4_0 (M=1, decode) - Q8_1 pre-quantization + dp4a
// ============================================================================
// Computes: out[i] = SiLU(x @ gate_row_i) * (x @ up_row_i)
// Key optimization: quantize x to Q8_1 only once, shared between gate and up.
// Uses dp4a for int8×int8 dot product instead of FP32 scalar.

__global__ void ffn_up_fused_q4_0_q8_1_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                              const uint8_t* __restrict__ q_w1,
                                              const uint8_t* __restrict__ q_w3,
                                              float* __restrict__ out, int K, int N) {
    constexpr int Q4_0_BLOCK_SIZE = 18;
    constexpr int BLOCK_ELEMS = 32;
    int num_blocks_row = (K + BLOCK_ELEMS - 1) / BLOCK_ELEMS;

    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;

    if (warp_id >= N)
        return;

    const uint8_t* w1_row = q_w1 + (size_t)warp_id * num_blocks_row * Q4_0_BLOCK_SIZE;
    const uint8_t* w3_row = q_w3 + (size_t)warp_id * num_blocks_row * Q4_0_BLOCK_SIZE;

    float gate_sum = 0.0f;
    float up_sum = 0.0f;
    int blocks_per_thread = (num_blocks_row + 31) / 32;

    for (int b = 0; b < blocks_per_thread; ++b) {
        int bi = b * 32 + lane;
        if (bi >= num_blocks_row)
            break;

        // Preload Q8_1 words + bsum once for both gate and up rows.
        q8_1_preloaded q8;
        load_q8_1_block(x_q8 + bi, q8);
        gate_sum += vec_dot_q4_0_q8_1_preloaded(w1_row + (size_t)bi * Q4_0_BLOCK_SIZE, q8);
        up_sum += vec_dot_q4_0_q8_1_preloaded(w3_row + (size_t)bi * Q4_0_BLOCK_SIZE, q8);
    }

    // Warp reduce
    gate_sum += __shfl_down_sync(0xFFFFFFFF, gate_sum, 16);
    gate_sum += __shfl_down_sync(0xFFFFFFFF, gate_sum, 8);
    gate_sum += __shfl_down_sync(0xFFFFFFFF, gate_sum, 4);
    gate_sum += __shfl_down_sync(0xFFFFFFFF, gate_sum, 2);
    gate_sum += __shfl_down_sync(0xFFFFFFFF, gate_sum, 1);

    up_sum += __shfl_down_sync(0xFFFFFFFF, up_sum, 16);
    up_sum += __shfl_down_sync(0xFFFFFFFF, up_sum, 8);
    up_sum += __shfl_down_sync(0xFFFFFFFF, up_sum, 4);
    up_sum += __shfl_down_sync(0xFFFFFFFF, up_sum, 2);
    up_sum += __shfl_down_sync(0xFFFFFFFF, up_sum, 1);

    if (lane == 0) {
        float silu_gate = gate_sum / (1.0f + __expf(-gate_sum));
        out[warp_id] = silu_gate * up_sum;
    }
}

void launch_ffn_up_fused_q4_0_q8_1(const float* x, const void* q_w1, const void* q_w3, float* out,
                                   int K, int intermediate_dim, cudaStream_t stream) {
    stream = ::forge::cuda::route(stream);  // CUDA Graph capture routing
    // Step 1: Quantize x to Q8_1 (shared-x slot aware; self-quantizes on miss)
    auto* x_q8 = gemv_take_x_q8(x, K, 1, stream);

    // Step 2: Launch fused gate+up+SiLU kernel
    constexpr int warps_per_block = 8;
    int threads = warps_per_block * 32;
    int grid_blocks = (intermediate_dim + warps_per_block - 1) / warps_per_block;

    ffn_up_fused_q4_0_q8_1_kernel<<<grid_blocks, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_w1), static_cast<const uint8_t*>(q_w3), out, K,
        intermediate_dim);
}

// ============================================================================
// FFN Down Fused Q4_0 (M=1, decode) - Q8_1 pre-quantization + dp4a + residual
// ============================================================================
// Computes: out[i] = (ffn_mid @ w2_row_i) + residual[i]
// Tiled: each warp processes ROWS_PER_WARP output rows to reuse ffn_mid Q8_1.

template <int ROWS_PER_WARP>
__global__ void ffn_down_fused_q4_0_q8_1_tiled_kernel(
    const block_q8_1_gemv* __restrict__ ffn_mid_q8, const uint8_t* __restrict__ q_w2,
    const float* __restrict__ residual, float* __restrict__ out, int K, int N) {
    constexpr int Q4_0_BLOCK_SIZE = 18;
    constexpr int BLOCK_ELEMS = 32;
    int num_blocks_row = (K + BLOCK_ELEMS - 1) / BLOCK_ELEMS;

    int global_warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;

    int first_row = global_warp_id * ROWS_PER_WARP;
    if (first_row >= N)
        return;

    float sums[ROWS_PER_WARP];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r)
        sums[r] = 0.0f;

    int blocks_per_thread = (num_blocks_row + 31) / 32;

    for (int b = 0; b < blocks_per_thread; ++b) {
        int bi = b * 32 + lane;
        if (bi >= num_blocks_row)
            break;

        // Q8_1 block preloaded once and shared across all output rows.
        q8_1_preloaded q8;
        load_q8_1_block(ffn_mid_q8 + bi, q8);

#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            int row = first_row + r;
            if (row >= N)
                break;
            const uint8_t* block_ptr = q_w2 + (size_t)row * num_blocks_row * Q4_0_BLOCK_SIZE +
                                       (size_t)bi * Q4_0_BLOCK_SIZE;
            sums[r] += vec_dot_q4_0_q8_1_preloaded(block_ptr, q8);
        }
    }

    // Warp reduce and write results for each row
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        int row = first_row + r;
        if (row >= N)
            break;

        float s = sums[r];
        s += __shfl_down_sync(0xFFFFFFFF, s, 16);
        s += __shfl_down_sync(0xFFFFFFFF, s, 8);
        s += __shfl_down_sync(0xFFFFFFFF, s, 4);
        s += __shfl_down_sync(0xFFFFFFFF, s, 2);
        s += __shfl_down_sync(0xFFFFFFFF, s, 1);

        if (lane == 0) {
            out[row] = s + residual[row];
        }
    }
}

void launch_ffn_down_fused_q4_0_q8_1(const float* ffn_mid, const void* q_w2, const float* residual,
                                     float* out, int K, int hidden_dim, cudaStream_t stream) {
    // Step 1: Quantize ffn_mid to Q8_1 format
    int num_q8_blocks = (K + 31) / 32;
    int nb = (K + 255) / 256;
    size_t q8_bytes = (size_t)nb * 8 * sizeof(block_q8_1_gemv);
    void* q8_buf = scratch_pool().ensure(q8_bytes);
    auto* ffn_mid_q8 = static_cast<block_q8_1_gemv*>(q8_buf);

    int q8_threads = 256;
    int q8_blocks = (num_q8_blocks + q8_threads - 1) / q8_threads;
    quantize_q8_1_kernel<<<q8_blocks, q8_threads, 0, stream>>>(ffn_mid, ffn_mid_q8, K, 1);

    // Step 2: Launch tiled fused down+residual kernel
    constexpr int ROWS_PER_WARP = 4;
    int warps_per_block = 8;
    int threads = warps_per_block * 32;
    int num_warps = (hidden_dim + ROWS_PER_WARP - 1) / ROWS_PER_WARP;
    int blocks = (num_warps + warps_per_block - 1) / warps_per_block;
    ffn_down_fused_q4_0_q8_1_tiled_kernel<ROWS_PER_WARP><<<blocks, threads, 0, stream>>>(
        ffn_mid_q8, static_cast<const uint8_t*>(q_w2), residual, out, K, hidden_dim);
}

// ============================================================================
// FFN Down Fused Q4_1 (M=1, decode) - Q8_1 pre-quantization + dp4a + residual
// ============================================================================
// Same tiled scheme as Q4_0; Q4_1 blocks are 20 bytes (d, m, qs[16]) so the
// scale pair and qs are naturally 4-byte aligned.

template <int ROWS_PER_WARP>
__global__ void ffn_down_fused_q4_1_q8_1_tiled_kernel(
    const block_q8_1_gemv* __restrict__ ffn_mid_q8, const uint8_t* __restrict__ q_w2,
    const float* __restrict__ residual, float* __restrict__ out, int K, int N) {
    constexpr int Q4_1_BLOCK_SIZE = 20;
    constexpr int BLOCK_ELEMS = 32;
    int num_blocks_row = (K + BLOCK_ELEMS - 1) / BLOCK_ELEMS;

    int global_warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;

    int first_row = global_warp_id * ROWS_PER_WARP;
    if (first_row >= N)
        return;

    float sums[ROWS_PER_WARP];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r)
        sums[r] = 0.0f;

    int blocks_per_thread = (num_blocks_row + 31) / 32;

    for (int b = 0; b < blocks_per_thread; ++b) {
        int bi = b * 32 + lane;
        if (bi >= num_blocks_row)
            break;

        q8_1_preloaded q8;
        load_q8_1_block(ffn_mid_q8 + bi, q8);

#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            int row = first_row + r;
            if (row >= N)
                break;
            const uint8_t* block_ptr = q_w2 + (size_t)row * num_blocks_row * Q4_1_BLOCK_SIZE +
                                       (size_t)bi * Q4_1_BLOCK_SIZE;
            sums[r] += vec_dot_q4_1_q8_1_preloaded(block_ptr, q8);
        }
    }

#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        int row = first_row + r;
        if (row >= N)
            break;

        float s = sums[r];
        s += __shfl_down_sync(0xFFFFFFFF, s, 16);
        s += __shfl_down_sync(0xFFFFFFFF, s, 8);
        s += __shfl_down_sync(0xFFFFFFFF, s, 4);
        s += __shfl_down_sync(0xFFFFFFFF, s, 2);
        s += __shfl_down_sync(0xFFFFFFFF, s, 1);

        if (lane == 0) {
            out[row] = s + residual[row];
        }
    }
}

void launch_ffn_down_fused_q4_1_q8_1(const float* ffn_mid, const void* q_w2, const float* residual,
                                     float* out, int K, int hidden_dim, cudaStream_t stream) {
    // Step 1: Quantize ffn_mid to Q8_1 format
    int num_q8_blocks = (K + 31) / 32;
    int nb = (K + 255) / 256;
    size_t q8_bytes = (size_t)nb * 8 * sizeof(block_q8_1_gemv);
    void* q8_buf = scratch_pool().ensure(q8_bytes);
    auto* ffn_mid_q8 = static_cast<block_q8_1_gemv*>(q8_buf);

    int q8_threads = 256;
    int q8_blocks = (num_q8_blocks + q8_threads - 1) / q8_threads;
    quantize_q8_1_kernel<<<q8_blocks, q8_threads, 0, stream>>>(ffn_mid, ffn_mid_q8, K, 1);

    // Step 2: Launch tiled fused down+residual kernel
    constexpr int ROWS_PER_WARP = 4;
    int warps_per_block = 8;
    int threads = warps_per_block * 32;
    int num_warps = (hidden_dim + ROWS_PER_WARP - 1) / ROWS_PER_WARP;
    int blocks = (num_warps + warps_per_block - 1) / warps_per_block;
    ffn_down_fused_q4_1_q8_1_tiled_kernel<ROWS_PER_WARP><<<blocks, threads, 0, stream>>>(
        ffn_mid_q8, static_cast<const uint8_t*>(q_w2), residual, out, K, hidden_dim);
}

// ============================================================================
// Output Proj Q4_0 (M=1, decode, large N) - Q8_1 + dp4a + multi-warp split-K
// ============================================================================
// Specialized for lm_head where N (vocab_size) is very large (e.g., 152064).
// Uses multiple warps per row (Split-K) to keep GPU busy.
// Each warp handles a subset of K-blocks for one row, atomicAdd to combine.
// Uses dp4a for int8×int8 dot product instead of FP32 scalar.

// Cooperative reduction: one CUDA block per output row. The block's warps split
// the K-dimension (split-K); each warp reduces its K-subset, warps combine via
// shared memory, and a single thread writes out[row]. No memset and no atomicAdd,
// so the result is deterministic across runs (bit-exact reproducibility).
__global__ void output_proj_q4_0_q8_1_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                             const uint8_t* __restrict__ q_weight,
                                             float* __restrict__ out, int K, int N,
                                             int warps_per_row) {
    constexpr int Q4_0_BLOCK_SIZE = 18;
    constexpr int BLOCK_ELEMS = 32;
    int num_blocks_row = (K + BLOCK_ELEMS - 1) / BLOCK_ELEMS;

    int row = blockIdx.x;
    if (row >= N)
        return;

    int lane = threadIdx.x % 32;
    int sub_warp = threadIdx.x / 32;
    if (sub_warp >= warps_per_row)
        return;

    const uint8_t* row_ptr = q_weight + (size_t)row * num_blocks_row * Q4_0_BLOCK_SIZE;

    int blocks_per_sub = (num_blocks_row + warps_per_row - 1) / warps_per_row;
    int start_block = sub_warp * blocks_per_sub;
    int end_block = min(start_block + blocks_per_sub, num_blocks_row);

    float sum = 0.0f;

    for (int bi = start_block + lane; bi < end_block; bi += 32) {
        const uint8_t* block_ptr = row_ptr + (size_t)bi * Q4_0_BLOCK_SIZE;
        const block_q8_1_gemv* q8_blk = x_q8 + bi;
        sum += vec_dot_q4_0_q8_1(block_ptr, q8_blk);
    }

    // Warp reduce
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);

    // Block reduce via shared memory: one float per warp.
    extern __shared__ float warp_sums[];
    if (lane == 0)
        warp_sums[sub_warp] = sum;
    __syncthreads();

    if (sub_warp == 0) {
        float total = 0.0f;
        for (int w = lane; w < warps_per_row; w += 32) {
            total += warp_sums[w];
        }
        total += __shfl_down_sync(0xFFFFFFFF, total, 16);
        total += __shfl_down_sync(0xFFFFFFFF, total, 8);
        total += __shfl_down_sync(0xFFFFFFFF, total, 4);
        total += __shfl_down_sync(0xFFFFFFFF, total, 2);
        total += __shfl_down_sync(0xFFFFFFFF, total, 1);
        if (lane == 0) {
            out[row] = total;
        }
    }
}

void launch_output_proj_q4_0_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                                  cudaStream_t stream) {
    // Step 1: Quantize x to Q8_1 format
    auto* x_q8 = gemv_take_x_q8(x, K, 1, stream);

    // Step 2: one block per output row (split-K), cooperative block reduction.
    int num_blocks_row = (K + 31) / 32;
    int warps_per_row = (num_blocks_row + 31) / 32;
    if (warps_per_row < 1)
        warps_per_row = 1;
    if (warps_per_row > 16)
        warps_per_row = 16;

    int threads = warps_per_row * 32;
    int blocks = N;
    size_t shared_bytes = (size_t)warps_per_row * sizeof(float);
    output_proj_q4_0_q8_1_kernel<<<blocks, threads, shared_bytes, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), out, K, N, warps_per_row);
}

// ============================================================================
// Output Proj Q4_K (M=1, decode, large N) - Q8_1 + dp4a + cooperative split-K
// ============================================================================
// Mirrors output_proj_q4_0_q8_1_kernel: one CUDA block per output row, warps
// split the K-dimension (super-blocks), warp/block reduce via shared memory,
// single thread writes out[row]. No memset, no atomicAdd -> deterministic.
// Each Q4_K super-block (256 elems, 144 B) maps to 8 Q8_1 blocks and 16 iqs
// steps; the (super-block, iqs) tasks are spread over all 32 lanes of a warp.
__global__ void output_proj_q4_k_q8_1_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                             const uint8_t* __restrict__ q_weight,
                                             float* __restrict__ out, int K, int N,
                                             int warps_per_row) {
    constexpr int Q4K_BE = 256;
    constexpr int Q4K_BS = 144;
    const int num_blocks_row = (K + Q4K_BE - 1) / Q4K_BE;
    const int q8_stride_per_q4k = GEMV_QR4_K * GEMV_QI4_K / GEMV_QI8_1;  // = 8
    const int tasks_per_block = GEMV_QI4_K / 2;                          // 16
    const int total_tasks = num_blocks_row * tasks_per_block;

    const int row = blockIdx.x;
    if (row >= N)
        return;
    const int lane = threadIdx.x % 32;
    const int sub_warp = threadIdx.x / 32;
    if (sub_warp >= warps_per_row)
        return;

    const uint8_t* row_ptr = q_weight + (size_t)row * num_blocks_row * Q4K_BS;

    // Split the flattened (super-block, iqs) task space across the row's warps.
    const int tasks_per_sub = (total_tasks + warps_per_row - 1) / warps_per_row;
    const int start_task = sub_warp * tasks_per_sub;
    const int end_task = min(start_task + tasks_per_sub, total_tasks);

    float sum = 0.0f;
    for (int t = start_task + lane; t < end_task; t += 32) {
        const int bi = t / tasks_per_block;
        const int iqs = (t % tasks_per_block) * 2;
        const block_q8_1_gemv* row_q8 = x_q8 + (size_t)bi * q8_stride_per_q4k;
        sum += vec_dot_q4_K_q8_1(row_ptr, row_q8, bi, iqs);
    }

    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);

    extern __shared__ float warp_sums[];
    if (lane == 0)
        warp_sums[sub_warp] = sum;
    __syncthreads();

    if (sub_warp == 0) {
        float total = 0.0f;
        for (int w = lane; w < warps_per_row; w += 32)
            total += warp_sums[w];
        total += __shfl_down_sync(0xFFFFFFFF, total, 16);
        total += __shfl_down_sync(0xFFFFFFFF, total, 8);
        total += __shfl_down_sync(0xFFFFFFFF, total, 4);
        total += __shfl_down_sync(0xFFFFFFFF, total, 2);
        total += __shfl_down_sync(0xFFFFFFFF, total, 1);
        if (lane == 0)
            out[row] = total;
    }
}

void launch_output_proj_q4_k_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                                  cudaStream_t stream) {
    stream = ::forge::cuda::route(stream);
    if (K % 256 != 0)
        return;
    auto* x_q8 = gemv_take_x_q8(x, K, 1, stream);
    // Each warp covers ~32 (super-block, iqs) tasks; split K across up to 8
    // warps per row so large-vocab heads saturate memory bandwidth.
    const int total_tasks = ((K + 255) / 256) * (GEMV_QI4_K / 2);
    int warps_per_row = (total_tasks + 31) / 32;
    if (warps_per_row < 1)
        warps_per_row = 1;
    if (warps_per_row > 8)
        warps_per_row = 8;
    int threads = warps_per_row * 32;
    int blocks = N;
    size_t shared_bytes = (size_t)warps_per_row * sizeof(float);
    output_proj_q4_k_q8_1_kernel<<<blocks, threads, shared_bytes, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_weight), out, K, N, warps_per_row);
}

// ============================================================================
// GDN fused projections (decode M==1): shared q8 activation + up to 4 quantized
// weight segments in one launch. Bit-identical to per-weight launch_gemv_*:
// same quantize kernel, same vec_dot, same shuffle-reduce order.
// ============================================================================

template <DataType DT>
__global__ void gdn_proj_fused_kernel(
    const block_q8_1_gemv* __restrict__ x_q8, const uint8_t* __restrict__ w0,
    const uint8_t* __restrict__ w1, const uint8_t* __restrict__ w2, const uint8_t* __restrict__ w3,
    float* __restrict__ o0, float* __restrict__ o1, float* __restrict__ o2, float* __restrict__ o3,
    int n0, int n1, int n2, int total_n, int K) {
    constexpr int BE = 256;
    constexpr int BS = MoeIqTraits<DT>::BS;
    constexpr int QI = MoeIqTraits<DT>::QI;
    constexpr int STEP =
        (DT == DataType::IQ1_M || DT == DataType::IQ1_S || DT == DataType::IQ4_XS) ? 1 : 2;
    const int num_blocks_row = (K + BE - 1) / BE;
    const int q8_stride = 8;
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    if (warp_id >= total_n)
        return;

    // Map global row -> (segment base pointer, segment-local row).
    const uint8_t* seg_w;
    float* seg_o;
    int local;
    if (warp_id < n0) {
        seg_w = w0;
        seg_o = o0;
        local = warp_id;
    } else if (warp_id < n0 + n1) {
        seg_w = w1;
        seg_o = o1;
        local = warp_id - n0;
    } else if (warp_id < n0 + n1 + n2) {
        seg_w = w2;
        seg_o = o2;
        local = warp_id - n0 - n1;
    } else {
        seg_w = w3;
        seg_o = o3;
        local = warp_id - n0 - n1 - n2;
    }
    const uint8_t* row_ptr = seg_w + (size_t)local * num_blocks_row * BS;
    float sum = 0.0f;
    const int blocks_per_thread = (num_blocks_row + 31) / 32;
    for (int b = 0; b < blocks_per_thread; ++b) {
        const int bi = b * 32 + lane;
        if (bi >= num_blocks_row)
            break;
        const block_q8_1_gemv* row_q8 = x_q8 + (size_t)bi * q8_stride;
#pragma unroll
        for (int iqs = 0; iqs < QI; iqs += STEP) {
            sum += moe_iq_vec_dot<DT>(row_ptr, row_q8, bi, iqs);
        }
    }
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);
    if (lane == 0)
        seg_o[local] = sum;
}

template <DataType DT>
void launch_gdn_proj_fused_impl(const float* x, const void* const* w, float* const* outs,
                                const int* Ns, int K, cudaStream_t stream) {
    ensure_gemv_iq_tables();
    const int n0 = Ns[0], n1 = Ns[1], n2 = Ns[2];
    const int total = Ns[0] + Ns[1] + Ns[2] + Ns[3];
    if (total <= 0)
        return;

    auto* x_q8 = gemv_take_x_q8(x, K, 1, stream);

    int warps_per_block = 8, threads = warps_per_block * 32;
    int grid_blocks = (total + warps_per_block - 1) / warps_per_block;
    gdn_proj_fused_kernel<DT><<<grid_blocks, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(w[0]), static_cast<const uint8_t*>(w[1]),
        static_cast<const uint8_t*>(w[2]), static_cast<const uint8_t*>(w[3]), outs[0], outs[1],
        outs[2], outs[3], n0, n1, n2, total, K);
}

void launch_gdn_proj_fused_dt(DataType dt, const float* x, const void* const* w, float* const* outs,
                              const int* Ns, int n_seg, int K, cudaStream_t stream) {
    (void)n_seg;  // fixed 4-lane layout; unused lanes are nullptr/N=0
    switch (dt) {
    case DataType::IQ2_XXS:
        launch_gdn_proj_fused_impl<DataType::IQ2_XXS>(x, w, outs, Ns, K, stream);
        break;
    case DataType::IQ2_S:
        launch_gdn_proj_fused_impl<DataType::IQ2_S>(x, w, outs, Ns, K, stream);
        break;
    case DataType::IQ3_XXS:
        launch_gdn_proj_fused_impl<DataType::IQ3_XXS>(x, w, outs, Ns, K, stream);
        break;
    case DataType::IQ1_M:
        launch_gdn_proj_fused_impl<DataType::IQ1_M>(x, w, outs, Ns, K, stream);
        break;
    case DataType::IQ1_S:
        launch_gdn_proj_fused_impl<DataType::IQ1_S>(x, w, outs, Ns, K, stream);
        break;
    default:
        // Caller must fall back to per-weight matmul_transB for other dtypes.
        break;
    }
}

}  // namespace cuda
}  // namespace forge
