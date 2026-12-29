// =========================================================================
// Ampere/Ada Q4_0 INT8 TensorCore GEMM (dequant-on-the-fly).
//
// Unlike the FP16 dequant + cuBLAS path, this keeps weights in Q4_0 the whole
// time: FP32 activations are quantized to int8 with one fp32 scale per row
// (per-token dynamic quantization), and INT8 mma.sync.m16n8k32 computes the
// 32-K dot products with the Q4_0 per-32-K weight scale. The activation row
// scale is factored out of the K loop and applied once in the epilogue, which
// halves the inner-loop fp32 scaling instructions. No whole-weight FP16
// materialization.
//
// Pipeline: tile 128 N (weight rows) x 128 M (activation rows), BK=128 with
// two shared-memory stages (82.6KB) and 512 threads (16 warps); each warp
// computes 32 N x 32 M (2 m16 x 4 n8 mma tiles = 32 fp32 accumulators/thread).
// Raw weight/activation chunks for tile kt+1 are loaded into registers before
// the mma loop of tile kt, overlaying global-load latency with TensorCore work.
// Weight tiles (4 Q4_0 blocks = 72B per row, always 8-byte aligned) are loaded
// as nine 8-byte chunks per 4-lane row group and reassembled with warp
// shuffles before nibble dequantization, cutting global-load instructions ~4x.
// Output is staged through shared memory for coalesced global stores.
//
// Shared-memory layouts are tuned to remove bank conflicts and LSU pressure:
//   - weight int8 rows: stride 36 ints (128B + 16B pad), 16B-aligned for
//     ldmatrix.x4, padded stride modulo 32 banks == 4
//   - activation int8 rows: stride 40 ints (128B + 32B pad, % 32 banks == 8
//     for conflict-free 8-lane int2 loads); words inside each 32-K block are
//     stored paired as [k0..3, k16..19, k4..7, k20..23, ...] so each mma B
//     fragment (b0=k0..3, b1=k16..19) is a single 8-byte int2 load
//   - weight scales are transposed to [k32_block][row] with stride 132 floats
//
// Interface: launch_mmq_q4_0_ampere(const float* A [M,K], const void* W Q4_0
// [N,K], float* C [M,N], M, K, N, stream).
// =========================================================================
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "cuda_common.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace forge {
namespace cuda {

namespace {

constexpr int MMQ_A_BN = 128;  // weight rows per block
constexpr int MMQ_A_BM = 128;  // activation rows per block
constexpr int MMQ_A_BK = 128;  // K per pipeline stage (4 Q4_0 blocks)
constexpr int MMQ_A_NWARPS = 16;
// Weight rows: 128 K int8 = 32 ints + 4 pad -> stride % 32 banks == 4,
// which keeps the 16-row ldmatrix.x4 phases conflict-free and 16B aligned.
constexpr int MMQ_A_W_STRIDE = 36;
// Activation rows: 32 ints + 8 pad -> stride % 32 banks == 8, preserving the
// conflict-free 8-lane mma-B int2 loads.
constexpr int MMQ_A_A_STRIDE = 40;
constexpr int MMQ_A_D_STRIDE = 132;  // row stride of transposed weight scales
constexpr int MMQ_A_KB = MMQ_A_BK / 32;  // 4 k32 blocks per pipeline stage
constexpr int MMQ_A_SMEM_W_QS = MMQ_A_BN * MMQ_A_W_STRIDE * 4;
constexpr int MMQ_A_SMEM_W_D = MMQ_A_KB * MMQ_A_D_STRIDE * 4;
constexpr int MMQ_A_SMEM_A_QS = MMQ_A_BM * MMQ_A_A_STRIDE * 4;
constexpr int MMQ_A_STAGE_BYTES =
    MMQ_A_SMEM_W_QS + MMQ_A_SMEM_W_D + MMQ_A_SMEM_A_QS;  // 41024
// One per-row activation scale array shared by both stages.
constexpr int MMQ_A_SMEM_A_SCALE = MMQ_A_BM * 4;  // 512B
constexpr int MMQ_A_SMEM_BYTES = 2 * MMQ_A_STAGE_BYTES + MMQ_A_SMEM_A_SCALE;  // 82560
constexpr int MMQ_A_OUT_STRIDE = 132;  // 128 + 4 pad floats for coalesced staging

// Quantize FP32 activations [M, K] -> int8 [M, K] row-major + one fp32 scale
// per row stored as [M]. Pulling the activation scale out of the K loop means
// the mma inner loop only applies the Q4_0 per-32-K weight scale, cutting the
// fp32 scaling instruction count roughly in half and removing the activation
// scale smem traffic. One 256-thread block handles one row (two passes over
// the row; the second pass hits L1/L2 since a row is <= 76KB). Requires
// K % 128 == 0.
__global__ void ampere_quantize_q8_kernel(const float* __restrict__ x,
                                          int8_t* __restrict__ q, float* __restrict__ d,
                                          int M, int K) {
    const int row = blockIdx.x;
    if (row >= M)
        return;
    const int tid = threadIdx.x;
    const int nvec = K >> 2;
    const float4* xv = reinterpret_cast<const float4*>(x + (int64_t)row * K);
    float amax = 0.0f;
    for (int i = tid; i < nvec; i += blockDim.x) {
        const float4 v = xv[i];
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    __shared__ float smax[8];
    if ((tid & 31) == 0)
        smax[tid >> 5] = amax;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? smax[tid] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1)
            v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        if (tid == 0)
            smax[0] = v;
    }
    __syncthreads();
    const float rowmax = smax[0];
    const float inv = rowmax > 0.0f ? 127.0f / rowmax : 0.0f;
    if (tid == 0)
        d[row] = rowmax > 0.0f ? rowmax / 127.0f : 0.0f;
    char4* qv4 = reinterpret_cast<char4*>(q + (int64_t)row * K);
    auto q8 = [inv](float f) {
        float s = f * inv;
        s = fminf(fmaxf(s, -127.0f), 127.0f);
        return (int8_t)__float2int_rn(s);
    };
    for (int i = tid; i < nvec; i += blockDim.x) {
        const float4 v = xv[i];
        qv4[i] = make_char4(q8(v.x), q8(v.y), q8(v.z), q8(v.w));
    }
}

// Fused RMSNorm + dynamic per-row int8 quantization: out_q = quant8(rmsnorm(x) * w)
// and one fp32 scale per row. Mirrors rms_norm_kernel (sum of squares in fp32,
// rsqrt(mean+eps), then x * rms * weight) and ampere_quantize_q8_kernel's
// absmax int8 quantization, but never materializes the normalized fp32 row.
//
// Bit-parity contract: the RMS reduction reproduces rms_norm_kernel's exact
// thread layout (blockDim = min(K, 1024) scalar loop + shfl_down tree), and the
// amax/quantize passes reproduce ampere_quantize_q8_kernel's 256-thread
// float4/xor layout on threads 0..255. With bit-identical rms and identical
// multiply order (x * rms * w), the emitted (q, d) are bit-identical to running
// rms_norm followed by the standalone quantize kernel -- so the fused path can
// be A/B compared and regression-tested as an exact drop-in.
__global__ void ampere_quantize_q8_norm_kernel(const float* __restrict__ x,
                                               const float* __restrict__ norm_w, float eps,
                                               int8_t* __restrict__ q, float* __restrict__ d,
                                               int M, int K) {
    const int row = blockIdx.x;
    if (row >= M)
        return;
    const int tid = threadIdx.x;
    const float* xr = x + (int64_t)row * K;
    const int nvec = K >> 2;
    const float4* xv = reinterpret_cast<const float4*>(xr);
    const float4* wv = reinterpret_cast<const float4*>(norm_w);
    __shared__ float s_sums[32];
    __shared__ float s_rms;
    __shared__ float s_max[8];

    // ---- pass 1: bit-exact copy of rms_norm_kernel's sum-of-squares ----
    float sum_sq = 0.0f;
    for (int i = tid; i < K; i += blockDim.x)
        sum_sq += xr[i] * xr[i];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sum_sq += __shfl_down_sync(0xFFFFFFFFu, sum_sq, off);
    if ((tid & 31) == 0)
        s_sums[tid >> 5] = sum_sq;
    __syncthreads();
    if (tid < 32) {
        float fs = (tid < (blockDim.x >> 5)) ? s_sums[tid] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            fs += __shfl_down_sync(0xFFFFFFFFu, fs, off);
        if (tid == 0)
            s_rms = rsqrtf(fs / (float)K + eps);
    }
    __syncthreads();
    const float rms = s_rms;

    // ---- pass 2: amax of the normalized row, 256-thread layout ----
    const int nq = blockDim.x < 256 ? blockDim.x : 256;
    if (tid < 8)
        s_max[tid] = 0.0f;
    __syncthreads();
    float amax = 0.0f;
    if (tid < nq) {
        for (int i = tid; i < nvec; i += 256) {
            const float4 v = xv[i];
            const float4 w = wv[i];
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x * rms * w.x), fabsf(v.y * rms * w.y)),
                                     fmaxf(fabsf(v.z * rms * w.z), fabsf(v.w * rms * w.w))));
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        if ((tid & 31) == 0)
            s_max[tid >> 5] = amax;
    }
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? s_max[tid] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1)
            v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        if (tid == 0)
            s_max[0] = v;
    }
    __syncthreads();
    const float rowmax = s_max[0];
    const float inv = rowmax > 0.0f ? 127.0f / rowmax : 0.0f;
    if (tid == 0)
        d[row] = rowmax > 0.0f ? rowmax / 127.0f : 0.0f;

    // ---- pass 3: quantize, same 256-thread float4 layout ----
    char4* qv4 = reinterpret_cast<char4*>(q + (int64_t)row * K);
    auto q8 = [inv](float f) {
        float s = f * inv;
        s = fminf(fmaxf(s, -127.0f), 127.0f);
        return (int8_t)__float2int_rn(s);
    };
    if (tid < nq) {
        for (int i = tid; i < nvec; i += 256) {
            const float4 v = xv[i];
            const float4 w = wv[i];
            qv4[i] = make_char4(q8(v.x * rms * w.x), q8(v.y * rms * w.y), q8(v.z * rms * w.z),
                                q8(v.w * rms * w.w));
        }
    }
}

namespace detail {

__device__ __forceinline__ void load_ldmatrix_x4(int (&dst)[4], const int* xs0, int stride) {
    const int lane = threadIdx.x;
    const int* xs = xs0 + (lane & 15) * stride + (lane >> 4) * 4;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
                 : "l"(xs));
}

__device__ __forceinline__ void mma_m16n8k32_s8(int (&D)[4], const int (&A)[4], const int (&B)[2]) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
                 : "=r"(D[0]), "=r"(D[1]), "=r"(D[2]), "=r"(D[3])
                 : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[0]), "r"(B[1]), "r"(0), "r"(0),
                   "r"(0), "r"(0));
}

// Raw weight chunks staged in registers across the compute phase of the
// previous K tile. A BK=128 tile spans 4 blocks: Q4_0 = 4*18 = 72 bytes,
// Q8_0 = 4*34 = 136 bytes, both 8-byte aligned. Each 4-lane group (one weight
// row) loads the segment as 8-byte chunks (coalesced) instead of scalar loads,
// then reassembles each lane's 32-element block via warp shuffles.
template <bool Q8_0>
struct WPrefetchT;

template <>
struct WPrefetchT<false> {
    uint2 cA, cB, cC;
};

// Q8_0: each lane owns one 34B block starting at byte 34*l. It loads 5 aligned
// uint2 (40B) starting at byte 32*l, which fully covers [34*l, 34*l+34) at
// offset 2*l. No warp shuffles needed; the 34B block is extracted in registers.
template <>
struct WPrefetchT<true> {
    uint2 c[5];
};

using WPrefetch = WPrefetchT<false>;

struct APrefetch {
    int4 lo, hi;
};

template <bool Q8_0>
__device__ __forceinline__ void prefetch_w_block(const uint8_t* W_row_ptr, int ktile, int l,
                                                 bool valid, WPrefetchT<Q8_0>& p);

template <>
__device__ __forceinline__ void prefetch_w_block<false>(const uint8_t* W_row_ptr, int ktile, int l,
                                                        bool valid, WPrefetch& p) {
    if (valid) {
        const uint8_t* seg = W_row_ptr + (int64_t)ktile * 72;
        const uint2* chunks = reinterpret_cast<const uint2*>(seg);
        p.cA = chunks[2 * l];
        p.cB = chunks[2 * l + 1];
        p.cC = (l == 0) ? chunks[8] : make_uint2(0, 0);
    } else {
        p.cA = p.cB = p.cC = make_uint2(0, 0);
    }
}

// Q8_0: one 34-byte block = fp16 d (2B) + 32 int8 qs. Block l starts at 34*l,
// so lane l fetches 5 aligned uint2 (40B) from 32*l..32*l+40, which covers its
// 34B block at offset 2*l. Five coalesced 8B loads + register extraction beat
// 17 scalar 16-bit loads; no nibble unpack or warp shuffles are needed.
template <>
__device__ __forceinline__ void prefetch_w_block<true>(const uint8_t* W_row_ptr, int ktile, int l,
                                                       bool valid, WPrefetchT<true>& p) {
    if (valid) {
        const uint2* chunks =
            reinterpret_cast<const uint2*>(W_row_ptr + (int64_t)ktile * 136 + l * 32);
#pragma unroll
        for (int i = 0; i < 5; ++i)
            p.c[i] = chunks[i];
    } else {
#pragma unroll
        for (int i = 0; i < 5; ++i)
            p.c[i] = make_uint2(0, 0);
    }
}

__device__ __forceinline__ void prefetch_a_block(const int8_t* __restrict__ Q_row, int kbase,
                                                 bool valid, APrefetch& p) {
    if (valid) {
        const int8_t* src = Q_row + kbase;
        p.lo = *reinterpret_cast<const int4*>(src);
        p.hi = *reinterpret_cast<const int4*>(src + 16);
    } else {
        p.lo = make_int4(0, 0, 0, 0);
        p.hi = make_int4(0, 0, 0, 0);
    }
}

// Reassemble the 4 Q4_0 blocks of a row segment from the staged 8-byte chunks
// (warp shuffles within each 4-lane group), dequantize to centered int8 and
// store block-scale + 32 weights into the shared-memory stage.
template <bool Q8_0>
__device__ __forceinline__ void store_w_block(int* dst, float* dst_d, int row_off, bool valid,
                                              const WPrefetchT<Q8_0>& p, int l);

template <>
__device__ __forceinline__ void store_w_block<false>(int* dst, float* dst_d, int row_off,
                                                     bool valid, const WPrefetch& p, int l) {
    // Word indices w0..w17 of the 72-byte row segment packed 2 per chunk.
    const uint32_t w4 = __shfl_sync(0xFFFFFFFFu, p.cA.x, 1, 4);
    const uint32_t w8 = __shfl_sync(0xFFFFFFFFu, p.cA.x, 2, 4);
    const uint32_t w12 = __shfl_sync(0xFFFFFFFFu, p.cA.x, 3, 4);
    const uint32_t w13 = __shfl_sync(0xFFFFFFFFu, p.cA.y, 3, 4);
    const uint32_t w16 = __shfl_sync(0xFFFFFFFFu, p.cC.x, 0, 4);
    const uint32_t w17 = __shfl_sync(0xFFFFFFFFu, p.cC.y, 0, 4);
    uint32_t q0, q1, q2, q3, scale_bits;
    if (l == 0) {
        const uint32_t w0 = p.cA.x, w1 = p.cA.y, w2 = p.cB.x, w3 = p.cB.y;
        q0 = (w0 >> 16) | (w1 << 16);
        q1 = (w1 >> 16) | (w2 << 16);
        q2 = (w2 >> 16) | (w3 << 16);
        q3 = (w3 >> 16) | (w4 << 16);
        scale_bits = w0 & 0xFFFFu;
    } else if (l == 1) {
        q0 = p.cA.y;
        q1 = p.cB.x;
        q2 = p.cB.y;
        q3 = w8;
        scale_bits = p.cA.x >> 16;
    } else if (l == 2) {
        const uint32_t w9 = p.cA.y, w10 = p.cB.x, w11 = p.cB.y;
        q0 = (w9 >> 16) | (w10 << 16);
        q1 = (w10 >> 16) | (w11 << 16);
        q2 = (w11 >> 16) | (w12 << 16);
        q3 = (w12 >> 16) | (w13 << 16);
        scale_bits = w9 & 0xFFFFu;
    } else {
        q0 = p.cB.x;
        q1 = p.cB.y;
        q2 = w16;
        q3 = w17;
        scale_bits = p.cA.y >> 16;
    }
    if (valid) {
        // Standard Q4_0 order: bytes 0..15 = low nibbles (K 0..15),
        // bytes 16..31 = high nibbles (K 16..31), biased by -8.
        const uint32_t lo0 = __vsub4(q0 & 0x0F0F0F0Fu, 0x08080808u);
        const uint32_t lo1 = __vsub4(q1 & 0x0F0F0F0Fu, 0x08080808u);
        const uint32_t lo2 = __vsub4(q2 & 0x0F0F0F0Fu, 0x08080808u);
        const uint32_t lo3 = __vsub4(q3 & 0x0F0F0F0Fu, 0x08080808u);
        const uint32_t hi0 = __vsub4((q0 >> 4) & 0x0F0F0F0Fu, 0x08080808u);
        const uint32_t hi1 = __vsub4((q1 >> 4) & 0x0F0F0F0Fu, 0x08080808u);
        const uint32_t hi2 = __vsub4((q2 >> 4) & 0x0F0F0F0Fu, 0x08080808u);
        const uint32_t hi3 = __vsub4((q3 >> 4) & 0x0F0F0F0Fu, 0x08080808u);
        *reinterpret_cast<int4*>(dst) = make_int4((int)lo0, (int)lo1, (int)lo2, (int)lo3);
        *reinterpret_cast<int4*>(dst + 4) = make_int4((int)hi0, (int)hi1, (int)hi2, (int)hi3);
        uint16_t db = (uint16_t)scale_bits;
        dst_d[row_off] = __half2float(*reinterpret_cast<const __half*>(&db));
    } else {
        *reinterpret_cast<int4*>(dst) = make_int4(0, 0, 0, 0);
        *reinterpret_cast<int4*>(dst + 4) = make_int4(0, 0, 0, 0);
        dst_d[row_off] = 0.0f;
    }
}

// Q8_0: the 5 staged uint2 = 10 little-endian uint32 W[0..9] cover bytes
// [32*l, 32*l+40). Block l starts at byte 34*l, i.e. offset off=2*l: fp16 d
// at [off, off+2), then 32 int8 qs at [off+2, off+34). Extract 8 uint32 qs
// words in K order and write them directly (no nibble unpack / bias).
template <>
__device__ __forceinline__ void store_w_block<true>(int* dst, float* dst_d, int row_off,
                                                    bool valid, const WPrefetchT<true>& p, int l) {
    if (valid) {
        uint32_t W[10];
#pragma unroll
        for (int i = 0; i < 5; ++i) {
            W[2 * i] = p.c[i].x;
            W[2 * i + 1] = p.c[i].y;
        }
        const int off = 2 * l;
        auto rd32 = [&](int b) -> uint32_t {
            const int w = b >> 2, s = (b & 3) * 8;
            uint32_t lo = W[w] >> s;
            uint32_t hi = (s == 0) ? 0u : (W[w + 1] << (32 - s));
            return lo | hi;
        };
        const uint16_t db = (uint16_t)rd32(off);
        int4 lo, hi;
        lo.x = (int)rd32(off + 2);
        lo.y = (int)rd32(off + 6);
        lo.z = (int)rd32(off + 10);
        lo.w = (int)rd32(off + 14);
        hi.x = (int)rd32(off + 18);
        hi.y = (int)rd32(off + 22);
        hi.z = (int)rd32(off + 26);
        hi.w = (int)rd32(off + 30);
        *reinterpret_cast<int4*>(dst) = lo;
        *reinterpret_cast<int4*>(dst + 4) = hi;
        dst_d[row_off] = __half2float(*reinterpret_cast<const __half*>(&db));
    } else {
        *reinterpret_cast<int4*>(dst) = make_int4(0, 0, 0, 0);
        *reinterpret_cast<int4*>(dst + 4) = make_int4(0, 0, 0, 0);
        dst_d[row_off] = 0.0f;
    }
}

__device__ __forceinline__ void store_a_block(int* dst, const APrefetch& p) {
    // Pair each 4-byte group with its +16-byte partner so the mma B fragment
    // (b0, b1) becomes one int2 load in the compute loop.
    *reinterpret_cast<int4*>(dst) = make_int4(p.lo.x, p.hi.x, p.lo.y, p.hi.y);
    *reinterpret_cast<int4*>(dst + 4) = make_int4(p.lo.z, p.hi.z, p.lo.w, p.hi.w);
}

}  // namespace detail

// Software-pipelined double-buffered kernel: two BK=128 shared-memory stages
// (smem 82.6KB), raw weight/activation loads for tile kt+1 are issued into
// registers before the mma loop of tile kt, so global-load latency overlays
// with TensorCore work. Per-thread staging is one Q4_0 block (reassembled from
// 8-byte chunks) and one 32-K activation block per tile; the per-row activation
// scale is applied in the epilogue.
// Multi-matrix / epilogue-fused GEMM kernel. When n_tiles1 > 0 the x-grid
// spans three weight matrices (Q, K, V) selected per block; when it is 0 the
// block runs the single-matrix form (W0/C0/N0). Epilogue options, all applied
// after the K loop so they do not touch the mma inner loop:
//   - silu_gate: C = silu(gate) * C (fused FFN up)
//   - residual:  C = C + residual (fused residual add for wo / w2)
//   - bias:      C += bias per column (NULL = none)
//   - rope_head_dim > 0: NeoX half-split RoPE with theta/rope_pos on the
//     first two (Q, K) matrices; bias is added before the rotation.
// Per-(row, pair) cos/sin table for the fused RoPE epilogue. The rotation
// angles only depend on the token position and the pair index, so computing
// them once here avoids evaluating powf/cosf/sinf per head inside the GEMM
// block; the math matches the original epilogue exactly.
__global__ void rope_cos_sin_table_kernel(float2* __restrict__ table, int M, int half, int head_dim,
                                          int64_t rope_pos, float rope_theta) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = M * half;
    if (idx >= total)
        return;
    const int r = idx / half;
    const int d = idx - r * half;
    const float freq = 1.0f / powf(rope_theta, (2.0f * (float)d) / (float)head_dim);
    const float angle = (float)(rope_pos + r) * freq;
    table[idx] = make_float2(cosf(angle), sinf(angle));
}

template <bool Q8_0>
__global__ void __launch_bounds__(512, 1)
mmq_q4_0_ampere_kernel(const uint8_t* __restrict__ W0, const uint8_t* __restrict__ W1,
                       const uint8_t* __restrict__ W2, const int8_t* __restrict__ Q8,
                       const float* __restrict__ D8, float* __restrict__ C0,
                       float* __restrict__ C1, float* __restrict__ C2,
                       const float* __restrict__ bias0, const float* __restrict__ bias1,
                       const float* __restrict__ bias2, const float* __restrict__ silu_gate,
                       const float* __restrict__ residual, const float2* __restrict__ rope_cs,
                       int M, int K, int N0, int N1, int N2, int n_tiles0, int n_tiles1,
                       int rope_head_dim, int64_t rope_pos, float rope_theta) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) char smem_raw[];

    const int lane = threadIdx.x;    // 0..31
    const int warp = threadIdx.y;    // 0..15
    const int tid = warp * 32 + lane;
    const int g = lane >> 2;         // groupID (mma A row / B n-index)
    const int t = lane & 3;          // thread in group (mma k / D col pair)
    const int warp_n = (warp >> 2) * 32;  // 0, 32, 64, 96 weight rows per warp
    const int warp_m = (warp & 3) * 32;   // 0, 32, 64, 96 activation rows per warp

    const uint8_t* W = W0;
    float* C = C0;
    const float* bias = bias0;
    int N = N0;
    int n_tile = blockIdx.x;
    bool do_rope = false;
    if (n_tiles1 > 0) {
        if (blockIdx.x < n_tiles0) {
            n_tile = blockIdx.x;
            do_rope = rope_head_dim > 0;
        } else if (blockIdx.x < n_tiles0 + n_tiles1) {
            W = W1;
            C = C1;
            bias = bias1;
            N = N1;
            n_tile = blockIdx.x - n_tiles0;
            do_rope = rope_head_dim > 0;
        } else {
            W = W2;
            C = C2;
            bias = bias2;
            N = N2;
            n_tile = blockIdx.x - n_tiles0 - n_tiles1;
        }
    }
    const int n_block = n_tile * MMQ_A_BN;
    const int m_block = blockIdx.y * MMQ_A_BM;
    const int num_blocks_row = K >> 5;
    const int row_bytes = num_blocks_row * (Q8_0 ? 34 : 18);

    float acc[2][4][4];
#pragma unroll
    for (int ni = 0; ni < 2; ++ni)
#pragma unroll
        for (int mi = 0; mi < 4; ++mi)
#pragma unroll
            for (int e = 0; e < 4; ++e)
                acc[ni][mi][e] = 0.0f;

    // Staging thread mapping: each thread owns one Q4_0 weight block and one
    // 32-K activation block per BK=128 tile.
    const int w_row = warp * 8 + (lane >> 2);  // 0..127
    const int w_kb = lane & 3;                 // 0..3 within the tile
    const int gn = n_block + w_row;
    const bool w_valid = gn < N;
    const uint8_t* w_row_ptr = W + (int64_t)(w_valid ? gn : 0) * row_bytes;

    const int a_row = tid >> 2;   // 0..127
    const int a_kb = tid & 3;     // 0..3 within the tile
    const int gm = m_block + a_row;
    const bool a_valid = gm < M;
    const int8_t* q_row_ptr = Q8 + (int64_t)gm * K + a_kb * 32;

    float* a_scale = reinterpret_cast<float*>(smem_raw + 2 * MMQ_A_STAGE_BYTES);

    const int num_tiles = K / MMQ_A_BK;

    auto stage_base = [&](int st) {
        return smem_raw + st * MMQ_A_STAGE_BYTES;
    };

    detail::WPrefetchT<Q8_0> pw;
    detail::APrefetch pa;

    auto issue_prefetch = [&](int ktile) {
        detail::prefetch_w_block<Q8_0>(w_row_ptr, ktile, w_kb, w_valid, pw);
        detail::prefetch_a_block(q_row_ptr, ktile * MMQ_A_BK, a_valid, pa);
    };

    auto issue_store = [&](int st) {
        char* base = stage_base(st);
        int* w_qs = reinterpret_cast<int*>(base);
        float* w_d = reinterpret_cast<float*>(base + MMQ_A_SMEM_W_QS);
        int* a_qs = reinterpret_cast<int*>(base + MMQ_A_SMEM_W_QS + MMQ_A_SMEM_W_D);
        detail::store_w_block<Q8_0>(w_qs + w_row * MMQ_A_W_STRIDE + w_kb * 8,
                                    w_d + w_kb * MMQ_A_D_STRIDE, w_row, w_valid, pw, w_kb);
        detail::store_a_block(a_qs + a_row * MMQ_A_A_STRIDE + a_kb * 8, pa);
    };

    auto compute_step = [&](int k32, const int* w_qs, const float* w_d, const int* a_qs) {
        int a_reg[2][4];
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int row_base = warp_n + ni * 16;
            detail::load_ldmatrix_x4(a_reg[ni], w_qs + row_base * MMQ_A_W_STRIDE + k32 * 8,
                                     MMQ_A_W_STRIDE);
        }
        float dA[2][2];
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int row = warp_n + ni * 16 + g;
            const float* dw = w_d + k32 * MMQ_A_D_STRIDE + row;
            dA[ni][0] = dw[0];
            dA[ni][1] = dw[8];
        }
        int b_reg[4][2];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int arow = warp_m + mi * 8 + g;
            const int2 b2 = *reinterpret_cast<const int2*>(a_qs + arow * MMQ_A_A_STRIDE +
                                                           k32 * 8 + t * 2);
            b_reg[mi][0] = b2.x;
            b_reg[mi][1] = b2.y;
        }
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int D[4];
                detail::mma_m16n8k32_s8(D, a_reg[ni], b_reg[mi]);
                acc[ni][mi][0] = fmaf((float)D[0], dA[ni][0], acc[ni][mi][0]);
                acc[ni][mi][1] = fmaf((float)D[1], dA[ni][0], acc[ni][mi][1]);
                acc[ni][mi][2] = fmaf((float)D[2], dA[ni][1], acc[ni][mi][2]);
                acc[ni][mi][3] = fmaf((float)D[3], dA[ni][1], acc[ni][mi][3]);
            }
        }
    };

    // Prologue: load per-row activation scales and fill stage 0.
    if (tid < MMQ_A_BM) {
        const int sgm = m_block + tid;
        a_scale[tid] = sgm < M ? D8[sgm] : 0.0f;
    }
    issue_prefetch(0);
    issue_store(0);
    __syncthreads();

    for (int kt = 0; kt < num_tiles; ++kt) {
        const bool has_next = kt + 1 < num_tiles;
        const int cur = kt & 1;
        const char* base = stage_base(cur);
        const int* w_qs = reinterpret_cast<const int*>(base);
        const float* w_d = reinterpret_cast<const float*>(base + MMQ_A_SMEM_W_QS);
        const int* a_qs =
            reinterpret_cast<const int*>(base + MMQ_A_SMEM_W_QS + MMQ_A_SMEM_W_D);

        const int next_kt = kt + 1;
        if (has_next)
            detail::prefetch_w_block<Q8_0>(w_row_ptr, next_kt, w_kb, w_valid, pw);
        compute_step(0, w_qs, w_d, a_qs);
        if (has_next)
            detail::prefetch_a_block(q_row_ptr, next_kt * MMQ_A_BK, a_valid, pa);
        compute_step(1, w_qs, w_d, a_qs);
        compute_step(2, w_qs, w_d, a_qs);
        compute_step(3, w_qs, w_d, a_qs);
        if (has_next)
            issue_store((kt + 1) & 1);
        __syncthreads();
    }

    // ---- stage through shared memory for coalesced C[M, N] stores ----
    float* out_s = reinterpret_cast<float*>(smem_raw);
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int n_local = warp_n + ni * 16 + g;
            const int m_local = warp_m + mi * 8 + t * 2;
            const float s0 = a_scale[m_local];
            const float s1 = a_scale[m_local + 1];
            out_s[m_local * MMQ_A_OUT_STRIDE + n_local] = acc[ni][mi][0] * s0;
            out_s[(m_local + 1) * MMQ_A_OUT_STRIDE + n_local] = acc[ni][mi][1] * s1;
            out_s[m_local * MMQ_A_OUT_STRIDE + n_local + 8] = acc[ni][mi][2] * s0;
            out_s[(m_local + 1) * MMQ_A_OUT_STRIDE + n_local + 8] = acc[ni][mi][3] * s1;
        }
    }
    __syncthreads();

    // ---- fused bias + NeoX RoPE epilogue (Q / K tiles) ----
    // Applied in shared memory while both halves of every head are resident:
    // each tile covers whole heads because head_dim divides MMQ_A_BN and the
    // grid is aligned to tile boundaries. Matches rope_q_kernel's math
    // (freq = 1 / theta^(2d/head_dim), angle = pos * freq, split-half pair).
    if (do_rope) {
        const int half = rope_head_dim >> 1;
        const int pairs_per_row = MMQ_A_BN >> 1;  // 64
        const int total_pairs = MMQ_A_BM * pairs_per_row;
        for (int idx = tid; idx < total_pairs; idx += 512) {
            const int r = idx / pairs_per_row;
            const int p = idx - r * pairs_per_row;
            const int d = p % half;
            const int col0 = (p / half) * rope_head_dim + d;
            const int col1 = col0 + half;
            const int gm_o = m_block + r;
            if (gm_o >= M || n_block + col1 >= N)
                continue;
            float* row_s = out_s + r * MMQ_A_OUT_STRIDE;
            float x0 = row_s[col0];
            float x1 = row_s[col1];
            if (bias) {
                x0 += bias[n_block + col0];
                x1 += bias[n_block + col1];
            }
            const float2 cs = rope_cs[(int64_t)gm_o * half + d];
            row_s[col0] = x0 * cs.x - x1 * cs.y;
            row_s[col1] = x0 * cs.y + x1 * cs.x;
        }
        __syncthreads();
    }

    const bool vec_store = (N & 3) == 0;
#pragma unroll 2
    for (int idx = tid; idx < MMQ_A_BM * (MMQ_A_BN / 4); idx += 512) {
        const int m_local = idx >> 5;  // 0..127
        const int c4 = idx & 31;       // 0..31 (4 columns each)
        const int gm_o = m_block + m_local;
        if (gm_o >= M)
            continue;
        const int gn0 = n_block + c4 * 4;
        float4 v = *reinterpret_cast<const float4*>(out_s + m_local * MMQ_A_OUT_STRIDE +
                                                    c4 * 4);
        if (silu_gate) {
            // Fused gate epilogue: C = silu(gate) * v (FFN up projection).
            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            const float* gp = silu_gate + (int64_t)gm_o * N + gn0;
            if (vec_store && gn0 + 4 <= N) {
                const float4 gv = *reinterpret_cast<const float4*>(gp);
                g0 = gv.x;
                g1 = gv.y;
                g2 = gv.z;
                g3 = gv.w;
            } else {
                if (gn0 + 0 < N)
                    g0 = gp[0];
                if (gn0 + 1 < N)
                    g1 = gp[1];
                if (gn0 + 2 < N)
                    g2 = gp[2];
                if (gn0 + 3 < N)
                    g3 = gp[3];
            }
            auto silu_mul = [](float g, float u) { return (g / (1.0f + expf(-g))) * u; };
            v.x = silu_mul(g0, v.x);
            v.y = silu_mul(g1, v.y);
            v.z = silu_mul(g2, v.z);
            v.w = silu_mul(g3, v.w);
        }
        if (residual) {
            // Fused residual add epilogue: C = proj + residual.
            const float* rp = residual + (int64_t)gm_o * N + gn0;
            if (vec_store && gn0 + 4 <= N) {
                const float4 rv = *reinterpret_cast<const float4*>(rp);
                v.x += rv.x;
                v.y += rv.y;
                v.z += rv.z;
                v.w += rv.w;
            } else {
                if (gn0 + 0 < N)
                    v.x += rp[0];
                if (gn0 + 1 < N)
                    v.y += rp[1];
                if (gn0 + 2 < N)
                    v.z += rp[2];
                if (gn0 + 3 < N)
                    v.w += rp[3];
            }
        }
        if (bias && !do_rope) {
            // Bias not already folded into the RoPE epilogue (V / plain GEMM).
            if (vec_store && gn0 + 4 <= N) {
                const float4 bv = *reinterpret_cast<const float4*>(bias + gn0);
                v.x += bv.x;
                v.y += bv.y;
                v.z += bv.z;
                v.w += bv.w;
            } else {
                if (gn0 + 0 < N)
                    v.x += bias[gn0 + 0];
                if (gn0 + 1 < N)
                    v.y += bias[gn0 + 1];
                if (gn0 + 2 < N)
                    v.z += bias[gn0 + 2];
                if (gn0 + 3 < N)
                    v.w += bias[gn0 + 3];
            }
        }
        if (vec_store && gn0 + 4 <= N) {
            *reinterpret_cast<float4*>(C + (int64_t)gm_o * N + gn0) = v;
        } else {
            float* dst = C + (int64_t)gm_o * N + gn0;
            if (gn0 + 0 < N)
                dst[0] = v.x;
            if (gn0 + 1 < N)
                dst[1] = v.y;
            if (gn0 + 2 < N)
                dst[2] = v.z;
            if (gn0 + 3 < N)
                dst[3] = v.w;
        }
    }
#endif
}

// Scratch for quantized activations [M, K] int8 + [M, K/32] fp32. Thread-local
// pool (grows on demand, graph-capture safe); small at prefill chunk sizes.
CudaScratchPool& ampere_act_pool() {
    static thread_local CudaScratchPool pool;
    return pool;
}

// Separate pool for the gate projection buffer used by the fused FFN-up
// epilogue; must not alias the quantized-activation scratch.
CudaScratchPool& ampere_out_pool() {
    static thread_local CudaScratchPool pool;
    return pool;
}

CudaScratchPool& ampere_rope_pool() {
    static thread_local CudaScratchPool pool;
    return pool;
}

int8_t* ampere_act_scratch(int M, int K, float** d_out) {
    const size_t q_bytes = ((size_t)M * K + 15) & ~(size_t)15;
    const size_t d_bytes = (size_t)M * sizeof(float);
    int8_t* buf = static_cast<int8_t*>(ampere_act_pool().ensure(q_bytes + d_bytes));
    if (!buf)
        return nullptr;
    *d_out = reinterpret_cast<float*>(buf + q_bytes);
    return buf;
}

bool ampere_arch_ok() {
    static const bool ok = [] {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0) != cudaSuccess)
            return false;
        return major >= 8;
    }();
    return ok;
}

bool ampere_attr_ok() {
    static bool attr_done = false;
    if (!attr_done) {
        if (cudaFuncSetAttribute(mmq_q4_0_ampere_kernel<false>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 MMQ_A_SMEM_BYTES) != cudaSuccess)
            return false;
        if (cudaFuncSetAttribute(mmq_q4_0_ampere_kernel<true>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 MMQ_A_SMEM_BYTES) != cudaSuccess)
            return false;
        attr_done = true;
    }
    return true;
}

void ampere_quantize_launch(const float* A, const float* norm_w, float eps, int8_t* q8, float* d8,
                            int M, int K, cudaStream_t stream) {
    if (norm_w) {
        // Must match rms_norm_kernel's thread count (min(cols, 1024)) for
        // bit-identical RMS reduction.
        const int threads = K < 1024 ? K : 1024;
        ampere_quantize_q8_norm_kernel<<<dim3(M), threads, 0, stream>>>(A, norm_w, eps, q8, d8, M,
                                                                        K);
    } else {
        ampere_quantize_q8_kernel<<<dim3(M), 256, 0, stream>>>(A, q8, d8, M, K);
    }
}

template <bool Q8_0>
bool ampere_launch_gemm(const int8_t* q8, const float* d8, const void* W, float* C, int M, int K,
                        int N, cudaStream_t stream, const float* silu_gate = nullptr,
                        const float* residual = nullptr) {
    if (!ampere_attr_ok())
        return false;
    dim3 grid((N + MMQ_A_BN - 1) / MMQ_A_BN, (M + MMQ_A_BM - 1) / MMQ_A_BM);
    mmq_q4_0_ampere_kernel<Q8_0><<<grid, dim3(32, MMQ_A_NWARPS), MMQ_A_SMEM_BYTES, stream>>>(
        static_cast<const uint8_t*>(W), nullptr, nullptr, q8, d8, C, nullptr, nullptr, nullptr,
        nullptr, nullptr, silu_gate, residual, nullptr, M, K, N, 0, 0, 0, 0, 0, 0, 0.0f);
    return true;
}

template <bool Q8_0>
bool ampere_launch_qkv(const int8_t* q8, const float* d8, const void* Wq, const void* Wk,
                       const void* Wv, float* Q, float* K, float* V, const float* bq,
                       const float* bk, const float* bv, const float2* rope_cs, int M, int Kdim,
                       int Nq, int Nk, int Nv, int n_tiles_q, int n_tiles_k, int n_tiles_v,
                       int rope_head_dim, int64_t rope_pos, float rope_theta,
                       cudaStream_t stream) {
    if (!ampere_attr_ok())
        return false;
    dim3 grid(n_tiles_q + n_tiles_k + n_tiles_v, (M + MMQ_A_BM - 1) / MMQ_A_BM);
    mmq_q4_0_ampere_kernel<Q8_0><<<grid, dim3(32, MMQ_A_NWARPS), MMQ_A_SMEM_BYTES, stream>>>(
        static_cast<const uint8_t*>(Wq), static_cast<const uint8_t*>(Wk),
        static_cast<const uint8_t*>(Wv), q8, d8, Q, K, V, bq, bk, bv, nullptr, nullptr, rope_cs,
        M, Kdim, Nq, Nk, Nv, n_tiles_q, n_tiles_k, rope_head_dim, rope_pos, rope_theta);
    return true;
}

}  // namespace

bool mmq_q4_0_ampere_supported(int K) {
    return ampere_arch_ok() && K > 0 && K % 128 == 0;
}

bool launch_mmq_q4_0_ampere(const float* A, const void* W, float* C, int M, int K, int N,
                            cudaStream_t stream) {
    if (!ampere_arch_ok() || K % 128 != 0 || M <= 0 || N <= 0)
        return false;
    float* d8 = nullptr;
    int8_t* q8 = ampere_act_scratch(M, K, &d8);
    if (!q8)
        return false;
    ampere_quantize_launch(A, nullptr, 0.0f, q8, d8, M, K, stream);
    return ampere_launch_gemm<false>(q8, d8, W, C, M, K, N, stream);
}

bool launch_mmq_q4_0_ampere_pair(const float* A, const void* W1, const void* W2, float* C1,
                                 float* C2, int M, int K, int N, cudaStream_t stream) {
    if (!ampere_arch_ok() || K % 128 != 0 || M <= 0 || N <= 0)
        return false;
    float* d8 = nullptr;
    int8_t* q8 = ampere_act_scratch(M, K, &d8);
    if (!q8)
        return false;
    ampere_quantize_launch(A, nullptr, 0.0f, q8, d8, M, K, stream);
    if (!ampere_launch_gemm<false>(q8, d8, W1, C1, M, K, N, stream))
        return false;
    return ampere_launch_gemm<false>(q8, d8, W2, C2, M, K, N, stream);
}

bool launch_ffn_up_fused_q4_0_ampere(const float* A, const void* W1, const void* W3, float* out,
                                     int M, int K, int N, cudaStream_t stream) {
    if (!ampere_arch_ok() || K % 128 != 0 || M <= 0 || N <= 0)
        return false;
    float* d8 = nullptr;
    int8_t* q8 = ampere_act_scratch(M, K, &d8);
    if (!q8)
        return false;
    float* gate = static_cast<float*>(ampere_out_pool().ensure((size_t)M * N * sizeof(float)));
    if (!gate)
        return false;
    ampere_quantize_launch(A, nullptr, 0.0f, q8, d8, M, K, stream);
    if (!ampere_launch_gemm<false>(q8, d8, W1, gate, M, K, N, stream))
        return false;
    // Second GEMM applies silu(gate) * up in its epilogue -> writes ffn_mid.
    return ampere_launch_gemm<false>(q8, d8, W3, out, M, K, N, stream, gate);
}

// Fused prefill FFN-up: RMSNorm on the raw residual is folded into the
// activation quantization (no normalized fp32 tensor is materialized).
bool launch_ffn_up_fused_norm_q4_0_ampere(const float* A, const float* norm_w, float eps,
                                          const void* W1, const void* W3, float* out, int M, int K,
                                          int N, cudaStream_t stream) {
    if (!ampere_arch_ok() || K % 128 != 0 || M <= 0 || N <= 0 || !norm_w)
        return false;
    float* d8 = nullptr;
    int8_t* q8 = ampere_act_scratch(M, K, &d8);
    if (!q8)
        return false;
    float* gate = static_cast<float*>(ampere_out_pool().ensure((size_t)M * N * sizeof(float)));
    if (!gate)
        return false;
    ampere_quantize_launch(A, norm_w, eps, q8, d8, M, K, stream);
    if (!ampere_launch_gemm<false>(q8, d8, W1, gate, M, K, N, stream))
        return false;
    return ampere_launch_gemm<false>(q8, d8, W3, out, M, K, N, stream, gate);
}

// Single GEMM with the residual add folded into the epilogue: C = A @ W^T + residual.
bool launch_mmq_q4_0_ampere_residual(const float* A, const void* W, const float* residual,
                                     float* C, int M, int K, int N, cudaStream_t stream) {
    if (!ampere_arch_ok() || K % 128 != 0 || M <= 0 || N <= 0 || !residual)
        return false;
    float* d8 = nullptr;
    int8_t* q8 = ampere_act_scratch(M, K, &d8);
    if (!q8)
        return false;
    ampere_quantize_launch(A, nullptr, 0.0f, q8, d8, M, K, stream);
    return ampere_launch_gemm<false>(q8, d8, W, C, M, K, N, stream, nullptr, residual);
}

// Fused prefill QKV: RMSNorm + one shared activation quantization feeding a
// single grid over Wq/Wk/Wv, with bias and NeoX RoPE applied in the epilogue.
bool launch_qkv_rope_norm_q4_0_ampere(const float* A, const float* norm_w, float eps,
                                      const void* Wq, const void* Wk, const void* Wv,
                                      const float* bq, const float* bk, const float* bv,
                                      float* Q, float* K, float* V, int M, int K_dim, int Nq,
                                      int Nk, int Nv, int head_dim, int64_t rope_pos,
                                      float rope_theta, bool apply_rope, cudaStream_t stream) {
    if (!ampere_arch_ok() || K_dim % 128 != 0 || M <= 0 || Nq <= 0 || Nk <= 0 || Nv <= 0)
        return false;
    if (Nq % MMQ_A_BN != 0 || Nk % MMQ_A_BN != 0 || Nv % MMQ_A_BN != 0)
        return false;
    if (apply_rope) {
        if (head_dim <= 0 || head_dim > MMQ_A_BN || (MMQ_A_BN % head_dim) != 0)
            return false;
    } else {
        head_dim = 0;
    }
    float* d8 = nullptr;
    int8_t* q8 = ampere_act_scratch(M, K_dim, &d8);
    if (!q8)
        return false;
    const float2* rope_cs = nullptr;
    if (apply_rope) {
        const int half = head_dim >> 1;
        float2* table = static_cast<float2*>(
            ampere_rope_pool().ensure((size_t)M * half * sizeof(float2)));
        if (!table)
            return false;
        const int total = M * half;
        rope_cos_sin_table_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            table, M, half, head_dim, rope_pos, rope_theta);
        rope_cs = table;
    }
    ampere_quantize_launch(A, norm_w, eps, q8, d8, M, K_dim, stream);
    return ampere_launch_qkv<false>(q8, d8, Wq, Wk, Wv, Q, K, V, bq, bk, bv, rope_cs, M, K_dim, Nq, Nk,
                             Nv, Nq / MMQ_A_BN, Nk / MMQ_A_BN, Nv / MMQ_A_BN, head_dim, rope_pos,
                             rope_theta, stream);
}

bool mmq_q8_0_ampere_supported(int K) {
    return ampere_arch_ok() && K > 0 && K % 128 == 0;
}

bool launch_mmq_q8_0_ampere(const float* A, const void* W, float* C, int M, int K, int N,
                            cudaStream_t stream) {
    if (!mmq_q8_0_ampere_supported(K) || M <= 0 || N <= 0 ||
        std::getenv("FORGE_NO_AMPERE_Q8_0_MMQ"))
        return false;
    float* d8 = nullptr;
    int8_t* q8 = ampere_act_scratch(M, K, &d8);
    if (!q8)
        return false;
    ampere_quantize_launch(A, nullptr, 0.0f, q8, d8, M, K, stream);
    return ampere_launch_gemm<true>(q8, d8, W, C, M, K, N, stream);
}

// Fused Q8_0 FFN gate+up for prefill: quantize A once, run gate (w1) into a
// scratch buffer, then up (w3) with silu(gate)*up in the epilogue -> out.
// Saves one activation quantization and one silu_multiply launch.
bool launch_ffn_up_fused_q8_0_ampere(const float* A, const void* W1, const void* W3, float* out,
                                     int M, int K, int N, cudaStream_t stream) {
    if (!mmq_q8_0_ampere_supported(K) || M <= 0 || N <= 0 ||
        std::getenv("FORGE_NO_AMPERE_Q8_0_MMQ"))
        return false;
    float* d8 = nullptr;
    int8_t* q8 = ampere_act_scratch(M, K, &d8);
    if (!q8)
        return false;
    float* gate = static_cast<float*>(ampere_out_pool().ensure((size_t)M * N * sizeof(float)));
    if (!gate)
        return false;
    ampere_quantize_launch(A, nullptr, 0.0f, q8, d8, M, K, stream);
    if (!ampere_launch_gemm<true>(q8, d8, W1, gate, M, K, N, stream))
        return false;
    return ampere_launch_gemm<true>(q8, d8, W3, out, M, K, N, stream, gate);
}

}  // namespace cuda
}  // namespace forge
