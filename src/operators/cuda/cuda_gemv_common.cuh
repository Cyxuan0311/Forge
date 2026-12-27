#pragma once

#include "cuda_common.h"

// ============================================================================
// IQ-type lookup tables — uploaded lazily by ensure_iq*_tables() in cuda_quant.cu
// Definitions live in cuda_quant.cu; extern declarations in each .cu consumer.
// Do NOT put extern __constant__ in headers — NVCC treats them as per-TU
// static definitions, generating warning #20044-D and wasting constant memory.
// ============================================================================

// ============================================================================
// Shared constants (matching llama.cpp)
// QK_K = 256
// ============================================================================
#define GEMV_QK_K 256
#define GEMV_QI8_1 8

// Q2_K
#define GEMV_QR2_K 4
#define GEMV_QI2_K (GEMV_QK_K / (4 * GEMV_QR2_K))  // 16

// Q3_K
#define GEMV_QR3_K 4
#define GEMV_QI3_K (GEMV_QK_K / (4 * GEMV_QR3_K))  // 16

// Q4_K
#define GEMV_QR4_K 2
#define GEMV_QI4_K (GEMV_QK_K / (4 * GEMV_QR4_K))  // 32

// Q5_K
#define GEMV_QR5_K 2
#define GEMV_QI5_K (GEMV_QK_K / (4 * GEMV_QR5_K))  // 32

// Q6_K
#define GEMV_QR6_K 2
#define GEMV_QI6_K (GEMV_QK_K / (4 * GEMV_QR6_K))  // 32

// ============================================================================
// Q8_1 block layout: float2 ds (d + unused s) + int8_t qs[32] = 40 bytes
// ds.x is an fp32 scale shared by all 8 sub-blocks of a 256-element group and
// computed with the exact CPU quantize_row_q8_K semantics (see
// quantize_q8_1_kernel) so CUDA matmul outputs stay numerically aligned with
// the CPU path — critical for speculative decoding, where the drafter replays
// the same weights on CPU and per-layer drift is amplified by GDN recurrence.
// ============================================================================
struct block_q8_1_gemv {
    float2 ds;      // ds.x = d (fp32 scale, CPU block_q8_K d), ds.y unused
    int8_t qs[32];  // quantized values
};

// ============================================================================
// Device helpers for packed reads (matching llama.cpp)
// ============================================================================

// Read 4 consecutive int8 values as a 32-bit int (4-byte aligned)
static __device__ __forceinline__ int get_int_b4(const void* x, const int& i32) {
    return ((const int*)x)[i32];
}

// Read 4 consecutive 2-bit values as a 32-bit int (2-byte aligned)
static __device__ __forceinline__ int get_int_b2(const void* x, const int& i32) {
    const uint16_t* x16 = (const uint16_t*)x;
    int x32 = x16[2 * i32 + 0] << 0;
    x32 |= x16[2 * i32 + 1] << 16;
    return x32;
}

// Lookup 4 4-bit values from a 16-entry int8 table, packing results into 2 ints.
// CUDA-optimized path using __byte_perm PTX instruction.
static __device__ __forceinline__ int2 get_int_from_table_16(const int& q4, const int8_t* table) {
    const uint32_t* table32 = (const uint32_t*)table;
    uint32_t tmp[2];
    const uint32_t sel = (0x32103210 | ((q4 & 0x88888888) >> 1));
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low = __byte_perm(table32[0], table32[1], q4 >> shift);
        const uint32_t high = __byte_perm(table32[2], table32[3], q4 >> shift);
        tmp[i] = __byte_perm(low, high, sel >> shift);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}

// Unpack the seven explicit sign bits plus the parity-encoded eighth bit.
// This is the llama.cpp representation used by IQ2_XXS/IQ2_XS/IQ3_XXS.
static __device__ __forceinline__ uint32_t unpack_ksigns(const uint8_t v) {
    const uint32_t parity = __popc(v) & 1;
    const uint32_t signs = v ^ (parity << 7);
    return signs * 0x01010101;
}

// ============================================================================
// Shared Q8_1 × quantized-weight dot products.
//
// These device primitives back the Q8_1 + dp4a GEMV path. They are defined
// here (header-only) so both the decode GEMV kernels (cuda_gemv.cu) and the
// MoE expert GEMV kernel (cuda_moe.cu) can reuse the exact same numerics —
// the MoE path historically re-implemented the dot in scalar form and trailed
// the dp4a main path.
//
// Layout contract: `bq8_1` holds one block_q8_1_gemv per 32 activation
// elements, laid out contiguously as the activation tensor (so block index
// == activation block index). This matches quantize_q8_1_kernel.
// ============================================================================

// Q8_1 block values preloaded for reuse across several weight rows. bsum is
// weight-independent, so recomputing it per row halved the effective dp4a
// throughput of multi-row tiles (ffn_up w1/w3, ffn_down rows_per_warp).
struct q8_1_preloaded {
    float d8;
    int bsum;  // sum of the 32 int8 activations
    int q[8];  // 32 int8 activations packed as 8 int32 words
};

static __device__ __forceinline__ void load_q8_1_block(const block_q8_1_gemv* __restrict__ q8_blk,
                                                       q8_1_preloaded& s) {
    s.d8 = q8_blk->ds.x;
    const int* q8_int = (const int*)q8_blk->qs;
    int bsum = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        s.q[j] = q8_int[j];
        s.q[j + 4] = q8_int[j + 4];
        bsum += forge::cuda::forge_dp4a(0x01010101, s.q[j], 0) +
                forge::cuda::forge_dp4a(0x01010101, s.q[j + 4], 0);
    }
    s.bsum = bsum;
}

// Q4_0 block (32 elems, 18 bytes) × preloaded Q8_1 block — 1:1 mapping.
// qs starts at byte offset 2 of an 18-byte block (2-byte aligned, not 4), so
// each 4-byte chunk is read as two uint16 loads (get_int_b2). A memcpy of 4
// bytes from an unproven-aligned pointer compiles to 4 ld.u8 per chunk, which
// saturates the LSU and caps these GEMVs well below DRAM bandwidth.
static __device__ __forceinline__ float vec_dot_q4_0_q8_1_preloaded(
    const uint8_t* __restrict__ block_ptr, const q8_1_preloaded& s) {
    const uint16_t scale_bits = *reinterpret_cast<const uint16_t*>(block_ptr);
    float scale = __half2float(reinterpret_cast<const __half&>(scale_bits));

    const uint8_t* qs = block_ptr + 2;

    float block_sum = 0.0f;

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int qs4 = get_int_b2(qs, j);
        block_sum += (float)(forge::cuda::forge_dp4a(qs4 & 0x0F0F0F0F, s.q[j], 0) +
                             forge::cuda::forge_dp4a((qs4 >> 4) & 0x0F0F0F0F, s.q[j + 4], 0));
    }

    block_sum -= 8.0f * (float)s.bsum;
    return scale * s.d8 * block_sum;
}

static __device__ __forceinline__ float vec_dot_q4_0_q8_1(
    const uint8_t* __restrict__ block_ptr, const block_q8_1_gemv* __restrict__ q8_blk) {
    q8_1_preloaded s;
    load_q8_1_block(q8_blk, s);
    return vec_dot_q4_0_q8_1_preloaded(block_ptr, s);
}

// Q8_0 block (32 elems, 34 bytes) × one Q8_1 block — 1:1 mapping.
static __device__ __forceinline__ float vec_dot_q8_0_q8_1(
    const uint8_t* __restrict__ block_ptr, const block_q8_1_gemv* __restrict__ q8_blk) {
    uint16_t d_bits;
    memcpy(&d_bits, block_ptr, sizeof(uint16_t));
    float d = __half2float(reinterpret_cast<const __half&>(d_bits));
    float d8 = q8_blk->ds.x;

    const int8_t* qs = reinterpret_cast<const int8_t*>(block_ptr + 2);
    const int* q8_int = (const int*)q8_blk->qs;

    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int qs_int;
        memcpy(&qs_int, qs + j * 4, 4);
        sumi = forge::cuda::forge_dp4a(qs_int, q8_int[j], sumi);
    }

    return d * d8 * (float)sumi;
}

// Q5_0 block (32 elems, 22 bytes) × one Q8_1 block — 1:1 mapping.
// Layout: d(f16, 2B) + qh[4] (bit5 high bits) + qs[16] (4-bit nibbles).
// value = (5-bit - 16) * d, 5-bit = nibble | (bit5 << 4).
static __device__ __forceinline__ float vec_dot_q5_0_q8_1(
    const uint8_t* __restrict__ block_ptr, const block_q8_1_gemv* __restrict__ q8_blk) {
    float d = __half2float(reinterpret_cast<const __half&>(*(const uint16_t*)block_ptr));
    float d8 = q8_blk->ds.x;

    uint32_t qh;
    memcpy(&qh, block_ptr + 2, 4);
    const uint8_t* qs = block_ptr + 6;
    const int8_t* q8 = reinterpret_cast<const int8_t*>(q8_blk->qs);

    float sum = 0.0f;
    for (int i = 0; i < 16; ++i) {
        int x0 = ((qs[i] & 0x0F) | (((qh >> i) & 1) << 4)) - 16;
        int x1 = ((qs[i] >> 4) | (((qh >> (i + 16)) & 1) << 4)) - 16;
        sum += (float)x0 * (float)q8[i] + (float)x1 * (float)q8[i + 16];
    }
    return d * d8 * sum;
}

// Q4_K block (256 elems, 144 bytes) × 8 Q8_1 blocks. One call covers one iqs
// step (iqs in 0,2,..,30); the caller iterates the iqs steps within a block.
static __device__ __forceinline__ float vec_dot_q4_K_q8_1(const void* __restrict__ vbq,
                                                          const block_q8_1_gemv* __restrict__ bq8_1,
                                                          const int& kbx, const int& iqs) {
    const uint8_t* bq4_K = (const uint8_t*)vbq + kbx * 144;

    int v[2];
    int u[2 * GEMV_QR4_K];
    float d8[GEMV_QR4_K];

    const int bq8_offset = GEMV_QR4_K * ((iqs / 2) / (GEMV_QI8_1 / 2));

    const int* q4 = (const int*)(bq4_K + 16 + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    v[0] = q4[0];
    v[1] = q4[4];

    const uint16_t* scales = (const uint16_t*)(bq4_K + 4);
    uint16_t aux[2];
    int j = bq8_offset / 2;
    // Canonical ggml scale decode (llama.cpp ggml-cuda/vecdotq.cuh
    // vec_dot_q4_K_q8_1). The index wraps mod 2 (jm = j&1) because each pair of
    // Q8_1 sub-blocks with the same jm shares one 6-bit scale/min byte pair,
    // and the j>=2 half selects the nibble-packed excess bits via the hi mask.
    // Verified byte-for-byte against the CPU gemv utmp decode. The previous
    // linear-index version desynced sc/m across the two halves (j=0,1 m wrong;
    // j=2,3 sc wrong) -> CUDA garbage.
    {
        int jm = j & 1;
        uint32_t s0 = scales[jm + 0];
        uint32_t s2 = scales[jm + 2];
        uint32_t s4 = scales[jm + 4];
        uint32_t hi = (uint32_t)-(int32_t)(j >= 2);
        aux[0] = (uint16_t)(((s0 & 0x3f3f) & ~hi) |
                            ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        aux[1] = (uint16_t)(((s2 & 0x3f3f) & ~hi) |
                            ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    }
    const uint8_t* sc = (const uint8_t*)aux;
    const uint8_t* m = sc + 2;

#pragma unroll
    for (int i = 0; i < GEMV_QR4_K; ++i) {
        const block_q8_1_gemv* bq8i = bq8_1 + bq8_offset + i;
        d8[i] = bq8i->ds.x;
        const int* q8 = (const int*)bq8i->qs + ((iqs / 2) % 4);
        u[2 * i + 0] = q8[0];
        u[2 * i + 1] = q8[4];
    }

    float sumf_d = 0.0f;
    float sumf_m = 0.0f;

#pragma unroll
    for (int i = 0; i < GEMV_QR4_K; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0F0F0F0F;
        const int v1i = (v[1] >> (4 * i)) & 0x0F0F0F0F;

        const int dot1 = forge::cuda::forge_dp4a(v1i, u[2 * i + 1],
                                                 forge::cuda::forge_dp4a(v0i, u[2 * i + 0], 0));
        const int dot2 = forge::cuda::forge_dp4a(
            0x01010101, u[2 * i + 1], forge::cuda::forge_dp4a(0x01010101, u[2 * i + 0], 0));

        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }

    const float2 dm4f = __half22float2(*(const half2*)bq4_K);
    return dm4f.x * sumf_d - dm4f.y * sumf_m;
}

// Q5_K block (256 elems, 176 bytes) x 2 Q8_1 blocks per iqs step.
// Weight = d*scale*(lo + hi*16) - dmin*min. Moved here from cuda_gemv.cu so
// MoE slots kernels can use it for Q5_K expert weights (Olala Q5_K_M).
static __device__ __forceinline__ float vec_dot_q5_K_q8_1(const void* __restrict__ vbq,
                                                          const block_q8_1_gemv* __restrict__ bq8_1,
                                                          const int& kbx, const int& iqs) {
    const uint8_t* bq5_K = (const uint8_t*)vbq + kbx * 176;
    const int bq8_offset = GEMV_QR5_K * ((iqs / 2) / (GEMV_QI8_1 / 2));
    const float2 dm5f = __half22float2(*(const half2*)bq5_K);
    const int* ql = (const int*)(bq5_K + 48 + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    int vl[2] = {ql[0], ql[4]};
    const int* qh = (const int*)(bq5_K + 16 + 4 * ((iqs / 2) % 4));
    int vh[2] = {qh[0] >> bq8_offset, qh[4] >> bq8_offset};
    const uint16_t* scales = (const uint16_t*)(bq5_K + 4);
    uint16_t aux[2];
    const int j = bq8_offset / 2;
    {
        const int jm = j & 1;
        const uint32_t s0 = scales[jm + 0];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = (uint32_t)-(int32_t)(j >= 2);
        aux[0] = (uint16_t)(((s0 & 0x3f3f) & ~hi) |
                            ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        aux[1] = (uint16_t)(((s2 & 0x3f3f) & ~hi) |
                            ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    }
    const uint8_t* sc = (const uint8_t*)aux;
    const uint8_t* m = sc + 2;
    int u[2 * GEMV_QR5_K];
    float d8[GEMV_QR5_K];
#pragma unroll
    for (int i = 0; i < GEMV_QR5_K; ++i) {
        const block_q8_1_gemv* bq8i = bq8_1 + bq8_offset + i;
        d8[i] = bq8i->ds.x;
        const int* q8 = (const int*)bq8i->qs + ((iqs / 2) % 4);
        u[2 * i + 0] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < GEMV_QR5_K; ++i) {
        const int v0i = ((vl[0] >> (4 * i)) & 0x0F0F0F0F) | (((vh[0] >> i) << 4) & 0x10101010);
        const int v1i = ((vl[1] >> (4 * i)) & 0x0F0F0F0F) | (((vh[1] >> i) << 4) & 0x10101010);
        const int dot1 = forge::cuda::forge_dp4a(v1i, u[2 * i + 1],
                                                 forge::cuda::forge_dp4a(v0i, u[2 * i + 0], 0));
        const int dot2 = forge::cuda::forge_dp4a(
            0x01010101, u[2 * i + 1], forge::cuda::forge_dp4a(0x01010101, u[2 * i + 0], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    return dm5f.x * sumf_d - dm5f.y * sumf_m;
}

// Q6_K block (256 elems, 210 bytes) × 8 Q8_1 blocks. One call covers one iqs
// step (iqs in 0..31); the caller iterates the iqs steps within a block.
static __device__ __forceinline__ float vec_dot_q6_K_q8_1(const void* __restrict__ vbq,
                                                          const block_q8_1_gemv* __restrict__ bq8_1,
                                                          const int& kbx, const int& iqs) {
    const uint8_t* bq6_K = (const uint8_t*)vbq + kbx * 210;

    const int bq8_offset =
        2 * GEMV_QR6_K * (iqs / (GEMV_QI6_K / 2)) + (iqs % (GEMV_QI6_K / 2)) / (GEMV_QI6_K / 4);
    const int scale_offset =
        (GEMV_QI6_K / 4) * (iqs / (GEMV_QI6_K / 2)) + (iqs % (GEMV_QI6_K / 2)) / (GEMV_QI6_K / 8);
    const int vh_shift = 2 * ((iqs % (GEMV_QI6_K / 2)) / (GEMV_QI6_K / 4));

    const int vl = get_int_b2(bq6_K, iqs);
    const int vh = get_int_b2(bq6_K + 128, (GEMV_QI6_K / 4) * (iqs / (GEMV_QI6_K / 2)) +
                                               iqs % (GEMV_QI6_K / 4)) >>
                   vh_shift;

    uint16_t d_bits;
    memcpy(&d_bits, bq6_K + 208, 2);
    float d = __half2float(reinterpret_cast<const __half&>(d_bits));

    const int8_t* scales = reinterpret_cast<const int8_t*>(bq6_K + 192) + scale_offset;

    int u[GEMV_QR6_K];
    float d8[GEMV_QR6_K];

#pragma unroll
    for (int i = 0; i < GEMV_QR6_K; ++i) {
        u[i] = get_int_b4(bq8_1[bq8_offset + 2 * i].qs, iqs % GEMV_QI8_1);
        d8[i] = bq8_1[bq8_offset + 2 * i].ds.x;
    }

    float sumf = 0.0f;

#pragma unroll
    for (int i = 0; i < GEMV_QR6_K; ++i) {
        const int sc = scales[4 * i];
        const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = __vsubss4((vil | vih), 0x20202020);
        sumf += d8[i] * (forge::cuda::forge_dp4a(vi, u[i], 0) * sc);
    }

    return d * sumf;
}

// ============================================================================
// IQ2_XS / IQ4_NL dequant tables + dot products.
//
// Shared by the decode GEMV kernels (cuda_gemv.cu) AND the grouped MoE kernel
// (cuda_moe.cu) so the MoE path reuses the exact same dp4a numerics instead of
// a scalar re-implementation. These are `static` (per-TU) on purpose: the
// project convention (header top) is that __constant__ tables must NOT be
// shared across TUs via extern — each consumer TU gets its own copy and uploads
// it from host. cuda_gemv.cu uploads its copy via ensure_gemv_iq_tables();
// cuda_moe.cu uploads its copy via ensure_iq_moe_tables() (called from the MoE
// launch path before first use).
// ============================================================================
static __constant__ int8_t c_kvalues_iq4nl[16];
static __constant__ uint8_t c_ksigns_iq2xs[128];
static __constant__ uint64_t c_iq2xs_grid[512];

// Host-side ksigns data (mirrors h_ksigns_iq2xs in cuda_quant.cu).
static const uint8_t h_ksigns_iq2xs_gemv[128] = {
    0,   129, 130, 3,   132, 5,   6,   135, 136, 9,   10,  139, 12,  141, 142, 15,  144, 17,  18,
    147, 20,  149, 150, 23,  24,  153, 154, 27,  156, 29,  30,  159, 160, 33,  34,  163, 36,  165,
    166, 39,  40,  169, 170, 43,  172, 45,  46,  175, 48,  177, 178, 51,  180, 53,  54,  183, 184,
    57,  58,  187, 60,  189, 190, 63,  192, 65,  66,  195, 68,  197, 198, 71,  72,  201, 202, 75,
    204, 77,  78,  207, 80,  209, 210, 83,  212, 85,  86,  215, 216, 89,  90,  219, 92,  221, 222,
    95,  96,  225, 226, 99,  228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111, 240, 113,
    114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
};

// Host source arrays (defined in cpu/matmul.cpp as forge::ops::*).
namespace forge {
namespace ops {
extern const int8_t kvalues_iq4nl[16];
extern const uint64_t iq2xs_grid[512];
}  // namespace ops
}  // namespace forge

// Expand the 8 sign bits of an IQ2_XS ksign byte into a 4-lane sign mask.
static __device__ __forceinline__ int expand_sign_mask_4(uint8_t sb, int half) {
    uint32_t s = (half == 0) ? (sb & 0x0F) : ((sb >> 4) & 0x0F);
    uint32_t bits = (s & 1) | ((s & 2) << 7) | ((s & 4) << 14) | ((s & 8) << 21);
    return __vcmpne4(bits, 0u);
}

// IQ4_NL block = 32 elements / 18 bytes, 1:1 with a single Q8_1 block.
static __device__ __forceinline__ float vec_dot_iq4_nl_q8_1(
    const uint8_t* __restrict__ block_ptr, const block_q8_1_gemv* __restrict__ q8_blk) {
    float d = __half2float(reinterpret_cast<const __half&>(*(const uint16_t*)block_ptr));
    float d8 = q8_blk->ds.x;

    // IQ4_NL blocks are 18 bytes (2B half scale + 16B data), so (block_ptr + 2)
    // is only 2-byte aligned when the block index is odd. Copy the 16 data bytes
    // into an aligned local buffer before doing 4-byte int reads.
    alignas(4) uint8_t tmp[16];
#pragma unroll
    for (int j = 0; j < 16; ++j)
        tmp[j] = block_ptr[2 + j];
    const int* qs = reinterpret_cast<const int*>(tmp);
    const int* q8i = (const int*)q8_blk->qs;

    int sumi = 0;
    for (int j = 0; j < 4; ++j) {
        const int2 v = get_int_from_table_16(qs[j], c_kvalues_iq4nl);
        sumi = forge::cuda::forge_dp4a(v.x, q8i[j], sumi);
        sumi = forge::cuda::forge_dp4a(v.y, q8i[j + 4], sumi);
    }

    return d * d8 * (float)sumi;
}

// IQ2_XS block = 256 elements / 74 bytes, 8 Q8_1 sub-blocks (q8_stride = 8).
static __device__ __forceinline__ float vec_dot_iq2_xs_q8_1(
    const void* __restrict__ vbq, const block_q8_1_gemv* __restrict__ bq8_1, const int& kbx,
    const int& iqs) {
    const uint8_t* bq2 = (const uint8_t*)vbq + kbx * 74;
    const float d = __half2float(reinterpret_cast<const __half&>(*(const uint16_t*)bq2));
    const uint16_t* qs = (const uint16_t*)(bq2 + 2);  // 32 uint16_t
    const uint8_t* scales = bq2 + 66;                 // 8 bytes

    const int ib32 = iqs;                                     // 0..7
    const float db0 = (0.5f + (scales[ib32] & 0xF)) * 0.25f;  // l=0,1
    const float db1 = (0.5f + (scales[ib32] >> 4)) * 0.25f;   // l=2,3

    const block_q8_1_gemv& q8 = bq8_1[ib32];
    const float d_q8 = q8.ds.x;

    int sum_l01 = 0, sum_l23 = 0;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint16_t q = qs[4 * ib32 + l];
        const int* grid_ptr = (const int*)&c_iq2xs_grid[q & 511];
        const uint8_t sb = c_ksigns_iq2xs[q >> 9];
        const int smask_lo = expand_sign_mask_4(sb, 0);
        const int smask_hi = expand_sign_mask_4(sb, 4);
        const int sgrid_lo = __vsub4(grid_ptr[0] ^ smask_lo, smask_lo);
        const int sgrid_hi = __vsub4(grid_ptr[1] ^ smask_hi, smask_hi);
        const int u_lo = get_int_b4(q8.qs, l * 2 + 0);
        const int u_hi = get_int_b4(q8.qs, l * 2 + 1);
        const int dp =
            forge::cuda::forge_dp4a(sgrid_lo, u_lo, 0) + forge::cuda::forge_dp4a(sgrid_hi, u_hi, 0);
        if (l < 2)
            sum_l01 += dp;
        else
            sum_l23 += dp;
    }
    return d * d_q8 * ((float)sum_l01 * db0 + (float)sum_l23 * db1);
}

// ============================================================================
// PTQ1_0 (Prism ternary) × Q8_1 dot product.
//
// Block layout: 26 bytes of balanced-ternary digits + fp16 scale (d) at byte 26,
// 28 bytes total for 128 elements. Each digit byte encodes 5 (or 4) trits of a
// balanced-ternary number; the trit is extracted with the EXACT CPU formula
// (verified bit-exact against dequantize_ptq1_0_row / ptq1_0_row_dot). The 128
// elements map to 4 Q8_1 sub-blocks (Q8S = 4). The weight d is shared across the
// block; each Q8_1 sub-block has its own d8 scale, so the dot is
//   d * Σ_{sb=0..3} d8[sb] * dp4a(trits, x_q8[sb]).
// This is the dp4a counterpart of the FP32 ternary-dot path; the only difference
// is the activation is quantized to int8 (Q8_1) so the dot uses integer MACs.
// ============================================================================
static __device__ __forceinline__ int ptq1_0_trit_at(const uint8_t* db, int e) {
    int byte, level;
    if (e < 80) {
        byte = e % 16;
        level = e / 16;
    } else if (e < 120) {
        const int r = e - 80;
        byte = 16 + (r % 8);
        level = r / 8;
    } else {
        const int r = e - 120;
        byte = 24 + (r % 2);
        level = r / 2;
    }
    // Mirror CPU: q = (uint8_t)(b * 3^level); trit = ((uint16_t)q * 3 >> 8) - 1.
    static const int kPow3[5] = {1, 3, 9, 27, 81};
    const uint8_t q = static_cast<uint8_t>(static_cast<int>(db[byte]) * kPow3[level]);
    return static_cast<int>((static_cast<uint16_t>(q) * 3u) >> 8) - 1;
}

// SWAR trit decode: four consecutive digit bytes that sit at ONE level decode
// into four int8 trits packed in one int32, entirely in registers.
//
// Per byte the reference formula is
//   q = (uint8_t)(b * 3^level);  trit = ((uint16_t)q * 3 >> 8) - 1
// which is a per-byte function, so it decomposes into 16-bit lanes: put bytes
// {0,2} in lanes of `a` and {1,3} in lanes of `c`, multiply, mask the low byte
// of each lane, then take bits 8..9 (== q*3 >> 8) of each lane. `__byte_perm`
// then gathers the four low bytes in element order.
//
// Bench on the 4050: the decode is instruction-issue bound (109 GB/s decode vs
// 183 GB/s for the same 28B access pattern with trivial arithmetic), and a
// shared-memory LUT made it WORSE (60 GB/s) because the dependent LDS latency
// and bank conflicts cost more than the ALU it replaced.
static __device__ __forceinline__ int32_t ptq1_0_trits4_swar(uint32_t b4, int level) {
    constexpr int kPow3[5] = {1, 3, 9, 27, 81};
    const uint32_t k = static_cast<uint32_t>(kPow3[level]);
    const uint32_t a = b4 & 0x00FF00FFu;         // bytes 0 and 2 as 16-bit lanes
    const uint32_t c = (b4 >> 8) & 0x00FF00FFu;  // bytes 1 and 3
    // __vsub2 is a per-16-bit-lane subtract: a plain `- 0x00010001` borrows from
    // lane 1 when lane 0 underflows (digit 0 -> -1), corrupting its trit.
    constexpr uint32_t kOne = 0x00010001u;
    const uint32_t ta = __vsub2(((((a * k) & 0x00FF00FFu) * 3u >> 8) & 0x00030003u), kOne);
    const uint32_t tc = __vsub2(((((c * k) & 0x00FF00FFu) * 3u >> 8) & 0x00030003u), kOne);
    // ta lanes -> trits 0,2; tc lanes -> trits 1,3. Gather x.b0, y.b0, x.b2, y.b2.
    return static_cast<int32_t>(__byte_perm(ta, tc, 0x6240));
}

static __device__ __forceinline__ float vec_dot_ptq1_0_q8_1(
    const uint8_t* __restrict__ block_ptr, const block_q8_1_gemv* __restrict__ bq8_1) {
    uint16_t d_bits;
    memcpy(&d_bits, block_ptr + 26, sizeof(uint16_t));
    const float d = __half2float(reinterpret_cast<const __half&>(d_bits));

    int sumi[4] = {0, 0, 0, 0};
    // e < 120: the four elements of each group are four CONSECUTIVE digit bytes
    // at a single level, so one 32-bit load + one SWAR decode handles them.
#pragma unroll
    for (int e = 0; e < 120; e += 4) {
        int byte0, level;
        if (e < 80) {
            byte0 = e % 16;
            level = e / 16;
        } else {
            const int r = e - 80;
            byte0 = 16 + (r % 8);
            level = r / 8;
        }
        uint32_t b4;
        memcpy(&b4, block_ptr + byte0, sizeof(uint32_t));
        const int32_t packed = ptq1_0_trits4_swar(b4, level);
        const int sb = e / 32;
        sumi[sb] += forge::cuda::forge_dp4a(packed, get_int_b4(bq8_1[sb].qs, (e % 32) / 4), 0);
    }
    // e = 120..127: only bytes 24/25 remain and levels alternate within a
    // four-element group, so decode these with the scalar reference.
#pragma unroll
    for (int e = 120; e < 128; e += 4) {
        const int sb = 3;
        const int32_t packed =
            static_cast<int32_t>(static_cast<uint8_t>(ptq1_0_trit_at(block_ptr, e + 0))) |
            (static_cast<int32_t>(static_cast<uint8_t>(ptq1_0_trit_at(block_ptr, e + 1))) << 8) |
            (static_cast<int32_t>(static_cast<uint8_t>(ptq1_0_trit_at(block_ptr, e + 2))) << 16) |
            (static_cast<int32_t>(static_cast<uint8_t>(ptq1_0_trit_at(block_ptr, e + 3))) << 24);
        sumi[sb] += forge::cuda::forge_dp4a(packed, get_int_b4(bq8_1[sb].qs, (e % 32) / 4), 0);
    }
    return d * (bq8_1[0].ds.x * sumi[0] + bq8_1[1].ds.x * sumi[1] + bq8_1[2].ds.x * sumi[2] +
                bq8_1[3].ds.x * sumi[3]);
}

// Scalar reference decode (pre-SWAR). Kept as the bit-exactness oracle: the
// legacy GEMV kernel and the parity bench use it.
static __device__ __forceinline__ float vec_dot_ptq1_0_q8_1_ref(
    const uint8_t* __restrict__ block_ptr, const block_q8_1_gemv* __restrict__ bq8_1) {
    uint16_t d_bits;
    memcpy(&d_bits, block_ptr + 26, sizeof(uint16_t));
    const float d = __half2float(reinterpret_cast<const __half&>(d_bits));

    int sumi[4] = {0, 0, 0, 0};
#pragma unroll
    for (int e = 0; e < 128; e += 4) {
        const int sb = e / 32;
        const int t0 = ptq1_0_trit_at(block_ptr, e + 0);
        const int t1 = ptq1_0_trit_at(block_ptr, e + 1);
        const int t2 = ptq1_0_trit_at(block_ptr, e + 2);
        const int t3 = ptq1_0_trit_at(block_ptr, e + 3);
        // Pack 4 trits as 4 int8 lanes; mask each to its byte so a -1 (0xFF) in
        // one lane cannot contaminate the others when shifted/OR-ed.
        const int32_t packed =
            (static_cast<int32_t>(static_cast<uint8_t>(static_cast<int8_t>(t0)))) |
            (static_cast<int32_t>(static_cast<uint8_t>(static_cast<int8_t>(t1))) << 8) |
            (static_cast<int32_t>(static_cast<uint8_t>(static_cast<int8_t>(t2))) << 16) |
            (static_cast<int32_t>(static_cast<uint8_t>(static_cast<int8_t>(t3))) << 24);
        const int q8 = get_int_b4(bq8_1[sb].qs, (e % 32) / 4);
        sumi[sb] += forge::cuda::forge_dp4a(packed, q8, 0);
    }
    return d * (bq8_1[0].ds.x * sumi[0] + bq8_1[1].ds.x * sumi[1] + bq8_1[2].ds.x * sumi[2] +
                bq8_1[3].ds.x * sumi[3]);
}

// Upload the IQ2_XS / IQ4_NL dequant tables for the CURRENT TU. Each TU that
// uses the vec_dot above (cuda_gemv.cu via ensure_gemv_iq_tables, cuda_moe.cu
// via this helper) must call it from a host context at least once before
// launching the kernels. Self-guarding so repeated calls are cheap.
static inline void ensure_iq_moe_tables() {
    static bool uploaded = false;
    if (uploaded)
        return;
    cudaMemcpyToSymbol(c_kvalues_iq4nl, forge::ops::kvalues_iq4nl, sizeof(int8_t) * 16);
    cudaMemcpyToSymbol(c_ksigns_iq2xs, h_ksigns_iq2xs_gemv, sizeof(uint8_t) * 128);
    cudaMemcpyToSymbol(c_iq2xs_grid, forge::ops::iq2xs_grid, sizeof(uint64_t) * 512);
    uploaded = true;
}

namespace forge {
namespace cuda {
// Defined in cuda_gemv.cu: returns x quantized to Q8_1 (consuming a prepared
// shared slot when present, otherwise quantizing into scratch).
block_q8_1_gemv* gemv_take_x_q8(const float* x, int K, int M, cudaStream_t stream);
}  // namespace cuda
}  // namespace forge
