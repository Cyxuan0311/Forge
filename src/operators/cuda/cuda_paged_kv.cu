// =========================================================================
// cuda_paged_kv.cu — Phase 4: CUDA paged KV cache kernels
//
// Two responsibilities:
//   1. launch_kv_scatter(): batch-writes FP32 K/V rows directly into pages,
//      quantizing to the target dtype in-place. No host staging.
//   2. launch_paged_flash_attention_gqa_decode_{q4_0,f16,q8_0,q4_k}(): paged
//      attention decode kernels that traverse the sequence page table
//      directly, never materializing a contiguous K/V tensor. The q4_k variant
//      reads the GGUF block_q4_K layout (head_dim==256 only).
//
// Page data layout: each page is a fixed-size device buffer of
// (page_size * row_bytes) bytes. A device pointer table (page_ptrs[page_id])
// gives the base of each page. The sequence page table (page_ids[j])
// maps logical page index -> physical page id.
//
// Row pointer for logical KV position j:
//   page_id   = page_ids[j / page_size]
//   offset    = j % page_size
//   row_ptr   = page_ptrs[page_id] + offset * row_bytes
// =========================================================================

#include <cstdio>

#include "cuda_attn_common.cuh"
#include "cuda_common.h"
#include "forge/cuda_kernels.h"
#include "forge/fp8_utils.h"
#include "forge/kv_cache.h"  // KVCacheDType full definition (for switch in launch_kv_scatter)
#include "forge/cuda_stream_route.h"  // CUDA Graph capture stream routing

//
// q4_0 nibble decode. The nibble is stored UNSIGNED and OFFSET BY 8: both
// writers this kernel must agree with -- cuda::launch_quantize_q4_0_matrix
// (contiguous cache) and quantize_row_q4_0 (paged cache) -- encode
// nibble = clamp(round(x/d) + 8, 0, 15), so the decode is (n & 0xF) - 8.
//
// Do not "fix" this to sign-extension. dequantize_q4_0_cpu() in kv_cache.cpp
// does use a sign-extended int4 with a negative scale, so the CPU and CUDA
// q4_0 encodings genuinely differ. Reading CUDA-written rows with the CPU
// convention is wrong by +8 on every element. A test that fills a cache with
// quantize_row() (the CPU quantizer) and compares against dequantize_q4_0_cpu()
// will pass a wrong kernel and reject a right one, because it only ever checks
// CPU-to-CPU self-consistency. See kv-quant-q4-0.md.
#define FORGE_Q4_0_NIBBLE(n) (((n) & 0x0F) - 8)

namespace forge {
namespace cuda {

// =========================================================================
// Device helper: resolve a logical KV row pointer via the page table.
// When page_ids == nullptr, falls back to contiguous layout (base + j*row_bytes).
// =========================================================================
// `ring_pages` (>=1) marks a SWA layer whose page table is a fixed-size ring of
// `ring_pages` entries: a logical position j maps to slot (j/page_size)%ring_pages.
// When ring_pages==0 the page table is indexed by absolute page number (legacy).
// SWA ring is gated behind FORGE_SWA_RING; see src/inference/kv_storage.cpp.
__device__ __forceinline__ const uint8_t* paged_kv_row(const uint8_t* base,
                                                       const int32_t* __restrict__ page_ids,
                                                       void* const* __restrict__ page_ptrs,
                                                       int page_size, size_t row_bytes, int j,
                                                       int ring_pages = 0) {
    if (page_ids == nullptr) {
        return base + (size_t)j * row_bytes;
    }
    int page_idx = j / page_size;
    if (ring_pages > 0) {
        page_idx %= ring_pages;
        if (page_idx < 0)
            page_idx += ring_pages;
    }
    int offset = j - (j / page_size) * page_size;
    int page_id = page_ids[page_idx];
    const uint8_t* page_base = static_cast<const uint8_t*>(page_ptrs[page_id]);
    return page_base + (size_t)offset * row_bytes;
}

__device__ __forceinline__ uint8_t* paged_kv_row_mut(uint8_t* base,
                                                     const int32_t* __restrict__ page_ids,
                                                     void* const* __restrict__ page_ptrs,
                                                     int page_size, size_t row_bytes, int j,
                                                     int ring_pages = 0) {
    if (page_ids == nullptr) {
        return base + (size_t)j * row_bytes;
    }
    int page_idx = j / page_size;
    if (ring_pages > 0) {
        page_idx %= ring_pages;
        if (page_idx < 0)
            page_idx += ring_pages;
    }
    int offset = j - (j / page_size) * page_size;
    int page_id = page_ids[page_idx];
    uint8_t* page_base = static_cast<uint8_t*>(page_ptrs[page_id]);
    return page_base + (size_t)offset * row_bytes;
}

// =========================================================================
// Row quantization device functions.
// Each writes one row of `n` FP32 elements into the target dtype buffer `dst`.
// Thread cooperation: blockDim.x threads cooperate per row.
// =========================================================================

// ---- F16 row: FP32 -> FP16 ----
__device__ __forceinline__ void quantize_row_f16(const float* __restrict__ src,
                                                 __half* __restrict__ dst, int n) {
    int tid = threadIdx.x;
    int bs = blockDim.x;
    for (int i = tid; i < n; i += bs) {
        dst[i] = __float2half(src[i]);
    }
}

// ---- FP32 row: memcpy ----
__device__ __forceinline__ void copy_row_fp32(const float* __restrict__ src,
                                              float* __restrict__ dst, int n) {
    int tid = threadIdx.x;
    int bs = blockDim.x;
    for (int i = tid; i < n; i += bs) {
        dst[i] = src[i];
    }
}

// ---- Q8_0 row: fp16 scale + int8 qs[32], 34 bytes per 32-elem block ----
__device__ __forceinline__ void quantize_row_q8_0(const float* __restrict__ src,
                                                  uint8_t* __restrict__ dst, int n) {
    const int QK = 32;
    const int Q8_0_BLOCK_SIZE = 34;
    int num_blocks = (n + QK - 1) / QK;
    int tid = threadIdx.x;
    int bs = blockDim.x;

    for (int bi = tid; bi < num_blocks; bi += bs) {
        int start = bi * QK;
        int end = min(start + QK, n);

        float amax = 0.0f;
        for (int i = start; i < end; ++i) {
            amax = fmaxf(amax, fabsf(src[i]));
        }
        float d = amax / 127.0f;
        if (d == 0.0f)
            d = 1.0f;  // avoid div-by-zero; scale becomes irrelevant
        float id = 1.0f / d;

        uint8_t* block_ptr = dst + bi * Q8_0_BLOCK_SIZE;
        // Store the fp16 scale as a single 16-bit store (see cuda_quant.cu
        // quantize_q8_0_matrix_kernel for why memcpy/byte-stores into a
        // uint8_t* get clobbered by the subsequent aliased int8_t writes).
        {
            __half scale_half = __float2half(d);
            uint16_t s;
            memcpy(&s, &scale_half, sizeof(uint16_t));
            *reinterpret_cast<uint16_t*>(block_ptr) = s;
        }
        int8_t* qs = reinterpret_cast<int8_t*>(block_ptr + 2);

        for (int i = 0; i < QK; ++i) {
            int idx = start + i;
            float v = (idx < end) ? src[idx] * id : 0.0f;
            int q = (int)roundf(v);
            q = max(-128, min(127, q));
            qs[i] = static_cast<int8_t>(q);
        }
    }
}

// ---- Q4_0 row: fp16 scale + 4-bit packed nibbles, 18 bytes per 32-elem block ----
__device__ __forceinline__ void quantize_row_q4_0(const float* __restrict__ src,
                                                  uint8_t* __restrict__ dst, int n) {
    const int QK = 32;
    const int Q4_0_BLOCK_SIZE = 18;
    int num_blocks = (n + QK - 1) / QK;
    int tid = threadIdx.x;
    int bs = blockDim.x;

    for (int bi = tid; bi < num_blocks; bi += bs) {
        int start = bi * QK;
        int end = min(start + QK, n);

        // Scale from amax (the max ABSOLUTE value), matching
        // launch_quantize_q4_0_matrix and the CPU writers.
        //
        // This used to use max_val, the *signed* value of the
        // largest-magnitude element. Note what that is and is not: |max_val| is
        // always amax here, since max_val tracks whichever element set amax, so
        // the scale MAGNITUDE was always right and only its SIGN varied. A
        // sign-flipped scale just mirrors the level set, and the decoder reads
        // the sign back out of the stored per-block d, so the pair stayed
        // self-consistent -- measured quantisation error on one-sided data is
        // actually slightly LOWER with the signed scale, because the level set
        // then faces the side the data is on.
        //
        // So this was an inconsistency rather than a miscompute, and it is
        // worth fixing for that reason: with all three writers agreeing, a row
        // written by any of them is byte-identical, which is what the q4_0
        // encoding test asserts and what makes provenance irrelevant. Do not
        // read this as a fix for a wrong-answer bug.
        float amax = 0.0f;
        for (int i = start; i < end; ++i)
            amax = fmaxf(amax, fabsf(src[i]));
        float d = amax / -8.0f;
        if (d == 0.0f)
            d = -1.0f;
        float id = 1.0f / d;

        uint8_t* block_ptr = dst + bi * Q4_0_BLOCK_SIZE;
        // Store fp16 scale as a 16-bit store (see cuda_quant.cu
        // quantize_q8_0_matrix_kernel comment for why memcpy/byte-stores into a
        // uint8_t* get clobbered by subsequent aliased int8/uint8 writes).
        {
            __half scale_half = __float2half(d);
            uint16_t s;
            memcpy(&s, &scale_half, sizeof(uint16_t));
            *reinterpret_cast<uint16_t*>(block_ptr) = s;
        }
        uint8_t* qs = block_ptr + 2;

        for (int i = 0; i < 16; ++i) {
            int idx0 = start + i;
            int idx1 = start + i + 16;
            float x0 = (idx0 < end) ? src[idx0] * id : 0.0f;
            float x1 = (idx1 < end) ? src[idx1] * id : 0.0f;
            uint8_t qi0 = min(15, max(0, (int)(x0 + 8.5f)));
            uint8_t qi1 = min(15, max(0, (int)(x1 + 8.5f)));
            qs[i] = (qi0 & 0x0F) | ((qi1 & 0x0F) << 4);
        }
    }
}

// ---- Q4_K row: standard GGUF block_q4_K, 144 bytes per 256-elem block ----
// Encoding MUST match cuda_quant.cu::quantize_q4_k_matrix_kernel EXACTLY (same
// fp16 scale/min rounding, same 6-bit scale pack, same nibble interleave) so the
// paged Q4_K store shares the decoder with the contiguous fused_q4_k /
// FusedQ4_K kernels. See that kernel's header comment for the format rationale.
__device__ __forceinline__ void quantize_row_q4_k(const float* __restrict__ src,
                                                  uint8_t* __restrict__ dst, int n) {
    constexpr int QK_K = 256;
    constexpr int Q4_K_BLOCK_SIZE = 144;
    int num_blocks = (n + QK_K - 1) / QK_K;
    for (int bi = 0; bi < num_blocks; ++bi) {
        const int start = bi * QK_K;
        const int end = min(start + QK_K, n);
        uint8_t* bp = dst + static_cast<size_t>(bi) * Q4_K_BLOCK_SIZE;

        float lo = 0.0f, hi = 0.0f;
        for (int i = start; i < end; ++i) {
            lo = fminf(lo, src[i]);
            hi = fmaxf(hi, src[i]);
        }
        const float offset = fmaxf(0.0f, -lo);
        float d = (hi + offset) / 15.0f;
        if (d <= 0.0f) d = 1.0f;

        const __half d_h = __float2half(d);
        const __half dm_h = __float2half(offset);
        uint16_t d_bits, dm_bits;
        memcpy(&d_bits, &d_h, sizeof(uint16_t));
        memcpy(&dm_bits, &dm_h, sizeof(uint16_t));
        *reinterpret_cast<uint16_t*>(bp) = d_bits;
        *reinterpret_cast<uint16_t*>(bp + 2) = dm_bits;

        uint8_t* s = bp + 4;
        for (int j = 0; j < 4; ++j) {
            s[j] = 1;
            s[j + 4] = 1;
        }
        for (int j = 4; j < 8; ++j)
            s[j + 4] = 0x11;

        float d_r = __half2float(d_h);
        if (!(d_r > 0.0f)) d_r = 1.0f;
        const float off_r = __half2float(dm_h);
        const float inv_d = 1.0f / d_r;
        uint8_t L[QK_K];
        for (int i = 0; i < QK_K; ++i) {
            const int idx = start + i;
            const float v = (idx < end) ? src[idx] : 0.0f;
            int q = static_cast<int>((v + off_r) * inv_d + 0.5f);
            q = min(15, max(0, q));
            L[i] = static_cast<uint8_t>(q);
        }

        uint8_t* qs = bp + 16;
        for (int g = 0; g < 4; ++g) {
            for (int l = 0; l < 32; ++l)
                qs[g * 32 + l] =
                    static_cast<uint8_t>(L[g * 64 + l] | (L[g * 64 + 32 + l] << 4));
        }
    }
}

// =========================================================================
// kv_scatter_kernel — one block per token, writes K and V rows for that token.
//
// Each block quantizes one K row and one V row into the target page slot.
// KV dtype is selected at launch time via separate kernel instantiations to
// keep the inner loop branch-free.
//
// pos:        starting logical position for this batch of tokens.
// page_size:  tokens per page.
// kv_dim:     elements per K/V row (= num_kv_heads * head_dim).
// =========================================================================

// KRowFn / VRowFn: void(const float* src, uint8_t* dst, int n).
// They are separate template parameters because K and V can have
// different cache dtypes (-ctk/-ctv). They used to be one RowFn applied to both,
// while the caller passed v_row_bytes sized for V's dtype: for an asymmetric
// config the V rows were written with K's block layout into storage sized for
// V's, running off the end of the page. --paged-kv -ctk q8_0 -ctv q4_0 segfaulted
// 3 times out of 3.
template <typename KRowFn, typename VRowFn>
__global__ void kv_scatter_kernel(const float* __restrict__ k_src, const float* __restrict__ v_src,
                                  void* const* __restrict__ k_page_ptrs,
                                  void* const* __restrict__ v_page_ptrs,
                                  const int32_t* __restrict__ page_ids, int n_tokens, int64_t pos,
                                  int page_size, int kv_dim, size_t k_row_bytes,
                                  size_t v_row_bytes, int ring_pages = 0) {
    int tok = blockIdx.x;
    if (tok >= n_tokens)
        return;

    int64_t abs_pos = pos + tok;
    int page_idx = (int)(abs_pos / page_size);
    int offset = (int)(abs_pos - (int64_t)page_idx * page_size);
    int slot = page_idx;
    if (ring_pages > 0) {
        slot %= ring_pages;
        if (slot < 0)
            slot += ring_pages;
    }
    int page_id = page_ids[slot];

    uint8_t* k_dst = static_cast<uint8_t*>(k_page_ptrs[page_id]) + (size_t)offset * k_row_bytes;
    uint8_t* v_dst = static_cast<uint8_t*>(v_page_ptrs[page_id]) + (size_t)offset * v_row_bytes;

    const float* k_row_src = k_src + (size_t)tok * kv_dim;
    const float* v_row_src = v_src + (size_t)tok * kv_dim;

    KRowFn()(k_row_src, k_dst, kv_dim);
    __syncthreads();
    VRowFn()(v_row_src, v_dst, kv_dim);
}

// Row functor types for template dispatch
struct RowFnF16 {
    __device__ void operator()(const float* s, uint8_t* d, int n) {
        quantize_row_f16(s, reinterpret_cast<__half*>(d), n);
    }
};
struct RowFnFP32 {
    __device__ void operator()(const float* s, uint8_t* d, int n) {
        copy_row_fp32(s, reinterpret_cast<float*>(d), n);
    }
};
struct RowFnQ8_0 {
    __device__ void operator()(const float* s, uint8_t* d, int n) { quantize_row_q8_0(s, d, n); }
};
struct RowFnQ4_0 {
    __device__ void operator()(const float* s, uint8_t* d, int n) { quantize_row_q4_0(s, d, n); }
};
struct RowFnQ4_K {
    __device__ void operator()(const float* s, uint8_t* d, int n) { quantize_row_q4_k(s, d, n); }
};

// =========================================================================
// launch_kv_scatter — public entry point.
// Writes n_tokens K/V rows starting at logical position `pos` into the paged
// KV cache, quantizing to `dtype` in-place on device.
// =========================================================================
// type_k and type_v are separate because -ctk/-ctv allow an asymmetric pair.
template <typename KRowFn, typename VRowFn>
static void scatter_with(int n_tokens, const float* k_src, const float* v_src,
                         void* const* k_page_ptrs, void* const* v_page_ptrs, const int32_t* page_ids,
                         int64_t pos, int page_size, int kv_dim, size_t k_row_bytes,
                         size_t v_row_bytes, int ring_pages, cudaStream_t stream) {
    kv_scatter_kernel<KRowFn, VRowFn><<<n_tokens, 256, 0, stream>>>(
        k_src, v_src, k_page_ptrs, v_page_ptrs, page_ids, n_tokens, pos, page_size, kv_dim,
        k_row_bytes, v_row_bytes, ring_pages);
}

void launch_kv_scatter(const float* k_src, const float* v_src, void* const* k_page_ptrs,
                       void* const* v_page_ptrs, const int32_t* page_ids, int n_tokens, int64_t pos,
                       int page_size, int kv_dim, size_t k_row_bytes, size_t v_row_bytes,
                       KVCacheDType type_k, KVCacheDType type_v, cudaStream_t stream,
                       int ring_pages) {
    if (n_tokens <= 0)
        return;
    const auto kfn = [&](auto kf, auto vf) {
        scatter_with<decltype(kf), decltype(vf)>(n_tokens, k_src, v_src, k_page_ptrs, v_page_ptrs,
                                                 page_ids, pos, page_size, kv_dim, k_row_bytes,
                                                 v_row_bytes, ring_pages, stream);
    };
    // 3x3 dispatch on (K, V).
    if (type_k == KVCacheDType::F16 && type_v == KVCacheDType::F16) kfn(RowFnF16{}, RowFnF16{});
    else if (type_k == KVCacheDType::F16 && type_v == KVCacheDType::Q8_0) kfn(RowFnF16{}, RowFnQ8_0{});
    else if (type_k == KVCacheDType::F16 && type_v == KVCacheDType::Q4_0) kfn(RowFnF16{}, RowFnQ4_0{});
    else if (type_k == KVCacheDType::Q8_0 && type_v == KVCacheDType::F16) kfn(RowFnQ8_0{}, RowFnF16{});
    else if (type_k == KVCacheDType::Q8_0 && type_v == KVCacheDType::Q8_0) kfn(RowFnQ8_0{}, RowFnQ8_0{});
    else if (type_k == KVCacheDType::Q8_0 && type_v == KVCacheDType::Q4_0) kfn(RowFnQ8_0{}, RowFnQ4_0{});
    else if (type_k == KVCacheDType::Q4_0 && type_v == KVCacheDType::F16) kfn(RowFnQ4_0{}, RowFnF16{});
    else if (type_k == KVCacheDType::Q4_0 && type_v == KVCacheDType::Q8_0) kfn(RowFnQ4_0{}, RowFnQ8_0{});
    else if (type_k == KVCacheDType::Q4_0 && type_v == KVCacheDType::Q4_0) kfn(RowFnQ4_0{}, RowFnQ4_0{});
    else if (type_k == KVCacheDType::Q4_K && type_v == KVCacheDType::Q4_K) kfn(RowFnQ4_K{}, RowFnQ4_K{});
    else {
        fprintf(stderr, "[ERROR] launch_kv_scatter: unsupported dtype pair K=%d V=%d\n",
                static_cast<int>(type_k), static_cast<int>(type_v));
    }
}

// =========================================================================
// kv_scatter_rows_kernel — row-batched variant for real multi-sequence decode.
// One block per row: row r writes its single K/V token at logical position
// d_pos[r] through ITS OWN page table page_ids_by_row[r]. Everything that
// varies per step (position, page table) is read from device arrays, so the
// launch shape and argument set are identical every step — capturable.
// =========================================================================
template <typename KRowFn, typename VRowFn>
__global__ void kv_scatter_rows_kernel(const float* __restrict__ k_src,
                                       const float* __restrict__ v_src,
                                       void* const* __restrict__ k_page_ptrs,
                                       void* const* __restrict__ v_page_ptrs,
                                       const int32_t* const* __restrict__ page_ids_by_row,
                                       const int64_t* __restrict__ d_pos, int rows, int page_size,
                                       int kv_dim, size_t k_row_bytes, size_t v_row_bytes,
                                       int ring_pages = 0) {
    int r = blockIdx.x;
    if (r >= rows)
        return;
    const int64_t abs_pos = d_pos[r];
    const int32_t* page_ids = page_ids_by_row[r];
    int page_idx = (int)(abs_pos / page_size);
    int offset = (int)(abs_pos - (int64_t)page_idx * page_size);
    int slot = page_idx;
    if (ring_pages > 0) {
        slot %= ring_pages;
        if (slot < 0)
            slot += ring_pages;
    }
    int page_id = page_ids[slot];

    uint8_t* k_dst = static_cast<uint8_t*>(k_page_ptrs[page_id]) + (size_t)offset * k_row_bytes;
    uint8_t* v_dst = static_cast<uint8_t*>(v_page_ptrs[page_id]) + (size_t)offset * v_row_bytes;

    KRowFn()(k_src + (size_t)r * kv_dim, k_dst, kv_dim);
    __syncthreads();
    VRowFn()(v_src + (size_t)r * kv_dim, v_dst, kv_dim);
}

// type_k and type_v are separate because -ctk/-ctv allow an asymmetric pair.
template <typename KRowFn, typename VRowFn>
static void scatter_rows_with(int rows, const float* k_src, const float* v_src,
                              void* const* k_page_ptrs, void* const* v_page_ptrs,
                              const int32_t* const* page_ids_by_row, const int64_t* d_pos,
                              int page_size, int kv_dim, size_t k_row_bytes, size_t v_row_bytes,
                              int ring_pages, cudaStream_t stream) {
    kv_scatter_rows_kernel<KRowFn, VRowFn><<<rows, 256, 0, stream>>>(
        k_src, v_src, k_page_ptrs, v_page_ptrs, page_ids_by_row, d_pos, rows, page_size, kv_dim,
        k_row_bytes, v_row_bytes, ring_pages);
}

void launch_kv_scatter_rows(const float* k_src, const float* v_src, void* const* k_page_ptrs,
                            void* const* v_page_ptrs, const int32_t* const* page_ids_by_row,
                            const int64_t* d_pos, int rows, int page_size, int kv_dim,
                            size_t k_row_bytes, size_t v_row_bytes, KVCacheDType type_k,
                            KVCacheDType type_v, cudaStream_t stream, int ring_pages) {
    stream = ::forge::cuda::route(stream);  // CUDA Graph capture routing
    if (rows <= 0)
        return;
    const auto kfn = [&](auto kf, auto vf) {
        scatter_rows_with<decltype(kf), decltype(vf)>(rows, k_src, v_src, k_page_ptrs, v_page_ptrs,
                                                      page_ids_by_row, d_pos, page_size, kv_dim,
                                                      k_row_bytes, v_row_bytes, ring_pages, stream);
    };
    if (type_k == KVCacheDType::F16 && type_v == KVCacheDType::F16) kfn(RowFnF16{}, RowFnF16{});
    else if (type_k == KVCacheDType::F16 && type_v == KVCacheDType::Q8_0) kfn(RowFnF16{}, RowFnQ8_0{});
    else if (type_k == KVCacheDType::F16 && type_v == KVCacheDType::Q4_0) kfn(RowFnF16{}, RowFnQ4_0{});
    else if (type_k == KVCacheDType::Q8_0 && type_v == KVCacheDType::F16) kfn(RowFnQ8_0{}, RowFnF16{});
    else if (type_k == KVCacheDType::Q8_0 && type_v == KVCacheDType::Q8_0) kfn(RowFnQ8_0{}, RowFnQ8_0{});
    else if (type_k == KVCacheDType::Q8_0 && type_v == KVCacheDType::Q4_0) kfn(RowFnQ8_0{}, RowFnQ4_0{});
    else if (type_k == KVCacheDType::Q4_0 && type_v == KVCacheDType::F16) kfn(RowFnQ4_0{}, RowFnF16{});
    else if (type_k == KVCacheDType::Q4_0 && type_v == KVCacheDType::Q8_0) kfn(RowFnQ4_0{}, RowFnQ8_0{});
    else if (type_k == KVCacheDType::Q4_0 && type_v == KVCacheDType::Q4_0) kfn(RowFnQ4_0{}, RowFnQ4_0{});
    else if (type_k == KVCacheDType::Q4_K && type_v == KVCacheDType::Q4_K) kfn(RowFnQ4_K{}, RowFnQ4_K{});
    else {
        fprintf(stderr, "[ERROR] launch_kv_scatter_rows: unsupported dtype pair K=%d V=%d\n",
                static_cast<int>(type_k), static_cast<int>(type_v));
    }
}

// =========================================================================
// Paged Flash Attention GQA Decode kernels.
//
// Identical math to the fused (contiguous) decode kernels in cuda_fused_attn.cu,
// except the K/V row pointer is resolved through the page table. Single-pass
// online softmax, works for all HEAD_DIM (64..512).
// =========================================================================

// ---- Q4_0 paged decode ----
template <int HEAD_DIM, int NUM_WARPS>
__global__ void paged_attn_q4_0_decode_kernel(const float* __restrict__ Q,
                                              void* const* __restrict__ k_page_ptrs,
                                              void* const* __restrict__ v_page_ptrs,
                                              const int32_t* __restrict__ page_ids,
                                              float* __restrict__ O, int kv_len, int num_heads,
                                              int num_kv_heads, int page_size, size_t q_row_size,
                                              const float* __restrict__ mask_row, int kv_start,
                                              int q_row_elems = 0,
                                              const int32_t* const* page_ids_by_row = nullptr,
                                              const int* d_kv_len = nullptr,
                                              const int* d_kv_start = nullptr, int ring_pages = 0) {
    // Row-aware indexing: q_row_elems > 0 marks a batched decode launch where
    // Q/O hold `rows` consecutive [num_heads * head_dim] rows, so blockIdx.x
    // maps to (row, head) and the per-row scalars are read from device arrays
    // (page table / kv_len / kv_start may differ per sequence). With the
    // default 0 the kernel behaves exactly as the single-sequence form.
    const int row = (q_row_elems > 0) ? (blockIdx.x / num_heads) : 0;
    int h = (q_row_elems > 0) ? (blockIdx.x - row * num_heads) : blockIdx.x;
    if (h >= num_heads)
        return;
    if (q_row_elems > 0) {
        Q += (size_t)row * q_row_elems;
        O += (size_t)row * q_row_elems;
    }
    if (page_ids_by_row != nullptr)
        page_ids = page_ids_by_row[row];
    if (d_kv_len != nullptr)
        kv_len = d_kv_len[row];
    if (d_kv_start != nullptr)
        kv_start = d_kv_start[row];

    int kv_groups = num_heads / num_kv_heads;
    int kv_h = h / kv_groups;

    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    int tid = threadIdx.x;
    int block_size = blockDim.x;

    constexpr int BLOCK_ELEMS = 32;
    constexpr int Q4_0_BLOCK_SIZE = 18;
    constexpr int NUM_BLOCKS_PER_HEAD = HEAD_DIM / BLOCK_ELEMS;

    const size_t head_byte_offset = (size_t)kv_h * NUM_BLOCKS_PER_HEAD * Q4_0_BLOCK_SIZE;

    __shared__ float s_q[HEAD_DIM];
    for (int d = tid; d < HEAD_DIM; d += block_size) {
        s_q[d] = Q[h * HEAD_DIM + d];
    }
    __syncthreads();

    const float scale = 1.0f / sqrtf(static_cast<float>(HEAD_DIM));

    float local_max = -1e30f;
    float local_sum = 0.0f;
    float local_acc[HEAD_DIM];
#pragma unroll
    for (int d = 0; d < HEAD_DIM; ++d)
        local_acc[d] = 0.0f;

    for (int j = kv_start + tid; j < kv_len; j += block_size) {
        if (mask_row != nullptr && mask_row[j] < -1e20f)
            continue;

        const uint8_t* k_row =
            paged_kv_row(nullptr, page_ids, k_page_ptrs, page_size, q_row_size, j, ring_pages) +
            head_byte_offset;
        const uint8_t* v_row =
            paged_kv_row(nullptr, page_ids, v_page_ptrs, page_size, q_row_size, j, ring_pages) +
            head_byte_offset;

        float dot = 0.0f;
#pragma unroll
        for (int bi = 0; bi < NUM_BLOCKS_PER_HEAD; ++bi) {
            const uint8_t* block_ptr = k_row + bi * Q4_0_BLOCK_SIZE;
            uint16_t scale_bits;
            memcpy(&scale_bits, block_ptr, sizeof(uint16_t));
            float k_scale = __half2float(reinterpret_cast<const __half&>(scale_bits));
            const uint8_t* qs = block_ptr + sizeof(__half);

#pragma unroll
            for (int i = 0; i < 16; ++i) {
                int val_lo = FORGE_Q4_0_NIBBLE(qs[i] & 0x0F);
                int val_hi = FORGE_Q4_0_NIBBLE((qs[i] >> 4) & 0x0F);
                int idx_lo = bi * 32 + i;
                int idx_hi = bi * 32 + i + 16;
                dot += s_q[idx_lo] * (val_lo * k_scale);
                dot += s_q[idx_hi] * (val_hi * k_scale);
            }
        }
        dot *= scale;
        if (mask_row != nullptr)
            dot += mask_row[j];

        float new_max = fmaxf(local_max, dot);
        float correction = expf(local_max - new_max);
        float weight = expf(dot - new_max);
        local_sum = local_sum * correction + weight;

#pragma unroll
        for (int bi = 0; bi < NUM_BLOCKS_PER_HEAD; ++bi) {
            const uint8_t* block_ptr = v_row + bi * Q4_0_BLOCK_SIZE;
            uint16_t scale_bits;
            memcpy(&scale_bits, block_ptr, sizeof(uint16_t));
            float v_scale = __half2float(reinterpret_cast<const __half&>(scale_bits));
            const uint8_t* qs = block_ptr + sizeof(__half);

#pragma unroll
            for (int i = 0; i < 16; ++i) {
                int val_lo = FORGE_Q4_0_NIBBLE(qs[i] & 0x0F);
                int val_hi = FORGE_Q4_0_NIBBLE((qs[i] >> 4) & 0x0F);
                int idx_lo = bi * 32 + i;
                int idx_hi = bi * 32 + i + 16;
                local_acc[idx_lo] = local_acc[idx_lo] * correction + weight * (val_lo * v_scale);
                local_acc[idx_hi] = local_acc[idx_hi] * correction + weight * (val_hi * v_scale);
            }
        }
        local_max = new_max;
    }

    float warp_max = warp_reduce_max(local_max);
    float rescale = expf(local_max - warp_max);
    float warp_sum = warp_reduce_sum(local_sum * rescale);
    float warp_acc[HEAD_DIM];
#pragma unroll
    for (int d = 0; d < HEAD_DIM; ++d)
        warp_acc[d] = local_acc[d] * rescale;
#pragma unroll
    for (int d = 0; d < HEAD_DIM; ++d)
        warp_acc[d] = warp_reduce_sum(warp_acc[d]);

    __shared__ float s_warp_max[NUM_WARPS];
    __shared__ float s_warp_sum[NUM_WARPS];
    __shared__ float s_warp_acc[NUM_WARPS * HEAD_DIM];

    if (lane == 0) {
        s_warp_max[warp_id] = warp_max;
        s_warp_sum[warp_id] = warp_sum;
    }
    for (int d = lane; d < HEAD_DIM; d += 32) {
        s_warp_acc[warp_id * HEAD_DIM + d] = warp_acc[d];
    }
    __syncthreads();

    cross_warp_merge_and_write<HEAD_DIM, NUM_WARPS>(s_warp_max, s_warp_sum, s_warp_acc, O, h, lane);
}

// ---- F16 paged decode ----
template <int HEAD_DIM, int NUM_WARPS>
__global__ void paged_attn_f16_decode_kernel(const float* __restrict__ Q,
                                             void* const* __restrict__ k_page_ptrs,
                                             void* const* __restrict__ v_page_ptrs,
                                             const int32_t* __restrict__ page_ids,
                                             float* __restrict__ O, int kv_len, int num_heads,
                                             int num_kv_heads, int page_size, size_t q_row_size,
                                              const float* __restrict__ mask_row, int kv_start,
                                              int q_row_elems = 0,
                                              const int32_t* const* page_ids_by_row = nullptr,
                                              const int* d_kv_len = nullptr,
                                              const int* d_kv_start = nullptr, int ring_pages = 0) {
    // Row-aware indexing: q_row_elems > 0 marks a batched decode launch where
    // Q/O hold `rows` consecutive [num_heads * head_dim] rows, so blockIdx.x
    // maps to (row, head) and the per-row scalars are read from device arrays
    // (page table / kv_len / kv_start may differ per sequence). With the
    // default 0 the kernel behaves exactly as the single-sequence form.
    const int row = (q_row_elems > 0) ? (blockIdx.x / num_heads) : 0;
    int h = (q_row_elems > 0) ? (blockIdx.x - row * num_heads) : blockIdx.x;
    if (h >= num_heads)
        return;
    if (q_row_elems > 0) {
        Q += (size_t)row * q_row_elems;
        O += (size_t)row * q_row_elems;
    }
    if (page_ids_by_row != nullptr)
        page_ids = page_ids_by_row[row];
    if (d_kv_len != nullptr)
        kv_len = d_kv_len[row];
    if (d_kv_start != nullptr)
        kv_start = d_kv_start[row];

    int kv_groups = num_heads / num_kv_heads;
    int kv_h = h / kv_groups;

    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    int tid = threadIdx.x;
    int block_size = blockDim.x;

    const size_t head_byte_offset = (size_t)kv_h * HEAD_DIM * sizeof(__half);

    __shared__ float s_q[HEAD_DIM];
    for (int d = tid; d < HEAD_DIM; d += block_size) {
        s_q[d] = Q[h * HEAD_DIM + d];
    }
    __syncthreads();

    const float scale = 1.0f / sqrtf(static_cast<float>(HEAD_DIM));

    float local_max = -1e30f;
    float local_sum = 0.0f;
    float local_acc[HEAD_DIM];
#pragma unroll
    for (int d = 0; d < HEAD_DIM; ++d)
        local_acc[d] = 0.0f;

    for (int j = kv_start + tid; j < kv_len; j += block_size) {
        if (mask_row != nullptr && mask_row[j] < -1e20f)
            continue;

        const __half* k_row = reinterpret_cast<const __half*>(
            paged_kv_row(nullptr, page_ids, k_page_ptrs, page_size, q_row_size, j, ring_pages) +
            head_byte_offset);
        const __half* v_row = reinterpret_cast<const __half*>(
            paged_kv_row(nullptr, page_ids, v_page_ptrs, page_size, q_row_size, j, ring_pages) +
            head_byte_offset);

        float dot = 0.0f;
#pragma unroll
        for (int d = 0; d < HEAD_DIM; ++d) {
            dot += s_q[d] * __half2float(k_row[d]);
        }
        dot *= scale;
        if (mask_row != nullptr)
            dot += mask_row[j];

        float new_max = fmaxf(local_max, dot);
        float correction = expf(local_max - new_max);
        float weight = expf(dot - new_max);
        local_sum = local_sum * correction + weight;

#pragma unroll
        for (int d = 0; d < HEAD_DIM; ++d) {
            local_acc[d] = local_acc[d] * correction + weight * __half2float(v_row[d]);
        }
        local_max = new_max;
    }

    float warp_max = warp_reduce_max(local_max);
    float rescale = expf(local_max - warp_max);
    float warp_sum = warp_reduce_sum(local_sum * rescale);
    float warp_acc[HEAD_DIM];
#pragma unroll
    for (int d = 0; d < HEAD_DIM; ++d)
        warp_acc[d] = local_acc[d] * rescale;
#pragma unroll
    for (int d = 0; d < HEAD_DIM; ++d)
        warp_acc[d] = warp_reduce_sum(warp_acc[d]);

    __shared__ float s_warp_max[NUM_WARPS];
    __shared__ float s_warp_sum[NUM_WARPS];
    __shared__ float s_warp_acc[NUM_WARPS * HEAD_DIM];

    if (lane == 0) {
        s_warp_max[warp_id] = warp_max;
        s_warp_sum[warp_id] = warp_sum;
    }
    for (int d = lane; d < HEAD_DIM; d += 32) {
        s_warp_acc[warp_id * HEAD_DIM + d] = warp_acc[d];
    }
    __syncthreads();

    cross_warp_merge_and_write<HEAD_DIM, NUM_WARPS>(s_warp_max, s_warp_sum, s_warp_acc, O, h, lane);
}

// ---- Q8_0 paged decode ----
template <int HEAD_DIM, int NUM_WARPS>
__global__ void paged_attn_q8_0_decode_kernel(const float* __restrict__ Q,
                                              void* const* __restrict__ k_page_ptrs,
                                              void* const* __restrict__ v_page_ptrs,
                                              const int32_t* __restrict__ page_ids,
                                              float* __restrict__ O, int kv_len, int num_heads,
                                              int num_kv_heads, int page_size, size_t q_row_size,
                                              const float* __restrict__ mask_row, int kv_start,
                                              int q_row_elems = 0,
                                              const int32_t* const* page_ids_by_row = nullptr,
                                              const int* d_kv_len = nullptr,
                                              const int* d_kv_start = nullptr,
                                              const float* sinks = nullptr, int ring_pages = 0) {
    // Row-aware indexing: q_row_elems > 0 marks a batched decode launch where
    // Q/O hold `rows` consecutive [num_heads * head_dim] rows, so blockIdx.x
    // maps to (row, head) and the per-row scalars are read from device arrays
    // (page table / kv_len / kv_start may differ per sequence). With the
    // default 0 the kernel behaves exactly as the single-sequence form.
    const int row = (q_row_elems > 0) ? (blockIdx.x / num_heads) : 0;
    int h = (q_row_elems > 0) ? (blockIdx.x - row * num_heads) : blockIdx.x;
    if (h >= num_heads)
        return;
    if (q_row_elems > 0) {
        Q += (size_t)row * q_row_elems;
        O += (size_t)row * q_row_elems;
    }
    if (page_ids_by_row != nullptr)
        page_ids = page_ids_by_row[row];
    if (d_kv_len != nullptr)
        kv_len = d_kv_len[row];
    if (d_kv_start != nullptr)
        kv_start = d_kv_start[row];

    int kv_groups = num_heads / num_kv_heads;
    int kv_h = h / kv_groups;

    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    int tid = threadIdx.x;
    int block_size = blockDim.x;

    constexpr int BLOCK_ELEMS = 32;
    constexpr int Q8_0_BLOCK_SIZE = 34;
    constexpr int NUM_BLOCKS_PER_HEAD = HEAD_DIM / BLOCK_ELEMS;

    const size_t head_byte_offset = (size_t)kv_h * NUM_BLOCKS_PER_HEAD * Q8_0_BLOCK_SIZE;

    __shared__ float s_q[HEAD_DIM];
    for (int d = tid; d < HEAD_DIM; d += block_size) {
        s_q[d] = Q[h * HEAD_DIM + d];
    }
    __syncthreads();

    const float scale = 1.0f / sqrtf(static_cast<float>(HEAD_DIM));

    // Attention sinks (flint-style): per-head sink logit joins the online
    // softmax as (m=sinks[h], l=1) initial state. nullptr = plain causal
    // decode (all other engines).
    float local_max = sinks ? sinks[h] : -1e30f;
    float local_sum = sinks ? 1.0f : 0.0f;
    float local_acc[HEAD_DIM];
#pragma unroll
    for (int d = 0; d < HEAD_DIM; ++d)
        local_acc[d] = 0.0f;

    for (int j = kv_start + tid; j < kv_len; j += block_size) {
        if (mask_row != nullptr && mask_row[j] < -1e20f)
            continue;

        const uint8_t* k_row =
            paged_kv_row(nullptr, page_ids, k_page_ptrs, page_size, q_row_size, j, ring_pages) +
            head_byte_offset;
        const uint8_t* v_row =
            paged_kv_row(nullptr, page_ids, v_page_ptrs, page_size, q_row_size, j, ring_pages) +
            head_byte_offset;

        float dot = 0.0f;
#pragma unroll
        for (int bi = 0; bi < NUM_BLOCKS_PER_HEAD; ++bi) {
            const uint8_t* block_ptr = k_row + bi * Q8_0_BLOCK_SIZE;
            uint16_t scale_bits;
            memcpy(&scale_bits, block_ptr, sizeof(uint16_t));
            float k_scale = __half2float(reinterpret_cast<const __half&>(scale_bits));
            const int8_t* qs = reinterpret_cast<const int8_t*>(block_ptr + sizeof(__half));

#pragma unroll
            for (int i = 0; i < BLOCK_ELEMS; ++i) {
                dot += s_q[bi * 32 + i] * (qs[i] * k_scale);
            }
        }
        dot *= scale;
        if (mask_row != nullptr)
            dot += mask_row[j];

        float new_max = fmaxf(local_max, dot);
        float correction = expf(local_max - new_max);
        float weight = expf(dot - new_max);
        local_sum = local_sum * correction + weight;

#pragma unroll
        for (int bi = 0; bi < NUM_BLOCKS_PER_HEAD; ++bi) {
            const uint8_t* block_ptr = v_row + bi * Q8_0_BLOCK_SIZE;
            uint16_t scale_bits;
            memcpy(&scale_bits, block_ptr, sizeof(uint16_t));
            float v_scale = __half2float(reinterpret_cast<const __half&>(scale_bits));
            const int8_t* qs = reinterpret_cast<const int8_t*>(block_ptr + sizeof(__half));

#pragma unroll
            for (int i = 0; i < BLOCK_ELEMS; ++i) {
                int idx = bi * 32 + i;
                local_acc[idx] = local_acc[idx] * correction + weight * (qs[i] * v_scale);
            }
        }
        local_max = new_max;
    }

    float warp_max = warp_reduce_max(local_max);
    float rescale = expf(local_max - warp_max);
    float warp_sum = warp_reduce_sum(local_sum * rescale);
    float warp_acc[HEAD_DIM];
#pragma unroll
    for (int d = 0; d < HEAD_DIM; ++d)
        warp_acc[d] = local_acc[d] * rescale;
#pragma unroll
    for (int d = 0; d < HEAD_DIM; ++d)
        warp_acc[d] = warp_reduce_sum(warp_acc[d]);

    __shared__ float s_warp_max[NUM_WARPS];
    __shared__ float s_warp_sum[NUM_WARPS];
    __shared__ float s_warp_acc[NUM_WARPS * HEAD_DIM];

    if (lane == 0) {
        s_warp_max[warp_id] = warp_max;
        s_warp_sum[warp_id] = warp_sum;
    }
    for (int d = lane; d < HEAD_DIM; d += 32) {
        s_warp_acc[warp_id * HEAD_DIM + d] = warp_acc[d];
    }
    __syncthreads();

    cross_warp_merge_and_write<HEAD_DIM, NUM_WARPS>(s_warp_max, s_warp_sum, s_warp_acc, O, h, lane);
}

// ---- Q4_K paged decode ----
// Page-table variant of the contiguous fused Q4_K decode kernel. Reads the
// standard GGUF block_q4_K layout (256 elements / 144 bytes, 4 groups of 64
// with per-group scale/min) directly from paged storage. Only HEAD_DIM==256 is
// supported: the 256-element Q4_K super-block aligns with per-kv-head
// boundaries exactly when HEAD_DIM is a multiple of 256, so the per-head byte
// offset is kv_h * 144 (NUM_BLOCKS_PER_HEAD == 1). This mirrors the contiguous
// fused_q4_k kernel's capability gate (see attention_backend.cpp).
template <int HEAD_DIM, int NUM_WARPS>
__global__ void paged_attn_q4_k_decode_kernel(const float* __restrict__ Q,
                                              void* const* __restrict__ k_page_ptrs,
                                              void* const* __restrict__ v_page_ptrs,
                                              const int32_t* __restrict__ page_ids,
                                              float* __restrict__ O, int kv_len, int num_heads,
                                              int num_kv_heads, int page_size, size_t q_row_size,
                                              const float* __restrict__ mask_row, int kv_start,
                                              int q_row_elems = 0,
                                              const int32_t* const* page_ids_by_row = nullptr,
                                              const int* d_kv_len = nullptr,
                                              const int* d_kv_start = nullptr, int ring_pages = 0) {
    const int row = (q_row_elems > 0) ? (blockIdx.x / num_heads) : 0;
    int h = (q_row_elems > 0) ? (blockIdx.x - row * num_heads) : blockIdx.x;
    if (h >= num_heads)
        return;
    if (q_row_elems > 0) {
        Q += (size_t)row * q_row_elems;
        O += (size_t)row * q_row_elems;
    }
    if (page_ids_by_row != nullptr)
        page_ids = page_ids_by_row[row];
    if (d_kv_len != nullptr)
        kv_len = d_kv_len[row];
    if (d_kv_start != nullptr)
        kv_start = d_kv_start[row];

    int kv_groups = num_heads / num_kv_heads;
    int kv_h = h / kv_groups;

    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    int tid = threadIdx.x;
    int block_size = blockDim.x;

    constexpr int QK_K = 256;
    constexpr int Q4_K_BLOCK_SIZE = 144;
    constexpr int NUM_BLOCKS_PER_HEAD = (HEAD_DIM + QK_K - 1) / QK_K;

    const size_t head_byte_offset = (size_t)kv_h * NUM_BLOCKS_PER_HEAD * Q4_K_BLOCK_SIZE;

    __shared__ float s_q[HEAD_DIM];
    for (int d = tid; d < HEAD_DIM; d += block_size) {
        s_q[d] = Q[h * HEAD_DIM + d];
    }
    __syncthreads();

    const float scale = 1.0f / sqrtf(static_cast<float>(HEAD_DIM));

    float local_max = -1e30f;
    float local_sum = 0.0f;
    float local_acc[HEAD_DIM];
#pragma unroll
    for (int d = 0; d < HEAD_DIM; ++d)
        local_acc[d] = 0.0f;

    for (int j = kv_start + tid; j < kv_len; j += block_size) {
        if (mask_row != nullptr && mask_row[j] < -1e20f)
            continue;

        const uint8_t* k_row =
            paged_kv_row(nullptr, page_ids, k_page_ptrs, page_size, q_row_size, j, ring_pages) +
            head_byte_offset;
        const uint8_t* v_row =
            paged_kv_row(nullptr, page_ids, v_page_ptrs, page_size, q_row_size, j, ring_pages) +
            head_byte_offset;

        float dot = 0.0f;
        for (int bi = 0; bi < NUM_BLOCKS_PER_HEAD; ++bi) {
            const uint8_t* bp = k_row + bi * Q4_K_BLOCK_SIZE;
            uint16_t d_bits, dmin_bits;
            memcpy(&d_bits, bp, 2);
            memcpy(&dmin_bits, bp + 2, 2);
            float dscale = __half2float(reinterpret_cast<const __half&>(d_bits));
            float dmin = __half2float(reinterpret_cast<const __half&>(dmin_bits));
            const uint8_t* scales = bp + 4;
            const uint8_t* qs = bp + 16;
            int base = bi * QK_K;
            for (int j_in_block = 0; j_in_block < QK_K && base + j_in_block < HEAD_DIM;
                 ++j_in_block) {
                int group = j_in_block / 64;
                int l = j_in_block % 64;
                int is = group * 2;
                uint8_t sc, m_val;
                if (l < 32)
                    get_scale_min_k4(is, scales, &sc, &m_val);
                else
                    get_scale_min_k4(is + 1, scales, &sc, &m_val);
                float d1 = dscale * static_cast<float>(sc);
                float m1 = dmin * static_cast<float>(m_val);
                int qs_offset = group * 32;
                float kv_val;
                if (l < 32)
                    kv_val = d1 * static_cast<float>(qs[qs_offset + l] & 0xF) - m1;
                else
                    kv_val = d1 * static_cast<float>((qs[qs_offset + l - 32] >> 4) & 0xF) - m1;
                dot += s_q[base + j_in_block] * kv_val;
            }
        }
        dot *= scale;
        if (mask_row != nullptr)
            dot += mask_row[j];

        float new_max = fmaxf(local_max, dot);
        float correction = expf(local_max - new_max);
        float weight = expf(dot - new_max);
        local_sum = local_sum * correction + weight;

        for (int bi = 0; bi < NUM_BLOCKS_PER_HEAD; ++bi) {
            const uint8_t* bp = v_row + bi * Q4_K_BLOCK_SIZE;
            uint16_t d_bits, dmin_bits;
            memcpy(&d_bits, bp, 2);
            memcpy(&dmin_bits, bp + 2, 2);
            float dscale = __half2float(reinterpret_cast<const __half&>(d_bits));
            float dmin = __half2float(reinterpret_cast<const __half&>(dmin_bits));
            const uint8_t* scales = bp + 4;
            const uint8_t* qs = bp + 16;
            int base = bi * QK_K;
            for (int j_in_block = 0; j_in_block < QK_K && base + j_in_block < HEAD_DIM;
                 ++j_in_block) {
                int group = j_in_block / 64;
                int l = j_in_block % 64;
                int is = group * 2;
                uint8_t sc, m_val;
                if (l < 32)
                    get_scale_min_k4(is, scales, &sc, &m_val);
                else
                    get_scale_min_k4(is + 1, scales, &sc, &m_val);
                float d1 = dscale * static_cast<float>(sc);
                float m1 = dmin * static_cast<float>(m_val);
                int qs_offset = group * 32;
                float kv_val;
                if (l < 32)
                    kv_val = d1 * static_cast<float>(qs[qs_offset + l] & 0xF) - m1;
                else
                    kv_val = d1 * static_cast<float>((qs[qs_offset + l - 32] >> 4) & 0xF) - m1;
                local_acc[base + j_in_block] =
                    local_acc[base + j_in_block] * correction + weight * kv_val;
            }
        }
        local_max = new_max;
    }

    float warp_max = warp_reduce_max(local_max);
    float rescale = expf(local_max - warp_max);
    float warp_sum = warp_reduce_sum(local_sum * rescale);
    float warp_acc[HEAD_DIM];
#pragma unroll
    for (int d = 0; d < HEAD_DIM; ++d)
        warp_acc[d] = local_acc[d] * rescale;
#pragma unroll
    for (int d = 0; d < HEAD_DIM; ++d)
        warp_acc[d] = warp_reduce_sum(warp_acc[d]);

    __shared__ float s_warp_max[NUM_WARPS];
    __shared__ float s_warp_sum[NUM_WARPS];
    __shared__ float s_warp_acc[NUM_WARPS * HEAD_DIM];

    if (lane == 0) {
        s_warp_max[warp_id] = warp_max;
        s_warp_sum[warp_id] = warp_sum;
    }
    for (int d = lane; d < HEAD_DIM; d += 32) {
        s_warp_acc[warp_id * HEAD_DIM + d] = warp_acc[d];
    }
    __syncthreads();

    cross_warp_merge_and_write<HEAD_DIM, NUM_WARPS>(s_warp_max, s_warp_sum, s_warp_acc, O, h, lane);
}

// ---- FP32 paged decode ----
// Dedicated seq_len==1 kernel for FP32 paged KV. Before this existed, the
// selector routed FP32 paged decode to the tiled prefill kernel — decode-shaped
// work at the wrong operand layout, ~2x slower than the contiguous FP32 decode
// kernel at long context. Structurally identical to paged_attn_f16_decode_
// kernel, plus a shared-memory stage of the resolved per-page K/V base
// pointers: without it, every KV row pays two DEPENDENT global loads
// (page_ids -> page_ptrs) before its data can even be fetched, a serial
// latency chain that dominates when each thread walks thousands of rows.
template <int HEAD_DIM, int NUM_WARPS>
__global__ void paged_attn_fp32_decode_kernel(const float* __restrict__ Q,
                                              void* const* __restrict__ k_page_ptrs,
                                              void* const* __restrict__ v_page_ptrs,
                                              const int32_t* __restrict__ page_ids,
                                              float* __restrict__ O, int kv_len, int num_heads,
                                              int num_kv_heads, int page_size, size_t q_row_size,
                                              const float* __restrict__ mask_row, int kv_start,
                                              int q_row_elems = 0,
                                              const int32_t* const* page_ids_by_row = nullptr,
                                              const int* d_kv_len = nullptr,
                                              const int* d_kv_start = nullptr,
                                              int smem_npages = 0,
                                              const float* sinks = nullptr, int ring_pages = 0) {
    // Row-aware indexing: q_row_elems > 0 marks a batched decode launch where
    // Q/O hold `rows` consecutive [num_heads * head_dim] rows, so blockIdx.x
    // maps to (row, head) and the per-row scalars are read from device arrays
    // (page table / kv_len / kv_start may differ per sequence). With the
    // default 0 the kernel behaves exactly as the single-sequence form.
    const int row = (q_row_elems > 0) ? (blockIdx.x / num_heads) : 0;
    int h = (q_row_elems > 0) ? (blockIdx.x - row * num_heads) : blockIdx.x;
    if (h >= num_heads)
        return;
    if (q_row_elems > 0) {
        Q += (size_t)row * q_row_elems;
        O += (size_t)row * q_row_elems;
    }
    if (page_ids_by_row != nullptr)
        page_ids = page_ids_by_row[row];
    if (d_kv_len != nullptr)
        kv_len = d_kv_len[row];
    if (d_kv_start != nullptr)
        kv_start = d_kv_start[row];

    int kv_groups = num_heads / num_kv_heads;
    int kv_h = h / kv_groups;

    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    int tid = threadIdx.x;
    int block_size = blockDim.x;

    const size_t head_byte_offset = (size_t)kv_h * HEAD_DIM * sizeof(float);

    __shared__ float s_q[HEAD_DIM];
    for (int d = tid; d < HEAD_DIM; d += block_size) {
        s_q[d] = Q[h * HEAD_DIM + d];
    }

    // Stage the resolved page base pointers once per block: one coalesced pass
    // over the page table replaces a two-hop dependent global load chain per
    // KV row in the main loop. Tables larger than the 48KB default dynamic
    // shared budget skip the stage (kernel and launcher compute the same
    // predicate; smem is then passed as 0) and resolve rows per iteration.
    // smem_npages is the capacity the launcher allocated (0 = no staging); in
    // a batched launch it is sized from the longest row, because each block
    // resolves its own row's table and the row lengths may differ.
    const int npages = (kv_len + page_size - 1) / page_size;
    // SWA ring: the staged bases are indexed by ABSOLUTE page number, but the
    // ring page table only has `ring_pages` entries. The launcher already
    // disables staging for ring layers; guard here too so the two can never
    // disagree, and resolve rows per-iteration instead.
    const bool staged = smem_npages > 0 && ring_pages == 0 && npages <= smem_npages;
    uint8_t** s_kbase = nullptr;
    uint8_t** s_vbase = nullptr;
    if (staged) {
        extern __shared__ char s_pages_raw[];
        s_kbase = reinterpret_cast<uint8_t**>(s_pages_raw);
        s_vbase = s_kbase + smem_npages;
        for (int p = tid; p < npages; p += block_size) {
            const int pid = page_ids[p];
            s_kbase[p] = static_cast<uint8_t*>(k_page_ptrs[pid]);
            s_vbase[p] = static_cast<uint8_t*>(v_page_ptrs[pid]);
        }
    }
    __syncthreads();

    const float scale = 1.0f / sqrtf(static_cast<float>(HEAD_DIM));

    // Attention sinks (flint-style): the per-head sink logit joins the online
    // softmax as a pre-seeded running max with weight 1 (math identical to
    // flash_attn_gqa sinks). nullptr = plain causal decode (all other engines).
    float local_max = sinks ? sinks[h] : -1e30f;
    float local_sum = sinks ? 1.0f : 0.0f;
    float local_acc[HEAD_DIM];
#pragma unroll
    for (int d = 0; d < HEAD_DIM; ++d)
        local_acc[d] = 0.0f;

    for (int j = kv_start + tid; j < kv_len; j += block_size) {
        if (mask_row != nullptr && mask_row[j] < -1e20f)
            continue;

        const int abs_page_idx = j / page_size;
        const int offset = j - abs_page_idx * page_size;
        // SWA ring: only the page-table index wraps; `offset` stays relative
        // to the absolute page. This matches paged_kv_row() and the scatter
        // write side.
        int page_idx = abs_page_idx;
        if (ring_pages > 0) {
            page_idx %= ring_pages;
            if (page_idx < 0)
                page_idx += ring_pages;
        }
        const uint8_t* k_base =
            staged ? s_kbase[page_idx]
                   : reinterpret_cast<const uint8_t*>(k_page_ptrs[page_ids[page_idx]]);
        const uint8_t* v_base =
            staged ? s_vbase[page_idx]
                   : reinterpret_cast<const uint8_t*>(v_page_ptrs[page_ids[page_idx]]);
        const float* k_row =
            reinterpret_cast<const float*>(k_base + (size_t)offset * q_row_size + head_byte_offset);
        const float* v_row =
            reinterpret_cast<const float*>(v_base + (size_t)offset * q_row_size + head_byte_offset);

        float dot = 0.0f;
#pragma unroll
        for (int d = 0; d < HEAD_DIM; ++d) {
            dot += s_q[d] * k_row[d];
        }
        dot *= scale;
        if (mask_row != nullptr)
            dot += mask_row[j];

        float new_max = fmaxf(local_max, dot);
        float correction = expf(local_max - new_max);
        float weight = expf(dot - new_max);
        local_sum = local_sum * correction + weight;

#pragma unroll
        for (int d = 0; d < HEAD_DIM; ++d) {
            local_acc[d] = local_acc[d] * correction + weight * v_row[d];
        }
        local_max = new_max;
    }

    float warp_max = warp_reduce_max(local_max);
    float rescale = expf(local_max - warp_max);
    float warp_sum = warp_reduce_sum(local_sum * rescale);
    float warp_acc[HEAD_DIM];
#pragma unroll
    for (int d = 0; d < HEAD_DIM; ++d)
        warp_acc[d] = local_acc[d] * rescale;
#pragma unroll
    for (int d = 0; d < HEAD_DIM; ++d)
        warp_acc[d] = warp_reduce_sum(warp_acc[d]);

    __shared__ float s_warp_max[NUM_WARPS];
    __shared__ float s_warp_sum[NUM_WARPS];
    __shared__ float s_warp_acc[NUM_WARPS * HEAD_DIM];

    if (lane == 0) {
        s_warp_max[warp_id] = warp_max;
        s_warp_sum[warp_id] = warp_sum;
    }
    for (int d = lane; d < HEAD_DIM; d += 32) {
        s_warp_acc[warp_id * HEAD_DIM + d] = warp_acc[d];
    }
    __syncthreads();

    cross_warp_merge_and_write<HEAD_DIM, NUM_WARPS>(s_warp_max, s_warp_sum, s_warp_acc, O, h, lane);
}

// =========================================================================
// Launch functions for paged decode kernels
// =========================================================================

void launch_paged_flash_attention_gqa_decode_q4_0(const float* Q, void* const* k_page_ptrs,
                                                  void* const* v_page_ptrs, const int32_t* page_ids,
                                                  float* O, int kv_len, int num_heads,
                                                  int num_kv_heads, int head_dim, int page_size,
                                                  size_t q_row_size, const float* mask_row, int kv_start,
                                                  cudaStream_t stream, int ring_pages) {
    int blocks = num_heads;

#define LAUNCH(HD)                                                                                \
    paged_attn_q4_0_decode_kernel<HD, 4>                                                          \
        <<<blocks, 128, 0, stream>>>(Q, k_page_ptrs, v_page_ptrs, page_ids, O, kv_len, num_heads, \
                                     num_kv_heads, page_size, q_row_size, mask_row, kv_start, 0,   \
                                     nullptr, nullptr, nullptr, ring_pages)

    switch (head_dim) {
    case 64:
        LAUNCH(64);
        break;
    case 96:
        LAUNCH(96);
        break;
    case 128:
        LAUNCH(128);
        break;
    case 256:
        LAUNCH(256);
        break;
    case 512:
        LAUNCH(512);
        break;
    default:
        fprintf(stderr, "[ERROR] paged_attn_q4_0_decode: unsupported head_dim=%d\n", head_dim);
        break;
    }
#undef LAUNCH
}

void launch_paged_flash_attention_gqa_decode_f16(const float* Q, void* const* k_page_ptrs,
                                                 void* const* v_page_ptrs, const int32_t* page_ids,
                                                 float* O, int kv_len, int num_heads,
                                                 int num_kv_heads, int head_dim, int page_size,
                                                 size_t q_row_size, const float* mask_row, int kv_start,
                                                 cudaStream_t stream, int ring_pages) {
    int blocks = num_heads;

#define LAUNCH(HD)                                                                                \
    paged_attn_f16_decode_kernel<HD, 4>                                                           \
        <<<blocks, 128, 0, stream>>>(Q, k_page_ptrs, v_page_ptrs, page_ids, O, kv_len, num_heads, \
                                     num_kv_heads, page_size, q_row_size, mask_row, kv_start, 0,    \
                                     nullptr, nullptr, nullptr, ring_pages)

    switch (head_dim) {
    case 64:
        LAUNCH(64);
        break;
    case 96:
        LAUNCH(96);
        break;
    case 128:
        LAUNCH(128);
        break;
    case 256:
        LAUNCH(256);
        break;
    case 512:
        LAUNCH(512);
        break;
    default:
        fprintf(stderr, "[ERROR] paged_attn_f16_decode: unsupported head_dim=%d\n", head_dim);
        break;
    }
#undef LAUNCH
}

void launch_paged_flash_attention_gqa_decode_q8_0(const float* Q, void* const* k_page_ptrs,
                                                  void* const* v_page_ptrs, const int32_t* page_ids,
                                                  float* O, int kv_len, int num_heads,
                                                  int num_kv_heads, int head_dim, int page_size,
                                                  size_t q_row_size, const float* mask_row, int kv_start,
                                                  cudaStream_t stream, int ring_pages) {
    int blocks = num_heads;

#define LAUNCH(HD)                                                                                \
    paged_attn_q8_0_decode_kernel<HD, 4>                                                          \
        <<<blocks, 128, 0, stream>>>(Q, k_page_ptrs, v_page_ptrs, page_ids, O, kv_len, num_heads, \
                                     num_kv_heads, page_size, q_row_size, mask_row, kv_start, 0,   \
                                     nullptr, nullptr, nullptr, nullptr, ring_pages)

    switch (head_dim) {
    case 64:
        LAUNCH(64);
        break;
    case 96:
        LAUNCH(96);
        break;
    case 128:
        LAUNCH(128);
        break;
    case 256:
        LAUNCH(256);
        break;
    case 512:
        LAUNCH(512);
        break;
    default:
        fprintf(stderr, "[ERROR] paged_attn_q8_0_decode: unsupported head_dim=%d\n", head_dim);
        break;
    }
#undef LAUNCH
}

void launch_paged_flash_attention_gqa_decode_q4_k(const float* Q, void* const* k_page_ptrs,
                                                  void* const* v_page_ptrs, const int32_t* page_ids,
                                                  float* O, int kv_len, int num_heads,
                                                  int num_kv_heads, int head_dim, int page_size,
                                                  size_t q_row_size, const float* mask_row, int kv_start,
                                                  cudaStream_t stream, int ring_pages) {
    int blocks = num_heads;
    // Q4_K requires HEAD_DIM a multiple of 256 (one super-block per kv-head).
    if (head_dim != 256) {
        fprintf(stderr,
                "[ERROR] paged_attn_q4_k_decode: unsupported head_dim=%d (Q4_K requires "
                "head_dim a multiple of 256)\n",
                head_dim);
        return;
    }

#define LAUNCH_Q4_K_PAGED(HD)                                                                     \
    paged_attn_q4_k_decode_kernel<HD, 4>                                                           \
        <<<blocks, 128, 0, stream>>>(Q, k_page_ptrs, v_page_ptrs, page_ids, O, kv_len, num_heads, \
                                     num_kv_heads, page_size, q_row_size, mask_row, kv_start, 0,   \
                                     nullptr, nullptr, nullptr, ring_pages)

    switch (head_dim) {
    case 256:
        LAUNCH_Q4_K_PAGED(256);
        break;
    default:
        fprintf(stderr, "[ERROR] paged_attn_q4_k_decode: unsupported head_dim=%d\n", head_dim);
        break;
    }
#undef LAUNCH_Q4_K_PAGED
}

void launch_paged_flash_attention_gqa_decode_rows_q4_k(
    const float* Q, void* const* k_page_ptrs, void* const* v_page_ptrs,
    const int32_t* const* page_ids_by_row, float* O, int rows, const int* d_kv_len,
    const int* d_kv_start, int num_heads, int num_kv_heads, int head_dim, int page_size,
    size_t q_row_size, int max_kv_len, int ring_pages, cudaStream_t stream) {
    stream = ::forge::cuda::route(stream);  // CUDA Graph capture routing
    const int blocks = rows * num_heads;
    const int q_row_elems = num_heads * head_dim;
    (void)max_kv_len;
    if (head_dim != 256) {
        fprintf(stderr,
                "[ERROR] paged_attn_q4_k_decode_rows: unsupported head_dim=%d (Q4_K requires "
                "head_dim a multiple of 256)\n",
                head_dim);
        return;
    }

#define LAUNCH(HD)                                                                                 \
    paged_attn_q4_k_decode_kernel<HD, 4>                                                            \
        <<<blocks, 128, 0, stream>>>(Q, k_page_ptrs, v_page_ptrs, nullptr, O, 0, num_heads,         \
                                     num_kv_heads, page_size, q_row_size, nullptr, 0,               \
                                     q_row_elems, page_ids_by_row, d_kv_len, d_kv_start, ring_pages)

    switch (head_dim) {
    case 256:
        LAUNCH(256);
        break;
    default:
        fprintf(stderr, "[ERROR] paged_attn_q4_k_decode_rows: unsupported head_dim=%d\n", head_dim);
        break;
    }
#undef LAUNCH
}

void launch_paged_flash_attention_gqa_decode_fp32(const float* Q, void* const* k_page_ptrs,
                                                  void* const* v_page_ptrs, const int32_t* page_ids,
                                                  float* O, int kv_len, int num_heads,
                                                  int num_kv_heads, int head_dim, int page_size,
                                                  size_t q_row_size, const float* mask_row, int kv_start,
                                                  cudaStream_t stream, int ring_pages) {
    int blocks = num_heads;
    // Shared-memory stage of the resolved page bases inside the kernel. Must
    // match the kernel-side predicate: when the table would overflow the 48KB
    // default dynamic shared budget, pass 0 and the kernel resolves rows
    // per-iteration instead. SWA ring indexes the stage by absolute page, so it
    // must be disabled whenever ring_pages > 0 (the kernel guards this too).
    const int npages = (kv_len + page_size - 1) / page_size;
    const size_t smem = 2 * (size_t)npages * sizeof(void*);
    const int smem_npages = (ring_pages == 0 && smem <= 48 * 1024) ? npages : 0;
    const int smem_arg = (int)(2 * (size_t)smem_npages * sizeof(void*));

#define LAUNCH(HD)                                                                                    \
    paged_attn_fp32_decode_kernel<HD, 4>                                                              \
        <<<blocks, 128, smem_arg, stream>>>(Q, k_page_ptrs, v_page_ptrs, page_ids, O, kv_len,         \
                                            num_heads, num_kv_heads, page_size, q_row_size,           \
                                            mask_row, kv_start, 0, nullptr, nullptr, nullptr,         \
                                            smem_npages, nullptr, ring_pages)

    switch (head_dim) {
    case 64:
        LAUNCH(64);
        break;
    case 96:
        LAUNCH(96);
        break;
    case 128:
        LAUNCH(128);
        break;
    case 256:
        LAUNCH(256);
        break;
    case 512:
        LAUNCH(512);
        break;
    default:
        fprintf(stderr, "[ERROR] paged_attn_fp32_decode: unsupported head_dim=%d\n", head_dim);
        break;
    }
#undef LAUNCH
}

// =========================================================================
// Row-batched launchers: one launch for the whole decode batch.
// grid = rows * num_heads; the per-row page table / kv_len / kv_start are
// read from device arrays inside the kernel, so the launch shape and
// argument set are step-independent (capturable). max_kv_len sizes the FP32
// kernel's shared-memory page-base stage from the longest row.
// =========================================================================

#define FORGE_ROWS_LAUNCH(NAME, KERNEL, EXTRA_PARAMS)                                 \
    void NAME(const float* Q, void* const* k_page_ptrs, void* const* v_page_ptrs,                 \
              const int32_t* const* page_ids_by_row, float* O, int rows, const int* d_kv_len,     \
              const int* d_kv_start, int num_heads, int num_kv_heads, int head_dim,               \
              int page_size, size_t q_row_size, int max_kv_len, int ring_pages,                   \
              cudaStream_t stream) {                                                              \
        stream = ::forge::cuda::route(stream);  /* CUDA Graph capture routing */                  \
        const int blocks = rows * num_heads;                                                      \
        const int q_row_elems = num_heads * head_dim;                                             \
        (void)max_kv_len;                                                                         \
        switch (head_dim) {                                                                       \
        case 64: KERNEL<64, 4><<<blocks, 128, 0, stream>>>(EXTRA_PARAMS); break;                  \
        case 96: KERNEL<96, 4><<<blocks, 128, 0, stream>>>(EXTRA_PARAMS); break;                  \
        case 128: KERNEL<128, 4><<<blocks, 128, 0, stream>>>(EXTRA_PARAMS); break;                \
        case 256: KERNEL<256, 4><<<blocks, 128, 0, stream>>>(EXTRA_PARAMS); break;                \
        case 512: KERNEL<512, 4><<<blocks, 128, 0, stream>>>(EXTRA_PARAMS); break;                \
        default:                                                                                  \
            fprintf(stderr, "[ERROR] %s: unsupported head_dim=%d\n", #NAME, head_dim);            \
            break;                                                                                \
        }                                                                                         \
    }

#define FORGE_ROWS_ARGS                                                                           \
    Q, k_page_ptrs, v_page_ptrs, nullptr, O, 0, num_heads, num_kv_heads, page_size, q_row_size,   \
        nullptr, 0, q_row_elems, page_ids_by_row, d_kv_len, d_kv_start, ring_pages

// The Q8_0 kernel carries an extra `sinks` parameter before ring_pages.
#define FORGE_ROWS_ARGS_SINK                                                                      \
    Q, k_page_ptrs, v_page_ptrs, nullptr, O, 0, num_heads, num_kv_heads, page_size, q_row_size,   \
        nullptr, 0, q_row_elems, page_ids_by_row, d_kv_len, d_kv_start, nullptr, ring_pages

FORGE_ROWS_LAUNCH(launch_paged_flash_attention_gqa_decode_rows_q4_0, paged_attn_q4_0_decode_kernel,
                  FORGE_ROWS_ARGS)
FORGE_ROWS_LAUNCH(launch_paged_flash_attention_gqa_decode_rows_f16, paged_attn_f16_decode_kernel,
                  FORGE_ROWS_ARGS)
FORGE_ROWS_LAUNCH(launch_paged_flash_attention_gqa_decode_rows_q8_0, paged_attn_q8_0_decode_kernel,
                  FORGE_ROWS_ARGS_SINK)

#undef FORGE_ROWS_ARGS
#undef FORGE_ROWS_ARGS_SINK
#undef FORGE_ROWS_LAUNCH

void launch_paged_flash_attention_gqa_decode_rows_fp32_sinks(
    const float* Q, void* const* k_page_ptrs, void* const* v_page_ptrs,
    const int32_t* const* page_ids_by_row, float* O, int rows, const int* d_kv_len,
    const int* d_kv_start, int num_heads, int num_kv_heads, int head_dim, int page_size,
    size_t q_row_size, int max_kv_len, cudaStream_t stream, const float* sinks,
    int ring_pages) {
    stream = ::forge::cuda::route(stream);  // CUDA Graph capture routing
    const int blocks = rows * num_heads;
    const int q_row_elems = num_heads * head_dim;
    // Shared-memory stage of the resolved page bases, sized from the longest
    // row (each block stages its own row's table; the kernel re-checks its
    // row's npages against this capacity). Over the 48KB default budget the
    // stage is skipped and rows are resolved per-iteration.
    const int npages = (max_kv_len + page_size - 1) / page_size;
    const size_t smem = 2 * (size_t)npages * sizeof(void*);
    int smem_npages = (smem <= 48 * 1024) ? npages : 0;
    // SWA ring: the page table is fixed to ring_pages entries, so the npages
    // derived from the full logical length would overflow the stage; resolve
    // rows per-iteration instead (the kernel re-derives the slot from ring_pages).
    if (ring_pages > 0)
        smem_npages = 0;
    const int smem_arg = (int)(2 * (size_t)smem_npages * sizeof(void*));

#define LAUNCH(HD)                                                                                    \
    paged_attn_fp32_decode_kernel<HD, 4>                                                              \
        <<<blocks, 128, smem_arg, stream>>>(Q, k_page_ptrs, v_page_ptrs, nullptr, O, 0, num_heads,    \
                                            num_kv_heads, page_size, q_row_size, nullptr, 0,          \
                                            q_row_elems, page_ids_by_row, d_kv_len, d_kv_start,       \
                                            smem_npages, sinks, ring_pages)

    switch (head_dim) {
    case 64:
        LAUNCH(64);
        break;
    case 96:
        LAUNCH(96);
        break;
    case 128:
        LAUNCH(128);
        break;
    case 256:
        LAUNCH(256);
        break;
    case 512:
        LAUNCH(512);
        break;
    default:
        fprintf(stderr, "[ERROR] paged_attn_fp32_decode_rows: unsupported head_dim=%d\n", head_dim);
        break;
    }
#undef LAUNCH
}

// Row-batched Q8_0 decode with attention sinks (flint). Same shape as the
// plain rows launcher — the Q8_0 kernel has no shared-memory page stage, so
// max_kv_len is unused and rows resolve their pages per-iteration.
void launch_paged_flash_attention_gqa_decode_rows_q8_0_sinks(
    const float* Q, void* const* k_page_ptrs, void* const* v_page_ptrs,
    const int32_t* const* page_ids_by_row, float* O, int rows, const int* d_kv_len,
    const int* d_kv_start, int num_heads, int num_kv_heads, int head_dim, int page_size,
    size_t q_row_size, int max_kv_len, cudaStream_t stream, const float* sinks,
    int ring_pages) {
    stream = ::forge::cuda::route(stream);  // CUDA Graph capture routing
    const int blocks = rows * num_heads;
    const int q_row_elems = num_heads * head_dim;
    (void)max_kv_len;

#define LAUNCH(HD)                                                                                    \
    paged_attn_q8_0_decode_kernel<HD, 4>                                                              \
        <<<blocks, 128, 0, stream>>>(Q, k_page_ptrs, v_page_ptrs, nullptr, O, 0, num_heads,           \
                                     num_kv_heads, page_size, q_row_size, nullptr, 0, q_row_elems,    \
                                     page_ids_by_row, d_kv_len, d_kv_start, sinks, ring_pages)

    switch (head_dim) {
    case 64:
        LAUNCH(64);
        break;
    case 96:
        LAUNCH(96);
        break;
    case 128:
        LAUNCH(128);
        break;
    case 256:
        LAUNCH(256);
        break;
    case 512:
        LAUNCH(512);
        break;
    default:
        fprintf(stderr, "[ERROR] paged_attn_q8_0_decode_rows_sinks: unsupported head_dim=%d\n",
                head_dim);
        break;
    }
#undef LAUNCH
}

// =========================================================================
// FP8 Paged GQA Decode Kernel（E4M3 / E5M2）
// 与 paged f16 decode 同构，K/V 以 fp8（1 字节/元素）在线反量化。
// =========================================================================

template <typename Fp8Fmt, int HEAD_DIM, int NUM_WARPS>
__global__ void paged_attn_fp8_decode_kernel(const float* __restrict__ Q,
                                             void* const* __restrict__ k_page_ptrs,
                                             void* const* __restrict__ v_page_ptrs,
                                             const int32_t* __restrict__ page_ids,
                                             float* __restrict__ O, int kv_len, int num_heads,
                                             int num_kv_heads, int page_size, size_t q_row_size,
                                              const float* __restrict__ mask_row, int kv_start,
                                              int q_row_elems = 0,
                                              const int32_t* const* page_ids_by_row = nullptr,
                                              const int* d_kv_len = nullptr,
                                              const int* d_kv_start = nullptr, int ring_pages = 0) {
    // Row-aware indexing: q_row_elems > 0 marks a batched decode launch where
    // Q/O hold `rows` consecutive [num_heads * head_dim] rows, so blockIdx.x
    // maps to (row, head) and the per-row scalars are read from device arrays
    // (page table / kv_len / kv_start may differ per sequence). With the
    // default 0 the kernel behaves exactly as the single-sequence form.
    const int row = (q_row_elems > 0) ? (blockIdx.x / num_heads) : 0;
    int h = (q_row_elems > 0) ? (blockIdx.x - row * num_heads) : blockIdx.x;
    if (h >= num_heads)
        return;
    if (q_row_elems > 0) {
        Q += (size_t)row * q_row_elems;
        O += (size_t)row * q_row_elems;
    }
    if (page_ids_by_row != nullptr)
        page_ids = page_ids_by_row[row];
    if (d_kv_len != nullptr)
        kv_len = d_kv_len[row];
    if (d_kv_start != nullptr)
        kv_start = d_kv_start[row];

    int kv_groups = num_heads / num_kv_heads;
    int kv_h = h / kv_groups;

    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    int tid = threadIdx.x;
    int block_size = blockDim.x;

    const size_t head_byte_offset = (size_t)kv_h * HEAD_DIM;

    __shared__ float s_q[HEAD_DIM];
    for (int d = tid; d < HEAD_DIM; d += block_size) {
        s_q[d] = Q[h * HEAD_DIM + d];
    }
    __syncthreads();

    const float scale = 1.0f / sqrtf(static_cast<float>(HEAD_DIM));

    float local_max = -1e30f;
    float local_sum = 0.0f;
    float local_acc[HEAD_DIM];
#pragma unroll
    for (int d = 0; d < HEAD_DIM; ++d)
        local_acc[d] = 0.0f;

    for (int j = kv_start + tid; j < kv_len; j += block_size) {
        if (mask_row != nullptr && mask_row[j] < -1e20f)
            continue;

        const uint8_t* k_row =
            paged_kv_row(nullptr, page_ids, k_page_ptrs, page_size, q_row_size, j, ring_pages) +
            head_byte_offset;
        const uint8_t* v_row =
            paged_kv_row(nullptr, page_ids, v_page_ptrs, page_size, q_row_size, j, ring_pages) +
            head_byte_offset;

        float dot = 0.0f;
#pragma unroll
        for (int d = 0; d < HEAD_DIM; ++d) {
            dot += s_q[d] * fp8_load<Fp8Fmt>(k_row, d);
        }
        dot *= scale;
        if (mask_row != nullptr)
            dot += mask_row[j];

        float new_max = fmaxf(local_max, dot);
        float correction = expf(local_max - new_max);
        float weight = expf(dot - new_max);
        local_sum = local_sum * correction + weight;

#pragma unroll
        for (int d = 0; d < HEAD_DIM; ++d) {
            local_acc[d] = local_acc[d] * correction + weight * fp8_load<Fp8Fmt>(v_row, d);
        }
        local_max = new_max;
    }

    float warp_max = warp_reduce_max(local_max);
    float rescale = expf(local_max - warp_max);
    float warp_sum = warp_reduce_sum(local_sum * rescale);
    float warp_acc[HEAD_DIM];
#pragma unroll
    for (int d = 0; d < HEAD_DIM; ++d)
        warp_acc[d] = local_acc[d] * rescale;
#pragma unroll
    for (int d = 0; d < HEAD_DIM; ++d)
        warp_acc[d] = warp_reduce_sum(warp_acc[d]);

    __shared__ float s_warp_max[NUM_WARPS];
    __shared__ float s_warp_sum[NUM_WARPS];
    __shared__ float s_warp_acc[NUM_WARPS * HEAD_DIM];

    if (lane == 0) {
        s_warp_max[warp_id] = warp_max;
        s_warp_sum[warp_id] = warp_sum;
    }
    for (int d = lane; d < HEAD_DIM; d += 32) {
        s_warp_acc[warp_id * HEAD_DIM + d] = warp_acc[d];
    }
    __syncthreads();

    cross_warp_merge_and_write<HEAD_DIM, NUM_WARPS>(s_warp_max, s_warp_sum, s_warp_acc, O, h, lane);
}

#define LAUNCH_PAGED_FP8(FMT, HD)                                                                 \
    paged_attn_fp8_decode_kernel<FMT, HD, 4>                                                      \
        <<<blocks, 128, 0, stream>>>(Q, k_page_ptrs, v_page_ptrs, page_ids, O, kv_len, num_heads, \
                                     num_kv_heads, page_size, q_row_size, mask_row, kv_start, 0,   \
                                     nullptr, nullptr, nullptr, ring_pages)

void launch_paged_flash_attention_gqa_decode_fp8_e4m3(const float* Q, void* const* k_page_ptrs,
                                                      void* const* v_page_ptrs,
                                                      const int32_t* page_ids, float* O, int kv_len,
                                                      int num_heads, int num_kv_heads, int head_dim,
                                                      int page_size, size_t q_row_size,
                                                      const float* mask_row, int kv_start,
                                                      cudaStream_t stream, int ring_pages) {
    int blocks = num_heads;
    switch (head_dim) {
    case 64:
        LAUNCH_PAGED_FP8(Fp8E4M3, 64);
        break;
    case 96:
        LAUNCH_PAGED_FP8(Fp8E4M3, 96);
        break;
    case 128:
        LAUNCH_PAGED_FP8(Fp8E4M3, 128);
        break;
    case 256:
        LAUNCH_PAGED_FP8(Fp8E4M3, 256);
        break;
    case 512:
        LAUNCH_PAGED_FP8(Fp8E4M3, 512);
        break;
    default:
        fprintf(stderr, "[ERROR] paged_attn_fp8_e4m3_decode: unsupported head_dim=%d\n", head_dim);
        break;
    }
}

void launch_paged_flash_attention_gqa_decode_fp8_e5m2(const float* Q, void* const* k_page_ptrs,
                                                      void* const* v_page_ptrs,
                                                      const int32_t* page_ids, float* O, int kv_len,
                                                      int num_heads, int num_kv_heads, int head_dim,
                                                      int page_size, size_t q_row_size,
                                                      const float* mask_row, int kv_start,
                                                      cudaStream_t stream, int ring_pages) {
    int blocks = num_heads;
    switch (head_dim) {
    case 64:
        LAUNCH_PAGED_FP8(Fp8E5M2, 64);
        break;
    case 96:
        LAUNCH_PAGED_FP8(Fp8E5M2, 96);
        break;
    case 128:
        LAUNCH_PAGED_FP8(Fp8E5M2, 128);
        break;
    case 256:
        LAUNCH_PAGED_FP8(Fp8E5M2, 256);
        break;
    case 512:
        LAUNCH_PAGED_FP8(Fp8E5M2, 512);
        break;
    default:
        fprintf(stderr, "[ERROR] paged_attn_fp8_e5m2_decode: unsupported head_dim=%d\n", head_dim);
        break;
    }
#undef LAUNCH_PAGED_FP8
}

void launch_paged_flash_attention_gqa_decode_rows_fp8_e4m3(
    const float* Q, void* const* k_page_ptrs, void* const* v_page_ptrs,
    const int32_t* const* page_ids_by_row, float* O, int rows, const int* d_kv_len,
    const int* d_kv_start, int num_heads, int num_kv_heads, int head_dim, int page_size,
    size_t q_row_size, int max_kv_len, int ring_pages, cudaStream_t stream) {
    stream = ::forge::cuda::route(stream);  // CUDA Graph capture routing
    const int blocks = rows * num_heads;
    const int q_row_elems = num_heads * head_dim;
    (void)max_kv_len;
#define LAUNCH(HD)                                                                                \
    paged_attn_fp8_decode_kernel<Fp8E4M3, HD, 4>                                                  \
        <<<blocks, 128, 0, stream>>>(Q, k_page_ptrs, v_page_ptrs, nullptr, O, 0, num_heads,       \
                                     num_kv_heads, page_size, q_row_size, nullptr, 0,             \
                                     q_row_elems, page_ids_by_row, d_kv_len, d_kv_start, ring_pages)
    switch (head_dim) {
    case 64: LAUNCH(64); break;
    case 96: LAUNCH(96); break;
    case 128: LAUNCH(128); break;
    case 256: LAUNCH(256); break;
    case 512: LAUNCH(512); break;
    default:
        fprintf(stderr, "[ERROR] paged_attn_fp8_e4m3_decode_rows: unsupported head_dim=%d\n",
                head_dim);
        break;
    }
#undef LAUNCH
}

void launch_paged_flash_attention_gqa_decode_rows_fp8_e5m2(
    const float* Q, void* const* k_page_ptrs, void* const* v_page_ptrs,
    const int32_t* const* page_ids_by_row, float* O, int rows, const int* d_kv_len,
    const int* d_kv_start, int num_heads, int num_kv_heads, int head_dim, int page_size,
    size_t q_row_size, int max_kv_len, int ring_pages, cudaStream_t stream) {
    stream = ::forge::cuda::route(stream);  // CUDA Graph capture routing
    const int blocks = rows * num_heads;
    const int q_row_elems = num_heads * head_dim;
    (void)max_kv_len;
#define LAUNCH(HD)                                                                                \
    paged_attn_fp8_decode_kernel<Fp8E5M2, HD, 4>                                                  \
        <<<blocks, 128, 0, stream>>>(Q, k_page_ptrs, v_page_ptrs, nullptr, O, 0, num_heads,       \
                                     num_kv_heads, page_size, q_row_size, nullptr, 0,             \
                                     q_row_elems, page_ids_by_row, d_kv_len, d_kv_start, ring_pages)
    switch (head_dim) {
    case 64: LAUNCH(64); break;
    case 96: LAUNCH(96); break;
    case 128: LAUNCH(128); break;
    case 256: LAUNCH(256); break;
    case 512: LAUNCH(512); break;
    default:
        fprintf(stderr, "[ERROR] paged_attn_fp8_e5m2_decode_rows: unsupported head_dim=%d\n",
                head_dim);
        break;
    }
#undef LAUNCH
}

// Plain 15-arg fp32 rows variant (no sinks) — kept for gemma4_attention's
// paged batch decode path; forwards to the sinks variant with nullptr.
void launch_paged_flash_attention_gqa_decode_rows_fp32(
    const float* Q, void* const* k_page_ptrs, void* const* v_page_ptrs,
    const int32_t* const* page_ids_by_row, float* O, int rows, const int* d_kv_len,
    const int* d_kv_start, int num_heads, int num_kv_heads, int head_dim, int page_size,
    size_t q_row_size, int max_kv_len, int ring_pages, cudaStream_t stream) {
    launch_paged_flash_attention_gqa_decode_rows_fp32_sinks(
        Q, k_page_ptrs, v_page_ptrs, page_ids_by_row, O, rows, d_kv_len, d_kv_start, num_heads,
        num_kv_heads, head_dim, page_size, q_row_size, max_kv_len, stream, nullptr, ring_pages);
}

}  // namespace cuda
}  // namespace forge
