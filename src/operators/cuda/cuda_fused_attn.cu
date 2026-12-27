// =========================================================================
// cuda_fused_attn.cu — Fused Flash Attention Kernel for Quantized KV Cache
//
// 设计目标：在 decode 阶段直接读取 Q4_0/F16/Q8_0 量化的 KV cache，
// 在 kernel 内部按需反量化，避免 dequantize_layer() 把整个 KV cache
// 复制成 FP32（节省 FP32 带宽开销）。
//
// 参考：llama.cpp 的 fattn-vec.cuh 模板化 <D, ncols, type_K, type_V>
// =========================================================================

#include <cstdio>

#include "cuda_attn_common.cuh"
#include "cuda_common.h"
#include "forge/cuda_kernels.h"
#include "forge/fp8_utils.h"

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

// Warp reduction helpers are now in cuda_attn_common.cuh

// =========================================================================
// Q4_0 融合 GQA Decode Kernel（HEAD_DIM <= 128）
// 沿用 flash_attn_gqa_decode_kernel 结构：
//   - 每个 block 处理一个 query head
//   - 每个线程处理若干 KV 位置，使用 local_acc[HEAD_DIM] 寄存器数组
//   - 在线 softmax（per-thread），warp/block 归约
// 区别：K/V 直接读取 Q4_0 块，按需反量化
// =========================================================================

template <int HEAD_DIM, int NUM_WARPS>
__global__ void fused_attn_q4_0_decode_kernel(
    const float* __restrict__ Q, const uint8_t* __restrict__ q_K, const uint8_t* __restrict__ q_V,
    float* __restrict__ O, int kv_len, int num_heads, int num_kv_heads, size_t q_row_size,
    const float* __restrict__ mask_row, const int64_t* __restrict__ dev_kvlen = nullptr) {
    int h = blockIdx.x;
    if (h >= num_heads)
        return;

    // CUDA Graph capture: when dev_kvlen is set the true KV length is loaded from
    // the device-side dynamic param buffer instead of the baked launch arg, so a
    // replaying graph tracks KV growth per decode step.
    if (dev_kvlen)
        kv_len = static_cast<int>(*dev_kvlen);

    int kv_groups = num_heads / num_kv_heads;
    int kv_h = h / kv_groups;

    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    int tid = threadIdx.x;
    int block_size = blockDim.x;

    constexpr int BLOCK_ELEMS = 32;
    constexpr int Q4_0_BLOCK_SIZE = 18;
    constexpr int NUM_BLOCKS_PER_HEAD = HEAD_DIM / BLOCK_ELEMS;

    // 当前 kv_h 在 KV 行中的字节偏移（每个 head 占 NUM_BLOCKS_PER_HEAD 个块）
    const size_t head_byte_offset = (size_t)kv_h * NUM_BLOCKS_PER_HEAD * Q4_0_BLOCK_SIZE;

    // 将 Q 加载到共享内存（每个 head 一份）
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

    // 主循环：每个线程处理 stride=block_size 的若干 KV 位置
    for (int j = tid; j < kv_len; j += block_size) {
        if (mask_row != nullptr && mask_row[j] < -1e20f)
            continue;

        const uint8_t* k_row = q_K + (size_t)j * q_row_size + head_byte_offset;
        const uint8_t* v_row = q_V + (size_t)j * q_row_size + head_byte_offset;

        // ---- 计算 Q·K 点积（K 在线反量化）----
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

        // ---- 在线 softmax 更新 ----
        float new_max = fmaxf(local_max, dot);
        float correction = expf(local_max - new_max);
        float weight = expf(dot - new_max);
        local_sum = local_sum * correction + weight;

        // ---- 累加加权 V（V 在线反量化）----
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

    // ---- Warp 内归约 max ----
    float warp_max = warp_reduce_max(local_max);

    // 用 warp_max 对本线程的 sum/acc 做 rescale
    float rescale = expf(local_max - warp_max);
    float warp_sum = warp_reduce_sum(local_sum * rescale);
    float warp_acc[HEAD_DIM];
#pragma unroll
    for (int d = 0; d < HEAD_DIM; ++d)
        warp_acc[d] = local_acc[d] * rescale;
#pragma unroll
    for (int d = 0; d < HEAD_DIM; ++d)
        warp_acc[d] = warp_reduce_sum(warp_acc[d]);

    // ---- 跨 Warp 归约（共享内存）----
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
// Q4_0 融合 GQA Decode Kernel（HEAD_DIM = 256, 512）
// 单遍在线 softmax 方案：
//   - 每个线程持有 local_acc[HEAD_DIM]，一次遍历完成 QK+softmax+V 累加
//   - warp 内归约 + 跨 warp 归约
//   - 无 QK 重算，无 atomicAdd
// =========================================================================

template <int HEAD_DIM, int NUM_WARPS>
__global__ void fused_attn_q4_0_decode_large_online_kernel(
    const float* __restrict__ Q, const uint8_t* __restrict__ q_K, const uint8_t* __restrict__ q_V,
    float* __restrict__ O, int kv_len, int num_heads, int num_kv_heads, size_t q_row_size,
    const float* __restrict__ mask_row, const int64_t* __restrict__ dev_kvlen = nullptr) {
    int h = blockIdx.x;
    if (h >= num_heads)
        return;

    // See fused_attn_q4_0_decode_kernel: graph replay reads kv_len per step.
    if (dev_kvlen)
        kv_len = static_cast<int>(*dev_kvlen);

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

    // 单遍：在线 softmax + 累加加权 V
    for (int j = tid; j < kv_len; j += block_size) {
        if (mask_row != nullptr && mask_row[j] < -1e20f)
            continue;

        const uint8_t* k_row = q_K + (size_t)j * q_row_size + head_byte_offset;
        const uint8_t* v_row = q_V + (size_t)j * q_row_size + head_byte_offset;

        // ---- Q·K 点积（K 在线反量化）----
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

        // ---- 在线 softmax 更新 ----
        float new_max = fmaxf(local_max, dot);
        float correction = expf(local_max - new_max);
        float weight = expf(dot - new_max);
        local_sum = local_sum * correction + weight;

        // ---- 累加加权 V（V 在线反量化）----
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

    // ---- Warp 内归约 max ----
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

    // ---- 跨 Warp 归约（共享内存）----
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
// Launch function: Q4_0 融合 GQA Decode
// =========================================================================

void launch_fused_flash_attention_gqa_decode_q4_0(const float* Q, const void* q_K, const void* q_V,
                                                  float* O, int kv_len, int num_heads,
                                                  int num_kv_heads, int head_dim, size_t q_row_size,
                                                  const float* mask_row, cudaStream_t stream) {
    // Delegate to the _dyn variant with a null device-kv-len (host kv_len is used).
    launch_fused_flash_attention_gqa_decode_q4_0_dyn(Q, q_K, q_V, O, kv_len, num_heads,
                                                     num_kv_heads, head_dim, q_row_size, mask_row,
                                                     stream, nullptr);
}

void launch_fused_flash_attention_gqa_decode_q4_0_dyn(const float* Q, const void* q_K,
                                                      const void* q_V, float* O, int kv_len,
                                                      int num_heads, int num_kv_heads, int head_dim,
                                                      size_t q_row_size, const float* mask_row,
                                                      cudaStream_t stream,
                                                      const int64_t* dev_kvlen) {
    int blocks = num_heads;

#define LAUNCH_FUSED_Q4_0_DECODE(HD, NW)                                                  \
    fused_attn_q4_0_decode_kernel<HD, NW><<<blocks, 128, 0, stream>>>(                    \
        Q, static_cast<const uint8_t*>(q_K), static_cast<const uint8_t*>(q_V), O, kv_len, \
        num_heads, num_kv_heads, q_row_size, mask_row, dev_kvlen)

#define LAUNCH_FUSED_Q4_0_DECODE_LARGE(HD)                                                \
    fused_attn_q4_0_decode_large_online_kernel<HD, 4><<<blocks, 128, 0, stream>>>(        \
        Q, static_cast<const uint8_t*>(q_K), static_cast<const uint8_t*>(q_V), O, kv_len, \
        num_heads, num_kv_heads, q_row_size, mask_row, dev_kvlen)

    switch (head_dim) {
    case 64:
        LAUNCH_FUSED_Q4_0_DECODE(64, 4);
        break;
    case 96:
        LAUNCH_FUSED_Q4_0_DECODE(96, 4);
        break;
    case 128:
        LAUNCH_FUSED_Q4_0_DECODE(128, 4);
        break;
    case 256:
        LAUNCH_FUSED_Q4_0_DECODE_LARGE(256);
        break;
    case 512:
        LAUNCH_FUSED_Q4_0_DECODE_LARGE(512);
        break;
    default:
        fprintf(stderr, "[ERROR] fused_attn_q4_0_decode: unsupported head_dim=%d\n", head_dim);
        break;
    }
#undef LAUNCH_FUSED_Q4_0_DECODE
#undef LAUNCH_FUSED_Q4_0_DECODE_LARGE
}

// =========================================================================
// F16 融合 GQA Decode Kernel（HEAD_DIM 64/96/128/256/512）
// K/V 以 half 格式存储（每元素 2 字节），无块结构
// - 每个 block 负责一个 query head，NUM_WARPS 个 warp 按 kv 位置切分
// - head_dim 均分到 32 个 lane（每 lane DPL 维），避免每线程 HEAD_DIM 个累加器
//   寄存器造成的溢出；K/V 行按 lane 连续向量化加载
// - 每个 warp 内做在线 softmax，warp 间按 LSE 合并
// =========================================================================

template <int DPL>
__device__ __forceinline__ void load_f16_vec(const __half* __restrict__ p, float* __restrict__ out) {
    if constexpr (DPL % 8 == 0) {
#pragma unroll
        for (int c = 0; c < DPL; c += 8) {
            uint4 raw;
            memcpy(&raw, p + c, sizeof(uint4));
            const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                float2 f = __half22float2(h2[t]);
                out[c + 2 * t] = f.x;
                out[c + 2 * t + 1] = f.y;
            }
        }
    } else if constexpr (DPL == 4) {
        uint2 raw;
        memcpy(&raw, p, sizeof(uint2));
        const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            float2 f = __half22float2(h2[t]);
            out[2 * t] = f.x;
            out[2 * t + 1] = f.y;
        }
    } else if constexpr (DPL == 2) {
        uint32_t raw;
        memcpy(&raw, p, sizeof(raw));
        const __half2 h2 = *reinterpret_cast<const __half2*>(&raw);
        float2 f = __half22float2(h2);
        out[0] = f.x;
        out[1] = f.y;
    } else {
#pragma unroll
        for (int i = 0; i < DPL; ++i)
            out[i] = __half2float(p[i]);
    }
}

template <int HEAD_DIM, int NUM_WARPS>
__global__ void fused_attn_f16_decode_kernel(const float* __restrict__ Q,
                                             const uint8_t* __restrict__ q_K,
                                             const uint8_t* __restrict__ q_V, float* __restrict__ O,
                                             int kv_len, int num_heads, int num_kv_heads,
                                             size_t q_row_size, const float* __restrict__ mask_row,
                                             const int64_t* __restrict__ dev_kvlen = nullptr) {
    static_assert(HEAD_DIM % 32 == 0, "F16 decode requires HEAD_DIM % 32 == 0");
    constexpr int DPL = HEAD_DIM / 32;

    int h = blockIdx.x;
    if (h >= num_heads)
        return;

    int kv_groups = num_heads / num_kv_heads;
    int kv_h = h / kv_groups;

    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;

    // CUDA Graph capture: when dev_kvlen is set the true KV length is loaded from
    // the device-side dynamic param buffer instead of the baked launch arg, so a
    // replaying graph tracks KV growth per decode step.
    if (dev_kvlen)
        kv_len = static_cast<int>(*dev_kvlen);

    // 当前 kv_h 在 KV 行中的字节偏移
    const size_t head_byte_offset = (size_t)kv_h * HEAD_DIM * sizeof(__half);

    // 该 lane 负责的连续 DPL 维
    float q_l[DPL];
#pragma unroll
    for (int i = 0; i < DPL; ++i)
        q_l[i] = Q[h * HEAD_DIM + lane * DPL + i];

    const float scale = 1.0f / sqrtf(static_cast<float>(HEAD_DIM));

    float local_max = -1e30f;
    float local_sum = 0.0f;
    float acc[DPL];
#pragma unroll
    for (int i = 0; i < DPL; ++i)
        acc[i] = 0.0f;

    // warp_id 层面切分 kv 位置；mask_row[j] 对 warp 内所有 lane 一致
    for (int j = warp_id; j < kv_len; j += NUM_WARPS) {
        if (mask_row != nullptr && mask_row[j] < -1e20f)
            continue;

        const __half* k_row =
            reinterpret_cast<const __half*>(q_K + (size_t)j * q_row_size + head_byte_offset) +
            lane * DPL;
        float k_l[DPL];
        load_f16_vec<DPL>(k_row, k_l);

        float dot_part = 0.0f;
#pragma unroll
        for (int i = 0; i < DPL; ++i)
            dot_part += q_l[i] * k_l[i];
        float dot = warp_reduce_sum(dot_part) * scale;
        if (mask_row != nullptr)
            dot += mask_row[j];

        float new_max = fmaxf(local_max, dot);
        float correction = expf(local_max - new_max);
        float weight = expf(dot - new_max);
        local_sum = local_sum * correction + weight;

        const __half* v_row =
            reinterpret_cast<const __half*>(q_V + (size_t)j * q_row_size + head_byte_offset) +
            lane * DPL;
        float v_l[DPL];
        load_f16_vec<DPL>(v_row, v_l);
#pragma unroll
        for (int i = 0; i < DPL; ++i)
            acc[i] = acc[i] * correction + weight * v_l[i];
        local_max = new_max;
    }

    // ---- 跨 Warp 归约（acc 已按 lane 分布，无需 warp 内归约）----
    __shared__ float s_warp_max[NUM_WARPS];
    __shared__ float s_warp_sum[NUM_WARPS];
    __shared__ float s_warp_acc[NUM_WARPS * HEAD_DIM];

    if (lane == 0) {
        s_warp_max[warp_id] = local_max;
        s_warp_sum[warp_id] = local_sum;
    }
#pragma unroll
    for (int i = 0; i < DPL; ++i)
        s_warp_acc[warp_id * HEAD_DIM + lane * DPL + i] = acc[i];
    __syncthreads();

    if (warp_id != 0)
        return;

    float global_max = s_warp_max[0];
#pragma unroll
    for (int w = 1; w < NUM_WARPS; ++w)
        global_max = fmaxf(global_max, s_warp_max[w]);

    float global_sum = 0.0f;
    float out_l[DPL];
#pragma unroll
    for (int i = 0; i < DPL; ++i)
        out_l[i] = 0.0f;
#pragma unroll
    for (int w = 0; w < NUM_WARPS; ++w) {
        float corr = expf(s_warp_max[w] - global_max);
        global_sum += s_warp_sum[w] * corr;
#pragma unroll
        for (int i = 0; i < DPL; ++i)
            out_l[i] += s_warp_acc[w * HEAD_DIM + lane * DPL + i] * corr;
    }

    float inv_sum = 1.0f / (global_sum + 1e-30f);
#pragma unroll
    for (int i = 0; i < DPL; ++i)
        O[h * HEAD_DIM + lane * DPL + i] = out_l[i] * inv_sum;
}

// =========================================================================
// Split-KV F16 decode (head_dim=128, long KV): one block per (head, split)
// removes the 28-blocks-on-20-SMs load imbalance of the single-block kernel
// (7 blocks/SM -> 20% idle vs 2-3 blocks/SM). Partials are merged by a tiny
// per-head combine kernel using the same log-sum-exp formula as the cross-warp
// merge. Measured kv=512: 28.5 us (8warp) -> 22.0 us (16warp) -> 19.1 us (16warp, 2 splits).
// =========================================================================

template <int HEAD_DIM, int NUM_WARPS>
__global__ void fused_attn_f16_decode_split_kernel(
    const float* __restrict__ Q, const uint8_t* __restrict__ q_K,
    const uint8_t* __restrict__ q_V, float* __restrict__ partial, int kv_len, int num_heads,
    int num_kv_heads, size_t q_row_size, const float* __restrict__ mask_row,
    const int64_t* __restrict__ dev_kvlen, int num_splits) {
    static_assert(HEAD_DIM % 32 == 0, "F16 decode requires HEAD_DIM % 32 == 0");
    constexpr int DPL = HEAD_DIM / 32;
    const int h = blockIdx.x / num_splits;
    const int split = blockIdx.x % num_splits;
    if (h >= num_heads)
        return;
    const int kv_groups = num_heads / num_kv_heads;
    const int kv_h = h / kv_groups;
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    if (warp_id >= NUM_WARPS)
        return;
    if (dev_kvlen)
        kv_len = static_cast<int>(*dev_kvlen);
    const size_t head_byte_offset = (size_t)kv_h * HEAD_DIM * sizeof(__half);
    float q_l[DPL];
#pragma unroll
    for (int i = 0; i < DPL; ++i)
        q_l[i] = Q[h * HEAD_DIM + lane * DPL + i];
    const float scale = 1.0f / sqrtf(static_cast<float>(HEAD_DIM));
    float local_max = -1e30f;
    float local_sum = 0.0f;
    float acc[DPL];
#pragma unroll
    for (int i = 0; i < DPL; ++i)
        acc[i] = 0.0f;

    const int start = (int)(((long long)split * kv_len) / num_splits);
    const int end = (int)(((long long)(split + 1) * kv_len) / num_splits);
    for (int j = start + warp_id; j < end; j += NUM_WARPS) {
        if (mask_row != nullptr && mask_row[j] < -1e20f)
            continue;
        const __half* k_row =
            reinterpret_cast<const __half*>(q_K + (size_t)j * q_row_size + head_byte_offset) +
            lane * DPL;
        float k_l[DPL];
        load_f16_vec<DPL>(k_row, k_l);
        float dot_part = 0.0f;
#pragma unroll
        for (int i = 0; i < DPL; ++i)
            dot_part += q_l[i] * k_l[i];
        float dot = warp_reduce_sum(dot_part) * scale;
        if (mask_row != nullptr)
            dot += mask_row[j];
        float new_max = fmaxf(local_max, dot);
        float correction = expf(local_max - new_max);
        float weight = expf(dot - new_max);
        local_sum = local_sum * correction + weight;
        const __half* v_row =
            reinterpret_cast<const __half*>(q_V + (size_t)j * q_row_size + head_byte_offset) +
            lane * DPL;
        float v_l[DPL];
        load_f16_vec<DPL>(v_row, v_l);
#pragma unroll
        for (int i = 0; i < DPL; ++i)
            acc[i] = acc[i] * correction + weight * v_l[i];
        local_max = new_max;
    }

    // Merge the block's NUM_WARPS partial softmax states in shared memory
    // (same log-sum-exp formula as the single-block kernel) and emit one
    // partial per (head, split) for the combine kernel.
    __shared__ float s_warp_max[NUM_WARPS];
    __shared__ float s_warp_sum[NUM_WARPS];
    __shared__ float s_warp_acc[NUM_WARPS * HEAD_DIM];
    if (lane == 0) {
        s_warp_max[warp_id] = local_max;
        s_warp_sum[warp_id] = local_sum;
    }
#pragma unroll
    for (int i = 0; i < DPL; ++i)
        s_warp_acc[warp_id * HEAD_DIM + lane * DPL + i] = acc[i];
    __syncthreads();
    if (warp_id != 0)
        return;
    float global_max = s_warp_max[0];
#pragma unroll
    for (int w = 1; w < NUM_WARPS; ++w)
        global_max = fmaxf(global_max, s_warp_max[w]);
    float global_sum = 0.0f;
    float out_l[DPL];
#pragma unroll
    for (int i = 0; i < DPL; ++i)
        out_l[i] = 0.0f;
#pragma unroll
    for (int w = 0; w < NUM_WARPS; ++w) {
        float corr = expf(s_warp_max[w] - global_max);
        global_sum += s_warp_sum[w] * corr;
#pragma unroll
        for (int i = 0; i < DPL; ++i)
            out_l[i] += s_warp_acc[w * HEAD_DIM + lane * DPL + i] * corr;
    }

    // Layout: [head][split][max, sum, unnormalized acc[HEAD_DIM]]
    float* base = partial + ((size_t)h * num_splits + split) * (HEAD_DIM + 2);
    if (lane == 0) {
        base[0] = global_max;
        base[1] = global_sum;
    }
#pragma unroll
    for (int i = 0; i < DPL; ++i)
        base[2 + lane * DPL + i] = out_l[i];
}

template <int HEAD_DIM>
__global__ void fused_attn_f16_decode_split_combine_kernel(
    const float* __restrict__ partial, float* __restrict__ O, int num_heads, int num_splits) {
    constexpr int DPL = HEAD_DIM / 32;
    const int h = blockIdx.x;
    if (h >= num_heads)
        return;
    const int lane = threadIdx.x & 31;
    const float* hbase = partial + (size_t)h * num_splits * (HEAD_DIM + 2);
    float global_max = -1e30f;
    for (int s = 0; s < num_splits; ++s)
        global_max = fmaxf(global_max, hbase[(size_t)s * (HEAD_DIM + 2)]);
    float global_sum = 0.0f;
    float out_l[DPL];
#pragma unroll
    for (int i = 0; i < DPL; ++i)
        out_l[i] = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float* base = hbase + (size_t)s * (HEAD_DIM + 2);
        float corr = expf(base[0] - global_max);
        global_sum += base[1] * corr;
#pragma unroll
        for (int i = 0; i < DPL; ++i)
            out_l[i] += base[2 + lane * DPL + i] * corr;
    }
    const float inv_sum = 1.0f / (global_sum + 1e-30f);
#pragma unroll
    for (int i = 0; i < DPL; ++i)
        O[h * HEAD_DIM + lane * DPL + i] = out_l[i] * inv_sum;
}

// Persistent split-KV scratch (per device). Allocated on first non-capturing
// use with a generous 2 MB slab; if a stream is capturing and the slab is
// missing or too small, callers fall back to the non-split kernel.
float* get_attn_split_scratch(size_t need_bytes, cudaStream_t stream) {
    static float* bufs[16] = {};
    static size_t caps[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16)
        return nullptr;
    if (caps[dev] >= need_bytes && bufs[dev] != nullptr)
        return bufs[dev];
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone)
        return nullptr;
    size_t alloc = need_bytes < (2u << 20) ? (2u << 20) : need_bytes;
    float* p = nullptr;
    if (cudaMalloc(&p, alloc) != cudaSuccess)
        return nullptr;
    bufs[dev] = p;
    caps[dev] = alloc;
    return p;
}

// =========================================================================
// Launch function: F16 融合 GQA Decode
// =========================================================================

void launch_fused_flash_attention_gqa_decode_f16(const float* Q, const void* q_K, const void* q_V,
                                                 float* O, int kv_len, int num_heads,
                                                 int num_kv_heads, int head_dim, size_t q_row_size,
                                                 const float* mask_row, cudaStream_t stream) {
    // Delegate to the _dyn variant with a null device-kv-len (host kv_len is used).
    launch_fused_flash_attention_gqa_decode_f16_dyn(Q, q_K, q_V, O, kv_len, num_heads, num_kv_heads,
                                                    head_dim, q_row_size, mask_row, stream,
                                                    nullptr);
}

void launch_fused_flash_attention_gqa_decode_f16_dyn(const float* Q, const void* q_K,
                                                     const void* q_V, float* O, int kv_len,
                                                     int num_heads, int num_kv_heads, int head_dim,
                                                     size_t q_row_size, const float* mask_row,
                                                     cudaStream_t stream,
                                                     const int64_t* dev_kvlen) {
    int blocks = num_heads;

#define LAUNCH_FUSED_F16_DECODE(HD, NW)                                                    \
    fused_attn_f16_decode_kernel<HD, NW><<<blocks, (NW) * 32, 0, stream>>>(                \
        Q, static_cast<const uint8_t*>(q_K), static_cast<const uint8_t*>(q_V), O, kv_len,  \
        num_heads, num_kv_heads, q_row_size, mask_row, dev_kvlen)

    switch (head_dim) {
    case 64:
        LAUNCH_FUSED_F16_DECODE(64, 8);
        break;
    case 96:
        LAUNCH_FUSED_F16_DECODE(96, 8);
        break;
    case 128: {
        // 16 warps halve each warp's token loop and expose twice the memory
        // concurrency: measured ~18% faster at kv_len=512 (28.5 -> 23.2 us)
        // with no change up to kv_len=20 except ~0.2 us. Graph decode
        // (dev_kvlen) cannot know kv_len on the host, so it always takes the
        // 16-warp variant.
        if (kv_len >= 256 || dev_kvlen != nullptr) {
            // More splits for long contexts: 28 heads * 5 splits = 140 blocks
            // fills 20 SMs in exactly 7 waves (vs 2.8 waves at 2 splits);
            // measured 21.75 -> 20.47 us at kv_len=512.
            const int NUM_SPLITS = (kv_len >= 384) ? 5 : 2;
            const size_t need = (size_t)num_heads * NUM_SPLITS * (128 + 2) * sizeof(float);
            float* partial = get_attn_split_scratch(need, stream);
            if (partial != nullptr && num_heads > 0 && num_kv_heads > 0) {
                fused_attn_f16_decode_split_kernel<128, 16>
                    <<<num_heads * NUM_SPLITS, 512, 0, stream>>>(
                        Q, static_cast<const uint8_t*>(q_K),
                        static_cast<const uint8_t*>(q_V), partial, kv_len, num_heads,
                        num_kv_heads, q_row_size, mask_row, dev_kvlen, NUM_SPLITS);
                fused_attn_f16_decode_split_combine_kernel<128>
                    <<<num_heads, 32, 0, stream>>>(partial, O, num_heads, NUM_SPLITS);
                break;
            }
        }
        if (kv_len >= 32 || dev_kvlen != nullptr)
            LAUNCH_FUSED_F16_DECODE(128, 16);
        else
            LAUNCH_FUSED_F16_DECODE(128, 8);
        break;
    }
    case 256:
        LAUNCH_FUSED_F16_DECODE(256, 4);
        break;
    case 512:
        LAUNCH_FUSED_F16_DECODE(512, 4);
        break;
    default:
        fprintf(stderr, "[ERROR] fused_attn_f16_decode: unsupported head_dim=%d\n", head_dim);
        break;
    }
#undef LAUNCH_FUSED_F16_DECODE
}

// =========================================================================
// Q8_0 融合 GQA Decode Kernel（HEAD_DIM <= 128）
// Block: fp16 d (2B) + int8 qs[32] (32B) = 34B per 32 elements
// =========================================================================

template <int HEAD_DIM, int NUM_WARPS>
__global__ void fused_attn_q8_0_decode_kernel(const float* __restrict__ Q,
                                              const uint8_t* __restrict__ q_K,
                                              const uint8_t* __restrict__ q_V,
                                              float* __restrict__ O, int kv_len, int num_heads,
                                              int num_kv_heads, size_t q_row_size,
                                              const float* __restrict__ mask_row) {
    int h = blockIdx.x;
    if (h >= num_heads)
        return;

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

    float local_max = -1e30f;
    float local_sum = 0.0f;
    float local_acc[HEAD_DIM];
#pragma unroll
    for (int d = 0; d < HEAD_DIM; ++d)
        local_acc[d] = 0.0f;

    for (int j = tid; j < kv_len; j += block_size) {
        if (mask_row != nullptr && mask_row[j] < -1e20f)
            continue;

        const uint8_t* k_row = q_K + (size_t)j * q_row_size + head_byte_offset;
        const uint8_t* v_row = q_V + (size_t)j * q_row_size + head_byte_offset;

        // Q·K 点积（Q8_0 在线反量化）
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

        // 在线 softmax
        float new_max = fmaxf(local_max, dot);
        float correction = expf(local_max - new_max);
        float weight = expf(dot - new_max);
        local_sum = local_sum * correction + weight;

        // 累加加权 V（Q8_0 在线反量化）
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

    // ---- Warp 内归约 max ----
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

    // ---- 跨 Warp 归约 ----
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
// Q8_0 融合 GQA Decode Kernel（HEAD_DIM = 256, 512）
// 单遍在线 softmax 方案
// =========================================================================

template <int HEAD_DIM, int NUM_WARPS>
__global__ void fused_attn_q8_0_decode_large_online_kernel(
    const float* __restrict__ Q, const uint8_t* __restrict__ q_K, const uint8_t* __restrict__ q_V,
    float* __restrict__ O, int kv_len, int num_heads, int num_kv_heads, size_t q_row_size,
    const float* __restrict__ mask_row) {
    int h = blockIdx.x;
    if (h >= num_heads)
        return;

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

    float local_max = -1e30f;
    float local_sum = 0.0f;
    float local_acc[HEAD_DIM];
#pragma unroll
    for (int d = 0; d < HEAD_DIM; ++d)
        local_acc[d] = 0.0f;

    // 单遍：在线 softmax + 累加加权 V
    for (int j = tid; j < kv_len; j += block_size) {
        if (mask_row != nullptr && mask_row[j] < -1e20f)
            continue;

        const uint8_t* k_row = q_K + (size_t)j * q_row_size + head_byte_offset;
        const uint8_t* v_row = q_V + (size_t)j * q_row_size + head_byte_offset;

        // Q·K 点积（Q8_0 在线反量化）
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

        // 在线 softmax
        float new_max = fmaxf(local_max, dot);
        float correction = expf(local_max - new_max);
        float weight = expf(dot - new_max);
        local_sum = local_sum * correction + weight;

        // 累加加权 V（Q8_0 在线反量化）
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

    // ---- Warp 内归约 max ----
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

    // ---- 跨 Warp 归约 ----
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
// Launch function: Q8_0 融合 GQA Decode
// =========================================================================

void launch_fused_flash_attention_gqa_decode_q8_0(const float* Q, const void* q_K, const void* q_V,
                                                  float* O, int kv_len, int num_heads,
                                                  int num_kv_heads, int head_dim, size_t q_row_size,
                                                  const float* mask_row, cudaStream_t stream) {
    int blocks = num_heads;

#define LAUNCH_FUSED_Q8_0_DECODE(HD, NW)                                                  \
    fused_attn_q8_0_decode_kernel<HD, NW><<<blocks, 128, 0, stream>>>(                    \
        Q, static_cast<const uint8_t*>(q_K), static_cast<const uint8_t*>(q_V), O, kv_len, \
        num_heads, num_kv_heads, q_row_size, mask_row)

#define LAUNCH_FUSED_Q8_0_DECODE_LARGE(HD)                                                \
    fused_attn_q8_0_decode_large_online_kernel<HD, 4><<<blocks, 128, 0, stream>>>(        \
        Q, static_cast<const uint8_t*>(q_K), static_cast<const uint8_t*>(q_V), O, kv_len, \
        num_heads, num_kv_heads, q_row_size, mask_row)

    switch (head_dim) {
    case 64:
        LAUNCH_FUSED_Q8_0_DECODE(64, 4);
        break;
    case 96:
        LAUNCH_FUSED_Q8_0_DECODE(96, 4);
        break;
    case 128:
        LAUNCH_FUSED_Q8_0_DECODE(128, 4);
        break;
    case 256:
        LAUNCH_FUSED_Q8_0_DECODE_LARGE(256);
        break;
    case 512:
        LAUNCH_FUSED_Q8_0_DECODE_LARGE(512);
        break;
    default:
        fprintf(stderr, "[ERROR] fused_attn_q8_0_decode: unsupported head_dim=%d\n", head_dim);
        break;
    }
#undef LAUNCH_FUSED_Q8_0_DECODE
#undef LAUNCH_FUSED_Q8_0_DECODE_LARGE
}

// =========================================================================
// Q4_K 融合 GQA Decode Kernel（PoC / 未接线到引擎路由）
// 单遍在线 softmax + 在线反量化 Q4_K KV 块。
// Q4_K block = 256 元素 / 144 字节: d[fp16] + dmin[fp16] + scales[12] + qs[128]。
// 每个 block 内 4 个 group（每 64 元素一组），group 内 32 元素共享一对 6-bit scale/min。
// 布局约定与 q4_0/q8_0 fused 一致：q_K 为 [kv_len][num_kv_heads*NB*144]，
// head_byte_offset = kv_h*NB*144（NB = ceil(head_dim/256)）。
// 仅当 head_dim 为 256 的倍数时与生产 contiguous KV store 对齐（head_dim=256 → 每 kv-head 1
// block）。
// =========================================================================

template <int HEAD_DIM, int NUM_WARPS>
__global__ void fused_attn_q4_k_decode_kernel(const float* __restrict__ Q,
                                              const uint8_t* __restrict__ q_K,
                                              const uint8_t* __restrict__ q_V,
                                              float* __restrict__ O, int kv_len, int num_heads,
                                              int num_kv_heads, size_t q_row_size,
                                              const float* __restrict__ mask_row) {
    int h = blockIdx.x;
    if (h >= num_heads)
        return;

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

    for (int j = tid; j < kv_len; j += block_size) {
        if (mask_row != nullptr && mask_row[j] < -1e20f)
            continue;

        const uint8_t* k_row = q_K + (size_t)j * q_row_size + head_byte_offset;
        const uint8_t* v_row = q_V + (size_t)j * q_row_size + head_byte_offset;

        // ---- Q·K 点积（K 在线反量化 Q4_K）----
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

        // ---- 累加加权 V（V 在线反量化 Q4_K）----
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

void launch_fused_flash_attention_gqa_decode_q4_k(const float* Q, const void* q_K, const void* q_V,
                                                  float* O, int kv_len, int num_heads,
                                                  int num_kv_heads, int head_dim, size_t q_row_size,
                                                  const float* mask_row, cudaStream_t stream) {
    int blocks = num_heads;

#define LAUNCH_FUSED_Q4_K_DECODE(HD)                                                      \
    fused_attn_q4_k_decode_kernel<HD, 4><<<blocks, 128, 0, stream>>>(                     \
        Q, static_cast<const uint8_t*>(q_K), static_cast<const uint8_t*>(q_V), O, kv_len, \
        num_heads, num_kv_heads, q_row_size, mask_row)

    switch (head_dim) {
    case 256:
        LAUNCH_FUSED_Q4_K_DECODE(256);
        break;
    default:
        fprintf(stderr,
                "[ERROR] fused_attn_q4_k_decode: unsupported head_dim=%d (Q4_K requires "
                "head_dim a multiple of 256)\n",
                head_dim);
        break;
    }
#undef LAUNCH_FUSED_Q4_K_DECODE
}

// =========================================================================
// FP8 融合 GQA Decode Kernel（E4M3 / E5M2）
// 每元素 1 字节、无 block/scale；kernel 内按 Fp8Fmt 在线反量化。
// 单遍在线 softmax（与 q8_0 large 版本同构），支持 HEAD_DIM 64..512。
// =========================================================================

template <typename Fp8Fmt, int HEAD_DIM, int NUM_WARPS>
__global__ void fused_attn_fp8_decode_kernel(const float* __restrict__ Q,
                                             const uint8_t* __restrict__ q_K,
                                             const uint8_t* __restrict__ q_V, float* __restrict__ O,
                                             int kv_len, int num_heads, int num_kv_heads,
                                             size_t q_row_size, const float* __restrict__ mask_row,
                                             const float* __restrict__ k_scales,
                                             const float* __restrict__ v_scales) {
    int h = blockIdx.x;
    if (h >= num_heads)
        return;

    int kv_groups = num_heads / num_kv_heads;
    int kv_h = h / kv_groups;

    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    int tid = threadIdx.x;
    int block_size = blockDim.x;

    // 1 byte/element, contiguous per kv head: offset = kv_h * HEAD_DIM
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

    for (int j = tid; j < kv_len; j += block_size) {
        if (mask_row != nullptr && mask_row[j] < -1e20f)
            continue;

        const uint8_t* k_row = q_K + (size_t)j * q_row_size + head_byte_offset;
        const uint8_t* v_row = q_V + (size_t)j * q_row_size + head_byte_offset;

        float k_scale = (k_scales != nullptr) ? k_scales[j * num_kv_heads + kv_h] : 1.0f;
        float v_scale = (v_scales != nullptr) ? v_scales[j * num_kv_heads + kv_h] : 1.0f;

        float dot = 0.0f;
#pragma unroll
        for (int d = 0; d < HEAD_DIM; ++d) {
            dot += s_q[d] * (fp8_load<Fp8Fmt>(k_row, d) * k_scale);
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
            local_acc[d] =
                local_acc[d] * correction + weight * (fp8_load<Fp8Fmt>(v_row, d) * v_scale);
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

#define LAUNCH_FUSED_FP8_DECODE(FMT, HD)                                                  \
    fused_attn_fp8_decode_kernel<FMT, HD, 4><<<blocks, 128, 0, stream>>>(                 \
        Q, static_cast<const uint8_t*>(q_K), static_cast<const uint8_t*>(q_V), O, kv_len, \
        num_heads, num_kv_heads, q_row_size, mask_row, k_scales, v_scales)

void launch_fused_flash_attention_gqa_decode_fp8_e4m3(const float* Q, const void* q_K,
                                                      const void* q_V, float* O, int kv_len,
                                                      int num_heads, int num_kv_heads, int head_dim,
                                                      size_t q_row_size, const float* mask_row,
                                                      const float* k_scales, const float* v_scales,
                                                      cudaStream_t stream) {
    int blocks = num_heads;
    switch (head_dim) {
    case 64:
        LAUNCH_FUSED_FP8_DECODE(Fp8E4M3, 64);
        break;
    case 96:
        LAUNCH_FUSED_FP8_DECODE(Fp8E4M3, 96);
        break;
    case 128:
        LAUNCH_FUSED_FP8_DECODE(Fp8E4M3, 128);
        break;
    case 256:
        LAUNCH_FUSED_FP8_DECODE(Fp8E4M3, 256);
        break;
    case 512:
        LAUNCH_FUSED_FP8_DECODE(Fp8E4M3, 512);
        break;
    default:
        fprintf(stderr, "[ERROR] fused_attn_fp8_e4m3_decode: unsupported head_dim=%d\n", head_dim);
        break;
    }
}

void launch_fused_flash_attention_gqa_decode_fp8_e5m2(const float* Q, const void* q_K,
                                                      const void* q_V, float* O, int kv_len,
                                                      int num_heads, int num_kv_heads, int head_dim,
                                                      size_t q_row_size, const float* mask_row,
                                                      const float* k_scales, const float* v_scales,
                                                      cudaStream_t stream) {
    int blocks = num_heads;
    switch (head_dim) {
    case 64:
        LAUNCH_FUSED_FP8_DECODE(Fp8E5M2, 64);
        break;
    case 96:
        LAUNCH_FUSED_FP8_DECODE(Fp8E5M2, 96);
        break;
    case 128:
        LAUNCH_FUSED_FP8_DECODE(Fp8E5M2, 128);
        break;
    case 256:
        LAUNCH_FUSED_FP8_DECODE(Fp8E5M2, 256);
        break;
    case 512:
        LAUNCH_FUSED_FP8_DECODE(Fp8E5M2, 512);
        break;
    default:
        fprintf(stderr, "[ERROR] fused_attn_fp8_e5m2_decode: unsupported head_dim=%d\n", head_dim);
        break;
    }
#undef LAUNCH_FUSED_FP8_DECODE
}

}  // namespace cuda
}  // namespace forge
