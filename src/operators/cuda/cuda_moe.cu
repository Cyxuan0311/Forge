#include <cfloat>
#include <cmath>

#include "cuda_common.h"
#include "cuda_gemv_common.cuh"  // block_q8_1_gemv, vec_dot_*_q8_1, GEMV_Q*_K macros
#include "cuda_gemv_tmpl.cuh"
#include "forge/cuda_stream_route.h"  // CUDA Graph capture stream routing

namespace forge {
namespace cuda {

// ============================================================================
// MoE Router Kernel — softmax over experts + top-K selection + renormalize
// ============================================================================
// Strategy:
//   Single-block kernel (n_expert ≤ 256 for Gemma4, typically 8).
//   Each thread handles one expert score. Warp-level reduction for max/exp/sum.
//   Top-K via sequential selection (small K, small n_expert).

__global__ void moe_router_kernel(
    const float* __restrict__ logits,    // [seq_len, n_expert]
    int* __restrict__ expert_indices,    // [seq_len, n_expert_used] (output)
    float* __restrict__ expert_weights,  // [seq_len, n_expert_used] (output)
    float* __restrict__ softmax_buf,     // [seq_len * n_expert] temporary
    int n_expert, int n_expert_used, int seq_len, float softmax_eps, float topk_eps) {
    // Process one token per block
    int s = blockIdx.x;
    int tid = threadIdx.x;
    int n = n_expert;

    const float* s_logits = logits + s * n_expert;
    float* s_buf = softmax_buf + s * n_expert;

    // Stage 1: softmax
    __shared__ float s_max_val;
    __shared__ float s_inv_sum;
    // Per-block scratch: normalized scores + duplicate-suppression flags.
    // Dynamic sizing keeps this valid for any n_expert (the launcher allocates
    // n_expert * (sizeof(float) + 1) bytes).
    extern __shared__ unsigned char smem_router[];
    float* s_scores = reinterpret_cast<float*>(smem_router);
    unsigned char* s_used = smem_router + (size_t)n_expert * sizeof(float);

    float my_val = (tid < n) ? s_logits[tid] : -FLT_MAX;

    // Max reduction via warp shuffle
    for (int offset = 16; offset > 0; offset >>= 1) {
        my_val = fmaxf(my_val, __shfl_down_sync(0xFFFFFFFF, my_val, offset));
    }
    if (tid == 0)
        s_max_val = my_val;
    __syncthreads();

    // Exp + sum
    float my_exp = 0.0f;
    if (tid < n) {
        float v = expf(s_logits[tid] - s_max_val);
        s_buf[tid] = v;
        my_exp = v;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        my_exp += __shfl_down_sync(0xFFFFFFFF, my_exp, offset);
    }
    if (tid == 0)
        s_inv_sum = 1.0f / (my_exp + softmax_eps);
    __syncthreads();

    if (tid < n) {
        s_buf[tid] *= s_inv_sum;
        s_scores[tid] = s_buf[tid];
        s_used[tid] = 0;
    }
    __syncthreads();

    // Stage 2: top-K selection (n_expert_used ≤ 8)
    int* s_indices = expert_indices + s * n_expert_used;
    float* s_weights = expert_weights + s * n_expert_used;
    __shared__ float s_warp_val[32];  // one entry per warp (blockDim ≤ 1024)
    __shared__ int s_warp_idx[32];
    __shared__ float s_inv_topk;

    // Each k is a block-wide max reduction: every thread scans its strided
    // expert subset, warps reduce, then warp 0 picks the winner. The previous
    // single-thread scan serialized ~2k dependent shared-memory loads per
    // layer (~100 us). Tie-break (strict '>', lowest index wins) and the k
    // order are unchanged, so indices/weights remain bit-identical.
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = (blockDim.x + 31) >> 5;
    float topk_sum = 0.0f;
    for (int k = 0; k < n_expert_used; ++k) {
        int best = -1;
        float bv = -1.0f;
        for (int e = tid; e < n; e += blockDim.x) {
            if (s_used[e])
                continue;
            const float v = s_scores[e];
            if (v > bv) {
                bv = v;
                best = e;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            const int oi = __shfl_down_sync(0xFFFFFFFFu, best, off);
            if (ov > bv || (ov == bv && oi >= 0 && (best < 0 || oi < best))) {
                bv = ov;
                best = oi;
            }
        }
        if (lane == 0) {
            s_warp_val[warp] = bv;
            s_warp_idx[warp] = best;
        }
        __syncthreads();
        if (tid == 0) {
            float fb = -1.0f;
            int fi = -1;
            for (int w = 0; w < nwarps; ++w) {
                const float v = s_warp_val[w];
                const int i = s_warp_idx[w];
                if (v > fb || (v == fb && i >= 0 && (fi < 0 || i < fi))) {
                    fb = v;
                    fi = i;
                }
            }
            if (fi < 0)
                fi = 0;  // unreachable: every score is finite
            s_indices[k] = fi;
            s_weights[k] = fb;
            s_used[fi] = 1;
            topk_sum += fb;
            s_inv_topk = 1.0f / (topk_sum + topk_eps);
        }
        __syncthreads();
    }

    // Stage 3: renormalize top-K weights
    if (tid < n_expert_used)
        s_weights[tid] *= s_inv_topk;
}

void launch_moe_router(const float* logits, int* expert_indices, float* expert_weights,
                       float* softmax_buf, int n_expert, int n_expert_used, int seq_len,
                       cudaStream_t stream, float softmax_eps, float topk_eps) {
    stream = ::forge::cuda::route(stream);  // CUDA Graph capture routing
    // Whole warps only: the top-K block reduction shuffles full masks, so a
    // partial last warp would shuffle lanes that never launched.
    const int threads = min(((max(n_expert, 32) + 31) / 32) * 32, 256);
    const size_t smem = (size_t)n_expert * (sizeof(float) + 1);
    moe_router_kernel<<<seq_len, threads, smem, stream>>>(logits, expert_indices, expert_weights,
                                                          softmax_buf, n_expert, n_expert_used,
                                                          seq_len, softmax_eps, topk_eps);
}

__global__ void moe_shared_gate_add_kernel(const float* __restrict__ x,
                                           const float* __restrict__ gate,
                                           const float* __restrict__ shared,
                                           float* __restrict__ acc, int hidden_dim, int seq_len) {
    const int s = blockIdx.x;
    if (s >= seq_len)
        return;

    const float* xr = x + (size_t)s * hidden_dim;
    double dot = 0.0;
    for (int i = 0; i < hidden_dim; ++i)
        dot += static_cast<double>(xr[i]) * static_cast<double>(gate[i]);
    const float scale = 1.0f / (1.0f + expf(-static_cast<float>(dot)));

    float* ar = acc + (size_t)s * hidden_dim;
    const float* sr = shared + (size_t)s * hidden_dim;
    for (int i = 0; i < hidden_dim; ++i)
        ar[i] += scale * sr[i];
}

void launch_moe_shared_gate_add(const float* x, const float* gate, const float* shared, float* acc,
                                int hidden_dim, int seq_len, cudaStream_t stream) {
    if (seq_len <= 0 || hidden_dim <= 0)
        return;
    stream = ::forge::cuda::route(stream);
    moe_shared_gate_add_kernel<<<seq_len, 1, 0, stream>>>(x, gate, shared, acc, hidden_dim,
                                                          seq_len);
}

// ============================================================================
// bailingmoe3 Router Kernel — sigmoid gate + biased group selection + renorm
// ============================================================================
// 逐位镜像 Bailingmoe3Engine::apply_moe_ffn 的 host 路由:
//   probs[e] = sigmoid(logits[e])                 (无偏专家权重)
//   sel[e]   = bias ? (bias_on_logits ? logits[e] + bias[e] : probs[e] + bias[e])
//                  : probs[e]
//   分组 mask: 组分 = 组内 sel 的 top1+top2, 保留 top n_group_used 组,
//              其余专家 sel = -FLT_MAX
//   top-k: sel 降序 (平局取小 index, 顺序扫描严格 > 即保持);
//   w[k]   = norm_w ? probs[idx[k]] / max(topk_sum, 6.103515625e-5) : probs[idx[k]],
//          再乘 w_scale (仅当 w_scale 不为 0/1)。
// 每 token 一个 block; n_expert <= 512 (bienenelfe1: 384)。消掉每层
// ensure_cpu(router_logits) 的同步 D2H 管线排空 (decode 每步 23 次)。
__global__ void moe_router_sigmoid_kernel(
    const float* __restrict__ logits,    // [seq_len, n_expert]
    const float* __restrict__ bias,      // [n_expert] 或 nullptr
    int* __restrict__ expert_indices,    // [seq_len, n_expert_used]
    float* __restrict__ expert_weights,  // [seq_len, n_expert_used]
    int n_expert, int n_expert_used, int n_group, int n_group_used, int norm_w, float w_scale,
    int bias_on_logits) {
    constexpr int MAX_EXPERTS = 512;
    __shared__ float s_probs[MAX_EXPERTS];
    __shared__ float s_sel[MAX_EXPERTS];
    __shared__ float s_group[MAX_EXPERTS];
    __shared__ char s_keep[MAX_EXPERTS];
    __shared__ char s_used[MAX_EXPERTS];

    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const int n = n_expert;
    const int n_per_group = (n_group > 1) ? n / n_group : 0;

    if (tid < n) {
        const float lg = logits[(size_t)s * n + tid];
        const float p = 1.0f / (1.0f + expf(-lg));
        s_probs[tid] = p;
        s_sel[tid] = bias ? (bias_on_logits ? lg + bias[tid] : p + bias[tid]) : p;
        s_used[tid] = 0;
    }
    __syncthreads();

    // 分组 mask (分支条件对整 block 一致, __syncthreads 合法)
    if (n_group > 1 && n_group_used > 0 && n_group_used < n_group) {
        if (tid < n_group) {
            float top1 = -FLT_MAX, top2 = -FLT_MAX;
            for (int j = 0; j < n_per_group; ++j) {
                const float v = s_sel[tid * n_per_group + j];
                if (v > top1) {
                    top2 = top1;
                    top1 = v;
                } else if (v > top2) {
                    top2 = v;
                }
            }
            s_group[tid] = top1 + top2;
            s_keep[tid] = 0;
        }
        __syncthreads();
        if (tid == 0) {
            for (int gi = 0; gi < n_group_used; ++gi) {
                int best = -1;
                float bv = -FLT_MAX;
                for (int g = 0; g < n_group; ++g)
                    if (!s_keep[g] && s_group[g] > bv) {
                        bv = s_group[g];
                        best = g;
                    }
                s_keep[best] = 1;
            }
            for (int e = 0; e < n; ++e)
                if (!s_keep[e / n_per_group])
                    s_sel[e] = -FLT_MAX;
        }
        __syncthreads();
    }

    // top-k + renorm (单线程顺序, 与 host 逐位同序)
    if (tid == 0) {
        float topk_sum = 0.0f;
        int* s_idx = expert_indices + (size_t)s * n_expert_used;
        float* s_w = expert_weights + (size_t)s * n_expert_used;
        for (int k = 0; k < n_expert_used; ++k) {
            int best = -1;
            float bv = -FLT_MAX;
            for (int e = 0; e < n; ++e)
                if (!s_used[e] && s_sel[e] > bv) {
                    bv = s_sel[e];
                    best = e;
                }
            s_used[best] = 1;
            s_idx[k] = best;
            s_w[k] = s_probs[best];
            topk_sum += s_probs[best];
        }
        const float denom = norm_w ? fmaxf(topk_sum, 6.103515625e-5f) : 1.0f;
        for (int k = 0; k < n_expert_used; ++k) {
            float w = norm_w ? s_w[k] / denom : s_w[k];
            if (w_scale != 0.0f && w_scale != 1.0f)
                w *= w_scale;
            s_w[k] = w;
        }
    }
}

void launch_moe_router_sigmoid(const float* logits, const float* bias, int* expert_indices,
                               float* expert_weights, int n_expert, int n_expert_used, int n_group,
                               int n_group_used, int norm_w, float w_scale, int seq_len,
                               cudaStream_t stream, int bias_on_logits) {
    stream = ::forge::cuda::route(stream);  // CUDA Graph capture routing
    const int threads = min(n_expert, 512);
    moe_router_sigmoid_kernel<<<seq_len, threads, 0, stream>>>(
        logits, bias, expert_indices, expert_weights, n_expert, n_expert_used, n_group,
        n_group_used, norm_w, w_scale, bias_on_logits);
}

// ============================================================================
// MoE Router Scaling Kernel — pre-norm + inv_sqrt + element-wise scale
// ============================================================================
// Applies: x = rms_norm(x, ones, eps) * (1/sqrt(hidden_dim)) * scale_per_dim

__global__ void moe_router_scale_kernel(
    const float* __restrict__ x,      // [seq_len, hidden_dim]
    const float* __restrict__ scale,  // [hidden_dim] per-dim scale (ffn_gate_inp_s)
    float* __restrict__ out,          // [seq_len, hidden_dim] (output)
    int hidden_dim, float inv_sqrt, float eps, int seq_len) {
    int s = blockIdx.x;  // One block per token
    int tid = threadIdx.x;

    const float* x_row = x + s * hidden_dim;
    float* out_row = out + s * hidden_dim;
    const float* s_row = scale;

    // Compute sum of squares
    float sum_sq = 0.0f;
    for (int d = tid; d < hidden_dim; d += blockDim.x) {
        sum_sq += x_row[d] * x_row[d];
    }

    __shared__ float s_sum;
    s_sum = 0.0f;
    __syncthreads();
    atomicAdd(&s_sum, sum_sq);
    __syncthreads();

    float rms = rsqrtf(s_sum / hidden_dim + eps);
    float factor = rms * inv_sqrt;

    for (int d = tid; d < hidden_dim; d += blockDim.x) {
        out_row[d] = x_row[d] * factor * s_row[d];
    }
}

void launch_moe_router_scale(const float* x, const float* scale, float* out, int hidden_dim,
                             float inv_sqrt, float eps, int seq_len, cudaStream_t stream) {
    stream = ::forge::cuda::route(stream);  // CUDA Graph capture routing
    int threads = min(hidden_dim, 1024);
    moe_router_scale_kernel<<<seq_len, threads, 0, stream>>>(x, scale, out, hidden_dim, inv_sqrt,
                                                             eps, seq_len);
}

// ============================================================================
// MoE Expert GEMV Kernel — quantized 3D weight, split-K per row
// ============================================================================
// Weight layout: [N, K, n_expert] in quantized blocks.
// Each expert's rows are stored contiguously:
//   expert e starts at: q_w_3d + e * N * num_blocks_row * BS
//
// Grid: (token_index, expert_slot) — each block processes one (token, expert_k)
// Warp layout: split-K — multiple warps per output row, atomicAdd to combine.

// ============================================================================
// Q8_1 activation quantization (batched) — Phase 1-A
// ============================================================================
// Quantize [n_tokens, K] FP32 activations to the GEMV Q8 format (one
// block_q8_1_gemv per 32 elements, contiguous across tokens). Mirrors the CPU
// quantize_row_q8_K exactly (see quantize_q8_1_kernel in cuda_gemv.cu): one
// fp32 scale per 256-element group shared by its 8 sub-blocks, iscale =
// -127/max, RNE rounding. Handles the leading n_tokens dimension so the MoE
// path can quantize the whole batch once and reuse it across every routed
// expert (they share the activation).
__global__ void quantize_q8_1_batch_kernel(const float* __restrict__ x,
                                           block_q8_1_gemv* __restrict__ q8, int K, int n_tokens) {
    int groups_per_row = (K + 255) / 256;
    // Per-token block stride MUST match the consumers' num_q8_blocks =
    // (K + 31) / 32 (launch_moe_expert_{gateup,down}_slots). ceil(K/256)*8
    // only equals (K+31)/32 when K is a multiple of 256; for K=896 (mellum
    // expert FFN length) the old `gbase = bi * 8` stride was 32 while the
    // reader used 28, so every slot after the first read a misaligned
    // activation block and the writes ran past the end of the scratch buffer.
    int blocks_per_row = (K + 31) / 32;
    int bi = blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= n_tokens * groups_per_row)
        return;

    int tok = bi / groups_per_row;
    int g = bi - tok * groups_per_row;
    const float* xr = x + (size_t)tok * K;
    int base = g * 256;
    int n_el = min(256, K - base);

    float amax = 0.0f;
    float max = 0.0f;
    for (int j = 0; j < n_el; ++j) {
        float ax = fabsf(xr[base + j]);
        if (ax > amax) {
            amax = ax;
            max = xr[base + j];
        }
    }

    int gbase = tok * blocks_per_row + g * 8;
    int n_blocks = (n_el + 31) / 32;
    if (amax == 0.0f) {
        // Zero every block of this group: leaving ds undefined on the tail
        // blocks makes the dot product read garbage scales.
        for (int s = 0; s < n_blocks; ++s)
            q8[gbase + s].ds = make_float2(0.0f, 0.0f);
        return;
    }

    const float iscale = -127.0f / max;
    const float d = 1.0f / iscale;

    for (int s = 0; s * 32 < n_el; ++s) {
        int send = min(32, n_el - s * 32);
        block_q8_1_gemv& blk = q8[gbase + s];
        blk.ds = make_float2(d, 0.0f);
        int8_t* qs = blk.qs;
        int ebase = base + s * 32;
        for (int j = 0; j < send; ++j) {
            float v = iscale * xr[ebase + j];
            v = fminf(fmaxf(v, -127.0f), 127.0f);
            qs[j] = static_cast<int8_t>(__float2int_rn(v));
        }
    }
}

// ============================================================================
// MoE Expert GEMV Kernel — Q8_1 × quantized weight via shared dp4a primitives
// ============================================================================
// Weight layout: [N, K, n_expert] in quantized blocks.
// Each expert's rows are stored contiguously:
//   expert e starts at: q_w_3d + e * N * num_blocks_row * BS
//
// x is supplied pre-quantized to Q8_1 (quantize_q8_1_batch_kernel) so the
// per-token activation is dequantized-to-int8 exactly once, then every expert
// reuses it. The per-(row, block) dot dispatches on DT to the dp4a primitives
// in cuda_gemv_common.cuh (the same numerics as the decode GEMV path).

// Per (expert row, weight block) Q8_1 dot product. Specialized per DT.
template <DataType DT>
__device__ __forceinline__ float moe_dot_q8_1(const uint8_t* __restrict__ row_ptr, int bi,
                                              const block_q8_1_gemv* __restrict__ x_q8_token);

template <>
__device__ __forceinline__ float moe_dot_q8_1<DataType::Q4_0>(
    const uint8_t* __restrict__ row_ptr, int bi, const block_q8_1_gemv* __restrict__ x_q8_token) {
    return vec_dot_q4_0_q8_1(row_ptr + (size_t)bi * 18, x_q8_token + bi);
}

template <>
__device__ __forceinline__ float moe_dot_q8_1<DataType::Q8_0>(
    const uint8_t* __restrict__ row_ptr, int bi, const block_q8_1_gemv* __restrict__ x_q8_token) {
    return vec_dot_q8_0_q8_1(row_ptr + (size_t)bi * 34, x_q8_token + bi);
}

template <>
__device__ __forceinline__ float moe_dot_q8_1<DataType::Q4_K>(
    const uint8_t* __restrict__ row_ptr, int bi, const block_q8_1_gemv* __restrict__ x_q8_token) {
    constexpr int q8_stride = GEMV_QR4_K * GEMV_QI4_K / GEMV_QI8_1;  // 8
    float sum = 0.0f;
    const block_q8_1_gemv* row_q8 = x_q8_token + (size_t)bi * q8_stride;
    for (int iqs = 0; iqs < GEMV_QI4_K; iqs += 2)
        sum += vec_dot_q4_K_q8_1(row_ptr, row_q8, bi, iqs);
    return sum;
}

template <>
__device__ __forceinline__ float moe_dot_q8_1<DataType::Q5_K>(
    const uint8_t* __restrict__ row_ptr, int bi, const block_q8_1_gemv* __restrict__ x_q8_token) {
    constexpr int q8_stride = GEMV_QR5_K * GEMV_QI5_K / GEMV_QI8_1;  // 8
    float sum = 0.0f;
    const block_q8_1_gemv* row_q8 = x_q8_token + (size_t)bi * q8_stride;
    for (int iqs = 0; iqs < GEMV_QI5_K; ++iqs)
        sum += vec_dot_q5_K_q8_1(row_ptr, row_q8, bi, iqs);
    return sum;
}

template <>
__device__ __forceinline__ float moe_dot_q8_1<DataType::Q6_K>(
    const uint8_t* __restrict__ row_ptr, int bi, const block_q8_1_gemv* __restrict__ x_q8_token) {
    constexpr int q8_stride = GEMV_QR6_K * GEMV_QI6_K / GEMV_QI8_1;  // 8
    float sum = 0.0f;
    const block_q8_1_gemv* row_q8 = x_q8_token + (size_t)bi * q8_stride;
    for (int iqs = 0; iqs < GEMV_QI6_K; ++iqs)
        sum += vec_dot_q6_K_q8_1(row_ptr, row_q8, bi, iqs);
    return sum;
}

template <>
__device__ __forceinline__ float moe_dot_q8_1<DataType::Q5_0>(
    const uint8_t* __restrict__ row_ptr, int bi, const block_q8_1_gemv* __restrict__ x_q8_token) {
    // Q5_0 block = 32 elements/22 bytes, 1:1 with a single Q8_1 block.
    return vec_dot_q5_0_q8_1(row_ptr + (size_t)bi * 22, x_q8_token + bi);
}

// phimoe MoE 专家: gate/up = IQ2_XS, down = IQ4_NL。复用专用 GEMV 核的 vec_dot
// (cuda_gemv_common.cuh 中定义, 跨 TU 可见), 块布局 (BS/BE) 取 QuantTraits
// 磁盘布局: IQ4_NL 32/18 (单 Q8_1 块, 同 Q4_0), IQ2_XS 256/74 (8 子块, 同 Q4_K)。
// 注意绝不能用 MMQ 块大小。ensure_iq_moe_tables() 已在对应 launcher 顶部调用。
template <>
__device__ __forceinline__ float moe_dot_q8_1<DataType::IQ4_NL>(
    const uint8_t* __restrict__ row_ptr, int bi, const block_q8_1_gemv* __restrict__ x_q8_token) {
    return vec_dot_iq4_nl_q8_1(row_ptr + (size_t)bi * 18, x_q8_token + bi);
}

// Maple TQ1_0: 256 trits per 54-byte block, decoded level-major. One TQ1_0
// block covers 8 consecutive Q8_1 blocks (32 elements each). The weight is
// ternary {-1,0,+1} times a single fp16 block scale, so the dot is a scaled
// signed sum of the Q8_1 activations -- no FP32 weight materialization.
template <>
__device__ __forceinline__ float moe_dot_q8_1<DataType::TQ1_0>(
    const uint8_t* __restrict__ row_ptr, int bi, const block_q8_1_gemv* __restrict__ x_row) {
    constexpr int BS = 54;
    const int kPow3[6] = {1, 3, 9, 27, 81, 243};
    const uint8_t* blk = row_ptr + (size_t)bi * BS;
    uint16_t d_bits;
    memcpy(&d_bits, blk + 52, 2);
    const float d = __half2float(reinterpret_cast<const __half&>(d_bits));
    const block_q8_1_gemv* q8 = x_row + (size_t)bi * 8;

    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 256; ++j) {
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
        const int sub = j >> 5;
        sum += q8[sub].ds.x * static_cast<float>(trit * static_cast<int>(q8[sub].qs[j & 31]));
    }
    return d * sum;
}

// ============================================================================
// Maple TQ1_0 row-parallel decode (MoE experts)
// ============================================================================
// The generic slot kernels put one warp on one row, so only nblk (= K/256) of
// the 32 lanes are active: 8/32 for gate/up (K=2048) and 2/32 for down
// (K=512). TQ1_0 blocks are independent, so one lane can own one block while a
// warp covers 32/NBLK rows at once. The trit index j stays warp-uniform
// (compile time inside moe_dot_q8_1<TQ1_0>), so the level decode stays
// branch-free and fully unrolled. Splitting one block across lanes was tried
// and rejected: every lane then needs its own runtime (j -> byte/level)
// mapping, which diverges and loses the constant folding.
template <int NBLK>
__global__ void moe_gateup_tq1_rows_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                           const uint8_t* __restrict__ q_gate,
                                           const uint8_t* __restrict__ q_up,
                                           float* __restrict__ out_gate, float* __restrict__ out_up,
                                           const int* __restrict__ expert_indices, int N,
                                           int n_expert_used, int n_tokens, int num_q8_blocks,
                                           int rows_per_block) {
    constexpr int BS = 54;
    const int slot = blockIdx.x;
    const int chunk = blockIdx.y;
    if (slot >= n_tokens * n_expert_used)
        return;

    const int token = slot / n_expert_used;
    const int expert = expert_indices[slot];
    const block_q8_1_gemv* x_row = x_q8 + (size_t)token * num_q8_blocks;
    const uint8_t* g_base = q_gate + (size_t)expert * N * NBLK * BS;
    const uint8_t* u_base = q_up + (size_t)expert * N * NBLK * BS;

    constexpr int RPW = 32 / NBLK;  // rows covered by one warp
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row_in_warp = lane / NBLK;
    const int blk = lane % NBLK;  // this lane's 256-trit block
    const unsigned rmask = ((1u << NBLK) - 1u) << (row_in_warp * NBLK);

    const int row = chunk * rows_per_block + warp * RPW + row_in_warp;
    const bool active = row < N;
    const size_t off = (size_t)(active ? row : 0) * NBLK * BS;

    float sg = moe_dot_q8_1<DataType::TQ1_0>(g_base + off, blk, x_row);
    float su = moe_dot_q8_1<DataType::TQ1_0>(u_base + off, blk, x_row);
#pragma unroll
    for (int o = NBLK / 2; o > 0; o >>= 1) {
        sg += __shfl_down_sync(rmask, sg, o, NBLK);
        su += __shfl_down_sync(rmask, su, o, NBLK);
    }
    if (active && blk == 0) {
        out_gate[(size_t)slot * N + row] = sg;
        out_up[(size_t)slot * N + row] = su;
    }
}

template <int NBLK>
__global__ void moe_down_tq1_rows_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                         const uint8_t* __restrict__ q_down,
                                         float* __restrict__ out,
                                         const int* __restrict__ expert_indices,
                                         const float* __restrict__ expert_weights, int N,
                                         int n_expert_used, int n_tokens, int num_q8_blocks,
                                         int rows_per_block) {
    constexpr int BS = 54;
    const int token = blockIdx.x;
    const int chunk = blockIdx.y;
    if (token >= n_tokens)
        return;

    constexpr int RPW = 32 / NBLK;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row_in_warp = lane / NBLK;
    const int blk = lane % NBLK;
    const unsigned rmask = ((1u << NBLK) - 1u) << (row_in_warp * NBLK);

    const int row = chunk * rows_per_block + warp * RPW + row_in_warp;
    const bool active = row < N;

    float acc = 0.0f;
    // Slot order and the per-slot reduction are unchanged, so the weighted
    // accumulation keeps the generic kernel's structure.
    for (int k = 0; k < n_expert_used; ++k) {
        const int slot = token * n_expert_used + k;
        const int expert = expert_indices[slot];
        const uint8_t* row_ptr = q_down + ((size_t)expert * N + (active ? row : 0)) * NBLK * BS;
        const block_q8_1_gemv* x_slot = x_q8 + (size_t)slot * num_q8_blocks;
        float s = moe_dot_q8_1<DataType::TQ1_0>(row_ptr, blk, x_slot);
#pragma unroll
        for (int o = NBLK / 2; o > 0; o >>= 1)
            s += __shfl_down_sync(rmask, s, o, NBLK);
        if (blk == 0)
            acc += expert_weights[slot] * s;
    }
    if (active && blk == 0)
        out[(size_t)token * N + row] = acc;
}

// Row packing needs a power-of-two block count; anything else (or > 32
// blocks per row) stays on the generic warp-per-row kernel.
static inline bool tq1_rows_ok(int nblk) {
    return nblk > 0 && nblk <= 32 && (nblk & (nblk - 1)) == 0;
}

template <int NBLK>
static void launch_gateup_tq1_rows(const block_q8_1_gemv* x_q8, const uint8_t* g, const uint8_t* u,
                                   float* og, float* ou, const int* indices, int N,
                                   int n_expert_used, int n_tokens, int num_q8_blocks, int slots,
                                   int warps, cudaStream_t stream) {
    const int rpb = (32 / NBLK) * warps;
    const int chunks = (N + rpb - 1) / rpb;
    dim3 grid(slots, chunks);
    moe_gateup_tq1_rows_kernel<NBLK><<<grid, warps * 32, 0, stream>>>(
        x_q8, g, u, og, ou, indices, N, n_expert_used, n_tokens, num_q8_blocks, rpb);
}

template <int NBLK>
static void launch_down_tq1_rows(const block_q8_1_gemv* x_q8, const uint8_t* w, float* out,
                                 const int* indices, const float* weights, int N, int n_expert_used,
                                 int n_tokens, int num_q8_blocks, int tokens, int warps,
                                 cudaStream_t stream) {
    const int rpb = (32 / NBLK) * warps;
    const int chunks = (N + rpb - 1) / rpb;
    dim3 grid(tokens, chunks);
    moe_down_tq1_rows_kernel<NBLK><<<grid, warps * 32, 0, stream>>>(
        x_q8, w, out, indices, weights, N, n_expert_used, n_tokens, num_q8_blocks, rpb);
}

template <>
__device__ __forceinline__ float moe_dot_q8_1<DataType::IQ2_XS>(
    const uint8_t* __restrict__ row_ptr, int bi, const block_q8_1_gemv* __restrict__ x_row) {
    constexpr int q8_stride = 8;  // 与 gemv_iq2_xs_q8_1_kernel 一致
    const block_q8_1_gemv* row_q8 = x_row + (size_t)bi * q8_stride;
    float sum = 0.0f;
    for (int iqs = 0; iqs < 8; ++iqs)
        sum += vec_dot_iq2_xs_q8_1(row_ptr, row_q8, bi, iqs);
    return sum;
}

template <DataType DT>
__global__ void moe_expert_gemv_kernel(
    const block_q8_1_gemv* __restrict__ x_q8,  // [n_tokens, K/32] pre-quantized
    const uint8_t* __restrict__ q_w_3d,        // [N, K, n_expert] quantized
    float* __restrict__ out,                   // [n_tokens, N] (output, pre-zeroed)
    const int* __restrict__ expert_indices,    // [n_tokens, n_expert_used] on GPU
    const float* __restrict__ expert_weights,  // [n_tokens, n_expert_used] on GPU
    int K, int N, int n_expert, int n_expert_used, int n_tokens, int num_q8_blocks,
    bool apply_weight) {
    constexpr int BE = CudaQuantTraits<DT>::block_elements;
    constexpr int BS = CudaQuantTraits<DT>::block_size;
    int num_blocks_row = (K + BE - 1) / BE;

    int token = blockIdx.x;
    int expert_k = blockIdx.y;
    if (token >= n_tokens || expert_k >= n_expert_used)
        return;

    int expert_idx = expert_indices[token * n_expert_used + expert_k];
    float weight = expert_weights[token * n_expert_used + expert_k];

    // Expert base pointer in 3D weight tensor
    const uint8_t* expert_base = q_w_3d + (size_t)expert_idx * N * num_blocks_row * BS;

    const block_q8_1_gemv* x_q8_token = x_q8 + (size_t)token * num_q8_blocks;

    int tid = threadIdx.x;
    int lane = tid % 32;
    int warp_in_block = tid / 32;

    int warps_per_block = blockDim.x / 32;

    // Each warp handles a subset of rows
    for (int row = warp_in_block; row < N; row += warps_per_block) {
        const uint8_t* row_ptr = expert_base + (size_t)row * num_blocks_row * BS;

        float sum = 0.0f;
        for (int bi = lane; bi < num_blocks_row; bi += 32) {
            sum += moe_dot_q8_1<DT>(row_ptr, bi, x_q8_token);
        }

        // Warp reduce
        sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
        sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
        sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
        sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
        sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);

        if (lane == 0) {
            const float w = apply_weight ? weight : 1.0f;
            atomicAdd(&out[token * N + row], w * sum);
        }
    }
}

template <DataType DT>
void launch_moe_expert_gemv(const float* x, const void* q_w_3d, float* out,
                            const int* expert_indices, const float* expert_weights, int K, int N,
                            int n_expert, int n_expert_used, int n_tokens, cudaStream_t stream,
                            bool apply_weight) {
    stream = ::forge::cuda::route(stream);  // CUDA Graph capture routing
    // Phase 1-A: quantize the activation x ([n_tokens, K]) to Q8_1 ONCE. All
    // routed experts for a token share the same activation, so a single
    // quantization is reused across every (token, expert) GEMV — this is the
    // key win over the old scalar dot_block path.
    int num_q8_blocks = (K + 31) / 32;
    size_t q8_bytes = (size_t)n_tokens * num_q8_blocks * sizeof(block_q8_1_gemv);
    void* q8_buf = scratch_pool().ensure(q8_bytes);
    auto* x_q8 = static_cast<block_q8_1_gemv*>(q8_buf);

    int q_threads = 256;
    int q_blocks = (int)n_tokens * num_q8_blocks;
    quantize_q8_1_batch_kernel<<<q_blocks, q_threads, 0, stream>>>(x, x_q8, K, n_tokens);

    // Each block handles one (token, expert_slot) pair
    dim3 grid(n_tokens, n_expert_used);
    // Use enough warps to cover N rows
    int warps = min(max(N, 4), 32);  // 4~32 warps per block
    int threads = warps * 32;
    moe_expert_gemv_kernel<DT><<<grid, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_w_3d), out, expert_indices, expert_weights, K, N,
        n_expert, n_expert_used, n_tokens, num_q8_blocks, apply_weight);
}

// Explicit template instantiations
template void launch_moe_expert_gemv<DataType::Q4_0>(const float*, const void*, float*, const int*,
                                                     const float*, int, int, int, int, int,
                                                     cudaStream_t, bool);
template void launch_moe_expert_gemv<DataType::Q4_K>(const float*, const void*, float*, const int*,
                                                     const float*, int, int, int, int, int,
                                                     cudaStream_t, bool);
template void launch_moe_expert_gemv<DataType::Q5_0>(const float*, const void*, float*, const int*,
                                                     const float*, int, int, int, int, int,
                                                     cudaStream_t, bool);
template void launch_moe_expert_gemv<DataType::Q6_K>(const float*, const void*, float*, const int*,
                                                     const float*, int, int, int, int, int,
                                                     cudaStream_t, bool);
template void launch_moe_expert_gemv<DataType::Q8_0>(const float*, const void*, float*, const int*,
                                                     const float*, int, int, int, int, int,
                                                     cudaStream_t, bool);

// ============================================================================
// Slot-Indexed Fused MoE GEMV — per-expert activation semantics
// ============================================================================
// 参考 MoE 语义 (llama.cpp 与各 engine 的 CPU 路径):
//
//   out[t] = Σ_k  w[t,k] · down_{e[t,k]}( silu(gate_{e[t,k]}(x[t])) ⊙ up_{e[t,k]}(x[t]) )
//
// 激活必须逐 expert 作用, 所以 gate/up 的结果要按 slot = t*n_expert_used + k
// 分别存放。launch_moe_expert_gemv 做不到这一点: 它用 atomicAdd 把所有选中
// expert 累加进同一行 out[token*N+row], 只能表达 Σ_k w_k·W_{e_k}·x (gemma4
// 的旧融合路径用它, 因此 gate/up 先跨 expert 求和再过激活, n_expert_used>1
// 时结果错误)。
//
// 下面这对 kernel 与 moe_expert_iq2_s_{gateup,down}_kernel (cuda_gemv.cu)
// 同构, 但 dtype 泛型 (复用 moe_dot_q8_1<DT>), 覆盖
// Q4_0/Q4_K/Q5_0/Q6_K/Q8_0。slot 布局与 launch_moe_router 写出的
// indices/weights ([n_tokens, n_expert_used]) 完全一致, 无需任何重排。
// 两者都是纯 store: 无 atomicAdd、无需预清零、结果确定 (按 slot 序累加)。

template <DataType DT>
__global__ void moe_expert_gateup_slots_kernel(
    const block_q8_1_gemv* __restrict__ x_q8,  // [n_tokens, (K+31)/32]
    const uint8_t* __restrict__ q_gate,        // [n_expert, N, K]
    const uint8_t* __restrict__ q_up,          // [n_expert, N, K]
    float* __restrict__ out_gate,              // [n_tokens*n_expert_used, N]
    float* __restrict__ out_up,                // [n_tokens*n_expert_used, N]
    const int* __restrict__ expert_indices,    // [n_tokens*n_expert_used]
    int K, int N, int n_expert, int n_expert_used, int n_tokens, int num_q8_blocks,
    int rows_per_block) {
    constexpr int BE = CudaQuantTraits<DT>::block_elements;
    constexpr int BS = CudaQuantTraits<DT>::block_size;
    int num_blocks_row = (K + BE - 1) / BE;

    int slot = blockIdx.x;
    int chunk = blockIdx.y;
    if (slot >= n_tokens * n_expert_used)
        return;

    int token = slot / n_expert_used;
    int expert = expert_indices[slot];

    const block_q8_1_gemv* x_row = x_q8 + (size_t)token * num_q8_blocks;
    const uint8_t* gate_base = q_gate + (size_t)expert * N * num_blocks_row * BS;
    const uint8_t* up_base = q_up + (size_t)expert * N * num_blocks_row * BS;

    int tid = threadIdx.x;
    int lane = tid % 32;
    int warp_in_block = tid / 32;
    int warps_per_block = blockDim.x / 32;

    int row_start = chunk * rows_per_block;
    int row_end = min(row_start + rows_per_block, N);

    // 每个 warp 负责行子集; gate/up 共用同一份 x_q8 行。
    for (int row = row_start + warp_in_block; row < row_end; row += warps_per_block) {
        const uint8_t* g_row = gate_base + (size_t)row * num_blocks_row * BS;
        const uint8_t* u_row = up_base + (size_t)row * num_blocks_row * BS;

        float sg = 0.0f, su = 0.0f;
        for (int bi = lane; bi < num_blocks_row; bi += 32) {
            sg += moe_dot_q8_1<DT>(g_row, bi, x_row);
            su += moe_dot_q8_1<DT>(u_row, bi, x_row);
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
__global__ void moe_expert_down_slots_kernel(
    const block_q8_1_gemv* __restrict__ x_q8,  // [n_tokens*n_expert_used, (K+31)/32] (gated)
    const uint8_t* __restrict__ q_down,        // [n_expert, N, K]
    float* __restrict__ out,                   // [n_tokens, N]
    const int* __restrict__ expert_indices,    // [n_tokens*n_expert_used]
    const float* __restrict__ expert_weights,  // [n_tokens*n_expert_used]
    int K, int N, int n_expert, int n_expert_used, int n_tokens, int num_q8_blocks,
    int rows_per_block) {
    constexpr int BE = CudaQuantTraits<DT>::block_elements;
    constexpr int BS = CudaQuantTraits<DT>::block_size;
    int num_blocks_row = (K + BE - 1) / BE;

    int token = blockIdx.x;
    int chunk = blockIdx.y;
    if (token >= n_tokens)
        return;

    int tid = threadIdx.x;
    int lane = tid % 32;
    int warp_in_block = tid / 32;
    int warps_per_block = blockDim.x / 32;

    int row_start = chunk * rows_per_block;
    int row_end = min(row_start + rows_per_block, N);

    for (int row = row_start + warp_in_block; row < row_end; row += warps_per_block) {
        float acc = 0.0f;
        // Σ_k w[t,k] · down_{e[t,k]}[row] · gated[t,k] — slot 序累加, 无原子操作。
        for (int k = 0; k < n_expert_used; ++k) {
            int slot = token * n_expert_used + k;
            int expert = expert_indices[slot];
            const uint8_t* d_row = q_down + (size_t)expert * N * num_blocks_row * BS +
                                   (size_t)row * num_blocks_row * BS;
            const block_q8_1_gemv* x_slot = x_q8 + (size_t)slot * num_q8_blocks;

            float sum = 0.0f;
            for (int bi = lane; bi < num_blocks_row; bi += 32) {
                sum += moe_dot_q8_1<DT>(d_row, bi, x_slot);
            }
            sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
            sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
            sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
            sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
            sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);
            if (lane == 0)
                acc += expert_weights[slot] * sum;
        }
        if (lane == 0)
            out[(size_t)token * N + row] = acc;
    }
}

// ---- Row-parallel gate/up slots ----
// 通用 slot 内核把 lane 铺在 K 方向块上: K=2048 的 Q4_K 只有 8 个块, 一个 warp
// 只有 8/32 lane 干活。这里改成 LANES 个 lane 负责一行 (一个 lane 一个 K 块),
// 每个 warp 同时处理 32/LANES 行, 行内做宽度 LANES 的 shfl 归约。
template <DataType DT>
void launch_moe_expert_gateup_slots(const float* x, const void* q_gate, const void* q_up,
                                    float* out_gate, float* out_up, const int* expert_indices,
                                    int K, int N, int n_expert, int n_expert_used, int n_tokens,
                                    cudaStream_t stream);

template <DataType DT, int LANES>
__global__ void moe_expert_gateup_slots_rp_kernel(
    const block_q8_1_gemv* __restrict__ x_q8, const uint8_t* __restrict__ q_gate,
    const uint8_t* __restrict__ q_up, float* __restrict__ out_gate, float* __restrict__ out_up,
    const int* __restrict__ expert_indices, int nb, int N, int num_q8_blocks, int n_expert_used) {
    constexpr int BS = CudaQuantTraits<DT>::block_size;
    const int slot = blockIdx.x;
    const int rows_per_block = blockDim.x / LANES;
    const int lg = threadIdx.x % LANES;
    const int row = blockIdx.y * rows_per_block + threadIdx.x / LANES;
    if (row >= N)
        return;

    const int token = slot / n_expert_used;
    const int expert = expert_indices[slot];
    const block_q8_1_gemv* x_row = x_q8 + (size_t)token * num_q8_blocks;
    const uint8_t* g_row = q_gate + (size_t)expert * N * nb * BS + (size_t)row * nb * BS;
    const uint8_t* u_row = q_up + (size_t)expert * N * nb * BS + (size_t)row * nb * BS;

    float sg = 0.0f, su = 0.0f;
    if (lg < nb) {
        sg = moe_dot_q8_1<DT>(g_row, lg, x_row);
        su = moe_dot_q8_1<DT>(u_row, lg, x_row);
    }
#pragma unroll
    for (int off = LANES / 2; off > 0; off >>= 1) {
        sg += __shfl_down_sync(0xffffffffu, sg, off, LANES);
        su += __shfl_down_sync(0xffffffffu, su, off, LANES);
    }
    if (lg == 0) {
        out_gate[(size_t)slot * N + row] = sg;
        out_up[(size_t)slot * N + row] = su;
    }
}

template <DataType DT, int LANES>
static void launch_gateup_slots_rp(const block_q8_1_gemv* x_q8, const uint8_t* g, const uint8_t* u,
                                   float* og, float* ou, const int* idx, int nb, int N,
                                   int n_expert_used, int n_tokens, int num_q8_blocks,
                                   cudaStream_t stream) {
    const int threads = 256;
    const int rows_per_block = threads / LANES;
    dim3 grid(n_tokens * n_expert_used, (N + rows_per_block - 1) / rows_per_block);
    moe_expert_gateup_slots_rp_kernel<DT, LANES><<<grid, threads, 0, stream>>>(
        x_q8, g, u, og, ou, idx, nb, N, num_q8_blocks, n_expert_used);
}

template <DataType DT>
void launch_moe_expert_gateup_slots_rp(const float* x, const void* q_gate, const void* q_up,
                                       float* out_gate, float* out_up, const int* expert_indices,
                                       int K, int N, int n_expert, int n_expert_used, int n_tokens,
                                       cudaStream_t stream) {
    stream = ::forge::cuda::route(stream);
    const int nb =
        (K + CudaQuantTraits<DT>::block_elements - 1) / CudaQuantTraits<DT>::block_elements;
    if (nb > 8) {
        // 块数太多时行并行会把 x 的复用打散, 退回通用 slot 内核。
        launch_moe_expert_gateup_slots<DT>(x, q_gate, q_up, out_gate, out_up, expert_indices, K, N,
                                           n_expert, n_expert_used, n_tokens, stream);
        return;
    }
    const int num_q8_blocks = (K + 31) / 32;
    const size_t q8_bytes = (size_t)n_tokens * num_q8_blocks * sizeof(block_q8_1_gemv);
    auto* x_q8 = static_cast<block_q8_1_gemv*>(scratch_pool().ensure(q8_bytes));
    const int q_threads = 256;
    const int q_groups = (n_tokens * num_q8_blocks + q_threads - 1) / q_threads;
    quantize_q8_1_batch_kernel<<<q_groups, q_threads, 0, stream>>>(x, x_q8, K, n_tokens);

    const auto* g = static_cast<const uint8_t*>(q_gate);
    const auto* u = static_cast<const uint8_t*>(q_up);
    if (nb <= 2)
        launch_gateup_slots_rp<DT, 2>(x_q8, g, u, out_gate, out_up, expert_indices, nb, N,
                                      n_expert_used, n_tokens, num_q8_blocks, stream);
    else if (nb <= 4)
        launch_gateup_slots_rp<DT, 4>(x_q8, g, u, out_gate, out_up, expert_indices, nb, N,
                                      n_expert_used, n_tokens, num_q8_blocks, stream);
    else
        launch_gateup_slots_rp<DT, 8>(x_q8, g, u, out_gate, out_up, expert_indices, nb, N,
                                      n_expert_used, n_tokens, num_q8_blocks, stream);
}

// 每块行数可用 FORGE_MOE_SLOTS_RPB 覆盖（A/B 并行度）。默认 32（4 行/warp）：
// 128 会让每 warp 串行 16 行、warp 总数不足以填满 SM —— 4B MoE decode 的小 N
// 下实测慢 ~18%（41.7 vs 34.3 ms/tok，Phi-mini-MoE）；8 又偏碎（35.8）。
static inline int moe_slots_rows_per_block_env() {
    const char* e = getenv("FORGE_MOE_SLOTS_RPB");
    if (!e)
        return 32;
    int v = atoi(e);
    return v > 0 ? v : 32;
}

template <DataType DT>
void launch_moe_expert_gateup_slots(const float* x, const void* q_gate, const void* q_up,
                                    float* out_gate, float* out_up, const int* expert_indices,
                                    int K, int N, int n_expert, int n_expert_used, int n_tokens,
                                    cudaStream_t stream) {
    stream = ::forge::cuda::route(stream);  // CUDA Graph capture routing
    if (DT == DataType::IQ2_XS || DT == DataType::IQ4_NL)
        ensure_iq_moe_tables();
    // x 只需量化一次: 同一 token 的所有 slot 共享激活。
    int num_q8_blocks = (K + 31) / 32;
    size_t q8_bytes = (size_t)n_tokens * num_q8_blocks * sizeof(block_q8_1_gemv);
    void* q8_buf = scratch_pool().ensure(q8_bytes);
    auto* x_q8 = static_cast<block_q8_1_gemv*>(q8_buf);

    int q_threads = 256;
    int q_groups = (n_tokens * num_q8_blocks + q_threads - 1) / q_threads;
    quantize_q8_1_batch_kernel<<<q_groups, q_threads, 0, stream>>>(x, x_q8, K, n_tokens);

    const int warps_per_block = 8;
    const int rows_per_block = moe_slots_rows_per_block_env();
    const int threads = warps_per_block * 32;
    int chunks = (N + rows_per_block - 1) / rows_per_block;
    dim3 grid(n_tokens * n_expert_used, chunks);
    if constexpr (DT == DataType::TQ1_0) {
        // Row-parallel ternary decode: one lane per 256-trit block, so a warp
        // covers 32/nblk rows (4 rows at K=2048) instead of running 8/32 lanes
        // on a single row.
        const int nblk = (K + 255) / 256;
        if (tq1_rows_ok(nblk)) {
            const auto* g = static_cast<const uint8_t*>(q_gate);
            const auto* u = static_cast<const uint8_t*>(q_up);
            const int slots = n_tokens * n_expert_used;
#define FORGE_LAUNCH_GATEUP_TQ1(NB)                                                            \
    launch_gateup_tq1_rows<NB>(x_q8, g, u, out_gate, out_up, expert_indices, N, n_expert_used, \
                               n_tokens, num_q8_blocks, slots, warps_per_block, stream)
            switch (nblk) {
            case 1:
                FORGE_LAUNCH_GATEUP_TQ1(1);
                break;
            case 2:
                FORGE_LAUNCH_GATEUP_TQ1(2);
                break;
            case 4:
                FORGE_LAUNCH_GATEUP_TQ1(4);
                break;
            case 8:
                FORGE_LAUNCH_GATEUP_TQ1(8);
                break;
            case 16:
                FORGE_LAUNCH_GATEUP_TQ1(16);
                break;
            case 32:
                FORGE_LAUNCH_GATEUP_TQ1(32);
                break;
            default:
                break;
            }
#undef FORGE_LAUNCH_GATEUP_TQ1
            return;
        }
    }
    moe_expert_gateup_slots_kernel<DT><<<grid, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_gate), static_cast<const uint8_t*>(q_up), out_gate,
        out_up, expert_indices, K, N, n_expert, n_expert_used, n_tokens, num_q8_blocks,
        rows_per_block);
}

template <DataType DT>
void launch_moe_expert_down_slots(const float* x, const void* q_down, float* out,
                                  const int* expert_indices, const float* expert_weights, int K,
                                  int N, int n_expert, int n_expert_used, int n_tokens,
                                  cudaStream_t stream) {
    stream = ::forge::cuda::route(stream);  // CUDA Graph capture routing
    if (DT == DataType::IQ2_XS || DT == DataType::IQ4_NL)
        ensure_iq_moe_tables();
    // 这里的 x 是 gated [n_tokens*n_expert_used, K]: 每个 slot 一行, 需整批量化。
    int num_q8_blocks = (K + 31) / 32;
    int n_rows = n_tokens * n_expert_used;
    size_t q8_bytes = (size_t)n_rows * num_q8_blocks * sizeof(block_q8_1_gemv);
    void* q8_buf = scratch_pool().ensure(q8_bytes);
    auto* x_q8 = static_cast<block_q8_1_gemv*>(q8_buf);

    int q_threads = 256;
    int q_groups = (n_rows * num_q8_blocks + q_threads - 1) / q_threads;
    quantize_q8_1_batch_kernel<<<q_groups, q_threads, 0, stream>>>(x, x_q8, K, n_rows);

    const int warps_per_block = 8;
    const int rows_per_block = moe_slots_rows_per_block_env();
    const int threads = warps_per_block * 32;
    int chunks = (N + rows_per_block - 1) / rows_per_block;
    dim3 grid(n_tokens, chunks);
    if constexpr (DT == DataType::TQ1_0) {
        // Row-parallel ternary decode: K=512 gives 2 blocks/row, so a warp
        // covers 16 rows at once instead of using 2/32 lanes on one row.
        const int nblk = (K + 255) / 256;
        if (tq1_rows_ok(nblk)) {
            const auto* w = static_cast<const uint8_t*>(q_down);
#define FORGE_LAUNCH_DOWN_TQ1(NB)                                                            \
    launch_down_tq1_rows<NB>(x_q8, w, out, expert_indices, expert_weights, N, n_expert_used, \
                             n_tokens, num_q8_blocks, n_tokens, warps_per_block, stream)
            switch (nblk) {
            case 1:
                FORGE_LAUNCH_DOWN_TQ1(1);
                break;
            case 2:
                FORGE_LAUNCH_DOWN_TQ1(2);
                break;
            case 4:
                FORGE_LAUNCH_DOWN_TQ1(4);
                break;
            case 8:
                FORGE_LAUNCH_DOWN_TQ1(8);
                break;
            case 16:
                FORGE_LAUNCH_DOWN_TQ1(16);
                break;
            case 32:
                FORGE_LAUNCH_DOWN_TQ1(32);
                break;
            default:
                break;
            }
#undef FORGE_LAUNCH_DOWN_TQ1
            return;
        }
    }
    moe_expert_down_slots_kernel<DT><<<grid, threads, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(q_down), out, expert_indices, expert_weights, K, N,
        n_expert, n_expert_used, n_tokens, num_q8_blocks, rows_per_block);
}

// ---- Row-parallel down slots (Olala: Q6_K/Q5_K, K=768, only 3 quant blocks) ----
// The generic slot kernel splits lanes over the K blocks: for Q6_K that is only
// 3 active lanes per warp (29 idle) while each warp walks rows serially. Here
// four lanes cooperate on one output row (one K block per lane) and the grid is
// split over (slot, row), so every lane does one dot and there are 3x more
// resident warps. Per-slot partials are reduced in a second tiny kernel.
template <DataType DT>
__global__ void moe_expert_down_slots_v3_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                                const uint8_t* __restrict__ q_down,
                                                float* __restrict__ part,
                                                const int* __restrict__ expert_indices, int K,
                                                int N, int num_q8_blocks, int n_expert_used) {
    constexpr int BE = CudaQuantTraits<DT>::block_elements;
    constexpr int BS = CudaQuantTraits<DT>::block_size;
    const int nb = (K + BE - 1) / BE;
    int slot = blockIdx.x;
    int row = blockIdx.y * 64 + (threadIdx.x >> 2);
    int bi = threadIdx.x & 3;
    float sum = 0.0f;
    if (row < N) {
        int expert = expert_indices[slot];
        const uint8_t* d_row = q_down + (size_t)expert * N * nb * BS + (size_t)row * nb * BS;
        const block_q8_1_gemv* x_slot = x_q8 + (size_t)slot * num_q8_blocks;
        if (bi < nb)
            sum = moe_dot_q8_1<DT>(d_row, bi, x_slot);
    }
    sum += __shfl_down_sync(0xffffffffu, sum, 1);
    sum += __shfl_down_sync(0xffffffffu, sum, 2);
    if (bi == 0 && row < N)
        part[(size_t)slot * N + row] = sum;
}

__global__ void moe_down_slots_reduce_kernel(const float* __restrict__ part,
                                             const float* __restrict__ weights,
                                             float* __restrict__ out, int N, int n_expert_used,
                                             int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total)
        return;
    int token = idx / N;
    int row = idx - token * N;
    float acc = 0.0f;
    for (int k = 0; k < n_expert_used; ++k)
        acc += weights[(size_t)token * n_expert_used + k] *
               part[((size_t)token * n_expert_used + k) * N + row];
    out[idx] = acc;
}

template <DataType DT>
void launch_moe_expert_down_slots_v3(const float* x, const void* q_down, float* out, float* part,
                                     const int* expert_indices, const float* expert_weights, int K,
                                     int N, int n_expert, int n_expert_used, int n_tokens,
                                     cudaStream_t stream) {
    stream = ::forge::cuda::route(stream);
    int num_q8_blocks = (K + 31) / 32;
    int n_rows = n_tokens * n_expert_used;
    size_t q8_bytes = (size_t)n_rows * num_q8_blocks * sizeof(block_q8_1_gemv);
    void* q8_buf = scratch_pool().ensure(q8_bytes);
    auto* x_q8 = static_cast<block_q8_1_gemv*>(q8_buf);
    int q_threads = 256;
    int q_groups = (n_rows * num_q8_blocks + q_threads - 1) / q_threads;
    quantize_q8_1_batch_kernel<<<q_groups, q_threads, 0, stream>>>(x, x_q8, K, n_rows);

    dim3 grid(n_rows, (N + 63) / 64);
    moe_expert_down_slots_v3_kernel<DT>
        <<<grid, 256, 0, stream>>>(x_q8, static_cast<const uint8_t*>(q_down), part, expert_indices,
                                   K, N, num_q8_blocks, n_expert_used);

    int total = n_tokens * N;
    moe_down_slots_reduce_kernel<<<(total + 255) / 256, 256, 0, stream>>>(part, expert_weights, out,
                                                                          N, n_expert_used, total);
}

#define FORGE_INSTANTIATE_MOE_SLOTS(DT)                                                           \
    template void launch_moe_expert_gateup_slots<DT>(const float*, const void*, const void*,      \
                                                     float*, float*, const int*, int, int, int,   \
                                                     int, int, cudaStream_t);                     \
    template void launch_moe_expert_down_slots<DT>(const float*, const void*, float*, const int*, \
                                                   const float*, int, int, int, int, int,         \
                                                   cudaStream_t);                                 \
    template void launch_moe_expert_down_slots_v3<DT>(const float*, const void*, float*, float*,  \
                                                      const int*, const float*, int, int, int,    \
                                                      int, int, cudaStream_t);

FORGE_INSTANTIATE_MOE_SLOTS(DataType::Q4_0)
FORGE_INSTANTIATE_MOE_SLOTS(DataType::Q4_K)
FORGE_INSTANTIATE_MOE_SLOTS(DataType::Q5_0)
FORGE_INSTANTIATE_MOE_SLOTS(DataType::Q6_K)
FORGE_INSTANTIATE_MOE_SLOTS(DataType::Q5_K)
FORGE_INSTANTIATE_MOE_SLOTS(DataType::Q8_0)
// phimoe: gate/up = IQ2_XS, down = IQ4_NL
FORGE_INSTANTIATE_MOE_SLOTS(DataType::IQ2_XS)
FORGE_INSTANTIATE_MOE_SLOTS(DataType::IQ4_NL)
// maple-preview: gate/up/down = TQ1_0
FORGE_INSTANTIATE_MOE_SLOTS(DataType::TQ1_0)

#undef FORGE_INSTANTIATE_MOE_SLOTS

#define FORGE_INSTANTIATE_MOE_GATEUP_RP(DT)                                                        \
    template void launch_moe_expert_gateup_slots_rp<DT>(const float*, const void*, const void*,    \
                                                        float*, float*, const int*, int, int, int, \
                                                        int, int, cudaStream_t);

FORGE_INSTANTIATE_MOE_GATEUP_RP(DataType::Q4_0)
FORGE_INSTANTIATE_MOE_GATEUP_RP(DataType::Q4_K)
FORGE_INSTANTIATE_MOE_GATEUP_RP(DataType::Q5_0)
FORGE_INSTANTIATE_MOE_GATEUP_RP(DataType::Q5_K)
FORGE_INSTANTIATE_MOE_GATEUP_RP(DataType::Q6_K)
FORGE_INSTANTIATE_MOE_GATEUP_RP(DataType::Q8_0)

#undef FORGE_INSTANTIATE_MOE_GATEUP_RP

// ============================================================================
// GeGLU Split Kernel — gate_up fused: split + GELU(tanh) + multiply
// ============================================================================
// Input:  gate_up [n_tokens, 2*half_dim]  (gate in first half, up in second half)
// Output: out     [n_tokens, half_dim]    (gelu(gate) * up)

__global__ void gelu_tanh_multiply_split_kernel(
    const float* __restrict__ gate_up,  // [n_tokens, 2*half_dim]
    float* __restrict__ out,            // [n_tokens, half_dim]
    int half_dim, int total_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_out)
        return;

    int s = idx / half_dim;
    int d = idx % half_dim;

    float g = gate_up[s * 2 * half_dim + d];             // gate half
    float u = gate_up[s * 2 * half_dim + half_dim + d];  // up half

    // GELU(tanh) approximation
    float gelu = 0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g)));
    out[idx] = gelu * u;
}

void launch_gelu_tanh_multiply_split(const float* gate_up, float* out, int half_dim, int n_tokens,
                                     cudaStream_t stream) {
    int total = n_tokens * half_dim;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    gelu_tanh_multiply_split_kernel<<<blocks, threads, 0, stream>>>(gate_up, out, half_dim, total);
}

}  // namespace cuda
}  // namespace forge
