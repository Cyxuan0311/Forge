#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <type_traits>

#include "cuda_common.h"
#include "cuda_ssm.h"

namespace forge {
namespace cuda {

// ============================================================================
// Kernel 1: SSM Preprocess
//   alpha += dt_bias, softplus, *= ssm_a, exp => gate_out
//   beta => sigmoid => beta_out
// ============================================================================
__global__ void ssm_preprocess_kernel(const float* __restrict__ alpha,
                                      const float* __restrict__ beta,
                                      const float* __restrict__ dt_bias,
                                      const float* __restrict__ ssm_a, float* __restrict__ gate_out,
                                      float* __restrict__ beta_out, int seq_len, int num_v_heads) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq_len * num_v_heads;
    if (idx >= total)
        return;

    int s = idx / num_v_heads;
    int j = idx % num_v_heads;

    // alpha: softplus(alpha + dt_bias) * ssm_a
    float t = alpha[s * num_v_heads + j] + dt_bias[j];
    t = logf(1.0f + expf(t));
    t *= ssm_a[j];
    gate_out[s * num_v_heads + j] = t;

    // beta: sigmoid
    beta_out[s * num_v_heads + j] = 1.0f / (1.0f + expf(-beta[s * num_v_heads + j]));
}

void launch_ssm_preprocess(const float* alpha, const float* beta, const float* dt_bias,
                           const float* ssm_a, float* gate_out, float* beta_out, int seq_len,
                           int num_v_heads, cudaStream_t stream) {
    int total = seq_len * num_v_heads;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    ssm_preprocess_kernel<<<blocks, threads, 0, stream>>>(alpha, beta, dt_bias, ssm_a, gate_out,
                                                          beta_out, seq_len, num_v_heads);
}

// ============================================================================
// Kernel 2: SSM Causal Conv1d
//   y = conv1d(x, weight) with persistent conv_state.
//   Decode / short sequences: one thread per channel, serial over T.
//   Prefill (T > 8): tiled over tokens like llama.cpp ssm_conv_long_token_f32 —
//   each block owns BLOCK_C channels and SPLIT_T tokens, stages the
//   (SPLIT_T + d_conv - 1) token window in shared memory and computes each
//   token's depthwise dot product from it, instead of shifting conv_state in
//   global memory once per token on a single 2-block grid.
// ============================================================================
__global__ void ssm_conv1d_kernel(const float* __restrict__ x, const float* __restrict__ weight,
                                  float* __restrict__ conv_state, float* __restrict__ y,
                                  int seq_len, int conv_channels, int d_conv) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_channels)
        return;

    int state_len = d_conv - 1;

    for (int s = 0; s < seq_len; ++s) {
        const float* x_row = x + s * conv_channels;
        float* y_row = y + s * conv_channels;

        float val = 0.0f;
        for (int k = 0; k < state_len; ++k) {
            val += conv_state[k * conv_channels + c] * weight[c * d_conv + k];
        }
        val += x_row[c] * weight[c * d_conv + state_len];
        y_row[c] = val;

        for (int k = 0; k < state_len - 1; ++k) {
            conv_state[k * conv_channels + c] = conv_state[(k + 1) * conv_channels + c];
        }
        conv_state[(state_len - 1) * conv_channels + c] = x_row[c];
    }
}

template <int DCONV, int BLOCK_C, int SPLIT_T>
__global__ void ssm_conv1d_tiled_kernel(const float* __restrict__ x,
                                        const float* __restrict__ weight,
                                        const float* __restrict__ conv_state,
                                        float* __restrict__ y, int seq_len,
                                        int conv_channels) {
    constexpr int STATE = DCONV - 1;
    const int tid = threadIdx.x;
    const int c = blockIdx.y * BLOCK_C + tid;
    const int t0 = blockIdx.x * SPLIT_T;
    const int n_t = min(SPLIT_T, seq_len - t0);
    const bool valid_c = c < conv_channels;

    extern __shared__ float smem[];  // [n_cols][BLOCK_C]
    const int n_cols = n_t + STATE;

    // Virtual sequence V[p]: p < 0 comes from conv_state (oldest -> newest),
    // p >= 0 from x. Each channel column is loaded coalesced across threads.
    if (valid_c) {
#pragma unroll
        for (int col = 0; col < SPLIT_T + STATE; ++col) {
            if (col < n_cols) {
                const int pos = t0 - STATE + col;
                float v;
                if (pos < 0)
                    v = conv_state[(pos + STATE) * conv_channels + c];
                else
                    v = x[pos * conv_channels + c];
                smem[col * BLOCK_C + tid] = v;
            }
        }
        float w[DCONV];
#pragma unroll
        for (int k = 0; k < DCONV; ++k)
            w[k] = weight[c * DCONV + k];
        if (n_t > 0) {
#pragma unroll
            for (int i = 0; i < SPLIT_T; ++i) {
                if (i < n_t) {
                    float val = 0.0f;
#pragma unroll
                    for (int k = 0; k < DCONV; ++k)
                        val += smem[(i + k) * BLOCK_C + tid] * w[k];
                    y[(t0 + i) * conv_channels + c] = val;
                }
            }
        }
    }
}

// Shift conv_state forward by seq_len tokens using the tail of x (or the old
// state when seq_len < state_len). Runs after the tiled kernel; ascending j
// reads row seq_len+j > j so the in-place update is safe.
__global__ void ssm_conv1d_update_state_kernel(const float* __restrict__ x,
                                               float* __restrict__ conv_state, int seq_len,
                                               int conv_channels, int d_conv) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_channels)
        return;
    const int state_len = d_conv - 1;
    for (int j = 0; j < state_len; ++j) {
        const int pos = seq_len - state_len + j;
        conv_state[j * conv_channels + c] =
            pos < 0 ? conv_state[(pos + state_len) * conv_channels + c]
                    : x[pos * conv_channels + c];
    }
}

void launch_ssm_conv1d(const float* x, const float* weight, float* conv_state, float* y,
                       int seq_len, int conv_channels, int d_conv, cudaStream_t stream) {
    // Decode / tiny sequences (and unusual kernel widths): serial per-channel.
    if (seq_len <= 8 || conv_channels <= 0 || d_conv <= 1) {
        int threads = std::min(conv_channels, 1024);
        int blocks = (conv_channels + threads - 1) / threads;
        ssm_conv1d_kernel<<<blocks, threads, 0, stream>>>(x, weight, conv_state, y, seq_len,
                                                          conv_channels, d_conv);
        return;
    }

    constexpr int BLOCK_C = 128;
    constexpr int SPLIT_T = 32;
    dim3 grid((seq_len + SPLIT_T - 1) / SPLIT_T, (conv_channels + BLOCK_C - 1) / BLOCK_C);

    auto launch_tiled = [&](auto dc) {
        constexpr int DCONV = decltype(dc)::value;
        const size_t smem = (size_t)(SPLIT_T + DCONV - 1) * BLOCK_C * sizeof(float);
        ssm_conv1d_tiled_kernel<DCONV, BLOCK_C, SPLIT_T>
            <<<grid, BLOCK_C, smem, stream>>>(x, weight, conv_state, y, seq_len, conv_channels);
    };
    bool handled = true;
    switch (d_conv) {
    case 3:  launch_tiled(std::integral_constant<int, 3>{}); break;
    case 4:  launch_tiled(std::integral_constant<int, 4>{}); break;
    case 5:  launch_tiled(std::integral_constant<int, 5>{}); break;
    case 7:  launch_tiled(std::integral_constant<int, 7>{}); break;
    case 9:  launch_tiled(std::integral_constant<int, 9>{}); break;
    case 15: launch_tiled(std::integral_constant<int, 15>{}); break;
    default: handled = false; break;
    }
    if (!handled) {
        int threads = std::min(conv_channels, 1024);
        int blocks = (conv_channels + threads - 1) / threads;
        ssm_conv1d_kernel<<<blocks, threads, 0, stream>>>(x, weight, conv_state, y, seq_len,
                                                          conv_channels, d_conv);
        return;
    }
    const int threads = 256;
    const int blocks = (conv_channels + threads - 1) / threads;
    ssm_conv1d_update_state_kernel<<<blocks, threads, 0, stream>>>(x, conv_state, seq_len,
                                                                   conv_channels, d_conv);
}

// ============================================================================
// Kernel 3: SSM SiLU + Split (fused)
//   conv_out --[SiLU]--> scatter to q, k, v
// ============================================================================
__global__ void ssm_silu_split_kernel(const float* __restrict__ conv_out, float* __restrict__ q,
                                      float* __restrict__ k, float* __restrict__ v, int seq_len,
                                      int key_dim, int value_dim) {
    int conv_channels = 2 * key_dim + value_dim;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq_len * conv_channels;
    if (idx >= total)
        return;

    int s = idx / conv_channels;
    int c = idx % conv_channels;

    float x = conv_out[idx];
    float silu = x / (1.0f + expf(-x));

    if (c < key_dim) {
        q[s * key_dim + c] = silu;
    } else if (c < 2 * key_dim) {
        k[s * key_dim + (c - key_dim)] = silu;
    } else {
        v[s * value_dim + (c - 2 * key_dim)] = silu;
    }
}

void launch_ssm_silu_split(const float* conv_out, float* q, float* k, float* v, int seq_len,
                           int key_dim, int value_dim, cudaStream_t stream) {
    int conv_channels = 2 * key_dim + value_dim;
    int total = seq_len * conv_channels;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    ssm_silu_split_kernel<<<blocks, threads, 0, stream>>>(conv_out, q, k, v, seq_len, key_dim,
                                                          value_dim);
}

// ============================================================================
// Kernel 4: SSM Per-Head L2 Normalization (in-place)
//   Divides each head's vector by its L2 norm
// ============================================================================
__global__ void ssm_per_head_l2norm_kernel(float* __restrict__ data, int seq_len, int num_heads,
                                           int head_dim, float eps) {
    int head_idx = blockIdx.x;
    int total_heads = seq_len * num_heads;
    if (head_idx >= total_heads)
        return;

    int s = head_idx / num_heads;
    int h = head_idx % num_heads;
    float* head = data + s * num_heads * head_dim + h * head_dim;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        sum_sq += head[i] * head[i];
    }

    // 确定性块内归约: 原来的 atomicAdd 累加顺序随 warp 调度变化, 同一输入
    // 逐次运行会得到不同的 RMS, 经 32 层放大后足以翻转 argmax。改用树形折半,
    // 累加顺序固定。
    extern __shared__ float red[];
    red[threadIdx.x] = sum_sq;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            red[threadIdx.x] += red[threadIdx.x + stride];
        }
        __syncthreads();
    }

    float inv_rms = rsqrtf(red[0] + eps);

    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        head[i] *= inv_rms;
    }
}

void launch_ssm_per_head_l2norm(float* data, int seq_len, int num_heads, int head_dim, float eps,
                                cudaStream_t stream) {
    int total_heads = seq_len * num_heads;
    int threads = std::min(head_dim, 1024);
    ssm_per_head_l2norm_kernel<<<total_heads, threads, threads * sizeof(float), stream>>>(
        data, seq_len, num_heads, head_dim, eps);
}

// ============================================================================
// Fused decode prologue: preprocess + causal conv1d + SiLU split + per-head
// L2 norm in ONE launch (seq_len == 1 only).
//
// At seq_len == 1 the conv is pointwise per channel, so a block that owns a
// head's channel slice can compute conv + SiLU in registers, write q/k/v, and
// run the same deterministic tree reduction as ssm_per_head_l2norm_kernel.
// The extra block (index 2*num_k_heads + num_v_heads) does the alpha/beta
// post-processing, which is independent of the conv data. Every formula,
// accumulate order and reduction order below matches the five standalone
// kernels, so results are bit-identical; the old path stays available for
// seq_len > 1 and for A/B (FORGE_NO_FUSED_SSM_PROLOGUE).
// ============================================================================
__global__ void ssm_pre_conv_fused_kernel(
    const float* __restrict__ x, const float* __restrict__ conv_w, float* __restrict__ conv_state,
    float* __restrict__ y, const float* __restrict__ alpha, const float* __restrict__ beta,
    const float* __restrict__ dt_bias, const float* __restrict__ ssm_a,
    float* __restrict__ gate_out, float* __restrict__ beta_out, float* __restrict__ q,
    float* __restrict__ k, float* __restrict__ v, int num_k_heads, int num_v_heads, int head_dim,
    int key_dim, int value_dim, int d_conv, int conv_channels, float eps) {
    const int region_blocks = 2 * num_k_heads + num_v_heads;
    const int bid = blockIdx.x;
    const int lane = threadIdx.x;

    if (bid == region_blocks) {
        const int j = lane;
        if (j < num_v_heads) {
            float t = alpha[j] + dt_bias[j];
            t = logf(1.0f + expf(t));
            t *= ssm_a[j];
            gate_out[j] = t;
            beta_out[j] = 1.0f / (1.0f + expf(-beta[j]));
        }
        return;
    }

    int base;
    int out_base;
    float* dst;
    bool normalize;
    if (bid < num_k_heads) {
        base = bid * head_dim;
        out_base = bid * head_dim;
        dst = q;
        normalize = true;
    } else if (bid < 2 * num_k_heads) {
        const int h = bid - num_k_heads;
        base = key_dim + h * head_dim;
        out_base = h * head_dim;
        dst = k;
        normalize = true;
    } else {
        const int h = bid - 2 * num_k_heads;
        base = 2 * key_dim + h * head_dim;
        out_base = h * head_dim;
        dst = v;
        normalize = false;
    }

    const int c = base + lane;
    const int state_len = d_conv - 1;
    float val = 0.0f;
    for (int t = 0; t < state_len; ++t)
        val += conv_state[t * conv_channels + c] * conv_w[c * d_conv + t];
    val += x[c] * conv_w[c * d_conv + state_len];
    y[c] = val;
    for (int t = 0; t < state_len - 1; ++t)
        conv_state[t * conv_channels + c] = conv_state[(t + 1) * conv_channels + c];
    conv_state[(state_len - 1) * conv_channels + c] = x[c];

    const float silu = val / (1.0f + expf(-val));
    dst[out_base + lane] = silu;
    if (!normalize)
        return;

    extern __shared__ float red[];
    red[lane] = silu * silu;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (lane < stride)
            red[lane] += red[lane + stride];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(red[0] + eps);
    dst[out_base + lane] = silu * inv_rms;
}

void launch_ssm_pre_conv_fused(const float* x, const float* conv_w, float* conv_state, float* y,
                               const float* alpha, const float* beta, const float* dt_bias,
                               const float* ssm_a, float* gate_out, float* beta_out, float* q,
                               float* k, float* v, int num_k_heads, int num_v_heads, int head_dim,
                               int key_dim, int value_dim, int d_conv, int conv_channels, float eps,
                               cudaStream_t stream) {
    const int total_blocks = 2 * num_k_heads + num_v_heads + 1;
    const int threads = head_dim;
    ssm_pre_conv_fused_kernel<<<total_blocks, threads, threads * sizeof(float), stream>>>(
        x, conv_w, conv_state, y, alpha, beta, dt_bias, ssm_a, gate_out, beta_out, q, k, v,
        num_k_heads, num_v_heads, head_dim, key_dim, value_dim, d_conv, conv_channels, eps);
}

// ============================================================================
// Kernel 5: Gated Delta Net AR (core SSM recurrence)
//   One block per V-head, each thread handles one column of S matrix
// ============================================================================
__global__ void ssm_gated_delta_net_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                           const float* __restrict__ v,
                                           const float* __restrict__ gate,
                                           const float* __restrict__ beta,
                                           float* __restrict__ ssm_state,
                                           float* __restrict__ output, int seq_len, int head_k_dim,
                                           int head_v_dim, int num_k_heads, int num_v_heads) {
    int hv = blockIdx.x;
    if (hv >= num_v_heads)
        return;

    int tid = threadIdx.x;
    if (tid >= head_v_dim)
        return;

    extern __shared__ float smem[];
    float* smem_q_h = smem;
    float* smem_k_h = smem + head_k_dim;

    // K 头到 V 头的映射: 与 llama.cpp 的 ggml_repeat 平铺一致 (取模), 不是按组切块。
    int hk = hv % num_k_heads;

    float* S = ssm_state + hv * head_v_dim * head_v_dim;
    float scale = rsqrtf(static_cast<float>(head_k_dim));

    int max_active_j = head_k_dim;
    if (head_v_dim < head_k_dim)
        max_active_j = head_v_dim;

    for (int s = 0; s < seq_len; ++s) {
        const float* k_h_global = k + s * num_k_heads * head_k_dim + hk * head_k_dim;
        const float* q_h_global = q + s * num_k_heads * head_k_dim + hk * head_k_dim;
        const float* v_h = v + s * num_v_heads * head_v_dim + hv * head_v_dim;
        float* out_h = output + s * num_v_heads * head_v_dim + hv * head_v_dim;
        float g = expf(gate[s * num_v_heads + hv]);
        float b = beta[s * num_v_heads + hv];

        for (int i = tid; i < head_k_dim; i += blockDim.x) {
            smem_k_h[i] = k_h_global[i];
            smem_q_h[i] = q_h_global[i];
        }
        __syncthreads();

        // The j-loops walk the state column with a 512 B stride, one dependent
        // 128 B warp load per iteration. Only 32 lanes x 1 load are in flight per
        // warp and the block owns nothing else, so at DRAM latency the kernel is
        // latency-bound: measured 2.3 ms/layer in-situ (48 layers = 110 ms/token)
        // versus 0.04 ms when the same state stays L2-resident in the bench.
        // Unrolling keeps the exact accumulation order (still `sum += ...`) but
        // lets the compiler issue four loads before the first add, quadrupling
        // the in-flight bytes per warp.
#pragma unroll 4
        for (int j = 0; j < max_active_j; ++j) {
            S[j * head_v_dim + tid] *= g;
        }

        float sum = 0.0f;
#pragma unroll 4
        for (int j = 0; j < head_k_dim; ++j) {
            sum += S[j * head_v_dim + tid] * smem_k_h[j];
        }
        float delta_val = (v_h[tid] - sum) * b;

#pragma unroll 4
        for (int j = 0; j < max_active_j; ++j) {
            S[j * head_v_dim + tid] += smem_k_h[j] * delta_val;
        }

        float sum2 = 0.0f;
#pragma unroll 4
        for (int j = 0; j < head_k_dim; ++j) {
            sum2 += S[j * head_v_dim + tid] * smem_q_h[j];
        }
        out_h[tid] = sum2 * scale;

        // 尾屏障: 下一次迭代会覆写 smem_k_h / smem_q_h。没有它, 先跑完的线程
        // 会在其他线程仍读取第 s 步的 q/k 时写入第 s+1 步的值 —— seq_len > 1
        // (prefill) 时是读写竞争, 使 GDN 输出逐次运行不一致。
        __syncthreads();
    }
}

// ============================================================================
// Kernel 5b: Gated Delta Net with the per-head state slice staged in shared
//   memory. Same math and accumulation order as kernel 5, but the 128x128
//   state is loaded once, updated in shared memory across all seq_len steps,
//   and written back once. Kernel 5 re-reads the whole slice from global
//   memory on every step (scale/sum/update/sum2 = ~6 slice-reads-and-writes
//   per step), which is the in-situ prefill bottleneck: with 48 layers the state
//   no longer stays L2-resident, so those reads fall back to host memory and
//   the whole layer costs ~200 ms at seq_len=81. Staging the slice removes
//   that per-step traffic; only 1 read + 1 write of the slice remain.
// ============================================================================
__global__ void ssm_gated_delta_net_smem_kernel(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ gate, const float* __restrict__ beta, float* __restrict__ ssm_state,
    float* __restrict__ output, int seq_len, int head_k_dim, int head_v_dim, int num_k_heads,
    int num_v_heads) {
    int hv = blockIdx.x;
    if (hv >= num_v_heads)
        return;

    int tid = threadIdx.x;
    if (tid >= head_v_dim)
        return;

    extern __shared__ float smem[];
    const int state_elems = head_v_dim * head_v_dim;
    float* smem_S = smem;                     // state_elems (head_v_dim x head_v_dim)
    float* smem_q_h = smem + state_elems;     // head_k_dim
    float* smem_k_h = smem_q_h + head_k_dim;  // head_k_dim

    int hk = hv % num_k_heads;
    float* S = ssm_state + (size_t)hv * state_elems;
    float scale = rsqrtf(static_cast<float>(head_k_dim));

    // Stage the persistent per-head state slice in shared memory once.
    for (int idx = tid; idx < state_elems; idx += blockDim.x)
        smem_S[idx] = S[idx];
    __syncthreads();

    for (int s = 0; s < seq_len; ++s) {
        const float* k_h_global = k + s * num_k_heads * head_k_dim + hk * head_k_dim;
        const float* q_h_global = q + s * num_k_heads * head_k_dim + hk * head_k_dim;
        const float* v_h = v + s * num_v_heads * head_v_dim + hv * head_v_dim;
        float* out_h = output + s * num_v_heads * head_v_dim + hv * head_v_dim;
        float g = expf(gate[s * num_v_heads + hv]);
        float b = beta[s * num_v_heads + hv];

        for (int i = tid; i < head_k_dim; i += blockDim.x) {
            smem_k_h[i] = k_h_global[i];
            smem_q_h[i] = q_h_global[i];
        }
        __syncthreads();

#pragma unroll 4
        for (int j = 0; j < head_k_dim; ++j)
            smem_S[j * head_v_dim + tid] *= g;

        float sum = 0.0f;
#pragma unroll 4
        for (int j = 0; j < head_k_dim; ++j)
            sum += smem_S[j * head_v_dim + tid] * smem_k_h[j];
        float delta_val = (v_h[tid] - sum) * b;

#pragma unroll 4
        for (int j = 0; j < head_k_dim; ++j)
            smem_S[j * head_v_dim + tid] += smem_k_h[j] * delta_val;

        float sum2 = 0.0f;
#pragma unroll 4
        for (int j = 0; j < head_k_dim; ++j)
            sum2 += smem_S[j * head_v_dim + tid] * smem_q_h[j];
        out_h[tid] = sum2 * scale;

        __syncthreads();
    }

    // Write the updated state slice back once.
    for (int idx = tid; idx < state_elems; idx += blockDim.x)
        S[idx] = smem_S[idx];
}

void launch_ssm_gated_delta_net(const float* q, const float* k, const float* v, const float* gate,
                                const float* beta, float* ssm_state, float* output, int seq_len,
                                int head_k_dim, int head_v_dim, int num_k_heads, int num_v_heads,
                                cudaStream_t stream) {
    const int threads = head_v_dim;
    const size_t smem_elems = (size_t)head_v_dim * head_v_dim + 2 * (size_t)head_k_dim;
    int smem_optin_max = 0;
    cudaDeviceGetAttribute(&smem_optin_max, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0);
    // The shared-memory variant assumes a square per-head state slice, which is
    // the case for all current models (head_k_dim == head_v_dim == 128).
    const bool use_smem = (head_k_dim == head_v_dim) &&
                          (std::getenv("FORGE_GDN_NO_SMEM") == nullptr) &&
                          (smem_elems * sizeof(float) <= static_cast<size_t>(smem_optin_max));
    if (use_smem) {
        static bool smem_attr_set = false;
        if (!smem_attr_set) {
            cudaFuncSetAttribute(ssm_gated_delta_net_smem_kernel,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, smem_optin_max);
            smem_attr_set = true;
        }
    }

    auto launch = [&](float* state, float* out) {
        if (use_smem) {
            ssm_gated_delta_net_smem_kernel<<<num_v_heads, threads, smem_elems * sizeof(float),
                                              stream>>>(q, k, v, gate, beta, state, out, seq_len,
                                                        head_k_dim, head_v_dim, num_k_heads,
                                                        num_v_heads);
        } else {
            ssm_gated_delta_net_kernel<<<num_v_heads, threads, 2 * head_k_dim * sizeof(float),
                                         stream>>>(q, k, v, gate, beta, state, out, seq_len,
                                                   head_k_dim, head_v_dim, num_k_heads,
                                                   num_v_heads);
        }
    };

    launch(ssm_state, output);
}

// ============================================================================
// Decode-only GDN + gated-norm fusion. The two standalone kernels write a
// [seq, head] delta tensor and then reduce each head in a separate launch.
// Here each block owns one V head, so the delta stays in registers and reuses
// the GDN q/k shared-memory slice for the same deterministic tree reduction.
// Requires head_k_dim == head_v_dim and a square state slice that fits dynamic
// shared memory; callers fall back to the two-kernel path otherwise.
// ============================================================================
__global__ void ssm_gdn_gated_norm_fused_kernel(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ gate, const float* __restrict__ beta, const float* __restrict__ z,
    const float* __restrict__ norm_w, float* __restrict__ ssm_state, float* __restrict__ output,
    int seq_len, int head_dim, int num_k_heads, int num_v_heads, float eps) {
    const int hv = blockIdx.x;
    if (hv >= num_v_heads)
        return;

    const int tid = threadIdx.x;
    if (tid >= head_dim)
        return;

    extern __shared__ float smem[];
    const int state_elems = head_dim * head_dim;
    float* smem_S = smem;
    float* smem_q_h = smem + state_elems;  // reused as reduction scratch after sum2
    float* smem_k_h = smem_q_h + head_dim;

    const int hk = hv % num_k_heads;
    float* S = ssm_state + (size_t)hv * state_elems;
    const float scale = rsqrtf(static_cast<float>(head_dim));

    for (int idx = tid; idx < state_elems; idx += blockDim.x)
        smem_S[idx] = S[idx];
    __syncthreads();

    for (int s = 0; s < seq_len; ++s) {
        const float* k_h_global = k + s * num_k_heads * head_dim + hk * head_dim;
        const float* q_h_global = q + s * num_k_heads * head_dim + hk * head_dim;
        const float* v_h = v + s * num_v_heads * head_dim + hv * head_dim;
        const float* z_h = z + s * num_v_heads * head_dim + hv * head_dim;
        float* out_h = output + s * num_v_heads * head_dim + hv * head_dim;
        const float g = expf(gate[s * num_v_heads + hv]);
        const float b = beta[s * num_v_heads + hv];

        for (int i = tid; i < head_dim; i += blockDim.x) {
            smem_k_h[i] = k_h_global[i];
            smem_q_h[i] = q_h_global[i];
        }
        __syncthreads();

#pragma unroll 4
        for (int j = 0; j < head_dim; ++j)
            smem_S[j * head_dim + tid] *= g;

        float sum = 0.0f;
#pragma unroll 4
        for (int j = 0; j < head_dim; ++j)
            sum += smem_S[j * head_dim + tid] * smem_k_h[j];
        const float delta_val = (v_h[tid] - sum) * b;

#pragma unroll 4
        for (int j = 0; j < head_dim; ++j)
            smem_S[j * head_dim + tid] += smem_k_h[j] * delta_val;

        float sum2 = 0.0f;
#pragma unroll 4
        for (int j = 0; j < head_dim; ++j)
            sum2 += smem_S[j * head_dim + tid] * smem_q_h[j];
        const float delta = sum2 * scale;

        // Every thread reads all of smem_q_h in sum2. Wait before reusing it
        // as the gated-norm reduction scratch.
        __syncthreads();
        smem_q_h[tid] = delta * delta;
        __syncthreads();
        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (tid < stride)
                smem_q_h[tid] += smem_q_h[tid + stride];
            __syncthreads();
        }
        const float inv_rms = rsqrtf(smem_q_h[0] / head_dim + eps);
        const float zv = z_h[tid];
        const float gz = zv / (1.0f + expf(-zv));
        out_h[tid] = delta * inv_rms * norm_w[tid] * gz;
        __syncthreads();
    }

    for (int idx = tid; idx < state_elems; idx += blockDim.x)
        S[idx] = smem_S[idx];
}

void launch_ssm_gated_delta_norm_fused(const float* q, const float* k, const float* v,
                                       const float* gate, const float* beta, const float* z,
                                       const float* norm_w, float* ssm_state, float* output,
                                       int seq_len, int head_k_dim, int head_v_dim, int num_k_heads,
                                       int num_v_heads, float eps, cudaStream_t stream,
                                       bool* supported) {
    const bool ok = head_k_dim == head_v_dim && head_v_dim <= 128 && num_v_heads > 0;
    if (supported)
        *supported = ok;
    if (!ok)
        return;

    const size_t smem_elems = (size_t)head_v_dim * head_v_dim + 2 * (size_t)head_v_dim;
    int smem_optin_max = 0;
    cudaDeviceGetAttribute(&smem_optin_max, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0);
    if (smem_elems * sizeof(float) > static_cast<size_t>(smem_optin_max)) {
        if (supported)
            *supported = false;
        return;
    }
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(ssm_gdn_gated_norm_fused_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, smem_optin_max);
        attr_set = true;
    }
    ssm_gdn_gated_norm_fused_kernel<<<num_v_heads, head_v_dim, smem_elems * sizeof(float),
                                      stream>>>(q, k, v, gate, beta, z, norm_w, ssm_state, output,
                                                seq_len, head_v_dim, num_k_heads, num_v_heads, eps);
}

// ============================================================================
// Kernel 6: SSM Gated Norm
//   Per-head RMSNorm on delta_out, then multiply by SiLU(z)
// ============================================================================
__global__ void ssm_gated_norm_kernel(float* __restrict__ delta_out, const float* __restrict__ z,
                                      const float* __restrict__ norm_w, int seq_len, int head_v_dim,
                                      int num_v_heads, float eps, bool sigmoid_gate) {
    int head_idx = blockIdx.x;
    int total_heads = seq_len * num_v_heads;
    if (head_idx >= total_heads)
        return;

    int s = head_idx / num_v_heads;
    int hv = head_idx % num_v_heads;

    float* out_head = delta_out + s * num_v_heads * head_v_dim + hv * head_v_dim;
    const float* z_head = z + s * num_v_heads * head_v_dim + hv * head_v_dim;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < head_v_dim; i += blockDim.x) {
        sum_sq += out_head[i] * out_head[i];
    }

    // 确定性块内归约: 原来的 atomicAdd 累加顺序随 warp 调度变化, 同一输入
    // 逐次运行会得到不同的 RMS, 与 per_head_l2norm 同源问题。改用树形折半,
    // 累加顺序固定, 运行间完全可复现。
    extern __shared__ float red[];
    red[threadIdx.x] = sum_sq;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            red[threadIdx.x] += red[threadIdx.x + stride];
        }
        __syncthreads();
    }

    float inv_rms = rsqrtf(red[0] / head_v_dim + eps);

    for (int i = threadIdx.x; i < head_v_dim; i += blockDim.x) {
        const float sig = 1.0f / (1.0f + expf(-z_head[i]));
        const float gz = sigmoid_gate ? sig : z_head[i] * sig;
        out_head[i] = out_head[i] * inv_rms * norm_w[i] * gz;
    }
}

void launch_ssm_gated_norm(float* delta_out, const float* z, const float* norm_w, int seq_len,
                           int head_v_dim, int num_v_heads, float eps, cudaStream_t stream,
                           bool sigmoid_gate) {
    int total_heads = seq_len * num_v_heads;
    int threads = std::min(head_v_dim, 1024);
    ssm_gated_norm_kernel<<<total_heads, threads, threads * sizeof(float), stream>>>(
        delta_out, z, norm_w, seq_len, head_v_dim, num_v_heads, eps, sigmoid_gate);
}

// ============================================================================
// Graph-typed variants (dst injection has ONE planned output per node, so the
// multi-output kernels above get part variants, and the in-place kernels get
// out variants that read a separate planned input buffer).
// ============================================================================

// SSM Preprocess, one output per launch: part 0 = gate (softplus path),
// part 1 = beta (sigmoid path).
__global__ void ssm_preprocess_part_kernel(const float* __restrict__ alpha,
                                           const float* __restrict__ beta,
                                           const float* __restrict__ dt_bias,
                                           const float* __restrict__ ssm_a, float* __restrict__ out,
                                           int seq_len, int num_v_heads, int part) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq_len * num_v_heads;
    if (idx >= total)
        return;

    int s = idx / num_v_heads;
    int j = idx % num_v_heads;

    if (part == 0) {
        // alpha: softplus(alpha + dt_bias) * ssm_a
        float t = alpha[s * num_v_heads + j] + dt_bias[j];
        t = logf(1.0f + expf(t));
        out[idx] = t * ssm_a[j];
    } else {
        // beta: sigmoid
        out[idx] = 1.0f / (1.0f + expf(-beta[s * num_v_heads + j]));
    }
}

void launch_ssm_preprocess_part(const float* alpha, const float* beta, const float* dt_bias,
                                const float* ssm_a, float* out, int seq_len, int num_v_heads,
                                int part, cudaStream_t stream) {
    int total = seq_len * num_v_heads;
    if (total <= 0)
        return;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    ssm_preprocess_part_kernel<<<blocks, threads, 0, stream>>>(alpha, beta, dt_bias, ssm_a, out,
                                                               seq_len, num_v_heads, part);
}

// SSM SiLU + one slice per launch: part 0 = q [key_dim], 1 = k [key_dim],
// 2 = v [value_dim]. conv row layout is [q | k | v].
__global__ void ssm_silu_split_part_kernel(const float* __restrict__ conv_out,
                                           float* __restrict__ out, int seq_len, int key_dim,
                                           int value_dim, int part) {
    const int conv_channels = 2 * key_dim + value_dim;
    const int width = (part == 2) ? value_dim : key_dim;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq_len * width;
    if (idx >= total)
        return;

    int s = idx / width;
    int i = idx % width;
    int c = (part == 0) ? i : (part == 1) ? key_dim + i : 2 * key_dim + i;

    float x = conv_out[s * conv_channels + c];
    out[idx] = x / (1.0f + expf(-x));
}

void launch_ssm_silu_split_part(const float* conv_out, float* out, int seq_len, int key_dim,
                                int value_dim, int part, cudaStream_t stream) {
    const int width = (part == 2) ? value_dim : key_dim;
    int total = seq_len * width;
    if (total <= 0)
        return;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    ssm_silu_split_part_kernel<<<blocks, threads, 0, stream>>>(conv_out, out, seq_len, key_dim,
                                                               value_dim, part);
}

// Per-head L2 norm, out-of-place: out = l2norm(in) per (seq, head) slice.
__global__ void ssm_per_head_l2norm_out_kernel(const float* __restrict__ in,
                                               float* __restrict__ out, int seq_len, int num_heads,
                                               int head_dim, float eps) {
    int head_idx = blockIdx.x;
    int total_heads = seq_len * num_heads;
    if (head_idx >= total_heads)
        return;

    int s = head_idx / num_heads;
    int h = head_idx % num_heads;
    const float* in_head = in + s * num_heads * head_dim + h * head_dim;
    float* out_head = out + s * num_heads * head_dim + h * head_dim;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        sum_sq += in_head[i] * in_head[i];
    }

    // 与 ssm_per_head_l2norm_kernel 相同的确定性树形折半归约（运行间可复现）。
    extern __shared__ float red[];
    red[threadIdx.x] = sum_sq;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            red[threadIdx.x] += red[threadIdx.x + stride];
        }
        __syncthreads();
    }

    float inv_rms = rsqrtf(red[0] + eps);

    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        out_head[i] = in_head[i] * inv_rms;
    }
}

void launch_ssm_per_head_l2norm_out(const float* in, float* out, int seq_len, int num_heads,
                                    int head_dim, float eps, cudaStream_t stream) {
    int total_heads = seq_len * num_heads;
    if (total_heads <= 0)
        return;
    int threads = std::min(head_dim, 1024);
    ssm_per_head_l2norm_out_kernel<<<total_heads, threads, threads * sizeof(float), stream>>>(
        in, out, seq_len, num_heads, head_dim, eps);
}

// Gated norm, out-of-place: out = l2norm_per_head(in) * norm_w * silu(z).
__global__ void ssm_gated_norm_out_kernel(const float* __restrict__ delta_in,
                                          const float* __restrict__ z,
                                          const float* __restrict__ norm_w, float* __restrict__ out,
                                          int seq_len, int head_v_dim, int num_v_heads, float eps) {
    int head_idx = blockIdx.x;
    int total_heads = seq_len * num_v_heads;
    if (head_idx >= total_heads)
        return;

    int s = head_idx / num_v_heads;
    int hv = head_idx % num_v_heads;

    const float* in_head = delta_in + s * num_v_heads * head_v_dim + hv * head_v_dim;
    const float* z_head = z + s * num_v_heads * head_v_dim + hv * head_v_dim;
    float* out_head = out + s * num_v_heads * head_v_dim + hv * head_v_dim;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < head_v_dim; i += blockDim.x) {
        sum_sq += in_head[i] * in_head[i];
    }

    // 与 ssm_gated_norm_kernel 相同的确定性树形折半归约。
    extern __shared__ float red[];
    red[threadIdx.x] = sum_sq;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            red[threadIdx.x] += red[threadIdx.x + stride];
        }
        __syncthreads();
    }

    float inv_rms = rsqrtf(red[0] / head_v_dim + eps);

    for (int i = threadIdx.x; i < head_v_dim; i += blockDim.x) {
        float gz = z_head[i] / (1.0f + expf(-z_head[i]));
        out_head[i] = in_head[i] * inv_rms * norm_w[i] * gz;
    }
}

void launch_ssm_gated_norm_out(const float* delta_in, const float* z, const float* norm_w,
                               float* out, int seq_len, int head_v_dim, int num_v_heads, float eps,
                               cudaStream_t stream) {
    int total_heads = seq_len * num_v_heads;
    if (total_heads <= 0)
        return;
    int threads = std::min(head_v_dim, 1024);
    ssm_gated_norm_out_kernel<<<total_heads, threads, threads * sizeof(float), stream>>>(
        delta_in, z, norm_w, out, seq_len, head_v_dim, num_v_heads, eps);
}

// ============================================================================
// LFM2 shortconv: split the fused in_proj output [T, 3H] (chunks b|c|x) into
//   bx[s,c]   = b[s,c] * x[s,c]   (conv input)
//   gate[s,c] = c[s,c]            (post-conv gate)
// in a single pass (llama.cpp lfm2.cpp build_shortconv_block).
// ============================================================================
__global__ void lfm2_bcx_split_kernel(const float* __restrict__ bcx, float* __restrict__ bx,
                                      float* __restrict__ gate, int seq_len, int hidden) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq_len * hidden;
    if (idx >= total)
        return;

    int row = (idx / hidden) * 3 * hidden;
    int c = idx % hidden;
    bx[idx] = bcx[row + c] * bcx[row + 2 * hidden + c];
    gate[idx] = bcx[row + hidden + c];
}

void launch_lfm2_bcx_split(const float* bcx, float* bx, float* gate, int seq_len, int hidden,
                           cudaStream_t stream) {
    int total = seq_len * hidden;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    lfm2_bcx_split_kernel<<<blocks, threads, 0, stream>>>(bcx, bx, gate, seq_len, hidden);
}

}  // namespace cuda
}  // namespace forge
