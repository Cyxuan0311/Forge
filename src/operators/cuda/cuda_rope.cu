#include <cmath>

#include "cuda_rope.h"
#include "forge/cuda_stream_route.h"  // CUDA Graph capture stream routing

namespace forge {
namespace cuda {

__global__ void rope_q_kernel(const float* x, float* x_out, int seq_len, int num_heads,
                              int head_dim, int64_t pos, float theta,
                              const int64_t* dev_pos = nullptr) {
    // CUDA Graph capture: when dev_pos is set the true position is loaded from
    // the device-side dynamic param buffer (dev_dyn[0]) so replay tracks the
    // per-step position without re-issuing kernel params.
    if (dev_pos)
        pos = *dev_pos;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq_len * num_heads * head_dim;
    if (idx >= total)
        return;

    int d = idx % head_dim;
    int half_dim = head_dim / 2;
    if (d >= half_dim)
        return;

    int h = (idx / head_dim) % num_heads;
    int s = idx / (num_heads * head_dim);

    float freq = 1.0f / powf(theta, (2.0f * d) / head_dim);
    float angle = (pos + s) * freq;
    float cos_a = cosf(angle);
    float sin_a = sinf(angle);

    int i0 = idx;
    int i1 = s * num_heads * head_dim + h * head_dim + d + half_dim;

    float x0 = x[i0], x1 = x[i1];
    x_out[i0] = x0 * cos_a - x1 * sin_a;
    x_out[i1] = x0 * sin_a + x1 * cos_a;
}

void launch_rope_fp32(const float* q, const float* k, float* q_out, float* k_out, int num_heads,
                      int head_dim, int seq_len, int64_t pos, float theta, cudaStream_t stream) {
    int q_total = seq_len * num_heads * head_dim;
    int threads = 256;
    int blocks = (q_total + threads - 1) / threads;
    rope_q_kernel<<<blocks, threads, 0, stream>>>(q, q_out, seq_len, num_heads, head_dim, pos,
                                                  theta);

    int k_total = seq_len * num_heads * head_dim;
    blocks = (k_total + threads - 1) / threads;
    rope_q_kernel<<<blocks, threads, 0, stream>>>(k, k_out, seq_len, num_heads, head_dim, pos,
                                                  theta);
}

void launch_rope_gqa(const float* q, const float* k, float* q_out, float* k_out, int num_q_heads,
                     int num_kv_heads, int head_dim, int seq_len, int64_t pos, float theta,
                     cudaStream_t stream) {
    int threads = 256;

    int q_total = seq_len * num_q_heads * head_dim;
    int q_blocks = (q_total + threads - 1) / threads;
    if (q_total > 0)
        rope_q_kernel<<<q_blocks, threads, 0, stream>>>(q, q_out, seq_len, num_q_heads, head_dim,
                                                        pos, theta);

    int k_total = seq_len * num_kv_heads * head_dim;
    int k_blocks = (k_total + threads - 1) / threads;
    if (k_total > 0)
        rope_q_kernel<<<k_blocks, threads, 0, stream>>>(k, k_out, seq_len, num_kv_heads, head_dim,
                                                        pos, theta);
}

// Graph-capture variant (dev_pos non-null): the position comes from the
// device-side dynamic param buffer so a replaying CUDA Graph tracks per-step
// positions. Guards skip the zero-length side instead of launching a
// 0-block grid (cudaErrorInvalidConfiguration would poison the capture).
void launch_rope_gqa(const float* q, const float* k, float* q_out, float* k_out, int num_q_heads,
                     int num_kv_heads, int head_dim, int seq_len, int64_t pos, float theta,
                     cudaStream_t stream, const int64_t* dev_pos) {
    int threads = 256;

    int q_total = seq_len * num_q_heads * head_dim;
    if (q_total > 0) {
        int q_blocks = (q_total + threads - 1) / threads;
        rope_q_kernel<<<q_blocks, threads, 0, stream>>>(q, q_out, seq_len, num_q_heads, head_dim,
                                                        pos, theta, dev_pos);
    }

    int k_total = seq_len * num_kv_heads * head_dim;
    if (k_total > 0) {
        int k_blocks = (k_total + threads - 1) / threads;
        rope_q_kernel<<<k_blocks, threads, 0, stream>>>(k, k_out, seq_len, num_kv_heads, head_dim,
                                                        pos, theta, dev_pos);
    }
}

// Interleaved variant (llama.cpp GGML_ROPE_TYPE_NORMAL, e.g. nanbeige):
// rotate consecutive pairs (x[2j], x[2j+1]) with freq theta^(-2j/head_dim).
__global__ void rope_q_interleaved_kernel(const float* x, float* x_out, int seq_len, int num_heads,
                                          int head_dim, int64_t pos, float theta,
                                          const int64_t* dev_pos = nullptr) {
    if (dev_pos)
        pos = *dev_pos;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq_len * num_heads * head_dim;
    if (idx >= total)
        return;

    int d = idx % head_dim;
    if (d & 1)
        return;  // one thread per pair (even element)
    int h = (idx / head_dim) % num_heads;
    int s = idx / (num_heads * head_dim);

    float freq = powf(theta, -static_cast<float>(d) / head_dim);
    float angle = (pos + s) * freq;
    float c = cosf(angle);
    float sn = sinf(angle);

    int i0 = s * num_heads * head_dim + h * head_dim + d;
    int i1 = i0 + 1;
    float x0 = x[i0], x1 = x[i1];
    x_out[i0] = x0 * c - x1 * sn;
    x_out[i1] = x0 * sn + x1 * c;
}

void launch_rope_gqa_interleaved(const float* q, const float* k, float* q_out, float* k_out,
                                 int num_q_heads, int num_kv_heads, int head_dim, int seq_len,
                                 int64_t pos, float theta, cudaStream_t stream,
                                 const int64_t* dev_pos) {
    int threads = 256;

    int q_total = seq_len * num_q_heads * head_dim;
    if (q_total > 0) {
        int q_blocks = (q_total + threads - 1) / threads;
        rope_q_interleaved_kernel<<<q_blocks, threads, 0, stream>>>(q, q_out, seq_len, num_q_heads,
                                                                    head_dim, pos, theta, dev_pos);
    }

    int k_total = seq_len * num_kv_heads * head_dim;
    if (k_total > 0) {
        int k_blocks = (k_total + threads - 1) / threads;
        rope_q_interleaved_kernel<<<k_blocks, threads, 0, stream>>>(k, k_out, seq_len, num_kv_heads,
                                                                    head_dim, pos, theta, dev_pos);
    }
}

// Partial-rotary variant (Qwen3.5 / partial-rot MRoPE): only the first n_rot
// dims rotate (rotate-half pairs within n_rot), dims [n_rot, head_dim) pass
// through. n_rot == head_dim degenerates to the full kernel above. The thread
// layout enumerates work items per head (n_half rotate pairs + passthrough
// copies) instead of head_dim slots, so nothing is left unwritten.
__global__ void rope_q_partial_kernel(const float* x, float* x_out, int seq_len, int num_heads,
                                      int head_dim, int n_rot, int64_t pos, float theta,
                                      const int64_t* dev_pos = nullptr) {
    if (dev_pos)
        pos = *dev_pos;
    const int n_half = n_rot / 2;
    const int per_head_work = n_half + (head_dim - n_rot);
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq_len * num_heads * per_head_work;
    if (idx >= total)
        return;

    int d = idx % per_head_work;
    int h = (idx / per_head_work) % num_heads;
    int s = idx / (per_head_work * num_heads);

    int base = s * num_heads * head_dim + h * head_dim;
    int64_t p = pos + s;

    if (d < n_half) {
        float freq = 1.0f / powf(theta, (2.0f * d) / n_rot);
        float angle = p * freq;
        float cos_a = cosf(angle);
        float sin_a = sinf(angle);
        int i0 = base + d;
        int i1 = base + d + n_half;
        float x0 = x[i0], x1 = x[i1];
        x_out[i0] = x0 * cos_a - x1 * sin_a;
        x_out[i1] = x0 * sin_a + x1 * cos_a;
    } else {
        int pass_idx = base + n_rot + (d - n_half);
        x_out[pass_idx] = x[pass_idx];
    }
}

void launch_rope_gqa_partial(const float* q, const float* k, float* q_out, float* k_out,
                             int num_q_heads, int num_kv_heads, int head_dim, int n_rot,
                             int seq_len, int64_t pos, float theta, cudaStream_t stream,
                             const int64_t* dev_pos) {
    int threads = 256;
    const int n_half = n_rot / 2;
    const int per_head_work = n_half + (head_dim - n_rot);

    int q_work = seq_len * num_q_heads * per_head_work;
    if (q_work > 0) {
        int q_blocks = (q_work + threads - 1) / threads;
        rope_q_partial_kernel<<<q_blocks, threads, 0, stream>>>(
            q, q_out, seq_len, num_q_heads, head_dim, n_rot, pos, theta, dev_pos);
    }

    int k_work = seq_len * num_kv_heads * per_head_work;
    if (k_work > 0) {
        int k_blocks = (k_work + threads - 1) / threads;
        rope_q_partial_kernel<<<k_blocks, threads, 0, stream>>>(
            k, k_out, seq_len, num_kv_heads, head_dim, n_rot, pos, theta, dev_pos);
    }
}

// YaRN: theta = pos * inv_freq * pair_scale[d], cos/sin 乘 mscale。
// 逐位镜像 ggml rope_yarn() 的角度与幅值 (pair_scale 来自 host 侧 corr-dims 表)。
__global__ void rope_yarn_kernel(const float* x, float* x_out, int seq_len, int num_heads,
                                 int head_dim, int64_t pos, float theta,
                                 const float* __restrict__ pair_scale, float mscale) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq_len * num_heads * head_dim;
    if (idx >= total)
        return;

    int d = idx % head_dim;
    int half_dim = head_dim / 2;
    if (d >= half_dim)
        return;

    int h = (idx / head_dim) % num_heads;
    int s = idx / (num_heads * head_dim);

    float inv_freq = 1.0f / powf(theta, (2.0f * d) / head_dim);
    float angle = (pos + s) * inv_freq * pair_scale[d];
    float cos_a = cosf(angle) * mscale;
    float sin_a = sinf(angle) * mscale;

    int i0 = idx;
    int i1 = s * num_heads * head_dim + h * head_dim + d + half_dim;

    float x0 = x[i0], x1 = x[i1];
    x_out[i0] = x0 * cos_a - x1 * sin_a;
    x_out[i1] = x0 * sin_a + x1 * cos_a;
}

void launch_rope_gqa_yarn(const float* q, const float* k, float* q_out, float* k_out,
                          int num_q_heads, int num_kv_heads, int head_dim, int seq_len, int64_t pos,
                          float theta, const float* pair_scale, float mscale, cudaStream_t stream) {
    int threads = 256;

    int q_total = seq_len * num_q_heads * head_dim;
    int q_blocks = (q_total + threads - 1) / threads;
    rope_yarn_kernel<<<q_blocks, threads, 0, stream>>>(q, q_out, seq_len, num_q_heads, head_dim,
                                                       pos, theta, pair_scale, mscale);

    int k_total = seq_len * num_kv_heads * head_dim;
    int k_blocks = (k_total + threads - 1) / threads;
    rope_yarn_kernel<<<k_blocks, threads, 0, stream>>>(k, k_out, seq_len, num_kv_heads, head_dim,
                                                       pos, theta, pair_scale, mscale);
}

// YaRN row-batched variant: per-row positions from a device array (batch decode
// / CUDA Graph capture). Math identical to rope_yarn_kernel with (pos+s) →
// row_pos, launched over [rows, heads*head_dim] flat tensors. Stream is routed
// for graph capture.
__global__ void rope_yarn_rows_kernel(const float* x, float* x_out, int rows, int num_heads,
                                      int head_dim, float theta,
                                      const float* __restrict__ pair_scale, float mscale,
                                      const int64_t* __restrict__ dev_positions) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * num_heads * head_dim;
    if (idx >= total)
        return;

    int d = idx % head_dim;
    int half_dim = head_dim / 2;
    if (d >= half_dim)
        return;

    int h = (idx / head_dim) % num_heads;
    int row = idx / (num_heads * head_dim);

    float inv_freq = 1.0f / powf(theta, (2.0f * d) / head_dim);
    float angle = (float)dev_positions[row] * inv_freq * pair_scale[d];
    float cos_a = cosf(angle) * mscale;
    float sin_a = sinf(angle) * mscale;

    int i0 = idx;
    int i1 = row * num_heads * head_dim + h * head_dim + d + half_dim;

    float x0 = x[i0], x1 = x[i1];
    x_out[i0] = x0 * cos_a - x1 * sin_a;
    x_out[i1] = x0 * sin_a + x1 * cos_a;
}

void launch_rope_gqa_yarn_rows(const float* q, const float* k, float* q_out, float* k_out,
                               int num_q_heads, int num_kv_heads, int head_dim, int rows,
                               float theta, const float* pair_scale, float mscale,
                               const int64_t* dev_positions, cudaStream_t stream) {
    stream = ::forge::cuda::route(stream);  // CUDA Graph capture routing
    int threads = 256;

    int q_total = rows * num_q_heads * head_dim;
    if (q_total > 0) {
        int q_blocks = (q_total + threads - 1) / threads;
        rope_yarn_rows_kernel<<<q_blocks, threads, 0, stream>>>(
            q, q_out, rows, num_q_heads, head_dim, theta, pair_scale, mscale, dev_positions);
    }

    int k_total = rows * num_kv_heads * head_dim;
    if (k_total > 0) {
        int k_blocks = (k_total + threads - 1) / threads;
        rope_yarn_rows_kernel<<<k_blocks, threads, 0, stream>>>(
            k, k_out, rows, num_kv_heads, head_dim, theta, pair_scale, mscale, dev_positions);
    }
}

__global__ void expand_kv_kernel(const float* kv, float* out, int seq_len, int num_heads,
                                 int num_kv_heads, int head_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq_len * num_heads * head_dim;
    if (idx >= total)
        return;

    int d = idx % head_dim;
    int h = (idx / head_dim) % num_heads;
    int s = idx / (num_heads * head_dim);

    int kv_groups = num_heads / num_kv_heads;
    int kv_h = h / kv_groups;

    int src_idx = s * num_kv_heads * head_dim + kv_h * head_dim + d;
    out[idx] = kv[src_idx];
}

void launch_expand_kv(const float* kv, float* out, int seq_len, int num_heads, int num_kv_heads,
                      int head_dim, cudaStream_t stream) {
    int total = seq_len * num_heads * head_dim;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    expand_kv_kernel<<<blocks, threads, 0, stream>>>(kv, out, seq_len, num_heads, num_kv_heads,
                                                     head_dim);
}

// MRoPE (Qwen3-VL): head_dim split into three equal sections; each section's
// rotation pairs use a distinct positional coordinate (t, h, w). For the
// text-degenerate case (t = h = w = pos) this matches the imperative engine's
// single-position MRoPE. `pos3` (device [3] int64) supplies true t/h/w when
// available; `dev_pos` (device int64) drives the per-step position under
// CUDA-graph capture replay.
__global__ void rope_mrope_kernel(const float* x, float* x_out, int seq_len, int num_heads,
                                  int head_dim, int n_rot, int64_t pos, float theta,
                                  const int64_t* dev_pos, const int64_t* pos3) {
    int64_t p = pos;
    if (dev_pos)
        p = *dev_pos;
    int64_t pt = p, ph = p, pw = p;
    if (pos3) {
        pt = pos3[0];
        ph = pos3[1];
        pw = pos3[2];
    }
    const int n_half = n_rot / 2;
    const int per_head_work = n_half + (head_dim - n_rot);
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq_len * num_heads * per_head_work;
    if (idx >= total)
        return;

    int d = idx % per_head_work;
    int h = (idx / per_head_work) % num_heads;
    int s = idx / (per_head_work * num_heads);

    int base = s * num_heads * head_dim + h * head_dim;
    int64_t p_d;
    if (d < n_half) {
        // Three equal sections over the [0, n_rot/2) rotation pairs.
        if (d < n_rot / 6)
            p_d = pt;
        else if (d < n_rot / 3)
            p_d = ph;
        else
            p_d = pw;
        float freq = 1.0f / powf(theta, (2.0f * d) / n_rot);
        float angle = (p_d + s) * freq;
        float cos_a = cosf(angle);
        float sin_a = sinf(angle);
        int i0 = base + d;
        int i1 = base + d + n_half;
        float x0 = x[i0], x1 = x[i1];
        x_out[i0] = x0 * cos_a - x1 * sin_a;
        x_out[i1] = x0 * sin_a + x1 * cos_a;
    } else {
        int pass_idx = base + n_rot + (d - n_half);
        x_out[pass_idx] = x[pass_idx];
    }
}

void launch_rope_mrope(const float* x, float* x_out, int num_heads, int head_dim, int n_rot,
                       int seq_len, int64_t pos, float theta, cudaStream_t stream,
                       const int64_t* dev_pos, const int64_t* pos3) {
    int threads = 256;
    const int n_half = n_rot / 2;
    const int per_head_work = n_half + (head_dim - n_rot);
    int work = seq_len * num_heads * per_head_work;
    if (work > 0) {
        int blocks = (work + threads - 1) / threads;
        rope_mrope_kernel<<<blocks, threads, 0, stream>>>(x, x_out, seq_len, num_heads, head_dim,
                                                          n_rot, pos, theta, dev_pos, pos3);
    }
}

// Vision MRoPE: unlike the text kernel above there is no `+s` accumulation and
// the section layout is quarters of head_dim with n_dims = head_dim/2 pairs.
// One thread handles one rotation pair, so in-place is safe (both elements are
// read before either is written).
__global__ void rope_mrope_vision_kernel(const float* x, float* x_out, int seq_len, int num_heads,
                                         int head_dim, const int32_t* positions, float theta) {
    const int n_dims = head_dim / 2;
    const int section_dim = head_dim / 4;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq_len * num_heads * n_dims;
    if (idx >= total)
        return;

    int d = idx % n_dims;
    int h = (idx / n_dims) % num_heads;
    int s = idx / (n_dims * num_heads);

    // Section 0 (row/height) and section 1 (column/width) only; ggml never reads
    // sections 2/3 in the vision rotary layout.
    int sector = d / section_dim;
    float pos = static_cast<float>(positions[s * 4 + sector]);
    float freq = powf(theta, -2.0f * static_cast<float>(d % section_dim) / n_dims);
    float angle = pos * freq;
    float cos_a = cosf(angle);
    float sin_a = sinf(angle);

    int base = s * num_heads * head_dim + h * head_dim;
    int i0 = base + d;
    int i1 = base + d + n_dims;
    float x0 = x[i0], x1 = x[i1];
    x_out[i0] = x0 * cos_a - x1 * sin_a;
    x_out[i1] = x0 * sin_a + x1 * cos_a;
}

void launch_rope_mrope_vision(const float* x, float* x_out, int num_heads, int head_dim,
                              int seq_len, const int32_t* positions, float theta,
                              cudaStream_t stream) {
    int threads = 256;
    int work = seq_len * num_heads * (head_dim / 2);
    if (work <= 0)
        return;
    int blocks = (work + threads - 1) / threads;
    rope_mrope_vision_kernel<<<blocks, threads, 0, stream>>>(x, x_out, seq_len, num_heads, head_dim,
                                                             positions, theta);
}

// Gemma4-style RoPE: supports freq_factors (proportional RoPE) and q_scale (sqrt(head_dim))
__global__ void rope_gemma4_kernel(
    const float* x, float* x_out, int seq_len, int num_heads, int head_dim, int64_t pos,
    float theta,
    const float* freq_factors,         // nullptr or [head_dim/2] per-dim scale
    float scale,                       // 1.0 for K, sqrt(head_dim) for Q
    const int64_t* dev_pos = nullptr,  // non-null => load pos from device (CUDA Graph capture)
    const int64_t* dev_positions = nullptr)  // non-null => per-token positions (batched decode)
{
    // CUDA Graph capture: when dev_pos is set the true position is loaded from the
    // device-side dynamic param buffer (dev_dyn[0]) so replay tracks the per-step
    // position without re-issuing kernel params.
    // dev_positions goes one step further for real batched decode: every row is a
    // different sequence with its own position, so the position cannot be a
    // scalar at all. (Each row is exactly one token in that mode, i.e. s indexes
    // the row.)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq_len * num_heads * head_dim;
    if (idx >= total)
        return;

    int d = idx % head_dim;
    int half_dim = head_dim / 2;
    if (d >= half_dim)
        return;

    int h = (idx / head_dim) % num_heads;
    int s = idx / (num_heads * head_dim);

    int64_t row_pos = dev_positions ? dev_positions[s] : (dev_pos ? *dev_pos : pos) + s;

    float base_freq = 1.0f / powf(theta, (2.0f * d) / head_dim);
    float freq = freq_factors ? base_freq / freq_factors[d] : base_freq;
    float angle = static_cast<float>(row_pos) * freq;
    float cos_a = cosf(angle);
    float sin_a = sinf(angle);

    int i0 = idx;
    int i1 = s * num_heads * head_dim + h * head_dim + d + half_dim;

    float x0 = x[i0], x1 = x[i1];
    x_out[i0] = (x0 * cos_a - x1 * sin_a) * scale;
    x_out[i1] = (x0 * sin_a + x1 * cos_a) * scale;
}

void launch_rope_gemma4_gqa(const float* q, const float* k, float* q_out, float* k_out,
                            int num_q_heads, int num_kv_heads, int head_dim, int seq_len,
                            int64_t pos, float theta,
                            const float* freq_factors,  // nullptr or [head_dim/2]
                            cudaStream_t stream) {
    int threads = 256;
    float q_scale = sqrtf(static_cast<float>(head_dim));

    int q_total = seq_len * num_q_heads * head_dim;
    int q_blocks = (q_total + threads - 1) / threads;
    rope_gemma4_kernel<<<q_blocks, threads, 0, stream>>>(q, q_out, seq_len, num_q_heads, head_dim,
                                                         pos, theta, freq_factors, q_scale);

    int k_total = seq_len * num_kv_heads * head_dim;
    int k_blocks = (k_total + threads - 1) / threads;
    rope_gemma4_kernel<<<k_blocks, threads, 0, stream>>>(k, k_out, seq_len, num_kv_heads, head_dim,
                                                         pos, theta, freq_factors, 1.0f);
}

// Batched decode RoPE: `rows` one-token rows from different sequences, each
// with its own position (device array). Same math as the scalar-position form.
void launch_rope_gemma4_gqa_rows(const float* q, const float* k, float* q_out, float* k_out,
                                 int num_q_heads, int num_kv_heads, int head_dim, int rows,
                                 float theta, const float* freq_factors, float q_scale,
                                 const int64_t* dev_positions, cudaStream_t stream) {
    stream = ::forge::cuda::route(stream);  // CUDA Graph capture routing
    if (rows <= 0)
        return;
    int threads = 256;

    int q_total = rows * num_q_heads * head_dim;
    int q_blocks = (q_total + threads - 1) / threads;
    rope_gemma4_kernel<<<q_blocks, threads, 0, stream>>>(q, q_out, rows, num_q_heads, head_dim, 0,
                                                         theta, freq_factors, q_scale, nullptr,
                                                         dev_positions);

    int k_total = rows * num_kv_heads * head_dim;
    int k_blocks = (k_total + threads - 1) / threads;
    rope_gemma4_kernel<<<k_blocks, threads, 0, stream>>>(k, k_out, rows, num_kv_heads, head_dim, 0,
                                                         theta, freq_factors, 1.0f, nullptr,
                                                         dev_positions);
}

void launch_rope_gemma4_q_only_rows(const float* q, float* q_out, int num_heads, int head_dim,
                                    int rows, float theta, const float* freq_factors,
                                    const int64_t* dev_positions, cudaStream_t stream) {
    stream = ::forge::cuda::route(stream);  // CUDA Graph capture routing
    if (rows <= 0)
        return;
    int threads = 256;
    float q_scale = sqrtf(static_cast<float>(head_dim));

    int q_total = rows * num_heads * head_dim;
    int q_blocks = (q_total + threads - 1) / threads;
    rope_gemma4_kernel<<<q_blocks, threads, 0, stream>>>(q, q_out, rows, num_heads, head_dim, 0,
                                                         theta, freq_factors, q_scale, nullptr,
                                                         dev_positions);
}

// Q-only RoPE for non-KV layers (Gemma4)
void launch_rope_gemma4_q_only(const float* q, float* q_out, int num_heads, int head_dim,
                               int seq_len, int64_t pos, float theta,
                               const float* freq_factors,  // nullptr or [head_dim/2]
                               cudaStream_t stream) {
    int threads = 256;
    float q_scale = sqrtf(static_cast<float>(head_dim));

    int q_total = seq_len * num_heads * head_dim;
    int q_blocks = (q_total + threads - 1) / threads;
    rope_gemma4_kernel<<<q_blocks, threads, 0, stream>>>(q, q_out, seq_len, num_heads, head_dim,
                                                         pos, theta, freq_factors, q_scale);
}

void launch_rope_gemma4_single(
    const float* x, float* x_out, int num_heads, int head_dim, int seq_len, int64_t pos,
    float theta,
    const float* freq_factors,  // nullptr or [head_dim/2]
    float scale,                // sqrt(head_dim) for Q, 1.0 for K
    cudaStream_t stream,
    const int64_t* dev_pos)  // non-null => load pos from dev_dyn[0] (capture)
{
    int threads = 256;
    int total = seq_len * num_heads * head_dim;
    int blocks = (total + threads - 1) / threads;
    rope_gemma4_kernel<<<blocks, threads, 0, stream>>>(x, x_out, seq_len, num_heads, head_dim, pos,
                                                       theta, freq_factors, scale, dev_pos);
}

// LFM3 RoPE: identical math to the Gemma4 kernel (NeoX split-half, optional
// per-dim freq-factor divisor scaling the base frequency) but with NO Q
// pre-scaling — llama.cpp LFM3 uses attn_factor 1.0 on both Q and K and folds
// the attention scale into the SDPA (1/sqrt(head_dim)).
void launch_rope_lfm3_gqa(const float* q, const float* k, float* q_out, float* k_out,
                          int num_q_heads, int num_kv_heads, int head_dim, int seq_len, int64_t pos,
                          float theta,
                          const float* freq_factors,  // nullptr or [head_dim/2]
                          cudaStream_t stream) {
    int threads = 256;

    int q_total = seq_len * num_q_heads * head_dim;
    int q_blocks = (q_total + threads - 1) / threads;
    rope_gemma4_kernel<<<q_blocks, threads, 0, stream>>>(q, q_out, seq_len, num_q_heads, head_dim,
                                                         pos, theta, freq_factors, 1.0f);

    int k_total = seq_len * num_kv_heads * head_dim;
    int k_blocks = (k_total + threads - 1) / threads;
    rope_gemma4_kernel<<<k_blocks, threads, 0, stream>>>(k, k_out, seq_len, num_kv_heads, head_dim,
                                                         pos, theta, freq_factors, 1.0f);
}

void launch_rope_lfm3(const float* x, float* x_out, int num_heads, int head_dim, int seq_len,
                      int64_t pos, float theta, const float* freq_factors, cudaStream_t stream,
                      const int64_t* dev_pos) {
    int threads = 256;
    int total = seq_len * num_heads * head_dim;
    int blocks = (total + threads - 1) / threads;
    rope_gemma4_kernel<<<blocks, threads, 0, stream>>>(x, x_out, seq_len, num_heads, head_dim, pos,
                                                       theta, freq_factors, 1.0f, dev_pos);
}

}  // namespace cuda
}  // namespace forge
