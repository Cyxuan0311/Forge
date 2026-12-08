// Inkling2-specific fused CUDA kernels for device-resident forward.
#include <cmath>
#include <cstdint>

#include "cuda_common.h"
#include "cuda_inkling.h"
#include "forge/cuda_kernels.h"
#include "forge/cuda_stream_route.h"

namespace forge {
namespace cuda {

// ---- L2 clip per head ----
__global__ void l2_clip_rows_kernel(const float* __restrict__ x, const float* __restrict__ scale,
                                    float* __restrict__ y, int n_heads, int head_dim,
                                    float threshold) {
    int h = blockIdx.x;
    int j = threadIdx.x;
    if (h >= n_heads)
        return;
    // one block per head, threads cover head_dim; compute scaled values + sum of squares
    extern __shared__ float sdata[];
    float v = 0.f;
    if (j < head_dim) {
        v = x[(size_t)h * head_dim + j] * (scale ? scale[(size_t)h * head_dim + j] : 1.f);
        y[(size_t)h * head_dim + j] = v;
    }
    sdata[j] = v * v;
    __syncthreads();
    // deterministic tree reduction
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (j < stride)
            sdata[j] += sdata[j + stride];
        __syncthreads();
    }
    float norm = sqrtf(sdata[0]) + 1e-6f;
    float factor = fminf(1.0f, threshold / norm);
    if (j < head_dim)
        y[(size_t)h * head_dim + j] *= factor;
}

void launch_l2_clip_rows(const float* x, const float* scale, float* y, int n_heads, int head_dim,
                         float threshold, cudaStream_t stream) {
    stream = forge::cuda::route(stream);
    int threads = 1;
    while (threads < head_dim && threads < 1024)
        threads <<= 1;
    l2_clip_rows_kernel<<<n_heads, threads, threads * sizeof(float), stream>>>(x, scale, y, n_heads,
                                                                               head_dim, threshold);
}

// ---- Causal depthwise shortconv with residual/scale + dynamic taps ----
__global__ void shortconv_kernel(float* __restrict__ x, const float* __restrict__ weight,
                                 float* __restrict__ state, int n_chans, int lcache,
                                 float inv_scale, const float* __restrict__ dyn_w, int head_dim) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n_chans)
        return;
    float cur = x[c];
    float conv = 0.f;
    // state holds last (lcache-1) input rows: [lcache-1, n_chans]
    for (int t = 0; t < lcache - 1; ++t)
        conv += state[(size_t)t * n_chans + c] * weight[(size_t)c * lcache + t];
    conv += cur * weight[(size_t)c * lcache + (lcache - 1)];
    // dynamic input-dependent taps (full-attention layers)
    if (dyn_w && head_dim > 0) {
        int h = c / head_dim;
        for (int lag = 0; lag < lcache; ++lag) {
            float w = dyn_w[(size_t)h * lcache + lag];
            // CPU seq[lag]: lag=0 is the current input, lag>=1 reads state rows
            // in reverse order (seq[lcache-1-lag] == state[lcache-1-lag]).
            float val = (lag == 0) ? cur : state[(size_t)(lcache - 1 - lag) * n_chans + c];
            conv += val * w;
        }
    }
    x[c] = (cur + conv) * inv_scale;
    // shift state: input window = past[1..] + current input
    for (int t = 0; t < lcache - 2; ++t)
        state[(size_t)t * n_chans + c] = state[(size_t)(t + 1) * n_chans + c];
    state[(size_t)(lcache - 2) * n_chans + c] = cur;
}

void launch_shortconv(float* x, const float* weight, float* state, int n_chans, int lcache,
                      float inv_scale, const float* dyn_w, int head_dim, cudaStream_t stream) {
    stream = forge::cuda::route(stream);
    int threads = 256, blocks = (n_chans + threads - 1) / threads;
    shortconv_kernel<<<blocks, threads, 0, stream>>>(x, weight, state, n_chans, lcache, inv_scale,
                                                     dyn_w, head_dim);
}

// ---- Depth residual mix ----
__global__ void depth_mix_kernel(const float* __restrict__ states, const float* __restrict__ query,
                                 float* __restrict__ out, int n_states, int n_q, int n_embd) {
    int q = blockIdx.x;
    if (q >= n_q)
        return;
    int tid = threadIdx.x;
    extern __shared__ float s[];
    float* scores = s;              // [n_states]
    float* invs = s + n_states;     // [n_states] cached RMS scales
    float* acc = s + 2 * n_states;  // [n_embd] (unused, over-allocated)
    // compute scores[i] = dot(query[q], rms(states[i]))/sqrt(n_embd)
    for (int i = tid; i < n_states; i += blockDim.x) {
        float ss = 0.f;
        for (int k = 0; k < n_embd; ++k) {
            float v = states[(size_t)i * n_embd + k];
            ss += v * v;
        }
        float inv = 1.f / sqrtf(ss / n_embd + 1e-6f);
        invs[i] = inv;
        float dot = 0.f;
        for (int k = 0; k < n_embd; ++k) {
            float v = states[(size_t)i * n_embd + k] * inv;
            dot += query[(size_t)q * n_embd + k] * v;
        }
        scores[i] = dot / sqrtf((float)n_embd);
    }
    __syncthreads();
    // softmax over n_states (serial, n_states small)
    if (tid == 0) {
        float mx = scores[0];
        for (int i = 1; i < n_states; ++i)
            mx = fmaxf(mx, scores[i]);
        float sum = 0.f;
        for (int i = 0; i < n_states; ++i) {
            scores[i] = expf(scores[i] - mx);
            sum += scores[i];
        }
        for (int i = 0; i < n_states; ++i)
            scores[i] /= sum;
    }
    // Cache each state's RMS scale once (was recomputed for every output k:
    // n_embd*n_states*n_embd work). Phase 1 already computed the sum; store it
    // there so the weighted-sum phase can reuse it without recomputation.
    __syncthreads();
    for (int k = tid; k < n_embd; k += blockDim.x) {
        float v = 0.f;
        for (int i = 0; i < n_states; ++i)
            v += scores[i] * states[(size_t)i * n_embd + k] * invs[i];
        out[(size_t)q * n_embd + k] = v;
    }
}

void launch_depth_mix(const float* states, const float* query, float* out, int n_states, int n_q,
                      int n_embd, cudaStream_t stream) {
    stream = forge::cuda::route(stream);
    int threads = 256;
    size_t shmem = (2 * n_states + n_embd) * sizeof(float);
    depth_mix_kernel<<<n_q, threads, shmem, stream>>>(states, query, out, n_states, n_q, n_embd);
}

// ---- Attention with relative-position bias + sinks + SWA ----
__global__ void attention_rel_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                                     const float* __restrict__ V, const float* __restrict__ table,
                                     const float* __restrict__ sink, float* __restrict__ out,
                                     int n_head, int n_kv, int hd, int n_cached, int rel_extent,
                                     int pos, int swa_start) {
    int h = blockIdx.x;
    if (h >= n_head)
        return;
    int kh = h / (n_head / n_kv);
    const float* qh = Q + (size_t)h * hd;
    float* oh = out + (size_t)h * hd;
    float scale = 1.f / sqrtf((float)hd);
    // Store per-position scores in shared memory (n_cached small for decode).
    extern __shared__ float smem[];
    float* scores = smem;
    int lane = threadIdx.x;
    // Phase 1: compute each score in parallel across t, then find max.
    for (int t = swa_start + lane; t < n_cached; t += blockDim.x) {
        const float* kt = K + (size_t)t * n_kv * hd + kh * hd;
        float s = 0.f;
        for (int j = 0; j < hd; ++j)
            s += qh[j] * kt[j];
        s *= scale;
        int dist = pos - (pos - n_cached + 1 + t);
        int di = fminf(fmaxf(dist, 0), rel_extent - 1);
        scores[t] = s + table[(size_t)h * rel_extent + di];
    }
    __syncthreads();
    float mx = -1e30f;  // max over KV scores only (sink handled in denom)
    for (int t = swa_start; t < n_cached; ++t)
        mx = fmaxf(mx, scores[t]);
    // Phase 2: parallel exp + weighted accumulate into shared output.
    float* acc = smem + n_cached;  // [hd]
    for (int j = lane; j < hd; j += blockDim.x)
        acc[j] = 0.f;
    float denom = sink ? expf(sink[h] - mx) : 0.f;
    __syncthreads();
    for (int t = swa_start; t < n_cached; ++t) {
        float p = (scores[t] <= -1e29f) ? 0.f : expf(scores[t] - mx);
        if (lane == 0)
            denom += p;  // single writer to avoid a data race
        const float* vt = V + (size_t)t * n_kv * hd + kh * hd;
        for (int j = lane; j < hd; j += blockDim.x)
            acc[j] += p * vt[j];
        __syncthreads();
    }
    // broadcast denom from lane 0
    if (lane == 0)
        smem[n_cached + hd] = denom;
    __syncthreads();
    float d = smem[n_cached + hd];
    for (int j = lane; j < hd; j += blockDim.x)
        oh[j] = acc[j] / d;
}

void launch_attention_rel(const float* Q, const float* K, const float* V, const float* table,
                          const float* sink, float* out, int n_head, int n_kv, int hd, int n_cached,
                          int rel_extent, int pos, int swa_start, cudaStream_t stream) {
    stream = forge::cuda::route(stream);
    size_t shmem = ((size_t)n_cached + hd + 1) * sizeof(float);
    int threads = 32;
    attention_rel_kernel<<<n_head, threads, shmem, stream>>>(
        Q, K, V, table, sink, out, n_head, n_kv, hd, n_cached, rel_extent, pos, swa_start);
}

// ---- Loop control ----
// Relative-position bias table: table[h,d] = tau * sum_l R[h,l]*relbias[d,l].
// R [H, RL], relbias [RE, RL] (Forge layout [extent, rel_len]), table [H, RE].
__global__ void ink_rel_table_kernel(const float* __restrict__ R, const float* __restrict__ rb,
                                     float* __restrict__ table, int RL, int RE, float tau) {
    int h = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= RE)
        return;
    float s = 0.f;
    const float* r = R + (size_t)h * RL;
    const float* b = rb + (size_t)d * RL;
    for (int l = 0; l < RL; ++l)
        s += b[l] * r[l];
    table[(size_t)h * RE + d] = s * tau;
}

void launch_ink_rel_table(const float* R, const float* rb, float* table, int H, int RL, int RE,
                          float tau, cudaStream_t stream) {
    stream = forge::cuda::route(stream);
    int threads = 256;
    dim3 grid((RE + threads - 1) / threads, H);
    ink_rel_table_kernel<<<grid, threads, 0, stream>>>(R, rb, table, RL, RE, tau);
}

// Router: sigmoid(logits)+bias, top-k by that value, renorm, scale.
// Matches inkling_engine.cpp host router exactly. NE <= 1024.
__global__ void ink_router_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                  int* __restrict__ sel, float* __restrict__ w, int NE, int NU,
                                  float scale) {
    __shared__ float s_sel[1024];
    __shared__ bool s_used[1024];
    int tid = threadIdx.x;
    if (tid < NE) {
        float p = 1.f / (1.f + expf(-logits[tid]));
        s_sel[tid] = p + (bias ? bias[tid] : 0.f);
        s_used[tid] = false;
    }
    __syncthreads();
    if (tid == 0) {
        float wsum = 0.f;
        for (int k = 0; k < NU; ++k) {
            int best = -1;
            float bv = -1e30f;
            for (int e = 0; e < NE; ++e)
                if (!s_used[e] && s_sel[e] > bv) {
                    bv = s_sel[e];
                    best = e;
                }
            s_used[best] = true;
            sel[k] = best;
            wsum += s_sel[best];
        }
        float denom = wsum > 0.f ? wsum : 1.f;
        for (int k = 0; k < NU; ++k)
            w[k] = s_sel[sel[k]] / denom * scale;
    }
}

void launch_ink_router(const float* logits, const float* bias, int* sel, float* w, int NE, int NU,
                       float scale, cudaStream_t stream) {
    stream = forge::cuda::route(stream);
    ink_router_kernel<<<1, 1024, 0, stream>>>(logits, bias, sel, w, NE, NU, scale);
}

// Fused gain/forget GEMV + update: each output element i is independent:
//   g[i] = sum_r gain[i*rank+r]*hd[r];  f[i] = sum_r forget[i*rank+r]*hd[r]
//   cur[i] = (1-tanh(f[i]))*cur[i] + tanh(g[i])*msg[i]
// Replaces 3 kernels (2x gemv_transB + update) with 1.
__global__ void loop_control_gain_forget_update_kernel(
    float* __restrict__ cur, const float* __restrict__ msg, const float* __restrict__ hd,
    const float* __restrict__ gain, const float* __restrict__ forget, int n, int rank) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    float g = 0.f, f = 0.f;
    const float* gr = gain + (size_t)i * rank;
    const float* fr = forget + (size_t)i * rank;
    for (int r = 0; r < rank; ++r) {
        g += gr[r] * hd[r];
        f += fr[r] * hd[r];
    }
    cur[i] = (1.f - tanhf(f)) * cur[i] + tanhf(g) * msg[i];
}

void launch_loop_control(float* cur, const float* msg, const float* down, const float* gain,
                         const float* forget, float* tmp_h, float* tmp_hd, float* tmp_g,
                         float* tmp_f, int n_embd, int rank, cudaStream_t stream) {
    stream = forge::cuda::route(stream);

    // h = [rms(cur); rms(msg)]  (n_embd + n_embd)
    launch_rms_norm_unweighted(cur, tmp_h, 1, n_embd, 1e-6f, stream);
    launch_rms_norm_unweighted(msg, tmp_h + n_embd, 1, n_embd, 1e-6f, stream);
    // h = rms(h) over 2*n_embd (in-place is safe: reduction precedes write)
    launch_rms_norm_unweighted(tmp_h, tmp_h, 1, 2 * n_embd, 1e-6f, stream);

    // down : [rank, 2*n_embd] -> hd [rank]
    launch_gemv_transB(tmp_h, down, tmp_hd, 2 * n_embd, rank, stream);
    // gain/forget GEMV + update fused into one kernel (was 3 launches)
    int threads = 256;
    int blocks = (n_embd + threads - 1) / threads;
    loop_control_gain_forget_update_kernel<<<blocks, threads, 0, stream>>>(cur, msg, tmp_hd, gain,
                                                                           forget, n_embd, rank);
}

}  // namespace cuda
}  // namespace forge
