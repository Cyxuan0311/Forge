// Generic NN-shaped CUDA helpers shared by TTS codec paths.
// The kernels mirror the reference implementations formerly kept inside
// src/tts/{common,s2pro}; wrappers there now delegate here.

#include <cuda_runtime.h>

#include "forge/cuda_kernels.h"
#include "forge/cuda_stream_route.h"

namespace forge {
namespace cuda {

namespace {

__device__ inline float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

}  // namespace

__global__ void im2col_conv1d_kernel(const float* x, float* cols, int seq, int C, int K,
                                     int out_len, int stride, int dilation, int pad) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = out_len * C * K;
    if (idx >= total)
        return;
    int kk = idx % K;
    int c = (idx / K) % C;
    int t = idx / (C * K);
    int pos = t * stride + kk * dilation - pad;
    cols[idx] = (pos >= 0 && pos < seq) ? x[static_cast<size_t>(pos) * C + c] : 0.0f;
}

void launch_im2col_conv1d(const float* x, float* cols, int seq, int C, int K, int out_len,
                          int stride, int dilation, int pad, cudaStream_t stream) {
    if (out_len <= 0 || C <= 0 || K <= 0)
        return;
    stream = ::forge::cuda::route(stream);
    const int total = out_len * C * K;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    im2col_conv1d_kernel<<<blocks, threads, 0, stream>>>(x, cols, seq, C, K, out_len, stride,
                                                         dilation, pad);
}

__global__ void convt_scatter_kernel(const float* contrib, float* out, int seq, int Cout,
                                     int stride, int kk, int out_len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq * Cout;
    if (idx >= total)
        return;
    int t = idx / Cout, co = idx % Cout;
    int pos = t * stride + kk;
    if (pos >= 0 && pos < out_len)
        atomicAdd(out + static_cast<size_t>(pos) * Cout + co, contrib[idx]);
}

void launch_convt_scatter(const float* contrib, float* out, int seq, int Cout, int stride, int kk,
                          int out_len, cudaStream_t stream) {
    if (seq <= 0 || Cout <= 0)
        return;
    stream = ::forge::cuda::route(stream);
    const int total = seq * Cout;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    convt_scatter_kernel<<<blocks, threads, 0, stream>>>(contrib, out, seq, Cout, stride, kk,
                                                         out_len);
}

__global__ void mul_channels_kernel(const float* x, const float* gamma, float* out, int seq,
                                    int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq * C;
    if (idx >= total)
        return;
    out[idx] = x[idx] * gamma[idx % C];
}

void launch_mul_channels(const float* x, const float* gamma, float* out, int seq, int C,
                         cudaStream_t stream) {
    if (seq <= 0 || C <= 0)
        return;
    stream = ::forge::cuda::route(stream);
    const int total = seq * C;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    mul_channels_kernel<<<blocks, threads, 0, stream>>>(x, gamma, out, seq, C);
}

__global__ void snake_kernel(const float* x, const float* alpha, float* out, int seq, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq * C;
    if (idx >= total)
        return;
    float a = alpha[idx % C];
    float v = x[idx];
    float s = sinf(a * v);
    out[idx] = v + (s * s) / a;
}

void launch_snake(const float* x, const float* alpha, float* out, int seq, int C,
                  cudaStream_t stream) {
    if (seq <= 0 || C <= 0)
        return;
    stream = ::forge::cuda::route(stream);
    const int total = seq * C;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    snake_kernel<<<blocks, threads, 0, stream>>>(x, alpha, out, seq, C);
}

__global__ void snake_beta_inplace_kernel(float* x, const float* a, const float* b, int n,
                                          int channels) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const int c = i % channels;
    const float v = x[i];
    const float s = sinf(a[c] * v);
    x[i] = v + s * s * b[c];
}

void launch_snake_beta_inplace(float* x, const float* a, const float* b, int n, int channels,
                               cudaStream_t stream) {
    if (n <= 0 || channels <= 0)
        return;
    stream = ::forge::cuda::route(stream);
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    snake_beta_inplace_kernel<<<blocks, threads, 0, stream>>>(x, a, b, n, channels);
}

__global__ void dwconv_same_kernel(const float* x, const float* w, const float* b, float* out,
                                   int T, int C, int K, int dilation, int pad) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * C)
        return;
    const int t = idx / C, c = idx % C;
    float s = b ? b[c] : 0.f;
    const float* wc = w + static_cast<size_t>(c) * K;
    for (int k = 0; k < K; ++k) {
        const int src = t + k * dilation - pad;
        if (src >= 0 && src < T)
            s += x[static_cast<size_t>(src) * C + c] * wc[k];
    }
    out[idx] = s;
}

void launch_dwconv_same(const float* x, const float* w, const float* b, float* out, int T, int C,
                        int K, int dilation, cudaStream_t stream) {
    if (T <= 0 || C <= 0 || K <= 0)
        return;
    stream = ::forge::cuda::route(stream);
    const int pad = ((K - 1) * dilation) / 2;
    const int n = T * C;
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    dwconv_same_kernel<<<blocks, threads, 0, stream>>>(x, w, b, out, T, C, K, dilation, pad);
}

__global__ void dwconv_causal_kernel(const float* xfull, const float* w, const float* b, float* out,
                                     int T_out, int C, int K) {
    const int t = blockIdx.x;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float s = 0.f;
        for (int k = 0; k < K; ++k)
            s += xfull[static_cast<size_t>(t + k) * C + c] * w[static_cast<size_t>(c) * K + k];
        out[static_cast<size_t>(t) * C + c] = s + (b ? b[c] : 0.f);
    }
}

void launch_dwconv_causal(const float* xfull, const float* w, const float* b, float* out, int T_out,
                          int C, int K, cudaStream_t stream) {
    if (T_out <= 0 || C <= 0 || K <= 0)
        return;
    stream = ::forge::cuda::route(stream);
    const int threads = C < 32 ? 32 : (C > 1024 ? 1024 : C);
    dwconv_causal_kernel<<<T_out, threads, 0, stream>>>(xfull, w, b, out, T_out, C, K);
}

__global__ void gqa_decode_attention_kernel(const float* q, const float* kc, const float* vc,
                                            float* out, int kv_len, int n_head_kv, int group,
                                            int d_head, float scale) {
    const int h = blockIdx.x;
    const int hkv = h / group;
    const int lane = threadIdx.x;
    const float* qh = q + static_cast<size_t>(h) * d_head;
    extern __shared__ float smem[];
    float* scores = smem;
    float& total = smem[kv_len];

    for (int p = 0; p < kv_len; ++p) {
        const float* kh =
            kc + static_cast<size_t>(p) * n_head_kv * d_head + static_cast<size_t>(hkv) * d_head;
        float s = 0.f;
        for (int i = lane; i < d_head; i += 32)
            s += qh[i] * kh[i];
        s = warp_sum(s);
        if (lane == 0)
            scores[p] = s * scale;
    }
    __syncthreads();
    if (lane == 0) {
        float mx = -1e30f;
        for (int p = 0; p < kv_len; ++p)
            mx = fmaxf(mx, scores[p]);
        float den = 0.f;
        for (int p = 0; p < kv_len; ++p) {
            scores[p] = expf(scores[p] - mx);
            den += scores[p];
        }
        total = den;
    }
    __syncthreads();
    float* oh = out + static_cast<size_t>(h) * d_head;
    for (int i = lane; i < d_head; i += 32)
        oh[i] = 0.f;
    __syncthreads();
    for (int p = 0; p < kv_len; ++p) {
        const float w = scores[p] / total;
        const float* vh =
            vc + static_cast<size_t>(p) * n_head_kv * d_head + static_cast<size_t>(hkv) * d_head;
        for (int i = lane; i < d_head; i += 32)
            oh[i] += w * vh[i];
    }
}

void launch_gqa_decode_attention(const float* q, const float* kc, const float* vc, float* out,
                                 int kv_len, int n_head, int n_head_kv, int d_head, float scale,
                                 cudaStream_t stream) {
    if (kv_len <= 0 || n_head <= 0 || n_head_kv <= 0 || d_head <= 0)
        return;
    stream = ::forge::cuda::route(stream);
    const int group = n_head / n_head_kv;
    const size_t smem = (static_cast<size_t>(kv_len) + 1) * sizeof(float);
    gqa_decode_attention_kernel<<<n_head, 32, smem, stream>>>(q, kc, vc, out, kv_len, n_head_kv,
                                                              group, d_head, scale);
}

__global__ void window_attention_kernel(const float* q, const float* kwin, const float* vwin,
                                        float* out, int nkeys, int prefix, int n_head,
                                        int n_head_kv, int d_head, int window, int tfm_pos,
                                        float scale) {
    const int i = blockIdx.x;
    const int h = blockIdx.y;
    const int group = n_head / n_head_kv;
    const int hkv = h / group;
    const int lane = threadIdx.x;
    const int qd = n_head * d_head;
    const int kvd = n_head_kv * d_head;
    extern __shared__ float scores[];

    const float* qh = q + static_cast<size_t>(i) * qd + static_cast<size_t>(h) * d_head;
    for (int j = 0; j < nkeys; ++j) {
        bool valid;
        if (j < prefix) {
            valid = (static_cast<float>(j + tfm_pos) > (prefix - 0.5f)) && (j >= i);
        } else {
            const int t = j - prefix;
            valid = (t <= i) && ((i - t) < window);
        }
        if (!valid) {
            if (lane == 0)
                scores[j] = -1e30f;
            continue;
        }
        const float* kh = kwin + static_cast<size_t>(j) * kvd + static_cast<size_t>(hkv) * d_head;
        float s = 0.f;
        for (int d = lane; d < d_head; d += 32)
            s += qh[d] * kh[d];
        s = warp_sum(s);
        if (lane == 0)
            scores[j] = s * scale;
    }
    __syncthreads();
    __shared__ float total;
    if (lane == 0) {
        float mx = -1e30f;
        for (int j = 0; j < nkeys; ++j)
            mx = fmaxf(mx, scores[j]);
        float den = 0.f;
        for (int j = 0; j < nkeys; ++j) {
            scores[j] = scores[j] > -1e29f ? expf(scores[j] - mx) : 0.f;
            den += scores[j];
        }
        total = den;
    }
    __syncthreads();
    float* oh = out + static_cast<size_t>(i) * qd + static_cast<size_t>(h) * d_head;
    for (int d = lane; d < d_head; d += 32)
        oh[d] = 0.f;
    __syncthreads();
    for (int j = 0; j < nkeys; ++j) {
        if (scores[j] <= 0.f)
            continue;
        const float w = scores[j] / total;
        const float* vh = vwin + static_cast<size_t>(j) * kvd + static_cast<size_t>(hkv) * d_head;
        for (int d = lane; d < d_head; d += 32)
            oh[d] += w * vh[d];
    }
}

void launch_window_attention(const float* q, const float* kwin, const float* vwin, float* out,
                             int N, int nkeys, int prefix, int n_head, int n_head_kv, int d_head,
                             int window, int tfm_pos, float scale, cudaStream_t stream) {
    if (N <= 0 || nkeys <= 0 || n_head <= 0 || n_head_kv <= 0 || d_head <= 0)
        return;
    stream = ::forge::cuda::route(stream);
    const size_t smem = static_cast<size_t>(nkeys) * sizeof(float);
    dim3 grid(N, n_head);
    window_attention_kernel<<<grid, 32, smem, stream>>>(q, kwin, vwin, out, nkeys, prefix, n_head,
                                                        n_head_kv, d_head, window, tfm_pos, scale);
}

__global__ void add_arrays_kernel(const float* a, const float* b, float* out, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n)
        out[idx] = a[idx] + b[idx];
}

void launch_add_arrays(const float* a, const float* b, float* out, int n, cudaStream_t stream) {
    if (n <= 0)
        return;
    stream = ::forge::cuda::route(stream);
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    add_arrays_kernel<<<blocks, threads, 0, stream>>>(a, b, out, n);
}

__global__ void add_bias_channels_inplace_kernel(float* data, const float* bias, long long n,
                                                 int T) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n)
        data[idx] += bias[static_cast<int>(idx / T)];
}

void launch_add_bias_channels_inplace(float* data, const float* bias, int C, int T,
                                      cudaStream_t stream) {
    if (C <= 0 || T <= 0)
        return;
    stream = ::forge::cuda::route(stream);
    const long long n = static_cast<long long>(C) * T;
    const int threads = 256;
    const long long blocks = (n + threads - 1) / threads;
    add_bias_channels_inplace_kernel<<<static_cast<unsigned int>(blocks), threads, 0, stream>>>(
        data, bias, n, T);
}

__global__ void transpose_kernel(const float* x, float* out, int rows, int cols) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long n = static_cast<long long>(rows) * cols;
    if (idx >= n)
        return;
    const int r = static_cast<int>(idx / cols);
    const int c = static_cast<int>(idx % cols);
    out[static_cast<long long>(c) * rows + r] = x[idx];
}

void launch_transpose(const float* x, float* out, int rows, int cols, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0)
        return;
    stream = ::forge::cuda::route(stream);
    const long long n = static_cast<long long>(rows) * cols;
    const int threads = 256;
    const long long blocks = (n + threads - 1) / threads;
    transpose_kernel<<<static_cast<unsigned int>(blocks), threads, 0, stream>>>(x, out, rows, cols);
}

__global__ void replicate_rows_kernel(const float* v, float* out, long long n, int T) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n)
        out[idx] = v[static_cast<int>(idx / T)];
}

void launch_replicate_rows(const float* v, float* out, int C, int T, cudaStream_t stream) {
    if (C <= 0 || T <= 0)
        return;
    stream = ::forge::cuda::route(stream);
    const long long n = static_cast<long long>(C) * T;
    const int threads = 256;
    const long long blocks = (n + threads - 1) / threads;
    replicate_rows_kernel<<<static_cast<unsigned int>(blocks), threads, 0, stream>>>(v, out, n, T);
}

__global__ void snake_beta_exp_kernel(const float* x, const float* alpha, const float* beta,
                                      float* out, int seq, int C) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = seq * C;
    if (idx >= total)
        return;
    const int c = idx % C;
    const float a = expf(alpha[c]);
    const float b = expf(beta[c]);
    const float v = x[idx];
    const float s = sinf(v * a);
    out[idx] = v + (s * s) / (b + 1e-9f);
}

void launch_snake_beta_exp(const float* x, const float* alpha, const float* beta, float* out,
                           int seq, int C, cudaStream_t stream) {
    if (seq <= 0 || C <= 0)
        return;
    stream = ::forge::cuda::route(stream);
    const int total = seq * C;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    snake_beta_exp_kernel<<<blocks, threads, 0, stream>>>(x, alpha, beta, out, seq, C);
}

__global__ void im2col_conv1d_cf_kernel(const float* x, float* cols, int seq, int C, int K,
                                        int out_len, int stride, int dilation, int pad,
                                        bool reflect) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long n = static_cast<long long>(C) * K * out_len;
    if (idx >= n)
        return;
    const int t = static_cast<int>(idx % out_len);
    const int rest = static_cast<int>(idx / out_len);
    const int k = rest % K;
    const int c = rest / K;
    const int si = t * stride + k * dilation - pad;
    if (!reflect) {
        cols[idx] = (si >= 0 && si < seq) ? x[static_cast<size_t>(c) * seq + si] : 0.0f;
        return;
    }
    int p = si + 2;  // DiT's [x2,x1,x0..xT-1,xT-2,xT-3] padding
    const int padded = seq + 4;
    if (p < 0)
        p = 0;
    if (p >= padded)
        p = padded - 1;
    int xi;
    if (p == 0)
        xi = 2;
    else if (p == 1)
        xi = 1;
    else if (p == seq + 2)
        xi = seq - 2;
    else if (p == seq + 3)
        xi = seq - 3;
    else
        xi = p - 2;
    if (xi < 0)
        xi = 0;
    if (xi >= seq)
        xi = seq - 1;
    cols[idx] = x[static_cast<size_t>(c) * seq + xi];
}

void launch_im2col_conv1d_cf(const float* x, float* cols, int seq, int C, int K, int out_len,
                             int stride, int dilation, int pad, bool reflect, cudaStream_t stream) {
    if (seq <= 0 || C <= 0 || K <= 0 || out_len <= 0)
        return;
    stream = ::forge::cuda::route(stream);
    const long long n = static_cast<long long>(C) * K * out_len;
    const int threads = 256;
    const long long blocks = (n + threads - 1) / threads;
    im2col_conv1d_cf_kernel<<<static_cast<unsigned int>(blocks), threads, 0, stream>>>(
        x, cols, seq, C, K, out_len, stride, dilation, pad, reflect);
}

__global__ void convt_scatter_cf_kernel(const float* contrib, float* out, int Cout, int T, int K,
                                        int stride, int pad) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long n = static_cast<long long>(Cout) * K * T;
    if (idx >= n)
        return;
    const int t = static_cast<int>(idx % T);
    const int rest = static_cast<int>(idx / T);
    const int k = rest % K;
    const int co = rest / K;
    const int to = t * stride + k - pad;
    const int Tout = T * stride;
    if (to >= 0 && to < Tout)
        atomicAdd(out + static_cast<size_t>(co) * Tout + to, contrib[idx]);
}

void launch_convt_scatter_cf(const float* contrib, float* out, int Cout, int T, int K, int stride,
                             int pad, cudaStream_t stream) {
    if (Cout <= 0 || T <= 0 || K <= 0 || stride <= 0)
        return;
    stream = ::forge::cuda::route(stream);
    const long long n = static_cast<long long>(Cout) * K * T;
    const int threads = 256;
    const long long blocks = (n + threads - 1) / threads;
    convt_scatter_cf_kernel<<<static_cast<unsigned int>(blocks), threads, 0, stream>>>(
        contrib, out, Cout, T, K, stride, pad);
}

}  // namespace cuda
}  // namespace forge
