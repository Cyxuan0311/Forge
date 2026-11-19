#include "forge/tts/s2pro/s2pro_gpu_kernels.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace forge {
namespace tts {
namespace s2pro {
namespace gpu {

__global__ void rope_normal_kernel(const float* q, float* q_out, int seq, int nheads,
                                   int head_dim, int pos0, float base) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq * nheads * head_dim;
    if (idx >= total) return;
    int d = idx % head_dim;
    int pair = d / 2;
    if (d & 1) return;  // only even lane does the pair
    int h = (idx / head_dim) % nheads;
    int s = idx / (nheads * head_dim);
    int i0 = idx;
    int i1 = s * nheads * head_dim + h * head_dim + d + 1;
    float freq = 1.0f / powf(base, (2.0f * pair) / (float)head_dim);
    float angle = (float)(pos0 + s) * freq;
    float c = cosf(angle), sn = sinf(angle);
    float x0 = q[i0], x1 = q[i1];
    q_out[i0] = x0 * c - x1 * sn;
    q_out[i1] = x0 * sn + x1 * c;
}

__global__ void mask_kernel(const int32_t* ids, float* out, int n, int b, int e, float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    bool sem = (ids[i] >= b && ids[i] <= e);
    out[i] = sem ? scale : 0.0f;
}

__global__ void scale_rows_kernel(const float* x, const float* s, float* out, int seq, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq * dim;
    if (idx >= total) return;
    int row = idx / dim;
    out[idx] = x[idx] * s[row];
}

__global__ void mul_add_rows_kernel(const float* x, const float* mask, float* out, int seq, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq * dim;
    if (idx >= total) return;
    int row = idx / dim;
    out[idx] += x[idx] * mask[row];
}

void rope_normal(const float* q, float* q_out, int seq, int nheads, int head_dim,
                 int pos0, float base, cudaStream_t stream) {
    int total = seq * nheads * head_dim;
    int threads = 256;
    rope_normal_kernel<<<(total + threads - 1) / threads, threads, 0, stream>>>(
        q, q_out, seq, nheads, head_dim, pos0, base);
}
void semantic_mask(const int32_t* ids, float* out, int n, int b, int e, cudaStream_t stream) {
    int threads = 256;
    mask_kernel<<<(n + threads - 1) / threads, threads, 0, stream>>>(ids, out, n, b, e, 1.0f);
}
void token_scale(const int32_t* ids, float* out, int n, int b, int e, float scale, cudaStream_t stream) {
    int threads = 256;
    mask_kernel<<<(n + threads - 1) / threads, threads, 0, stream>>>(ids, out, n, b, e, scale);
}
void scale_rows(const float* x, const float* s, float* out, int seq, int dim, cudaStream_t stream) {
    int total = seq * dim, threads = 256;
    scale_rows_kernel<<<(total + threads - 1) / threads, threads, 0, stream>>>(x, s, out, seq, dim);
}
void mul_add_rows(const float* x, const float* mask, float* out, int seq, int dim, cudaStream_t stream) {
    int total = seq * dim, threads = 256;
    mul_add_rows_kernel<<<(total + threads - 1) / threads, threads, 0, stream>>>(x, mask, out, seq, dim);
}

void copy_int32(const int32_t* src, int32_t* dst, int n, cudaStream_t stream) {
    cudaMemcpyAsync(dst, src, n * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream);
}

__global__ void reduce_cb_kernel(const float* cb, float* out, int n, int ncb, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n * dim;
    if (idx >= total) return;
    int row = idx / dim, d = idx % dim;
    float s = 0.0f;
    for (int b = 0; b < ncb; ++b) s += cb[(size_t)(b * n + row) * dim + d];
    out[idx] = s;
}
void reduce_cb(const float* cb, float* out, int n, int ncb, int dim, cudaStream_t stream) {
    int total = n * dim, threads = 256;
    reduce_cb_kernel<<<(total + threads - 1) / threads, threads, 0, stream>>>(cb, out, n, ncb, dim);
}

__global__ void add_const_i32_kernel(const int32_t* src, int32_t* dst, int n, int c) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i] + c;
}
void add_const_i32(const int32_t* src, int32_t* dst, int n, int c, cudaStream_t stream) {
    int threads = 256;
    add_const_i32_kernel<<<(n + threads - 1) / threads, threads, 0, stream>>>(src, dst, n, c);
}

__global__ void conv_im2col_kernel(const float* x, float* cols, int seq, int C, int K,
                                   int out_len, int stride, int dilation, int pad) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = out_len * C * K;
    if (idx >= total) return;
    int kk = idx % K;
    int i = (idx / K) % C;
    int t = idx / (C * K);
    int pos = t * stride + kk * dilation - pad;
    cols[idx] = (pos >= 0 && pos < seq) ? x[(size_t)pos * C + i] : 0.0f;
}
void conv_im2col(const float* x, float* cols, int seq, int C, int K,
                 int out_len, int stride, int dilation, int pad, cudaStream_t stream) {
    int total = out_len * C * K, threads = 256;
    conv_im2col_kernel<<<(total + threads - 1) / threads, threads, 0, stream>>>(
        x, cols, seq, C, K, out_len, stride, dilation, pad);
}

__global__ void convT_scatter_kernel(const float* contrib, float* out, int seq, int Cout,
                                     int stride, int kk, int out_len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq * Cout;
    if (idx >= total) return;
    int t = idx / Cout, co = idx % Cout;
    int pos = t * stride + kk;
    if (pos >= 0 && pos < out_len) atomicAdd(out + (size_t)pos * Cout + co, contrib[idx]);
}
void convT_scatter(const float* contrib, float* out, int seq, int Cout,
                   int stride, int kk, int out_len, cudaStream_t stream) {
    int total = seq * Cout, threads = 256;
    convT_scatter_kernel<<<(total + threads - 1) / threads, threads, 0, stream>>>(
        contrib, out, seq, Cout, stride, kk, out_len);
}

__global__ void mul_channels_kernel(const float* x, const float* gamma, float* out, int seq, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq * C;
    if (idx >= total) return;
    out[idx] = x[idx] * gamma[idx % C];
}
void mul_channels(const float* x, const float* gamma, float* out, int seq, int C, cudaStream_t stream) {
    int total = seq * C, threads = 256;
    mul_channels_kernel<<<(total + threads - 1) / threads, threads, 0, stream>>>(x, gamma, out, seq, C);
}

__global__ void snake_kernel(const float* x, const float* alpha, float* out, int seq, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq * C;
    if (idx >= total) return;
    float a = alpha[idx % C];
    float v = x[idx];
    float s = sinf(a * v);
    out[idx] = v + (s * s) / a;
}
void snake_act(const float* x, const float* alpha, float* out, int seq, int C, cudaStream_t stream) {
    int total = seq * C, threads = 256;
    snake_kernel<<<(total + threads - 1) / threads, threads, 0, stream>>>(x, alpha, out, seq, C);
}

__global__ void convt_weight_slice_kernel(const uint16_t* w, uint16_t* out, int Cin, int Cout, int K, int kk) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = Cin * Cout;
    if (idx >= total) return;
    int ci = idx / Cout, co = idx % Cout;
    // output is [Cout, Cin] (co-major) for matmul_transB: out[co*Cin+ci]
    out[(size_t)co * Cin + ci] = w[(size_t)(ci * Cout + co) * K + kk];
}
void convt_weight_slice(const uint16_t* w, uint16_t* out, int Cin, int Cout, int K, int kk, cudaStream_t stream) {
    int total = Cin * Cout, threads = 256;
    convt_weight_slice_kernel<<<(total + threads - 1) / threads, threads, 0, stream>>>(w, out, Cin, Cout, K, kk);
}

__global__ void tanh_kernel(const float* x, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = tanhf(x[i]);
}
void tanh_act(const float* x, float* out, int n, cudaStream_t stream) {
    int threads = 256;
    tanh_kernel<<<(n + threads - 1) / threads, threads, 0, stream>>>(x, out, n);
}
__global__ void tanh_add_bias_kernel(const float* x, float bias, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = tanhf(x[i] + bias);
}
void tanh_add_bias(const float* x, float bias, float* out, int n, cudaStream_t stream) {
    int threads = 256;
    tanh_add_bias_kernel<<<(n + threads - 1) / threads, threads, 0, stream>>>(x, bias, out, n);
}

__device__ __forceinline__ float half2f(uint16_t h) {
    __half hh;
    memcpy(&hh, &h, 2);
    return __half2float(hh);
}
__global__ void depthwise_conv1d_kernel(const float* x, const uint16_t* w, float* out,
        int seq, int C, int K, int outlen, int stride, int dil, int pad) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = outlen * C;
    if (idx >= total) return;
    int t = idx / C, c = idx % C;
    float s = 0.0f;
    for (int kk = 0; kk < K; ++kk) {
        int pos = t * stride + kk * dil - pad;
        if (pos >= 0 && pos < seq) s += x[(size_t)pos * C + c] * half2f(w[(size_t)c * K + kk]);
    }
    out[idx] = s;
}
void depthwise_conv1d(const float* x, const uint16_t* w, float* out,
        int seq, int C, int K, int outlen, int stride, int dil, int pad, cudaStream_t stream) {
    int total = outlen * C, threads = 256;
    depthwise_conv1d_kernel<<<(total + threads - 1) / threads, threads, 0, stream>>>(
        x, w, out, seq, C, K, outlen, stride, dil, pad);
}

__global__ void bias_broadcast_add_kernel(float* x, const float* bias, int seq, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq * dim;
    if (idx >= total) return;
    x[idx] += bias[idx % dim];
}
void bias_broadcast_add(float* x, const float* bias, int seq, int dim, cudaStream_t stream) {
    int total = seq * dim, threads = 256;
    bias_broadcast_add_kernel<<<(total + threads - 1) / threads, threads, 0, stream>>>(x, bias, seq, dim);
}

}  // namespace gpu
}  // namespace s2pro
}  // namespace tts
}  // namespace forge
