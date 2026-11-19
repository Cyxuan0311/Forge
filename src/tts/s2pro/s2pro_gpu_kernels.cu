#include "forge/tts/s2pro/s2pro_gpu_kernels.h"

#include <cuda_runtime.h>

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

}  // namespace gpu
}  // namespace s2pro
}  // namespace tts
}  // namespace forge
