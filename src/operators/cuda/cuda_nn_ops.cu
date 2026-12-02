// Generic NN-shaped CUDA helpers shared by TTS codec paths.
// The kernels mirror the reference implementations formerly kept inside
// src/tts/s2pro/s2pro_gpu_kernels.cu; wrappers there now delegate here.

#include <cuda_runtime.h>

#include "forge/cuda_kernels.h"
#include "forge/cuda_stream_route.h"

namespace forge {
namespace cuda {

__global__ void im2col_conv1d_kernel(const float* x, float* cols, int seq, int C, int K,
                                     int out_len, int stride, int dilation, int pad) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = out_len * C * K;
    if (idx >= total) return;
    int kk = idx % K;
    int c = (idx / K) % C;
    int t = idx / (C * K);
    int pos = t * stride + kk * dilation - pad;
    cols[idx] = (pos >= 0 && pos < seq) ? x[static_cast<size_t>(pos) * C + c] : 0.0f;
}

void launch_im2col_conv1d(const float* x, float* cols, int seq, int C, int K,
                          int out_len, int stride, int dilation, int pad,
                          cudaStream_t stream) {
    if (out_len <= 0 || C <= 0 || K <= 0) return;
    stream = ::forge::cuda::route(stream);
    const int total = out_len * C * K;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    im2col_conv1d_kernel<<<blocks, threads, 0, stream>>>(x, cols, seq, C, K, out_len,
                                                         stride, dilation, pad);
}

__global__ void convt_scatter_kernel(const float* contrib, float* out, int seq, int Cout,
                                     int stride, int kk, int out_len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq * Cout;
    if (idx >= total) return;
    int t = idx / Cout, co = idx % Cout;
    int pos = t * stride + kk;
    if (pos >= 0 && pos < out_len)
        atomicAdd(out + static_cast<size_t>(pos) * Cout + co, contrib[idx]);
}

void launch_convt_scatter(const float* contrib, float* out, int seq, int Cout,
                          int stride, int kk, int out_len, cudaStream_t stream) {
    if (seq <= 0 || Cout <= 0) return;
    stream = ::forge::cuda::route(stream);
    const int total = seq * Cout;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    convt_scatter_kernel<<<blocks, threads, 0, stream>>>(contrib, out, seq, Cout,
                                                          stride, kk, out_len);
}

__global__ void mul_channels_kernel(const float* x, const float* gamma, float* out,
                                    int seq, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq * C;
    if (idx >= total) return;
    out[idx] = x[idx] * gamma[idx % C];
}

void launch_mul_channels(const float* x, const float* gamma, float* out, int seq, int C,
                         cudaStream_t stream) {
    if (seq <= 0 || C <= 0) return;
    stream = ::forge::cuda::route(stream);
    const int total = seq * C;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    mul_channels_kernel<<<blocks, threads, 0, stream>>>(x, gamma, out, seq, C);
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

void launch_snake(const float* x, const float* alpha, float* out, int seq, int C,
                  cudaStream_t stream) {
    if (seq <= 0 || C <= 0) return;
    stream = ::forge::cuda::route(stream);
    const int total = seq * C;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    snake_kernel<<<blocks, threads, 0, stream>>>(x, alpha, out, seq, C);
}

}  // namespace cuda
}  // namespace forge
