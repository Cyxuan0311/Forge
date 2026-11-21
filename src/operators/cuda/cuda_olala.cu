#include "forge/cuda_olala.h"

#ifdef USE_CUDA

#include <cmath>

#include "forge/cuda_stream_route.h"

namespace forge {
namespace cuda {

// One block per token row. Reduction over `dim` via a single block with
// warp shuffle (threads <= 1024; dim handled in a strided loop).
__global__ void olala_geodesic_kernel(const float* __restrict__ x,
                                      const float* __restrict__ g,
                                      float scale, float bias, int il,
                                      float* __restrict__ out,
                                      int dim) {
    int r = blockIdx.x;
    const float* xr = x + (size_t)r * dim;
    const float* gr = g + (size_t)r * dim;
    float* yr = out + (size_t)r * dim;

    __shared__ float s_xx[32], s_xg[32], s_tn2[32];
    int tid = threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;

    float xx = 0.0f, xg = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        xx += xr[i] * xr[i];
        xg += xr[i] * gr[i];
    }
    // warp reduce
    for (int off = 16; off > 0; off >>= 1) {
        xx += __shfl_down_sync(0xffffffff, xx, off);
        xg += __shfl_down_sync(0xffffffff, xg, off);
    }
    if (lane == 0) { s_xx[warp] = xx; s_xg[warp] = xg; }
    __syncthreads();
    if (warp == 0) {
        float sx = (lane < (blockDim.x >> 5)) ? s_xx[lane] : 0.0f;
        float sg = (lane < (blockDim.x >> 5)) ? s_xg[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            sx += __shfl_down_sync(0xffffffff, sx, off);
            sg += __shfl_down_sync(0xffffffff, sg, off);
        }
        if (lane == 0) { s_xx[0] = sx; s_xg[0] = sg; }
    }
    __syncthreads();

    float x_norm_sq = fmaxf(s_xx[0], 1e-12f);
    float proj = s_xg[0] / s_xx[0];

    // g_perp and ||g_perp||^2
    float tn2 = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float d = gr[i] - proj * xr[i];
        yr[i] = d;
        tn2 += d * d;
    }
    for (int off = 16; off > 0; off >>= 1) tn2 += __shfl_down_sync(0xffffffff, tn2, off);
    if (lane == 0) s_tn2[warp] = tn2;
    __syncthreads();
    if (warp == 0) {
        float st = (lane < (blockDim.x >> 5)) ? s_tn2[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) st += __shfl_down_sync(0xffffffff, st, off);
        if (lane == 0) s_tn2[0] = st;
    }
    __syncthreads();

    constexpr float kPi4 = 0.785398163f;
    float tan_norm = fmaxf(sqrtf(s_tn2[0]), 1e-8f);
    float R = sqrtf(x_norm_sq);
    float R_min = fmaxf(R, 1e-6f);
    float theta = fminf(tan_norm / R_min, kPi4);
    theta = fminf((theta * scale + bias) / (float)(il + 1), kPi4);
    float c = cosf(theta);
    float s = sinf(theta) * R / tan_norm;
    for (int i = tid; i < dim; i += blockDim.x)
        yr[i] = xr[i] * c + yr[i] * s;
}

void launch_olala_geodesic(const float* x, const float* g, float scale, float bias, int il,
                           float* out, int rows, int dim, cudaStream_t stream) {
    stream = forge::cuda::route(stream);
    int threads = 256;
    olala_geodesic_kernel<<<rows, threads, 0, stream>>>(x, g, scale, bias, il, out, dim);
}

__global__ void olala_l2_norm_kernel(const float* __restrict__ x, float* __restrict__ out,
                                     int dim, float eps) {
    int r = blockIdx.x;
    const float* xr = x + (size_t)r * dim;
    float* yr = out + (size_t)r * dim;
    __shared__ float s_ss[32];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float ss = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) ss += xr[i] * xr[i];
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffff, ss, off);
    if (lane == 0) s_ss[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? s_ss[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (lane == 0) s_ss[0] = v;
    }
    __syncthreads();
    float inv = rsqrtf(s_ss[0] + eps);
    for (int i = tid; i < dim; i += blockDim.x) yr[i] = xr[i] * inv;
}

void launch_olala_l2_norm(const float* x, float* out, int rows, int dim, float eps,
                          cudaStream_t stream) {
    stream = forge::cuda::route(stream);
    int threads = 256;
    olala_l2_norm_kernel<<<rows, threads, 0, stream>>>(x, out, dim, eps);
}

__global__ void olala_relu2_kernel(const float* __restrict__ x, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float v = fmaxf(x[i], 0.0f); out[i] = v * v; }
}

void launch_olala_relu2(const float* x, float* out, int n, cudaStream_t stream) {
    stream = forge::cuda::route(stream);
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    olala_relu2_kernel<<<blocks, threads, 0, stream>>>(x, out, n);
}

}  // namespace cuda
}  // namespace forge

#endif  // USE_CUDA
