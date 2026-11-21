#include "forge/cuda_olala.h"

#ifdef USE_CUDA

#include <cmath>
#include <cstdio>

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

// ---- Olala softcap GQA attention ----
// One block per (query token, head). Threads cooperate over the head_dim and
// the KV loop; online softmax with warp reductions. Q pre-scaled by caller.
template <int HD>
__global__ void olala_softcap_attn_kernel(const float* __restrict__ Q,
                                          const float* __restrict__ K,
                                          const float* __restrict__ V,
                                          float* __restrict__ O,
                                          int q_len, int kv_len, int num_heads,
                                          int num_kv_heads, float softcap) {
    int h = blockIdx.y;
    int qi = blockIdx.x;
    if (h >= num_heads || qi >= q_len) return;
    int kv_groups = num_heads / num_kv_heads;
    int kv_h = h / kv_groups;
    int q_pos = kv_len - q_len + qi;  // causal: attend up to this absolute position

    const float* q = Q + ((size_t)qi * num_heads + h) * HD;
    float* o = O + ((size_t)qi * num_heads + h) * HD;

    __shared__ float s_q[HD];
    __shared__ float s_max[32], s_sum[32], s_acc[32 * HD];
    int tid = threadIdx.x;
    int warp = tid >> 5, lane = tid & 31;
    constexpr float SCALE = 1.0f / (float)HD;
    for (int d = tid; d < HD; d += blockDim.x) s_q[d] = q[d];
    __syncthreads();

    float local_max = -1e30f, local_sum = 0.0f;
    float local_acc[HD];
#pragma unroll
    for (int d = 0; d < HD; ++d) local_acc[d] = 0.0f;

    for (int s = tid; s <= q_pos; s += blockDim.x) {
        const float* k = K + ((size_t)s * num_kv_heads + kv_h) * HD;
        float dot = 0.0f;
#pragma unroll
        for (int d = 0; d < HD; ++d) dot += s_q[d] * k[d];
        dot *= SCALE;
        if (softcap > 0.0f) dot = softcap * tanhf(dot / softcap);
        float new_max = fmaxf(local_max, dot);
        float corr = expf(local_max - new_max);
        float w = expf(dot - new_max);
        local_sum = local_sum * corr + w;
#pragma unroll
        for (int d = 0; d < HD; ++d) local_acc[d] = local_acc[d] * corr + w * V[((size_t)s * num_kv_heads + kv_h) * HD + d];
        local_max = new_max;
    }

    // warp reduce max/sum
    float mx = local_max;
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(0xffffffff, mx, off));
    if (lane == 0) s_max[warp] = mx;
    __syncthreads();
    float gmax = s_max[0];
    for (int i = 1; i < (blockDim.x >> 5); ++i) gmax = fmaxf(gmax, s_max[i]);
    // rescale across warps
    float r = expf(local_max - gmax);
    float sm = local_sum * r;
    for (int off = 16; off > 0; off >>= 1) sm += __shfl_down_sync(0xffffffff, sm, off);
    if (lane == 0) s_sum[warp] = sm;
    for (int d = 0; d < HD; ++d) {
        float a = local_acc[d] * r;
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffff, a, off);
        if (lane == 0) s_acc[warp * HD + d] = a;
    }
    __syncthreads();
    float total = 0.0f;
    for (int i = 0; i < (blockDim.x >> 5); ++i) total += s_sum[i];
    for (int d = tid; d < HD; d += blockDim.x) {
        float acc = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) acc += s_acc[i * HD + d];
        o[d] = acc / total;
    }
}


// Debug: one thread per (token, head), fully sequential (no warp reduction).
template <int HD>
__global__ void olala_softcap_attn_seq_kernel(const float* __restrict__ Q,
        const float* __restrict__ K, const float* __restrict__ V, float* __restrict__ O,
        int q_len, int kv_len, int num_heads, int num_kv_heads, float softcap) {
    int h = blockIdx.y, qi = blockIdx.x;
    if (h >= num_heads || qi >= q_len) return;
    int kv_h = h / (num_heads / num_kv_heads);
    int q_pos = kv_len - q_len + qi;
    const float* q = Q + ((size_t)qi*num_heads+h)*HD;
    float* o = O + ((size_t)qi*num_heads+h)*HD;
    float mx=-1e30f, sum=0.0f; float acc[HD];
    for(int d=0;d<HD;d++) acc[d]=0.0f;
    float scores[512];
    for(int s=0;s<=q_pos;s++){
        const float* k=K+((size_t)s*num_kv_heads+kv_h)*HD;
        float dot=0.0f;
        for(int d=0;d<HD;d++) dot+=q[d]*k[d];
        dot/=(float)HD;
        if(softcap>0.0f) dot=softcap*tanhf(dot/softcap);
        scores[s]=dot; if(dot>mx) mx=dot;
    }
    for(int s=0;s<=q_pos;s++){ float w=expf(scores[s]-mx); sum+=w;
        const float* v=V+((size_t)s*num_kv_heads+kv_h)*HD;
        for(int d=0;d<HD;d++) acc[d]+=w*v[d]; }
    for(int d=0;d<HD;d++) o[d]=acc[d]/sum;
}
void launch_olala_softcap_attention_seq(const float* Q,const float* K,const float* V,float* O,
        int q_len,int kv_len,int num_heads,int num_kv_heads,int head_dim,float softcap,cudaStream_t stream){
    stream=forge::cuda::route(stream);
    dim3 grid(q_len,num_heads);
    if(head_dim==128) olala_softcap_attn_seq_kernel<128><<<grid,1,0,stream>>>(Q,K,V,O,q_len,kv_len,num_heads,num_kv_heads,softcap);
}

void launch_olala_softcap_attention(const float* Q, const float* K, const float* V, float* O,
                                    int q_len, int kv_len, int num_heads, int num_kv_heads,
                                    int head_dim, float softcap, cudaStream_t stream) {
    stream = forge::cuda::route(stream);
    dim3 grid(q_len, num_heads);
    int threads = 128;
#define LAUNCH(HD) olala_softcap_attn_kernel<HD><<<grid, threads, 0, stream>>>(Q, K, V, O, q_len, kv_len, num_heads, num_kv_heads, softcap)
    switch (head_dim) {
        case 64:  LAUNCH(64);  break;
        case 128: LAUNCH(128); break;
        default: fprintf(stderr, "[olala] softcap attn: unsupported head_dim=%d\n", head_dim); break;
    }
#undef LAUNCH
}

}  // namespace cuda
}  // namespace forge

#endif  // USE_CUDA
