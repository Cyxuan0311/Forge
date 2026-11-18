// ============================================================================
// Device kernels for the Qwen3-TTS codec GPU path (see tts_cuda_kernels.h).
// ============================================================================

#include "forge/tts/common/tts_cuda_kernels.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace forge {
namespace tts {
namespace cuda {
namespace {

__device__ inline float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

// out[n] = dot(x, W_row_n) with W kept in BF16 on the device. One warp owns one
// row; each lane reads 16 B (8 weights), so a warp iteration covers 512
// contiguous bytes and keeps four loads in flight. The predictor streams its
// whole weight set every step, so this is a pure bandwidth kernel.
__global__ void gemv_transB_bf16_kernel(const float* __restrict__ x,
                                        const uint16_t* __restrict__ W, float* __restrict__ out,
                                        int K, int N) {
    const int warp = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    if (warp >= N) return;
    const uint16_t* __restrict__ row = W + (size_t)warp * (size_t)K;
    const int vec = K & ~7;  // elements covered by the 8-wide path
    float sum = 0.f;
    for (int base = lane * 8; base < vec; base += 32 * 8) {
        const uint4 v = *reinterpret_cast<const uint4*>(row + base);
        const uint32_t raw[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float w0 = __uint_as_float((raw[i] & 0xffffu) << 16);
            const float w1 = __uint_as_float(raw[i] & 0xffff0000u);
            sum += x[base + 2 * i] * w0 + x[base + 2 * i + 1] * w1;
        }
    }
    for (int k = vec + lane; k < K; k += 32)
        sum += x[k] * __uint_as_float((uint32_t)row[k] << 16);
    sum = warp_sum(sum);
    if (lane == 0) out[warp] = sum;
}

__global__ void rope_neox_kernel(float* x, int n_head, int d_head, int pos, float theta) {
    const int row = blockIdx.x;  // token * n_head + head
    const int t = row / n_head;
    const int half = d_head / 2;
    float* r = x + (size_t)row * d_head;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        const float freq = (float)(pos + t) * powf(theta, -2.f * (float)i / (float)d_head);
        const float c = cosf(freq), s = sinf(freq);
        const float a = r[i], b = r[i + half];
        r[i] = a * c - b * s;
        r[i + half] = a * s + b * c;
    }
}

__global__ void rmsnorm_rows_kernel(float* x, const float* w, int cols, float eps) {
    const int row = blockIdx.x;
    float* r = x + (size_t)row * cols;
    __shared__ float red[32];
    float local = 0.f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) local += r[i] * r[i];
    local = warp_sum(local);
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) red[wid] = local;
    __syncthreads();
    if (wid == 0) {
        const int nw = (blockDim.x + 31) >> 5;
        float v = (threadIdx.x < nw) ? red[threadIdx.x] : 0.f;
        v = warp_sum(v);
        if (threadIdx.x == 0) red[0] = rsqrtf(v / (float)cols + eps);
    }
    __syncthreads();
    const float s = red[0];
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        r[i] = w ? (r[i] * s * w[i]) : (r[i] * s);
    }
}

__global__ void layernorm_rows_kernel(float* x, const float* w, const float* b, int cols,
                                      float eps) {
    const int row = blockIdx.x;
    float* r = x + (size_t)row * cols;
    __shared__ float red[64];
    float s1 = 0.f, s2 = 0.f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        s1 += r[i];
        s2 += r[i] * r[i];
    }
    s1 = warp_sum(s1);
    s2 = warp_sum(s2);
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) {
        red[wid] = s1;
        red[32 + wid] = s2;
    }
    __syncthreads();
    if (wid == 0) {
        const int nw = (blockDim.x + 31) >> 5;
        float v1 = (threadIdx.x < nw) ? red[threadIdx.x] : 0.f;
        float v2 = (threadIdx.x < nw) ? red[32 + threadIdx.x] : 0.f;
        v1 = warp_sum(v1);
        v2 = warp_sum(v2);
        if (threadIdx.x == 0) {
            const float mean = v1 / (float)cols;
            const float var = v2 / (float)cols - mean * mean;
            red[0] = mean;
            red[1] = rsqrtf(var + eps);
        }
    }
    __syncthreads();
    const float mean = red[0], inv = red[1];
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        r[i] = (r[i] - mean) * inv * w[i] + b[i];
    }
}

__global__ void snake_kernel(float* x, const float* a, const float* b, int total, int channels) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int c = i % channels;
    const float s = sinf(a[c] * x[i]);
    x[i] += s * s * b[c];
}

__global__ void gelu_kernel(float* x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    x[i] = 0.5f * v * (1.f + erff(v * 0.70710678118654752f));
}

__global__ void silu_mul_kernel(float* g, const float* u, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = g[i];
    g[i] = (v / (1.f + expf(-v))) * u[i];
}

__global__ void add_kernel(float* dst, const float* src, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void add_scaled_kernel(float* dst, const float* src, const float* ls, int cols, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float s = ls ? ls[i % cols] : 1.f;
    dst[i] += src[i] * s;
}

__global__ void add_bias_rows_kernel(float* x, const float* b, int cols, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] += b[i % cols];
}

__global__ void dwconv_causal_kernel(const float* xfull, const float* w, const float* b, float* out,
                                     int T_out, int C, int K) {
    const int t = blockIdx.x;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float s = 0.f;
        for (int k = 0; k < K; ++k) s += xfull[(size_t)(t + k) * C + c] * w[c * K + k];
        out[(size_t)t * C + c] = s + (b ? b[c] : 0.f);
    }
}

// One block per (query, head); 32 threads cooperate on the d_head dot product.
__global__ void attn_decode_kernel(const float* q, const float* kc, const float* vc, float* out,
                                   int kv_len, int n_head_kv, int group, int d_head, float scale) {
    const int h = blockIdx.x;
    const int hkv = h / group;  // GQA: `group` query heads share one kv head
    const int lane = threadIdx.x;
    const float* qh = q + (size_t)h * d_head;
    __shared__ float scores[64];
    __shared__ float total;

    for (int p = 0; p < kv_len; ++p) {
        const float* kh = kc + (size_t)p * (size_t)n_head_kv * d_head + (size_t)hkv * d_head;
        float s = 0.f;
        for (int i = lane; i < d_head; i += 32) s += qh[i] * kh[i];
        s = warp_sum(s);
        if (lane == 0) scores[p] = s * scale;
    }
    __syncthreads();
    if (lane == 0) {
        float mx = -1e30f;
        for (int p = 0; p < kv_len; ++p) mx = fmaxf(mx, scores[p]);
        float den = 0.f;
        for (int p = 0; p < kv_len; ++p) {
            scores[p] = expf(scores[p] - mx);
            den += scores[p];
        }
        total = den;
    }
    __syncthreads();
    float* oh = out + (size_t)h * d_head;
    for (int i = lane; i < d_head; i += 32) oh[i] = 0.f;
    __syncthreads();
    for (int p = 0; p < kv_len; ++p) {
        const float w = scores[p] / total;
        const float* vh = vc + (size_t)p * (size_t)n_head_kv * d_head + (size_t)hkv * d_head;
        for (int i = lane; i < d_head; i += 32) oh[i] += w * vh[i];
    }
}

__global__ void attn_window_kernel(const float* q, const float* kwin, const float* vwin,
                                   float* attn, int nkeys, int prefix, int n_head, int n_head_kv,
                                   int d_head, int window, int tfm_pos, float scale) {
    const int i = blockIdx.x;  // query index within the new chunk
    const int h = blockIdx.y;  // head
    const int group = n_head / n_head_kv;
    const int hkv = h / group;
    const int lane = threadIdx.x;
    const int qd = n_head * d_head;
    const int kvd = n_head_kv * d_head;
    extern __shared__ float scores[];  // nkeys

    const float* qh = q + (size_t)i * qd + (size_t)h * d_head;
    for (int j = 0; j < nkeys; ++j) {
        bool valid;
        if (j < prefix) {
            valid = ((float)(j + tfm_pos) > (float)(prefix - 0.5f)) && (j >= i);
        } else {
            const int t = j - prefix;
            valid = (t <= i) && ((i - t) < window);
        }
        if (!valid) {
            if (lane == 0) scores[j] = -1e30f;
            continue;
        }
        const float* kh = kwin + (size_t)j * kvd + (size_t)hkv * d_head;
        float s = 0.f;
        for (int d = lane; d < d_head; d += 32) s += qh[d] * kh[d];
        s = warp_sum(s);
        if (lane == 0) scores[j] = s * scale;
    }
    __syncthreads();
    __shared__ float total;
    if (lane == 0) {
        float mx = -1e30f;
        for (int j = 0; j < nkeys; ++j) mx = fmaxf(mx, scores[j]);
        float den = 0.f;
        for (int j = 0; j < nkeys; ++j) {
            scores[j] = scores[j] > -1e29f ? expf(scores[j] - mx) : 0.f;
            den += scores[j];
        }
        total = den;
    }
    __syncthreads();
    float* oh = attn + (size_t)i * qd + (size_t)h * d_head;
    for (int d = lane; d < d_head; d += 32) oh[d] = 0.f;
    __syncthreads();
    for (int j = 0; j < nkeys; ++j) {
        if (scores[j] <= 0.f) continue;  // masked / fully-masked row
        const float w = scores[j] / total;
        const float* vh = vwin + (size_t)j * kvd + (size_t)hkv * d_head;
        for (int d = lane; d < d_head; d += 32) oh[d] += w * vh[d];
    }
}

__global__ void clamp_kernel(const float* src, float* dst, int n, float lo, float hi) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = fminf(hi, fmaxf(lo, src[i]));
}

__global__ void convt_scatter_add_kernel(float* y_full, const float* yk, int T, int OC, int k,
                                         int stride) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = T * OC;
    if (idx >= total) return;
    const int t = idx / OC, c = idx % OC;
    y_full[(size_t)(t * stride + k) * OC + c] += yk[idx];
}

__global__ void convt_tail_kernel(const float* y, const float* tail, float* out, int trim, int emit,
                                  int OC) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = emit * OC;
    if (idx >= total) return;
    const int r = idx / OC, c = idx % OC;
    const float base = y[(size_t)r * OC + c];
    out[(size_t)r * OC + c] = (r < trim) ? (base + tail[(size_t)r * OC + c]) : base;
}

// ---- SNAC decoder ----
// Tensors are [T, C] (time-major, channels contiguous), matching the GEMM
// outputs produced by ops::matmul_transB.

// Depthwise Conv1d with symmetric zero padding and dilation.
__global__ void dwconv_same_kernel(const float* x, const float* w, const float* b, float* out,
                                   int T, int C, int K, int dilation, int pad) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * C) return;
    const int t = idx / C, c = idx % C;
    float s = b ? b[c] : 0.f;
    const float* wc = w + (size_t)c * K;
    for (int k = 0; k < K; ++k) {
        const int src = t + k * dilation - pad;
        if (src >= 0 && src < T) s += x[(size_t)src * C + c] * wc[k];
    }
    out[idx] = s;
}

// Dense Conv1d with symmetric zero padding, for the small output layers
// (768 -> 1 style shapes) where an im2col GEMM would be pointless.
__global__ void conv1d_small_kernel(const float* x, const float* w, const float* b, float* out,
                                    int T, int IC, int OC, int K) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * OC) return;
    const int t = idx / OC, o = idx % OC;
    const int pad = (K - 1) / 2;
    float s = b ? b[o] : 0.f;
    const float* wr = w + (size_t)o * IC * K;
    for (int k = 0; k < K; ++k) {
        const int src = t + k - pad;
        if (src < 0 || src >= T) continue;
        const float* xr = x + (size_t)src * IC;
        for (int i = 0; i < IC; ++i) s += xr[i] * wr[i * K + k];
    }
    out[idx] = s;
}

// One tap of a strided transposed conv: out[t * stride + off, c] += yk[t, c].
__global__ void convt_scatter_off_kernel(float* out, const float* yk, int T, int OC, int T_out,
                                         int stride, int offset) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * OC) return;
    const int t = idx / OC, c = idx % OC;
    const int dst = t * stride + offset;
    if (dst < 0 || dst >= T_out) return;
    out[(size_t)dst * OC + c] += yk[idx];
}

// z[t * stride + r, c] += y[t, c]: the SNAC quantizer sums its three levels at
// the finest latent rate by repeating each coarse code `stride` times.
__global__ void repeat_interleave_add_kernel(float* z, const float* y, int T, int C, int stride) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * C) return;
    const int t = idx / C, c = idx % C;
    for (int r = 0; r < stride; ++r) z[(size_t)(t * stride + r) * C + c] += y[idx];
}

__global__ void tanh_kernel(float* x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = tanhf(x[i]);
}

inline int cdiv(int a, int b) { return (a + b - 1) / b; }

}  // namespace

void launch_gemv_transB_bf16(const float* x, const uint16_t* W, float* out, int K, int N) {
    if (N <= 0) return;
    const int warps_per_block = 8;
    const int blocks = (N + warps_per_block - 1) / warps_per_block;
    gemv_transB_bf16_kernel<<<blocks, warps_per_block * 32>>>(x, W, out, K, N);
}

void launch_rope_neox(float* x, int n_tok, int n_head, int d_head, int pos, float theta) {
    if (n_tok <= 0) return;
    const int threads = d_head / 2 < 32 ? 32 : (d_head / 2 > 1024 ? 1024 : d_head / 2);
    rope_neox_kernel<<<n_tok * n_head, threads>>>(x, n_head, d_head, pos, theta);
}

void launch_rmsnorm_rows_inplace(float* x, const float* w, int rows, int cols, float eps) {
    if (rows <= 0) return;
    int threads = cols < 32 ? 32 : (cols > 1024 ? 1024 : cols);
    rmsnorm_rows_kernel<<<rows, threads>>>(x, w, cols, eps);
}

void launch_layernorm_rows_inplace(float* x, const float* w, const float* b, int rows, int cols,
                                   float eps) {
    if (rows <= 0) return;
    int threads = cols < 32 ? 32 : (cols > 1024 ? 1024 : cols);
    layernorm_rows_kernel<<<rows, threads>>>(x, w, b, cols, eps);
}

void launch_snake_inplace(float* x, const float* a, const float* b, int total, int channels) {
    if (total <= 0) return;
    snake_kernel<<<cdiv(total, 256), 256>>>(x, a, b, total, channels);
}

void launch_gelu_inplace(float* x, int n) {
    if (n <= 0) return;
    gelu_kernel<<<cdiv(n, 256), 256>>>(x, n);
}

void launch_silu_mul_inplace(float* g, const float* u, int n) {
    if (n <= 0) return;
    silu_mul_kernel<<<cdiv(n, 256), 256>>>(g, u, n);
}

void launch_add_inplace(float* dst, const float* src, int n) {
    if (n <= 0) return;
    add_kernel<<<cdiv(n, 256), 256>>>(dst, src, n);
}

void launch_add_scaled_inplace(float* dst, const float* src, const float* ls, int rows, int cols) {
    if (rows <= 0) return;
    const int n = rows * cols;
    add_scaled_kernel<<<cdiv(n, 256), 256>>>(dst, src, ls, cols, n);
}

void launch_add_bias_rows(float* x, const float* b, int rows, int cols) {
    if (!b || rows <= 0) return;
    const int n = rows * cols;
    add_bias_rows_kernel<<<cdiv(n, 256), 256>>>(x, b, cols, n);
}

// ---- SNAC decoder ----

void launch_dwconv_same(const float* x, const float* w, const float* b, float* out, int T, int C,
                        int K, int dilation) {
    if (T <= 0) return;
    const int pad = ((K - 1) * dilation) / 2;
    const int n = T * C;
    dwconv_same_kernel<<<cdiv(n, 256), 256>>>(x, w, b, out, T, C, K, dilation, pad);
}

void launch_conv1d_small(const float* x, const float* w, const float* b, float* out, int T, int IC,
                         int OC, int K) {
    if (T <= 0) return;
    const int n = T * OC;
    conv1d_small_kernel<<<cdiv(n, 256), 256>>>(x, w, b, out, T, IC, OC, K);
}

void launch_convt_scatter_off(float* out, const float* yk, int T, int OC, int T_out, int stride,
                              int offset) {
    if (T <= 0) return;
    const int n = T * OC;
    convt_scatter_off_kernel<<<cdiv(n, 256), 256>>>(out, yk, T, OC, T_out, stride, offset);
}

void launch_repeat_interleave_add(float* z, const float* y, int T, int C, int stride) {
    if (T <= 0) return;
    const int n = T * C;
    repeat_interleave_add_kernel<<<cdiv(n, 256), 256>>>(z, y, T, C, stride);
}

void launch_tanh_inplace(float* x, int n) {
    if (n <= 0) return;
    tanh_kernel<<<cdiv(n, 256), 256>>>(x, n);
}

void launch_dwconv_causal(const float* xfull, const float* w, const float* b, float* out, int T_out,
                          int C, int K) {
    if (T_out <= 0) return;
    int threads = C < 32 ? 32 : (C > 1024 ? 1024 : C);
    dwconv_causal_kernel<<<T_out, threads>>>(xfull, w, b, out, T_out, C, K);
}

void launch_attn_decode(const float* q, const float* kc, const float* vc, float* out, int kv_len,
                        int n_head, int n_head_kv, int d_head, float scale) {
    if (kv_len <= 0) return;
    const int group = n_head / n_head_kv;
    attn_decode_kernel<<<n_head, 32>>>(q, kc, vc, out, kv_len, n_head_kv, group, d_head, scale);
}

void launch_attn_window(const float* q, const float* kwin, const float* vwin, float* attn, int N,
                        int nkeys, int prefix, int n_head, int n_head_kv, int d_head, int window,
                        int tfm_pos, float scale) {
    if (N <= 0) return;
    const size_t smem = (size_t)nkeys * sizeof(float);
    dim3 grid(N, n_head);
    attn_window_kernel<<<grid, 32, smem>>>(q, kwin, vwin, attn, nkeys, prefix, n_head, n_head_kv,
                                           d_head, window, tfm_pos, scale);
}

void launch_clamp(const float* src, float* dst, int n, float lo, float hi) {
    if (n <= 0) return;
    clamp_kernel<<<cdiv(n, 256), 256>>>(src, dst, n, lo, hi);
}

void launch_convt_scatter_add(float* y_full, const float* yk, int T, int OC, int k, int stride) {
    if (T <= 0) return;
    const int total = T * OC;
    convt_scatter_add_kernel<<<cdiv(total, 256), 256>>>(y_full, yk, T, OC, k, stride);
}

void launch_convt_tail(const float* y, const float* tail, float* out, int trim, int emit, int OC) {
    if (emit <= 0) return;
    convt_tail_kernel<<<cdiv(emit * OC, 256), 256>>>(y, tail, out, trim, emit, OC);
}

void device_copy(void* dst, const void* src, size_t bytes) {
    if (bytes) cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, 0);
}

void host_to_device_copy(void* dst, const void* src, size_t bytes) {
    if (bytes) cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, 0);
}

void device_to_host_copy(void* dst, const void* src, size_t bytes) {
    if (bytes) cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, 0);
}

void device_zero(void* dst, size_t bytes) {
    if (bytes) cudaMemsetAsync(dst, 0, bytes, 0);
}

}  // namespace cuda
}  // namespace tts
}  // namespace forge
