#include "forge/cuda_olala.h"

#ifdef USE_CUDA

#    include <cmath>
#    include <cstdio>

#    include "forge/cuda_stream_route.h"

namespace forge {
namespace cuda {

// One block per token row. Reduction over `dim` via a single block with
// warp shuffle (threads <= 1024; dim handled in a strided loop).
__global__ void olala_geodesic_kernel(const float* __restrict__ x, const float* __restrict__ g,
                                      float scale, float bias, int il, float* __restrict__ out,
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
    if (lane == 0) {
        s_xx[warp] = xx;
        s_xg[warp] = xg;
    }
    __syncthreads();
    if (warp == 0) {
        float sx = (lane < (blockDim.x >> 5)) ? s_xx[lane] : 0.0f;
        float sg = (lane < (blockDim.x >> 5)) ? s_xg[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            sx += __shfl_down_sync(0xffffffff, sx, off);
            sg += __shfl_down_sync(0xffffffff, sg, off);
        }
        if (lane == 0) {
            s_xx[0] = sx;
            s_xg[0] = sg;
        }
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
    for (int off = 16; off > 0; off >>= 1)
        tn2 += __shfl_down_sync(0xffffffff, tn2, off);
    if (lane == 0)
        s_tn2[warp] = tn2;
    __syncthreads();
    if (warp == 0) {
        float st = (lane < (blockDim.x >> 5)) ? s_tn2[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1)
            st += __shfl_down_sync(0xffffffff, st, off);
        if (lane == 0)
            s_tn2[0] = st;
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

__global__ void olala_l2_norm_kernel(const float* __restrict__ x, float* __restrict__ out, int dim,
                                     float eps) {
    int r = blockIdx.x;
    const float* xr = x + (size_t)r * dim;
    float* yr = out + (size_t)r * dim;
    __shared__ float s_ss[32];
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float ss = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x)
        ss += xr[i] * xr[i];
    for (int off = 16; off > 0; off >>= 1)
        ss += __shfl_down_sync(0xffffffff, ss, off);
    if (lane == 0)
        s_ss[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? s_ss[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_down_sync(0xffffffff, v, off);
        if (lane == 0)
            s_ss[0] = v;
    }
    __syncthreads();
    float inv = rsqrtf(s_ss[0] + eps);
    for (int i = tid; i < dim; i += blockDim.x)
        yr[i] = xr[i] * inv;
}

void launch_olala_l2_norm(const float* x, float* out, int rows, int dim, float eps,
                          cudaStream_t stream) {
    stream = forge::cuda::route(stream);
    int threads = 256;
    olala_l2_norm_kernel<<<rows, threads, 0, stream>>>(x, out, dim, eps);
}

__global__ void olala_relu2_kernel(const float* __restrict__ x, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = fmaxf(x[i], 0.0f);
        out[i] = v * v;
    }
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
__global__ void olala_softcap_attn_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                                          const float* __restrict__ V, float* __restrict__ O,
                                          int q_len, int kv_len, int num_heads, int num_kv_heads,
                                          float softcap) {
    int h = blockIdx.y;
    int qi = blockIdx.x;
    if (h >= num_heads || qi >= q_len)
        return;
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
    for (int d = tid; d < HD; d += blockDim.x)
        s_q[d] = q[d];
    __syncthreads();

    float local_max = -1e30f, local_sum = 0.0f;
    float local_acc[HD];
#    pragma unroll
    for (int d = 0; d < HD; ++d)
        local_acc[d] = 0.0f;

    for (int s = tid; s <= q_pos; s += blockDim.x) {
        const float* k = K + ((size_t)s * num_kv_heads + kv_h) * HD;
        float dot = 0.0f;
#    pragma unroll
        for (int d = 0; d < HD; ++d)
            dot += s_q[d] * k[d];
        dot *= SCALE;
        if (softcap > 0.0f)
            dot = softcap * tanhf(dot / softcap);
        float new_max = fmaxf(local_max, dot);
        float corr = expf(local_max - new_max);
        float w = expf(dot - new_max);
        local_sum = local_sum * corr + w;
#    pragma unroll
        for (int d = 0; d < HD; ++d)
            local_acc[d] = local_acc[d] * corr + w * V[((size_t)s * num_kv_heads + kv_h) * HD + d];
        local_max = new_max;
    }

    // warp reduce max/sum
    float mx = local_max;
    for (int off = 16; off > 0; off >>= 1)
        mx = fmaxf(mx, __shfl_down_sync(0xffffffff, mx, off));
    if (lane == 0)
        s_max[warp] = mx;
    __syncthreads();
    float gmax = s_max[0];
    for (int i = 1; i < (blockDim.x >> 5); ++i)
        gmax = fmaxf(gmax, s_max[i]);
    // rescale across warps
    float r = expf(local_max - gmax);
    float sm = local_sum * r;
    for (int off = 16; off > 0; off >>= 1)
        sm += __shfl_down_sync(0xffffffff, sm, off);
    if (lane == 0)
        s_sum[warp] = sm;
    for (int d = 0; d < HD; ++d) {
        float a = local_acc[d] * r;
        for (int off = 16; off > 0; off >>= 1)
            a += __shfl_down_sync(0xffffffff, a, off);
        if (lane == 0)
            s_acc[warp * HD + d] = a;
    }
    __syncthreads();
    float total = 0.0f;
    for (int i = 0; i < (blockDim.x >> 5); ++i)
        total += s_sum[i];
    for (int d = tid; d < HD; d += blockDim.x) {
        float acc = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i)
            acc += s_acc[i * HD + d];
        o[d] = acc / total;
    }
}

// Debug: one thread per (token, head), fully sequential (no warp reduction).
template <int HD>
__global__ void olala_softcap_attn_seq_kernel(const float* __restrict__ Q,
                                              const float* __restrict__ K,
                                              const float* __restrict__ V, float* __restrict__ O,
                                              int q_len, int kv_len, int num_heads,
                                              int num_kv_heads, float softcap) {
    int h = blockIdx.y, qi = blockIdx.x;
    if (h >= num_heads || qi >= q_len)
        return;
    int kv_h = h / (num_heads / num_kv_heads);
    int q_pos = kv_len - q_len + qi;
    const float* q = Q + ((size_t)qi * num_heads + h) * HD;
    float* o = O + ((size_t)qi * num_heads + h) * HD;
    float mx = -1e30f, sum = 0.0f;
    float acc[HD];
    for (int d = 0; d < HD; d++)
        acc[d] = 0.0f;
    float scores[512];
    for (int s = 0; s <= q_pos; s++) {
        const float* k = K + ((size_t)s * num_kv_heads + kv_h) * HD;
        float dot = 0.0f;
        for (int d = 0; d < HD; d++)
            dot += q[d] * k[d];
        dot /= (float)HD;
        if (softcap > 0.0f)
            dot = softcap * tanhf(dot / softcap);
        scores[s] = dot;
        if (dot > mx)
            mx = dot;
    }
    for (int s = 0; s <= q_pos; s++) {
        float w = expf(scores[s] - mx);
        sum += w;
        const float* v = V + ((size_t)s * num_kv_heads + kv_h) * HD;
        for (int d = 0; d < HD; d++)
            acc[d] += w * v[d];
    }
    for (int d = 0; d < HD; d++)
        o[d] = acc[d] / sum;
}
void launch_olala_softcap_attention_seq(const float* Q, const float* K, const float* V, float* O,
                                        int q_len, int kv_len, int num_heads, int num_kv_heads,
                                        int head_dim, float softcap, cudaStream_t stream) {
    stream = forge::cuda::route(stream);
    dim3 grid(q_len, num_heads);
    if (head_dim == 128)
        olala_softcap_attn_seq_kernel<128>
            <<<grid, 1, 0, stream>>>(Q, K, V, O, q_len, kv_len, num_heads, num_kv_heads, softcap);
}

void launch_olala_softcap_attention(const float* Q, const float* K, const float* V, float* O,
                                    int q_len, int kv_len, int num_heads, int num_kv_heads,
                                    int head_dim, float softcap, cudaStream_t stream) {
    stream = forge::cuda::route(stream);
    dim3 grid(q_len, num_heads);
    int threads = 128;
#    define LAUNCH(HD)                                               \
        olala_softcap_attn_kernel<HD><<<grid, threads, 0, stream>>>( \
            Q, K, V, O, q_len, kv_len, num_heads, num_kv_heads, softcap)
    switch (head_dim) {
    case 64:
        LAUNCH(64);
        break;
    case 128:
        LAUNCH(128);
        break;
    default:
        fprintf(stderr, "[olala] softcap attn: unsupported head_dim=%d\n", head_dim);
        break;
    }
#    undef LAUNCH
}

// ---- TPA low-rank expansion ----
__global__ void olala_tpa_expand_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                        float* __restrict__ out, int Hn, int R, int Dh) {
    // one thread per (t, hn, d)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int HnDh = Hn * Dh;
    int total = gridDim.x * blockDim.x;  // covered by grid stride below
    (void)total;
    // decode idx -> t, hn, d  (we pass L via grid; use flat over L*Hn*Dh)
    // caller launches enough blocks for L*Hn*Dh; we derive d fastest.
    int d = idx % Dh;
    int hn = (idx / Dh) % Hn;
    int t = idx / (Dh * Hn);
    float s = 0.0f;
    for (int r = 0; r < R; ++r)
        s += B[((size_t)t * R + r) * Dh + d] * A[(size_t)t * Hn * R + hn * R + r];
    out[(size_t)t * HnDh + hn * Dh + d] = s / (float)R;
}

void launch_olala_tpa_expand(const float* A, const float* B, float* out, int L, int Hn, int R,
                             int Dh, cudaStream_t stream) {
    stream = forge::cuda::route(stream);
    size_t n = (size_t)L * Hn * Dh;
    int threads = 256;
    int blocks = (int)((n + threads - 1) / threads);
    olala_tpa_expand_kernel<<<blocks, threads, 0, stream>>>(A, B, out, Hn, R, Dh);
}

// ---- token shift ----
__global__ void olala_token_shift_kernel(const float* __restrict__ cur,
                                         const float* __restrict__ cache_prev,
                                         const float* __restrict__ a, float* __restrict__ out,
                                         int Hn, int Dh) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int HnDh = Hn * Dh;
    int d = idx % Dh;
    int hn = (idx / Dh) % Hn;
    int t = idx / HnDh;
    // a is the raw shift-logit projection; apply sigmoid (CPU reference does
    // sigmoid(proj) * pos_mask). alpha is zeroed at t=0 (doc-start).
    float av = (t == 0) ? 0.0f : (1.0f / (1.0f + expf(-a[(size_t)t * Hn + hn])));
    size_t o = (size_t)t * HnDh + hn * Dh + d;
    // t=0 uses cached previous (from prior batch); t>0 uses this batch's t-1.
    float pv = (t == 0) ? cache_prev[hn * Dh + d] : cur[o - HnDh];
    out[o] = pv * av + cur[o] * (1.0f - av);
}

void launch_olala_token_shift(const float* cur, const float* cache_prev, const float* a, float* out,
                              int L, int Hn, int Dh, cudaStream_t stream) {
    stream = forge::cuda::route(stream);
    size_t n = (size_t)L * Hn * Dh;
    int threads = 256;
    int blocks = (int)((n + threads - 1) / threads);
    olala_token_shift_kernel<<<blocks, threads, 0, stream>>>(cur, cache_prev, a, out, Hn, Dh);
}

// ---- scalable softmax Q pre-scale ----
__global__ void olala_q_scale_kernel(const float* __restrict__ Q, const float* __restrict__ scaler,
                                     float* __restrict__ out, int H, int Dh, float wsize) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int HDh = H * Dh;
    int d = idx % Dh;
    int h = (idx / Dh) % H;
    int t = idx / HDh;
    float lp = logf(fminf((float)(t + 1), wsize));
    size_t o = (size_t)t * HDh + h * Dh + d;
    out[o] = Q[o] * lp * scaler[h];
}

void launch_olala_q_scale(const float* Q, const float* scaler, float* out, int L, int H, int Dh,
                          float wsize, cudaStream_t stream) {
    stream = forge::cuda::route(stream);
    size_t n = (size_t)L * H * Dh;
    int threads = 256;
    int blocks = (int)((n + threads - 1) / threads);
    olala_q_scale_kernel<<<blocks, threads, 0, stream>>>(Q, scaler, out, H, Dh, wsize);
}

// ---- diff gate ----
__global__ void olala_diff_gate_kernel(const float* __restrict__ attn,
                                       const float* __restrict__ lam,
                                       const float* __restrict__ gate, float* __restrict__ out,
                                       int Hn, int snr, int Dh, float gate_b) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int Hs = Hn * snr;
    int HDh = (Hn * (snr + 1)) * Dh;
    int d = idx % Dh;
    int hs = (idx / Dh) % Hs;
    int t = idx / (Hs * Dh);
    int hn = hs / snr;
    int k = hs - hn * snr;
    int sig_h = hn * (snr + 1) + k;
    int noi_h = hn * (snr + 1) + snr;
    // lam is the raw lambda projection; CPU reference applies sigmoid.
    float l = 1.0f / (1.0f + expf(-lam[(size_t)t * Hn + hn]));
    float sv = attn[(size_t)t * HDh + sig_h * Dh + d];
    float nv = attn[(size_t)t * HDh + noi_h * Dh + d];
    float g = gate[(size_t)t * Hs * Dh + hs * Dh + d] + gate_b;
    float gs = g / (1.0f + expf(-g));
    out[(size_t)t * Hs * Dh + hs * Dh + d] = (sv - nv * l) * gs;
}

void launch_olala_diff_gate(const float* attn, const float* lam, const float* gate, float* out,
                            int L, int Hn, int snr, int Dh, float gate_b, cudaStream_t stream) {
    stream = forge::cuda::route(stream);
    size_t n = (size_t)L * Hn * snr * Dh;
    int threads = 256;
    int blocks = (int)((n + threads - 1) / threads);
    olala_diff_gate_kernel<<<blocks, threads, 0, stream>>>(attn, lam, gate, out, Hn, snr, Dh,
                                                           gate_b);
}

// ---- Mamba3-MIMO prep ----
__device__ __forceinline__ float olala_softplus(float x) {
    return x > 0.0f ? x + logf(1.0f + expf(-x)) : logf(1.0f + expf(x));
}

// grid=(H, L), block=128 (one thread per Dqk element). Each block handles one
// (t,h): B/C norm+bias -> qf/kf, MIMO v/w, discretisation, angle+rotary.
__global__ void olala_m3_prep_kernel(const float* __restrict__ ps, const float* __restrict__ pd,
                                     const float* __restrict__ bn, const float* __restrict__ cn,
                                     const float* __restrict__ bb, const float* __restrict__ cb,
                                     const float* __restrict__ mx, const float* __restrict__ mz,
                                     const float* __restrict__ mo, const float* __restrict__ dtb,
                                     const float* __restrict__ ds, float* __restrict__ ang,
                                     const float* __restrict__ ang_prev, float* __restrict__ qf,
                                     float* __restrict__ kf, float* __restrict__ vf,
                                     float* __restrict__ wf, float* __restrict__ alpha,
                                     float* __restrict__ beta, float* __restrict__ gamma, int H,
                                     int R, int Dqk, int Dv, int A, float eps, int t) {
    int h = blockIdx.x;
    int d = threadIdx.x;  // 0..Dqk-1 (128)
    int per_head = 2 * Dv + 3;
    const int BC = R * Dqk;  // 512
    const float* prow = ps + (size_t)h * per_head;
    const float* drow = pd;
    const float* ang_raw = drow + 2 * BC;

    // --- discretisation (thread 0) ---
    __shared__ float sa, sb, sg;
    if (d == 0) {
        float dt = olala_softplus(prow[2 * Dv + 0] + dtb[h]);
        float aneg = -olala_softplus(prow[2 * Dv + 1]);
        if (aneg > -1e-4f)
            aneg = -1e-4f;
        sa = expf(aneg * dt);  // alpha
        float tr = 1.0f / (1.0f + expf(-prow[2 * Dv + 2]));
        sb = (1.0f - tr) * dt * sa;  // beta
        sg = tr * dt;                // gamma
        alpha[h] = sa;
        beta[h] = sb;
        gamma[h] = sg;
    }
    __syncthreads();

    // --- B/C norm + bias -> qf/kf. B/C shared across heads, per (r,d). ---
    // Each thread handles d for all R ranks of head h.
    // norm reduction over Dqk needs all threads; do per-r sequentially with __syncthreads.
    for (int r = 0; r < R; ++r) {
        __shared__ float sbn, scn;
        float bv = drow[r * Dqk + d];
        float cv = drow[BC + r * Dqk + d];
        // reduce sum of squares
        __shared__ float partb[128], partc[128];
        partb[d] = bv * bv;
        partc[d] = cv * cv;
        __syncthreads();
        for (int stride = 64; stride > 0; stride >>= 1) {
            if (d < stride) {
                partb[d] += partb[d + stride];
                partc[d] += partc[d + stride];
            }
            __syncthreads();
        }
        if (d == 0) {
            sbn = rsqrtf(partb[0] / Dqk + eps);
            scn = rsqrtf(partc[0] / Dqk + eps);
        }
        __syncthreads();
        size_t oq = (size_t)h * R * Dqk + (size_t)r * Dqk + d;
        size_t obias = ((size_t)h * R + r) * Dqk + d;
        kf[oq] = (bv * sbn) * bn[d] + bb[obias];
        qf[oq] = (cv * scn) * cn[d] + cb[obias];
    }
    __syncthreads();

    // --- MIMO v/w: per (r, p), p=0..Dv-1; Dv=64 <= 128 threads ---
    if (d < Dv) {
        const float* xv = prow + Dv;
        const float* zv = prow;
        float dt = olala_softplus(prow[2 * Dv + 0] + dtb[h]);
        for (int r = 0; r < R; ++r) {
            size_t ow = (size_t)h * R * Dv + (size_t)r * Dv + d;
            size_t om = ((size_t)h * R + r) * Dv + d;
            float xval = xv[d] * mx[om];
            float zval = zv[d] * mz[om];
            vf[ow] = xval;
            float silu = zval / (1.0f + expf(-zval));
            wf[ow] = silu * mo[om];
        }
    }
    __syncthreads();

    // --- angle update + rotary on qf/kf (all R) ---
    // angle[h,A] shared across tokens (sequential across t via grid order assumption:
    // grid.y = t, but blocks run concurrently -> need per-token angle state).
    // We store angle per (t,h): angle[(t*H+h)*A+i] via a scratch passed in `ang`.
    // Caller allocates ang[L,H,A].
    const float dt = olala_softplus(prow[2 * Dv + 0] + dtb[h]);
    const int quarter = Dqk / 4;  // 32; rotary pair is (i, i+quarter) = (i, i+32)
    const int pair_off = quarter;
    __shared__ float cs[32], sn[32];
    if (d < A) {
        // angle for this (t,h): use previous token's angle if t>0
        float prev = ang_prev ? ang_prev[h * A + d] : 0.0f;
        float a = prev + tanhf(ang_raw[d]) * 3.14159265f * dt;
        a = a - 6.28318531f * rintf(a * 0.15915494f);
        ang[h * A + d] = a;
        cs[d] = cosf(a);
        sn[d] = sinf(a);
    }
    __syncthreads();
    if (d < quarter) {
        for (int r = 0; r < R; ++r) {
            size_t oq = (size_t)h * R * Dqk + (size_t)r * Dqk;
            size_t ok = oq;
            float q0 = qf[oq + d], q2 = qf[oq + d + pair_off];
            qf[oq + d] = q0 * cs[d] - q2 * sn[d];
            qf[oq + d + pair_off] = q0 * sn[d] + q2 * cs[d];
            float k0 = kf[ok + d], k2 = kf[ok + d + pair_off];
            kf[ok + d] = k0 * cs[d] - k2 * sn[d];
            kf[ok + d + pair_off] = k0 * sn[d] + k2 * cs[d];
        }
    }
}

void launch_olala_m3_prep(const float* ps, const float* pd, const float* bn, const float* cn,
                          const float* bb, const float* cb, const float* mx, const float* mz,
                          const float* mo, const float* dtb, const float* ds, float* angle,
                          float* qf, float* kf, float* vf, float* wf, float* alpha, float* beta,
                          float* gamma, int L, int H, int R, int Dqk, int Dv, int A, float eps,
                          cudaStream_t stream) {
    stream = forge::cuda::route(stream);
    // angle recurrence is sequential across tokens: launch one kernel per token
    // on the same stream so t reads t-1's angle (grid.y is only 0 for each launch).
    for (int t = 0; t < L; ++t) {
        dim3 grid(H, 1);
        // offset the ps/pd/qf/... pointers by token t, pass t via a dedicated launch
        olala_m3_prep_kernel<<<grid, 128, 0, stream>>>(
            ps + (size_t)t * H * (2 * Dv + 3), pd + (size_t)t * (2 * R * Dqk + A), bn, cn, bb, cb,
            mx, mz, mo, dtb, ds, angle + (size_t)t * H * A,
            (t > 0) ? (const float*)(angle + (size_t)(t - 1) * H * A) : nullptr,
            qf + (size_t)t * H * R * Dqk, kf + (size_t)t * H * R * Dqk, vf + (size_t)t * H * R * Dv,
            wf + (size_t)t * H * R * Dv, alpha + (size_t)t * H, beta + (size_t)t * H,
            gamma + (size_t)t * H, H, R, Dqk, Dv, A, eps, t);
    }
}

// ---- Mamba3-MIMO state sweep ----
// One block per value head; 4 warps cover the 128 state dimensions of one
// warps per value head instead of walking them serially in one warp.  Kst/kf/qf
// stay in the block's L1 across all 8 value-head groups.
__global__ void olala_m3_sweep_kernel(const float* __restrict__ qf, const float* __restrict__ kf,
                                      const float* __restrict__ vf, const float* __restrict__ wf,
                                      const float* __restrict__ alpha,
                                      const float* __restrict__ beta,
                                      const float* __restrict__ gamma, const float* __restrict__ ds,
                                      float* __restrict__ S, float* __restrict__ Kst,
                                      float* __restrict__ Vst, float* __restrict__ y, int L, int H,
                                      int R, int Dqk, int Dv) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int local_p = warp >> 2;  // 0..7 value heads
    const int chunk = warp & 3;     // 0..3 state-dim chunks
    __shared__ float sm[8][4];

    const size_t hq = (size_t)h * R * Dqk;
    const size_t hv = (size_t)h * R * Dv;
    const size_t hs = (size_t)h * Dv * Dqk;
    const float dh = ds[h];

    for (int t = 0; t < L; ++t) {
        const float a = alpha[(size_t)t * H + h], b = beta[(size_t)t * H + h],
                    g = gamma[(size_t)t * H + h];
        const size_t tq = (size_t)t * H * R * Dqk + hq;
        const size_t tv = (size_t)t * H * R * Dv + hv;
        const size_t th = (size_t)t * H + h;

        for (int pbase = 0; pbase < Dv; pbase += 8) {
            const int p = pbase + local_p;
            float vp[4], vfv[4], wfv[4];
            if (p < Dv) {
#    pragma unroll
                for (int r = 0; r < R; ++r) {
                    vp[r] = Vst[hv + (size_t)r * Dv + p];
                    vfv[r] = vf[tv + (size_t)r * Dv + p];
                    wfv[r] = wf[tv + (size_t)r * Dv + p];
                }
            }
            float acc = 0.f;
            if (p < Dv) {
                const int d = chunk * 32 + lane;
                const size_t si = hs + (size_t)p * Dqk + d;
                float s = S[si];
                float kv_prev = 0.f, kv = 0.f, qw = 0.f;
#    pragma unroll
                for (int r = 0; r < R; ++r) {
                    kv_prev += vp[r] * Kst[hq + (size_t)r * Dqk + d];
                    kv += vfv[r] * kf[tq + (size_t)r * Dqk + d];
                    qw += wfv[r] * qf[tq + (size_t)r * Dqk + d];
                }
                s = a * s + b * kv_prev + g * kv;
                acc += s * qw;
                S[si] = s;
            }
#    pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                acc += __shfl_down_sync(0xffffffffu, acc, off);
            if (lane == 0 && p < Dv)
                sm[local_p][chunk] = acc;
            __syncthreads();
            if (tid < 8) {
                const int pp = pbase + tid;
                if (pp < Dv) {
                    float sum = sm[tid][0] + sm[tid][1] + sm[tid][2] + sm[tid][3];
                    float dseed = 0.f;
#    pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const float vv = vf[tv + (size_t)r * Dv + pp];
                        const float wv = wf[tv + (size_t)r * Dv + pp];
                        dseed += dh * wv * vv;
                        Vst[hv + (size_t)r * Dv + pp] = vv;
                    }
                    y[th * Dv + pp] = sum + dseed;
                }
            }
            __syncthreads();
        }
        __syncthreads();
        for (int i = tid; i < R * Dqk; i += 1024)
            Kst[hq + i] = kf[tq + i];
        __syncthreads();
    }
}

void launch_olala_m3_sweep(const float* qf, const float* kf, const float* vf, const float* wf,
                           const float* alpha, const float* beta, const float* gamma,
                           const float* ds, float* S, float* Kst, float* Vst, float* y, int L,
                           int H, int R, int Dqk, int Dv, cudaStream_t stream) {
    stream = forge::cuda::route(stream);
    olala_m3_sweep_kernel<<<H, 1024, 0, stream>>>(qf, kf, vf, wf, alpha, beta, gamma, ds, S, Kst,
                                                  Vst, y, L, H, R, Dqk, Dv);
}

}  // namespace cuda
}  // namespace forge

#endif  // USE_CUDA
