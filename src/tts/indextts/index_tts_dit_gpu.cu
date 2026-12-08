#include "forge/cuda_kernels.h"
#include "forge/tts/common/gpu_gemm.h"
#include "forge/tts/indextts/index_tts_dit_gpu.h"

#ifdef USE_CUDA

#    include <cublas_v2.h>
#    include <cuda_fp16.h>
#    include <cuda_runtime.h>

#    include <cfloat>
#    include <cmath>
#    include <cstdlib>

namespace forge {
namespace tts {
namespace indextts {

namespace {

constexpr int D = 512, H = 8, HD = 64, NL = 13, FF = 1536;
constexpr int MEL = 80, WN_LAYERS = 8, WN_CH = 512, GCOUT = 2 * WN_CH * WN_LAYERS;

inline int blocks(int n) {
    return (n + 255) / 256;
}

__global__ void k_f32_to_f16(const float* in, __half* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = __float2half(in[i]);
}

// ---- elementwise -----------------------------------------------------------
__global__ void k_timestep(const float* freqs, float t, float* e) {
    int i = threadIdx.x;
    if (i < 128) {
        float a = 1000.f * t * freqs[i];
        e[i] = cosf(a);
        e[i + 128] = sinf(a);
    }
}
__global__ void k_concat_xin(const float* x, const float* p, const float* cp, const float* style,
                             float* xin, int T) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * 864)
        return;
    int t = idx / 864, c = idx % 864;
    if (c < MEL)
        xin[idx] = x[t * MEL + c];
    else if (c < 2 * MEL)
        xin[idx] = p[t * MEL + c - MEL];
    else if (c < 2 * MEL + D)
        xin[idx] = cp[t * D + c - 2 * MEL];
    else
        xin[idx] = style[c - 2 * MEL - D];
}
__global__ void k_concat_skip(const float* h, const float* sk, float* cat, int T) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * 2 * D)
        return;
    int t = idx / (2 * D), c = idx % (2 * D);
    cat[idx] = c < D ? h[t * D + c] : sk[t * D + c - D];
}
__global__ void k_concat_hx(const float* h, const float* x, float* cat, int T) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * (D + MEL))
        return;
    int t = idx / (D + MEL), c = idx % (D + MEL);
    cat[idx] = c < D ? h[t * D + c] : x[t * MEL + c - D];
}

// adaLN RMSNorm: out = in*rsqrt(mean(in^2)+eps)*gamma*weight + bias
__global__ void k_rmsnorm_adaln(const float* in, const float* gamma, const float* weight,
                                const float* bias, float* out, int T) {
    int t = blockIdx.x, c = threadIdx.x;
    __shared__ float s[D];
    float v = (c < D) ? in[t * D + c] : 0.f;
    s[c] = v * v;
    __syncthreads();
    for (int st = D / 2; st > 0; st >>= 1) {
        if (c < st)
            s[c] += s[c + st];
        __syncthreads();
    }
    float inv = rsqrtf(s[0] / D + 1e-5f);
    if (c < D)
        out[t * D + c] = v * inv * gamma[c] * weight[c] + bias[c];
}

// split qkv [T,3D] -> qb/kb/vb [H,T,HD] with RoPE on q,k
__global__ void k_split_qkv_rope(const float* qkv, float* qb, float* kb, float* vb, int T) {
    int h = blockIdx.x, idx = blockIdx.y * blockDim.x + threadIdx.x;
    if (idx >= T * HD)
        return;
    int t = idx / HD, d = idx % HD, src = t * (3 * D) + h * HD + d;
    qb[h * T * HD + idx] = qkv[src];
    kb[h * T * HD + idx] = qkv[src + D];
    vb[h * T * HD + idx] = qkv[src + 2 * D];
    if ((d & 1) == 0) {
        float freq = 1.f / powf(10000.f, (float)d / HD);
        float ang = (float)t * freq, cs = cosf(ang), sn = sinf(ang);
        int a = h * T * HD + t * HD + d;
        float qa = qb[a], qb1 = qb[a + 1];
        qb[a] = qa * cs - qb1 * sn;
        qb[a + 1] = qb1 * cs + qa * sn;
        float ka = kb[a], kb1 = kb[a + 1];
        kb[a] = ka * cs - kb1 * sn;
        kb[a + 1] = kb1 * cs + ka * sn;
    }
}

__global__ void k_softmax(float* scores, int T) {
    int row = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    float* s = scores + h * T * T + row;  // column-major: key j at s[j*T]
    __shared__ float sm[256];
    float mx = -FLT_MAX;
    for (int j = tid; j < T; j += 256)
        mx = fmaxf(mx, s[j * T]);
    sm[tid] = mx;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st)
            sm[tid] = fmaxf(sm[tid], sm[tid + st]);
        __syncthreads();
    }
    mx = sm[0];
    __syncthreads();
    float sum = 0.f;
    for (int j = tid; j < T; j += 256) {
        float e = expf(s[j * T] - mx);
        s[j * T] = e;
        sum += e;
    }
    sm[tid] = sum;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st)
            sm[tid] += sm[tid + st];
        __syncthreads();
    }
    float inv = 1.f / sm[0];
    for (int j = tid; j < T; j += 256)
        s[j * T] *= inv;
}
__global__ void k_transpose_attn(const float* ob, float* attn, int T) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D)
        return;
    int t = idx / D, x = idx % D, h = x / HD, d = x % HD;
    attn[idx] = ob[h * T * HD + t * HD + d];
}

__global__ void k_gated(const float* xi, const float* gcond, float* acts, int T, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * T)
        return;
    int c = idx / T, t = idx % T;
    float a = xi[idx] + gcond[c * T + t];
    float b = xi[(C + c) * T + t] + gcond[(C + c) * T + t];
    acts[idx] = tanhf(a) / (1.f + expf(-b));
}
__global__ void k_res_skip_update(float* wx, const float* rs, float* skip, int T, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * T)
        return;
    int c = idx / T, t = idx % T;
    wx[idx] += rs[c * T + t];
    skip[idx] += rs[(C + c) * T + t];
}
__global__ void k_layernorm_mod(const float* wx, const float* shift, const float* scale, float* out,
                                int T, int C) {
    int t = blockIdx.x, c = threadIdx.x;
    __shared__ float s[512];
    float v = (c < C) ? wx[c * T + t] : 0.f;
    s[c] = v;
    __syncthreads();
    for (int st = C / 2; st > 0; st >>= 1) {
        if (c < st)
            s[c] += s[c + st];
        __syncthreads();
    }
    float mean = s[0] / C;
    __syncthreads();
    float d = v - mean;
    s[c] = d * d;
    __syncthreads();
    for (int st = C / 2; st > 0; st >>= 1) {
        if (c < st)
            s[c] += s[c + st];
        __syncthreads();
    }
    float inv = rsqrtf(s[0] / C + 1e-6f);
    if (c < C)
        out[c * T + t] = d * inv * (1.f + scale[c]) + shift[c];
}

}  // namespace

// ---- IndexTtsDiTGpu --------------------------------------------------------
IndexTtsDiTGpu::~IndexTtsDiTGpu() {
#    ifdef USE_CUDA
    // Named FP32 scratch buffers and the weight registry live in GpuModule and
    // are released by its destructor; only the FP16 mirrors and CUDA graph are
    // module-specific.
    for (auto& kv : hbufs_)
        if (kv.second.p)
            cudaFree(kv.second.p);
    for (auto& kv : whalf_)
        if (kv.second)
            cudaFree(kv.second);
    if (graph_.exec)
        cudaGraphExecDestroy((cudaGraphExec_t)graph_.exec);
    if (graph_.graph)
        cudaGraphDestroy((cudaGraph_t)graph_.graph);
#    endif
}

void* IndexTtsDiTGpu::half_buf(const std::string& name, size_t n) {
    auto& b = hbufs_[name];
    if (b.n < n) {
        if (b.p)
            cudaFree(b.p);
        cudaMalloc(&b.p, n * sizeof(__half));
        b.n = n;
    }
    return b.p;
}

bool IndexTtsDiTGpu::init(const std::unordered_map<std::string, std::vector<float>>& w,
                          const std::unordered_map<std::string, std::vector<float>>& wn,
                          GpuGemm* gemm) {
#    ifdef USE_CUDA
    // Register both weight maps and resolve the name -> device pointer table.
    if (!upload_weights(w, wn, gemm))
        return false;

    // FP16 mirrors for tensor-core GEMM (fp32 accumulate keeps accuracy).
    auto upload_half = [&](const std::string& name, const std::vector<float>& h) {
        std::vector<__half> hh(h.size());
        for (size_t i = 0; i < h.size(); ++i)
            hh[i] = __float2half(h[i]);
        void* p = nullptr;
        if (cudaMalloc(&p, h.size() * sizeof(__half)) != cudaSuccess)
            return;
        cudaMemcpy(p, hh.data(), h.size() * sizeof(__half), cudaMemcpyHostToDevice);
        whalf_[name] = p;
    };
    for (const auto& kv : w)
        upload_half(kv.first, kv.second);
    for (const auto& kv : wn)
        upload_half(kv.first, kv.second);
#    else
    (void)w;
    (void)wn;
    (void)gemm;
#    endif
    return ok_;
}

void IndexTtsDiTGpu::launches(int T, float t, float* dx, float* dprompt, float* dstyle,
                              float* dcond, float* dout) {
#    ifdef USE_CUDA
    auto& gg = *gemm_;
    cublasHandle_t ch = gg.cublas();
    const float alpha = 1.f, beta = 0.f;
    auto W = [&](const std::string& k) -> const float* { return wdev_.at(k); };
    // G: y[r,o] = x[r,i] @ W[o,i] + b[o]. All device pointers.
    // Rows >= 8 go through FP16 tensor cores with FP32 accumulate; tiny
    // (modulation / timestep) projections stay FP32 to avoid convert overhead.
    auto G = [&](const float* x, int rows, int in, const std::string& wn, const std::string& bn,
                 int out, float* y) {
        const float* b = bn.empty() ? nullptr : W(bn);
        auto wh = whalf_.find(wn);
        if (rows >= 8 && wh != whalf_.end()) {
            const int n = rows * in;
            __half* xh = static_cast<__half*>(half_buf("_gx", (size_t)n));
            k_f32_to_f16<<<blocks(n), 256>>>(x, xh, n);
            cublasGemmEx(ch, CUBLAS_OP_T, CUBLAS_OP_N, out, rows, in, &alpha, wh->second,
                         CUDA_R_16F, in, xh, CUDA_R_16F, in, &beta, y, CUDA_R_32F, out,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        } else {
            cublasSgemm(ch, CUBLAS_OP_T, CUBLAS_OP_N, out, rows, in, &alpha, W(wn), in, x, in,
                        &beta, y, out);
        }
        if (b)
            ::forge::cuda::launch_add_bias_rows_inplace(y, b, rows, out, 0);
    };
    // CONV: channel-first [Cin,T] -> [Cout,T], via im2col + GEMM.
    auto CONV = [&](const float* x, int Cin, const std::string& wn, const std::string& bn, int Cout,
                    int K, int pad, float* out) {
        const int dim = Cin * K;
        float* M = buf("_im2col", (size_t)dim * T);
        ::forge::cuda::launch_im2col_conv1d_cf(x, M, T, Cin, K, T, 1, 1, pad, K == 5, 0);
        auto wh = whalf_.find(wn);
        if (wh != whalf_.end()) {
            const int n = dim * T;
            __half* Mh = static_cast<__half*>(half_buf("_im2col_h", (size_t)n));
            k_f32_to_f16<<<blocks(n), 256>>>(M, Mh, n);
            // C[T,Cout] col-major == out[Cout,T] row-major
            cublasGemmEx(ch, CUBLAS_OP_N, CUBLAS_OP_N, T, Cout, dim, &alpha, Mh, CUDA_R_16F, T,
                         wh->second, CUDA_R_16F, dim, &beta, out, CUDA_R_32F, T, CUBLAS_COMPUTE_32F,
                         CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        } else {
            cublasSgemm(ch, CUBLAS_OP_N, CUBLAS_OP_N, T, Cout, dim, &alpha, M, T, W(wn), dim, &beta,
                        out, T);
        }
        if (!bn.empty())
            ::forge::cuda::launch_add_bias_channels_inplace(out, W(bn), Cout, T, 0);
    };

    // 1. timestep embeddings
    float *te = buf("te", 256), *t1 = buf("t1", D);
    k_timestep<<<1, 128>>>(W("t_embedder.freqs"), t, te);
    {
        float* hh = buf("_hh", D);
        G(te, 1, 256, "t_embedder.mlp.0.weight", "t_embedder.mlp.0.bias", D, hh);
        ::forge::cuda::launch_silu(hh, hh, D, 0);
        G(hh, 1, D, "t_embedder.mlp.2.weight", "t_embedder.mlp.2.bias", D, t1);
    }

    // 2. cond projection + merge
    float* condp = buf("condp", (size_t)T * D);
    G(dcond, T, 512, "cond_projection.weight", "cond_projection.bias", D, condp);
    float* xin = buf("xin", (size_t)T * 864);
    k_concat_xin<<<blocks(T * 864), 256>>>(dx, dprompt, condp, dstyle, xin, T);
    float* h = buf("h", (size_t)T * D);
    G(xin, T, 864, "cond_x_merge_linear.weight", "cond_x_merge_linear.bias", D, h);
    float *an = buf("an", (size_t)T * D), *qkv = buf("qkv", (size_t)T * 3 * D);
    float *qb = buf("qb", (size_t)H * T * HD), *kb = buf("kb", (size_t)H * T * HD);
    float *vb = buf("vb", (size_t)H * T * HD), *scores = buf("scores", (size_t)H * T * T);
    float *ob = buf("ob", (size_t)H * T * HD), *attn = buf("attn", (size_t)T * D);
    float *ah = buf("ah", (size_t)T * D), *fn = buf("fn", (size_t)T * D);
    float *f1 = buf("f1", (size_t)T * FF), *f3 = buf("f3", (size_t)T * FF);
    float *f2 = buf("f2", (size_t)T * D), *proj = buf("proj", 2 * D);
    float* cat = buf("cat", (size_t)T * 2 * D);
    const float sc = 1.f / sqrtf((float)HD);

    for (int li = 0; li < NL; ++li) {
        std::string P = "transformer.layers." + std::to_string(li) + ".";
        if (li > NL / 2) {
            const float* sk = buf("skip" + std::to_string(12 - li), (size_t)T * D);
            k_concat_skip<<<blocks(T * 2 * D), 256>>>(h, sk, cat, T);
            G(cat, T, 2 * D, P + "skip_in_linear.weight", P + "skip_in_linear.bias", D, h);
        }
        G(t1, 1, D, P + "attention_norm.project_layer.weight",
          P + "attention_norm.project_layer.bias", 2 * D, proj);
        k_rmsnorm_adaln<<<T, D>>>(h, W(P + "attention_norm.norm.weight"), proj, proj + D, an, T);

        G(an, T, D, P + "attention.wqkv.weight", "", 3 * D, qkv);
        k_split_qkv_rope<<<dim3(H, blocks(T * HD)), 256>>>(qkv, qb, kb, vb, T);
        cublasSgemmStridedBatched(ch, CUBLAS_OP_T, CUBLAS_OP_N, T, T, HD, &sc, qb, HD,
                                  (long long)T * HD, kb, HD, (long long)T * HD, &beta, scores, T,
                                  (long long)T * T, H);
        k_softmax<<<dim3(T, H), 256>>>(scores, T);
        cublasSgemmStridedBatched(ch, CUBLAS_OP_N, CUBLAS_OP_T, HD, T, T, &alpha, vb, HD,
                                  (long long)T * HD, scores, T, (long long)T * T, &beta, ob, HD,
                                  (long long)T * HD, H);
        k_transpose_attn<<<blocks(T * D), 256>>>(ob, attn, T);
        G(attn, T, D, P + "attention.wo.weight", "", D, ah);
        ::forge::cuda::launch_add_inplace(h, ah, T * D, 0);
        G(t1, 1, D, P + "ffn_norm.project_layer.weight", P + "ffn_norm.project_layer.bias", 2 * D,
          proj);
        k_rmsnorm_adaln<<<T, D>>>(h, W(P + "ffn_norm.norm.weight"), proj, proj + D, fn, T);
        G(fn, T, D, P + "feed_forward.w1.weight", "", FF, f1);
        G(fn, T, D, P + "feed_forward.w3.weight", "", FF, f3);
        ::forge::cuda::launch_silu_multiply(f1, f3, f1, T * FF, 0);
        G(f1, T, FF, P + "feed_forward.w2.weight", "", D, f2);
        ::forge::cuda::launch_add_inplace(h, f2, T * D, 0);
        if (li < NL / 2) {
            float* sk = buf("skip" + std::to_string(li), (size_t)T * D);
            cudaMemcpy(sk, h, (size_t)T * D * sizeof(float), cudaMemcpyDeviceToDevice);
        }
    }
    // final norm + skip_linear
    {
        std::string P = "transformer.norm.";
        G(t1, 1, D, P + "project_layer.weight", P + "project_layer.bias", 2 * D, proj);
        k_rmsnorm_adaln<<<T, D>>>(h, W(P + "norm.weight"), proj, proj + D, h, T);
    }
    {
        float* hx = buf("hx", (size_t)T * (D + MEL));
        k_concat_hx<<<blocks(T * (D + MEL)), 256>>>(h, dx, hx, T);
        G(hx, T, D + MEL, "skip_linear.weight", "skip_linear.bias", D, h);
    }

    // conv1 -> wx [C,T]
    float* cw = buf("cw", (size_t)T * WN_CH);
    G(h, T, D, "conv1.weight", "conv1.bias", WN_CH, cw);
    float* wx = buf("wx", (size_t)WN_CH * T);
    ::forge::cuda::launch_transpose(cw, wx, T, WN_CH, 0);

    // t_embedder2
    float *te2 = buf("te2", 256), *t2emb = buf("t2emb", WN_CH);
    k_timestep<<<1, 128>>>(W("t_embedder2.freqs"), t, te2);
    {
        float* hh = buf("_hh", WN_CH);
        G(te2, 1, 256, "t_embedder2.mlp.0.weight", "t_embedder2.mlp.0.bias", WN_CH, hh);
        ::forge::cuda::launch_silu(hh, hh, WN_CH, 0);
        G(hh, 1, WN_CH, "t_embedder2.mlp.2.weight", "t_embedder2.mlp.2.bias", WN_CH, t2emb);
    }

    // cond_layer K=1 conv -> gcond [GCOUT,T]
    float* gcond = buf("gcond", (size_t)GCOUT * T);
    {
        float* t2c = buf("t2c", (size_t)WN_CH * T);
        ::forge::cuda::launch_replicate_rows(t2emb, t2c, WN_CH, T, 0);
        CONV(t2c, WN_CH, "wavenet.cond_layer.conv.conv.__folded",
             "wavenet.cond_layer.conv.conv.bias", GCOUT, 1, 0, gcond);
    }
    float* skip_acc = buf("skip_acc", (size_t)WN_CH * T);
    cudaMemset(skip_acc, 0, (size_t)WN_CH * T * sizeof(float));
    float *xi = buf("xi", (size_t)2 * WN_CH * T), *acts = buf("acts", (size_t)WN_CH * T);
    float* rs = buf("rs", (size_t)2 * WN_CH * T);
    for (int i = 0; i < WN_LAYERS; ++i) {
        std::string P = "wavenet.in_layers." + std::to_string(i) + ".conv.conv.";
        CONV(wx, WN_CH, P + "__folded", P + "bias", 2 * WN_CH, 5, 2, xi);
        k_gated<<<blocks(WN_CH * T), 256>>>(xi, gcond + (size_t)i * 2 * WN_CH * T, acts, T, WN_CH);
        std::string RP = "wavenet.res_skip_layers." + std::to_string(i) + ".conv.conv.";
        bool last = (i == WN_LAYERS - 1);
        CONV(acts, WN_CH, RP + "__folded", RP + "bias", last ? WN_CH : 2 * WN_CH, 1, 0, rs);
        if (last)
            ::forge::cuda::launch_add_inplace(skip_acc, rs, WN_CH * T, 0);
        else
            k_res_skip_update<<<blocks(WN_CH * T), 256>>>(wx, rs, skip_acc, T, WN_CH);
    }
    // res_projection -> wx = skip_acc + rp
    {
        float* rp = buf("rp", (size_t)WN_CH * T);
        G(h, T, D, "res_projection.weight", "res_projection.bias", WN_CH, rp);
        float* rpt = buf("rpt", (size_t)WN_CH * T);
        ::forge::cuda::launch_transpose(rp, rpt, T, WN_CH, 0);
        ::forge::cuda::launch_add_arrays(skip_acc, rpt, wx, WN_CH * T, 0);
    }

    // final adaLN modulation + LayerNorm over C
    {
        float* tc = buf("tc", D);
        cudaMemcpy(tc, t1, D * sizeof(float), cudaMemcpyDeviceToDevice);
        ::forge::cuda::launch_silu(tc, tc, D, 0);
        float* mod = buf("mod", 2 * WN_CH);
        G(tc, 1, D, "final_layer.adaLN_modulation.1.weight", "final_layer.adaLN_modulation.1.bias",
          2 * WN_CH, mod);
        k_layernorm_mod<<<T, WN_CH>>>(wx, mod, mod + WN_CH, wx, T, WN_CH);
    }

    // final linear (folded weight_norm) + conv2 -> out [T,MEL]
    {
        float* fin = buf("fin", (size_t)T * WN_CH);
        ::forge::cuda::launch_transpose(wx, fin, WN_CH, T, 0);
        float* fo = buf("fo", (size_t)T * WN_CH);
        G(fin, T, WN_CH, "final_layer.linear.__folded", "final_layer.linear.bias", WN_CH, fo);
        G(fo, T, WN_CH, "conv2.weight", "conv2.bias", MEL, dout);
    }
#    endif
}

bool IndexTtsDiTGpu::forward(const float* x, const float* prompt_x, int T, float t,
                             const float* style, const float* cond, float* out) {
#    ifdef USE_CUDA
    if (!ok_)
        return false;
    const size_t nb = (size_t)T;
    float *dx = buf("in_x", nb * MEL), *dp = buf("in_prompt", nb * MEL);
    float *ds = buf("in_style", 192), *dc = buf("in_cond", nb * D);
    float* dout = buf("out", nb * MEL);
    cudaMemcpy(dx, x, nb * MEL * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dp, prompt_x, nb * MEL * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(ds, style, 192 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dc, cond, nb * D * sizeof(float), cudaMemcpyHostToDevice);
    launches(T, t, dx, dp, ds, dc, dout);
    cudaMemcpy(out, dout, nb * MEL * sizeof(float), cudaMemcpyDeviceToHost);
    return true;
#    else
    (void)x;
    (void)prompt_x;
    (void)T;
    (void)t;
    (void)style;
    (void)cond;
    (void)out;
    return false;
#    endif
}

void IndexTtsDiTGpu::capture(int T) {
    (void)T; /* optional: graph capture later */
}
bool IndexTtsDiTGpu::replay(int T, const float* x, const float* prompt_x, const float* style,
                            const float* cond, float* out) {
    return forward(x, prompt_x, T, 0.f, style, cond, out);
}

}  // namespace indextts
}  // namespace tts
}  // namespace forge

#endif  // USE_CUDA
