#include "forge/tts/indextts/index_tts_bigvgan_gpu.h"
#include "forge/tts/indextts/index_tts_gpu_gemm.h"

#ifdef USE_CUDA

#    include <cuda_runtime.h>
#    include <cublas_v2.h>
#    include <cmath>
#    include <cstdio>
#    include <cstdlib>

namespace forge {
namespace tts {
namespace indextts {

namespace {

constexpr int MEL = 80, INIT = 1536, N_UP = 6;
constexpr int UP_RATES[N_UP] = {4, 4, 2, 2, 2, 2};
constexpr int UP_KERNELS[N_UP] = {8, 8, 4, 4, 4, 4};
constexpr int RES_KERNELS[3] = {3, 7, 11};
constexpr int RES_DIL[3][3] = {{1, 3, 5}, {1, 3, 5}, {1, 3, 5}};

inline int blocks(int n) { return (n + 255) / 256; }

// Conv1d im2col: x [Cin,T] channels-first -> M[(ic*K+k)*T+t] = x[ic,t*stride+k*dil-pad]
// transpose [T,C] row-major -> [C,T] row-major
__global__ void k_transpose_fc(const float* x, float* y, int C, int T) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * T) return;
    int c = idx / T, t = idx % T;
    y[c * T + t] = x[t * C + c];
}
__global__ void k_im2col(const float* x, float* M, int Cin, int T, int K,
                         int stride, int pad, int dil) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= Cin * K * T) return;
    int t = idx % T, rest = idx / T, k = rest % K, ic = rest / K;
    int si = t * stride + k * dil - pad;
    M[idx] = (si >= 0 && si < T) ? x[ic * T + si] : 0.f;
}

// Alias up FIR: in [C,T] replicate-padded by 5; convT K=12 stride=2, crop 15.
// uz[ch,2T+k] = 2 * sum_{j: (15+k-j) even} up[ch,(15+k-j)/2] * uf[j],
// where up[p] = in[ch, clamp(p-5,0,T-1)].
__global__ void k_alias_up(const float* in, const float* uf, float* uz, int C, int T) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * 2 * T) return;
    int ch = idx / (2 * T), k = idx % (2 * T);
    const float* inch = in + ch * T;
    float s = 0.f;
    for (int j = 0; j < 12; ++j) {
        int q = 15 + k - j;
        if (q & 1) continue;
        int p = q >> 1;
        int xi = p - 5;
        if (xi < 0) xi = 0; else if (xi >= T) xi = T - 1;
        s += inch[xi] * uf[j];
    }
    uz[idx] = 2.f * s;
}

// SnakeBeta per channel: v + sin(v*a)^2/(b+1e-9), a=exp(alpha), b=exp(beta).
__global__ void k_snake(float* uz, const float* alpha, const float* beta, int C, int T) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * 2 * T) return;
    int ch = idx / (2 * T);
    float a = expf(alpha[ch]), b = expf(beta[ch]);
    float v = uz[idx], s = sinf(v * a);
    uz[idx] = v + (s * s) / (b + 1e-9f);
}

// Alias down FIR: uz [C,2T] replicate-padded, conv K=12 stride=2.
// out[ch,t] = sum_k uz[ch, clamp(t*2+k-5,0,2T-1)] * df[k].
__global__ void k_alias_down(const float* uz, const float* df, float* out, int C, int T) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * T) return;
    int ch = idx / T, t = idx % T;
    const float* chz = uz + ch * 2 * T;
    float s = 0.f;
    for (int k = 0; k < 12; ++k) {
        int xi = t * 2 + k - 5;
        if (xi < 0) xi = 0; else if (xi >= 2 * T) xi = 2 * T - 1;
        s += chz[xi] * df[k];
    }
    out[idx] = s;
}

// transposed-conv scatter: R[(co*K+k)*T+t] -> out[co, t*rate+k-pad] += R.
__global__ void k_convT_scatter(const float* R, float* out, int Cout, int T,
                                int K, int rate, int pad) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= Cout * K * T) return;
    int t = idx % T, rest = idx / T, k = rest % K, co = rest / K;
    int to = t * rate + k - pad;
    int Tout = T * rate;
    if (to >= 0 && to < Tout) atomicAdd(&out[co * Tout + to], R[idx]);
}

__global__ void k_add(float* x, const float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}
__global__ void k_scale(float* x, float s, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= s;
}
__global__ void k_add_bias_cf(float* y, const float* b, int C, int T) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < C * T) y[i] += b[i / T];
}
__global__ void k_clamp(const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float v = x[i]; y[i] = v < -1.f ? -1.f : (v > 1.f ? 1.f : v); }
}

}  // namespace

IndexTtsBigVganGpu::~IndexTtsBigVganGpu() {
#ifdef USE_CUDA
    for (auto& kv : bufs_) if (kv.second.p) cudaFree(kv.second.p);
#endif
}

float* IndexTtsBigVganGpu::buf(const std::string& name, size_t n) {
    auto& b = bufs_[name];
    if (b.n < n) { if (b.p) cudaFree(b.p); cudaMalloc(&b.p, n * sizeof(float)); b.n = n; }
    return b.p;
}

bool IndexTtsBigVganGpu::init(const std::unordered_map<std::string, std::vector<float>>& w,
                              GpuGemm* gemm) {
#ifdef USE_CUDA
    gemm_ = gemm;
    if (!gemm_ || !gemm_->ready()) return false;
    gemm_->register_all(w);
    for (const auto& kv : w) wdev_[kv.first] = gemm_->device_weight(kv.first);
    ok_ = !wdev_.empty();
#else
    (void)w; (void)gemm;
#endif
    return ok_;
}

void IndexTtsBigVganGpu::launches(int T, float* dm, float* dout) {
#ifdef USE_CUDA
    auto& gg = *gemm_;
    cublasHandle_t ch = gg.cublas();
    const float alpha = 1.f, beta = 0.f;
    auto W = [&](const std::string& k) -> const float* {
        auto it = wdev_.find(k);
        return it == wdev_.end() ? nullptr : it->second;
    };

    // Dense Conv1d [Cin,T] -> [Cout,T].
    auto CONV = [&](const float* x, int Cin, int Cout, const std::string& wn,
                    const std::string& bn, int K, int pad, int dil, int stride, float* y) {
        const int dim = Cin * K;
        float* M = buf("_im2col", (size_t)dim * T);
        k_im2col<<<blocks(dim * T), 256>>>(x, M, Cin, T, K, stride, pad, dil);
        cublasSgemm(ch, CUBLAS_OP_N, CUBLAS_OP_N, T, Cout, dim, &alpha,
                    M, T, W(wn), dim, &beta, y, T);
        if (!bn.empty()) {
            const float* bp = W(bn);
            if (bp) k_add_bias_cf<<<blocks(Cout * T), 256>>>(y, bp, Cout, T);
        }
    };
    // alias_activation [C,T] -> [C,T]
    auto ALIAS = [&](const float* x, int C, const std::string& pre, float* out) {
        float* uz = buf("_uz", (size_t)C * 2 * T);
        k_alias_up<<<blocks(C * 2 * T), 256>>>(x, W(pre + "upsample.filter"), uz, C, T);
        k_snake<<<blocks(C * 2 * T), 256>>>(uz, W(pre + "act.alpha"), W(pre + "act.beta"), C, T);
        k_alias_down<<<blocks(C * T), 256>>>(uz, W(pre + "downsample.lowpass.filter"), out, C, T);
    };

    // conv_pre: mel [T,80] -> channels-first [80,T]
    float* dmcf = buf("dmcf", (size_t)MEL * T);
    k_transpose_fc<<<blocks(MEL * T), 256>>>(dm, dmcf, MEL, T);
    float* x = buf("x", (size_t)INIT * T);
    CONV(dmcf, MEL, INIT, "generator.conv_pre.weight__folded", "generator.conv_pre.bias",
         7, 3, 1, 1, x);

    for (int ui = 0; ui < N_UP; ++ui) {
        const int cin = INIT / (1 << ui), cout = INIT / (1 << (ui + 1));
        const int rate = UP_RATES[ui], ker = UP_KERNELS[ui], pad = (ker - rate) / 2;
        const int Tout = T * rate;
        // upsample convT: repacked weight W2 [Cout*K, Cin] (uploaded as __folded_t)
        float* R = buf("_ctR", (size_t)cout * ker * T);
        float* y = buf("y" + std::to_string(ui), (size_t)cout * Tout);
        cudaMemset(y, 0, (size_t)cout * Tout * sizeof(float));
        cublasSgemm(ch, CUBLAS_OP_N, CUBLAS_OP_N, T, cout * ker, cin, &alpha,
                    x, T, W("generator.ups." + std::to_string(ui) + ".0.weight__folded_t"),
                    cin, &beta, R, T);
        k_convT_scatter<<<blocks(cout * ker * T), 256>>>(R, y, cout, T, ker, rate, pad);
        k_add_bias_cf<<<blocks(cout * Tout), 256>>>(
            y, W("generator.ups." + std::to_string(ui) + ".0.bias"), cout, Tout);
        x = y; T = Tout;

        const int CH = cout;
        float* xs = buf("xs", (size_t)CH * T);
        cudaMemset(xs, 0, (size_t)CH * T * sizeof(float));
        float* a1 = buf("r_a1", (size_t)CH * T), *y1 = buf("r_y1", (size_t)CH * T);
        float* a2 = buf("r_a2", (size_t)CH * T), *y2 = buf("r_y2", (size_t)CH * T);
        float* xb = buf("xb", (size_t)CH * T);
        for (int j = 0; j < 3; ++j) {
            cudaMemcpy(xb, x, (size_t)CH * T * sizeof(float), cudaMemcpyDeviceToDevice);
            const int bi = ui * 3 + j;
            const std::string B = "generator.resblocks." + std::to_string(bi) + ".";
            for (int c = 0; c < 3; ++c) {
                const int Kc = RES_KERNELS[j], dil = RES_DIL[j][c];
                const std::string A = B + "activations." + std::to_string(2 * c) + ".";
                ALIAS(xb, CH, A, a1);
                CONV(a1, CH, CH, B + "convs1." + std::to_string(c) + ".weight__folded",
                     B + "convs1." + std::to_string(c) + ".bias", Kc,
                     (Kc - 1) * dil / 2, dil, 1, y1);
                const std::string A2 = B + "activations." + std::to_string(2 * c + 1) + ".";
                ALIAS(y1, CH, A2, a2);
                CONV(a2, CH, CH, B + "convs2." + std::to_string(c) + ".weight__folded",
                     B + "convs2." + std::to_string(c) + ".bias", Kc, Kc / 2, 1, 1, y2);
                k_add<<<blocks(CH * T), 256>>>(xb, y2, (size_t)CH * T);
            }
            k_add<<<blocks(CH * T), 256>>>(xs, xb, (size_t)CH * T);
        }
        float* xn = buf("xn", (size_t)CH * T);
        k_scale<<<blocks(CH * T), 256>>>(xs, 1.f / 3.f, (size_t)CH * T);
        // x = xs/3 — swap by copying
        cudaMemcpy(x, xs, (size_t)CH * T * sizeof(float), cudaMemcpyDeviceToDevice);
    }

    // activation_post
    { float* ap = buf("ap", 24 * T);
      ALIAS(x, 24, "generator.activation_post.", ap);
      x = ap; }
    // conv_post [24,T] -> [1,T] -> clamp
    float* post = buf("post", T);
    CONV(x, 24, 1, "generator.conv_post.weight__folded", "generator.conv_post.bias",
         7, 3, 1, 1, post);
    k_clamp<<<blocks(T), 256>>>(post, dout, T);
#endif
}

bool IndexTtsBigVganGpu::synthesize(const float* mel, int frames, float* out) {
#ifdef USE_CUDA
    if (!ok_) return false;
    float* dm = buf("in_mel", (size_t)frames * MEL);
    float* dout = buf("out_wav", (size_t)frames * 256);
    cudaMemcpy(dm, mel, (size_t)frames * MEL * sizeof(float), cudaMemcpyHostToDevice);
    int T = frames;
    launches(T, dm, dout);
    cudaMemcpy(out, dout, (size_t)frames * 256 * sizeof(float), cudaMemcpyDeviceToHost);
    return true;
#else
    (void)mel; (void)frames; (void)out; return false;
#endif
}

}  // namespace indextts
}  // namespace tts
}  // namespace forge

#endif  // USE_CUDA
