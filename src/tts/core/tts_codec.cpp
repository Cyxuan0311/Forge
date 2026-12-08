// ============================================================================
// Qwen3-TTS audio codec implementation (see tts_codec.h).
//
// Reference layout: raon llama.cpp tools/mtmd/models/qwen3tts-gen.cpp.
// Everything runs on the host in FP32; GEMM-heavy work goes through Forge's
// ops::matmul_transB. Conv weights are repacked at load time into per-kernel
// [OC, IC] planes so every conv becomes a sum of shifted GEMMs -- the same
// decomposition an im2col+GEMM path would produce, without the copies.
//
// GGUF tensor-name tables (mmproj, projector_type=qwen3tts_gen):
//   code predictor : a.gen.code.{embd,out_embd,output_norm,head}.weight
//                    a.gen.code.blk.N.{attn_q,attn_k,attn_v,attn_out,
//                    attn_q_norm,attn_k_norm,ln1,ln2,ffn_gate,ffn_up,
//                    ffn_down}.weight
//   rvq quantizer  : a.gen.wav.quant.first.{out_proj,codebook},
//                    a.gen.wav.quant.rest.{out_proj,codebook}
//   wav transform  : a.gen.wav.{pre_conv,tfm_in_proj,tfm_out_proj,
//                    tfm_output_norm}, a.gen.wav.tfm.blk.N.*
//   upsampler      : a.gen.wav.up.blk.N.{conv,dwconv,norm,pw1,pw2,gamma}
//   dac            : a.gen.wav.dac.{entry,post_conv,post_snake},
//                    a.gen.wav.dac.blk.N.{snake,conv,res.M.{act1,act2,
//                    conv1,conv2}}
//
// Hardcoded hyperparameters mirror raon clip.cpp (this model family ships no
// metadata for them): wav tfm 16 heads / 16 kv-heads / eps 1e-5 / rope 1e4 /
// swa 72; code predictor eps from gen.audio.layer_norm_epsilon, rope 1e6.
// ============================================================================

#include "forge/tts/tts_codec.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>

#include "forge/logger.h"
#include "forge/model_loader.h"
#include "forge/operator_matmul.h"
#include "forge/tensor.h"

#ifdef USE_CUDA
#    include <cuda_runtime.h>

#    include "forge/tts/common/tts_cuda_kernels.h"
#endif

namespace forge::tts {

namespace {
// Temporary: per-stage signal stats + optional full dumps to locate divergence.
//   FORGE_TTS_CODEC_DEBUG=1            -> rms/max per stage (stderr)
//   FORGE_TTS_DUMP_DIR=<dir>           -> <dir>/<tag>.bin: int64 ne[2]={T,C} then
//                                         T-first FP32 data (matching raon's dumps
//                                         up to the documented layout per tensor)
void dbg_stats(const char* tag, const float* p, size_t n, int cols = 0) {
    static const bool on = [] {
        const char* e = getenv("FORGE_TTS_CODEC_DEBUG");
        return e && e[0] == '1';
    }();
    if (n == 0)
        return;
    if (on) {
        float mx = 0.f;
        double sum = 0;
        for (size_t i = 0; i < n; ++i) {
            mx = std::max(mx, std::fabs(p[i]));
            sum += (double)p[i] * p[i];
        }
        LOG_DEBUG(std::string("codec[") + tag + "] rms=" + std::to_string(std::sqrt(sum / n)) +
                  " max=" + std::to_string(mx));
    }
    if (const char* dir = getenv("FORGE_TTS_DUMP_DIR")) {
        char path[512];
        snprintf(path, sizeof(path), "%s/%s.bin", dir, tag);
        FILE* f = fopen(path, "wb");
        if (!f)
            return;
        const int64_t T = cols > 0 ? (int64_t)(n / (size_t)cols) : (int64_t)n;
        const int64_t ne[2] = {T, cols};
        fwrite(ne, sizeof(ne), 1, f);
        fwrite(p, sizeof(float), n, f);
        fclose(f);
    }
}
}  // namespace
namespace {

// ---------------------------------------------------------------------------
// Small dense matrix in FP32, row-major.
// ---------------------------------------------------------------------------
struct Mat {
    int rows = 0, cols = 0;
    std::vector<float> data;  // [rows][cols]
    const float* row(int r) const { return data.data() + (size_t)r * cols; }
    float* row(int r) { return data.data() + (size_t)r * cols; }
    bool ok() const { return rows > 0 && cols > 0 && !data.empty(); }
    size_t numel() const { return (size_t)rows * cols; }
};

// ---------------------------------------------------------------------------
// Same layout, but weights stay 2 bytes wide (BF16).
//
// The code predictor is the hot loop of TTS decode: ~1.3 G MAC per frame, one
// row at a time, so it is purely memory-bandwidth bound. Keeping its matrices
// in BF16 (their native GGUF width) halves the bytes streamed per frame and
// routes through the engine's AVX2 widen-in-register GEMV; FP32 activations and
// accumulation are unchanged.
// ---------------------------------------------------------------------------
struct Mat16 {
    int rows = 0, cols = 0;
    std::vector<uint16_t> data;  // [rows][cols] BF16
    const uint16_t* row(int r) const { return data.data() + (size_t)r * cols; }
    bool ok() const { return rows > 0 && cols > 0 && !data.empty(); }
    size_t numel() const { return (size_t)rows * cols; }
};

static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;  // round to nearest, ties to even
    return (uint16_t)(u >> 16);
}

// ---------------------------------------------------------------------------
// Loading helpers.
//
// Forge GgufModel reverses GGUF dims: gguf ne=[d0, d1, d2] shows up as Forge
// shape {d2, d1, d0}, memory keeps gguf order (d0 fastest): element (i0, i1,
// i2) sits at i0 + ne0*i1 + ne0*ne1*i2.
// ---------------------------------------------------------------------------

static void read_fp32(const ModelLoader& L, const std::string& name, size_t expect_numel,
                      float* dst) {
    TensorPtr t = L.get_tensor(name, DeviceType::CPU);
    if (!t) {
        throw std::runtime_error("tts_codec: missing tensor " + name);
    }
    if ((size_t)t->numel() != expect_numel) {
        throw std::runtime_error("tts_codec: tensor " + name + " has " +
                                 std::to_string(t->numel()) + " elements, expected " +
                                 std::to_string(expect_numel));
    }
    const void* src = t->data();
    const size_t n = t->numel();
    if (t->dtype() == DataType::FP32) {
        memcpy(dst, src, n * sizeof(float));
        return;
    }
    if (t->dtype() == DataType::BF16) {
        const uint16_t* p = (const uint16_t*)src;
        for (size_t i = 0; i < n; ++i) {
            const uint32_t bits = (uint32_t)p[i] << 16;
            dst[i] = *(float*)&bits;
        }
        return;
    }
    if (t->dtype() == DataType::FP16) {
        const uint16_t* p = (const uint16_t*)src;
        for (size_t i = 0; i < n; ++i) {
            const uint32_t sign = (uint32_t)(p[i] & 0x8000) << 16;
            const uint32_t exp = (p[i] >> 10) & 0x1F;
            const uint32_t man = p[i] & 0x3FF;
            uint32_t out;
            if (exp == 0) {
                if (man == 0) {
                    out = sign;
                } else {
                    uint32_t e = 127 - 15 + 1;
                    uint32_t m = man;
                    while (!(m & 0x400)) {
                        m <<= 1;
                        e--;
                    }
                    m &= 0x3FF;
                    out = sign | (e << 23) | (m << 13);
                }
            } else if (exp == 0x1F) {
                out = sign | 0x7F800000u | (man << 13);
            } else {
                out = sign | ((exp - 15 + 127) << 23) | (man << 13);
            }
            dst[i] = *(float*)&out;
        }
        return;
    }
    // Quantized weights: route through Forge's dequantizer.
    TensorPtr fp32 = ops::dequantize_weight(t);
    if (!fp32 || fp32->dtype() != DataType::FP32 || (size_t)fp32->numel() != n) {
        throw std::runtime_error("tts_codec: cannot dequantize tensor " + name);
    }
    memcpy(dst, fp32->data(), n * sizeof(float));
}

static Mat load_mat_2d(const ModelLoader& L, const std::string& name) {
    // gguf ne=[in, out] -> Forge {out, in} row-major contiguous.
    auto shape = L.get_tensor_shape(name);
    if (shape.size() != 2) {
        throw std::runtime_error("tts_codec: " + name + " is not 2D");
    }
    Mat m;
    m.rows = (int)shape[0];
    m.cols = (int)shape[1];
    m.data.resize(m.numel());
    read_fp32(L, name, m.numel(), m.data.data());
    return m;
}

static std::vector<float> load_vec(const ModelLoader& L, const std::string& name) {
    auto shape = L.get_tensor_shape(name);
    if (shape.size() != 1) {
        throw std::runtime_error("tts_codec: " + name + " is not 1D");
    }
    std::vector<float> v(shape[0]);
    read_fp32(L, name, v.size(), v.data());
    return v;
}

static Mat load_mat_2d_opt(const ModelLoader& L, const std::string& name) {
    if (!L.has_tensor(name))
        return Mat{};
    return load_mat_2d(L, name);
}
static std::vector<float> load_vec_opt(const ModelLoader& L, const std::string& name) {
    if (!L.has_tensor(name))
        return {};
    return load_vec(L, name);
}

// conv1d weight: gguf ne=[K, IC, OC] -> per-k plane [OC][IC].
// dst[(k*OC + o)*IC + i] = src[k + K*i + K*IC*o]
static Mat load_conv1d_w(const ModelLoader& L, const std::string& name) {
    auto shape = L.get_tensor_shape(name);  // {OC, IC, K}
    if (shape.size() != 3) {
        throw std::runtime_error("tts_codec: " + name + " is not 3D");
    }
    const int OC = (int)shape[0], IC = (int)shape[1], K = (int)shape[2];
    std::vector<float> src((size_t)K * IC * OC);
    read_fp32(L, name, src.size(), src.data());
    Mat m;
    m.rows = K * OC;
    m.cols = IC;
    m.data.resize(m.numel());
    for (int k = 0; k < K; ++k) {
        for (int i = 0; i < IC; ++i) {
            const float* sr = src.data() + (size_t)k + (size_t)K * i;
            float* dr = m.row(k * OC);
            for (int o = 0; o < OC; ++o) {
                dr[o * IC + i] = sr[(size_t)K * IC * o];
            }
        }
    }
    return m;
}

// conv_transpose1d weight: gguf ne=[K, OC, IC] -> per-k plane [OC][IC].
// dst[(k*OC + o)*IC + i] = src[k + K*o + K*OC*i]
static Mat load_convT_w(const ModelLoader& L, const std::string& name) {
    auto shape = L.get_tensor_shape(name);  // {IC, OC, K}
    if (shape.size() != 3) {
        throw std::runtime_error("tts_codec: " + name + " is not 3D");
    }
    const int IC = (int)shape[0], OC = (int)shape[1], K = (int)shape[2];
    std::vector<float> src((size_t)K * OC * IC);
    read_fp32(L, name, src.size(), src.data());
    Mat m;
    m.rows = K * OC;
    m.cols = IC;
    m.data.resize(m.numel());
    for (int i = 0; i < IC; ++i) {
        for (int k = 0; k < K; ++k) {
            for (int o = 0; o < OC; ++o) {
                m.data[(size_t)(k * OC + o) * IC + i] =
                    src[(size_t)k + (size_t)K * o + (size_t)K * OC * i];
            }
        }
    }
    return m;
}

// depthwise conv weight: gguf ne=[K, 1, C] -> Mat{C, K} (row c = kernel taps).
// src element (k, 0, c) sits at k + K*c -> [C][K] row-major contiguous.
static Mat load_dwconv_w(const ModelLoader& L, const std::string& name) {
    auto shape = L.get_tensor_shape(name);  // {C, 1, K}
    if (shape.size() != 3 || shape[1] != 1) {
        throw std::runtime_error("tts_codec: " + name + " is not depthwise");
    }
    Mat m;
    m.rows = (int)shape[0];
    m.cols = (int)shape[2];
    m.data.resize(m.numel());
    read_fp32(L, name, m.numel(), m.data.data());
    return m;
}

// grouped table: gguf ne=[D, V, G] -> Mat{G*V, D}; plane g rows [g*V, (g+1)*V).
static Mat load_grouped(const ModelLoader& L, const std::string& name) {
    auto shape = L.get_tensor_shape(name);  // {G, V, D}
    if (shape.size() != 3) {
        throw std::runtime_error("tts_codec: " + name + " is not 3D");
    }
    Mat m;
    m.rows = (int)shape[0] * (int)shape[1];
    m.cols = (int)shape[2];
    m.data.resize(m.numel());
    read_fp32(L, name, m.numel(), m.data.data());
    return m;
}

// BF16 loaders for the predictor (see Mat16). 2-byte sources are copied as-is;
// anything else is widened to FP32 and rounded back, so the path stays generic.
static Mat16 load_mat_2d_16(const ModelLoader& L, const std::string& name) {
    auto shape = L.get_tensor_shape(name);
    if (shape.size() != 2) {
        throw std::runtime_error("tts_codec: " + name + " is not 2D");
    }
    Mat16 m;
    m.rows = (int)shape[0];
    m.cols = (int)shape[1];
    m.data.resize(m.numel());
    TensorPtr t = L.get_tensor(name, DeviceType::CPU);
    if (!t || (size_t)t->numel() != m.numel()) {
        throw std::runtime_error("tts_codec: bad tensor " + name);
    }
    if (t->dtype() == DataType::BF16 || t->dtype() == DataType::FP16) {
        memcpy(m.data.data(), t->data(), m.numel() * sizeof(uint16_t));
        return m;
    }
    std::vector<float> f(m.numel());
    read_fp32(L, name, m.numel(), f.data());
    for (size_t i = 0; i < f.size(); ++i)
        m.data[i] = f32_to_bf16(f[i]);
    return m;
}

static Mat16 load_grouped_16(const ModelLoader& L, const std::string& name) {
    auto shape = L.get_tensor_shape(name);  // {G, V, D}
    if (shape.size() != 3) {
        throw std::runtime_error("tts_codec: " + name + " is not 3D");
    }
    Mat16 m;
    m.rows = (int)shape[0] * (int)shape[1];
    m.cols = (int)shape[2];
    m.data.resize(m.numel());
    TensorPtr t = L.get_tensor(name, DeviceType::CPU);
    if (!t || (size_t)t->numel() != m.numel()) {
        throw std::runtime_error("tts_codec: bad tensor " + name);
    }
    if (t->dtype() == DataType::BF16 || t->dtype() == DataType::FP16) {
        memcpy(m.data.data(), t->data(), m.numel() * sizeof(uint16_t));
        return m;
    }
    std::vector<float> f(m.numel());
    read_fp32(L, name, m.numel(), f.data());
    for (size_t i = 0; i < f.size(); ++i)
        m.data[i] = f32_to_bf16(f[i]);
    return m;
}

// ---------------------------------------------------------------------------
// Math helpers.
// ---------------------------------------------------------------------------

static TensorPtr wrap_buf(void* p, std::vector<int64_t> shape, DataType dt = DataType::FP32) {
    return std::make_shared<Tensor>(Tensor::from_buffer(p, dt, std::move(shape), DeviceType::CPU,
                                                        /*own=*/false));
}

// out[t][o] = sum_i x[t][i] * W[o][i]  (+ bias[o]); W: {out, in} row-major.
static void linear(const float* x, int T, int in_dim, const Mat& W, const float* bias, float* out) {
    auto a = wrap_buf((void*)x, {(int64_t)T, (int64_t)in_dim});
    auto b = wrap_buf((void*)W.data.data(), {(int64_t)W.rows, (int64_t)W.cols});
    auto y = ops::matmul_transB(a, b, nullptr);
    const int OC = W.rows;
    memcpy(out, y->data(), (size_t)T * OC * sizeof(float));
    if (bias) {
#pragma omp parallel for
        for (int t = 0; t < T; ++t) {
            float* r = out + (size_t)t * OC;
            for (int o = 0; o < OC; ++o)
                r[o] += bias[o];
        }
    }
}

// Same projection over BF16-resident weights (see Mat16): rows [row_off,
// row_off+rows) of W, one row of output per input row.
static void linear16(const float* x, int T, int in_dim, const Mat16& W, int row_off, int rows,
                     float* out) {
    auto a = wrap_buf((void*)x, {(int64_t)T, (int64_t)in_dim}, DataType::FP32);
    auto b = wrap_buf((void*)W.row(row_off), {(int64_t)rows, (int64_t)in_dim}, DataType::BF16);
    auto y = ops::matmul_transB(a, b, nullptr);
    memcpy(out, y->data(), (size_t)T * rows * sizeof(float));
}

static void rms_norm_row(const float* x, const float* w, int dim, float eps, float* out) {
    float ss = 0.f;
    for (int i = 0; i < dim; ++i)
        ss += x[i] * x[i];
    const float s = 1.f / std::sqrt(ss / dim + eps);
    for (int i = 0; i < dim; ++i)
        out[i] = x[i] * s * w[i];
}

// Per-head RMSNorm: x [n_head, d_head] rows normalized over d_head, scaled by w.
static void rms_norm_heads(float* x, const float* w, int n_head, int d_head, float eps) {
#pragma omp parallel for
    for (int h = 0; h < n_head; ++h) {
        float* r = x + (size_t)h * d_head;
        float ss = 0.f;
        for (int i = 0; i < d_head; ++i)
            ss += r[i] * r[i];
        const float s = 1.f / std::sqrt(ss / d_head + eps);
        for (int i = 0; i < d_head; ++i)
            r[i] = r[i] * s * w[i];
    }
}

// NeoX RoPE in place: x [n_tok, n_head*d_head], pairs (i, i + d_head/2).
static void rope_neox(float* x, int n_tok, int n_head, int d_head, int pos, float theta) {
    const int half = d_head / 2;
    for (int t = 0; t < n_tok; ++t) {
        for (int h = 0; h < n_head; ++h) {
            float* r = x + (size_t)t * n_head * d_head + (size_t)h * d_head;
            for (int i = 0; i < half; ++i) {
                const float freq = (pos + t) * std::pow(theta, -2.f * i / d_head);
                const float c = std::cos(freq), s = std::sin(freq);
                const float a = r[i], b = r[i + half];
                r[i] = a * c - b * s;
                r[i + half] = a * s + b * c;
            }
        }
    }
}

inline float silu(float x) {
    return x / (1.f + std::exp(-x));
}
inline float gelu_exact(float x) {
    return 0.5f * x * (1.f + std::erff(x * 0.70710678118654752f));
}
// SnakeBeta with pre-folded params: alpha = exp(raw_alpha), inv_beta = exp(-raw_beta).
inline float snake(float x, float alpha, float inv_beta) {
    const float s = std::sin(alpha * x);
    return x + s * s * inv_beta;
}

// Causal conv1d (stride 1) as a sum of shifted GEMMs.
// x_full: [T_full, IC] including left-context rows; W: [K*OC, IC] planes.
// out: [T_out = T_full - (K-1)*dilation, OC].
static void conv1d_gemm(const float* x_full, int T_full, int IC, const Mat& W, int K, int OC,
                        int dilation, const float* bias, float* out) {
    const int T_out = T_full - (K - 1) * dilation;
    const int CHUNK = 8192;
    std::vector<float> acc((size_t)CHUNK * OC);
    for (int c0 = 0; c0 < T_out; c0 += CHUNK) {
        const int n = std::min(CHUNK, T_out - c0);
        std::fill(acc.begin(), acc.begin() + (size_t)n * OC, 0.f);
        for (int k = 0; k < K; ++k) {
            const float* xk = x_full + (size_t)(c0 + k * dilation) * IC;
            auto a = wrap_buf((void*)xk, {(int64_t)n, (int64_t)IC});
            auto b = wrap_buf((void*)W.row(k * OC), {(int64_t)OC, (int64_t)IC});
            auto y = ops::matmul_transB(a, b, nullptr);
            const float* yp = (const float*)y->data();
#pragma omp parallel for
            for (int i = 0; i < n * OC; ++i)
                acc[i] += yp[i];
        }
#pragma omp parallel for
        for (int t = 0; t < n; ++t) {
            float* r = out + (size_t)(c0 + t) * OC;
            const float* a = acc.data() + (size_t)t * OC;
            for (int o = 0; o < OC; ++o)
                r[o] = a[o] + (bias ? bias[o] : 0.f);
        }
    }
}

// conv_transpose1d as per-k GEMM + strided overlap-add.
// x: [T, IC]; W: [K*OC, IC]; y_full: [T*stride + K - stride, OC].
// y_full[(t*stride + k)][o] += sum_i x[t][i] * W[k*OC+o][i]
static void convT_gemm(const float* x, int T, int IC, const Mat& W, int K, int OC, int stride,
                       float* y_full) {
    const int Y = T * stride + K - stride;
    std::fill(y_full, y_full + (size_t)Y * OC, 0.f);
    for (int k = 0; k < K; ++k) {
        auto a = wrap_buf((void*)x, {(int64_t)T, (int64_t)IC});
        auto b = wrap_buf((void*)W.row(k * OC), {(int64_t)OC, (int64_t)IC});
        auto y = ops::matmul_transB(a, b, nullptr);
        const float* yp = (const float*)y->data();
#pragma omp parallel for
        for (int t = 0; t < T; ++t) {
            float* r = y_full + (size_t)(t * stride + k) * OC;
            const float* yr = yp + (size_t)t * OC;
            for (int o = 0; o < OC; ++o)
                r[o] += yr[o];
        }
    }
}

// depthwise causal conv: x_full [T_full, C] (state prepended); out [T_out, C].
static void dwconv1d_causal(const float* x_full, int T_full, int C, const Mat& W /*[C, K]*/,
                            const float* bias, float* out) {
    const int K = W.cols;
    const int T_out = T_full - K + 1;
#pragma omp parallel for
    for (int t = 0; t < T_out; ++t) {
        float* o = out + (size_t)t * C;
        const float* xr = x_full + (size_t)t * C;
        for (int c = 0; c < C; ++c) {
            const float* xc = xr + c;
            const float* wr = W.row(c);
            float s = 0.f;
            for (int k = 0; k < K; ++k)
                s += xc[(size_t)k * C] * wr[k];
            o[c] = s + bias[c];
        }
    }
}

// top-k/top-p sampling; faithful port of raon do_sampling: candidates sorted
// desc, top-p keeps the prefix up to (and including) the CDF crossing, final
// draw picks the first CDF crossing of u over the kept softmax.
static int sample_code(const float* logits, int n_vocab, int top_k, float top_p, double u) {
    std::vector<int> cand;
    std::vector<float> kept_logits;
    if (top_k > 0 && top_k < n_vocab) {
        cand.resize(n_vocab);
        std::iota(cand.begin(), cand.end(), 0);
        std::partial_sort(cand.begin(), cand.begin() + top_k, cand.end(),
                          [&](int a, int b) { return logits[a] > logits[b]; });
        cand.resize(top_k);
        kept_logits.resize(top_k);
        for (int i = 0; i < top_k; ++i)
            kept_logits[i] = logits[cand[i]];
    } else {
        kept_logits.assign(logits, logits + n_vocab);
    }
    int n = (int)kept_logits.size();

    if (top_p < 1.0f) {
        std::vector<int> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(),
                  [&](int a, int b) { return kept_logits[a] > kept_logits[b]; });
        // softmax over sorted logits
        const float mx = kept_logits[order[0]];
        std::vector<float> probs(n);
        float denom = 0.f;
        for (int i = 0; i < n; ++i) {
            probs[i] = std::exp(kept_logits[order[i]] - mx);
            denom += probs[i];
        }
        int crossing = n - 1;
        float cdf = 0.f;
        for (int i = 0; i < n; ++i) {
            if (cdf >= top_p) {
                crossing = i;
                break;
            }
            cdf += probs[i] / denom;
        }
        // draw over [0, crossing]
        float mx2 = kept_logits[order[0]];
        denom = 0.f;
        for (int i = 0; i <= crossing; ++i) {
            probs[i] = std::exp(kept_logits[order[i]] - mx2);
            denom += probs[i];
        }
        double acc = 0.0;
        for (int i = 0; i <= crossing; ++i) {
            acc += (double)probs[i] / (double)denom;
            if (acc >= u) {
                return cand.empty() ? order[i] : cand[order[i]];
            }
        }
        return cand.empty() ? order[crossing] : cand[order[crossing]];
    }

    // no top-p: softmax over all kept, draw from CDF
    float mx = kept_logits[0];
    for (int i = 1; i < n; ++i)
        mx = std::max(mx, kept_logits[i]);
    float denom = 0.f;
    for (int i = 0; i < n; ++i)
        denom += std::exp(kept_logits[i] - mx);
    double acc = 0.0;
    for (int i = 0; i < n; ++i) {
        acc += (double)std::exp(kept_logits[i] - mx) / (double)denom;
        if (acc >= u)
            return cand.empty() ? i : cand[i];
    }
    return cand.empty() ? n - 1 : cand[n - 1];
}

}  // namespace

// ---------------------------------------------------------------------------
// Impl
// ---------------------------------------------------------------------------
struct TtsCodec::Impl {
    // ---- code predictor ----
    Mat embd_w;      // {n_acoustic*codebook, code_dim}
    Mat out_embd_w;  // {codebook, code_dim} code0 table
    std::vector<float> norm_w;
    Mat16 head_w;  // {n_acoustic*codebook, code_dim}
    struct PredLayer {
        std::vector<float> ln1_w;
        Mat16 q_w, k_w, v_w, o_w;
        std::vector<float> q_norm, k_norm;
        std::vector<float> ln2_w;
        Mat16 gate_w, up_w, down_w;
    };
    std::vector<PredLayer> layers;

    int n_head = 16, n_head_kv = 8, d_head = 64, kv_dim = 512;
    int n_acoustic = 15;  // codes[1..n_acoustic]; total 1 + n_acoustic codes
    int codebook = 2048;
    int dim = 1024;
    float eps = 1e-6f;
    float rope_theta = 1e6f;

    // ---- quantizer ----
    Mat q_first_cb;   // {codebook, cb_dim}
    Mat q_first_out;  // {wav_dim, cb_dim}
    Mat q_rest_cb;    // {n_acoustic*codebook, cb_dim}
    Mat q_rest_out;   // {wav_dim, cb_dim}
    int cb_dim = 256;
    int wav_dim = 512;

    // ---- wav transformer ----
    Mat pre_conv_w;
    std::vector<float> pre_conv_b;  // conv1d k3: 512 -> 1024
    Mat tfm_in_w;
    std::vector<float> tfm_in_b;  // 1024 -> 512
    Mat tfm_out_w;
    std::vector<float> tfm_out_b;  // 512 -> 1024
    std::vector<float> tfm_norm_w;
    struct TfmLayer {
        Mat q_w, k_w, v_w, o_w;
        std::vector<float> o_b, ln1_w, ln2_w, ls1_w, ls2_w;
        bool has_o_b = false, has_ls1 = false, has_ls2 = false;
        Mat gate_w, up_w, down_w;
    };
    std::vector<TfmLayer> tfm_layers;
    int tfm_n_head = 16, tfm_n_head_kv = 16, tfm_d_head = 32, tfm_kv_dim = 512;
    float tfm_eps = 1e-5f, tfm_theta = 1e4f;
    int window = 72;  // SWA size (frames)
    int prefix = 71;  // window - 1; persistent KV rows

    // ---- upsampler (ConvNeXt blocks) ----
    struct UpBlock {
        Mat conv_w;
        std::vector<float> conv_b;  // convT k=s=2
        Mat dwconv_w;
        std::vector<float> dwconv_b;  // [C, K_dw]
        std::vector<float> norm_w, norm_b, gamma;
        Mat pw1_w, pw2_w;
        std::vector<float> pw1_b, pw2_b;
        int C = 0, K_dw = 0;
    };
    std::vector<UpBlock> up_blocks;

    // ---- dac ----
    Mat dac_entry_w;
    std::vector<float> dac_entry_b;  // conv1d k7: 1024 -> OC
    struct DacRes {
        int c = 0;
        std::vector<float> a1, b1, a2, b2;
        Mat c1_w;
        std::vector<float> c1_b;  // conv1d k7, dilation {1,3,9}
        Mat c2_w;
        std::vector<float> c2_b;  // conv1d k1
        // persistent left context of conv1: [(k1-1)*dil, c]
        std::vector<float> state;
    };
    struct DacBlock {
        int stride = 0, ic = 0, oc = 0;
        std::vector<float> snake_a, snake_b;
        Mat conv_w;
        std::vector<float> conv_b;  // convT k=2*stride
        std::vector<DacRes> res;
    };
    std::vector<DacBlock> dac_blocks;
    std::vector<float> post_a, post_b;
    Mat post_conv_w;
    std::vector<float> post_conv_b;  // conv1d: C -> 1

    // ---- persistent wav decode state ----
    int tfm_pos = 0;                              // frames decoded so far (= RoPE base)
    std::vector<float> tfm_k, tfm_v;              // [layers][prefix][tfm_kv_dim]
    std::vector<float> pre_conv_state;            // [2, 512]
    std::vector<std::vector<float>> up_dw_state;  // [block][K_dw-1, C]
    std::vector<float> dac_entry_state;           // [6, IC_entry]
    std::vector<std::vector<float>> dac_tail;     // [block][stride, OC]
    std::vector<float> post_conv_state;           // [K-1, IC_post]
    std::vector<TtsFrame> codes_buf;
    TtsFrame last_codes{};

    // ---- predictor sampling ----
    int samp_top_k = 50;
    float samp_top_p = 1.0f;
    std::mt19937_64 rng{1234};

    // predictor scratch (kv cache [kv_dim, 16] per layer)
    std::vector<std::vector<float>> pk_cache, pv_cache;

    const float* embd_plane(int g) const { return embd_w.row(g * codebook); }

    void pred_layer_forward(int il, float* cur_io, int pos);
    void pred_step(const float* in, int pos, int head_g, float* logits_out);
    void decode_window(int N, std::vector<float>& wav_out);

    // Stage timers (reported once at flush).
    double t_pred_ms = 0.0, t_voc_ms = 0.0;
    int n_pred = 0, n_voc = 0;

#ifdef USE_CUDA
    // ---- GPU path -----------------------------------------------------------
    // The host copies above stay authoritative for the CPU build and for the
    // tensor shapes (they are the loading code's output); `gpu` selects which
    // copy the forward passes read. Weights are mirrored as FP32 device tensors
    // so the arithmetic matches the host path (BF16 predictor weights are
    // widened once at upload rather than narrowed per GEMM).
    bool gpu = false;
    void upload_device();
    void gen_codes_gpu(const float* h_state, int code0, int* codes_out, float* out_embd_out);
    void decode_window_gpu(int N, std::vector<float>& wav_out);

    // Page-locked staging buffer for the per-step logits read-back. On WSL2
    // GPU-PV a pageable D2H copy costs ~1.5 ms per call, which dominated the
    // whole predictor; pinned memory brings that down to a normal ~50 us.
    float* h_stage = nullptr;
    size_t h_stage_cap = 0;
    float* stage_host(size_t n_floats);
    void free_stage();
    ~Impl() { free_stage(); }

    struct PredLayerDev {
        TensorPtr ln1, q, k, v, o, qn, kn, ln2, gate, up, down;
    };
    TensorPtr d_norm_w, d_head_w;
    std::vector<PredLayerDev> pred_dev;
    std::vector<TensorPtr> d_pk, d_pv;  // [layer][predictor_max_pos, kv_dim]
    int pred_max_pos = 0;

    struct TfmLayerDev {
        TensorPtr q, k, v, o, o_b, ln1, ln2, ls1, ls2, gate, up, down;
    };
    struct UpBlockDev {
        TensorPtr conv_w, conv_b, dwconv_w, dwconv_b, norm_w, norm_b, gamma;
        TensorPtr pw1_w, pw1_b, pw2_w, pw2_b, dw_state;
    };
    struct DacResDev {
        TensorPtr c1_w, c1_b, c2_w, c2_b, a1, b1, a2, b2, state;
    };
    struct DacBlockDev {
        TensorPtr snake_a, snake_b, conv_w, conv_b, tail;
        std::vector<DacResDev> res;
    };
    struct VocDev {
        TensorPtr q_first_out, q_rest_out;
        TensorPtr pre_conv_w, pre_conv_b, pre_conv_state;
        TensorPtr tfm_in_w, tfm_in_b, tfm_out_w, tfm_out_b, tfm_norm_w;
        std::vector<TfmLayerDev> tfm;
        TensorPtr tfm_k, tfm_v;
        std::vector<UpBlockDev> up;
        TensorPtr dac_entry_w, dac_entry_b, dac_entry_state;
        std::vector<DacBlockDev> dac;
        TensorPtr post_a, post_b, post_conv_w, post_conv_b, post_conv_state;
    } vdev;
#endif
};

// ---------------------------------------------------------------------------
// GPU helpers (device tensors + GEMM-conv decomposition)
// ---------------------------------------------------------------------------
#ifdef USE_CUDA
namespace {

TensorPtr dev_new(int64_t rows, int64_t cols) {
    return std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{rows, cols},
                                    DeviceType::CUDA);
}
TensorPtr dev_new1(int64_t n) {
    return std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{n}, DeviceType::CUDA);
}

TensorPtr upload_f32(const void* p, int64_t rows, int64_t cols) {
    auto t = dev_new(rows, cols);
    if (rows * cols > 0)
        t->copy_from(*wrap_buf(const_cast<void*>(p), {rows, cols}));
    return t;
}
TensorPtr upload_mat(const Mat& m) {
    return m.ok() ? upload_f32(m.data.data(), m.rows, m.cols) : nullptr;
}
// Predictor weights stay BF16 on the device. The predictor streams its whole
// weight set on every step (5 layers x 16 sequential steps per frame), so it is
// DRAM-bandwidth bound: BF16 halves the bytes of a widened FP32 copy while
// keeping the model's native precision. gm() routes these to the local BF16
// GEMV. Q8_0 was measured slower here: its 34-byte blocks land unaligned, so
// the dp4a GEMV reads more sectors than the compressed size saves.
TensorPtr upload_mat16(const Mat16& m) {
    if (!m.ok())
        return nullptr;
    auto t = std::make_shared<Tensor>(DataType::BF16, std::vector<int64_t>{m.rows, m.cols},
                                      DeviceType::CUDA);
    t->copy_from(
        *wrap_buf((void*)m.data.data(), {(int64_t)m.rows, (int64_t)m.cols}, DataType::BF16));
    return t;
}
TensorPtr upload_vec(const std::vector<float>& v) {
    if (v.empty())
        return nullptr;
    auto t = dev_new1((int64_t)v.size());
    t->copy_from(*wrap_buf(const_cast<float*>(v.data()), {(int64_t)v.size()}));
    return t;
}

inline const float* dp(const TensorPtr& t) {
    return t ? static_cast<const float*>(t->data()) : nullptr;
}
inline float* dpm(const TensorPtr& t) {
    return static_cast<float*>(t->data());
}

inline void dcopy(void* dst, const void* src, size_t bytes) {
    cuda::device_copy(dst, src, bytes);
}
inline void h2d(void* dst, const void* src, size_t bytes) {
    cuda::host_to_device_copy(dst, src, bytes);
}

// Row-slice view as a shared Tensor (slice() returns a value; the copy ctor is
// deleted, so the view is moved into a new holder which keeps the parent alive).
inline TensorPtr vslice(const TensorPtr& t, int64_t start, int64_t end) {
    return std::make_shared<Tensor>(t->slice(0, start, end));
}

// y = x @ W^T (+ bias broadcast over rows). BF16 weights (the code predictor)
// go through the local BF16 GEMV: at M == 1 it is a plain bandwidth-bound row
// dot product, and cuBLAS's narrow-M GEMM is a poor fit for these shapes.
TensorPtr gm(const TensorPtr& x, const TensorPtr& w) {
    if (w && w->dtype() == DataType::BF16 && x->shape()[0] == 1) {
        auto y = dev_new(1, w->shape()[0]);
        cuda::launch_gemv_transB_bf16(dp(x), static_cast<const uint16_t*>(w->data()), dpm(y),
                                      (int)w->shape()[1], (int)w->shape()[0]);
        return y;
    }
    return ops::matmul_transB(x, w, nullptr);
}

// Causal conv1d (stride 1) as a sum of shifted GEMMs; x [T_full, IC], W [K*OC, IC].
TensorPtr conv1d_dev(const TensorPtr& x_full, int T_full, int IC, const TensorPtr& W, int K, int OC,
                     int dilation, const TensorPtr& bias) {
    const int T_out = T_full - (K - 1) * dilation;
    auto out = dev_new(T_out, OC);
    for (int k = 0; k < K; ++k) {
        auto xk = vslice(x_full, k * dilation, k * dilation + T_out);
        auto wk = vslice(W, k * OC, (k + 1) * OC);
        auto y = gm(xk, wk);
        if (k == 0) {
            dcopy(dpm(out), y->data(), (size_t)T_out * OC * sizeof(float));
        } else {
            cuda::launch_add_inplace(dpm(out), dp(y), T_out * OC);
        }
    }
    if (bias)
        cuda::launch_add_bias_rows(dpm(out), dp(bias), T_out, OC);
    return out;
}

// conv_transpose1d as per-k GEMM + strided overlap-add; y [T*stride + K - stride, OC].
TensorPtr convT_dev(const TensorPtr& x, int T, int IC, const TensorPtr& W, int K, int OC,
                    int stride) {
    const int Y = T * stride + K - stride;
    auto y = dev_new(Y, OC);
    cuda::device_zero(dpm(y), (size_t)Y * OC * sizeof(float));
    for (int k = 0; k < K; ++k) {
        auto wk = vslice(W, k * OC, (k + 1) * OC);
        auto yk = gm(x, wk);
        cuda::launch_convt_scatter_add(dpm(y), dp(yk), T, OC, k, stride);
    }
    return y;
}

}  // namespace
#endif  // USE_CUDA

// ---------------------------------------------------------------------------
// Predictor
// ---------------------------------------------------------------------------

// one predictor layer for a single token at `pos`; writes k/v into caches.
void TtsCodec::Impl::pred_layer_forward(int il, float* cur_io, int pos) {
    const PredLayer& L = layers[il];
    const int kv_len = pos + 1;

    std::vector<float> h(dim);
    rms_norm_row(cur_io, L.ln1_w.data(), dim, eps, h.data());

    std::vector<float> q(n_head * d_head), k(kv_dim), v(kv_dim);
    linear16(h.data(), 1, dim, L.q_w, 0, L.q_w.rows, q.data());
    linear16(h.data(), 1, dim, L.k_w, 0, L.k_w.rows, k.data());
    linear16(h.data(), 1, dim, L.v_w, 0, L.v_w.rows, v.data());

    rms_norm_heads(q.data(), L.q_norm.data(), n_head, d_head, eps);
    rms_norm_heads(k.data(), L.k_norm.data(), n_head_kv, d_head, eps);
    rope_neox(q.data(), 1, n_head, d_head, pos, rope_theta);
    rope_neox(k.data(), 1, n_head_kv, d_head, pos, rope_theta);

    memcpy(pk_cache[il].data() + (size_t)pos * kv_dim, k.data(), kv_dim * sizeof(float));
    memcpy(pv_cache[il].data() + (size_t)pos * kv_dim, v.data(), kv_dim * sizeof(float));

    std::vector<float> attn(n_head * d_head, 0.f);
    const int group = n_head / n_head_kv;
    const float scale = 1.f / std::sqrt((float)d_head);
    for (int h_ = 0; h_ < n_head; ++h_) {
        const int kvh = h_ / group;
        const float* qh = q.data() + (size_t)h_ * d_head;
        float scores[32];
        float mx = -1e30f;
        for (int p = 0; p < kv_len; ++p) {
            const float* kh = pk_cache[il].data() + (size_t)p * kv_dim + (size_t)kvh * d_head;
            float s = 0.f;
            for (int i = 0; i < d_head; ++i)
                s += qh[i] * kh[i];
            s *= scale;
            scores[p] = s;
            mx = std::max(mx, s);
        }
        float denom = 0.f;
        for (int p = 0; p < kv_len; ++p) {
            scores[p] = std::exp(scores[p] - mx);
            denom += scores[p];
        }
        float* oh = attn.data() + (size_t)h_ * d_head;
        for (int p = 0; p < kv_len; ++p) {
            const float w = scores[p] / denom;
            const float* vh = pv_cache[il].data() + (size_t)p * kv_dim + (size_t)kvh * d_head;
            for (int i = 0; i < d_head; ++i)
                oh[i] += w * vh[i];
        }
    }

    std::vector<float> o(dim);
    linear16(attn.data(), 1, n_head * d_head, L.o_w, 0, L.o_w.rows, o.data());
    for (int i = 0; i < dim; ++i)
        cur_io[i] += o[i];

    std::vector<float> h2(dim), g(3072), u(3072), d(dim);
    rms_norm_row(cur_io, L.ln2_w.data(), dim, eps, h2.data());
    linear16(h2.data(), 1, dim, L.gate_w, 0, L.gate_w.rows, g.data());
    linear16(h2.data(), 1, dim, L.up_w, 0, L.up_w.rows, u.data());
    for (int i = 0; i < 3072; ++i)
        g[i] = silu(g[i]) * u[i];
    linear16(g.data(), 1, 3072, L.down_w, 0, L.down_w.rows, d.data());
    for (int i = 0; i < dim; ++i)
        cur_io[i] += d[i];
}

// all layers at `pos`, then final norm + lm_head[head_g] -> logits[codebook].
// (prefill position 0 reuses this with a dummy head view; its output is unused,
// it only seeds the k/v cache -- same as raon.)
void TtsCodec::Impl::pred_step(const float* in, int pos, int head_g, float* logits_out) {
    std::vector<float> cur(dim);
    memcpy(cur.data(), in, dim * sizeof(float));
    for (size_t il = 0; il < layers.size(); ++il) {
        pred_layer_forward((int)il, cur.data(), pos);
    }
    std::vector<float> nrm(dim);
    rms_norm_row(cur.data(), norm_w.data(), dim, eps, nrm.data());
    if (logits_out) {
        linear16(nrm.data(), 1, dim, head_w, head_g * codebook, codebook, logits_out);
    }
}

// ---------------------------------------------------------------------------
// Wav decode (sliding window)
// ---------------------------------------------------------------------------

void TtsCodec::Impl::decode_window(int N, std::vector<float>& wav_out) {
#ifdef USE_CUDA
    if (gpu) {
        decode_window_gpu(N, wav_out);
        return;
    }
#endif
    // 1) quant decode -> hidden [N, 512]
    std::vector<float> hidden((size_t)N * wav_dim);
    std::vector<float> sem(cb_dim), ac(cb_dim), ac_out(wav_dim);
    for (int t = 0; t < N; ++t) {
        const TtsFrame& f = codes_buf[t];
        memcpy(sem.data(), q_first_cb.row(f.codes[0]), cb_dim * sizeof(float));
        std::fill(ac.begin(), ac.end(), 0.f);
        for (int g = 1; g <= n_acoustic; ++g) {
            const float* r = q_rest_cb.row((size_t)(g - 1) * codebook + f.codes[g]);
            float rn = 0.f;
            for (int i = 0; i < cb_dim; ++i) {
                ac[i] += r[i];
                rn += r[i] * r[i];
            }
            if (t == 0 && getenv("FORGE_TTS_DUMP_DIR")) {
                fprintf(stderr, "[tts_codec] g=%d idx=%zu row_norm=%.3f r[0]=%.4f r[1]=%.4f\n", g,
                        (size_t)(g - 1) * codebook + f.codes[g], std::sqrt(rn), r[0], r[1]);
            }
        }
        float* out = hidden.data() + (size_t)t * wav_dim;
        linear(sem.data(), 1, cb_dim, q_first_out, nullptr, out);
        linear(ac.data(), 1, cb_dim, q_rest_out, nullptr, ac_out.data());
        for (int i = 0; i < wav_dim; ++i)
            out[i] += ac_out[i];
        if (t == 0) {  // debug
            char path[512];
            if (const char* dd = getenv("FORGE_TTS_DUMP_DIR")) {
                snprintf(path, sizeof(path), "%s/dbg_sem0.bin", dd);
                FILE* fp = fopen(path, "wb");
                if (fp) {
                    int64_t ne[2] = {1, cb_dim};
                    fwrite(ne, 8, 2, fp);
                    fwrite(sem.data(), 4, cb_dim, fp);
                    fclose(fp);
                }
                snprintf(path, sizeof(path), "%s/dbg_ac0.bin", dd);
                FILE* fq = fopen(path, "wb");
                if (fq) {
                    int64_t ne[2] = {1, cb_dim};
                    fwrite(ne, 8, 2, fq);
                    fwrite(ac.data(), 4, cb_dim, fq);
                    fclose(fq);
                }
                fprintf(stderr, "[tts_codec] frame0 codes:");
                for (int g = 0; g < 16; ++g)
                    fprintf(stderr, " %d", f.codes[g]);
                fprintf(stderr, "\n");
            }
        }
    }

    // 2) pre_conv (causal k3, persistent left context) -> [N, 1024]
    const int pre_ic = pre_conv_w.cols;
    const int pre_K = 3;
    const int pre_oc = pre_conv_w.rows / pre_K;
    std::vector<float> pre_out((size_t)N * pre_oc);
    {
        std::vector<float> x_full((size_t)(pre_K - 1 + N) * pre_ic);
        memcpy(x_full.data(), pre_conv_state.data(), (size_t)(pre_K - 1) * pre_ic * sizeof(float));
        memcpy(x_full.data() + (size_t)(pre_K - 1) * pre_ic, hidden.data(),
               (size_t)N * pre_ic * sizeof(float));
        memcpy(pre_conv_state.data(), x_full.data() + (size_t)N * pre_ic,
               (size_t)(pre_K - 1) * pre_ic * sizeof(float));
        conv1d_gemm(x_full.data(), pre_K - 1 + N, pre_ic, pre_conv_w, pre_K, pre_oc, 1,
                    pre_conv_b.data(), pre_out.data());
    }

    // 3) in_proj -> [N, 512]
    std::vector<float> cur((size_t)N * wav_dim);
    linear(pre_out.data(), N, pre_oc, tfm_in_w, tfm_in_b.data(), cur.data());
    dbg_stats("quant_hidden", hidden.data(), (size_t)N * wav_dim, wav_dim);
    dbg_stats("pre_conv_out", pre_out.data(), (size_t)N * pre_oc, pre_oc);
    dbg_stats("tfm_in", cur.data(), cur.size(), wav_dim);

    // 4) wav transformer: 8 layers, attention over [prefix(71) || N new]
    // Attention dims: layer io = wav_dim (512); q/k/v projections widen to
    // qd = n_head*d_head (1024). kv cache rows are kvd (1024).
    const int tfm_qd = tfm_layers[0].q_w.rows;
    const int tfm_kvd = tfm_kv_dim;
    std::vector<float> kwin((size_t)(prefix + N) * tfm_kvd);
    std::vector<float> vwin((size_t)(prefix + N) * tfm_kvd);
    for (size_t il = 0; il < tfm_layers.size(); ++il) {
        const TfmLayer& L = tfm_layers[il];
        std::vector<float> h((size_t)N * wav_dim);
#pragma omp parallel for
        for (int t = 0; t < N; ++t) {
            rms_norm_row(cur.data() + (size_t)t * wav_dim, L.ln1_w.data(), wav_dim, tfm_eps,
                         h.data() + (size_t)t * wav_dim);
        }
        std::vector<float> q((size_t)N * tfm_qd), k((size_t)N * tfm_kvd), v((size_t)N * tfm_kvd);
        linear(h.data(), N, wav_dim, L.q_w, nullptr, q.data());
        linear(h.data(), N, wav_dim, L.k_w, nullptr, k.data());
        linear(h.data(), N, wav_dim, L.v_w, nullptr, v.data());
        rope_neox(q.data(), N, tfm_n_head, tfm_d_head, tfm_pos, tfm_theta);
        rope_neox(k.data(), N, tfm_n_head_kv, tfm_d_head, tfm_pos, tfm_theta);

        const size_t layer_off = il * (size_t)prefix * tfm_kv_dim;
        memcpy(kwin.data(), tfm_k.data() + layer_off, (size_t)prefix * tfm_kv_dim * sizeof(float));
        memcpy(vwin.data(), tfm_v.data() + layer_off, (size_t)prefix * tfm_kv_dim * sizeof(float));
        memcpy(kwin.data() + (size_t)prefix * tfm_kv_dim, k.data(),
               (size_t)N * tfm_kv_dim * sizeof(float));
        memcpy(vwin.data() + (size_t)prefix * tfm_kv_dim, v.data(),
               (size_t)N * tfm_kv_dim * sizeof(float));

        // attention: query i (abs pos tfm_pos + i); key j:
        //   j <  prefix : rotated prefix key, abs pos tfm_pos - prefix + j
        //   j >= prefix : new key t = j - prefix, abs pos tfm_pos + t
        // visible iff warm (real state) AND 0 <= abs_dist < window AND causal.
        // abs_dist = prefix + i - j (holds for both cases), so on indices:
        //   prefix keys: warm: j + tfm_pos > prefix - 0.5; banded: j >= i
        //   new keys:    t <= i; banded: i - t < window
        std::vector<float> attn((size_t)N * tfm_qd, 0.f);
        const float scale = 1.f / std::sqrt((float)tfm_d_head);
        const int nkeys = prefix + N;
#pragma omp parallel for
        for (int i = 0; i < N; ++i) {
            std::vector<float> scores(nkeys);
            for (int h_ = 0; h_ < tfm_n_head; ++h_) {
                const int kvh = h_ / (tfm_n_head / tfm_n_head_kv);
                const float* qh = q.data() + (size_t)i * tfm_qd + (size_t)h_ * tfm_d_head;
                float mx = -1e30f;
                for (int j = 0; j < nkeys; ++j) {
                    bool valid;
                    if (j < prefix) {
                        valid = (j + tfm_pos) > (prefix - 0.5f) && j >= i;
                    } else {
                        const int t = j - prefix;
                        valid = t <= i && (i - t) < window;
                    }
                    if (!valid) {
                        scores[j] = -1e30f;
                        continue;
                    }
                    const float* kh =
                        kwin.data() + (size_t)j * tfm_kv_dim + (size_t)kvh * tfm_d_head;
                    float s = 0.f;
                    for (int d = 0; d < tfm_d_head; ++d)
                        s += qh[d] * kh[d];
                    s *= scale;
                    scores[j] = s;
                    mx = std::max(mx, s);
                }
                float denom = 0.f;
                for (int j = 0; j < nkeys; ++j) {
                    scores[j] = scores[j] > -1e29f ? std::exp(scores[j] - mx) : 0.f;
                    denom += scores[j];
                }
                // head-major per token: 16 heads * d_head(64) = tfm_qd(1024) values
                float* oh = attn.data() + (size_t)i * tfm_qd + (size_t)h_ * tfm_d_head;
                for (int j = 0; j < nkeys; ++j) {
                    if (scores[j] == 0.f)
                        continue;
                    const float w = scores[j] / denom;
                    const float* vh =
                        vwin.data() + (size_t)j * tfm_kv_dim + (size_t)kvh * tfm_d_head;
                    for (int d = 0; d < tfm_d_head; ++d)
                        oh[d] += w * vh[d];
                }
            }
        }

        std::vector<float> o((size_t)N * wav_dim);
        linear(attn.data(), N, tfm_qd, L.o_w, L.has_o_b ? L.o_b.data() : nullptr, o.data());
#pragma omp parallel for
        for (int t = 0; t < N; ++t) {
            for (int c = 0; c < wav_dim; ++c) {
                const float ov = L.has_ls1 ? o[(size_t)t * wav_dim + c] * L.ls1_w[c]
                                           : o[(size_t)t * wav_dim + c];
                cur[(size_t)t * wav_dim + c] += ov;
            }
        }

        // ffn
        const int ffn_d = L.gate_w.rows;
        std::vector<float> h2((size_t)N * wav_dim), g((size_t)N * ffn_d), u((size_t)N * ffn_d),
            d2((size_t)N * wav_dim);
#pragma omp parallel for
        for (int t = 0; t < N; ++t) {
            rms_norm_row(cur.data() + (size_t)t * wav_dim, L.ln2_w.data(), wav_dim, tfm_eps,
                         h2.data() + (size_t)t * wav_dim);
        }
        linear(h2.data(), N, wav_dim, L.gate_w, nullptr, g.data());
        linear(h2.data(), N, wav_dim, L.up_w, nullptr, u.data());
#pragma omp parallel for
        for (size_t i = 0; i < g.size(); ++i)
            g[i] = silu(g[i]) * u[i];
        linear(g.data(), N, ffn_d, L.down_w, nullptr, d2.data());
#pragma omp parallel for
        for (int t = 0; t < N; ++t) {
            for (int c = 0; c < wav_dim; ++c) {
                const float dv = L.has_ls2 ? d2[(size_t)t * wav_dim + c] * L.ls2_w[c]
                                           : d2[(size_t)t * wav_dim + c];
                cur[(size_t)t * wav_dim + c] += dv;
            }
        }

        // next prefix = last `prefix` rows of [old prefix || new]
        {
            float* kd = tfm_k.data() + layer_off;
            float* vd = tfm_v.data() + layer_off;
            const int from = N;  // raon: view offset N, rows [N, N+prefix)
            for (int r = 0; r < prefix; ++r) {
                memcpy(kd + (size_t)r * tfm_kv_dim, kwin.data() + (size_t)(from + r) * tfm_kv_dim,
                       tfm_kv_dim * sizeof(float));
                memcpy(vd + (size_t)r * tfm_kv_dim, vwin.data() + (size_t)(from + r) * tfm_kv_dim,
                       tfm_kv_dim * sizeof(float));
            }
        }
    }
    tfm_pos += N;

    // 5) norm + out_proj -> [N, up_c (=1024)]
    std::vector<float> nrm((size_t)N * wav_dim);
#pragma omp parallel for
    for (int t = 0; t < N; ++t) {
        rms_norm_row(cur.data() + (size_t)t * wav_dim, tfm_norm_w.data(), wav_dim, tfm_eps,
                     nrm.data() + (size_t)t * wav_dim);
    }
    const int up_c = tfm_out_w.rows;
    std::vector<float> x((size_t)N * up_c);
    linear(nrm.data(), N, wav_dim, tfm_out_w, tfm_out_b.data(), x.data());
    dbg_stats("wav_tfm_out", x.data(), x.size(), up_c);

    // 6) upsampler: per block convT(k=s=2) then ConvNeXt(dwconv, LN, pw1, GELU,
    //    pw2, gamma, residual)
    for (size_t bi = 0; bi < up_blocks.size(); ++bi) {
        const UpBlock& U = up_blocks[bi];
        const int IC = U.conv_w.cols;
        const int OC = U.conv_w.rows / 2;  // K = 2 == stride
        const int T_in = (int)(x.size() / (size_t)IC);
        std::vector<float> y((size_t)T_in * 2 * OC);
        convT_gemm(x.data(), T_in, IC, U.conv_w, 2, OC, 2, y.data());
#pragma omp parallel for
        for (int t = 0; t < T_in * 2; ++t) {
            float* r = y.data() + (size_t)t * OC;
            for (int c = 0; c < OC; ++c)
                r[c] += U.conv_b[c];
        }

        const int T = T_in * 2;
        const int K = U.K_dw;
        std::vector<float> xfull((size_t)(K - 1 + T) * OC);
        memcpy(xfull.data(), up_dw_state[bi].data(), (size_t)(K - 1) * OC * sizeof(float));
        memcpy(xfull.data() + (size_t)(K - 1) * OC, y.data(), (size_t)T * OC * sizeof(float));
        memcpy(up_dw_state[bi].data(), xfull.data() + (size_t)T * OC,
               (size_t)(K - 1) * OC * sizeof(float));
        std::vector<float> dw((size_t)T * OC);
        dwconv1d_causal(xfull.data(), K - 1 + T, OC, U.dwconv_w, U.dwconv_b.data(), dw.data());
        std::vector<float> nrm2((size_t)T * OC);
#pragma omp parallel for
        for (int t = 0; t < T; ++t) {
            const float* r = dw.data() + (size_t)t * OC;
            float mean = 0.f;
            for (int c = 0; c < OC; ++c)
                mean += r[c];
            mean /= OC;
            float var = 0.f;
            for (int c = 0; c < OC; ++c)
                var += (r[c] - mean) * (r[c] - mean);
            var /= OC;
            const float s = 1.f / std::sqrt(var + 1e-6f);
            float* o = nrm2.data() + (size_t)t * OC;
            for (int c = 0; c < OC; ++c)
                o[c] = (r[c] - mean) * s * U.norm_w[c] + U.norm_b[c];
        }
        std::vector<float> p1((size_t)T * U.pw1_w.rows);
        linear(nrm2.data(), T, OC, U.pw1_w, U.pw1_b.data(), p1.data());
#pragma omp parallel for
        for (size_t i = 0; i < p1.size(); ++i)
            p1[i] = gelu_exact(p1[i]);
        std::vector<float> p2((size_t)T * OC);
        linear(p1.data(), T, U.pw1_w.rows, U.pw2_w, U.pw2_b.data(), p2.data());
#pragma omp parallel for
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < OC; ++c) {
                y[(size_t)t * OC + c] += p2[(size_t)t * OC + c] * U.gamma[c];
            }
        }
        x = std::move(y);
        char tag[32];
        snprintf(tag, sizeof(tag), "wav_upsample_out-%d", (int)bi);
        dbg_stats(tag, x.data(), x.size(), up_c);
    }

    // 7) dac entry conv (causal k7, persistent left context)
    std::vector<float> dac_x;
    {
        const int K = 7;
        const int IC = dac_entry_w.cols;
        const int OC = dac_entry_w.rows / K;
        const int T = (int)(x.size() / (size_t)IC);
        std::vector<float> xfull((size_t)(K - 1 + T) * IC);
        memcpy(xfull.data(), dac_entry_state.data(), (size_t)(K - 1) * IC * sizeof(float));
        memcpy(xfull.data() + (size_t)(K - 1) * IC, x.data(), (size_t)T * IC * sizeof(float));
        memcpy(dac_entry_state.data(), xfull.data() + (size_t)T * IC,
               (size_t)(K - 1) * IC * sizeof(float));
        dac_x.resize((size_t)T * OC);
        conv1d_gemm(xfull.data(), K - 1 + T, IC, dac_entry_w, K, OC, 1, dac_entry_b.data(),
                    dac_x.data());
        dbg_stats("wav_dac_entry_out", dac_x.data(), dac_x.size(), OC);
    }

    // 8) dac blocks: snake -> convT(k=2*stride, trim state) -> 3 res units
    for (size_t bi = 0; bi < dac_blocks.size(); ++bi) {
        DacBlock& B = dac_blocks[bi];
        const int T_in = (int)(dac_x.size() / (size_t)B.ic);
#pragma omp parallel for
        for (int t = 0; t < T_in; ++t) {
            float* r = dac_x.data() + (size_t)t * B.ic;
            for (int c = 0; c < B.ic; ++c)
                r[c] = snake(r[c], B.snake_a[c], B.snake_b[c]);
        }
        const int K = 2 * B.stride;
        const int ylen = (T_in - 1) * B.stride + K;
        const int emit = T_in * B.stride;
        const int trim = K - B.stride;  // == stride
        std::vector<float> y((size_t)ylen * B.oc);
        convT_gemm(dac_x.data(), T_in, B.ic, B.conv_w, K, B.oc, B.stride, y.data());
        std::vector<float> xx((size_t)emit * B.oc);
#pragma omp parallel for
        for (int r = 0; r < trim; ++r) {
            for (int c = 0; c < B.oc; ++c) {
                xx[(size_t)r * B.oc + c] =
                    y[(size_t)r * B.oc + c] + dac_tail[bi][(size_t)r * B.oc + c];
            }
        }
#pragma omp parallel for
        for (int r = trim; r < emit; ++r) {
            memcpy(xx.data() + (size_t)r * B.oc, y.data() + (size_t)r * B.oc, B.oc * sizeof(float));
        }
        memcpy(dac_tail[bi].data(), y.data() + (size_t)emit * B.oc,
               (size_t)trim * B.oc * sizeof(float));
#pragma omp parallel for
        for (int r = 0; r < emit; ++r) {
            float* rr = xx.data() + (size_t)r * B.oc;
            for (int c = 0; c < B.oc; ++c)
                rr[c] += B.conv_b[c];
        }

        const int T = emit;
        for (int ri = 0; ri < (int)B.res.size(); ++ri) {
            DacRes& R = B.res[ri];
            std::vector<float> res_in = xx;
#pragma omp parallel for
            for (int t = 0; t < T; ++t) {
                float* r = xx.data() + (size_t)t * R.c;
                for (int c = 0; c < R.c; ++c)
                    r[c] = snake(r[c], R.a1[c], R.b1[c]);
            }
            // causal conv k7, dilation {1, 3, 9} per res index (raon layout)
            {
                const int KK = R.c1_w.rows / R.c;
                const int dil = (ri == 0) ? 1 : (ri == 1 ? 3 : 9);
                const int IC = R.c1_w.cols;
                const int pad = (KK - 1) * dil;
                std::vector<float> xfull((size_t)(pad + T) * IC);
                memcpy(xfull.data(), R.state.data(), (size_t)pad * IC * sizeof(float));
                memcpy(xfull.data() + (size_t)pad * IC, xx.data(), (size_t)T * IC * sizeof(float));
                memcpy(R.state.data(), xfull.data() + (size_t)T * IC,
                       (size_t)pad * IC * sizeof(float));
                xx.resize((size_t)T * R.c);
                conv1d_gemm(xfull.data(), pad + T, IC, R.c1_w, KK, R.c, dil, R.c1_b.data(),
                            xx.data());
            }
#pragma omp parallel for
            for (int t = 0; t < T; ++t) {
                float* r = xx.data() + (size_t)t * R.c;
                for (int c = 0; c < R.c; ++c)
                    r[c] = snake(r[c], R.a2[c], R.b2[c]);
            }
            // conv k1 (no state)
            {
                const int IC = R.c2_w.cols;
                std::vector<float> o2((size_t)T * R.c);
                conv1d_gemm(xx.data(), T, IC, R.c2_w, 1, R.c, 1, R.c2_b.data(), o2.data());
                xx = std::move(o2);
            }
#pragma omp parallel for
            for (int i = 0; i < T * R.c; ++i)
                xx[i] += res_in[i];
        }
        dac_x = std::move(xx);
        char tag[32];
        snprintf(tag, sizeof(tag), "wav_dac_block_out-%d", (int)bi);
        dbg_stats(tag, dac_x.data(), dac_x.size(), (int)(dac_x.size() / (size_t)T));
    }

    // 9) post snake + post conv (causal) -> mono, clamp to +-1
    {
        const int IC = post_conv_w.cols;
        const int K = post_conv_w.rows;  // OC == 1
        const int T = (int)(dac_x.size() / (size_t)IC);
#pragma omp parallel for
        for (int t = 0; t < T; ++t) {
            float* r = dac_x.data() + (size_t)t * IC;
            for (int c = 0; c < IC; ++c)
                r[c] = snake(r[c], post_a[c], post_b[c]);
        }
        std::vector<float> xfull((size_t)(K - 1 + T) * IC);
        memcpy(xfull.data(), post_conv_state.data(), (size_t)(K - 1) * IC * sizeof(float));
        memcpy(xfull.data() + (size_t)(K - 1) * IC, dac_x.data(), (size_t)T * IC * sizeof(float));
        memcpy(post_conv_state.data(), xfull.data() + (size_t)T * IC,
               (size_t)(K - 1) * IC * sizeof(float));
        std::vector<float> mono((size_t)T);
        conv1d_gemm(xfull.data(), K - 1 + T, IC, post_conv_w, K, 1, 1, post_conv_b.data(),
                    mono.data());
        wav_out.reserve(wav_out.size() + T);
        for (int t = 0; t < T; ++t) {
            wav_out.push_back(std::min(1.f, std::max(-1.f, mono[t])));
        }
        dbg_stats("audio", mono.data(), mono.size(), 1);
    }
}

// ---------------------------------------------------------------------------
// GPU path
// ---------------------------------------------------------------------------
#ifdef USE_CUDA

float* TtsCodec::Impl::stage_host(size_t n_floats) {
    const size_t bytes = n_floats * sizeof(float);
    if (h_stage_cap >= bytes)
        return h_stage;
    free_stage();
    if (cudaHostAlloc((void**)&h_stage, bytes, cudaHostAllocDefault) != cudaSuccess) {
        h_stage = nullptr;
        h_stage_cap = 0;
        throw std::runtime_error("tts_codec: cudaHostAlloc failed");
    }
    h_stage_cap = bytes;
    return h_stage;
}

void TtsCodec::Impl::free_stage() {
    if (h_stage)
        cudaFreeHost(h_stage);
    h_stage = nullptr;
    h_stage_cap = 0;
}

void TtsCodec::Impl::upload_device() {
    const auto t_begin = std::chrono::steady_clock::now();
    // ---- code predictor ----
    d_norm_w = upload_vec(norm_w);
    d_head_w = upload_mat16(head_w);
    pred_dev.assign(layers.size(), PredLayerDev{});
    for (size_t il = 0; il < layers.size(); ++il) {
        const PredLayer& L = layers[il];
        PredLayerDev& D = pred_dev[il];
        D.ln1 = upload_vec(L.ln1_w);
        D.q = upload_mat16(L.q_w);
        D.k = upload_mat16(L.k_w);
        D.v = upload_mat16(L.v_w);
        D.o = upload_mat16(L.o_w);
        D.qn = upload_vec(L.q_norm);
        D.kn = upload_vec(L.k_norm);
        D.ln2 = upload_vec(L.ln2_w);
        D.gate = upload_mat16(L.gate_w);
        D.up = upload_mat16(L.up_w);
        D.down = upload_mat16(L.down_w);
    }
    pred_max_pos = 1 + n_acoustic;
    d_pk.clear();
    d_pv.clear();
    for (size_t il = 0; il < layers.size(); ++il) {
        d_pk.push_back(dev_new(pred_max_pos, kv_dim));
        d_pv.push_back(dev_new(pred_max_pos, kv_dim));
    }

    // ---- waveform decoder ----
    VocDev& V = vdev;
    V.q_first_out = upload_mat(q_first_out);
    V.q_rest_out = upload_mat(q_rest_out);
    V.pre_conv_w = upload_mat(pre_conv_w);
    V.pre_conv_b = upload_vec(pre_conv_b);
    V.pre_conv_state = upload_vec(pre_conv_state);
    V.tfm_in_w = upload_mat(tfm_in_w);
    V.tfm_in_b = upload_vec(tfm_in_b);
    V.tfm_out_w = upload_mat(tfm_out_w);
    V.tfm_out_b = upload_vec(tfm_out_b);
    V.tfm_norm_w = upload_vec(tfm_norm_w);
    V.tfm.assign(tfm_layers.size(), TfmLayerDev{});
    for (size_t il = 0; il < tfm_layers.size(); ++il) {
        const TfmLayer& L = tfm_layers[il];
        TfmLayerDev& D = V.tfm[il];
        D.q = upload_mat(L.q_w);
        D.k = upload_mat(L.k_w);
        D.v = upload_mat(L.v_w);
        D.o = upload_mat(L.o_w);
        D.o_b = upload_vec(L.o_b);
        D.ln1 = upload_vec(L.ln1_w);
        D.ln2 = upload_vec(L.ln2_w);
        D.ls1 = upload_vec(L.ls1_w);
        D.ls2 = upload_vec(L.ls2_w);
        D.gate = upload_mat(L.gate_w);
        D.up = upload_mat(L.up_w);
        D.down = upload_mat(L.down_w);
    }
    V.tfm_k = upload_vec(tfm_k);
    V.tfm_v = upload_vec(tfm_v);
    V.up.assign(up_blocks.size(), UpBlockDev{});
    for (size_t bi = 0; bi < up_blocks.size(); ++bi) {
        const UpBlock& U = up_blocks[bi];
        UpBlockDev& D = V.up[bi];
        D.conv_w = upload_mat(U.conv_w);
        D.conv_b = upload_vec(U.conv_b);
        D.dwconv_w = upload_mat(U.dwconv_w);
        D.dwconv_b = upload_vec(U.dwconv_b);
        D.norm_w = upload_vec(U.norm_w);
        D.norm_b = upload_vec(U.norm_b);
        D.gamma = upload_vec(U.gamma);
        D.pw1_w = upload_mat(U.pw1_w);
        D.pw1_b = upload_vec(U.pw1_b);
        D.pw2_w = upload_mat(U.pw2_w);
        D.pw2_b = upload_vec(U.pw2_b);
        D.dw_state = upload_vec(up_dw_state[bi]);
    }
    V.dac_entry_w = upload_mat(dac_entry_w);
    V.dac_entry_b = upload_vec(dac_entry_b);
    V.dac_entry_state = upload_vec(dac_entry_state);
    V.dac.assign(dac_blocks.size(), DacBlockDev{});
    for (size_t bi = 0; bi < dac_blocks.size(); ++bi) {
        const DacBlock& B = dac_blocks[bi];
        DacBlockDev& D = V.dac[bi];
        D.snake_a = upload_vec(B.snake_a);
        D.snake_b = upload_vec(B.snake_b);
        D.conv_w = upload_mat(B.conv_w);
        D.conv_b = upload_vec(B.conv_b);
        D.tail = upload_vec(dac_tail[bi]);
        D.res.assign(B.res.size(), DacResDev{});
        for (size_t ri = 0; ri < B.res.size(); ++ri) {
            const DacRes& R = B.res[ri];
            DacResDev& RD = D.res[ri];
            RD.c1_w = upload_mat(R.c1_w);
            RD.c1_b = upload_vec(R.c1_b);
            RD.c2_w = upload_mat(R.c2_w);
            RD.c2_b = upload_vec(R.c2_b);
            RD.a1 = upload_vec(R.a1);
            RD.b1 = upload_vec(R.b1);
            RD.a2 = upload_vec(R.a2);
            RD.b2 = upload_vec(R.b2);
            RD.state = upload_vec(R.state);
        }
    }
    V.post_a = upload_vec(post_a);
    V.post_b = upload_vec(post_b);
    V.post_conv_w = upload_mat(post_conv_w);
    V.post_conv_b = upload_vec(post_conv_b);
    V.post_conv_state = upload_vec(post_conv_state);
    cudaDeviceSynchronize();

    gpu = true;
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_begin)
            .count();
    LOG_INFO("TtsCodec: GPU path enabled (device weights uploaded in " +
             std::to_string((long long)ms) + " ms)");
}

// One predictor frame, all 16 steps, device-resident (only the sampled codes
// and the code embeddings cross the bus).
void TtsCodec::Impl::gen_codes_gpu(const float* h_state, int code0, int* codes_out,
                                   float* out_embd_out) {
    for (auto& t : d_pk)
        cuda::device_zero(t->data(), (size_t)pred_max_pos * kv_dim * sizeof(float));
    for (auto& t : d_pv)
        cuda::device_zero(t->data(), (size_t)pred_max_pos * kv_dim * sizeof(float));

    const int ffn = layers.empty() ? 0 : (int)layers[0].gate_w.rows;
    auto d_cur = dev_new(1, dim);
    auto d_h = dev_new(1, dim);
    const float attn_scale = 1.f / std::sqrt((float)d_head);

    // Optional stage accounting for tuning (FORGE_TTS_PRED_PROF=1).
    const bool prof = getenv("FORGE_TTS_PRED_PROF") != nullptr;
    double t_mm = 0, t_kern = 0;
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto acc = [](double& d, std::chrono::steady_clock::time_point t0) {
        d += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                 .count();
    };

    auto step = [&](const float* in, int pos, int head_g, float* logits_out) {
        h2d(d_cur->data(), in, (size_t)dim * sizeof(float));
        for (size_t il = 0; il < pred_dev.size(); ++il) {
            const PredLayerDev& D = pred_dev[il];
            dcopy(d_h->data(), d_cur->data(), (size_t)dim * sizeof(float));
            cuda::launch_rmsnorm_rows_inplace(dpm(d_h), dp(D.ln1), 1, dim, eps);
            auto tm = now();
            auto q = gm(d_h, D.q);
            auto k = gm(d_h, D.k);
            auto v = gm(d_h, D.v);
            if (prof)
                acc(t_mm, tm);
            cuda::launch_rmsnorm_rows_inplace(dpm(q), dp(D.qn), n_head, d_head, eps);
            cuda::launch_rmsnorm_rows_inplace(dpm(k), dp(D.kn), n_head_kv, d_head, eps);
            cuda::launch_rope_neox(dpm(q), 1, n_head, d_head, pos, rope_theta);
            cuda::launch_rope_neox(dpm(k), 1, n_head_kv, d_head, pos, rope_theta);
            const size_t off = (size_t)pos * kv_dim * sizeof(float);
            dcopy((char*)d_pk[il]->data() + off, k->data(), (size_t)kv_dim * sizeof(float));
            dcopy((char*)d_pv[il]->data() + off, v->data(), (size_t)kv_dim * sizeof(float));

            auto attn = dev_new(1, n_head * d_head);
            cuda::launch_attn_decode(dp(q), dp(d_pk[il]), dp(d_pv[il]), dpm(attn), pos + 1, n_head,
                                     n_head_kv, d_head, attn_scale);
            tm = now();
            auto o = gm(attn, D.o);
            if (prof)
                acc(t_mm, tm);
            cuda::launch_add_inplace(dpm(d_cur), dp(o), dim);

            dcopy(d_h->data(), d_cur->data(), (size_t)dim * sizeof(float));
            cuda::launch_rmsnorm_rows_inplace(dpm(d_h), dp(D.ln2), 1, dim, eps);
            tm = now();
            auto g = gm(d_h, D.gate);
            auto u = gm(d_h, D.up);
            cuda::launch_silu_mul_inplace(dpm(g), dp(u), ffn);
            auto d = gm(g, D.down);
            if (prof)
                acc(t_mm, tm);
            cuda::launch_add_inplace(dpm(d_cur), dp(d), dim);
        }
        if (!logits_out)
            return;
        auto nrm = dev_new(1, dim);
        dcopy(nrm->data(), d_cur->data(), (size_t)dim * sizeof(float));
        cuda::launch_rmsnorm_rows_inplace(dpm(nrm), dp(d_norm_w), 1, dim, eps);
        auto hw = vslice(d_head_w, (int64_t)head_g * codebook, (int64_t)(head_g + 1) * codebook);
        auto tm = now();
        auto lg = gm(nrm, hw);
        if (prof)
            acc(t_mm, tm);
        auto host = stage_host((size_t)codebook);
        tm = now();
        cuda::device_to_host_copy(host, lg->data(), (size_t)codebook * sizeof(float));
        cudaStreamSynchronize(0);
        if (prof)
            acc(t_kern, tm);
        memcpy(logits_out, host, (size_t)codebook * sizeof(float));
    };

    std::vector<float> logits(codebook);
    auto draw = [&]() {
        std::uniform_real_distribution<double> dist(0.0, 1.0);
        return dist(rng);
    };

    step(h_state, 0, 0, nullptr);
    const float* code0_embd = out_embd_w.row(code0);
    step(code0_embd, 1, 0, logits.data());
    codes_out[0] = code0;
    codes_out[1] = sample_code(logits.data(), codebook, samp_top_k, samp_top_p, draw());
    for (int g = 1; g < n_acoustic; ++g) {
        const float* in = embd_plane(g - 1) + (size_t)codes_out[g] * dim;
        step(in, g + 1, g, logits.data());
        codes_out[g + 1] = sample_code(logits.data(), codebook, samp_top_k, samp_top_p, draw());
    }

    memcpy(out_embd_out, code0_embd, (size_t)dim * sizeof(float));
    for (int g = 1; g <= n_acoustic; ++g) {
        const float* e = embd_plane(g - 1) + (size_t)codes_out[g] * dim;
        for (int i = 0; i < dim; ++i)
            out_embd_out[i] += e[i];
    }
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("tts_codec gpu predictor: ") +
                                 cudaGetErrorString(err));
    }
    if (prof) {
        LOG_INFO("pred prof: gemm=" + std::to_string((long long)t_mm) +
                 "ms d2h=" + std::to_string((long long)t_kern) + "ms");
    }
}

// Windowed waveform decode, mirrored stage for stage from decode_window() but
// on device tensors. Every conv is still a sum of shifted GEMMs.
void TtsCodec::Impl::decode_window_gpu(int N, std::vector<float>& wav_out) {
    VocDev& V = vdev;

    // 1) RVQ quant decode (embedding gathers stay on the host, one H2D each)
    std::vector<float> hsem((size_t)N * cb_dim), hac((size_t)N * cb_dim), ac(cb_dim);
    for (int t = 0; t < N; ++t) {
        const TtsFrame& f = codes_buf[t];
        memcpy(hsem.data() + (size_t)t * cb_dim, q_first_cb.row(f.codes[0]),
               (size_t)cb_dim * sizeof(float));
        std::fill(ac.begin(), ac.end(), 0.f);
        for (int g = 1; g <= n_acoustic; ++g) {
            const float* r = q_rest_cb.row((size_t)(g - 1) * codebook + f.codes[g]);
            for (int i = 0; i < cb_dim; ++i)
                ac[i] += r[i];
        }
        memcpy(hac.data() + (size_t)t * cb_dim, ac.data(), (size_t)cb_dim * sizeof(float));
    }
    auto d_hidden = dev_new(N, wav_dim);
    {
        auto y1 = gm(upload_f32(hsem.data(), N, cb_dim), V.q_first_out);
        auto y2 = gm(upload_f32(hac.data(), N, cb_dim), V.q_rest_out);
        dcopy(d_hidden->data(), y1->data(), (size_t)N * wav_dim * sizeof(float));
        cuda::launch_add_inplace(dpm(d_hidden), dp(y2), N * wav_dim);
    }

    // 2) pre_conv (causal k3, persistent left context)
    const int pre_ic = pre_conv_w.cols;
    const int pre_K = 3;
    const int pre_oc = pre_conv_w.rows / pre_K;
    TensorPtr d_pre;
    {
        auto xfull = dev_new(pre_K - 1 + N, pre_ic);
        dcopy(xfull->data(), V.pre_conv_state->data(),
              (size_t)(pre_K - 1) * pre_ic * sizeof(float));
        dcopy((char*)xfull->data() + (size_t)(pre_K - 1) * pre_ic * sizeof(float), d_hidden->data(),
              (size_t)N * pre_ic * sizeof(float));
        dcopy(V.pre_conv_state->data(), (char*)xfull->data() + (size_t)N * pre_ic * sizeof(float),
              (size_t)(pre_K - 1) * pre_ic * sizeof(float));
        d_pre =
            conv1d_dev(xfull, pre_K - 1 + N, pre_ic, V.pre_conv_w, pre_K, pre_oc, 1, V.pre_conv_b);
    }

    // 3) in_proj
    auto d_cur = gm(d_pre, V.tfm_in_w);
    cuda::launch_add_bias_rows(dpm(d_cur), dp(V.tfm_in_b), N, wav_dim);

    // 4) wav transformer
    const int tfm_qd = tfm_layers[0].q_w.rows;
    const int tfm_kvd = tfm_kv_dim;
    const int nkeys = prefix + N;
    const float tfm_scale = 1.f / std::sqrt((float)tfm_d_head);
    for (size_t il = 0; il < V.tfm.size(); ++il) {
        const TfmLayerDev& D = V.tfm[il];
        auto h = dev_new(N, wav_dim);
        dcopy(h->data(), d_cur->data(), (size_t)N * wav_dim * sizeof(float));
        cuda::launch_rmsnorm_rows_inplace(dpm(h), dp(D.ln1), N, wav_dim, tfm_eps);
        auto q = gm(h, D.q);
        auto k = gm(h, D.k);
        auto v = gm(h, D.v);
        cuda::launch_rope_neox(dpm(q), N, tfm_n_head, tfm_d_head, tfm_pos, tfm_theta);
        cuda::launch_rope_neox(dpm(k), N, tfm_n_head_kv, tfm_d_head, tfm_pos, tfm_theta);

        auto kwin = dev_new(nkeys, tfm_kvd);
        auto vwin = dev_new(nkeys, tfm_kvd);
        const size_t layer_off = il * (size_t)prefix * tfm_kv_dim * sizeof(float);
        dcopy(kwin->data(), (char*)V.tfm_k->data() + layer_off,
              (size_t)prefix * tfm_kvd * sizeof(float));
        dcopy(vwin->data(), (char*)V.tfm_v->data() + layer_off,
              (size_t)prefix * tfm_kvd * sizeof(float));
        dcopy((char*)kwin->data() + (size_t)prefix * tfm_kvd * sizeof(float), k->data(),
              (size_t)N * tfm_kvd * sizeof(float));
        dcopy((char*)vwin->data() + (size_t)prefix * tfm_kvd * sizeof(float), v->data(),
              (size_t)N * tfm_kvd * sizeof(float));

        auto attn = dev_new(N, tfm_qd);
        cuda::launch_attn_window(dp(q), dp(kwin), dp(vwin), dpm(attn), N, nkeys, prefix, tfm_n_head,
                                 tfm_n_head_kv, tfm_d_head, window, tfm_pos, tfm_scale);
        auto o = gm(attn, D.o);
        cuda::launch_add_bias_rows(dpm(o), dp(D.o_b), N, wav_dim);
        cuda::launch_add_scaled_inplace(dpm(d_cur), dp(o), dp(D.ls1), N, wav_dim);

        auto h2 = dev_new(N, wav_dim);
        dcopy(h2->data(), d_cur->data(), (size_t)N * wav_dim * sizeof(float));
        cuda::launch_rmsnorm_rows_inplace(dpm(h2), dp(D.ln2), N, wav_dim, tfm_eps);
        const int ffn_d = (int)D.gate->shape()[0];
        auto g = gm(h2, D.gate);
        auto u = gm(h2, D.up);
        cuda::launch_silu_mul_inplace(dpm(g), dp(u), N * ffn_d);
        auto d2 = gm(g, D.down);
        cuda::launch_add_scaled_inplace(dpm(d_cur), dp(d2), dp(D.ls2), N, wav_dim);

        // next prefix = rows [N, N + prefix) of [old prefix || new]
        dcopy((char*)V.tfm_k->data() + layer_off, (char*)kwin->data() + (size_t)N * tfm_kvd * 4,
              (size_t)prefix * tfm_kvd * sizeof(float));
        dcopy((char*)V.tfm_v->data() + layer_off, (char*)vwin->data() + (size_t)N * tfm_kvd * 4,
              (size_t)prefix * tfm_kvd * sizeof(float));
    }
    tfm_pos += N;

    // 5) norm + out_proj -> [N, up_c]
    auto d_nrm = dev_new(N, wav_dim);
    dcopy(d_nrm->data(), d_cur->data(), (size_t)N * wav_dim * sizeof(float));
    cuda::launch_rmsnorm_rows_inplace(dpm(d_nrm), dp(V.tfm_norm_w), N, wav_dim, tfm_eps);
    const int up_c = tfm_out_w.rows;
    auto d_x = gm(d_nrm, V.tfm_out_w);
    cuda::launch_add_bias_rows(dpm(d_x), dp(V.tfm_out_b), N, up_c);
    int T_x = N;

    // 6) upsampler (ConvNeXt)
    for (size_t bi = 0; bi < V.up.size(); ++bi) {
        const UpBlockDev& D = V.up[bi];
        const UpBlock& U = up_blocks[bi];
        const int IC = U.conv_w.cols;
        const int OC = U.conv_w.rows / 2;
        const int T_in = T_x;
        auto y = convT_dev(d_x, T_in, IC, D.conv_w, 2, OC, 2);
        const int T = T_in * 2;
        cuda::launch_add_bias_rows(dpm(y), dp(D.conv_b), T, OC);
        const int K = U.K_dw;
        auto xfull = dev_new(K - 1 + T, OC);
        dcopy(xfull->data(), D.dw_state->data(), (size_t)(K - 1) * OC * sizeof(float));
        dcopy((char*)xfull->data() + (size_t)(K - 1) * OC * sizeof(float), y->data(),
              (size_t)T * OC * sizeof(float));
        dcopy(D.dw_state->data(), (char*)xfull->data() + (size_t)T * OC * sizeof(float),
              (size_t)(K - 1) * OC * sizeof(float));
        auto dw = dev_new(T, OC);
        cuda::launch_dwconv_causal(dp(xfull), dp(D.dwconv_w), dp(D.dwconv_b), dpm(dw), T, OC, K);
        cuda::launch_layernorm_rows_inplace(dpm(dw), dp(D.norm_w), dp(D.norm_b), T, OC, 1e-6f);
        const int pw = U.pw1_w.rows;
        auto p1 = gm(dw, D.pw1_w);
        cuda::launch_add_bias_rows(dpm(p1), dp(D.pw1_b), T, pw);
        cuda::launch_gelu_inplace(dpm(p1), T * pw);
        auto p2 = gm(p1, D.pw2_w);
        cuda::launch_add_bias_rows(dpm(p2), dp(D.pw2_b), T, OC);
        cuda::launch_add_scaled_inplace(dpm(y), dp(p2), dp(D.gamma), T, OC);
        d_x = y;
        T_x = T;
    }

    // 7) dac entry conv (causal k7)
    {
        const int K = 7;
        const int IC = dac_entry_w.cols;
        const int OC = dac_entry_w.rows / K;
        const int T = T_x;
        auto xfull = dev_new(K - 1 + T, IC);
        dcopy(xfull->data(), V.dac_entry_state->data(), (size_t)(K - 1) * IC * sizeof(float));
        dcopy((char*)xfull->data() + (size_t)(K - 1) * IC * sizeof(float), d_x->data(),
              (size_t)T * IC * sizeof(float));
        dcopy(V.dac_entry_state->data(), (char*)xfull->data() + (size_t)T * IC * sizeof(float),
              (size_t)(K - 1) * IC * sizeof(float));
        d_x = conv1d_dev(xfull, K - 1 + T, IC, V.dac_entry_w, K, OC, 1, V.dac_entry_b);
    }

    // 8) dac blocks: snake -> convT(k=2*stride, tail carry) -> 3 res units
    for (size_t bi = 0; bi < V.dac.size(); ++bi) {
        DacBlockDev& D = V.dac[bi];
        const DacBlock& B = dac_blocks[bi];
        const int T_in = T_x;
        cuda::launch_snake_inplace(dpm(d_x), dp(D.snake_a), dp(D.snake_b), T_in * B.ic, B.ic);
        const int K = 2 * B.stride;
        const int emit = T_in * B.stride;
        const int trim = B.stride;
        auto y = convT_dev(d_x, T_in, B.ic, D.conv_w, K, B.oc, B.stride);
        auto xx = dev_new(emit, B.oc);
        cuda::launch_convt_tail(dp(y), dp(D.tail), dpm(xx), trim, emit, B.oc);
        dcopy(D.tail->data(), (char*)y->data() + (size_t)emit * B.oc * sizeof(float),
              (size_t)trim * B.oc * sizeof(float));
        cuda::launch_add_bias_rows(dpm(xx), dp(D.conv_b), emit, B.oc);

        const int T = emit;
        for (size_t ri = 0; ri < D.res.size(); ++ri) {
            DacResDev& RD = D.res[ri];
            const DacRes& R = B.res[ri];
            const int C = R.c;
            auto res_in = dev_new(T, C);
            dcopy(res_in->data(), xx->data(), (size_t)T * C * sizeof(float));
            cuda::launch_snake_inplace(dpm(xx), dp(RD.a1), dp(RD.b1), T * C, C);
            const int KK = R.c1_w.rows / C;
            const int dil = (ri == 0) ? 1 : (ri == 1 ? 3 : 9);
            const int IC = R.c1_w.cols;
            const int pad = (KK - 1) * dil;
            auto xfull = dev_new(pad + T, IC);
            dcopy(xfull->data(), RD.state->data(), (size_t)pad * IC * sizeof(float));
            dcopy((char*)xfull->data() + (size_t)pad * IC * sizeof(float), xx->data(),
                  (size_t)T * IC * sizeof(float));
            dcopy(RD.state->data(), (char*)xfull->data() + (size_t)T * IC * sizeof(float),
                  (size_t)pad * IC * sizeof(float));
            xx = conv1d_dev(xfull, pad + T, IC, RD.c1_w, KK, C, dil, RD.c1_b);
            cuda::launch_snake_inplace(dpm(xx), dp(RD.a2), dp(RD.b2), T * C, C);
            auto o2 = conv1d_dev(xx, T, C, RD.c2_w, 1, C, 1, RD.c2_b);
            cuda::launch_add_inplace(dpm(o2), dp(res_in), T * C);
            xx = o2;
        }
        d_x = xx;
        T_x = T;
    }

    // 9) post snake + post conv -> mono, clamp
    {
        const int IC = post_conv_w.cols;
        const int K = post_conv_w.rows;  // OC == 1
        const int T = T_x;
        cuda::launch_snake_inplace(dpm(d_x), dp(V.post_a), dp(V.post_b), T * IC, IC);
        auto xfull = dev_new(K - 1 + T, IC);
        dcopy(xfull->data(), V.post_conv_state->data(), (size_t)(K - 1) * IC * sizeof(float));
        dcopy((char*)xfull->data() + (size_t)(K - 1) * IC * sizeof(float), d_x->data(),
              (size_t)T * IC * sizeof(float));
        dcopy(V.post_conv_state->data(), (char*)xfull->data() + (size_t)T * IC * sizeof(float),
              (size_t)(K - 1) * IC * sizeof(float));
        auto mono = conv1d_dev(xfull, K - 1 + T, IC, V.post_conv_w, K, 1, 1, V.post_conv_b);
        const float* p = stage_host((size_t)T);
        cuda::device_to_host_copy(const_cast<float*>(p), mono->data(), (size_t)T * sizeof(float));
        cudaStreamSynchronize(0);
        wav_out.reserve(wav_out.size() + T);
        for (int t = 0; t < T; ++t)
            wav_out.push_back(std::min(1.f, std::max(-1.f, p[t])));
    }
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("tts_codec gpu vocoder: ") + cudaGetErrorString(err));
    }
}

#endif  // USE_CUDA

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------

// The GGUF stores SnakeBeta parameters already folded (alpha = exp(raw_alpha),
// beta = 1/exp(raw_beta)); the graph only needs mul/sin/sqr/mul/add, so the
// values are consumed as-is.

bool TtsCodec::load(ModelLoader& loader, std::string* err) {
    try {
        impl_ = new Impl();
        Impl& I = *impl_;

        const std::string P = "a.gen.";

        // ---- code predictor ----
        I.embd_w = load_grouped(loader, P + "code.embd.weight");
        I.out_embd_w = load_mat_2d(loader, P + "code.out_embd.weight");
        I.norm_w = load_vec(loader, P + "code.output_norm.weight");
        I.head_w = load_grouped_16(loader, P + "code.head.weight");
        // Grouped tables are gguf ne=[dim, vocab, n_acoustic]. Take vocab and
        // group count from the head: out_embd carries extra rows (3072), so its
        // row count is NOT the codebook size.
        auto head_shape = loader.get_tensor_shape(P + "code.head.weight");  // {G, V, dim}
        I.n_acoustic = (int)head_shape[0];
        I.codebook = (int)head_shape[1];
        I.dim = (int)head_shape[2];
        const int n_layers = [&] {
            int n = 0;
            while (loader.has_tensor(P + "code.blk." + std::to_string(n) + ".attn_q.weight"))
                ++n;
            return n;
        }();
        for (int i = 0; i < n_layers; ++i) {
            const std::string b = P + "code.blk." + std::to_string(i) + ".";
            Impl::PredLayer L;
            L.ln1_w = load_vec(loader, b + "ln1.weight");
            L.q_w = load_mat_2d_16(loader, b + "attn_q.weight");
            L.k_w = load_mat_2d_16(loader, b + "attn_k.weight");
            L.v_w = load_mat_2d_16(loader, b + "attn_v.weight");
            if (loader.has_tensor(b + "attn_out.weight"))
                L.o_w = load_mat_2d_16(loader, b + "attn_out.weight");
            else
                L.o_w = load_mat_2d_16(loader, b + "attn_output.weight");
            L.q_norm = load_vec(loader, b + "attn_q_norm.weight");
            L.k_norm = load_vec(loader, b + "attn_k_norm.weight");
            L.ln2_w = load_vec(loader, b + "ln2.weight");
            L.gate_w = load_mat_2d_16(loader, b + "ffn_gate.weight");
            L.up_w = load_mat_2d_16(loader, b + "ffn_up.weight");
            L.down_w = load_mat_2d_16(loader, b + "ffn_down.weight");
            I.layers.push_back(std::move(L));
        }
        I.n_head = 16;
        I.kv_dim = I.layers[0].k_w.rows;
        I.d_head = I.layers[0].q_w.rows / I.n_head;
        I.n_head_kv = I.kv_dim / I.d_head;
        I.eps = 1e-6f;
        I.rope_theta = 1e6f;
        I.pk_cache.assign(I.layers.size(),
                          std::vector<float>((size_t)I.kv_dim * (I.n_acoustic + 1), 0.f));
        I.pv_cache.assign(I.layers.size(),
                          std::vector<float>((size_t)I.kv_dim * (I.n_acoustic + 1), 0.f));

        // ---- quantizer ----
        I.q_first_cb = load_mat_2d(loader, P + "wav.quant.first.codebook.weight");
        I.q_first_out = load_mat_2d(loader, P + "wav.quant.first.out_proj.weight");
        I.q_rest_cb = load_grouped(loader, P + "wav.quant.rest.codebook.weight");
        I.q_rest_out = load_mat_2d(loader, P + "wav.quant.rest.out_proj.weight");
        I.cb_dim = I.q_first_cb.cols;
        I.wav_dim = I.q_first_out.rows;
        {  // debug: verify rest codebook table integrity (plane checksums)
            char path[512];
            if (const char* dd = getenv("FORGE_TTS_DUMP_DIR")) {
                snprintf(path, sizeof(path), "%s/rest_cb_table.bin", dd);
                FILE* f = fopen(path, "wb");
                if (f) {
                    fwrite(I.q_rest_cb.data.data(), sizeof(float), I.q_rest_cb.data.size(), f);
                    fclose(f);
                }
                fprintf(stderr, "[tts_codec] q_rest_cb rows=%d cols=%d\n", I.q_rest_cb.rows,
                        I.q_rest_cb.cols);
            }
        }

        // ---- wav transformer ----
        I.pre_conv_w = load_conv1d_w(loader, P + "wav.pre_conv.weight");
        I.pre_conv_b = load_vec(loader, P + "wav.pre_conv.bias");
        I.tfm_in_w = load_mat_2d(loader, P + "wav.tfm.in_proj.weight");
        I.tfm_in_b = load_vec(loader, P + "wav.tfm.in_proj.bias");
        I.tfm_out_w = load_mat_2d(loader, P + "wav.tfm.out_proj.weight");
        I.tfm_out_b = load_vec(loader, P + "wav.tfm.out_proj.bias");
        I.tfm_norm_w = load_vec(loader, P + "wav.tfm.output_norm.weight");
        const int n_tfm = [&] {
            int n = 0;
            while (loader.has_tensor(P + "wav.tfm.blk." + std::to_string(n) + ".attn_q.weight"))
                ++n;
            return n;
        }();
        for (int i = 0; i < n_tfm; ++i) {
            const std::string b = P + "wav.tfm.blk." + std::to_string(i) + ".";
            Impl::TfmLayer L;
            L.q_w = load_mat_2d(loader, b + "attn_q.weight");
            L.k_w = load_mat_2d(loader, b + "attn_k.weight");
            L.v_w = load_mat_2d(loader, b + "attn_v.weight");
            L.o_w = load_mat_2d(loader, b + "attn_out.weight");
            L.o_b = load_vec_opt(loader, b + "attn_out.bias");
            L.has_o_b = !L.o_b.empty();
            L.ln1_w = load_vec(loader, b + "ln1.weight");
            L.ln2_w = load_vec(loader, b + "ln2.weight");
            L.ls1_w = load_vec_opt(loader, b + "ls1.weight");
            L.ls2_w = load_vec_opt(loader, b + "ls2.weight");
            L.has_ls1 = !L.ls1_w.empty();
            L.has_ls2 = !L.ls2_w.empty();
            L.gate_w = load_mat_2d(loader, b + "ffn_gate.weight");
            L.up_w = load_mat_2d(loader, b + "ffn_up.weight");
            L.down_w = load_mat_2d(loader, b + "ffn_down.weight");
            I.tfm_layers.push_back(std::move(L));
        }
        I.tfm_n_head = 16;
        I.tfm_d_head = I.tfm_layers[0].q_w.rows / I.tfm_n_head;
        I.tfm_kv_dim = I.tfm_layers[0].k_w.rows;
        I.tfm_n_head_kv = I.tfm_kv_dim / I.tfm_d_head;
        I.tfm_eps = 1e-5f;
        I.tfm_theta = 1e4f;
        I.window = 72;
        I.prefix = I.window - 1;
        I.tfm_k.assign((size_t)I.tfm_layers.size() * I.prefix * I.tfm_kv_dim, 0.f);
        I.tfm_v.assign((size_t)I.tfm_layers.size() * I.prefix * I.tfm_kv_dim, 0.f);
        I.pre_conv_state.assign((size_t)2 * I.pre_conv_w.cols, 0.f);

        // ---- upsampler ----
        const int n_up = [&] {
            int n = 0;
            while (loader.has_tensor(P + "wav.up.blk." + std::to_string(n) + ".conv.weight"))
                ++n;
            return n;
        }();
        for (int i = 0; i < n_up; ++i) {
            const std::string b = P + "wav.up.blk." + std::to_string(i) + ".";
            Impl::UpBlock U;
            U.conv_w = load_convT_w(loader, b + "conv.weight");
            U.conv_b = load_vec(loader, b + "conv.bias");
            U.dwconv_w = load_dwconv_w(loader, b + "dwconv.weight");
            U.dwconv_b = load_vec(loader, b + "dwconv.bias");
            U.norm_w = load_vec(loader, b + "norm.weight");
            U.norm_b = load_vec(loader, b + "norm.bias");
            U.pw1_w = load_mat_2d(loader, b + "pw1.weight");
            U.pw1_b = load_vec(loader, b + "pw1.bias");
            U.pw2_w = load_mat_2d(loader, b + "pw2.weight");
            U.pw2_b = load_vec(loader, b + "pw2.bias");
            // NOTE: the gamma tensor has no ".weight" suffix in the GGUF.
            U.gamma = load_vec(loader, b + "gamma");
            U.C = U.dwconv_w.rows;
            U.K_dw = U.dwconv_w.cols;
            I.up_dw_state.push_back(std::vector<float>((size_t)(U.K_dw - 1) * U.C, 0.f));
            I.up_blocks.push_back(std::move(U));
        }

        // ---- dac ----
        I.dac_entry_w = load_conv1d_w(loader, P + "wav.dac.entry.weight");
        I.dac_entry_b = load_vec(loader, P + "wav.dac.entry.bias");
        I.dac_entry_state.assign((size_t)6 * I.dac_entry_w.cols, 0.f);
        const int n_dac = [&] {
            int n = 0;
            while (loader.has_tensor(P + "wav.dac.blk." + std::to_string(n) + ".conv.weight"))
                ++n;
            return n;
        }();
        // strides [8, 5, 4, 3] (total 480; with the 4x upsampler = 1920 hop)
        static const int kStrides[4] = {8, 5, 4, 3};
        for (int i = 0; i < n_dac; ++i) {
            const std::string b = P + "wav.dac.blk." + std::to_string(i) + ".";
            Impl::DacBlock B;
            B.stride = kStrides[i];
            B.conv_w = load_convT_w(loader, b + "conv.weight");
            B.conv_b = load_vec(loader, b + "conv.bias");
            B.ic = B.conv_w.cols;
            B.oc = B.conv_w.rows / (2 * B.stride);
            // snake (input channels; params stored pre-folded)
            B.snake_a = load_vec(loader, b + "snake.alpha");
            B.snake_b = load_vec(loader, b + "snake.beta");
            for (int r = 0; r < 3; ++r) {
                const std::string rb = b + "res." + std::to_string(r) + ".";
                Impl::DacRes R;
                R.a1 = load_vec(loader, rb + "act1.alpha");
                R.b1 = load_vec(loader, rb + "act1.beta");
                R.a2 = load_vec(loader, rb + "act2.alpha");
                R.b2 = load_vec(loader, rb + "act2.beta");
                R.c1_w = load_conv1d_w(loader, rb + "conv1.weight");
                R.c1_b = load_vec(loader, rb + "conv1.bias");
                R.c2_w = load_conv1d_w(loader, rb + "conv2.weight");
                R.c2_b = load_vec(loader, rb + "conv2.bias");
                R.c = R.c1_w.cols;
                const int k1 = R.c1_w.rows / R.c;
                const int dil = (r == 0) ? 1 : (r == 1 ? 3 : 9);
                R.state.assign((size_t)(k1 - 1) * dil * R.c, 0.f);
                B.res.push_back(std::move(R));
            }
            I.dac_tail.push_back(std::vector<float>((size_t)B.stride * B.oc, 0.f));
            I.dac_blocks.push_back(std::move(B));
        }

        I.post_a = load_vec(loader, P + "wav.dac.post_snake.alpha");
        I.post_b = load_vec(loader, P + "wav.dac.post_snake.beta");
        I.post_conv_w = load_conv1d_w(loader, P + "wav.dac.post_conv.weight");
        I.post_conv_b = load_vec(loader, P + "wav.dac.post_conv.bias");
        I.post_conv_state.assign((size_t)(I.post_conv_w.rows - 1) * I.post_conv_w.cols, 0.f);

        // ---- public config ----
#ifdef USE_CUDA
        {
            const char* e = getenv("FORGE_TTS_CODEC_CPU");
            I.gpu = !(e && e[0] == '1');
            if (I.gpu)
                I.upload_device();
        }
#endif
        cfg_.n_acoustic = I.n_acoustic;
        cfg_.codebook_size = I.codebook;
        cfg_.code_dim = I.dim;
        cfg_.predictor_layers = (int)I.layers.size();
        cfg_.wav_dim = I.wav_dim;
        cfg_.tfm_layers = (int)I.tfm_layers.size();
        cfg_.window_frames = I.window;
        return true;
    } catch (const std::exception& e) {
        if (err)
            *err = e.what();
        LOG_ERROR("TtsCodec load failed: " + std::string(e.what()));
        delete impl_;
        impl_ = nullptr;
        return false;
    }
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

void TtsCodec::gen_codes(const float* h_state, int code0, int* codes_out, float* out_embd_out) {
    Impl& I = *impl_;
    const auto t0 = std::chrono::steady_clock::now();
    auto lap = [&] {
        I.t_pred_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                .count();
        ++I.n_pred;
    };
#ifdef USE_CUDA
    if (I.gpu) {
        I.gen_codes_gpu(h_state, code0, codes_out, out_embd_out);
        lap();
        return;
    }
#endif
    // fresh per-frame predictor state
    for (auto& c : I.pk_cache)
        std::fill(c.begin(), c.end(), 0.f);
    for (auto& c : I.pv_cache)
        std::fill(c.begin(), c.end(), 0.f);

    std::vector<float> logits(I.codebook);
    auto draw = [&]() {
        std::uniform_real_distribution<double> dist(0.0, 1.0);
        return dist(I.rng);
    };

    // position 0: hidden bridge, seeds the k/v cache (output unused)
    I.pred_step(h_state, 0, 0, nullptr);
    // position 1: embed(code0), sample with lm_head[0]
    const float* code0_embd = I.out_embd_w.row(code0);
    I.pred_step(code0_embd, 1, 0, logits.data());
    codes_out[0] = code0;
    codes_out[1] = sample_code(logits.data(), I.codebook, I.samp_top_k, I.samp_top_p, draw());

    // steps g = 1..n_acoustic-1: embed codes[g] via codebook g-1, sample head g
    for (int g = 1; g < I.n_acoustic; ++g) {
        const float* in = I.embd_plane(g - 1) + (size_t)codes_out[g] * I.dim;
        I.pred_step(in, g + 1, g, logits.data());
        codes_out[g + 1] =
            sample_code(logits.data(), I.codebook, I.samp_top_k, I.samp_top_p, draw());
    }

    // out_embd = embd(code0) + sum_{g=1..n_acoustic} embd_{g-1}(codes[g])
    memcpy(out_embd_out, code0_embd, I.dim * sizeof(float));
    for (int g = 1; g <= I.n_acoustic; ++g) {
        const float* e = I.embd_plane(g - 1) + (size_t)codes_out[g] * I.dim;
        for (int i = 0; i < I.dim; ++i)
            out_embd_out[i] += e[i];
    }
    lap();
}

bool TtsCodec::push_frame(const int* codes16, std::vector<float>& wav_out) {
    Impl& I = *impl_;
    TtsFrame f;
    memcpy(f.codes, codes16, sizeof(f.codes));
    I.last_codes = f;
    I.codes_buf.push_back(f);
    if ((int)I.codes_buf.size() >= I.window) {
        const auto t0 = std::chrono::steady_clock::now();
        I.decode_window(I.window, wav_out);
        I.t_voc_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                .count();
        ++I.n_voc;
        I.codes_buf.clear();
        return true;
    }
    return false;
}

void TtsCodec::flush(std::vector<float>& wav_out) {
    Impl& I = *impl_;
    if (I.codes_buf.empty())
        return;
    const auto t0 = std::chrono::steady_clock::now();
    I.decode_window((int)I.codes_buf.size(), wav_out);
    I.t_voc_ms +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++I.n_voc;
    I.codes_buf.clear();
#ifdef USE_CUDA
    const char* tts_backend = I.gpu ? "gpu" : "cpu";
#else
    const char* tts_backend = "cpu";
#endif
    LOG_INFO("TtsCodec: predictor " + std::to_string((long long)I.t_pred_ms) + " ms / " +
             std::to_string(I.n_pred) + " frames, vocoder " +
             std::to_string((long long)I.t_voc_ms) + " ms / " + std::to_string(I.n_voc) +
             " windows (" + tts_backend + ")");
}

TtsCodec::~TtsCodec() {
    delete impl_;
    impl_ = nullptr;
}

}  // namespace forge::tts
