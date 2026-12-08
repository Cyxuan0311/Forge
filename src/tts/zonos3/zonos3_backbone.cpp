#include "forge/tts/zonos3/zonos3_backbone.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "forge/fp16_compat.h"          // fp16_detail conversions for Q8_0 dot
#include "forge/tts/common/nn_utils.h"  // load_weight_f32, linear_rows, softmax_rows

namespace forge {
namespace tts {
namespace zonos3 {

namespace {

void rmsnorm(const float* x, float* out, const float* gamma, int n, float eps,
             bool weightless = false) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i)
        ss += (double)(x[i] * x[i]);
    const float mean = (float)(ss / n);
    const float inv = 1.0f / std::sqrt(mean + eps);
    for (int i = 0; i < n; ++i)
        out[i] = x[i] * inv * (weightless ? 1.0f : gamma[i]);
}

// y = x @ W^T, W is [out,in] row-major.
void mat(const float* x, int in, const float* W, int out, float* y) {
    linear_rows(x, 1, in, W, nullptr, out, y);
}
void matbias(const float* x, int in, const float* W, const float* b, int out, float* y) {
    linear_rows(x, 1, in, W, b, out, y);
}

// ggml's fast vector expf approximation (ggml_v_expf), scalar form.
inline float ggml_expf(float x) {
    const float r = 0x1.8p23f;
    float z = std::fma(x, 0x1.715476p+0f, r);
    float n = z - r;
    float b = std::fma(-n, 0x1.7f7d1cp-20f, std::fma(-n, 0x1.62e4p-1f, x));
    uint32_t zb;
    std::memcpy(&zb, &z, 4);
    uint32_t kb = (zb << 23) + 0x3f800000u;
    float kf;
    std::memcpy(&kf, &kb, 4);
    float u = b * b;
    float j = std::fma(std::fma(std::fma(0x1.0e4020p-7f, b, 0x1.573e2ep-5f), u,
                                std::fma(0x1.555e66p-3f, b, 0x1.fffdb6p-2f)),
                       u, 0x1.ffffecp-1f * b);
    if (std::fabs(n) <= 126.0f)
        return std::fma(j, kf, kf);
    // extreme fallback (rare here)
    uint32_t g = (n <= 0.0f) ? 0x82000000u : 0u;
    uint32_t s1b = g + 0x7f000000u;
    float s1;
    std::memcpy(&s1, &s1b, 4);
    float s2 = 1.0f / s1;
    return (n <= 0.0f) ? (std::fma(j, s2, s2)) : (std::fma(j * 0x1p126f, 0x1p-126f * s2, s2));
}
inline float sigmoid(float x) {
    return 1.0f / (1.0f + ggml_expf(-x));
}
inline float softplus(float x) {
    return x > 20.f ? x : std::log(1.0f + std::exp(x));
}
inline float silu(float x) {
    return x / (1.0f + ggml_expf(-x));
}
// ggml_vec_soft_max_f32: max-subtract, ggml_v_expf, double sum, then scale.
static void ggml_softmax(float* x, float* out, int n) {
    float mx = x[0];
    for (int i = 1; i < n; ++i)
        mx = std::max(mx, x[i]);
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        out[i] = ggml_expf(x[i] - mx);
        sum += (double)out[i];
    }
    float inv = (float)(1.0 / sum);
    for (int i = 0; i < n; ++i)
        out[i] *= inv;
}

}  // namespace

namespace {
// ggml Q8_0: 32 int8 values + one fp16 scale, 34 bytes per block.
struct Q8Block {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(Q8Block) == 34, "Q8_0 block layout");

inline float q8_scale(uint16_t h) {
    return forge::fp16_detail::float_from_bits(forge::fp16_detail::half_to_float_bits(h));
}

// Re-quantize an F32 activation row to Q8_0 exactly like ggml's
// quantize_row_q8_0_ref (per-32-block amax/127 scale, round-to-nearest int8).
static void quantize_q8_0(const float* x, int n, Q8Block* out) {
    for (int b = 0; b < n / 32; ++b) {
        const float* xv = x + b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j)
            amax = std::max(amax, std::fabs(xv[j]));
        float d = amax / 127.0f;
        // ggml AVX2 quantize_row_q8_0: id = 127/amax (not 1/d); round is
        // round-to-nearest-even (_mm256_round_ps _MM_ROUND_NEAREST), not
        // std::round (half-away-from-zero).
        float id = amax != 0.0f ? 127.0f / amax : 0.0f;
        out[b].d = forge::fp16_detail::float_to_half_bits(forge::fp16_detail::float_bits(d));
        for (int j = 0; j < 32; ++j) {
            float v = xv[j] * id;
            float rf = std::nearbyint(v);  // round-to-nearest-even
            out[b].qs[j] = (int8_t)rf;
        }
    }
}

// Reproduce ggml's AVX2 vec_dot_q8_0_q8_0: a single 8-lane accumulator,
// per-block FMA(d_scale, int8-dot-of-4, acc), then the exact hsum_float_8.
static float q8_dot(const Q8Block* w, const Q8Block* x, int nb) {
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int b = 0; b < nb; ++b) {
        float d = q8_scale(w[b].d) * q8_scale(x[b].d);
        for (int lane = 0; lane < 8; ++lane) {
            int q = 0;
            for (int j = 0; j < 4; ++j)
                q += (int)w[b].qs[lane * 4 + j] * (int)x[b].qs[lane * 4 + j];
            acc[lane] = std::fma(d, (float)q, acc[lane]);
        }
    }
    float r[4];
    for (int i = 0; i < 4; ++i)
        r[i] = acc[i + 4] + acc[i];
    float s01 = r[0] + r[2];
    float s23 = r[1] + r[3];
    return s01 + s23;
}
// Reproduce ggml_vec_dot_f32 on AVX2 (4 accumulators x 8 lanes, FMA, exact
// GGML_F32x8_REDUCE fold order). n must be a multiple of 32.
static float ggml_dot_f32(const float* x, const float* y, int n) {
    float acc[4][8] = {{0}};
    int i = 0;
    for (; i + 32 <= n; i += 32)
        for (int j = 0; j < 4; ++j)
            for (int k = 0; k < 8; ++k)
                acc[j][k] = std::fma(x[i + j * 8 + k], y[i + j * 8 + k], acc[j][k]);
    for (int k = 0; k < 8; ++k) {
        acc[0][k] += acc[2][k];
        acc[1][k] += acc[3][k];
    }
    for (int k = 0; k < 8; ++k)
        acc[0][k] += acc[1][k];
    float t0[4];
    for (int k = 0; k < 4; ++k)
        t0[k] = acc[0][k] + acc[0][k + 4];
    float r = (t0[0] + t0[1]) + (t0[2] + t0[3]);
    for (; i < n; ++i)
        r += x[i] * y[i];
    return r;
}

// ggml_vec_dot_f16_f32 AVX+F16C reduction (4x8-lane FMA, step 32; for n<32
// only acc0 is filled in steps of 8, then scalar tail). `x` is F16-widened
// values (already rounded fp16->f32 in our cache), `y` is F32.
static float ggml_dot_f16(const float* x, const float* y, int n) {
    float acc0[8] = {0}, acc1[8] = {0}, acc2[8] = {0}, acc3[8] = {0};
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        for (int k = 0; k < 8; ++k) {
            acc0[k] = std::fma(x[i + k], y[i + k], acc0[k]);
            acc1[k] = std::fma(x[i + 8 + k], y[i + 8 + k], acc1[k]);
            acc2[k] = std::fma(x[i + 16 + k], y[i + 16 + k], acc2[k]);
            acc3[k] = std::fma(x[i + 24 + k], y[i + 24 + k], acc3[k]);
        }
    }
    for (; i + 8 <= n; i += 8)
        for (int k = 0; k < 8; ++k)
            acc0[k] = std::fma(x[i + k], y[i + k], acc0[k]);
    float a[8];
    for (int k = 0; k < 8; ++k)
        a[k] = ((acc0[k] + acc1[k]) + (acc2[k] + acc3[k]));
    // horizontal: r = lo+hi, r = r + movehl(r), r = r + movehdup(r)
    float r0 = a[0] + a[4], r1 = a[1] + a[5], r2 = a[2] + a[6], r3 = a[3] + a[7];
    float rh0 = r0 + r2, rh1 = r1 + r3;
    float sum = rh0 + rh1;
    for (; i < n; ++i)
        sum += x[i] * y[i];
    return sum;
}

// ---- ggml K-quant blocks (QK_K = 256) ----
static constexpr int QK_K = 256;
struct BlockQ5K {
    uint16_t d, dmin;
    uint8_t scales[12];
    uint8_t qh[QK_K / 8];
    uint8_t qs[QK_K / 2];
};
struct BlockQ6K {
    uint8_t ql[QK_K / 2];
    uint8_t qh[QK_K / 4];
    int8_t scales[QK_K / 16];
    uint16_t d;
};
struct BlockQ8K {
    float d;
    int8_t qs[QK_K];
    int16_t bsums[QK_K / 16];
};
static_assert(sizeof(BlockQ5K) == 4 + 12 + 32 + 128, "q5_K layout");
static_assert(sizeof(BlockQ6K) == 128 + 64 + 16 + 2, "q6_K layout");
static_assert(sizeof(BlockQ8K) == 4 + 256 + 32, "q8_K layout");

inline int nearest_int_q(float f) {
    float v = f + 12582912.0f;
    int i;
    std::memcpy(&i, &v, sizeof(int));
    return (i & 0x007fffff) - 0x00400000;
}

// quantize_row_q8_K_ref: per-256-block, iscale = -127/max, qs in [1,127], d=1/iscale
static void quantize_q8_K(const float* x, int n, BlockQ8K* out) {
    for (int b = 0; b < n / QK_K; ++b) {
        const float* xv = x + b * QK_K;
        float amax = 0.0f, max = 0.0f;
        for (int j = 0; j < QK_K; ++j) {
            float ax = std::fabs(xv[j]);
            if (ax > amax) {
                amax = ax;
                max = xv[j];
            }
        }
        if (amax == 0.0f) {
            out[b].d = 0;
            std::memset(out[b].qs, 0, QK_K);
        } else {
            float iscale = -127.0f / max;
            for (int j = 0; j < QK_K; ++j)
                out[b].qs[j] = (int8_t)std::min(127, nearest_int_q(iscale * xv[j]));
            out[b].d = 1.0f / iscale;
        }
        for (int j = 0; j < QK_K / 16; ++j) {
            int s = 0;
            for (int k = 0; k < 16; ++k)
                s += out[b].qs[j * 16 + k];
            out[b].bsums[j] = (int16_t)s;
        }
    }
}

inline float hsum8(const float* a) {
    float r[4];
    for (int i = 0; i < 4; ++i)
        r[i] = a[i + 4] + a[i];
    return (r[0] + r[2]) + (r[1] + r[3]);
}

// q5_K · q8_K dot matching ggml AVX2: 8-lane FMA accumulator + hsum_float_8,
// plus a separate scalar summs for the min term.
static float dot_q5_K_q8_K(const BlockQ5K* x, const BlockQ8K* y, int nb) {
    static const uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    uint32_t utmp[4];
    uint8_t* scales = (uint8_t*)&utmp[0];
    uint8_t* mins = (uint8_t*)&utmp[2];
    int8_t aux8[QK_K];
    int16_t aux16[8];
    float acc[8] = {0};
    int32_t aux32[8];
    float summs = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* q4 = x[i].qs;
        const uint8_t* hm = x[i].qh;
        const int8_t* q8 = y[i].qs;
        std::memset(aux32, 0, 8 * sizeof(int32_t));
        int8_t* a = aux8;
        uint8_t m = 1;
        for (int j = 0; j < QK_K / 64; ++j) {
            for (int l = 0; l < 32; ++l)
                a[l] = (int8_t)(q4[l] & 0xF);
            for (int l = 0; l < 32; ++l)
                a[l] += (hm[l] & m ? 16 : 0);
            a += 32;
            m <<= 1;
            for (int l = 0; l < 32; ++l)
                a[l] = (int8_t)(q4[l] >> 4);
            for (int l = 0; l < 32; ++l)
                a[l] += (hm[l] & m ? 16 : 0);
            a += 32;
            m <<= 1;
            q4 += 32;
        }
        std::memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;
        int sumi = 0;
        for (int j = 0; j < QK_K / 16; ++j)
            sumi += y[i].bsums[j] * mins[j / 2];
        a = aux8;
        int is = 0;
        for (int j = 0; j < QK_K / 32; ++j) {
            int32_t scale = scales[is++];
            for (int l = 0; l < 8; ++l)
                aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l)
                aux32[l] += scale * aux16[l];
            q8 += 8;
            a += 8;
            for (int l = 0; l < 8; ++l)
                aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l)
                aux32[l] += scale * aux16[l];
            q8 += 8;
            a += 8;
            for (int l = 0; l < 8; ++l)
                aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l)
                aux32[l] += scale * aux16[l];
            q8 += 8;
            a += 8;
            for (int l = 0; l < 8; ++l)
                aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l)
                aux32[l] += scale * aux16[l];
            q8 += 8;
            a += 8;
        }
        float d = q8_scale(x[i].d) * y[i].d;
        for (int l = 0; l < 8; ++l)
            acc[l] = std::fma(d, (float)aux32[l], acc[l]);
        float dmin = -q8_scale(x[i].dmin) * y[i].d;
        summs += dmin * sumi;
    }
    return hsum8(acc) + summs;
}

// generic q6_K · q8_K dot (ggml_vec_dot_q6_K_q8_K_generic)
static float dot_q6_K_q8_K(const BlockQ6K* x, const BlockQ8K* y, int nb) {
    int8_t aux8[QK_K];
    int16_t aux16[8];
    float acc[8] = {0};
    int32_t aux32[8];
    for (int i = 0; i < nb; ++i) {
        const uint8_t* q4 = x[i].ql;
        const uint8_t* qh = x[i].qh;
        const int8_t* q8 = y[i].qs;
        std::memset(aux32, 0, 8 * sizeof(int32_t));
        int8_t* a = aux8;
        for (int j = 0; j < QK_K; j += 128) {
            for (int l = 0; l < 32; ++l) {
                a[l + 0] = (int8_t)((q4[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                a[l + 32] = (int8_t)((q4[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                a[l + 64] = (int8_t)((q4[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                a[l + 96] = (int8_t)((q4[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            }
            a += 128;
            q4 += 64;
            qh += 32;
        }
        a = aux8;
        int is = 0;
        for (int j = 0; j < QK_K / 16; ++j) {
            int scale = x[i].scales[is++];
            for (int l = 0; l < 8; ++l)
                aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l)
                aux32[l] += scale * aux16[l];
            q8 += 8;
            a += 8;
            for (int l = 0; l < 8; ++l)
                aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l)
                aux32[l] += scale * aux16[l];
            q8 += 8;
            a += 8;
        }
        float d = q8_scale(x[i].d) * y[i].d;
        for (int l = 0; l < 8; ++l)
            acc[l] = std::fma(d, (float)aux32[l], acc[l]);
    }
    return hsum8(acc);
}

// Matmul of one Q5_K/Q6_K expert weight [out,in] by F32 activation, using
// ggml's Q8_K requantized activation path. `data` points at the expert slice.
static void mat_k_expert(const uint8_t* data, int dtype, int out, int in, const float* x,
                         float* y) {
    const int nb = in / QK_K;
    if (nb <= 0) {
        std::memset(y, 0, out * sizeof(float));
        return;
    }
    std::vector<BlockQ8K> xq((size_t)nb);
    quantize_q8_K(x, in, xq.data());
    const size_t rowbytes = (size_t)nb * (dtype == 5 ? sizeof(BlockQ5K) : sizeof(BlockQ6K));
    for (int o = 0; o < out; ++o) {
        const uint8_t* row = data + (size_t)o * rowbytes;
        if (dtype == 5)
            y[o] = dot_q5_K_q8_K((const BlockQ5K*)row, xq.data(), nb);
        else
            y[o] = dot_q6_K_q8_K((const BlockQ6K*)row, xq.data(), nb);
    }
}
}  // namespace

bool Zonos3Backbone::load(GgufModel& gguf, std::string* err) {
    cfg_ = Zonos3Config::from(gguf);
    w_.clear();
    q8w_.clear();
    for (const auto& name : gguf.tensor_names()) {
        auto t = gguf.get_tensor(name);
        if (!t)
            continue;
        auto v = load_weight_f32(t);
        if (!v.empty())
            w_[name] = std::move(v);
        if (t->dtype() == DataType::Q8_0) {
            auto shp = t->shape();  // PyTorch [rows, cols]
            if (shp.size() == 2 && shp[1] % 32 == 0 && t->data())
                q8w_[name] = {(const uint8_t*)t->data(), shp[0], shp[1]};
        }
        if (t->dtype() == DataType::Q5_K || t->dtype() == DataType::Q6_K) {
            auto shp = t->shape();
            if (shp.size() >= 2 && t->data()) {
                kw_[name] = {(const uint8_t*)t->data(), shp[shp.size() - 2], shp[shp.size() - 1],
                             t->dtype() == DataType::Q5_K ? 5 : 6};
            }
        }
    }
    if (w_.find("token_embd.weight") == w_.end() || w_.find("output_norm.weight") == w_.end()) {
        if (err)
            *err = "zonos3: incomplete backbone tensors";
        return false;
    }
    // Allocate GDN / conv / KV state.
    const int dim = cfg_.embedding_length;
    const int d_inner = cfg_.ssm_inner_size;
    const int d_conv = cfg_.ssm_conv_kernel;
    const int n_kh = cfg_.ssm_group_count;
    const int n_vh = cfg_.ssm_time_step_rank;
    const int head_k = cfg_.ssm_state_size;
    const int head_v = d_inner / n_vh;
    const int conv_ch = d_inner + 2 * n_kh * head_k;
    gdn_state_.assign(cfg_.block_count, {});
    conv_state_.assign(cfg_.block_count, {});
    kv_cache_.assign(cfg_.block_count, {});
    for (int i = 0; i < cfg_.block_count; ++i) {
        if (cfg_.is_recurrent(i)) {
            gdn_state_[i].assign(static_cast<size_t>(n_vh) * head_v * head_v, 0.0f);
            conv_state_[i].assign(static_cast<size_t>(d_conv) * conv_ch, 0.0f);
        } else {
            const int kv_dim = cfg_.head_count_kv * cfg_.value_length;
            // lazy-grow on demand in forward_row
            kv_cache_[i].assign(static_cast<size_t>(cfg_.context_length) * 2 * kv_dim, 0.0f);
        }
    }
    n_src_ = 1 + 2 * cfg_.block_count;
    bank_.assign(static_cast<size_t>(n_src_) * dim, 0.0f);
    reset();
    return true;
}

void Zonos3Backbone::reset() {
    cache_len_ = 0;
    const int dim = cfg_.embedding_length;
    const int d_inner = cfg_.ssm_inner_size;
    const int n_vh = cfg_.ssm_time_step_rank;
    const int head_v = d_inner / n_vh;
    for (int i = 0; i < cfg_.block_count; ++i) {
        if (cfg_.is_recurrent(i)) {
            std::fill(gdn_state_[i].begin(), gdn_state_[i].end(), 0.0f);
            std::fill(conv_state_[i].begin(), conv_state_[i].end(), 0.0f);
        }
    }
    std::fill(bank_.begin(), bank_.end(), 0.0f);
    (void)dim;
    (void)head_v;
}

bool Zonos3Backbone::forward_row(const float* emb, float* hidden, std::string* err) {
    const int D = cfg_.embedding_length;
    const float eps = cfg_.norm_rms_eps;
    const int d_inner = cfg_.ssm_inner_size;
    const int n_kh = cfg_.ssm_group_count, n_vh = cfg_.ssm_time_step_rank;
    const int head_k = cfg_.ssm_state_size, head_v = d_inner / n_vh;
    const int d_conv = cfg_.ssm_conv_kernel;
    const int conv_ch = d_inner + 2 * n_kh * head_k;
    const int n_attn_heads = cfg_.head_count, n_kv = cfg_.head_count_kv;
    const int dh_k = cfg_.key_length, dh_v = cfg_.value_length;

    auto W = [&](const std::string& k) -> const float* {
        auto it = w_.find(k);
        if (it == w_.end() || it->second.empty()) {
            std::fprintf(stderr, "zonos3 missing weight: %s\n", k.c_str());
            std::abort();
        }
        return it->second.data();
    };
    // ggml-style matmul: if the weight is stored as Q8_0, re-quantize the
    // activation and use integer dot products with per-block FP16 scales.
    auto matq = [&](const float* x, int in, const std::string& k, int out, float* y) {
        auto it = q8w_.find(k);
        if (it == q8w_.end()) {
            mat(x, in, W(k), out, y);
            return;
        }
        const Q8Raw& q = it->second;
        if (q.cols != in || q.rows != out || in % 32 != 0) {
            mat(x, in, W(k), out, y);
            return;
        }
        const int nb = in / 32;
        std::vector<Q8Block> xq((size_t)nb);
        quantize_q8_0(x, in, xq.data());
        for (int o = 0; o < out; ++o)
            y[o] =
                q8_dot((const Q8Block*)(q.data + (size_t)o * nb * sizeof(Q8Block)), xq.data(), nb);
    };

    // Embedding norm (weightless) -> bank source 0
    std::vector<float> cur(static_cast<size_t>(D));
    rmsnorm(emb, cur.data(), nullptr, D, eps, true);
    auto push_bank = [&](const float* v, int src) {
        std::memcpy(&bank_[static_cast<size_t>(src) * D], v, sizeof(float) * D);
    };
    push_bank(cur.data(), 0);
    int bank_nsrc = 1;

    // attn_res_route: scores = softmax(sum over dim of rms_norm(bank_src) * query)
    // then out = sum_src probs[src] * bank_src. query is the res_score vector.
    auto route = [&](const float* query, std::vector<float>& out) {
        std::vector<float> probs(static_cast<size_t>(bank_nsrc));
        for (int s = 0; s < bank_nsrc; ++s) {
            const float* src = &bank_[static_cast<size_t>(s) * D];
            double ss = 0.0;
            for (int i = 0; i < D; ++i)
                ss += (double)(src[i] * src[i]);
            const float mean = (float)(ss / D);
            const float inv = 1.0f / std::sqrt(mean + eps);
            // ggml: scores = ggml_mul(ggml_rms_norm(bank), query) -> float
            // products, then ggml_sum_rows -> double accumulate, cast to float.
            std::vector<float> prod((size_t)D);
            for (int i = 0; i < D; ++i)
                prod[i] = (src[i] * inv) * query[i];
            double dot = 0.0;
            for (int i = 0; i < D; ++i)
                dot += (double)prod[i];
            probs[s] = (float)dot;
        }
        ggml_softmax(probs.data(), probs.data(), bank_nsrc);
        std::fill(out.begin(), out.end(), 0.0f);
        for (int s = 0; s < bank_nsrc; ++s)
            for (int i = 0; i < D; ++i)
                out[i] += probs[s] * bank_[static_cast<size_t>(s) * D + i];
    };

    for (int il = 0; il < cfg_.block_count; ++il) {
        const std::string P = "blk." + std::to_string(il) + ".";
        std::vector<float> routed(static_cast<size_t>(D));

        // ---- attention/mixer sub-layer ----
        route(W(P + "attn_res_score.weight"), routed);
        {
            std::vector<float> n(static_cast<size_t>(D));
            rmsnorm(routed.data(), n.data(), W(P + "attn_norm.weight"), D, eps);
            if (cfg_.is_recurrent(il)) {
                // --- GDN / linear attention ---
                std::vector<float> qkv(static_cast<size_t>(3 * d_inner));
                matq(n.data(), D, P + "attn_qkv.weight", 3 * d_inner, qkv.data());
                std::vector<float> z(static_cast<size_t>(d_inner));
                matq(n.data(), D, P + "attn_gate.weight", d_inner, z.data());
                std::vector<float> beta(static_cast<size_t>(n_vh));
                matq(n.data(), D, P + "ssm_beta.weight", n_vh, beta.data());
                std::vector<float> alpha(static_cast<size_t>(n_vh));
                matq(n.data(), D, P + "ssm_alpha.weight", n_vh, alpha.data());

                // depthwise causal conv over the fused q(2*n_kh*head_k)+v(d_inner) input
                const float* cw = W(P + "ssm_conv1d.weight");  // [conv_ch, d_conv]
                std::vector<float>& cst = conv_state_[il];
                // state rows 0..d_conv-1 hold the last d_conv inputs in
                // chronological order (oldest first); row d_conv-1 is current.
                std::memmove(cst.data(), cst.data() + conv_ch,
                             (d_conv - 1) * conv_ch * sizeof(float));
                std::memcpy(cst.data() + (d_conv - 1) * conv_ch, qkv.data(),
                            conv_ch * sizeof(float));
                std::vector<float> conv(static_cast<size_t>(conv_ch));
                // weight layout [conv_ch, d_conv]: w[c*d_conv + k]
                for (int c = 0; c < conv_ch; ++c) {
                    float s = 0.0f;
                    for (int k = 0; k < d_conv; ++k)
                        s += cw[c * d_conv + k] * cst[static_cast<size_t>(k) * conv_ch + c];
                    conv[c] = silu(s);  // ggml_vec_silu_f32 -> ggml_v_expf
                }
                // reference build_gdn_l2_norm: each q/k head is normalized by
                // x / sqrt(sum(x^2) + 1e-6) (the eps/n + 1/sqrt(n) combine).
                for (int h = 0; h < n_kh; ++h) {
                    for (int base : {h * head_k, (n_kh + h) * head_k}) {
                        double ss = 0.0;
                        for (int d = 0; d < head_k; ++d)
                            ss += (double)(conv[base + d] * conv[base + d]);
                        float inv = 1.0f / std::sqrt((float)ss + 1e-6f);
                        for (int d = 0; d < head_k; ++d)
                            conv[base + d] *= inv;
                    }
                }
                // q/k/v views: q then k occupy 2*n_kh*head_k, v is d_inner
                const int qkdim = 2 * n_kh * head_k;
                auto qh = [&](int h, int d) { return conv[h * head_k + d]; };
                auto kh = [&](int h, int d) { return conv[(n_kh + h) * head_k + d]; };
                auto vh = [&](int h, int d) { return conv[qkdim + h * head_v + d]; };

                std::vector<float> o(static_cast<size_t>(n_vh * head_v), 0.0f);
                float* S = gdn_state_[il].data();
                const float* dt = W(P + "ssm_dt.bias");
                const float* a = W(P + "ssm_a");
                for (int hv = 0; hv < n_vh; ++hv) {
                    int hk = hv % n_kh;
                    float g = std::exp(softplus(alpha[hv] + dt[hv]) * a[hv]);
                    float b = sigmoid(beta[hv]);
                    float* sh = &S[static_cast<size_t>(hv) * head_v * head_v];
                    // decay
                    for (int j = 0; j < head_v; ++j)
                        for (int d = 0; d < head_v; ++d)
                            sh[j * head_v + d] *= g;
                    // delta: delta_v = (v - S@k) * beta
                    std::vector<float> sk(static_cast<size_t>(head_v), 0.0f);
                    for (int j = 0; j < head_v; ++j)
                        sk[j] = ggml_dot_f32(sh + j * head_v, conv.data() + (n_kh + hk) * head_k,
                                             head_k);
                    std::vector<float> dv(static_cast<size_t>(head_v));
                    for (int j = 0; j < head_v; ++j)
                        dv[j] = (vh(hv, j) - sk[j]) * b;
                    // S += k (x) dv
                    for (int j = 0; j < head_v; ++j)
                        for (int d = 0; d < head_k && d < head_v; ++d)
                            sh[j * head_v + d] += kh(hk, d) * dv[j];
                    // out = S @ q, scale 1/sqrt(head_k)
                    float scale = 1.0f / std::sqrt(static_cast<float>(head_k));
                    for (int j = 0; j < head_v; ++j)
                        o[hv * head_v + j] =
                            ggml_dot_f32(sh + j * head_v, conv.data() + hk * head_k, head_k) *
                            scale;
                }
                // gated norm: rms_norm(o, ssm_norm, head_v) * silu(z), per head
                const float* nw = W(P + "ssm_norm.weight");
                std::vector<float> gated(static_cast<size_t>(d_inner));
                for (int hv = 0; hv < n_vh; ++hv) {
                    const float* oh = &o[static_cast<size_t>(hv) * head_v];
                    double ss = 0.0;
                    for (int d = 0; d < head_v; ++d)
                        ss += (double)(oh[d] * oh[d]);
                    const float inv = 1.0f / std::sqrt((float)(ss / head_v) + eps);
                    for (int d = 0; d < head_v; ++d) {
                        float zv = z[hv * head_v + d];
                        gated[hv * head_v + d] = oh[d] * inv * nw[d] * silu(zv);
                    }
                }
                matq(gated.data(), d_inner, P + "ssm_out.weight", D, cur.data());
            } else {
                // --- global attention ---
                std::vector<float> Q(static_cast<size_t>(n_attn_heads * dh_k)),
                    K(static_cast<size_t>(n_kv * dh_k)), V(static_cast<size_t>(n_kv * dh_v));
                matq(n.data(), D, P + "attn_q.weight", n_attn_heads * dh_k, Q.data());
                matq(n.data(), D, P + "attn_k.weight", n_kv * dh_k, K.data());
                matq(n.data(), D, P + "attn_v.weight", n_kv * dh_v, V.data());
                std::vector<float> gate(static_cast<size_t>(n_attn_heads));
                matq(n.data(), D, P + "attn_gate.weight", n_attn_heads, gate.data());
                // QK norm (no weight, fixed eps), per-head scale from attn_q_norm
                const float* qn = W(P + "attn_q_norm.weight");  // [n_head, dh_k]
                for (int h = 0; h < n_attn_heads; ++h) {
                    float* q = &Q[static_cast<size_t>(h) * dh_k];
                    double ss = 0.0;
                    for (int d = 0; d < dh_k; ++d)
                        ss += (double)(q[d] * q[d]);
                    float inv = 1.0f / std::sqrt((float)(ss / dh_k) + 1e-6f);
                    for (int d = 0; d < dh_k; ++d)
                        q[d] = (q[d] * inv) * qn[h * dh_k + d];
                }
                for (int h = 0; h < n_kv; ++h) {
                    float* k = &K[static_cast<size_t>(h) * dh_k];
                    double ss = 0.0;
                    for (int d = 0; d < dh_k; ++d)
                        ss += (double)(k[d] * k[d]);
                    float inv = 1.0f / std::sqrt((float)(ss / dh_k) + 1e-6f);
                    for (int d = 0; d < dh_k; ++d)
                        k[d] *= inv;
                }
                // RoPE on Q,K (freq_base)
                auto rope = [&](float* x, int d) {
                    for (int i = 0; i < d; i += 2) {
                        float freq =
                            1.0f / std::pow(cfg_.rope_freq_base, static_cast<float>(i) / d);
                        float ang = cache_len_ * freq, c = std::cos(ang), s = std::sin(ang);
                        float a = x[i], b = x[i + 1];
                        x[i] = a * c - b * s;
                        x[i + 1] = b * c + a * s;
                    }
                };
                for (int h = 0; h < n_attn_heads; ++h)
                    rope(&Q[static_cast<size_t>(h) * dh_k], dh_k);
                for (int h = 0; h < n_kv; ++h)
                    rope(&K[static_cast<size_t>(h) * dh_k], dh_k);
                // append K,V to cache at position cache_len_
                const int kv_dim = n_kv * dh_k;
                float* kv = kv_cache_[il].data();
                // reference KV cache is FP16 (common default); round K and V on write.
                for (int i = 0; i < kv_dim; ++i) {
                    uint16_t hk = forge::fp16_detail::float_to_half_bits(
                        forge::fp16_detail::float_bits(K[i]));
                    kv[static_cast<size_t>(cache_len_) * kv_dim + i] =
                        forge::fp16_detail::float_from_bits(
                            forge::fp16_detail::half_to_float_bits(hk));
                    uint16_t hv = forge::fp16_detail::float_to_half_bits(
                        forge::fp16_detail::float_bits(V[i]));
                    kv[static_cast<size_t>(cfg_.context_length + cache_len_) * kv_dim + i] =
                        forge::fp16_detail::float_from_bits(
                            forge::fp16_detail::half_to_float_bits(hv));
                }
                // attention over all cached positions
                std::vector<float> attn(static_cast<size_t>(n_attn_heads * dh_v), 0.0f);
                float scale = 1.0f / std::sqrt(static_cast<float>(dh_k));
                for (int h = 0; h < n_attn_heads; ++h) {
                    int hk = h / (n_attn_heads / n_kv);  // grouped-query: GQA head -> kv head
                    std::vector<float> sc(static_cast<size_t>(cache_len_ + 1));
                    for (int t = 0; t <= cache_len_; ++t) {
                        const float* kt = &kv[static_cast<size_t>(t) * kv_dim + hk * dh_k];
                        const float* qt = &Q[static_cast<size_t>(h) * dh_k];
                        sc[t] = ggml_dot_f16(kt, qt, dh_k) * scale;
                    }
                    ggml_softmax(sc.data(), sc.data(), cache_len_ + 1);
                    // kqv = V^T @ sc (ggml_mul_mat(v, kq)); gather per output dim
                    for (int d = 0; d < dh_v; ++d) {
                        std::vector<float> col((size_t)(cache_len_ + 1));
                        for (int t = 0; t <= cache_len_; ++t)
                            col[t] = kv[static_cast<size_t>(cfg_.context_length + t) * kv_dim +
                                        hk * dh_v + d];
                        int nround = (int)col.size();
                        attn[h * dh_v + d] = ggml_dot_f16(col.data(), sc.data(), nround);
                    }
                }
                // output gate (sigmoid per head) then wo
                for (int h = 0; h < n_attn_heads; ++h)
                    for (int d = 0; d < dh_v; ++d)
                        attn[h * dh_v + d] *= sigmoid(gate[h]);
                matq(attn.data(), n_attn_heads * dh_v, P + "attn_output.weight", D, cur.data());
            }
        }
        push_bank(cur.data(), bank_nsrc++);

        // ---- FFN sub-layer ----
        route(W(P + "ffn_res_score.weight"), routed);
        std::vector<float> ffn(static_cast<size_t>(D), 0.0f);
        {
            std::vector<float> n(static_cast<size_t>(D));
            rmsnorm(routed.data(), n.data(), W(P + "ffn_norm.weight"), D, eps);
            if (cfg_.is_dense_ffn(il)) {
                const int FF = cfg_.feed_forward_length;
                std::vector<float> up(static_cast<size_t>(FF)), gt(static_cast<size_t>(FF));
                matq(n.data(), D, P + "ffn_up.weight", FF, up.data());
                matq(n.data(), D, P + "ffn_gate.weight", FF, gt.data());
                for (int i = 0; i < FF; ++i)
                    up[i] = silu(gt[i]) * up[i];  // SiLU(gate) * up
                matq(up.data(), FF, P + "ffn_down.weight", D, ffn.data());
            } else {
                // latent MoE: router on full width, experts on latent
                const int E = cfg_.expert_count, topk = cfg_.expert_used_count;
                const int L = cfg_.moe_latent_size, FF = cfg_.expert_ff_length;
                std::vector<float> lg(static_cast<size_t>(E));
                {
                    std::vector<float> nr(static_cast<size_t>(D));
                    rmsnorm(n.data(), nr.data(), nullptr, D, eps, true);
                    matq(nr.data(), D, P + "ffn_gate_inp.weight", E, lg.data());
                }
                // SOFTMAX_WEIGHT gating: top-k selection uses logits + exp_probs_b
                // bias, but the softmax weights use the UNBIASED logits.
                std::vector<float> sel(lg);
                {
                    const float* b = W(P + "exp_probs_b.bias");
                    for (int e = 0; e < E; ++e)
                        sel[e] = lg[e] + b[e];
                }
                std::vector<int> idx(E);
                for (int e = 0; e < E; ++e)
                    idx[e] = e;
                std::partial_sort(idx.begin(), idx.begin() + topk, idx.end(),
                                  [&](int a, int b) { return sel[a] > sel[b]; });
                std::vector<float> wtop(static_cast<size_t>(topk));
                float sm = 0.0f;
                for (int k = 0; k < topk; ++k) {
                    wtop[k] = std::exp(lg[idx[k]]);
                    sm += wtop[k];
                }
                for (int k = 0; k < topk; ++k)
                    wtop[k] /= sm;
                std::vector<float> latent(static_cast<size_t>(L));
                matq(n.data(), D, P + "ffn_latent_down.weight", L, latent.data());
                std::vector<float> acc(static_cast<size_t>(L), 0.0f);
                auto kit = kw_.find(P + "ffn_gate_exps.weight");
                auto kit2 = kw_.find(P + "ffn_up_exps.weight");
                auto kit3 = kw_.find(P + "ffn_down_exps.weight");
                bool use_k = kit != kw_.end() && kit2 != kw_.end() && kit3 != kw_.end();
                const float* gw = use_k ? nullptr : W(P + "ffn_gate_exps.weight");  // [E,FF,L]
                const float* uw = use_k ? nullptr : W(P + "ffn_up_exps.weight");
                const float* dw = use_k ? nullptr : W(P + "ffn_down_exps.weight");  // [E,L,FF]
                for (int k = 0; k < topk; ++k) {
                    int e = idx[k];
                    std::vector<float> up(static_cast<size_t>(FF)), gt(static_cast<size_t>(FF));
                    if (use_k) {
                        const int nbL = L / QK_K;
                        size_t esz = (size_t)FF * nbL * sizeof(BlockQ5K);
                        mat_k_expert(kit->second.data + (size_t)e * esz, kit->second.dtype, FF, L,
                                     latent.data(), gt.data());
                        mat_k_expert(kit2->second.data + (size_t)e * esz, kit2->second.dtype, FF, L,
                                     latent.data(), up.data());
                    } else {
                        const float* gwe = &gw[(size_t)e * FF * L];
                        const float* uwe = &uw[(size_t)e * FF * L];
                        for (int o = 0; o < FF; ++o) {
                            float sg = 0, su = 0;
                            for (int l = 0; l < L; ++l) {
                                sg += gwe[o * L + l] * latent[l];
                                su += uwe[o * L + l] * latent[l];
                            }
                            gt[o] = sg;
                            up[o] = su;
                        }
                    }
                    for (int o = 0; o < FF; ++o)
                        up[o] = silu(gt[o]) * up[o];
                    std::vector<float> dn(static_cast<size_t>(L));
                    if (use_k) {
                        const int nbF = FF / QK_K;
                        size_t esz = (size_t)L * nbF * sizeof(BlockQ6K);
                        mat_k_expert(kit3->second.data + (size_t)e * esz, kit3->second.dtype, L, FF,
                                     up.data(), dn.data());
                    } else {
                        const float* dwe = &dw[(size_t)e * L * FF];
                        for (int l = 0; l < L; ++l) {
                            float s = 0;
                            for (int o = 0; o < FF; ++o)
                                s += dwe[l * FF + o] * up[o];
                            dn[l] = s;
                        }
                    }
                    for (int l = 0; l < L; ++l)
                        acc[l] += wtop[k] * dn[l];
                }
                matq(acc.data(), L, P + "ffn_latent_up.weight", D, ffn.data());
            }
        }
        push_bank(ffn.data(), bank_nsrc++);
    }

    // final AttnRes route + output norm
    route(W("output_res_score.weight"), cur);
    rmsnorm(cur.data(), hidden, W("output_norm.weight"), D, eps);
    ++cache_len_;
    return true;
}

}  // namespace zonos3
}  // namespace tts
}  // namespace forge
