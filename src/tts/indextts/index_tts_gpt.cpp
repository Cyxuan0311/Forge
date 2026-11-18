#include "forge/tts/indextts/index_tts_gpt.h"

#include <cmath>
#include <cstring>
#include <limits>

#include "forge/operator_matmul.h"
#include "forge/operator_norm.h"

namespace forge {
namespace tts {
namespace indextts {

namespace {

constexpr float kSqrt2OverPi = 0.79788456080286536f;  // sqrt(2/pi)

inline float gelu_new(float x) {
    return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
}

inline float half_to_float(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1;
    const uint32_t exp = (h >> 10) & 0x1f;
    const uint32_t mant = h & 0x3ff;
    float f;
    if (exp == 0)
        f = mant == 0 ? 0.0f : std::ldexp(static_cast<float>(mant), -24);
    else if (exp == 31)
        f = std::numeric_limits<float>::infinity();
    else
        f = std::ldexp(static_cast<float>(mant + 1024), static_cast<int>(exp) - 25);
    return sign ? -f : f;
}

// Dequantize a Q8_0 GGUF tensor to FP32 row-major [N, K]. The loader hands out
// the raw bytes in ggml order: blocks of 32 elements (f16 scale + 32 x int8)
// along the K dimension, K contiguous per output row.
std::vector<float> dequant_q8_0(const uint8_t* data, int64_t K, int64_t N) {
    const int64_t blocks_per_row = K / 32;
    std::vector<float> out(static_cast<size_t>(K) * N);
    for (int64_t n = 0; n < N; ++n) {
        const uint8_t* row = data + n * blocks_per_row * 34;
        float* dst = &out[static_cast<size_t>(n) * K];
        for (int64_t b = 0; b < blocks_per_row; ++b) {
            const uint8_t* blk = row + b * 34;
            const float scale = half_to_float(
                static_cast<uint16_t>(blk[0] | (blk[1] << 8)));
            for (int i = 0; i < 32; ++i)
                dst[b * 32 + i] =
                    scale * static_cast<float>(static_cast<int8_t>(blk[2 + i]));
        }
    }
    return out;
}

TensorPtr make_f32(const std::vector<int64_t>& shape, std::vector<float>&& data) {
    auto t = std::make_shared<Tensor>(DataType::FP32, shape, DeviceType::CPU);
    std::memcpy(t->data(), data.data(), data.size() * sizeof(float));
    return t;
}

// h_out = h_in + y (both [S, D] row-major FP32)
void add_inplace(const TensorPtr& h_in, const TensorPtr& y, float* h_out) {
    const size_t n = h_in->shape()[0] * h_in->shape()[1];
    const float* a = static_cast<const float*>(h_in->data());
    const float* b = static_cast<const float*>(y->data());
    for (size_t i = 0; i < n; ++i) h_out[i] = a[i] + b[i];
}

// Loads one 2D Q8_0/F32 weight, dequantized to FP32 [out, in] (row-major).
TensorPtr load_weight_f32(GgufModel& gguf, const std::string& name, int64_t rows,
                          int64_t cols, std::string* err) {
    auto t = gguf.get_tensor(name, DeviceType::CPU);
    if (!t || t->shape().size() != 2 || t->shape()[0] != rows ||
        t->shape()[1] != cols) {
        if (err) *err = "missing/shape-mismatch 2D tensor: " + name;
        return nullptr;
    }
    if (t->dtype() == DataType::FP32) return t;
    if (t->dtype() != DataType::Q8_0) {
        if (err) *err = "unsupported weight dtype for " + name;
        return nullptr;
    }
    return make_f32(std::vector<int64_t>{rows, cols},
                    dequant_q8_0(static_cast<const uint8_t*>(t->data()), cols, rows));
}

// Loads one 1D FP32 vector (bias / layernorm weight), zero-copy.
TensorPtr load_vector_f32(GgufModel& gguf, const std::string& name, int64_t n,
                          std::string* err) {
    auto t = gguf.get_tensor(name, DeviceType::CPU);
    if (!t || t->shape().size() != 1 || t->shape()[0] != n ||
        t->dtype() != DataType::FP32) {
        if (err) *err = "missing/invalid FP32 vector: " + name;
        return nullptr;
    }
    return t;
}

}  // namespace

TensorPtr IndexTtsGpt::load_weight(GgufModel& gguf, const std::string& name,
                                   int64_t rows, int64_t cols, std::string* err) {
    return load_weight_f32(gguf, name, rows, cols, err);
}

TensorPtr IndexTtsGpt::load_vector(GgufModel& gguf, const std::string& name,
                                   int64_t n, std::string* err) {
    return load_vector_f32(gguf, name, n, err);
}

bool IndexTtsGpt::load(GgufModel& gguf, std::string* err) {
    const int64_t D = cfg_.dim;
    const int64_t F = 4 * D;
    blocks_.assign(cfg_.layers, {});
    for (int i = 0; i < cfg_.layers; ++i) {
        const std::string p = "gpt.gpt.h." + std::to_string(i) + ".";
        Block& b = blocks_[i];
        if (!(b.ln1_w = load_vector(gguf, p + "ln_1.weight", D, err))) return false;
        if (!(b.ln1_b = load_vector(gguf, p + "ln_1.bias", D, err))) return false;
        if (!(b.attn_c_attn_w = load_weight(gguf, p + "attn.c_attn.weight", 3 * D, D, err)))
            return false;
        if (!(b.attn_c_attn_b = load_vector(gguf, p + "attn.c_attn.bias", 3 * D, err)))
            return false;
        if (!(b.attn_c_proj_w = load_weight(gguf, p + "attn.c_proj.weight", D, D, err)))
            return false;
        if (!(b.attn_c_proj_b = load_vector(gguf, p + "attn.c_proj.bias", D, err)))
            return false;
        if (!(b.ln2_w = load_vector(gguf, p + "ln_2.weight", D, err))) return false;
        if (!(b.ln2_b = load_vector(gguf, p + "ln_2.bias", D, err))) return false;
        if (!(b.mlp_c_fc_w = load_weight(gguf, p + "mlp.c_fc.weight", F, D, err)))
            return false;
        if (!(b.mlp_c_fc_b = load_vector(gguf, p + "mlp.c_fc.bias", F, err))) return false;
        if (!(b.mlp_c_proj_w = load_weight(gguf, p + "mlp.c_proj.weight", D, F, err)))
            return false;
        if (!(b.mlp_c_proj_b = load_vector(gguf, p + "mlp.c_proj.bias", D, err)))
            return false;
    }
    if (!(ln_f_w_ = load_vector(gguf, "gpt.gpt.ln_f.weight", D, err))) return false;
    if (!(ln_f_b_ = load_vector(gguf, "gpt.gpt.ln_f.bias", D, err))) return false;
    if (!(mel_head_w_ = load_weight(gguf, "gpt.mel_head.weight", cfg_.num_mel_codes, D, err)))
        return false;
    if (!(mel_head_b_ = load_vector(gguf, "gpt.mel_head.bias", cfg_.num_mel_codes, err)))
        return false;
    k_cache_.assign(cfg_.layers, {});
    v_cache_.assign(cfg_.layers, {});
    cached_len_ = 0;
    loaded_ = true;
    return true;
}

void IndexTtsGpt::reset_cache() {
    for (auto& k : k_cache_) k.clear();
    for (auto& v : v_cache_) v.clear();
    cached_len_ = 0;
}

TensorPtr IndexTtsGpt::block_forward(const TensorPtr& h, int layer, bool write_cache) {
    const Block& blk = blocks_[layer];
    const int64_t D = cfg_.dim;
    const int64_t S = h->shape()[0];
    const int64_t hd = D / cfg_.heads;
    const int64_t cached_before = cached_len_;

    // ---- ln_1 -> fused QKV ----
    auto hn = ops::layer_norm(h, blk.ln1_w, blk.ln1_b, cfg_.layer_norm_eps);
    auto qkv = ops::matmul_transB(hn, blk.attn_c_attn_w, blk.attn_c_attn_b);
    const float* qkvp = static_cast<const float*>(qkv->data());

    // ---- append K/V to cache (row-major [S_total, D], head-interleaved) ----
    if (write_cache) {
        k_cache_[layer].resize(static_cast<size_t>(cached_before + S) * D);
        v_cache_[layer].resize(static_cast<size_t>(cached_before + S) * D);
        for (int64_t s = 0; s < S; ++s) {
            std::memcpy(k_cache_[layer].data() + (cached_before + s) * D,
                        qkvp + s * 3 * D + D, D * sizeof(float));
            std::memcpy(v_cache_[layer].data() + (cached_before + s) * D,
                        qkvp + s * 3 * D + 2 * D, D * sizeof(float));
        }
    }
    if (layer == cfg_.layers - 1) cached_len_ = cached_before + S;
    const float* kc = k_cache_[layer].data();
    const float* vc = v_cache_[layer].data();
    const int64_t key_len = cached_before + S;

    // ---- causal attention over the cache (single sequence, FP32) ----
    std::vector<float> attn_out(static_cast<size_t>(S) * D);
    std::vector<float> scores(key_len);
    for (int64_t s = 0; s < S; ++s) {
        const int64_t q_pos = cached_before + s;
        const float* q_row = qkvp + s * 3 * D;
        for (int hci = 0; hci < cfg_.heads; ++hci) {
            const int64_t off = hci * hd;
            const float* q_h = q_row + off;
            // scores: dot(q, k_j) / sqrt(head_dim), keys 0..q_pos
            float maxv = -std::numeric_limits<float>::infinity();
            for (int64_t j = 0; j <= q_pos; ++j) {
                const float* k_j = kc + j * D + off;
                float dot = 0.0f;
                for (int64_t d = 0; d < hd; ++d) dot += q_h[d] * k_j[d];
                dot /= std::sqrt(static_cast<float>(hd));
                scores[j] = dot;
                if (dot > maxv) maxv = dot;
            }
            float denom = 0.0f;
            for (int64_t j = 0; j <= q_pos; ++j) {
                scores[j] = std::exp(scores[j] - maxv);
                denom += scores[j];
            }
            float* out_h = &attn_out[static_cast<size_t>(s) * D + off];
            for (int64_t d = 0; d < hd; ++d) out_h[d] = 0.0f;
            for (int64_t j = 0; j <= q_pos; ++j) {
                const float p = scores[j] / denom;
                const float* v_j = vc + j * D + off;
                for (int64_t d = 0; d < hd; ++d) out_h[d] += p * v_j[d];
            }
        }
    }

    // ---- c_proj + residual ----
    auto attn_t = make_f32({S, D}, std::move(attn_out));
    auto proj = ops::matmul_transB(attn_t, blk.attn_c_proj_w, blk.attn_c_proj_b);
    auto h1 = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{S, D},
                                       DeviceType::CPU);
    add_inplace(h, proj, static_cast<float*>(h1->data()));
    const float* h1p = static_cast<const float*>(h1->data());

    // ---- ln_2 -> c_fc -> gelu_new -> c_proj + residual ----
    auto hn2 = ops::layer_norm(h1, blk.ln2_w, blk.ln2_b, cfg_.layer_norm_eps);
    auto fc = ops::matmul_transB(hn2, blk.mlp_c_fc_w, blk.mlp_c_fc_b);
    float* fcp = static_cast<float*>(fc->data());
    const int64_t F = fc->shape()[1];
    for (size_t i = 0; i < static_cast<size_t>(S) * F; ++i) fcp[i] = gelu_new(fcp[i]);
    auto proj2 = ops::matmul_transB(fc, blk.mlp_c_proj_w, blk.mlp_c_proj_b);
    auto h2 = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{S, D},
                                       DeviceType::CPU);
    add_inplace(h1, proj2, static_cast<float*>(h2->data()));
    return h2;
}

TensorPtr IndexTtsGpt::forward(const TensorPtr& emb) {
    reset_cache();
    layer_outputs.clear();
    TensorPtr h = emb;
    for (int i = 0; i < cfg_.layers; ++i) {
        h = block_forward(h, i, /*write_cache=*/true);
        if (capture_layers) layer_outputs.push_back(h);
    }
    return h;
}

TensorPtr IndexTtsGpt::forward_step(const TensorPtr& emb) {
    TensorPtr h = emb;
    for (int i = 0; i < cfg_.layers; ++i) {
        h = block_forward(h, i, /*write_cache=*/true);
        if (capture_layers) layer_outputs.push_back(h);
    }
    return h;
}

TensorPtr IndexTtsGpt::final_norm(const TensorPtr& hidden) {
    return ops::layer_norm(hidden, ln_f_w_, ln_f_b_, cfg_.layer_norm_eps);
}

TensorPtr IndexTtsGpt::logits(const TensorPtr& hidden) {
    return ops::matmul_transB(final_norm(hidden), mel_head_w_, mel_head_b_);
}

// ============================ IndexTtsGptEmbeddings ============================

bool IndexTtsGptEmbeddings::load(GgufModel& gguf, std::string* err) {
    constexpr int64_t D = 1280;
    if (!(spk_w_ = load_weight_f32(gguf, "gpt.spk_emb_proj.weight", D, 192, err)))
        return false;
    if (!(spk_b_ = load_vector_f32(gguf, "gpt.spk_emb_proj.bias", D, err)))
        return false;
    if (!(text_emb_ = load_weight_f32(gguf, "gpt.text_embedding.weight", 60510, D, err)))
        return false;
    if (!(text_pos_ = load_weight_f32(gguf, "gpt.text_pos_embedding.emb.weight", 602, D, err)))
        return false;
    if (!(lang_emb_ = load_weight_f32(gguf, "gpt.lang_embedding.weight", 107, D, err)))
        return false;
    if (!(mel_emb_ = load_weight_f32(gguf, "gpt.mel_embedding.weight", 8194, D, err)))
        return false;
    if (!(mel_pos_ = load_weight_f32(gguf, "gpt.mel_pos_embedding.emb.weight", 1818, D, err)))
        return false;
    return true;
}

TensorPtr IndexTtsGptEmbeddings::build_prefill(const float* spk_192,
                                               const float* emo_vec,
                                               const std::vector<int64_t>& text_tokens,
                                               int64_t lang_row,
                                               const IndexTtsGptConfig& cfg) const {
    constexpr int64_t D = 1280;
    const int64_t Lt = static_cast<int64_t>(text_tokens.size()) + 2;
    const int64_t S = 3 + Lt + 1;

    auto spk_x = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{1, 192},
                                          DeviceType::CPU);
    std::memcpy(spk_x->data(), spk_192, 192 * sizeof(float));
    auto spk_y = ops::matmul_transB(spk_x, spk_w_, spk_b_);  // [1, 1280]

    auto out = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{S, D},
                                        DeviceType::CPU);
    float* o = static_cast<float*>(out->data());
    std::memset(o, 0, static_cast<size_t>(S) * D * sizeof(float));

    // conds row 0: spk_emb_proj(spk) + emo_vec; rows 1..2 stay zero
    const float* sy = static_cast<const float*>(spk_y->data());
    for (int64_t d = 0; d < D; ++d)
        o[d] = sy[d] + (emo_vec ? emo_vec[d] : 0.0f);

    // text rows: text_embedding[tok] + text_pos[i] + lang_embedding[lang_row]
    const float* te = static_cast<const float*>(text_emb_->data());
    const float* tp = static_cast<const float*>(text_pos_->data());
    const float* le = static_cast<const float*>(lang_emb_->data()) + lang_row * D;
    const int64_t vocab = text_emb_->shape()[0];
    for (int64_t i = 0; i < Lt; ++i) {
        const int64_t tok = (i == 0)          ? cfg.start_text_token
                            : (i == Lt - 1)   ? cfg.stop_text_token
                                              : text_tokens[static_cast<size_t>(i - 1)];
        if (tok < 0 || tok >= vocab) return nullptr;
        float* row = o + (3 + i) * D;
        for (int64_t d = 0; d < D; ++d)
            row[d] = te[tok * D + d] + tp[i * D + d] + le[d];
    }

    // mel start row: mel_embedding[start_mel] + mel_pos[0]
    const float* me = static_cast<const float*>(mel_emb_->data()) + cfg.start_mel_token * D;
    const float* mp = static_cast<const float*>(mel_pos_->data());
    float* row = o + (S - 1) * D;
    for (int64_t d = 0; d < D; ++d) row[d] = me[d] + mp[d];
    return out;
}

TensorPtr IndexTtsGptEmbeddings::decode_emb(int64_t mel_token, int64_t mel_pos) const {
    constexpr int64_t D = 1280;
    const float* me = static_cast<const float*>(mel_emb_->data()) + mel_token * D;
    const float* mp = static_cast<const float*>(mel_pos_->data()) + mel_pos * D;
    auto out = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{1, D},
                                        DeviceType::CPU);
    float* o = static_cast<float*>(out->data());
    for (int64_t d = 0; d < D; ++d) o[d] = me[d] + mp[d];
    return out;
}

}  // namespace indextts
}  // namespace tts
}  // namespace forge
