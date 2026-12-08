#include "forge/tts/s2pro/s2pro_backbone.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "forge/fp16_compat.h"
#include "forge/gguf_model.h"
#include "forge/tensor.h"
#include "forge/tts/common/nn_utils.h"
#include "forge/tts/s2pro/s2pro_config.h"

namespace forge {
namespace tts {
namespace s2pro {

namespace {

inline float h2f(uint16_t h) {
    return forge::fp16_detail::float_from_bits(forge::fp16_detail::half_to_float_bits(h));
}
// gemm with a Mat that may store FP16 weights (h) or FP32 (d).
inline void gemmM(const float* x, int rows, int in, const S2ProBackbone::Mat& m, float* y) {
    if (m.h.empty()) {
        linear_rows(x, rows, in, m.d.data(), nullptr, m.out, y);
        return;
    }
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + (size_t)r * in;
        float* yr = y + (size_t)r * m.out;
        for (int o = 0; o < m.out; ++o) {
            const uint16_t* wr = m.h.data() + (size_t)o * in;
            float s = 0.0f;
            for (int i = 0; i < in; ++i)
                s += xr[i] * h2f(wr[i]);
            yr[o] = s;
        }
    }
}
inline void to_half(const std::vector<float>& f, std::vector<uint16_t>& h) {
    h.resize(f.size());
    for (size_t i = 0; i < f.size(); ++i)
        h[i] = forge::fp16_detail::float_to_half_bits(forge::fp16_detail::float_bits(f[i]));
}
inline float rms_norm(const float* x, const float* w, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i)
        ss += (double)x[i] * x[i];
    return 1.0f / std::sqrt((float)(ss / n) + eps);
}
// RoPE NORMAL (adjacent pairs), applied per head over head_dim.
inline void rope(std::vector<float>& t, int seq, int nheads, int hd, float base) {
    for (int s = 0; s < seq; ++s)
        for (int h = 0; h < nheads; ++h) {
            float* row = t.data() + (size_t)(s * nheads + h) * hd;
            for (int i = 0; i < hd; i += 2) {
                float ang = (float)s / std::pow(base, (float)i / hd);
                float c = std::cos(ang), sn = std::sin(ang);
                float a = row[i], b = row[i + 1];
                row[i] = a * c - b * sn;
                row[i + 1] = a * sn + b * c;
            }
        }
}

}  // namespace

bool S2ProBackbone::load(GgufModel& model, const S2ProConfig& cfg, std::string* err) {
    dim_ = cfg.embedding_length;
    vocab_size_ = cfg.vocab_size;
    n_head_ = cfg.head_count;
    n_kv_ = cfg.head_count_kv;
    nb_cb_ = cfg.num_codebooks;
    codebook_size_ = cfg.codebook_size;
    sem_begin_ = cfg.semantic_begin_id;
    sem_end_ = cfg.semantic_end_id;
    rope_base_ = cfg.rope_freq_base;
    eps_ = cfg.rms_norm_eps;
    has_qk_norm_ = cfg.attention_qk_norm;
    scale_cb_ = cfg.scale_codebook_embeddings;
    head_dim_ = n_head_ > 0 ? dim_ / n_head_ : 128;
    // q_norm gives head_dim explicitly if present
    {
        auto t = model.get_tensor("layers.0.attention.q_norm.weight");
        if (t)
            head_dim_ = (int)t->numel();
    }
    fast_dim_ = cfg.fast_embedding_length;
    fast_n_head_ = cfg.fast_head_count;
    fast_n_kv_ = cfg.fast_head_count_kv;
    fast_head_dim_ =
        cfg.fast_head_dim > 0 ? cfg.fast_head_dim : (fast_dim_ / std::max(1, fast_n_head_));
    fast_rope_base_ = cfg.fast_rope_freq_base;
    fast_eps_ = cfg.fast_rms_norm_eps;
    has_fast_ = cfg.fast_block_count > 0;

    auto get = [&](const std::string& n) -> std::vector<float> {
        auto t = model.get_tensor(n);
        return t ? load_weight_f32(t) : std::vector<float>{};
    };
    auto mat = [&](const std::string& n) -> Mat {
        Mat m;
        m.d = get(n);
        auto sh = model.get_tensor_shape(n);
        if (sh.size() >= 2) {
            m.out = (int)sh[0];
            m.in = (int)sh[1];
        }
        return m;
    };
    // Big transformer weights -> FP16 storage to stay within RAM.
    auto mat16 = [&](const std::string& n) -> Mat {
        Mat m;
        m.d = get(n);
        auto sh = model.get_tensor_shape(n);
        if (sh.size() >= 2) {
            m.out = (int)sh[0];
            m.in = (int)sh[1];
        }
        to_half(m.d, m.h);
        std::vector<float>().swap(m.d);  // release FP32 immediately
        return m;
    };

    emb_ = mat16("embeddings.weight");
    cb_emb_ = mat16("codebook_embeddings.weight");
    // tie_word_embeddings: logits use emb_ directly (no separate copy)
    final_norm_ = get("norm.weight");

    for (int il = 0; il < cfg.block_count; ++il) {
        std::string s = "layers." + std::to_string(il);
        Layer L;
        L.wqkv = mat16(s + ".attention.wqkv.weight");
        L.wo = mat16(s + ".attention.wo.weight");
        L.w1 = mat16(s + ".feed_forward.w1.weight");
        L.w2 = mat16(s + ".feed_forward.w2.weight");
        L.w3 = mat16(s + ".feed_forward.w3.weight");
        L.attn_norm = get(s + ".attention_norm.weight");
        L.ffn_norm = get(s + ".ffn_norm.weight");
        if (has_qk_norm_) {
            L.q_norm = get(s + ".attention.q_norm.weight");
            L.k_norm = get(s + ".attention.k_norm.weight");
        }
        if (L.wqkv.h.empty() || L.wo.h.empty()) {
            if (err)
                *err = "s2pro backbone: missing layer " + s;
            return false;
        }
        layers_.push_back(std::move(L));
    }

    if (has_fast_) {
        fast_emb_ = mat("fast_embeddings.weight");
        fast_out_ = mat("fast_output.weight");
        fast_norm_ = get("fast_norm.weight");
        auto pj = model.get_tensor("fast_project_in.weight");
        if (pj)
            fast_project_in_ = load_weight_f32(pj);
        for (int il = 0; il < cfg.fast_block_count; ++il) {
            std::string s = "fast_layers." + std::to_string(il);
            FastLayer L;
            L.wqkv = mat16(s + ".attention.wqkv.weight");
            L.wo = mat16(s + ".attention.wo.weight");
            L.w1 = mat16(s + ".feed_forward.w1.weight");
            L.w2 = mat16(s + ".feed_forward.w2.weight");
            L.w3 = mat16(s + ".feed_forward.w3.weight");
            L.attn_norm = get(s + ".attention_norm.weight");
            L.ffn_norm = get(s + ".ffn_norm.weight");
            fast_layers_.push_back(std::move(L));
        }
    }

    // Cap the KV cache: 36 layers x 32768 tokens would be ~10 GB on its own.
    // WIP end-to-end path only needs a few hundred tokens.
    int cache_seq = cfg.context_length > 0 ? std::min(cfg.context_length, 1024) : 1024;
    set_max_seq(cache_seq);
    return true;
}

void S2ProBackbone::set_max_seq(int n) {
    max_seq_ = n;
    kc_.assign(layers_.size(), std::vector<float>());
    vc_.assign(layers_.size(), std::vector<float>());
    for (size_t i = 0; i < layers_.size(); ++i) {
        kc_[i].assign((size_t)max_seq_ * n_kv_ * head_dim_, 0.0f);
        vc_[i].assign((size_t)max_seq_ * n_kv_ * head_dim_, 0.0f);
    }
    n_past_ = 0;
}
void S2ProBackbone::reset() {
    n_past_ = 0;
}

void S2ProBackbone::slowForward(const int32_t* flat, int n_tokens, std::vector<float>& hidden,
                                std::vector<float>& logits) {
    const int q_size = n_head_ * head_dim_;
    const int kv_size = n_kv_ * head_dim_;
    const float attn_scale = 1.0f / std::sqrt((float)head_dim_);
    const float sem_scale = 1.0f / std::sqrt((float)(nb_cb_ + 1));
    int codebook_dim = nb_cb_ + 1;
    int total = n_past_ + n_tokens;

    // Embedding: x = emb[semantic] + mask * sum_cb cb_emb[code + cb*codebook_size]
    std::vector<float> x((size_t)n_tokens * dim_, 0.0f);
    for (int t = 0; t < n_tokens; ++t) {
        int sem = flat[t * codebook_dim];
        bool is_sem = (sem >= sem_begin_ && sem <= sem_end_);
        float scale = (scale_cb_ && is_sem) ? sem_scale : 1.0f;
        if (sem >= 0 && sem < vocab_size_)
            for (int d = 0; d < dim_; ++d)
                x[(size_t)t * dim_ + d] = h2f(emb_.h[(size_t)sem * dim_ + d]) * scale;
        if (is_sem) {
            for (int cb = 0; cb < nb_cb_; ++cb) {
                int v = flat[t * codebook_dim + cb + 1] + cb * codebook_size_;
                if (v >= 0 && v < (int)(cb_emb_.h.size() / dim_))
                    for (int d = 0; d < dim_; ++d)
                        x[(size_t)t * dim_ + d] += h2f(cb_emb_.h[(size_t)v * dim_ + d]) * scale;
            }
        }
    }

    for (size_t il = 0; il < layers_.size(); ++il) {
        const Layer& L = layers_[il];
        std::vector<float> xn = x;
        for (int t = 0; t < n_tokens; ++t) {
            float sc = rms_norm(xn.data() + (size_t)t * dim_, L.attn_norm.data(), dim_, eps_);
            for (int d = 0; d < dim_; ++d)
                xn[(size_t)t * dim_ + d] *= sc;
        }
        std::vector<float> qkv((size_t)n_tokens * L.wqkv.out);
        gemmM(xn.data(), n_tokens, dim_, L.wqkv, qkv.data());
        std::vector<float> q((size_t)n_tokens * q_size), k((size_t)n_tokens * kv_size),
            v((size_t)n_tokens * kv_size);
        for (int t = 0; t < n_tokens; ++t) {
            const float* b = qkv.data() + (size_t)t * L.wqkv.out;
            std::memcpy(q.data() + (size_t)t * q_size, b, q_size * sizeof(float));
            std::memcpy(k.data() + (size_t)t * kv_size, b + q_size, kv_size * sizeof(float));
            std::memcpy(v.data() + (size_t)t * kv_size, b + q_size + kv_size,
                        kv_size * sizeof(float));
        }
        if (has_qk_norm_) {
            for (int t = 0; t < n_tokens; ++t) {
                float sq =
                    rms_norm(q.data() + (size_t)t * q_size, L.q_norm.data(), head_dim_, eps_);
                float sk =
                    rms_norm(k.data() + (size_t)t * kv_size, L.k_norm.data(), head_dim_, eps_);
                for (int h = 0; h < n_head_; ++h) {
                    float* p = q.data() + (size_t)t * q_size + h * head_dim_;
                    for (int d = 0; d < head_dim_; ++d)
                        p[d] *= sq;
                }
                for (int h = 0; h < n_kv_; ++h) {
                    float* p = k.data() + (size_t)t * kv_size + h * head_dim_;
                    for (int d = 0; d < head_dim_; ++d)
                        p[d] *= sk;
                }
            }
        }
        rope(q, n_tokens, n_head_, head_dim_, rope_base_);
        rope(k, n_tokens, n_kv_, head_dim_, rope_base_);
        // write K,V into cache at n_past_
        for (int t = 0; t < n_tokens; ++t) {
            std::memcpy(kc_[il].data() + (size_t)(n_past_ + t) * kv_size,
                        k.data() + (size_t)t * kv_size, kv_size * sizeof(float));
            std::memcpy(vc_[il].data() + (size_t)(n_past_ + t) * kv_size,
                        v.data() + (size_t)t * kv_size, kv_size * sizeof(float));
        }
        // attention over cached K,V [0, total)
        std::vector<float> attn((size_t)n_tokens * q_size, 0.0f);
        int rep = n_head_ / n_kv_;
        for (int t = 0; t < n_tokens; ++t) {
            int qi = n_past_ + t;
            for (int h = 0; h < n_head_; ++h) {
                int kh = h / rep;
                const float* qh = q.data() + (size_t)t * q_size + h * head_dim_;
                std::vector<float> sc(total);
                for (int j = 0; j <= qi; ++j) {
                    const float* kj = kc_[il].data() + (size_t)j * kv_size + kh * head_dim_;
                    float s = 0.0f;
                    for (int d = 0; d < head_dim_; ++d)
                        s += qh[d] * kj[d];
                    sc[j] = s * attn_scale;
                }
                float mx = *std::max_element(sc.begin(), sc.begin() + qi + 1);
                double sum = 0.0;
                for (int j = 0; j <= qi; ++j) {
                    sc[j] = std::exp(sc[j] - mx);
                    sum += sc[j];
                }
                float inv = (float)(1.0 / sum);
                float* out = attn.data() + (size_t)t * q_size + h * head_dim_;
                for (int j = 0; j <= qi; ++j) {
                    float p = sc[j] * inv;
                    const float* vj = vc_[il].data() + (size_t)j * kv_size + kh * head_dim_;
                    for (int d = 0; d < head_dim_; ++d)
                        out[d] += p * vj[d];
                }
            }
        }
        std::vector<float> ao((size_t)n_tokens * dim_);
        gemmM(attn.data(), n_tokens, q_size, L.wo, ao.data());
        for (int t = 0; t < n_tokens; ++t)
            for (int d = 0; d < dim_; ++d)
                x[(size_t)t * dim_ + d] += ao[(size_t)t * dim_ + d];
        // FFN (SwiGLU)
        std::vector<float> hn = x;
        for (int t = 0; t < n_tokens; ++t) {
            float sc = rms_norm(hn.data() + (size_t)t * dim_, L.ffn_norm.data(), dim_, eps_);
            for (int d = 0; d < dim_; ++d)
                hn[(size_t)t * dim_ + d] *= sc;
        }
        int ff = L.w1.out;
        std::vector<float> g((size_t)n_tokens * ff), u((size_t)n_tokens * ff);
        gemmM(hn.data(), n_tokens, dim_, L.w1, g.data());
        gemmM(hn.data(), n_tokens, dim_, L.w3, u.data());
        silu_mul_inplace(g.data(), u.data(), g.size());
        std::vector<float> fo((size_t)n_tokens * dim_);
        gemmM(g.data(), n_tokens, ff, L.w2, fo.data());
        for (size_t i = 0; i < fo.size(); ++i)
            x[i] += fo[i];
    }
    // final norm, last token hidden, logits
    float fn = rms_norm(x.data() + (size_t)(n_tokens - 1) * dim_, final_norm_.data(), dim_, eps_);
    hidden.assign(dim_, 0.0f);
    for (int d = 0; d < dim_; ++d)
        hidden[d] = x[(size_t)(n_tokens - 1) * dim_ + d] * fn;
    logits.assign(vocab_size_, 0.0f);
    gemmM(hidden.data(), 1, dim_, emb_, logits.data());
}

bool S2ProBackbone::prefill(const int32_t* flat, int n_tokens, std::vector<float>& hidden,
                            std::vector<float>& logits, std::string* err) {
    if (n_past_ + n_tokens > max_seq_) {
        if (err)
            *err = "s2pro: KV cache overflow";
        return false;
    }
    slowForward(flat, n_tokens, hidden, logits);
    n_past_ += n_tokens;
    return true;
}
bool S2ProBackbone::step(const int32_t* flat, std::vector<float>& hidden,
                         std::vector<float>& logits, std::string* err) {
    return prefill(flat, 1, hidden, logits, err);
}

bool S2ProBackbone::fast_decode(const std::vector<float>& hidden_in, const int32_t* prefix,
                                int n_prefix, std::vector<float>& logits, std::string* err) {
    int n_tokens = n_prefix + 1;
    int qs = fast_n_head_ * fast_head_dim_, kvs = fast_n_kv_ * fast_head_dim_;
    float scale = 1.0f / std::sqrt((float)fast_head_dim_);
    std::vector<float> x((size_t)n_tokens * fast_dim_, 0.0f);
    // token 0 = projected hidden
    if (!fast_project_in_.empty())
        linear_rows(hidden_in.data(), 1, dim_, fast_project_in_.data(), nullptr, fast_dim_,
                    x.data());
    else
        std::memcpy(x.data(), hidden_in.data(), dim_ * sizeof(float));
    for (int i = 0; i < n_prefix; ++i) {
        int id = prefix[i];
        if (id >= 0 && id < (int)(fast_emb_.d.size() / fast_dim_))
            std::memcpy(x.data() + (size_t)(i + 1) * fast_dim_,
                        fast_emb_.d.data() + (size_t)id * fast_dim_, fast_dim_ * sizeof(float));
    }
    for (const FastLayer& L : fast_layers_) {
        std::vector<float> xn = x;
        for (int t = 0; t < n_tokens; ++t) {
            float sc = rms_norm(xn.data() + (size_t)t * fast_dim_, L.attn_norm.data(), fast_dim_,
                                fast_eps_);
            for (int d = 0; d < fast_dim_; ++d)
                xn[(size_t)t * fast_dim_ + d] *= sc;
        }
        std::vector<float> qkv((size_t)n_tokens * L.wqkv.out);
        gemmM(xn.data(), n_tokens, fast_dim_, L.wqkv, qkv.data());
        std::vector<float> q((size_t)n_tokens * qs), k((size_t)n_tokens * kvs),
            v((size_t)n_tokens * kvs);
        for (int t = 0; t < n_tokens; ++t) {
            const float* b = qkv.data() + (size_t)t * L.wqkv.out;
            std::memcpy(q.data() + (size_t)t * qs, b, qs * sizeof(float));
            std::memcpy(k.data() + (size_t)t * kvs, b + qs, kvs * sizeof(float));
            std::memcpy(v.data() + (size_t)t * kvs, b + qs + kvs, kvs * sizeof(float));
        }
        rope(q, n_tokens, fast_n_head_, fast_head_dim_, fast_rope_base_);
        rope(k, n_tokens, fast_n_kv_, fast_head_dim_, fast_rope_base_);
        int rep = fast_n_head_ / fast_n_kv_;
        std::vector<float> attn((size_t)n_tokens * qs, 0.0f);
        for (int t = 0; t < n_tokens; ++t)
            for (int h = 0; h < fast_n_head_; ++h) {
                int kh = h / rep;
                const float* qh = q.data() + (size_t)t * qs + h * fast_head_dim_;
                std::vector<float> sc(t + 1);
                for (int j = 0; j <= t; ++j) {
                    const float* kj = k.data() + (size_t)j * kvs + kh * fast_head_dim_;
                    float s = 0.0f;
                    for (int d = 0; d < fast_head_dim_; ++d)
                        s += qh[d] * kj[d];
                    sc[j] = s * scale;
                }
                float mx = *std::max_element(sc.begin(), sc.end());
                double sum = 0;
                for (float z : sc) {
                    z = std::exp(z - mx);
                    sum += z;
                }
                float inv = (float)(1.0 / sum);
                float* out = attn.data() + (size_t)t * qs + h * fast_head_dim_;
                for (int j = 0; j <= t; ++j) {
                    float p = std::exp(sc[j] - mx) * inv;
                    const float* vj = v.data() + (size_t)j * kvs + kh * fast_head_dim_;
                    for (int d = 0; d < fast_head_dim_; ++d)
                        out[d] += p * vj[d];
                }
            }
        std::vector<float> ao((size_t)n_tokens * fast_dim_);
        gemmM(attn.data(), n_tokens, qs, L.wo, ao.data());
        for (size_t i = 0; i < x.size(); ++i)
            x[i] += ao[i];
        std::vector<float> hn = x;
        for (int t = 0; t < n_tokens; ++t) {
            float sc = rms_norm(hn.data() + (size_t)t * fast_dim_, L.ffn_norm.data(), fast_dim_,
                                fast_eps_);
            for (int d = 0; d < fast_dim_; ++d)
                hn[(size_t)t * fast_dim_ + d] *= sc;
        }
        int ff = L.w1.out;
        std::vector<float> g((size_t)n_tokens * ff), u((size_t)n_tokens * ff);
        gemmM(hn.data(), n_tokens, fast_dim_, L.w1, g.data());
        gemmM(hn.data(), n_tokens, fast_dim_, L.w3, u.data());
        silu_mul_inplace(g.data(), u.data(), g.size());
        std::vector<float> fo((size_t)n_tokens * fast_dim_);
        gemmM(g.data(), n_tokens, ff, L.w2, fo.data());
        for (size_t i = 0; i < fo.size(); ++i)
            x[i] += fo[i];
    }
    float fn = rms_norm(x.data() + (size_t)(n_tokens - 1) * fast_dim_, fast_norm_.data(), fast_dim_,
                        fast_eps_);
    std::vector<float> last(fast_dim_);
    for (int d = 0; d < fast_dim_; ++d)
        last[d] = x[(size_t)(n_tokens - 1) * fast_dim_ + d] * fn;
    logits.assign(fast_out_.out, 0.0f);
    linear_rows(last.data(), 1, fast_dim_, fast_out_.d.data(), nullptr, fast_out_.out,
                logits.data());
    return true;
}

}  // namespace s2pro
}  // namespace tts
}  // namespace forge
