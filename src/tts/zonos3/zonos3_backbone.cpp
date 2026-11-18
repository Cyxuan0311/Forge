#include "forge/tts/zonos3/zonos3_backbone.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>

#include "forge/tts/index_tts_nn.h"  // load_weight_f32, linear_rows, softmax_rows

namespace forge {
namespace tts {
namespace zonos3 {

using indextts::load_weight_f32;

namespace {

void rmsnorm(const float* x, float* out, const float* gamma, int n, float eps,
              bool weightless = false) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += (double)x[i] * x[i];
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / n) + eps);
    for (int i = 0; i < n; ++i)
        out[i] = x[i] * inv * (weightless ? 1.0f : gamma[i]);
}

// y = x @ W^T, W is [out,in] row-major.
void mat(const float* x, int in, const float* W, int out, float* y) {
    indextts::linear_rows(x, 1, in, W, nullptr, out, y);
}
void matbias(const float* x, int in, const float* W, const float* b, int out, float* y) {
    indextts::linear_rows(x, 1, in, W, b, out, y);
}

inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float softplus(float x) { return x > 20.f ? x : std::log1p(std::exp(x)); }

}  // namespace

bool Zonos3Backbone::load(GgufModel& gguf, std::string* err) {
    cfg_ = Zonos3Config::from(gguf);
    w_.clear();
    for (const auto& name : gguf.tensor_names()) {
        auto t = gguf.get_tensor(name);
        if (!t) continue;
        auto v = load_weight_f32(t);
        if (!v.empty()) w_[name] = std::move(v);
    }
    if (w_.find("token_embd.weight") == w_.end() ||
        w_.find("output_norm.weight") == w_.end()) {
        if (err) *err = "zonos3: incomplete backbone tensors";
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
    (void)dim; (void)head_v;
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
            float ss = 0.0f;
            for (int i = 0; i < D; ++i) ss += src[i] * src[i];
            const float inv = 1.0f / std::sqrt(ss / D + eps);
            float dot = 0.0f;
            for (int i = 0; i < D; ++i) dot += src[i] * inv * query[i];
            probs[s] = dot;
        }
        indextts::softmax_rows(probs.data(), probs.data(), 1, bank_nsrc);
        std::fill(out.begin(), out.end(), 0.0f);
        for (int s = 0; s < bank_nsrc; ++s)
            for (int i = 0; i < D; ++i) out[i] += probs[s] * bank_[static_cast<size_t>(s) * D + i];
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
                mat(n.data(), D, W(P + "attn_qkv.weight"), 3 * d_inner, qkv.data());
                std::vector<float> z(static_cast<size_t>(d_inner));
                mat(n.data(), D, W(P + "attn_gate.weight"), d_inner, z.data());
                std::vector<float> beta(static_cast<size_t>(n_vh));
                mat(n.data(), D, W(P + "ssm_beta.weight"), n_vh, beta.data());
                std::vector<float> alpha(static_cast<size_t>(n_vh));
                mat(n.data(), D, W(P + "ssm_alpha.weight"), n_vh, alpha.data());

                // depthwise causal conv over the fused q(2*n_kh*head_k)+v(d_inner) input
                const float* cw = W(P + "ssm_conv1d.weight");  // [conv_ch, d_conv]
                std::vector<float>& cst = conv_state_[il];
                // state rows 0..d_conv-1 hold the last d_conv inputs in
                // chronological order (oldest first); row d_conv-1 is current.
                std::memmove(cst.data(), cst.data() + conv_ch,
                             (d_conv - 1) * conv_ch * sizeof(float));
                std::memcpy(cst.data() + (d_conv - 1) * conv_ch, qkv.data(), conv_ch * sizeof(float));
                std::vector<float> conv(static_cast<size_t>(conv_ch));
                // weight layout [conv_ch, d_conv]: w[c*d_conv + k]
                for (int c = 0; c < conv_ch; ++c) {
                    float s = 0.0f;
                    for (int k = 0; k < d_conv; ++k)
                        s += cw[c * d_conv + k] * cst[static_cast<size_t>(k) * conv_ch + c];
                    conv[c] = s / (1.0f + std::exp(-s));  // SiLU
                }
                // reference build_gdn_l2_norm: each q/k head is normalized by
                // x / sqrt(sum(x^2) + 1e-6) (the eps/n + 1/sqrt(n) combine).
                for (int h = 0; h < n_kh; ++h) {
                    for (int base : {h * head_k, (n_kh + h) * head_k}) {
                        double ss = 0.0;
                        for (int d = 0; d < head_k; ++d) ss += (double)conv[base + d] * conv[base + d];
                        float inv = 1.0f / std::sqrt((float)ss + 1e-6f);
                        for (int d = 0; d < head_k; ++d) conv[base + d] *= inv;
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
                        for (int d = 0; d < head_v; ++d) sh[j * head_v + d] *= g;
                    // delta: delta_v = (v - S@k) * beta
                    std::vector<float> sk(static_cast<size_t>(head_v), 0.0f);
                    for (int j = 0; j < head_v; ++j)
                        for (int d = 0; d < head_k && d < head_v; ++d) sk[j] += sh[j * head_v + d] * kh(hk, d);
                    std::vector<float> dv(static_cast<size_t>(head_v));
                    for (int j = 0; j < head_v; ++j) dv[j] = (vh(hv, j) - sk[j]) * b;
                    // S += k (x) dv
                    for (int j = 0; j < head_v; ++j)
                        for (int d = 0; d < head_k && d < head_v; ++d) sh[j * head_v + d] += kh(hk, d) * dv[j];
                    // out = S @ q, scale 1/sqrt(head_k)
                    float scale = 1.0f / std::sqrt(static_cast<float>(head_k));
                    for (int j = 0; j < head_v; ++j) {
                        float s = 0.0f;
                        for (int d = 0; d < head_k && d < head_v; ++d) s += sh[j * head_v + d] * qh(hk, d);
                        o[hv * head_v + j] = s * scale;
                    }
                }
                // gated norm: rms_norm(o, ssm_norm, head_v) * silu(z), per head
                const float* nw = W(P + "ssm_norm.weight");
                std::vector<float> gated(static_cast<size_t>(d_inner));
                for (int hv = 0; hv < n_vh; ++hv) {
                    const float* oh = &o[static_cast<size_t>(hv) * head_v];
                    float ss = 0.0f;
                    for (int d = 0; d < head_v; ++d) ss += oh[d] * oh[d];
                    const float inv = 1.0f / std::sqrt(ss / head_v + 1e-6f);
                    for (int d = 0; d < head_v; ++d) {
                        float zv = z[hv * head_v + d];
                        gated[hv * head_v + d] = oh[d] * inv * nw[d] * (zv * sigmoid(zv));  // SiLU(z)
                    }
                }
                mat(gated.data(), d_inner, W(P + "ssm_out.weight"), D, cur.data());
            } else {
                // --- global attention ---
                std::vector<float> Q(static_cast<size_t>(n_attn_heads * dh_k)),
                    K(static_cast<size_t>(n_kv * dh_k)), V(static_cast<size_t>(n_kv * dh_v));
                mat(n.data(), D, W(P + "attn_q.weight"), n_attn_heads * dh_k, Q.data());
                mat(n.data(), D, W(P + "attn_k.weight"), n_kv * dh_k, K.data());
                mat(n.data(), D, W(P + "attn_v.weight"), n_kv * dh_v, V.data());
                std::vector<float> gate(static_cast<size_t>(n_attn_heads));
                mat(n.data(), D, W(P + "attn_gate.weight"), n_attn_heads, gate.data());
                // QK norm (no weight, fixed eps), per-head scale from attn_q_norm
                const float* qn = W(P + "attn_q_norm.weight");  // [n_head, dh_k]
                for (int h = 0; h < n_attn_heads; ++h) {
                    float* q = &Q[static_cast<size_t>(h) * dh_k];
                    float ss = 0.0f;
                    for (int d = 0; d < dh_k; ++d) ss += q[d] * q[d];
                    float inv = 1.0f / std::sqrt(ss / dh_k + 1e-6f);
                    for (int d = 0; d < dh_k; ++d) q[d] *= inv * qn[h * dh_k + d];
                }
                for (int h = 0; h < n_kv; ++h) {
                    float* k = &K[static_cast<size_t>(h) * dh_k];
                    float ss = 0.0f;
                    for (int d = 0; d < dh_k; ++d) ss += k[d] * k[d];
                    float inv = 1.0f / std::sqrt(ss / dh_k + 1e-6f);
                    for (int d = 0; d < dh_k; ++d) k[d] *= inv;
                }
                // RoPE on Q,K (freq_base)
                auto rope = [&](float* x, int d) {
                    for (int i = 0; i < d; i += 2) {
                        float freq = 1.0f / std::pow(cfg_.rope_freq_base, static_cast<float>(i) / d);
                        float ang = cache_len_ * freq, c = std::cos(ang), s = std::sin(ang);
                        float a = x[i], b = x[i + 1];
                        x[i] = a * c - b * s; x[i + 1] = b * c + a * s;
                    }
                };
                for (int h = 0; h < n_attn_heads; ++h) rope(&Q[static_cast<size_t>(h) * dh_k], dh_k);
                for (int h = 0; h < n_kv; ++h) rope(&K[static_cast<size_t>(h) * dh_k], dh_k);
                // append K,V to cache at position cache_len_
                const int kv_dim = n_kv * dh_k;
                float* kv = kv_cache_[il].data();
                std::memcpy(&kv[static_cast<size_t>(cache_len_) * kv_dim], K.data(), kv_dim * sizeof(float));
                std::memcpy(&kv[static_cast<size_t>(cfg_.context_length + cache_len_) * kv_dim], V.data(), kv_dim * sizeof(float));
                // attention over all cached positions
                std::vector<float> attn(static_cast<size_t>(n_attn_heads * dh_v), 0.0f);
                float scale = 1.0f / std::sqrt(static_cast<float>(dh_k));
                for (int h = 0; h < n_attn_heads; ++h) {
                    int hk = h / (n_attn_heads / n_kv);  // grouped-query: GQA head -> kv head
                    std::vector<float> sc(static_cast<size_t>(cache_len_ + 1));
                    for (int t = 0; t <= cache_len_; ++t) {
                        const float* kt = &kv[static_cast<size_t>(t) * kv_dim + hk * dh_k];
                        const float* qt = &Q[static_cast<size_t>(h) * dh_k];
                        float dot = 0.0f;
                        for (int d = 0; d < dh_k; ++d) dot += qt[d] * kt[d];
                        sc[t] = dot * scale;
                    }
                    indextts::softmax_rows(sc.data(), sc.data(), 1, cache_len_ + 1);
                    for (int t = 0; t <= cache_len_; ++t) {
                        const float* vt = &kv[static_cast<size_t>(cfg_.context_length + t) * kv_dim + hk * dh_v];
                        for (int d = 0; d < dh_v; ++d)
                            attn[h * dh_v + d] += sc[t] * vt[d];
                    }
                }
                // output gate (sigmoid per head) then wo
                for (int h = 0; h < n_attn_heads; ++h)
                    for (int d = 0; d < dh_v; ++d)
                        attn[h * dh_v + d] *= sigmoid(gate[h]);
                mat(attn.data(), n_attn_heads * dh_v, W(P + "attn_output.weight"), D, cur.data());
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
                mat(n.data(), D, W(P + "ffn_up.weight"), FF, up.data());
                mat(n.data(), D, W(P + "ffn_gate.weight"), FF, gt.data());
                for (int i = 0; i < FF; ++i) up[i] = gt[i] * sigmoid(gt[i]) * up[i]; // SiLU(gate) * up
                mat(up.data(), FF, W(P + "ffn_down.weight"), D, ffn.data());
            } else {
                // latent MoE: router on full width, experts on latent
                const int E = cfg_.expert_count, topk = cfg_.expert_used_count;
                const int L = cfg_.moe_latent_size, FF = cfg_.expert_ff_length;
                std::vector<float> lg(static_cast<size_t>(E));
                {
                    std::vector<float> nr(static_cast<size_t>(D));
                    rmsnorm(n.data(), nr.data(), nullptr, D, eps, true);
                    mat(nr.data(), D, W(P + "ffn_gate_inp.weight"), E, lg.data());
                }
                // SOFTMAX_WEIGHT gating: top-k selection uses logits + exp_probs_b
                // bias, but the softmax weights use the UNBIASED logits.
                std::vector<float> sel(lg);
                { const float* b = W(P + "exp_probs_b.bias");
                  for (int e = 0; e < E; ++e) sel[e] = lg[e] + b[e]; }
                std::vector<int> idx(E);
                for (int e = 0; e < E; ++e) idx[e] = e;
                std::partial_sort(idx.begin(), idx.begin() + topk, idx.end(),
                    [&](int a, int b) { return sel[a] > sel[b]; });
                std::vector<float> wtop(static_cast<size_t>(topk));
                float sm = 0.0f;
                for (int k = 0; k < topk; ++k) { wtop[k] = std::exp(lg[idx[k]]); sm += wtop[k]; }
                for (int k = 0; k < topk; ++k) wtop[k] /= sm;
                std::vector<float> latent(static_cast<size_t>(L));
                mat(n.data(), D, W(P + "ffn_latent_down.weight"), L, latent.data());
                std::vector<float> acc(static_cast<size_t>(L), 0.0f);
                const float* gw = W(P + "ffn_gate_exps.weight");  // [E,FF,L]
                const float* uw = W(P + "ffn_up_exps.weight");
                const float* dw = W(P + "ffn_down_exps.weight"); // [E,L,FF]
                for (int k = 0; k < topk; ++k) {
                    int e = idx[k];
                    std::vector<float> up(static_cast<size_t>(FF)), gt(static_cast<size_t>(FF));
                    const float* gwe = &gw[static_cast<size_t>(e) * FF * L];
                    const float* uwe = &uw[static_cast<size_t>(e) * FF * L];
                    for (int o = 0; o < FF; ++o) {
                        float sg = 0.0f, su = 0.0f;
                        for (int l = 0; l < L; ++l) { sg += gwe[o * L + l] * latent[l]; su += uwe[o * L + l] * latent[l]; }
                        up[o] = sg * sigmoid(sg) * su;  // SiLU(gate) * up
                    }
                    // down
                    const float* dwe = &dw[static_cast<size_t>(e) * L * FF];
                    for (int l = 0; l < L; ++l) {
                        float s = 0.0f;
                        for (int o = 0; o < FF; ++o) s += dwe[l * FF + o] * up[o];
                        acc[l] += wtop[k] * s;
                    }
                }
                mat(acc.data(), L, W(P + "ffn_latent_up.weight"), D, ffn.data());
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
