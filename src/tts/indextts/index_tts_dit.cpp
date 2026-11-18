#include "forge/tts/indextts/index_tts_dit.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>

#include "forge/tts/indextts/index_tts_gpu_gemm.h"
#include "forge/tts/common/nn_utils.h"

namespace forge {
namespace tts {
namespace indextts {

namespace {

constexpr int D = 512;        // DiT hidden
constexpr int H = 8;          // heads
constexpr int HD = 64;        // head dim
constexpr int NL = 13;        // transformer layers
constexpr int FF = 1536;      // feed-forward intermediate
constexpr int MEL = 80;
constexpr int WN_LAYERS = 8;
constexpr int WN_CH = 512;

// timestep embedding: [cos(scale*t*freqs[:128]), sin(...)] -> 256
void timestep_embed(float t, const std::vector<float>& freqs, float* e) {
    constexpr int half = 128;
    for (int i = 0; i < half; ++i) {
        const float a = 1000.0f * t * freqs[i];
        e[i] = std::cos(a);
        e[i + half] = std::sin(a);
    }
}

// RoPE on [T, H, HD] (row-major), angle pos*1/(10000^(2k/HD)).
void rope_rows(float* x, int T, int heads, int hd) {
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < heads; ++h) {
            float* row = x + (static_cast<size_t>(t) * heads + h) * hd;
            for (int k = 0; k < hd / 2; ++k) {
                const float freq = 1.0f / std::pow(10000.0f, static_cast<float>(2 * k) / hd);
                const float ang = static_cast<float>(t) * freq;
                const float c = std::cos(ang), s = std::sin(ang);
                const float a = row[2 * k], b = row[2 * k + 1];
                row[2 * k] = a * c - b * s;
                row[2 * k + 1] = b * c + a * s;
            }
        }
    }
}

// Fold weight_norm(g,v) into a single conv/linear weight, once at load time.
void fold_weight_norm(const std::vector<float>& g, const std::vector<float>& v,
                      std::vector<float>& out) {
    out.resize(v.size());
    const size_t oc = g.size(), per = v.empty() ? 0 : v.size() / oc;
    for (size_t o = 0; o < oc; ++o) {
        double ss = 0.0;
        for (size_t k = 0; k < per; ++k) ss += static_cast<double>(v[o * per + k]) * v[o * per + k];
        const float nm = static_cast<float>(std::sqrt(ss)) + 1e-12f;
        for (size_t k = 0; k < per; ++k) out[o * per + k] = g[o] * v[o * per + k] / nm;
    }
}

// softmax over [rows,dim]
void softmax2(float* x, int rows, int dim) {
    for (int r = 0; r < rows; ++r) {
        float* row = x + static_cast<size_t>(r) * dim;
        float mx = row[0];
        for (int i = 1; i < dim; ++i) mx = std::max(mx, row[i]);
        float sum = 0.0f;
        for (int i = 0; i < dim; ++i) { row[i] = std::exp(row[i] - mx); sum += row[i]; }
        for (int i = 0; i < dim; ++i) row[i] /= sum;
    }
}

}  // namespace

bool IndexTtsDiT::load(GgufModel& gguf, std::string* err, GpuGemm* backend) {
    backend_ = backend;
    w_.clear();
    for (const auto& name : gguf.tensor_names()) {
        if (name.find("s2mel.cfm.estimator.") != 0) continue;
        auto t = gguf.get_tensor(name, DeviceType::CPU);
        if (!t) { if (err) *err = "dit: failed to load " + name; return false; }
        w_[name.substr(20)] = load_weight_f32(t);  // strip "s2mel.cfm.estimator."
    }
    if (find_weight(w_, "transformer.layers.0.attention.wqkv.weight") == nullptr ||
        find_weight(w_, "t_embedder.mlp.0.weight") == nullptr) {
        if (err) *err = "dit: incomplete tensors";
        return false;
    }

    // Fold every weight_norm factor once, then upload all weights to the GPU.
    auto fold = [&](const std::string& p) {
        const auto* g = find_weight(w_, p + "weight_g");
        const auto* v = find_weight(w_, p + "weight_v");
        if (g && v) fold_weight_norm(*g, *v, wn_w_[p + "__folded"]);
    };
    fold("wavenet.cond_layer.conv.conv.");
    fold("final_layer.linear.");
    for (int i = 0; i < WN_LAYERS; ++i) {
        fold("wavenet.in_layers." + std::to_string(i) + ".conv.conv.");
        fold("wavenet.res_skip_layers." + std::to_string(i) + ".conv.conv.");
    }
    // Stage GEMMs through the injected backend (or none => scalar CPU).
    if (backend_) backend_->register_all(w_), backend_->register_all(wn_w_);

    // Fully device-resident forward; stays disabled without a ready backend.
    auto dev = std::make_unique<IndexTtsDiTGpu>();
    if (dev->init(w_, wn_w_, backend_)) gpu_ = std::move(dev);
    return true;
}

bool IndexTtsDiT::forward(const float* x, const float* prompt_x, int T,
                          float t, const float* style, const float* cond,
                          std::vector<float>& out, std::string* err) {
    if (gpu_ && gpu_->supported()) {
        out.resize(static_cast<size_t>(T) * MEL);
        if (gpu_->forward(x, prompt_x, T, t, style, cond, out.data())) return true;
    }
    auto W = [&](const std::string& k) { return find_weight(w_, k); };
    auto WN = [&](const std::string& k) { return find_weight(wn_w_, k); };
    GpuGemm* gemm = backend_;
    auto gemm_linear = [&](const float* x, int rows, int in, const float* w, const float* b,
                           int out, float* y) {
        if (gemm) gemm->linear(x, rows, in, w, b, out, y);
        else linear_rows(x, rows, in, w, b, out, y);
    };

    // 1. timestep embedding t1: freqs -> MLP(256->512->SiLU->512)
    const auto* tf = W("t_embedder.freqs");
    const auto* t0w = W("t_embedder.mlp.0.weight"); const auto* t0b = W("t_embedder.mlp.0.bias");
    const auto* t2w = W("t_embedder.mlp.2.weight"); const auto* t2b = W("t_embedder.mlp.2.bias");
    if (!tf || !t0w || !t2w) { if (err) *err = "dit: missing t_embedder"; return false; }
    std::vector<float> te(256), t1(D);
    timestep_embed(t, *tf, te.data());
    {
        std::vector<float> h(D);
        gemm_linear(te.data(), 1, 256, t0w->data(), t0b->data(), D, h.data());
        silu_inplace(h.data(), h.size());
        gemm_linear(h.data(), 1, D, t2w->data(), t2b->data(), D, t1.data());
    }

    // 2. cond projection 512->512
    const auto* cpw = W("cond_projection.weight"); const auto* cpb = W("cond_projection.bias");
    std::vector<float> condp(static_cast<size_t>(T) * D);
    gemm_linear(cond, T, 512, cpw->data(), cpb->data(), D, condp.data());

    // 3. x_in = cat([x(80), prompt_x(80), cond(512), style(192)]) = 864 -> 512
    const auto* mgw = W("cond_x_merge_linear.weight"); const auto* mgb = W("cond_x_merge_linear.bias");
    std::vector<float> xin(static_cast<size_t>(T) * 864);
    for (int i = 0; i < T; ++i) {
        float* row = &xin[static_cast<size_t>(i) * 864];
        for (int c = 0; c < MEL; ++c) { row[c] = x[static_cast<size_t>(i) * MEL + c];
                                        row[MEL + c] = prompt_x[static_cast<size_t>(i) * MEL + c]; }
        for (int c = 0; c < D; ++c) row[2 * MEL + c] = condp[static_cast<size_t>(i) * D + c];
        for (int c = 0; c < 192; ++c) row[2 * MEL + D + c] = style[c];
    }
    std::vector<float> h(static_cast<size_t>(T) * D);
    gemm_linear(xin.data(), T, 864, mgw->data(), mgb->data(), D, h.data());

    // 4. Transformer: 13 blocks with adaLN(t1), RoPE, uvit skip connections.
    std::vector<std::vector<float>> skips;  // emitted from first half
    std::vector<float> latest_skip;
    for (int li = 0; li < NL; ++li) {
        const std::string P = "transformer.layers." + std::to_string(li) + ".";
        // uvit skip: layers i<6 emit; i>6 receive (i=6 neither)
        if (li > NL / 2 && !skips.empty()) {
            latest_skip = skips.back(); skips.pop_back();
            std::vector<float> cat(static_cast<size_t>(T) * 2 * D);
            for (int i = 0; i < T; ++i) {
                for (int c = 0; c < D; ++c) {
                    cat[static_cast<size_t>(i) * 2 * D + c] = h[static_cast<size_t>(i) * D + c];
                    cat[static_cast<size_t>(i) * 2 * D + D + c] = latest_skip[static_cast<size_t>(i) * D + c];
                }
            }
            const auto* sw = W(P + "skip_in_linear.weight");
            const auto* sb = W(P + "skip_in_linear.bias");
            gemm_linear(cat.data(), T, 2 * D, sw->data(), sb->data(), D, h.data());
        }
        // Adaptive LayerNorm helper: gamma,beta from project_layer(t1) split
        auto adaln = [&](const std::string& prefix, const std::vector<float>& in,
                         std::vector<float>& o) {
            const auto* pw = W(prefix + "project_layer.weight");
            const auto* pb = W(prefix + "project_layer.bias");
            const auto* gw = W(prefix + "norm.weight");
            std::vector<float> proj(2 * D);
            gemm_linear(t1.data(), 1, D, pw->data(), pb->data(), 2 * D, proj.data());
            // RMSNorm
            const float* gamma = gw->data();
            const float* weight = proj.data();
            const float* bias = proj.data() + D;
            for (int i = 0; i < T; ++i) {
                const float* row = &in[static_cast<size_t>(i) * D];
                float ss = 0.0f;
                for (int c = 0; c < D; ++c) ss += row[c] * row[c];
                const float inv = 1.0f / std::sqrt(ss / D + 1e-5f);
                for (int c = 0; c < D; ++c) {
                    const float n = row[c] * inv * gamma[c];
                    o[static_cast<size_t>(i) * D + c] = n * weight[c] + bias[c];
                }
            }
        };
        // Attention
        std::vector<float> an(static_cast<size_t>(T) * D);
        adaln(P + "attention_norm.", h, an);
        const auto* qw = W(P + "attention.wqkv.weight");
        std::vector<float> qkv(static_cast<size_t>(T) * 3 * D);
        gemm_linear(an.data(), T, D, qw->data(), nullptr, 3 * D, qkv.data());
        // q,k,v [T,H,HD] (n_head=n_local_heads=8, split into 3x512)
        std::vector<float> q(static_cast<size_t>(T) * H * HD), k(static_cast<size_t>(T) * H * HD),
            v(static_cast<size_t>(T) * H * HD);
        for (int i = 0; i < T; ++i) {
            for (int j = 0; j < H * HD; ++j) {
                q[static_cast<size_t>(i) * H * HD + j] = qkv[static_cast<size_t>(i) * 3 * D + j];
                k[static_cast<size_t>(i) * H * HD + j] = qkv[static_cast<size_t>(i) * 3 * D + D + j];
                v[static_cast<size_t>(i) * H * HD + j] = qkv[static_cast<size_t>(i) * 3 * D + 2 * D + j];
            }
        }
        rope_rows(q.data(), T, H, HD);
        rope_rows(k.data(), T, H, HD);
        std::vector<float> attn(static_cast<size_t>(T) * D, 0.0f);
        std::vector<float> scores(static_cast<size_t>(T) * T);
        std::vector<float> outh(static_cast<size_t>(H) * T * HD, 0.0f);
        for (int hh = 0; hh < H; ++hh) {
            for (int i = 0; i < T; ++i) {
                for (int j = 0; j < T; ++j) {
                    const float* qi = &q[static_cast<size_t>(i) * H * HD + hh * HD];
                    const float* kj = &k[static_cast<size_t>(j) * H * HD + hh * HD];
                    float s = 0.0f;
                    for (int d = 0; d < HD; ++d) s += qi[d] * kj[d];
                    scores[static_cast<size_t>(i) * T + j] = s / std::sqrt((float)HD);
                }
            }
            softmax2(scores.data(), T, T);
            for (int i = 0; i < T; ++i) {
                float* oi = &outh[static_cast<size_t>(hh * T + i) * HD];
                for (int j = 0; j < T; ++j) {
                    const float p = scores[static_cast<size_t>(i) * T + j];
                    const float* vj = &v[static_cast<size_t>(j) * H * HD + hh * HD];
                    for (int d = 0; d < HD; ++d) oi[d] += p * vj[d];
                }
            }
        }
        for (int i = 0; i < T; ++i)
            for (int hh = 0; hh < H; ++hh)
                for (int d = 0; d < HD; ++d)
                    attn[static_cast<size_t>(i) * D + hh * HD + d] =
                        outh[static_cast<size_t>(hh * T + i) * HD + d];
        const auto* ow = W(P + "attention.wo.weight");
        std::vector<float> ah(static_cast<size_t>(T) * D);
        gemm_linear(attn.data(), T, D, ow->data(), nullptr, D, ah.data());
        for (size_t z = 0; z < ah.size(); ++z) h[z] += ah[z];
        // FFN: adaln -> SiLU(w1)*w3 -> w2
        std::vector<float> fn(static_cast<size_t>(T) * D);
        adaln(P + "ffn_norm.", h, fn);
        std::vector<float> f1(static_cast<size_t>(T) * FF), f3(static_cast<size_t>(T) * FF);
        gemm_linear(fn.data(), T, D, W(P + "feed_forward.w1.weight")->data(), nullptr, FF, f1.data());
        gemm_linear(fn.data(), T, D, W(P + "feed_forward.w3.weight")->data(), nullptr, FF, f3.data());
        for (size_t z = 0; z < f1.size(); ++z) f1[z] = f1[z] / (1.0f + std::exp(-f1[z])) * f3[z];
        std::vector<float> f2(static_cast<size_t>(T) * D);
        gemm_linear(f1.data(), T, FF, W(P + "feed_forward.w2.weight")->data(), nullptr, D, f2.data());
        for (size_t z = 0; z < f2.size(); ++z) h[z] += f2[z];
        if (li < NL / 2) skips.push_back(h);
    }
    // final transformer norm (adaLN)
    {
        const std::string P = "transformer.norm.";
        const auto* pw = W(P + "project_layer.weight"); const auto* pb = W(P + "project_layer.bias");
        const auto* gw = W(P + "norm.weight");
        std::vector<float> proj(2 * D);
        gemm_linear(t1.data(), 1, D, pw->data(), pb->data(), 2 * D, proj.data());
        for (int i = 0; i < T; ++i) {
            float* row = &h[static_cast<size_t>(i) * D];
            float ss = 0.0f;
            for (int c = 0; c < D; ++c) ss += row[c] * row[c];
            const float inv = 1.0f / std::sqrt(ss / D + 1e-5f);
            for (int c = 0; c < D; ++c)
                row[c] = (row[c] * inv * gw->data()[c]) * proj[c] + proj[D + c];
        }
    }
    // skip_linear(cat([h, x])) where x is mel [T,80]
    {
        std::vector<float> cat(static_cast<size_t>(T) * (D + MEL));
        for (int i = 0; i < T; ++i) {
            for (int c = 0; c < D; ++c) cat[static_cast<size_t>(i) * (D + MEL) + c] = h[static_cast<size_t>(i) * D + c];
            for (int c = 0; c < MEL; ++c) cat[static_cast<size_t>(i) * (D + MEL) + D + c] = x[static_cast<size_t>(i) * MEL + c];
        }
        std::vector<float> hs(static_cast<size_t>(T) * D);
        gemm_linear(cat.data(), T, D + MEL, W("skip_linear.weight")->data(),
                    W("skip_linear.bias")->data(), D, hs.data());
        h.swap(hs);
    }
    // conv1: 512->512, then wavenet, res_projection, final_layer(adaLN), conv2
    std::vector<float> cw(static_cast<size_t>(T) * WN_CH);
    gemm_linear(h.data(), T, D, W("conv1.weight")->data(), W("conv1.bias")->data(), WN_CH, cw.data());
    // wavenet input channels-first [512,T]
    std::vector<float> wx(static_cast<size_t>(WN_CH) * T);
    for (int i = 0; i < T; ++i)
        for (int c = 0; c < WN_CH; ++c)
            wx[static_cast<size_t>(c) * T + i] = cw[static_cast<size_t>(i) * WN_CH + c];
    // t_embedder2 for wavenet conditioning
    const auto* t2f = W("t_embedder2.freqs");
    std::vector<float> te2(256), t2emb(WN_CH);
    timestep_embed(t, *t2f, te2.data());
    {
        std::vector<float> hh(WN_CH);
        gemm_linear(te2.data(), 1, 256, W("t_embedder2.mlp.0.weight")->data(),
                    W("t_embedder2.mlp.0.bias")->data(), WN_CH, hh.data());
        silu_inplace(hh.data(), hh.size());
        gemm_linear(hh.data(), 1, WN_CH, W("t_embedder2.mlp.2.weight")->data(),
                    W("t_embedder2.mlp.2.bias")->data(), WN_CH, t2emb.data());
    }
    // cond_layer: WN_CH -> 2*WN_CH*8, weight_norm conv1d k1 (folded at load).
    const auto* cwv_vec = WN("wavenet.cond_layer.conv.conv.__folded");
    if (!cwv_vec) { if (err) *err = "dit: missing wavenet cond"; return false; }
    constexpr int GCOUT = 2 * WN_CH * WN_LAYERS;
    std::vector<float> gcond(static_cast<size_t>(GCOUT) * T);  // [C,T]
    {
        // A K=1 conv is a GEMM; run it through cuBLAS with host transposes.
        std::vector<float> t2c(static_cast<size_t>(T) * WN_CH);  // [T,C]
        for (int i = 0; i < T; ++i)
            for (int c = 0; c < WN_CH; ++c) t2c[static_cast<size_t>(i) * WN_CH + c] = t2emb[c];
        std::vector<float> gc(static_cast<size_t>(T) * GCOUT);
        gemm_linear(t2c.data(), T, WN_CH, cwv_vec->data(),
                   W("wavenet.cond_layer.conv.conv.bias")->data(), GCOUT, gc.data());
        for (int c = 0; c < GCOUT; ++c)
            for (int i = 0; i < T; ++i)
                gcond[static_cast<size_t>(c) * T + i] = gc[static_cast<size_t>(i) * GCOUT + c];
    }
    // wavenet dilated conv layers (kernel=5, dilation=1^i=1)
    std::vector<float> acc(static_cast<size_t>(WN_CH) * T, 0.0f);
    std::vector<float> skip_acc(static_cast<size_t>(WN_CH) * T, 0.0f);
    for (int i = 0; i < WN_LAYERS; ++i) {
        const std::string P = "wavenet.in_layers." + std::to_string(i) + ".conv.conv.";
        const auto* wv_vec = WN(P + "__folded");
        int to = 0;
        std::vector<float> xi(static_cast<size_t>(2 * WN_CH) * T);
        // SConv1d uses reflect padding (left=2,right=2) on [C,T] channels-first.
        std::vector<float> xpad(static_cast<size_t>(WN_CH) * (T + 4));
        for (int c = 0; c < WN_CH; ++c) {
            float* dst = &xpad[static_cast<size_t>(c) * (T + 4)];
            const float* src = &wx[static_cast<size_t>(c) * T];
            std::memcpy(dst + 2, src, T * sizeof(float));
            dst[0] = src[2]; dst[1] = src[1];
            dst[T + 2] = src[T - 2]; dst[T + 3] = src[T - 3];
        }
        conv1d(xpad.data(), WN_CH, T + 4, wv_vec->data(), W(P + "bias")->data(), 2 * WN_CH, 5, 1, 0, 1, 1,
               xi.data(), to);
        // gated: tanh(xi[:CH]+g[:CH]) * sigmoid(xi[CH:]+g[CH:])
        const bool last = (i == WN_LAYERS - 1);
        const std::string RP = "wavenet.res_skip_layers." + std::to_string(i) + ".conv.conv.";
        const auto* rwv_vec = WN(RP + "__folded");
        // gated activation from in_layers (2*H) + condition (2*H) -> H channels
        std::vector<float> acts(static_cast<size_t>(WN_CH) * T);
        for (int k = 0; k < T; ++k) {
            for (int c = 0; c < WN_CH; ++c) {
                const float a = xi[static_cast<size_t>(c) * T + k] + gcond[static_cast<size_t>(i * 2 * WN_CH + c) * T + k];
                const float b = xi[static_cast<size_t>(WN_CH + c) * T + k] + gcond[static_cast<size_t>(i * 2 * WN_CH + WN_CH + c) * T + k];
                acts[static_cast<size_t>(c) * T + k] = std::tanh(a) / (1.0f + std::exp(-b));
            }
        }
        // res_skip input is `acts` (H channels), output H (last) or 2H (res+skip)
        const int rsout = last ? WN_CH : 2 * WN_CH;
        std::vector<float> rs(static_cast<size_t>(rsout) * T);
        {
            std::vector<float> acts_f(static_cast<size_t>(T) * WN_CH);
            for (int c = 0; c < WN_CH; ++c)
                for (int i = 0; i < T; ++i)
                    acts_f[static_cast<size_t>(i) * WN_CH + c] = acts[static_cast<size_t>(c) * T + i];
            std::vector<float> rs_f(static_cast<size_t>(T) * rsout);
            gemm_linear(acts_f.data(), T, WN_CH, rwv_vec->data(), W(RP + "bias")->data(),
                       rsout, rs_f.data());
            for (int c = 0; c < rsout; ++c)
                for (int i = 0; i < T; ++i)
                    rs[static_cast<size_t>(c) * T + i] = rs_f[static_cast<size_t>(i) * rsout + c];
        }
        for (int c = 0; c < WN_CH; ++c) {
            for (int k = 0; k < T; ++k) {
                const size_t idx = static_cast<size_t>(c) * T + k;
                if (last) skip_acc[idx] += rs[idx];
                else {
                    // res updates the layer input x for the next dilated conv
                    wx[idx] += rs[idx];
                    skip_acc[idx] += rs[static_cast<size_t>(WN_CH + c) * T + k];
                }
            }
        }
    }
    // wavenet output is the accumulated skip stream (not res).
    acc.swap(skip_acc);
    // res_projection from transformer -> add
    {
        std::vector<float> rp(static_cast<size_t>(WN_CH) * T);
        gemm_linear(h.data(), T, D, W("res_projection.weight")->data(), W("res_projection.bias")->data(),
                    WN_CH, rp.data());
        for (int i = 0; i < T; ++i)
            for (int c = 0; c < WN_CH; ++c)
                wx[static_cast<size_t>(c) * T + i] = acc[static_cast<size_t>(c) * T + i] + rp[static_cast<size_t>(i) * WN_CH + c];
    }
    // final layer: SiLU(t1) -> Linear(512->2*512) -> shift,scale (chunk order)
    // then norm_final LayerNorm(affine=False, eps=1e-6), modulate.
    {
        std::vector<float> tc(t1);
        silu_inplace(tc.data(), tc.size());
        std::vector<float> mod(2 * WN_CH);
        gemm_linear(tc.data(), 1, D, W("final_layer.adaLN_modulation.1.weight")->data(),
                    W("final_layer.adaLN_modulation.1.bias")->data(), 2 * WN_CH, mod.data());
        const float* shift = mod.data();
        const float* scale = mod.data() + WN_CH;
        // wx is [C,T]; LayerNorm over C at each position, then modulate.
        std::vector<float> outc(static_cast<size_t>(WN_CH) * T);
        for (int k = 0; k < T; ++k) {
            float mean = 0.0f, var = 0.0f;
            for (int c = 0; c < WN_CH; ++c) mean += wx[static_cast<size_t>(c) * T + k];
            mean /= WN_CH;
            for (int c = 0; c < WN_CH; ++c) {
                const float d = wx[static_cast<size_t>(c) * T + k] - mean;
                var += d * d;
            }
            var /= WN_CH;
            const float inv = 1.0f / std::sqrt(var + 1e-6f);
            for (int c = 0; c < WN_CH; ++c)
                outc[static_cast<size_t>(c) * T + k] = (wx[static_cast<size_t>(c) * T + k] - mean) * inv;
        }
        for (int c = 0; c < WN_CH; ++c)
            for (int k = 0; k < T; ++k)
                wx[static_cast<size_t>(c) * T + k] =
                    outc[static_cast<size_t>(c) * T + k] * (1.0f + scale[c]) + shift[c];
    }
    // final linear (weight_norm 512->512, folded at load) then conv2 512->80
    {
        const auto* fwv_vec = WN("final_layer.linear.__folded");
        // wx [C,T] -> linear over C per position -> [T,C]
        std::vector<float> fin(static_cast<size_t>(T) * WN_CH);
        for (int i = 0; i < T; ++i)
            for (int c = 0; c < WN_CH; ++c)
                fin[static_cast<size_t>(i) * WN_CH + c] = wx[static_cast<size_t>(c) * T + i];
        std::vector<float> fo(static_cast<size_t>(T) * WN_CH);
        gemm_linear(fin.data(), T, WN_CH, fwv_vec->data(), W("final_layer.linear.bias")->data(), WN_CH, fo.data());
        // conv2 is a K=1 conv == GEMM on the already frames-first `fo`.
        std::vector<float> convout(static_cast<size_t>(T) * MEL);
        gemm_linear(fo.data(), T, WN_CH, W("conv2.weight")->data(), W("conv2.bias")->data(),
                   MEL, convout.data());
        out = std::move(convout);
    }
    return true;
}

}  // namespace indextts
}  // namespace tts
}  // namespace forge
