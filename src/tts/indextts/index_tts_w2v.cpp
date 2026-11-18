#include "forge/tts/indextts/index_tts_w2v.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "forge/tts/common/nn_utils.h"

namespace forge {
namespace tts {
namespace indextts {

bool IndexTtsW2v::load(GgufModel& gguf, std::string* err) {
    w_.clear();
    for (const auto& name : gguf.tensor_names()) {
        if (name.compare(0, 4, "w2v.") != 0) continue;
        auto t = gguf.get_tensor(name, DeviceType::CPU);
        if (!t) {
            if (err) *err = "w2v: failed to load " + name;
            return false;
        }
        w_[name.substr(4)] = load_weight_f32(t);
    }
    if (w_.size() < 700) {
        if (err) *err = "w2v: incomplete tensors (" + std::to_string(w_.size()) + ")";
        return false;
    }
    stats_mean_ = w_["stats_mean"];
    stats_std_ = w_["stats_std"];
    return true;
}

void IndexTtsW2v::layer_fn(float* x, int T, int li, const int* mask) {
    const std::string P = "encoder.layers." + std::to_string(li) + ".";
    const int D = 1024, FF = 4096, H = 16, HD = 64;
    std::vector<float> buf(static_cast<size_t>(T) * D);

    // 1. FFN1: LN -> dense(1024->4096) -> SiLU -> dense(4096->1024); *0.5 + residual
    {
        const auto* g = find_weight(w_, P + "ffn1_layer_norm.weight");
        const auto* b = find_weight(w_, P + "ffn1_layer_norm.bias");
        layer_norm_rows(x, buf.data(), T, D, g->data(), b->data());
        std::vector<float> h1(static_cast<size_t>(T) * FF);
        const auto* w1 = find_weight(w_, P + "ffn1.intermediate_dense.weight");
        const auto* b1 = find_weight(w_, P + "ffn1.intermediate_dense.bias");
        linear_rows(buf.data(), T, D, w1->data(), b1->data(), FF, h1.data());
        silu_inplace(h1.data(), h1.size());
        std::vector<float> h2(static_cast<size_t>(T) * D);
        const auto* w2 = find_weight(w_, P + "ffn1.output_dense.weight");
        const auto* b2 = find_weight(w_, P + "ffn1.output_dense.bias");
        linear_rows(h1.data(), T, FF, w2->data(), b2->data(), D, h2.data());
        for (size_t i = 0; i < h2.size(); ++i) x[i] = x[i] + 0.5f * h2[i];
    }

    // 2. Self-attention with relative_key positional bias.
    {
        const auto* g = find_weight(w_, P + "self_attn_layer_norm.weight");
        const auto* b = find_weight(w_, P + "self_attn_layer_norm.bias");
        layer_norm_rows(x, buf.data(), T, D, g->data(), b->data());
        // Q/K/V [T, D]
        std::vector<float> q(static_cast<size_t>(T) * D), k(static_cast<size_t>(T) * D),
            v(static_cast<size_t>(T) * D);
        const auto* wq = find_weight(w_, P + "self_attn.linear_q.weight");
        const auto* bq = find_weight(w_, P + "self_attn.linear_q.bias");
        const auto* wk = find_weight(w_, P + "self_attn.linear_k.weight");
        const auto* bk = find_weight(w_, P + "self_attn.linear_k.bias");
        const auto* wv = find_weight(w_, P + "self_attn.linear_v.weight");
        const auto* bv = find_weight(w_, P + "self_attn.linear_v.bias");
        linear_rows(buf.data(), T, D, wq->data(), bq->data(), D, q.data());
        linear_rows(buf.data(), T, D, wk->data(), bk->data(), D, k.data());
        linear_rows(buf.data(), T, D, wv->data(), bv->data(), D, v.data());
        // scores[h,i,j] = dot(q_i, k_j)/sqrt(HD) + einsum(q_i, dist_emb[j-i])/sqrt(HD)
        const auto* de = find_weight(w_, P + "self_attn.distance_embedding.weight");  // [73,64]
        std::vector<float> scores(static_cast<size_t>(H) * T * T);
        for (int h = 0; h < H; ++h) {
            for (int i = 0; i < T; ++i) {
                const float* qi = &q[static_cast<size_t>(i) * D + h * HD];
                float* sh = &scores[static_cast<size_t>(h) * T * T + static_cast<size_t>(i) * T];
                for (int j = 0; j < T; ++j) {
                    const float* kj = &k[static_cast<size_t>(j) * D + h * HD];
                    float s = 0.0f;
                    for (int d = 0; d < HD; ++d) s += qi[d] * kj[d];
                    // relative key bias: distance = clamp(j-i, -64, 8), idx = dist+64
                    int dist = j - i;
                    if (dist < -64) dist = -64;
                    if (dist > 8) dist = 8;
                    const float* re = &(*de)[static_cast<size_t>(dist + 64) * HD];
                    float rs = 0.0f;
                    for (int d = 0; d < HD; ++d) rs += qi[d] * re[d];
                    sh[j] = (s + rs) / std::sqrt(static_cast<float>(HD));
                }
            }
        }
        // HF applies attention_mask as additive bias on key positions.
        if (mask) {
            for (int h = 0; h < H; ++h) {
                for (int i = 0; i < T; ++i) {
                    float* row = &scores[static_cast<size_t>(h) * T * T + static_cast<size_t>(i) * T];
                    for (int j = 0; j < T; ++j)
                        if (mask[j] == 0) row[j] = -1e9f;
                }
            }
        }
        softmax_rows(scores.data(), scores.data(), H * T, T);
        // context [T,D]
        std::vector<float> ctx(static_cast<size_t>(T) * D, 0.0f);
        for (int h = 0; h < H; ++h) {
            const float* sh = &scores[static_cast<size_t>(h) * T * T];
            for (int i = 0; i < T; ++i) {
                float* ci = &ctx[static_cast<size_t>(i) * D + h * HD];
                for (int j = 0; j < T; ++j) {
                    const float p = sh[static_cast<size_t>(i) * T + j];
                    const float* vj = &v[static_cast<size_t>(j) * D + h * HD];
                    for (int d = 0; d < HD; ++d) ci[d] += p * vj[d];
                }
            }
        }
        std::vector<float> attn_out(static_cast<size_t>(T) * D);
        const auto* wo = find_weight(w_, P + "self_attn.linear_out.weight");
        const auto* bo = find_weight(w_, P + "self_attn.linear_out.bias");
        linear_rows(ctx.data(), T, D, wo->data(), bo->data(), D, attn_out.data());
        for (size_t i = 0; i < attn_out.size(); ++i) x[i] += attn_out[i];
    }

    // 3. Conv module
    {
        const auto* g = find_weight(w_, P + "conv_module.layer_norm.weight");
        const auto* b = find_weight(w_, P + "conv_module.layer_norm.bias");
        layer_norm_rows(x, buf.data(), T, D, g->data(), b->data());
        // pointwise1: 1024 -> 2048, GLU -> 1024
        std::vector<float> p1(static_cast<size_t>(T) * 2 * D);
        {
            std::vector<float> xt(static_cast<size_t>(D) * T);
            for (int t = 0; t < T; ++t)
                for (int c = 0; c < D; ++c)
                    xt[static_cast<size_t>(c) * T + t] = buf[static_cast<size_t>(t) * D + c];
            const auto* wp = find_weight(w_, P + "conv_module.pointwise_conv1.weight");  // [2048,1024,1]
            const auto* bp = find_weight(w_, P + "conv_module.pointwise_conv1.bias");
            std::vector<float> yt(static_cast<size_t>(2 * D) * T);
            int to;
            conv1d(xt.data(), D, T, wp->data(), bp ? bp->data() : nullptr, 2 * D, 1, 1, 0, 1, 1,
                   yt.data(), to);
            glu_1d(yt.data(), D, T, p1.data());
        }
        // left-pad (k-1=30) then depthwise conv k31 groups=1024 (causal)
        std::vector<float> pad(static_cast<size_t>(D) * (T + 30), 0.0f);
        // Per-channel left pad: each channel's time row gets 30 leading zeros.
        for (int c = 0; c < D; ++c)
            std::memcpy(pad.data() + static_cast<size_t>(c) * (T + 30) + 30,
                        &p1[static_cast<size_t>(c) * T], T * sizeof(float));
        std::vector<float> dw(static_cast<size_t>(D) * T);
        {
            const auto* wd = find_weight(w_, P + "conv_module.depthwise_conv.weight");  // [1024,1,31]
            const auto* bd = find_weight(w_, P + "conv_module.depthwise_conv.bias");
            int to;
            conv1d(pad.data(), D, T + 30, wd->data(), bd ? bd->data() : nullptr, D, 31, 1, 0, 1,
                   D, dw.data(), to);  // output length T
        }
        // depthwise LN: expects [T,D]
        std::vector<float> dwt(static_cast<size_t>(T) * D);
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < D; ++c)
                dwt[static_cast<size_t>(t) * D + c] = dw[static_cast<size_t>(c) * T + t];
        {
            const auto* gn = find_weight(w_, P + "conv_module.depthwise_layer_norm.weight");
            const auto* bn = find_weight(w_, P + "conv_module.depthwise_layer_norm.bias");
            layer_norm_rows(dwt.data(), dwt.data(), T, D, gn->data(), bn->data());
        }
        silu_inplace(dwt.data(), dwt.size());
        // pointwise2: 1024 -> 1024
        std::vector<float> p2t(static_cast<size_t>(D) * T);
        {
            std::vector<float> dwc(static_cast<size_t>(D) * T);
            for (int t = 0; t < T; ++t)
                for (int c = 0; c < D; ++c)
                    dwc[static_cast<size_t>(c) * T + t] = dwt[static_cast<size_t>(t) * D + c];
            const auto* wp = find_weight(w_, P + "conv_module.pointwise_conv2.weight");
            const auto* bp = find_weight(w_, P + "conv_module.pointwise_conv2.bias");
            int to;
            conv1d(dwc.data(), D, T, wp->data(), bp ? bp->data() : nullptr, D, 1, 1, 0, 1, 1,
                   p2t.data(), to);
        }
        // conv1d returns [D,T]; transpose to [T,D] for residual add.
        std::vector<float> p2td(static_cast<size_t>(T) * D);
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < D; ++c)
                p2td[static_cast<size_t>(t) * D + c] = p2t[static_cast<size_t>(c) * T + t];
        for (size_t i = 0; i < p2td.size(); ++i) x[i] += p2td[i];
    }

    // 4. FFN2: LN -> dense -> SiLU -> dense; *0.5 + residual
    {
        const auto* g = find_weight(w_, P + "ffn2_layer_norm.weight");
        const auto* b = find_weight(w_, P + "ffn2_layer_norm.bias");
        layer_norm_rows(x, buf.data(), T, D, g->data(), b->data());
        std::vector<float> h1(static_cast<size_t>(T) * FF);
        const auto* w1 = find_weight(w_, P + "ffn2.intermediate_dense.weight");
        const auto* b1 = find_weight(w_, P + "ffn2.intermediate_dense.bias");
        linear_rows(buf.data(), T, D, w1->data(), b1->data(), FF, h1.data());
        silu_inplace(h1.data(), h1.size());
        std::vector<float> h2(static_cast<size_t>(T) * D);
        const auto* w2 = find_weight(w_, P + "ffn2.output_dense.weight");
        const auto* b2 = find_weight(w_, P + "ffn2.output_dense.bias");
        linear_rows(h1.data(), T, FF, w2->data(), b2->data(), D, h2.data());
        for (size_t i = 0; i < h2.size(); ++i) x[i] = x[i] + 0.5f * h2[i];
    }
    // final layer norm
    {
        const auto* g = find_weight(w_, P + "final_layer_norm.weight");
        const auto* b = find_weight(w_, P + "final_layer_norm.bias");
        layer_norm_rows(x, x, T, D, g->data(), b->data());
    }
}

bool IndexTtsW2v::encode(const float* features, const int* mask, int frames,
                         std::vector<float>& out, std::string* err) {
    (void)err;
    const int D = 1024;
    // feature_projection: LayerNorm -> Linear(160->1024)
    std::vector<float> x(static_cast<size_t>(frames) * D);
    {
        const auto* g = find_weight(w_, "feature_projection.layer_norm.weight");
        const auto* b = find_weight(w_, "feature_projection.layer_norm.bias");
        std::vector<float> ln(static_cast<size_t>(frames) * 160);
        layer_norm_rows(features, ln.data(), frames, 160, g->data(), b->data());
        const auto* wp = find_weight(w_, "feature_projection.projection.weight");
        const auto* bp = find_weight(w_, "feature_projection.projection.bias");
        linear_rows(ln.data(), frames, 160, wp->data(), bp->data(), D, x.data());
    }
    // 24 Conformer layers; HF hidden_states[0] = projection out, [k] = after
    // layer k-1, so hidden_states[17] is the output of layer index 16.
    std::vector<float> hidden17;
    for (int li = 0; li < 24; ++li) {
        layer_fn(x.data(), frames, li, mask);
        if (li == 16) hidden17 = x;
    }
    // Normalize with stats: (h - mean) / std.
    out.assign(hidden17.size(), 0.0f);
    for (size_t i = 0; i < hidden17.size(); ++i) {
        const int c = static_cast<int>(i % D);
        out[i] = (hidden17[i] - stats_mean_[c]) / stats_std_[c];
    }
    return true;
}

bool IndexTtsW2v::debug_layer(const float* features, int frames, int layer,
                              std::vector<float>& out) {
    const int D = 1024;
    std::vector<float> x(static_cast<size_t>(frames) * D);
    {
        const auto* g = find_weight(w_, "feature_projection.layer_norm.weight");
        const auto* b = find_weight(w_, "feature_projection.layer_norm.bias");
        std::vector<float> ln(static_cast<size_t>(frames) * 160);
        layer_norm_rows(features, ln.data(), frames, 160, g->data(), b->data());
        const auto* wp = find_weight(w_, "feature_projection.projection.weight");
        const auto* bp = find_weight(w_, "feature_projection.projection.bias");
        linear_rows(ln.data(), frames, 160, wp->data(), bp->data(), D, x.data());
    }
    if (layer > 0) {
        for (int li = 0; li < layer; ++li) layer_fn(x.data(), frames, li, nullptr);
    }
    out = x;
    return true;
}

}  // namespace indextts
}  // namespace tts
}  // namespace forge
