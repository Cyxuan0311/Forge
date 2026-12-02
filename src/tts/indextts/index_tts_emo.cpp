#include "forge/tts/indextts/index_tts_emo.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#include "forge/operator_activation.h"
#include "forge/operator_elementwise.h"
#include "forge/operator_norm.h"
#include "forge/tts/common/nn_utils.h"
#include "forge/tts/common/tensor_view.h"

namespace forge {
namespace tts {
namespace indextts {

namespace {

constexpr int kD = IndexTtsEmo::kModelDim;

// LayerNorm over the last dim of a [rows,dim] buffer, normalizing in place via
// `tmp`. (Small helper so we can reuse one scratch buffer per block.)
void ln_rows(const float* x, float* y, int rows, int dim, const float* g,
             const float* b) {
    auto normalized = ops::layer_norm(as_f32(x, {rows, dim}),
                                      g ? as_f32(g, {dim}) : nullptr,
                                      b ? as_f32(b, {dim}) : nullptr, 1e-5f);
    std::memcpy(y, normalized->data(), static_cast<size_t>(rows) * dim * sizeof(float));
}

// RelPositionMultiHeadedAttention, no rel_shift (the reference comments it out
// because it is identity for full-utterance encoder inference).
void rel_pos_attention(const float* x, int T, const float* pos,
                       const std::unordered_map<std::string, std::vector<float>>& w,
                       const std::string& p, float* out) {
    constexpr int H = IndexTtsEmo::kHeads;
    constexpr int DK = IndexTtsEmo::kHeadDim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(DK));

    std::vector<float> q(static_cast<size_t>(T) * kD);
    std::vector<float> k(static_cast<size_t>(T) * kD);
    std::vector<float> vv(static_cast<size_t>(T) * kD);
    std::vector<float> pproj(static_cast<size_t>(T) * kD);
    linear_rows(x, T, kD, w.at(p + "linear_q.weight").data(),
                w.at(p + "linear_q.bias").data(), kD, q.data());
    linear_rows(x, T, kD, w.at(p + "linear_k.weight").data(),
                w.at(p + "linear_k.bias").data(), kD, k.data());
    linear_rows(x, T, kD, w.at(p + "linear_v.weight").data(),
                w.at(p + "linear_v.bias").data(), kD, vv.data());
    linear_rows(pos, T, kD, w.at(p + "linear_pos.weight").data(), nullptr, kD,
                pproj.data());
    const float* bias_u = w.at(p + "pos_bias_u").data();  // [H,DK]
    const float* bias_v = w.at(p + "pos_bias_v").data();

    std::vector<float> attn(static_cast<size_t>(T));
    std::vector<float> ctx(static_cast<size_t>(T) * kD, 0.0f);
    for (int h = 0; h < H; ++h) {
        const int off = h * DK;
        const float* bu = bias_u + off;
        const float* bv = bias_v + off;
        for (int t = 0; t < T; ++t) {
            const float* qt = q.data() + static_cast<size_t>(t) * kD + off;
            float max_s = -std::numeric_limits<float>::infinity();
            for (int j = 0; j < T; ++j) {
                const float* kj = k.data() + static_cast<size_t>(j) * kD + off;
                const float* pj = pproj.data() + static_cast<size_t>(j) * kD + off;
                float ac = 0.0f, bd = 0.0f;
                for (int d = 0; d < DK; ++d) {
                    ac += (qt[d] + bu[d]) * kj[d];
                    bd += (qt[d] + bv[d]) * pj[d];
                }
                const float s = (ac + bd) * scale;
                attn[static_cast<size_t>(j)] = s;
                max_s = std::max(max_s, s);
            }
            (void)max_s;
            auto probs = ops::softmax(as_f32(attn.data(), {1, T}), 1.0f);
            std::memcpy(attn.data(), probs->data(), static_cast<size_t>(T) * sizeof(float));
            float* ct = ctx.data() + static_cast<size_t>(t) * kD + off;
            for (int j = 0; j < T; ++j) {
                const float a = attn[static_cast<size_t>(j)];
                const float* vj = vv.data() + static_cast<size_t>(j) * kD + off;
                for (int d = 0; d < DK; ++d) ct[d] += a * vj[d];
            }
        }
    }
    linear_rows(ctx.data(), T, kD, w.at(p + "linear_out.weight").data(),
                w.at(p + "linear_out.bias").data(), kD, out);
}

// Conformer ConvolutionModule: LN -> pointwise(2C) -> GLU -> depthwise -> LN ->
// SiLU -> pointwise -> back to frames-first.
void conv_module(const float* x, int T,
                 const std::unordered_map<std::string, std::vector<float>>& w,
                 const std::string& p, float* out) {
    constexpr int C = IndexTtsEmo::kModelDim;
    constexpr int K = IndexTtsEmo::kConvKernel;

    // [T,C] -> [C,T]. The caller has already applied the encoder layer's
    // norm_conv; the module's own `norm` is used only after the depthwise conv.
    std::vector<float> cf(static_cast<size_t>(C) * T);
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < C; ++c)
            cf[static_cast<size_t>(c) * T + t] = x[static_cast<size_t>(t) * C + c];

    std::vector<float> pw1(static_cast<size_t>(2 * C) * T);
    int t_out = 0;
    conv1d(cf.data(), C, T, w.at(p + "pointwise_conv1.weight").data(),
           w.at(p + "pointwise_conv1.bias").data(), 2 * C, 1, 1, 0, 1, 1,
           pw1.data(), t_out);

    std::vector<float> glu(static_cast<size_t>(C) * T);
    glu_1d(pw1.data(), C, T, glu.data());

    std::vector<float> dw(static_cast<size_t>(C) * T);
    conv1d(glu.data(), C, T, w.at(p + "depthwise_conv.weight").data(),
           w.at(p + "depthwise_conv.bias").data(), C, K, 1, (K - 1) / 2, 1, C,
           dw.data(), t_out);

    // [C,T] -> [T,C], LN + SiLU
    std::vector<float> fc(static_cast<size_t>(T) * C);
    for (int c = 0; c < C; ++c)
        for (int t = 0; t < T; ++t)
            fc[static_cast<size_t>(t) * C + c] = dw[static_cast<size_t>(c) * T + t];
    std::vector<float> fc2(static_cast<size_t>(T) * C);
    ln_rows(fc.data(), fc2.data(), T, C, w.at(p + "norm.weight").data(),
            w.at(p + "norm.bias").data());
    silu_inplace(fc2.data(), fc2.size());

    // [T,C] -> [C,T] -> pointwise_conv2 -> [T,C]
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < C; ++c)
            cf[static_cast<size_t>(c) * T + t] = fc2[static_cast<size_t>(t) * C + c];
    std::vector<float> pw2(static_cast<size_t>(C) * T);
    conv1d(cf.data(), C, T, w.at(p + "pointwise_conv2.weight").data(),
           w.at(p + "pointwise_conv2.bias").data(), C, 1, 1, 0, 1, 1,
           pw2.data(), t_out);
    for (int c = 0; c < C; ++c)
        for (int t = 0; t < T; ++t)
            out[static_cast<size_t>(t) * C + c] = pw2[static_cast<size_t>(c) * T + t];
}

// Partial-sum matmul for the big subsampling projection (K=261632). A plain
// sequential dot accumulates ~1e-5 relative error over that many terms,
// therefore mirror MKL's multi-accumulator reduction with 8 lanes and a
// balanced final tree.
void linear_rows_wide(const float* x, int rows, int in, const float* w,
                      const float* b, int out, float* y) {
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<size_t>(r) * in;
        float* yr = y + static_cast<size_t>(r) * out;
        for (int o = 0; o < out; ++o) {
            const float* wr = w + static_cast<size_t>(o) * in;
            float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            float a4 = 0, a5 = 0, a6 = 0, a7 = 0;
            int i = 0;
            for (; i + 8 <= in; i += 8) {
                a0 += xr[i] * wr[i];
                a1 += xr[i + 1] * wr[i + 1];
                a2 += xr[i + 2] * wr[i + 2];
                a3 += xr[i + 3] * wr[i + 3];
                a4 += xr[i + 4] * wr[i + 4];
                a5 += xr[i + 5] * wr[i + 5];
                a6 += xr[i + 6] * wr[i + 6];
                a7 += xr[i + 7] * wr[i + 7];
            }
            for (; i < in; ++i) a0 += xr[i] * wr[i];
            const float s = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
            yr[o] = s + (b ? b[o] : 0.0f);
        }
    }
}

// GEGLU feed-forward used by PerceiverResampler.FeedForward.
void perceiver_ff(const float* x,
                  const std::unordered_map<std::string, std::vector<float>>& w,
                  const std::string& p, float* out) {
    constexpr int C = IndexTtsEmo::kPerceiverDim;
    constexpr int F = IndexTtsEmo::kPerceiverFF;
    std::vector<float> h(static_cast<size_t>(2 * F));
    linear_rows(x, 1, C, w.at(p + ".0.weight").data(),
                w.at(p + ".0.bias").data(), 2 * F, h.data());
    std::vector<float> gated(static_cast<size_t>(F));
    for (int i = 0; i < F; ++i) gated[static_cast<size_t>(i)] = h[static_cast<size_t>(i)];
    std::vector<float> gate(h.begin() + F, h.end());
    auto activated = ops::gelu(as_f32(gate.data(), {F}));
    auto product = ops::multiply(as_f32(gated.data(), {F}), activated);
    std::memcpy(gated.data(), product->data(), static_cast<size_t>(F) * sizeof(float));
    linear_rows(gated.data(), 1, F, w.at(p + ".2.weight").data(),
                w.at(p + ".2.bias").data(), C, out);
}

}  // namespace

bool IndexTtsEmo::load(GgufModel& gguf, std::string* err) {
    w_.clear();
    static const char* kPrefixes[] = {
        "gpt.emo_conditioning_encoder.",
        "gpt.emo_perceiver_encoder.",
        "gpt.emovec_layer.",
        "gpt.emo_layer.",
    };
    for (const auto& name : gguf.tensor_names()) {
        bool match = false;
        for (const char* p : kPrefixes) {
            const std::string prefix(p);
            if (name.size() > prefix.size() &&
                name.compare(0, prefix.size(), prefix) == 0) {
                match = true;
                break;
            }
        }
        if (!match) continue;
        auto t = gguf.get_tensor(name);
        if (!t) continue;
        w_[name.substr(4)] = load_weight_f32(t);  // strip "gpt."
    }

    auto need = [&](const std::string& name, size_t n) {
        auto it = w_.find(name);
        if (it == w_.end() || it->second.size() != n) {
            if (err)
                *err = "emo: missing/short tensor '" + name + "' (want " +
                       std::to_string(n) + ")";
            return false;
        }
        return true;
    };
    bool ok = true;
    ok &= need("emo_conditioning_encoder.embed.conv.0.weight", 512 * 1 * 3 * 3);
    ok &= need("emo_conditioning_encoder.embed.conv.0.bias", 512);
    ok &= need("emo_conditioning_encoder.embed.out.0.weight", 512 * 261632);
    ok &= need("emo_conditioning_encoder.embed.out.0.bias", 512);
    ok &= need("emo_conditioning_encoder.embed.pos_enc.pe", 5000 * 512);
    ok &= need("emo_conditioning_encoder.after_norm.weight", 512);
    ok &= need("emo_conditioning_encoder.after_norm.bias", 512);
    for (int i = 0; i < kBlocks; ++i) {
        const std::string p = "emo_conditioning_encoder.encoders." + std::to_string(i) + ".";
        ok &= need(p + "self_attn.linear_q.weight", 512 * 512);
        ok &= need(p + "self_attn.linear_k.weight", 512 * 512);
        ok &= need(p + "self_attn.linear_v.weight", 512 * 512);
        ok &= need(p + "self_attn.linear_out.weight", 512 * 512);
        ok &= need(p + "self_attn.linear_pos.weight", 512 * 512);
        ok &= need(p + "self_attn.pos_bias_u", 4 * 128);
        ok &= need(p + "self_attn.pos_bias_v", 4 * 128);
        ok &= need(p + "feed_forward.w_1.weight", 1024 * 512);
        ok &= need(p + "feed_forward.w_2.weight", 512 * 1024);
        ok &= need(p + "conv_module.pointwise_conv1.weight", 1024 * 512);
        ok &= need(p + "conv_module.depthwise_conv.weight", 512 * 15);
        ok &= need(p + "conv_module.pointwise_conv2.weight", 512 * 512);
        ok &= need(p + "norm_mha.weight", 512);
        ok &= need(p + "norm_conv.weight", 512);
        ok &= need(p + "norm_ff.weight", 512);
        ok &= need(p + "norm_final.weight", 512);
    }
    ok &= need("emo_perceiver_encoder.latents", 1024);
    ok &= need("emo_perceiver_encoder.proj_context.weight", 1024 * 512);
    ok &= need("emo_perceiver_encoder.proj_context.bias", 1024);
    for (int i = 0; i < kPerceiverDepth; ++i) {
        const std::string p = "emo_perceiver_encoder.layers." + std::to_string(i) + ".";
        ok &= need(p + "0.to_q.weight", 256 * 1024);
        ok &= need(p + "0.to_kv.weight", 512 * 1024);
        ok &= need(p + "0.to_out.weight", 1024 * 256);
        ok &= need(p + "1.0.weight", 2730 * 1024);
        ok &= need(p + "1.0.bias", 2730);
        ok &= need(p + "1.2.weight", 1024 * 1365);
        ok &= need(p + "1.2.bias", 1024);
    }
    ok &= need("emo_perceiver_encoder.norm.gamma", 1024);
    ok &= need("emovec_layer.weight", 1280 * 1024);
    ok &= need("emovec_layer.bias", 1280);
    ok &= need("emo_layer.weight", 1280 * 1280);
    ok &= need("emo_layer.bias", 1280);
    if (!ok) return false;
    return true;
}

bool IndexTtsEmo::embed(const float* x, int frames, std::vector<float>& out,
                        std::string* err, Debug* dbg) {
    if (frames < 3) {
        if (err) *err = "emo: input too short";
        return false;
    }
    constexpr int C = kModelDim;
    const int T = (frames - 3) / 2 + 1;  // Conv2dSubsampling2
    const int F = (kInputSize - 3) / 2 + 1;  // 511
    const int flat = C * F;                  // 261632

    // ---- Conv2dSubsampling2: Conv2d(1,512,3,s=2) -> ReLU -> Linear ---------
    std::vector<float> conv(static_cast<size_t>(C) * T * F);
    int h_out = 0, w_out = 0;
    conv2d(x, 1, frames, kInputSize,
           w("emo_conditioning_encoder.embed.conv.0.weight"),
           w("emo_conditioning_encoder.embed.conv.0.bias"), C, 3, 3, 2, 2, 0, 0,
           conv.data(), h_out, w_out);
    if (h_out != T || w_out != F) {
        if (err) *err = "emo: conv subsampling shape mismatch";
        return false;
    }
    relu_inplace(conv.data(), conv.size());

    std::vector<float> sub(static_cast<size_t>(T) * flat);
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < C; ++c)
            std::memcpy(&sub[(static_cast<size_t>(t) * C + c) * F],
                        &conv[(static_cast<size_t>(c) * T + t) * F],
                        sizeof(float) * F);
    std::vector<float> xs(static_cast<size_t>(T) * C);
    linear_rows_wide(sub.data(), T, flat,
                     w("emo_conditioning_encoder.embed.out.0.weight"),
                     w("emo_conditioning_encoder.embed.out.0.bias"), C, xs.data());

    // RelPositionalEncoding: x *= sqrt(d_model), pos_emb = pe[0:T]
    scale_bias_inplace(xs.data(), xs.size(),
                       std::sqrt(static_cast<float>(C)), nullptr);
    std::vector<float> pos(static_cast<size_t>(T) * C);
    std::memcpy(pos.data(), w("emo_conditioning_encoder.embed.pos_enc.pe"),
                sizeof(float) * pos.size());
    if (dbg) {
        dbg->embed = xs;
        dbg->pos = pos;
    }

    // ---- Conformer blocks (normalize_before, no macaron, no concat) --------
    const std::string ep = "emo_conditioning_encoder.encoders.";
    std::vector<float> norm(static_cast<size_t>(T) * C);
    std::vector<float> tmp(static_cast<size_t>(T) * C);
    for (int i = 0; i < kBlocks; ++i) {
        const std::string p = ep + std::to_string(i) + ".";
        // self-attention
        ln_rows(xs.data(), norm.data(), T, C, w(p + "norm_mha.weight"),
                w(p + "norm_mha.bias"));
        rel_pos_attention(norm.data(), T, pos.data(), w_, p + "self_attn.", tmp.data());
        if (dbg) dbg->attn[i] = tmp;
        for (size_t j = 0; j < tmp.size(); ++j) xs[j] += tmp[j];
        // convolution module
        ln_rows(xs.data(), norm.data(), T, C, w(p + "norm_conv.weight"),
                w(p + "norm_conv.bias"));
        conv_module(norm.data(), T, w_, p + "conv_module.", tmp.data());
        if (dbg) dbg->conv[i] = tmp;
        for (size_t j = 0; j < tmp.size(); ++j) xs[j] += tmp[j];
        // feed-forward
        ln_rows(xs.data(), norm.data(), T, C, w(p + "norm_ff.weight"),
                w(p + "norm_ff.bias"));
        {
            std::vector<float> h(static_cast<size_t>(T) * kLinearUnits);
            linear_rows(norm.data(), T, C, w(p + "feed_forward.w_1.weight"),
                        w(p + "feed_forward.w_1.bias"), kLinearUnits, h.data());
            silu_inplace(h.data(), h.size());
            linear_rows(h.data(), T, kLinearUnits, w(p + "feed_forward.w_2.weight"),
                        w(p + "feed_forward.w_2.bias"), C, tmp.data());
        }
        for (size_t j = 0; j < tmp.size(); ++j) xs[j] += tmp[j];
        // final layer norm
        ln_rows(xs.data(), norm.data(), T, C, w(p + "norm_final.weight"),
                w(p + "norm_final.bias"));
        xs.swap(norm);
        if (dbg) dbg->layer[i] = xs;
    }
    ln_rows(xs.data(), norm.data(), T, C,
            w("emo_conditioning_encoder.after_norm.weight"),
            w("emo_conditioning_encoder.after_norm.bias"));
    xs.swap(norm);
    if (dbg) dbg->after_norm = xs;

    // ---- PerceiverResampler ------------------------------------------------
    const std::string pp = "emo_perceiver_encoder.";
    constexpr int PD = kPerceiverDim;
    constexpr int PH = kPerceiverHeads;
    constexpr int PDK = kPerceiverHeadDim;  // 64
    constexpr int PIN = PH * PDK;           // 256
    std::vector<float> ctx(static_cast<size_t>(T) * PD);
    linear_rows(xs.data(), T, C, w(pp + "proj_context.weight"),
                w(pp + "proj_context.bias"), PD, ctx.data());
    if (dbg) dbg->proj_context = ctx;

    std::vector<float> latents(w(pp + "latents"), w(pp + "latents") + PD);
    std::vector<float> q(static_cast<size_t>(PIN));
    std::vector<float> kv(static_cast<size_t>(T + 1) * 2 * PIN);
    std::vector<float> cat(static_cast<size_t>(T + 1) * PD);
    std::vector<float> attn_out(static_cast<size_t>(PD));
    std::vector<float> ff_out(static_cast<size_t>(PD));
    std::vector<float> scores(static_cast<size_t>(T + 1));
    const float ascale = 1.0f / std::sqrt(static_cast<float>(PDK));
    for (int l = 0; l < kPerceiverDepth; ++l) {
        const std::string p = pp + "layers." + std::to_string(l) + ".0.";
        // q from latents
        linear_rows(latents.data(), 1, PD, w(p + "to_q.weight"), nullptr, PIN,
                    q.data());
        // context = cat([latents, proj_context(x)])
        std::memcpy(cat.data(), latents.data(), sizeof(float) * PD);
        std::memcpy(cat.data() + PD, ctx.data(), sizeof(float) * ctx.size());
        linear_rows(cat.data(), T + 1, PD, w(p + "to_kv.weight"), nullptr,
                    2 * PIN, kv.data());
        // attention (single query, all-True key mask)
        std::vector<float> head(static_cast<size_t>(PIN), 0.0f);
        for (int h = 0; h < PH; ++h) {
            const int off = h * PDK;
            float max_s = -std::numeric_limits<float>::infinity();
            for (int j = 0; j < T + 1; ++j) {
                const float* kj = kv.data() + static_cast<size_t>(j) * 2 * PIN + off;
                float s = 0.0f;
                for (int d = 0; d < PDK; ++d) s += q[off + d] * kj[d];
                s *= ascale;
                scores[static_cast<size_t>(j)] = s;
                max_s = std::max(max_s, s);
            }
            (void)max_s;
            auto probs = ops::softmax(as_f32(scores.data(), {1, T + 1}), 1.0f);
            std::memcpy(scores.data(), probs->data(), static_cast<size_t>(T + 1) * sizeof(float));
            for (int j = 0; j < T + 1; ++j) {
                const float a = scores[static_cast<size_t>(j)];
                const float* vj =
                    kv.data() + static_cast<size_t>(j) * 2 * PIN + PIN + off;
                for (int d = 0; d < PDK; ++d) head[off + d] += a * vj[d];
            }
        }
        linear_rows(head.data(), 1, PIN, w(p + "to_out.weight"), nullptr, PD,
                    attn_out.data());
        for (int d = 0; d < PD; ++d) latents[d] += attn_out[d];
        // feed-forward
        const std::string fp = pp + "layers." + std::to_string(l) + ".1";
        perceiver_ff(latents.data(), w_, fp, ff_out.data());
        for (int d = 0; d < PD; ++d) latents[d] += ff_out[d];
    }
    // RMSNorm (F.normalize * sqrt(dim) * gamma)
    {
        double ss = 0.0;
        for (int d = 0; d < PD; ++d) ss += static_cast<double>(latents[d]) * latents[d];
        const float nrm = std::max(std::sqrt(static_cast<float>(ss)), 1e-12f);
        const float inv = 1.0f / nrm;
        const float gamma_scale = std::sqrt(static_cast<float>(PD));
        const float* gamma = w(pp + "norm.gamma");
        for (int d = 0; d < PD; ++d)
            latents[d] = latents[d] * inv * gamma_scale * gamma[d];
    }
    if (dbg) dbg->cond = latents;

    // ---- emovec_layer -> emo_layer ----------------------------------------
    std::vector<float> emovec(static_cast<size_t>(kOutDim));
    linear_rows(latents.data(), 1, PD, w("emovec_layer.weight"),
                w("emovec_layer.bias"), kOutDim, emovec.data());
    out.resize(static_cast<size_t>(kOutDim));
    linear_rows(emovec.data(), 1, kOutDim, w("emo_layer.weight"),
                w("emo_layer.bias"), kOutDim, out.data());
    if (dbg) {
        dbg->emovec = emovec;
        dbg->emo_vec = out;
    }
    return true;
}

}  // namespace indextts
}  // namespace tts
}  // namespace forge
