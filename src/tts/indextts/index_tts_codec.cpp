#include "forge/tts/indextts/index_tts_codec.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "forge/tts/common/nn_utils.h"

namespace forge {
namespace tts {
namespace indextts {

namespace {

// torch.nn.utils.weight_norm: w = g * v / ||v|| over output dim (dim=0).
// weight_v is [C_out, C_in, K] (or [C_out, C_in, 1] for 1x1 conv).
std::vector<float> weight_norm(const std::vector<float>& g, const std::vector<float>& v) {
    const size_t out = g.size();
    const size_t per = v.size() / out;
    std::vector<float> w(v.size());
    for (size_t o = 0; o < out; ++o) {
        double ss = 0.0;
        for (size_t i = 0; i < per; ++i) ss += (double)v[o * per + i] * v[o * per + i];
        const float norm = static_cast<float>(std::sqrt(ss)) + 1e-12f;
        for (size_t i = 0; i < per; ++i) w[o * per + i] = g[o] * v[o * per + i] / norm;
    }
    return w;
}

constexpr int kDim = 1024;   // hidden_size
constexpr int kVDim = 384;   // vocos dim
constexpr int kFF = 2048;    // vocos intermediate
constexpr int kLayers = 12;
constexpr int kCodebook = 8192;
constexpr int kDim8 = 8;     // codebook_dim

}  // namespace

bool IndexTtsCodec::load(GgufModel& gguf, std::string* err) {
    w_.clear();
    for (const auto& name : gguf.tensor_names()) {
        if (name.find("codec.") != 0) continue;
        auto t = gguf.get_tensor(name, DeviceType::CPU);
        if (!t) {
            if (err) *err = "codec: failed to load " + name;
            return false;
        }
        w_[name.substr(6)] = load_weight_f32(t);  // strip "codec."
    }
    if (find_weight(w_, "model.decoder.0.embed.weight") == nullptr ||
        find_weight(w_, "model.quantizer.quantizers.0.codebook.weight") == nullptr) {
        if (err) *err = "codec: incomplete tensors";
        return false;
    }
    return true;
}

bool IndexTtsCodec::decode(const int64_t* codes, int n_codes, std::vector<float>& out,
                           std::string* err) {
    const std::string P = "model.";

    // 1. codebook lookup: emb[t,c] = codebook[codes[t], c], shape [T,8].
    const auto* cb = find_weight(w_, P + "quantizer.quantizers.0.codebook.weight");
    if (!cb) { if (err) *err = "codec: missing codebook"; return false; }
    std::vector<float> emb(static_cast<size_t>(n_codes) * kDim8);
    for (int t = 0; t < n_codes; ++t) {
        const int64_t code = codes[t];
        if (code < 0 || code >= kCodebook) {
            if (err) *err = "codec: code out of range";
            return false;
        }
        std::memcpy(&emb[static_cast<size_t>(t) * kDim8],
                    &(*cb)[static_cast<size_t>(code) * kDim8], kDim8 * sizeof(float));
    }

    // 2. out_project (weight-norm conv1d 8->1024, k=1): input [8,T] -> [1024,T].
    const auto* og = find_weight(w_, P + "quantizer.quantizers.0.out_project.weight_g");
    const auto* ov = find_weight(w_, P + "quantizer.quantizers.0.out_project.weight_v");
    const auto* ob = find_weight(w_, P + "quantizer.quantizers.0.out_project.bias");
    if (!og || !ov) { if (err) *err = "codec: missing out_project"; return false; }
    std::vector<float> out_w = weight_norm(*og, *ov);  // [1024,8,1]
    // transpose emb [T,8] -> [8,T] for conv1d
    std::vector<float> embc(static_cast<size_t>(kDim8) * n_codes);
    for (int t = 0; t < n_codes; ++t)
        for (int c = 0; c < kDim8; ++c)
            embc[static_cast<size_t>(c) * n_codes + t] = emb[static_cast<size_t>(t) * kDim8 + c];
    std::vector<float> q(static_cast<size_t>(kDim) * n_codes);
    int t_out = 0;
    conv1d(embc.data(), kDim8, n_codes, out_w.data(), ob ? ob->data() : nullptr,
           kDim, 1, 1, 0, 1, 1, q.data(), t_out);

    // 3. Vocos decoder backbone: input [1024,T].
    // embed conv7 (1024->384, pad=3) -> LN -> 12 ConvNeXtBlocks -> final LN
    const auto* embed_w = find_weight(w_, P + "decoder.0.embed.weight");
    const auto* embed_b = find_weight(w_, P + "decoder.0.embed.bias");
    const auto* norm_w = find_weight(w_, P + "decoder.0.norm.weight");
    const auto* norm_b = find_weight(w_, P + "decoder.0.norm.bias");
    if (!embed_w || !norm_w) { if (err) *err = "codec: missing decoder embed/norm"; return false; }
    std::vector<float> x(static_cast<size_t>(kVDim) * n_codes);
    conv1d(q.data(), kDim, n_codes, embed_w->data(), embed_b->data(),
           kVDim, 7, 1, 3, 1, 1, x.data(), t_out);
    // [384,T] -> [T,384] for LN (LN over channel dim)
    std::vector<float> xt(static_cast<size_t>(n_codes) * kVDim);
    for (int t = 0; t < n_codes; ++t)
        for (int c = 0; c < kVDim; ++c)
            xt[static_cast<size_t>(t) * kVDim + c] = x[static_cast<size_t>(c) * n_codes + t];
    layer_norm_rows(xt.data(), xt.data(), n_codes, kVDim, norm_w->data(), norm_b->data(), 1e-6f);
    // back to [384,T]
    for (int t = 0; t < n_codes; ++t)
        for (int c = 0; c < kVDim; ++c)
            x[static_cast<size_t>(c) * n_codes + t] = xt[static_cast<size_t>(t) * kVDim + c];

    for (int li = 0; li < kLayers; ++li) {
        const std::string B = P + "decoder.0.convnext." + std::to_string(li) + ".";
        const auto* dw = find_weight(w_, B + "dwconv.weight");
        const auto* dbb = find_weight(w_, B + "dwconv.bias");
        const auto* lnw = find_weight(w_, B + "norm.weight");
        const auto* lnb = find_weight(w_, B + "norm.bias");
        const auto* p1w = find_weight(w_, B + "pwconv1.weight");
        const auto* p1b = find_weight(w_, B + "pwconv1.bias");
        const auto* p2w = find_weight(w_, B + "pwconv2.weight");
        const auto* p2b = find_weight(w_, B + "pwconv2.bias");
        const auto* gamma = find_weight(w_, B + "gamma");
        if (!dw || !lnw || !p1w || !p2w || !gamma) {
            if (err) *err = "codec: missing convnext block " + std::to_string(li);
            return false;
        }
        std::vector<float> y(static_cast<size_t>(kVDim) * n_codes);
        conv1d(x.data(), kVDim, n_codes, dw->data(), dbb ? dbb->data() : nullptr,
               kVDim, 7, 1, 3, 1, kVDim, y.data(), t_out);  // depthwise
        // LN over channels
        std::vector<float> yt(static_cast<size_t>(n_codes) * kVDim);
        for (int t = 0; t < n_codes; ++t)
            for (int c = 0; c < kVDim; ++c)
                yt[static_cast<size_t>(t) * kVDim + c] = y[static_cast<size_t>(c) * n_codes + t];
        layer_norm_rows(yt.data(), yt.data(), n_codes, kVDim, lnw->data(), lnb->data(), 1e-6f);
        // pwconv1: Linear(384->2048), GELU, pwconv2: Linear(2048->384)
        std::vector<float> h(static_cast<size_t>(n_codes) * kFF);
        linear_rows(yt.data(), n_codes, kVDim, p1w->data(), p1b->data(), kFF, h.data());
        gelu_inplace(h.data(), h.size());
        std::vector<float> h2(static_cast<size_t>(n_codes) * kVDim);
        linear_rows(h.data(), n_codes, kFF, p2w->data(), p2b->data(), kVDim, h2.data());
        // gamma * h2 + residual x
        for (int t = 0; t < n_codes; ++t) {
            for (int c = 0; c < kVDim; ++c) {
                const size_t idx = static_cast<size_t>(t) * kVDim + c;
                const size_t ci = static_cast<size_t>(c) * n_codes + t;
                y[ci] = (*gamma)[c] * h2[idx] + x[ci];
            }
        }
        x.swap(y);
    }
    // final layer norm
    {
        const auto* fw = find_weight(w_, P + "decoder.0.final_layer_norm.weight");
        const auto* fb = find_weight(w_, P + "decoder.0.final_layer_norm.bias");
        if (!fw || !fb) { if (err) *err = "codec: missing final LN"; return false; }
        std::vector<float> xt(static_cast<size_t>(n_codes) * kVDim);
        for (int t = 0; t < n_codes; ++t)
            for (int c = 0; c < kVDim; ++c)
                xt[static_cast<size_t>(t) * kVDim + c] = x[static_cast<size_t>(c) * n_codes + t];
        layer_norm_rows(xt.data(), xt.data(), n_codes, kVDim, fw->data(), fb->data(), 1e-6f);
        for (int t = 0; t < n_codes; ++t)
            for (int c = 0; c < kVDim; ++c)
                x[static_cast<size_t>(c) * n_codes + t] = xt[static_cast<size_t>(t) * kVDim + c];
    }
    // decoder.1: Linear(384->1024) over [T,384] -> [T,1024]
    const auto* linw = find_weight(w_, P + "decoder.1.weight");
    const auto* linb = find_weight(w_, P + "decoder.1.bias");
    if (!linw) { if (err) *err = "codec: missing decoder.1"; return false; }
    std::vector<float> dec(static_cast<size_t>(n_codes) * kDim);
    {
        std::vector<float> xt(static_cast<size_t>(n_codes) * kVDim);
        for (int t = 0; t < n_codes; ++t)
            for (int c = 0; c < kVDim; ++c)
                xt[static_cast<size_t>(t) * kVDim + c] = x[static_cast<size_t>(c) * n_codes + t];
        linear_rows(xt.data(), n_codes, kVDim, linw->data(), linb->data(), kDim, dec.data());
    }

    // 4. upsample: nearest x2 -> conv3 1024->1024 pad=1 -> [T*2,1024]
    const int T2 = n_codes * 2;
    std::vector<float> up(static_cast<size_t>(T2) * kDim);
    for (int t = 0; t < T2; ++t) {
        const int src = t / 2;
        std::memcpy(&up[static_cast<size_t>(t) * kDim], &dec[static_cast<size_t>(src) * kDim],
                    kDim * sizeof(float));
    }
    // up conv: input [1024, T2] channels-first
    std::vector<float> upc(static_cast<size_t>(kDim) * T2);
    for (int t = 0; t < T2; ++t)
        for (int c = 0; c < kDim; ++c)
            upc[static_cast<size_t>(c) * T2 + t] = up[static_cast<size_t>(t) * kDim + c];
    const auto* upw = find_weight(w_, P + "up.weight");
    const auto* upb = find_weight(w_, P + "up.bias");
    if (!upw || !upb) { if (err) *err = "codec: missing up"; return false; }
    std::vector<float> y(static_cast<size_t>(kDim) * T2);
    conv1d(upc.data(), kDim, T2, upw->data(), upb->data(), kDim, 3, 1, 1, 1, 1, y.data(), t_out);
    out.resize(static_cast<size_t>(T2) * kDim);
    for (int t = 0; t < T2; ++t)
        for (int c = 0; c < kDim; ++c)
            out[static_cast<size_t>(t) * kDim + c] = y[static_cast<size_t>(c) * T2 + t];
    return true;
}

}  // namespace indextts
}  // namespace tts
}  // namespace forge
