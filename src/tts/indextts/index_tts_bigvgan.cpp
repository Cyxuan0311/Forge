#include "forge/tts/indextts/index_tts_bigvgan.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>

#include "forge/tts/common/nn_utils.h"

namespace forge {
namespace tts {
namespace indextts {

namespace {

constexpr int MEL = 80;
constexpr int INIT = 1536;
constexpr int N_UP = 6;
constexpr int UP_RATES[N_UP] = {4, 4, 2, 2, 2, 2};
constexpr int UP_KERNELS[N_UP] = {8, 8, 4, 4, 4, 4};
constexpr int RES_KERNELS[3] = {3, 7, 11};
constexpr int RES_DIL[3][3] = {{1, 3, 5}, {1, 3, 5}, {1, 3, 5}};

std::vector<float> pad_replicate(const float* x, int C, int T, int left, int right) {
    std::vector<float> y(static_cast<size_t>(C) * (T + left + right));
    for (int c = 0; c < C; ++c) {
        float* dst = &y[static_cast<size_t>(c) * (T + left + right)];
        const float* src = &x[static_cast<size_t>(c) * T];
        for (int i = 0; i < left; ++i) dst[i] = src[0];
        std::memcpy(dst + left, src, T * sizeof(float));
        for (int i = 0; i < right; ++i) dst[left + T + i] = src[T - 1];
    }
    return y;
}

// Alias-free SnakeBeta activation: up FIR x2 -> SnakeBeta -> down FIR x2.
// x is [C,T] channels-first, returns [C,T] (same length).
void alias_activation(const std::vector<float>& in, int C, int T,
                      const float* uf, const float* df, const float* al, const float* be,
                      std::vector<float>& out) {
    const int upad = 5;  // kernel 12 / ratio 2
    std::vector<float> up = pad_replicate(in.data(), C, T, upad, upad);
    const int Tup = T * 2;
    std::vector<float> uz(static_cast<size_t>(C) * Tup, 0.0f);
    for (int ch = 0; ch < C; ++ch) {
        const int ntt = (T + 2 * upad - 1) * 2 + 12 + 8;
        std::vector<float> tmp(ntt);
        int tt = 0;
        conv1d_transpose(&up[static_cast<size_t>(ch) * (T + 2 * upad)], 1, T + 2 * upad,
                         uf, nullptr, 1, 12, 2, 0, 0, 1, 1, tmp.data(), tt);
        const int crop_l = upad * 2 + (12 - 2) / 2;
        const int crop_r = upad * 2 + (12 - 2 + 1) / 2;
        for (int k = 0; k < Tup; ++k)
            uz[static_cast<size_t>(ch) * Tup + k] = tmp[crop_l + k] * 2.0f;
    }
    for (int k = 0; k < Tup; ++k)
        for (int ch = 0; ch < C; ++ch) {
            float& v = uz[static_cast<size_t>(ch) * Tup + k];
            const float a = std::exp(al[ch]), bt = std::exp(be[ch]);
            const float s = std::sin(v * a);
            v += (s * s) / (bt + 1e-9f);
        }
    std::vector<float> dn = pad_replicate(uz.data(), C, Tup, 5, 6);
    out.assign(static_cast<size_t>(C) * ((Tup - 1) / 2 + 1), 0.0f);
    const int Td = static_cast<int>(out.size() / C);
    for (int ch = 0; ch < C; ++ch) {
        int tt = 0;
        conv1d(&dn[static_cast<size_t>(ch) * (Tup + 11)], 1, Tup + 11, df, nullptr,
               1, 12, 2, 0, 1, 1, &out[static_cast<size_t>(ch) * Td], tt);
    }
}

}  // namespace

bool IndexTtsBigVgan::load(GgufModel& gguf, std::string* err, GpuGemm* backend) {
    backend_ = backend;
    w_.clear();
    for (const auto& name : gguf.tensor_names()) {
        if (name.find("bigvgan.") != 0) continue;
        auto t = gguf.get_tensor(name, DeviceType::CPU);
        if (!t) { if (err) *err = "bigvgan: failed to load " + name; return false; }
        w_[name.substr(8)] = load_weight_f32(t);
    }
    if (find_weight(w_, "generator.conv_pre.weight_g") == nullptr) {
        if (err) *err = "bigvgan: incomplete tensors";
        return false;
    }
    // Fold every weight_norm(g,v) once: both CPU and GPU paths use these.
    auto fold = [&](const std::string& p) {
        const auto* g = find_weight(w_, p + "weight_g");
        const auto* v = find_weight(w_, p + "weight_v");
        if (!g || !v) return;
        const size_t oc = g->size(), per = v->size() / oc;
        auto& out = wn_w_[p + "weight__folded"];
        out.resize(v->size());
        for (size_t o = 0; o < oc; ++o) {
            double ss = 0.0;
            for (size_t k = 0; k < per; ++k) ss += (double)(*v)[o * per + k] * (*v)[o * per + k];
            const float nm = static_cast<float>(std::sqrt(ss)) + 1e-12f;
            for (size_t k = 0; k < per; ++k) out[o * per + k] = (*g)[o] * (*v)[o * per + k] / nm;
        }
    };
    fold("generator.conv_pre.");
    for (int ui = 0; ui < N_UP; ++ui) {
        const std::string p = "generator.ups." + std::to_string(ui) + ".0.";
        fold(p);
        // Repack folded [Cout,Cin,K] -> [Cout*K,Cin] for the transposed-conv GEMM.
        const auto* fv = find_weight(wn_w_, p + "weight__folded");
        if (fv) {
            const int cin = INIT / (1 << ui), cout = INIT / (1 << (ui + 1));
            const int K = UP_KERNELS[ui];
            auto& t = wn_w_[p + "weight__folded_t"];
            t.resize((size_t)cout * K * cin);
            // ConvTranspose1d folded weight is [Cin,Cout,K]; repack to [Cout*K,Cin].
            for (int co = 0; co < cout; ++co)
                for (int k = 0; k < K; ++k)
                    for (int ci = 0; ci < cin; ++ci)
                        t[(co * K + k) * cin + ci] = (*fv)[(ci * cout + co) * K + k];
        }
    }
    for (int bi = 0; bi < N_UP * 3; ++bi) {
        const std::string B = "generator.resblocks." + std::to_string(bi) + ".";
        for (int c = 0; c < 3; ++c) {
            fold(B + "convs1." + std::to_string(c) + ".");
            fold(B + "convs2." + std::to_string(c) + ".");
        }
    }
    // conv_post: single output channel, weight_norm per INPUT channel (dim=2).
    {
        const auto* g = find_weight(w_, "generator.conv_post.weight_g");
        const auto* v = find_weight(w_, "generator.conv_post.weight_v");
        if (g && v) {
            const int K = 7, C = (int)(v->size() / K);
            auto& out = wn_w_["generator.conv_post.weight__folded"];
            out.resize(v->size());
            for (int c = 0; c < C; ++c) {
                double ss = 0.0;
                for (int k = 0; k < K; ++k) ss += (double)(*v)[c * K + k] * (*v)[c * K + k];
                const float nm = static_cast<float>(std::sqrt(ss)) + 1e-12f;
                for (int k = 0; k < K; ++k) out[c * K + k] = (*g)[0] * (*v)[c * K + k] / nm;
            }
        }
    }
    auto all = w_;
    all.insert(wn_w_.begin(), wn_w_.end());
    auto dev = std::make_unique<IndexTtsBigVganGpu>();
    if (dev->init(all, backend_)) gpu_ = std::move(dev);
    return true;
}

bool IndexTtsBigVgan::synthesize(const float* mel, int frames, std::vector<float>& wav,
                                 std::string* err) {
    if (gpu_ && gpu_->supported()) {
        wav.resize(static_cast<size_t>(frames) * 256);
        if (gpu_->synthesize(mel, frames, wav.data())) return true;
        if (err) *err = "bigvgan: GPU synthesis failed";
        return false;
    }
    auto W = [&](const std::string& k) { return find_weight(w_, k); };
    auto combine_wn = [](const std::vector<float>& g, const std::vector<float>& v) {
        std::vector<float> wv(v.size());
        const size_t oc = g.size(), per = v.size() / oc;
        for (size_t o = 0; o < oc; ++o) {
            double ss = 0.0;
            for (size_t k = 0; k < per; ++k) ss += (double)v[o * per + k] * v[o * per + k];
            const float nm = static_cast<float>(std::sqrt(ss)) + 1e-12f;
            for (size_t k = 0; k < per; ++k) wv[o * per + k] = g[o] * v[o * per + k] / nm;
        }
        return wv;
    };
    auto wnconv = [&](const std::string& p, const float* in, int C_in, int T, int C_out,
                      int K, int stride, int pad, int dilation, std::vector<float>& out) {
        const auto* g = W(p + ".weight_g");
        const auto* v = W(p + ".weight_v");
        const auto* b = W(p + ".bias");
        if (!g || !v) return false;
        std::vector<float> wv = combine_wn(*g, *v);
        int to = 0;
        conv1d(in, C_in, T, wv.data(), b ? b->data() : nullptr, C_out, K, stride, pad,
               dilation, 1, out.data(), to);
        return true;
    };

    int T = frames;
    std::vector<float> x(static_cast<size_t>(MEL) * T);
    for (int i = 0; i < T; ++i)
        for (int c = 0; c < MEL; ++c)
            x[static_cast<size_t>(c) * T + i] = mel[static_cast<size_t>(i) * MEL + c];

    {
        std::vector<float> y(static_cast<size_t>(INIT) * T);
        if (!wnconv("generator.conv_pre", x.data(), MEL, T, INIT, 7, 1, 3, 1, y)) {
            if (err) *err = "bigvgan: conv_pre failed";
            return false;
        }
        x.swap(y);
    }

    for (int ui = 0; ui < N_UP; ++ui) {
        const int cin = INIT / (1 << ui), cout = INIT / (1 << (ui + 1));
        const int rate = UP_RATES[ui], ker = UP_KERNELS[ui];
        const std::string UP = "generator.ups." + std::to_string(ui) + ".0";
        const auto* ug = W(UP + ".weight_g"); const auto* uv = W(UP + ".weight_v");
        const auto* ub = W(UP + ".bias");
        if (!ug || !uv || !ub) { if (err) *err = "bigvgan: missing upsample"; return false; }
        std::vector<float> uw = combine_wn(*ug, *uv);
        int Tout = 0;
        std::vector<float> y(static_cast<size_t>(cout) * (T * rate));
        conv1d_transpose(x.data(), cin, T, uw.data(), ub->data(), cout, ker, rate,
                         (ker - rate) / 2, 0, 1, 1, y.data(), Tout);
        x.swap(y); T = Tout;

        const int CH = cout;
        std::vector<float> xs(static_cast<size_t>(CH) * T, 0.0f);
        for (int j = 0; j < 3; ++j) {
            const int bi = ui * 3 + j;
            const std::string B = "generator.resblocks." + std::to_string(bi) + ".";
            std::vector<float> xb = x;
            for (int c = 0; c < 3; ++c) {
                const int Kc = RES_KERNELS[j], dil = RES_DIL[j][c];
                std::vector<float> a1, a2;
                {
                    const std::string A = B + "activations." + std::to_string(2 * c) + ".";
                    alias_activation(xb, CH, T, W(A + "upsample.filter")->data(),
                                     W(A + "downsample.lowpass.filter")->data(),
                                     W(A + "act.alpha")->data(), W(A + "act.beta")->data(), a1);
                }
                std::vector<float> y1(static_cast<size_t>(CH) * T);
                const int pad_c = (Kc - 1) * dil / 2;
                wnconv(B + "convs1." + std::to_string(c), a1.data(), CH, T, CH, Kc, 1, pad_c, dil, y1);
                {
                    const std::string A = B + "activations." + std::to_string(2 * c + 1) + ".";
                    alias_activation(y1, CH, T, W(A + "upsample.filter")->data(),
                                     W(A + "downsample.lowpass.filter")->data(),
                                     W(A + "act.alpha")->data(), W(A + "act.beta")->data(), a2);
                }
                std::vector<float> y2(static_cast<size_t>(CH) * T);
                wnconv(B + "convs2." + std::to_string(c), a2.data(), CH, T, CH, Kc, 1, Kc / 2, 1, y2);
                for (size_t k = 0; k < xb.size(); ++k) xb[k] += y2[k];
            }
            for (size_t k = 0; k < xs.size(); ++k) xs[k] += xb[k];
        }
        for (size_t k = 0; k < x.size(); ++k) x[k] = xs[k] / 3.0f;
    }

    // activation_post (alias activation, 24 channels)
    {
        const std::string A = "generator.activation_post.";
        std::vector<float> y;
        alias_activation(x, 24, T, W(A + "upsample.filter")->data(),
                         W(A + "downsample.lowpass.filter")->data(),
                         W(A + "act.alpha")->data(), W(A + "act.beta")->data(), y);
        x.swap(y);
        T = static_cast<int>(x.size() / 24);
    }

    std::vector<float> out(T);
    {
        const auto* g = W("generator.conv_post.weight_g");
        const auto* v = W("generator.conv_post.weight_v");
        const auto* b = W("generator.conv_post.bias");
        // conv_post has a single output channel; its GGUF weight_v [24,7] is
        // normalized per input row (over the kernel dim), matching PyTorch's
        // weight_norm(dim=2) semantics for this single-output conv.
        std::vector<float> wv(v->size());
        const int Kc = 7;
        for (size_t c = 0; c < v->size() / Kc; ++c) {
            double ss = 0.0;
            for (int k = 0; k < Kc; ++k) ss += (double)(*v)[c * Kc + k] * (*v)[c * Kc + k];
            const float nm = static_cast<float>(std::sqrt(ss)) + 1e-12f;
            for (int k = 0; k < Kc; ++k) wv[c * Kc + k] = (*g)[0] * (*v)[c * Kc + k] / nm;
        }
        int to = 0;
        conv1d(x.data(), 24, T, wv.data(), b ? b->data() : nullptr, 1, 7, 1, 3, 1, 1,
               out.data(), to);
    }
    wav.resize(T);
    for (int i = 0; i < T; ++i) wav[i] = std::max(-1.0f, std::min(1.0f, out[i]));
    return true;
}

}  // namespace indextts
}  // namespace tts
}  // namespace forge
