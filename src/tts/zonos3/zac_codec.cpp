#include "forge/tts/zonos3/zac_codec.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "forge/tts/common/nn_utils.h"
#include "forge/tts/zonos3/zac_istft.h"

namespace forge {
namespace tts {
namespace zonos3 {

using C = ZacCodecConfig;

void ZacCodec::layer_norm(const float* x, float* out, const float* g, const float* b, int n,
                          float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i)
        ss += (double)x[i] * x[i];
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / n) + eps);
    for (int i = 0; i < n; ++i)
        out[i] = x[i] * inv * g[i] + b[i];
}

static void f16_to_f32(const void* p, float* out, size_t n) {
    const uint16_t* h = static_cast<const uint16_t*>(p);
    for (size_t i = 0; i < n; ++i) {
        uint32_t s = (h[i] >> 15) & 1, e = (h[i] >> 10) & 0x1f, m = h[i] & 0x3ff;
        float f =
            e ? std::ldexp((float)(m + 1024), (int)e - 25) : (m ? std::ldexp((float)m, -24) : 0.f);
        out[i] = s ? -f : f;
    }
}

bool ZacCodec::load(GgufModel& gguf, std::string* err) {
    w_.clear();
    for (const auto& name : gguf.tensor_names()) {
        auto t = gguf.get_tensor(name);
        if (!t)
            continue;
        auto v = load_weight_f32(t);
        if (!v.empty())
            w_[name] = std::move(v);
    }
    auto T = gguf.get_tensor("a.gen.wav.mixer.weight");
    auto R = gguf.get_tensor("a.gen.wav.resample.weight");
    if (!T || !R || !W("a.gen.wav.sem.table")) {
        if (err)
            *err = "zac: incomplete tensors";
        return false;
    }
    auto ms = T->shape();
    fir_kernel_ = static_cast<int>(ms[ms.size() - 1]);
    mixer_.resize((size_t)fir_kernel_ * 2);
    if (T->dtype() == DataType::FP32)
        std::memcpy(mixer_.data(), T->data(), mixer_.size() * 4);
    else
        f16_to_f32(T->data(), mixer_.data(), mixer_.size());
    // resample.weight is [n_phases, KL] in PyTorch order (here [735, 770]).
    // Derive the kernel length from the element count to avoid shape-order ambiguity.
    rs_kernel_len_ = static_cast<int>(R->numel() / C::rs_new);
    resample_.resize((size_t)rs_kernel_len_ * C::rs_new);
    if (R->dtype() == DataType::FP32)
        std::memcpy(resample_.data(), R->data(), resample_.size() * 4);
    else
        f16_to_f32(R->data(), resample_.data(), resample_.size());

    for (int i = 0; W(std::string("a.gen.wav.sem.") + std::to_string(i) + ".dw.weight"); ++i)
        n_sem_++;
    for (int i = 0; W(std::string("a.gen.wav.head.") + std::to_string(i) + ".dw.weight"); ++i)
        n_head_++;
    for (int s = 0; s < C::n_stages; ++s) {
        int layers = 0;
        for (int il = 0; W("a.gen.wav.stage." + std::to_string(s) + ".blk." + std::to_string(il) +
                           ".qkv.weight");
             ++il)
            layers++;
        stage_layers_.push_back(layers);
    }
    if (n_sem_ == 0 || n_head_ == 0 || stage_layers_.empty()) {
        if (err)
            *err = "zac: bad codec layout";
        return false;
    }
    return true;
}

// Causal ConvNeXt on [C,Tc]; dw [C,K]; state [K-1,C].
static void convnext(const float* x, int Cc, int Tc, const std::string& p,
                     const std::unordered_map<std::string, std::vector<float>>& w, int K,
                     float* state, float* out) {
    auto W = [&](const std::string& k) -> const float* { return w.at(p + k).data(); };
    int H = (int)(w.at(p + "pw1.weight").size() / Cc);
    std::vector<float> xt((size_t)(K - 1 + Tc) * Cc);
    std::memcpy(xt.data(), state, (size_t)(K - 1) * Cc * sizeof(float));
    for (int t = 0; t < Tc; ++t)
        for (int c = 0; c < Cc; ++c)
            xt[((K - 1) + t) * Cc + c] = x[c * Tc + t];
    std::memcpy(state, &xt[(size_t)Tc * Cc], (size_t)(K - 1) * Cc * sizeof(float));
    std::vector<float> h((size_t)Cc * Tc), pw((size_t)H * Tc);
    const float* dw = W("dw.weight");
    for (int c = 0; c < Cc; ++c)
        for (int t = 0; t < Tc; ++t) {
            float s = W("dw.bias")[c];
            for (int k = 0; k < K; ++k)
                s += dw[c * K + k] * xt[(t + k) * Cc + c];
            h[c * Tc + t] = s;
        }
    for (int t = 0; t < Tc; ++t) {
        double mean = 0;
        for (int c = 0; c < Cc; ++c)
            mean += h[c * Tc + t];
        mean /= Cc;
        double ss = 0;
        for (int c = 0; c < Cc; ++c) {
            double d = h[c * Tc + t] - mean;
            ss += d * d;
        }
        float inv = 1.f / std::sqrt((float)(ss / Cc) + 1e-6f);
        for (int c = 0; c < Cc; ++c)
            h[c * Tc + t] =
                (float)(h[c * Tc + t] - mean) * inv * W("norm.weight")[c] + W("norm.bias")[c];
    }
    for (int t = 0; t < Tc; ++t) {
        const float* p1 = W("pw1.weight");
        for (int o = 0; o < H; ++o) {
            float s = 0;
            for (int c = 0; c < Cc; ++c)
                s += p1[(size_t)o * Cc + c] * h[c * Tc + t];
            float v = s + W("pw1.bias")[o];
            pw[(size_t)o * Tc + t] = 0.5f * v * (1.f + std::erf(v * 0.70710678f));
        }
        const float* p2 = W("pw2.weight");
        for (int c = 0; c < Cc; ++c) {
            float s = 0;
            for (int o = 0; o < H; ++o)
                s += p2[(size_t)c * H + o] * pw[(size_t)o * Tc + t];
            out[c * Tc + t] = x[c * Tc + t] + s + W("pw2.bias")[c];
        }
    }
}

static void moss_layer(const float* x, int d, int N, const std::string& p,
                       const std::unordered_map<std::string, std::vector<float>>& w, int Wwin,
                       int base, float* kstate, float* vstate, float* out) {
    auto Wp = [&](const std::string& k) -> const float* { return w.at(p + k).data(); };
    const int HD = C::head_dim, nh = d / HD, prefix = Wwin - 1, nkv = prefix + N;
    std::vector<float> h((size_t)d * N), qkv((size_t)3 * d * N);
    // zonos3_layer_norm = mean-subtracted LayerNorm (ggml_norm), as in ConvNeXt
    for (int t = 0; t < N; ++t) {
        double mean = 0;
        for (int i = 0; i < d; ++i)
            mean += x[i * N + t];
        mean /= d;
        double ss = 0;
        for (int i = 0; i < d; ++i) {
            double dv = x[i * N + t] - mean;
            ss += dv * dv;
        }
        float inv = 1.f / std::sqrt((float)(ss / d) + C::ln_eps);
        for (int i = 0; i < d; ++i)
            h[i * N + t] =
                (float)(x[i * N + t] - mean) * inv * Wp("norm1.weight")[i] + Wp("norm1.bias")[i];
    }
    const float* qw = Wp("qkv.weight");
    for (int t = 0; t < N; ++t)
        for (int o = 0; o < 3 * d; ++o) {
            float s = 0;
            for (int i = 0; i < d; ++i)
                s += qw[(size_t)o * d + i] * h[i * N + t];
            qkv[(size_t)o * N + t] = s;
        }
    // qkv is channel-major [o, t] (flat o*N + t): adjacent channels are N apart.
    auto rope = [&](float* vec, int off, int pos) {
        for (int i = 0; i < HD; i += 2) {
            float fr = 1.f / std::pow(10000.f, (float)i / HD), a = (float)pos * fr, c = std::cos(a),
                  s = std::sin(a);
            float v0 = vec[off + i * N], v1 = vec[off + (i + 1) * N];
            vec[off + i * N] = v0 * c - v1 * s;
            vec[off + (i + 1) * N] = v1 * c + v0 * s;
        }
    };
    for (int t = 0; t < N; ++t)
        for (int hh = 0; hh < nh; ++hh) {
            rope(qkv.data(), (hh * HD) * N + t, base + t);
            rope(qkv.data(), (d + hh * HD) * N + t, base + t);
        }
    // build k_full/v_full [d, nkv] = [state | current]
    std::vector<float> kf((size_t)d * nkv), vf((size_t)d * nkv);
    std::memcpy(kf.data(), kstate, (size_t)d * prefix * sizeof(float));
    std::memcpy(vf.data(), vstate, (size_t)d * prefix * sizeof(float));
    for (int i = 0; i < d; ++i)
        for (int t = 0; t < N; ++t) {
            kf[i * nkv + prefix + t] = qkv[(size_t)(d + i) * N + t];
            vf[i * nkv + prefix + t] = qkv[(size_t)(2 * d + i) * N + t];
        }
    // save newest prefix columns of kf/vf
    std::memcpy(kstate, &kf[(size_t)d * N], (size_t)d * prefix * sizeof(float));
    std::memcpy(vstate, &vf[(size_t)d * N], (size_t)d * prefix * sizeof(float));
    float scale = 1.f / std::sqrt((float)HD);
    std::vector<float> attn((size_t)d * N, 0.f);
    for (int hh = 0; hh < nh; ++hh)
        for (int i = 0; i < N; ++i) {
            int qpos = prefix + i;
            std::vector<float> sc(nkv);
            for (int j = 0; j < nkv; ++j) {
                int rel = qpos - j;
                if (rel < 0 || rel >= Wwin || j < prefix - base) {
                    sc[j] = -INFINITY;
                    continue;
                }
                float dot = 0;
                for (int dd = 0; dd < HD; ++dd)
                    dot +=
                        qkv[(size_t)(hh * HD + dd) * N + i] * kf[(size_t)(hh * HD + dd) * nkv + j];
                sc[j] = dot * scale;
            }
            softmax_rows(sc.data(), sc.data(), 1, nkv);
            for (int j = 0; j < nkv; ++j)
                if (std::isfinite(sc[j]))
                    for (int dd = 0; dd < HD; ++dd)
                        attn[(size_t)(hh * HD + dd) * N + i] +=
                            sc[j] * vf[(size_t)(hh * HD + dd) * nkv + j];
        }
    std::vector<float> proj((size_t)d * N, 0.f);
    const float* wo = Wp("wo.weight");
    for (int t = 0; t < N; ++t)
        for (int o = 0; o < d; ++o) {
            float s = 0;
            for (int i = 0; i < d; ++i)
                s += wo[(size_t)o * d + i] * attn[i * N + t];
            proj[o * N + t] = s * Wp("attn_scale")[o];
        }
    std::vector<float> resid((size_t)d * N);
    for (int i = 0; i < (size_t)d * N; ++i)
        resid[i] = x[i] + proj[i];
    int H = (int)(w.at(p + "ffn1.weight").size() / d);
    std::vector<float> ln((size_t)d * N), f1((size_t)H * N);
    for (int t = 0; t < N; ++t) {
        double mean = 0;
        for (int i = 0; i < d; ++i)
            mean += resid[i * N + t];
        mean /= d;
        double ss = 0;
        for (int i = 0; i < d; ++i) {
            double dv = resid[i * N + t] - mean;
            ss += dv * dv;
        }
        float inv = 1.f / std::sqrt((float)(ss / d) + C::ln_eps);
        for (int i = 0; i < d; ++i)
            ln[i * N + t] = (float)(resid[i * N + t] - mean) * inv * Wp("norm2.weight")[i] +
                            Wp("norm2.bias")[i];
    }
    const float* w1 = Wp("ffn1.weight");
    for (int t = 0; t < N; ++t)
        for (int o = 0; o < H; ++o) {
            float s = 0;
            for (int i = 0; i < d; ++i)
                s += w1[(size_t)o * d + i] * ln[i * N + t];
            float v = s;
            f1[(size_t)o * N + t] = 0.5f * v * (1.f + std::erf(v * 0.70710678f));
        }
    const float* w2 = Wp("ffn2.weight");
    for (int t = 0; t < N; ++t)
        for (int o = 0; o < d; ++o) {
            float s = 0;
            for (int i = 0; i < H; ++i)
                s += w2[(size_t)o * H + i] * f1[i * N + t];
            out[o * N + t] = resid[o * N + t] + s * Wp("ffn_scale")[o];
        }
}

bool ZacCodec::decode(const int32_t* codes, int T, std::vector<float>* out, std::string* err) {
    (void)err;
    const int CB = C::n_codebooks, V = C::n_cb_vocab;
    auto W = [&](const std::string& k) -> const float* { return w_.at(k).data(); };

    // Persistent decoder state (zero-initialized = cold start).
    struct St {
        std::vector<float> k, v;  // per-layer MOSS KV
        std::vector<float> conv;  // conv state (sem/head)
    };
    // Allocate state: sem conv, stage KV, head conv
    std::vector<std::vector<float>> sem_conv(n_sem_), head_conv(n_head_);
    for (int b = 0; b < n_sem_; ++b) {
        int C = 768, K = (int)w_.at("a.gen.wav.sem." + std::to_string(b) + ".dw.weight").size() / C;
        (void)K;
        sem_conv[b].assign((size_t)(K - 1) * C, 0.f);
    }
    for (int b = 0; b < n_head_; ++b) {
        int C = 768;
        int K = (int)w_.at("a.gen.wav.head." + std::to_string(b) + ".dw.weight").size() / C;
        head_conv[b].assign((size_t)(K - 1) * C, 0.f);
    }
    // stage dims
    std::vector<int> sd(5), sn(5);
    int dcur = 1024;
    for (int s = 0; s < 5; ++s) {
        // in.weight is [dout, din]: dout = size/din
        int dout = (int)w_.at("a.gen.wav.stage." + std::to_string(s) + ".in.weight").size() / dcur;
        sd[s] = dout;
        dcur = (s + 1 < 5) ? dout / 2 : dout;  // patch-upsampling halves channels
    }
    std::vector<std::vector<std::vector<float>>> kst(5), vst(5);
    for (int s = 0; s < 5; ++s) {
        kst[s].resize(stage_layers_[s]);
        vst[s].resize(stage_layers_[s]);
        for (int il = 0; il < stage_layers_[s]; ++il) {
            int d = sd[s];
            int Ww = C::stage_ctx[s];
            kst[s][il].assign((size_t)d * (Ww - 1), 0.f);
            vst[s][il].assign((size_t)d * (Ww - 1), 0.f);
        }
    }
    ZacIstft istft;
    istft.init(mixer_, resample_, fir_kernel_, C::rs_new, C::rs_orig);
    out->clear();
    int pos = 0;  // absolute frame position across chunks

    for (int off = 0; off < T; off += C::chunk) {
        int Tc = std::min(C::chunk, T - off);
        const int32_t* ch = &codes[off * CB];
        int sem_dim = 768;
        const float *st = W("a.gen.wav.sem.table"), *sb = W("a.gen.wav.sem.bias");
        std::vector<float> x((size_t)sem_dim * Tc), tmp((size_t)sem_dim * Tc);
        for (int t = 0; t < Tc; ++t) {
            int c0 = ch[t * CB];
            if (c0 < 0 || c0 >= V)
                c0 = 0;
            const float* r = &st[(size_t)c0 * sem_dim];
            for (int d = 0; d < sem_dim; ++d)
                x[d * Tc + t] = r[d] + sb[d];
        }
        for (int b = 0; b < n_sem_; ++b) {
            std::string p = "a.gen.wav.sem." + std::to_string(b) + ".";
            int K = (int)w_.at(p + "dw.weight").size() / sem_dim;
            convnext(x.data(), sem_dim, Tc, p, w_, K, sem_conv[b].data(), tmp.data());
            x.swap(tmp);
        }
        const int latent = 1024;
        std::vector<float> z((size_t)latent * Tc);
        {
            const float* so = W("a.gen.wav.sem.out.weight");
            for (int t = 0; t < Tc; ++t)
                for (int o = 0; o < latent; ++o) {
                    float s = W("a.gen.wav.sem.out.bias")[o];
                    for (int c = 0; c < sem_dim; ++c)
                        s += so[(size_t)o * sem_dim + c] * x[c * Tc + t];
                    z[o * Tc + t] = s;
                }
        }

        const float *rt = W("a.gen.wav.res.table"), *rb = W("a.gen.wav.res.bias");
        for (int c = 1; c < CB; ++c)
            for (int t = 0; t < Tc; ++t) {
                int q = ch[t * CB + c];
                if (q < 0)
                    continue;
                if (q >= V)
                    q = V - 1;
                int row = q + (c - 1) * V;
                for (int d = 0; d < latent; ++d)
                    z[d * Tc + t] += rt[(size_t)row * latent + d];
            }
        for (int t = 0; t < Tc; ++t)
            for (int d = 0; d < latent; ++d)
                z[d * Tc + t] += rb[d];

        int dcur2 = latent, N = Tc, cpf = 1;
        std::vector<float> cur = z;
        for (int s = 0; s < 5; ++s) {
            int base = (off)*cpf;  // absolute position for this stage's RoPE
            std::string q = "a.gen.wav.stage." + std::to_string(s) + ".";
            int dout = sd[s];
            std::vector<float> in((size_t)dout * N);
            {
                const float* iw = W(q + "in.weight");
                for (int t = 0; t < N; ++t)
                    for (int o = 0; o < dout; ++o) {
                        float s = 0;
                        for (int i = 0; i < dcur2; ++i)
                            s += iw[(size_t)o * dcur2 + i] * cur[i * N + t];
                        in[o * N + t] = s;
                    }
            }
            std::vector<float> layerin = in, layerout((size_t)dout * N);
            for (int il = 0; il < stage_layers_[s]; ++il) {
                std::string p = q + "blk." + std::to_string(il) + ".";
                moss_layer(layerin.data(), dout, N, p, w_, C::stage_ctx[s], base, kst[s][il].data(),
                           vst[s][il].data(), layerout.data());
                layerin.swap(layerout);
            }
            std::vector<float> so = layerin;
            if (w_.count(q + "out.weight")) {
                const float* ow = W(q + "out.weight");
                std::vector<float> o2((size_t)dout * N);
                for (int t = 0; t < N; ++t)
                    for (int o = 0; o < dout; ++o) {
                        float s = 0;
                        for (int i = 0; i < dout; ++i)
                            s += ow[(size_t)o * dout + i] * so[i * N + t];
                        o2[o * N + t] = s;
                    }
                so.swap(o2);
            }
            dcur2 = dout;  // channel count after this stage's out projection
            if (s + 1 < 5) {
                std::vector<float> up((size_t)(dout / 2) * (2 * N));
                for (int c = 0; c < dout; ++c)
                    for (int t = 0; t < N; ++t)
                        up[(c / 2) * (2 * N) + (2 * t + (c & 1))] = so[c * N + t];
                so.swap(up);
                dcur2 = dout / 2;
                N = 2 * N;
                cpf *= 2;
            }
            cur.swap(so);
        }
        {
            std::vector<float> htmp((size_t)dcur2 * N);
            for (int b = 0; b < n_head_; ++b) {
                std::string p = "a.gen.wav.head." + std::to_string(b) + ".";
                int K = (int)w_.at(p + "dw.weight").size() / dcur2;
                convnext(cur.data(), dcur2, N, p, w_, K, head_conv[b].data(), htmp.data());
                cur.swap(htmp);
            }
            std::vector<float> hn((size_t)dcur2 * N);
            // reference uses zonos3_layer_norm (mean-subtracted) with convnext_eps
            for (int t = 0; t < N; ++t) {
                double mean = 0;
                for (int i = 0; i < dcur2; ++i)
                    mean += cur[i * N + t];
                mean /= dcur2;
                double ss = 0;
                for (int i = 0; i < dcur2; ++i) {
                    double d = cur[i * N + t] - mean;
                    ss += d * d;
                }
                float inv = 1.f / std::sqrt((float)(ss / dcur2) + C::convnext_eps);
                for (int i = 0; i < dcur2; ++i)
                    hn[i * N + t] =
                        (float)(cur[i * N + t] - mean) * inv * W("a.gen.wav.head.norm.weight")[i] +
                        W("a.gen.wav.head.norm.bias")[i];
            }
            const int SPEC = C::n_fft0 + C::n_fft1 + 4;
            std::vector<float> spec((size_t)SPEC * N);
            const float* ow = W("a.gen.wav.head.out.weight");
            for (int t = 0; t < N; ++t)
                for (int o = 0; o < SPEC; ++o) {
                    float s = W("a.gen.wav.head.out.bias")[o];
                    for (int i = 0; i < dcur2; ++i)
                        s += ow[(size_t)o * dcur2 + i] * hn[i * N + t];
                    spec[o * N + t] = s;
                }

            // iSTFT expects frame-major [frame, row]; spec is [row, frame]
            {
                std::vector<float> spec_fm((size_t)N * SPEC);
                for (int t = 0; t < N; ++t)
                    for (int o = 0; o < SPEC; ++o)
                        spec_fm[(size_t)t * SPEC + o] = spec[(size_t)o * N + t];
                istft.push(spec_fm.data(), N, out);
            }
        }
        pos += Tc;
    }
    istft.flush(out);
    return true;
}

}  // namespace zonos3
}  // namespace tts
}  // namespace forge
