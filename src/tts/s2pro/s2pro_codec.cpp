#include "forge/tts/s2pro/s2pro_codec.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "forge/gguf_model.h"
#include "forge/tensor.h"
#include "forge/tts/common/nn_utils.h"
#include "forge/tts/s2pro/s2pro_config.h"

namespace forge {
namespace tts {
namespace s2pro {

using indextts::load_weight_f32;

namespace {

inline void gemm(const float* x, int rows, int in, const float* w, const float* b,
                 int out, float* y) {
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + (size_t)r * in;
        float* yr = y + (size_t)r * out;
        for (int o = 0; o < out; ++o) {
            const float* wr = w + (size_t)o * in;
            float s = 0.0f;
            for (int i = 0; i < in; ++i) s += xr[i] * wr[i];
            yr[o] = s + (b ? b[o] : 0.0f);
        }
    }
}
inline void rms_norm(float* x, int dim, int rows, const float* w, float eps) {
    for (int r = 0; r < rows; ++r) {
        float* xr = x + (size_t)r * dim;
        double ss = 0.0;
        for (int i = 0; i < dim; ++i) ss += (double)xr[i] * xr[i];
        float scale = 1.0f / std::sqrt((float)(ss / dim) + eps);
        for (int i = 0; i < dim; ++i) xr[i] = xr[i] * scale * w[i];
    }
}
inline void layer_norm(float* x, int dim, int rows, const float* w, const float* b, float eps) {
    for (int r = 0; r < rows; ++r) {
        float* xr = x + (size_t)r * dim;
        double s = 0.0, s2 = 0.0;
        for (int i = 0; i < dim; ++i) { s += xr[i]; s2 += (double)xr[i] * xr[i]; }
        float mean = (float)(s / dim);
        float var = (float)(s2 / dim) - mean * mean;
        float inv = 1.0f / std::sqrt(var + eps);
        for (int i = 0; i < dim; ++i) xr[i] = (xr[i] - mean) * inv * w[i] + b[i];
    }
}
inline void gelu_erf(float* x, int n) {
    for (int i = 0; i < n; ++i) x[i] = x[i] * 0.5f * (1.0f + std::erf(x[i] * 0.7071067811865476f));
}
inline void snake(float* x, int seq, int C, const std::vector<float>& alpha) {
    for (int t = 0; t < seq; ++t)
        for (int c = 0; c < C; ++c) {
            float a = alpha[c];
            float v = x[(size_t)t * C + c];
            float sn = std::sin(a * v);
            x[(size_t)t * C + c] = v + (sn * sn) / a;
        }
}
inline int extra_padding(int L, int K, int stride, int pad_total) {
    double nf = (double)(L - K + pad_total) / stride + 1.0;
    long ideal = (long)(std::ceil(nf) - 1) * stride + (K - pad_total);
    return (int)(ideal - L);
}

}  // namespace

const std::vector<float>& S2ProCodec::raw(const std::string& name) const {
    static const std::vector<float> empty;
    auto it = weights_.find(name);
    return it == weights_.end() ? empty : it->second;
}

S2ProCodec::Mat S2ProCodec::readMat(const std::string& name, const std::string& bias_name) {
    Mat m;
    m.d = raw(name);
    if (!bias_name.empty()) m.b = raw(bias_name);
    auto it = shapes_.find(name);
    if (it != shapes_.end() && it->second.size() >= 2) {
        auto& s = it->second;
        m.out = (int)s[0];  // gguf [in, out]; data (out, in)
        m.in = (int)s[1];
    }
    return m;
}

S2ProCodec::Conv S2ProCodec::readConv(const std::string& weight_name, const std::string& bias_name) {
    Conv c;
    c.d = raw(weight_name);
    c.b = raw(bias_name);
    auto it = shapes_.find(weight_name);
    if (it != shapes_.end() && it->second.size() == 3) {
        auto& s = it->second;  // data shape (OC, IC, K)
        c.oc = (int)s[0]; c.ic = (int)s[1]; c.k = (int)s[2];
    }
    return c;
}

S2ProCodec::Conv S2ProCodec::readConvT(const std::string& weight_name, const std::string& bias_name) {
    Conv c;
    c.d = raw(weight_name);  // gguf [K, Cout, Cin] -> data (Cin, Cout, K): keep as-is
    c.b = raw(bias_name);
    auto it = shapes_.find(weight_name);
    if (it != shapes_.end() && it->second.size() == 3) {
        auto& s = it->second;  // data shape (Cin, Cout, K)
        c.ic = (int)s[0]; c.oc = (int)s[1]; c.k = (int)s[2];  // oc=Cout, ic=Cin
    }
    return c;
}

bool S2ProCodec::load(GgufModel& model, const S2ProConfig& cfg, std::string* err) {
    sample_rate_ = cfg.sample_rate;
    samples_per_frame_ = cfg.frame_length;
    latent_dim_ = cfg.latent_dim;

    for (const auto& name : model.tensor_names()) {
        if (name.rfind("c.", 0) != 0) continue;
        auto t = model.get_tensor(name);
        if (!t) continue;
        auto sh = model.get_tensor_shape(name);
        shapes_[name] = std::vector<int64_t>(sh.begin(), sh.end());
        weights_[name] = load_weight_f32(t);
    }
    auto need = [&](const std::string& n) -> bool {
        if (!weights_.count(n)) { if (err) *err = "s2pro codec: missing " + n; return false; }
        return true;
    };

    // VQ books
    vq_.resize(1 + cfg.quantizer_residual_codebooks);
    auto load_book = [&](const std::string& pre, VQBook& b) -> bool {
        std::string cbk = pre + ".codebook.weight";
        if (!need(cbk)) return false;
        b.codebook = raw(cbk);
        auto& s = shapes_[cbk];  // data shape (size, dim)
        b.size = (int)s[0]; b.dim = (int)s[1];
        b.out_proj = raw(pre + ".out_proj.weight");
        b.out_bias = raw(pre + ".out_proj.bias");
        return true;
    };
    if (!load_book("c.quantizer.semantic_quantizer.quantizers.0", vq_[0])) return false;
    for (int i = 0; i < cfg.quantizer_residual_codebooks; ++i)
        if (!load_book("c.quantizer.quantizer.quantizers." + std::to_string(i), vq_[i + 1])) return false;

    // post_module transformer
    post_.head_dim = cfg.rvq_transformer_head_dim;
    post_.n_head = latent_dim_ / post_.head_dim;
    post_.n_kv = cfg.rvq_transformer_n_local_heads > 0 ? cfg.rvq_transformer_n_local_heads : post_.n_head;
    post_.rope_base = cfg.rvq_transformer_rope_base;
    post_.eps = cfg.rvq_transformer_norm_eps;
    post_.window = cfg.rvq_transformer_window_size;
    for (int i = 0; i < 8; ++i) {
        std::string s = "c.quantizer.post_module.layers." + std::to_string(i);
        if (!need(s + ".attention.wqkv.weight")) return false;
        TLayer L;
        L.wqkv = readMat(s + ".attention.wqkv.weight");
        L.wo = readMat(s + ".attention.wo.weight");
        L.w1 = readMat(s + ".feed_forward.w1.weight");
        L.w2 = readMat(s + ".feed_forward.w2.weight");
        L.w3 = readMat(s + ".feed_forward.w3.weight");
        L.attn_norm = raw(s + ".attention_norm.weight");
        L.ffn_norm = raw(s + ".ffn_norm.weight");
        L.attn_gamma = raw(s + ".attention_layer_scale.gamma");
        L.ffn_gamma = raw(s + ".ffn_layer_scale.gamma");
        post_.layers.push_back(std::move(L));
    }
    post_.norm = raw("c.quantizer.post_module.norm.weight");

    // upsample
    up_.resize(cfg.quantizer_downsample_factor.size());
    for (size_t idx = 0; idx < up_.size(); ++idx) {
        std::string pre = "c.quantizer.upsample." + std::to_string((int)idx) + ".";
        if (!need(pre + "0.conv.weight")) return false;
        UpStage& u = up_[idx];
        u.conv = readConvT(pre + "0.conv.weight", pre + "0.conv.bias");
        u.conv_b = u.conv.b;
        u.cn.dw = readConv(pre + "1.dwconv.conv.weight", pre + "1.dwconv.conv.bias");
        u.cn.groups = u.cn.dw.oc;  // depthwise: one group per output channel
        u.cn.norm_w = raw(pre + "1.norm.weight");
        u.cn.norm_b = raw(pre + "1.norm.bias");
        u.cn.pw1 = readMat(pre + "1.pwconv1.weight"); u.cn.pw1.b = raw(pre + "1.pwconv1.bias");
        u.cn.pw2 = readMat(pre + "1.pwconv2.weight"); u.cn.pw2.b = raw(pre + "1.pwconv2.bias");
        u.cn.gamma = raw(pre + "1.gamma");
    }

    // decoder init conv
    dec_init_ = readConv("c.decoder.model.0.conv.weight", "c.decoder.model.0.conv.bias");

    // decoder blocks
    dec_blocks_.resize(cfg.decoder_rates.size());
    for (size_t s = 0; s < cfg.decoder_rates.size(); ++s) {
        std::string pre = "c.decoder.model." + std::to_string((int)s + 1);
        DecBlock& b = dec_blocks_[s];
        b.a0 = raw(pre + ".block.0.alpha");
        b.ct = readConvT(pre + ".block.1.conv.weight", pre + ".block.1.conv.bias");
        b.ct_b = b.ct.b;
        b.stride = cfg.decoder_rates[s];
        auto load_res = [&](int ri, ResUnit& r) {
            std::string p = pre + ".block." + std::to_string(ri);
            r.a0 = raw(p + ".block.0.alpha");
            r.c1 = readConv(p + ".block.1.conv.weight", p + ".block.1.conv.bias");
            r.a2 = raw(p + ".block.2.alpha");
            r.c3 = readConv(p + ".block.3.conv.weight", p + ".block.3.conv.bias");
        };
        load_res(2, b.r2); load_res(3, b.r3); load_res(4, b.r4);
    }
    dec_tail_alpha_ = raw("c.decoder.model.5.alpha");
    {
        auto& s = shapes_["c.decoder.model.6.conv.weight"];  // data shape (IC, K)
        dec_tail_k_ = (int)s[s.size() - 1];
        dec_tail_w_ = raw("c.decoder.model.6.conv.weight");
        dec_tail_b_ = raw("c.decoder.model.6.conv.bias");
    }
    return true;
}

void S2ProCodec::decodeVQ(const int32_t* codes, int nf, std::vector<float>& stage) const {
    int dim = latent_dim_;
    stage.assign((size_t)nf * dim, 0.0f);
    for (size_t b = 0; b < vq_.size(); ++b) {
        const VQBook& bk = vq_[b];
        int bd = bk.dim;
        for (int t = 0; t < nf; ++t) {
            int code = codes[b * nf + t];
            if (code < 0) code = 0;
            if (code >= bk.size) code = bk.size - 1;
            const float* cb = bk.codebook.data() + (size_t)code * bd;
            for (int o = 0; o < dim; ++o) {
                const float* op = bk.out_proj.data() + (size_t)o * bd;
                float acc = bk.out_bias.empty() ? 0.0f : bk.out_bias[o];
                for (int d = 0; d < bd; ++d) acc += op[d] * cb[d];
                stage[(size_t)t * dim + o] += acc;
            }
        }
    }
}

void S2ProCodec::conv1dFwd(const float* x, int seq, int C, const Conv& w, int stride, int dil,
                           int groups, std::vector<float>& out, int& outlen) const {
    int K = w.k, OC = w.oc;
    int eff = (K - 1) * dil + 1;
    int pad = eff - stride;
    int extra = extra_padding(seq, eff, stride, pad);
    outlen = (seq + pad + extra - eff) / stride + 1;
    out.assign((size_t)outlen * OC, 0.0f);
    int ics = w.ic;             // input channels per group
    int ocs = OC / groups;      // output channels per group
    for (int gi = 0; gi < groups; ++gi) {
        for (int kk = 0; kk < K; ++kk) {
            std::vector<float> xs((size_t)outlen * ics, 0.0f);
            for (int t = 0; t < outlen; ++t) {
                int pos = t * stride + kk * dil - pad;
                if (pos >= 0 && pos < seq)
                    std::memcpy(xs.data() + (size_t)t * ics, x + (size_t)pos * C + gi * ics, ics * sizeof(float));
            }
            std::vector<float> wo((size_t)ocs * ics);
            for (int o = 0; o < ocs; ++o)
                for (int i = 0; i < ics; ++i)
                    wo[(size_t)o * ics + i] = w.d[((size_t)(gi * ocs + o) * w.ic + i) * K + kk];
            std::vector<float> acc((size_t)outlen * ocs);
            gemm(xs.data(), outlen, ics, wo.data(), nullptr, ocs, acc.data());
            for (int t = 0; t < outlen; ++t)
                for (int o = 0; o < ocs; ++o)
                    out[(size_t)t * OC + gi * ocs + o] += acc[(size_t)t * ocs + o];
        }
    }
    for (int t = 0; t < outlen; ++t)
        for (int o = 0; o < OC; ++o) out[(size_t)t * OC + o] += w.b[o];
}

void S2ProCodec::convTFwd(const float* x, int seq, int Cin, const Conv& w, int stride, int crop,
                          std::vector<float>& out, int& outlen) const {
    int Cout = w.oc, K = w.k;
    outlen = (seq - 1) * stride + K - crop;
    out.assign((size_t)outlen * Cout, 0.0f);
    for (int kk = 0; kk < K; ++kk) {
        std::vector<float> wo((size_t)Cin * Cout);  // gemm wants [out=Cout, in=Cin]
        for (int ci = 0; ci < Cin; ++ci)
            for (int co = 0; co < Cout; ++co)
                wo[(size_t)co * Cin + ci] = w.d[((size_t)ci * Cout + co) * K + kk];
        std::vector<float> contrib((size_t)seq * Cout);
        gemm(x, seq, Cin, wo.data(), nullptr, Cout, contrib.data());
        for (int t = 0; t < seq; ++t) {
            int pos = t * stride + kk;
            if (pos >= outlen) continue;
            float* dst = out.data() + (size_t)pos * Cout;
            const float* src = contrib.data() + (size_t)t * Cout;
            for (int co = 0; co < Cout; ++co) dst[co] += src[co];
        }
    }
    for (int t = 0; t < outlen; ++t)
        for (int co = 0; co < Cout; ++co) out[(size_t)t * Cout + co] += w.b[co];
}

void S2ProCodec::transformerFwd(const Transformer& t, std::vector<float>& x, int seq) const {
    int dim = (int)x.size() / seq;
    int hd = t.head_dim, nh = t.n_head, nkv = t.n_kv;
    int qs = nh * hd, kvs = nkv * hd;
    float scale = 1.0f / std::sqrt((float)hd);
    for (const TLayer& L : t.layers) {
        std::vector<float> xn = x;
        rms_norm(xn.data(), dim, seq, L.attn_norm.data(), t.eps);
        std::vector<float> qkv((size_t)seq * (qs + 2 * kvs));
        gemm(xn.data(), seq, dim, L.wqkv.d.data(), nullptr, qs + 2 * kvs, qkv.data());
        std::vector<float> q((size_t)seq * qs), k((size_t)seq * kvs), v((size_t)seq * kvs);
        for (int s = 0; s < seq; ++s) {
            const float* base = qkv.data() + (size_t)s * (qs + 2 * kvs);
            std::memcpy(q.data() + (size_t)s * qs, base, qs * sizeof(float));
            std::memcpy(k.data() + (size_t)s * kvs, base + qs, kvs * sizeof(float));
            std::memcpy(v.data() + (size_t)s * kvs, base + qs + kvs, kvs * sizeof(float));
        }
        auto rope = [&](std::vector<float>& tsr, int nheads) {
            for (int s = 0; s < seq; ++s)
                for (int h = 0; h < nheads; ++h) {
                    float* row = tsr.data() + (size_t)(s * nheads + h) * hd;
                    for (int i = 0; i < hd; i += 2) {
                        float ang = (float)s / std::pow(t.rope_base, (float)i / hd);
                        float c = std::cos(ang), sn = std::sin(ang);
                        float a = row[i], b = row[i + 1];
                        row[i] = a * c - b * sn;
                        row[i + 1] = a * sn + b * c;
                    }
                }
        };
        rope(q, nh); rope(k, nkv);
        int rep = nh / nkv;
        std::vector<float> scores((size_t)nh * seq * seq);
        for (int h = 0; h < nh; ++h) {
            int kh = h / rep;
            for (int qi = 0; qi < seq; ++qi) {
                const float* qh = q.data() + (size_t)(qi * nh + h) * hd;
                for (int ki = 0; ki <= qi; ++ki) {
                    const float* kk = k.data() + (size_t)(ki * nkv + kh) * hd;
                    float s = 0.0f;
                    for (int d = 0; d < hd; ++d) s += qh[d] * kk[d];
                    scores[((size_t)h * seq + qi) * seq + ki] = s * scale;
                }
            }
        }
        for (int h = 0; h < nh; ++h)
            for (int qi = 0; qi < seq; ++qi) {
                int min_k = t.window > 0 ? std::max(0, qi - t.window + 1) : 0;
                float* row = scores.data() + ((size_t)h * seq) * seq + (size_t)qi * seq;
                float mx = -1e30f;
                for (int ki = min_k; ki <= qi; ++ki) mx = std::max(mx, row[ki]);
                double sum = 0.0;
                for (int ki = min_k; ki <= qi; ++ki) { row[ki] = std::exp(row[ki] - mx); sum += row[ki]; }
                float inv = (float)(1.0 / sum);
                for (int ki = min_k; ki <= qi; ++ki) row[ki] *= inv;
            }
        std::vector<float> attn_cur((size_t)seq * qs, 0.0f);
        for (int qi = 0; qi < seq; ++qi)
            for (int h = 0; h < nh; ++h) {
                int kh = h / rep;
                float* dst = attn_cur.data() + (size_t)qi * qs + h * hd;
                int min_k = t.window > 0 ? std::max(0, qi - t.window + 1) : 0;
                for (int ki = min_k; ki <= qi; ++ki) {
                    float p = scores[((size_t)h * seq + qi) * seq + ki];
                    const float* vv = v.data() + (size_t)(ki * nkv + kh) * hd;
                    for (int d = 0; d < hd; ++d) dst[d] += p * vv[d];
                }
            }
        std::vector<float> attn_out((size_t)seq * dim);
        gemm(attn_cur.data(), seq, qs, L.wo.d.data(), nullptr, dim, attn_out.data());
        for (size_t i = 0; i < attn_out.size(); ++i) {
            int c = (int)(i % dim);
            x[i] += attn_out[i] * L.attn_gamma[c];
        }
        std::vector<float> hn = x;
        rms_norm(hn.data(), dim, seq, L.ffn_norm.data(), t.eps);
        std::vector<float> g((size_t)seq * L.w1.out), u((size_t)seq * L.w3.out);
        gemm(hn.data(), seq, dim, L.w1.d.data(), nullptr, L.w1.out, g.data());
        gemm(hn.data(), seq, dim, L.w3.d.data(), nullptr, L.w3.out, u.data());
        for (size_t i = 0; i < g.size(); ++i) g[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
        std::vector<float> fo((size_t)seq * dim);
        gemm(g.data(), seq, L.w1.out, L.w2.d.data(), nullptr, dim, fo.data());
        for (size_t i = 0; i < fo.size(); ++i) {
            int c = (int)(i % dim);
            x[i] += fo[i] * L.ffn_gamma[c];
        }
    }
    rms_norm(x.data(), dim, seq, post_.norm.data(), t.eps);
}

void S2ProCodec::convNeXtFwd(const ConvNeXt& cn, std::vector<float>& x, int seq, int C) const {
    std::vector<float> xin = x;  // residual: output = input + scaled pw2
    std::vector<float> y; int ol;
    conv1dFwd(x.data(), seq, C, cn.dw, 1, 1, cn.groups, y, ol);
    layer_norm(y.data(), C, ol, cn.norm_w.data(), cn.norm_b.data(), 1e-6f);
    std::vector<float> p1((size_t)ol * cn.pw1.out);
    gemm(y.data(), ol, C, cn.pw1.d.data(), cn.pw1.b.empty() ? nullptr : cn.pw1.b.data(), cn.pw1.out, p1.data());
    gelu_erf(p1.data(), (int)p1.size());
    std::vector<float> p2((size_t)ol * cn.pw2.out);
    gemm(p1.data(), ol, cn.pw1.out, cn.pw2.d.data(), cn.pw2.b.empty() ? nullptr : cn.pw2.b.data(), cn.pw2.out, p2.data());
    x = std::move(xin);
    for (size_t i = 0; i < p2.size(); ++i) {
        int c = (int)(i % C);
        x[i] += p2[i] * cn.gamma[c];
    }
}

void S2ProCodec::resUnitFwd(const ResUnit& r, std::vector<float>& x, int seq, int C, int dil) const {
    std::vector<float> xin = x;  // residual: output = input + transform(input)
    std::vector<float> y = x;
    snake(y.data(), seq, C, r.a0);
    std::vector<float> c1; int l1;
    conv1dFwd(y.data(), seq, C, r.c1, 1, dil, 1, c1, l1);
    snake(c1.data(), l1, C, r.a2);
    std::vector<float> c3; int l3;
    conv1dFwd(c1.data(), l1, C, r.c3, 1, 1, 1, c3, l3);
    x = std::move(c3);
    for (size_t i = 0; i < x.size(); ++i) x[i] += xin[i];
}

bool S2ProCodec::decode(const int32_t* codes, int n_frames, std::vector<float>* out, std::string* err) {
    if (!out || n_frames <= 0) { if (err) *err = "s2pro: bad decode args"; return false; }

    std::vector<float> z;
    decodeVQ(codes, n_frames, z);
    int seq = n_frames, C = latent_dim_;
    transformerFwd(post_, z, seq);

    for (size_t ui=0; ui<up_.size(); ++ui) {
        const UpStage& u = up_[ui];
        std::vector<float> y; int ol;
        convTFwd(z.data(), seq, C, u.conv, 2, 0, y, ol);
        seq = ol;
        convNeXtFwd(u.cn, y, seq, C);
        z = std::move(y);
    }

    {  // decoder init conv
        std::vector<float> y; int ol;
        conv1dFwd(z.data(), seq, C, dec_init_, 1, 1, 1, y, ol);
        z = std::move(y); seq = ol; C = dec_init_.oc;
    }
    // decoder blocks: snake -> convT(stride, crop=stride) -> resunit(1,3,9)
    int bidx=0;
    for (const DecBlock& b : dec_blocks_) {
        snake(z.data(), seq, C, b.a0);
        std::vector<float> y; int ol;
        convTFwd(z.data(), seq, C, b.ct, b.stride, b.stride, y, ol);
        z = std::move(y); seq = ol; C = b.ct.oc;
        resUnitFwd(b.r2, z, seq, C, 1);
        resUnitFwd(b.r3, z, seq, C, 3);
        resUnitFwd(b.r4, z, seq, C, 9);
        ++bidx;
    }
    // tail: snake(96) -> conv 96->1 (kernel K, causal pad K-1) -> tanh
    snake(z.data(), seq, C, dec_tail_alpha_);
    {
        int K = dec_tail_k_;
        int pad = K - 1;
        std::vector<float> xp((size_t)(seq + pad) * C, 0.0f);
        for (int t = 0; t < seq; ++t)
            std::memcpy(xp.data() + (size_t)(t + pad) * C, z.data() + (size_t)t * C, C * sizeof(float));
        out->assign(seq, 0.0f);
        // dec_tail_w_ data (IC=96, K): d[ic*K + kk]. Causal conv, K-1 left pad.
        for (int kk = 0; kk < K; ++kk)
            for (int t = 0; t < seq; ++t) {
                const float* xv = xp.data() + (size_t)(t + kk) * C;
                const float* wv = dec_tail_w_.data();
                float s = 0.0f;
                for (int ic = 0; ic < C; ++ic) s += xv[ic] * wv[(size_t)ic * K + kk];
                (*out)[t] += s;
            }
        for (int t = 0; t < seq; ++t) (*out)[t] = std::tanh((*out)[t] + dec_tail_b_[0]);
    }
    return true;
}

}  // namespace s2pro
}  // namespace tts
}  // namespace forge
