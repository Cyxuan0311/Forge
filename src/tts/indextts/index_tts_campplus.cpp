#include "forge/tts/indextts/index_tts_campplus.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "forge/tts/common/nn_utils.h"

namespace forge {
namespace tts {
namespace indextts {

namespace {

// Load a tensor as FP32 [row-major], preserving the raw shape from gguf-py
// (which is already PyTorch layout [out,in,...]).
std::vector<float> to_fp32(const TensorPtr& t) {
    if (!t) return {};
    const float* p = static_cast<const float*>(t->data());
    return std::vector<float>(p, p + t->numel());
}

// Fused BN+ReLU in place, channels-first [C,T].
void bn_relu_1d(float* x, int C, int T, const std::vector<float>& mean,
                const std::vector<float>& var, const std::vector<float>* gamma,
                const std::vector<float>* beta) {
    batch_norm_1d(x, C, T, mean.data(), var.data(), gamma ? gamma->data() : nullptr,
                  beta ? beta->data() : nullptr);
    relu_inplace(x, static_cast<size_t>(C) * T);
}

// Load BN stats/params for a named prefix (e.g. "xvector.tdnn.nonlinear.batchnorm").
struct BnParams {
    std::vector<float> mean, var, gamma, beta;
    bool has_gamma = false;
};
BnParams load_bn(std::unordered_map<std::string, std::vector<float>>& w,
                 const std::string& p) {
    BnParams b;
    auto gm = w.find(p + ".running_mean");
    if (gm == w.end()) return b;
    b.mean = gm->second;
    b.var = w[p + ".running_var"];
    auto g = w.find(p + ".weight");
    if (g != w.end() && !g->second.empty()) {
        b.has_gamma = true;
        b.gamma = g->second;
        // affine=False BN in PyTorch still has weight? No: affine=False has no
        // weight/bias params. If present, use them.
        auto be = w.find(p + ".bias");
        if (be != w.end()) b.beta = be->second;
    }
    return b;
}

}  // namespace

bool IndexTtsCampplus::load(GgufModel& gguf, std::string* err) {
    w_.clear();
    for (const auto& name : gguf.tensor_names()) {
        if (name.compare(0, 9, "campplus.") != 0) continue;
        auto t = gguf.get_tensor(name, DeviceType::CPU);
        if (!t) {
            if (err) *err = "campplus: failed to load " + name;
            return false;
        }
        w_[name.substr(9)] = to_fp32(t);
    }
    if (w_.empty()) {
        if (err) *err = "campplus: no campplus.* tensors";
        return false;
    }
    return true;
}

bool IndexTtsCampplus::embed(const float* feat, int frames, float* out, std::string* err) {
    (void)err;
    // ===================== head (FCM) =====================
    // x[1,T,80] -> permute -> [1,80,T] -> unsqueeze -> [1,1,80,T]
    const int C = 80, T = frames;
    std::vector<float> x(static_cast<size_t>(C) * T);
    for (int t = 0; t < T; ++t)
        std::memcpy(&x[static_cast<size_t>(t) * C], &feat[static_cast<size_t>(t) * 80],
                    80 * sizeof(float));
    // x layout is [T,80]; conv2d expects [C,H,W] = [80,T,1]? We use [C_in=1,H=80,W=T]
    // by treating fbank as a 2D image: H=80 (freq), W=T (time). Permute to NCHW.
    std::vector<float> img(static_cast<size_t>(C) * T);
    for (int f = 0; f < C; ++f)
        for (int t = 0; t < T; ++t)
            img[static_cast<size_t>(f) * T + t] = feat[static_cast<size_t>(t) * 80 + f];

    int H = C, W = T;
    // conv1: 1->32, k3, s1, p1
    {
        std::vector<float> y(static_cast<size_t>(32) * H * W);
        int ho, wo;
        conv2d(img.data(), 1, H, W, w_["head.conv1.weight"].data(), nullptr, 32, 3, 3,
               1, 1, 1, 1, y.data(), ho, wo);
        auto bn = load_bn(w_, "head.bn1");
        batch_norm_2d(y.data(), 1, 32, H, W, bn.mean.data(), bn.var.data(),
                      bn.has_gamma ? bn.gamma.data() : nullptr,
                      bn.has_gamma ? bn.beta.data() : nullptr);
        relu_inplace(y.data(), y.size());
        img.swap(y);
    }
    // BasicResBlock layers: layer1.0/1, layer2.0/1 (stride (2,1) first of each pair)
    auto resblock = [&](const std::string& p, int sh) {
        const int Cin = 32;
        std::vector<float> out(static_cast<size_t>(Cin) * H * W);
        int ho, wo;
        conv2d(img.data(), Cin, H, W, w_[p + ".conv1.weight"].data(), nullptr, 32,
               3, 3, sh, 1, 1, 1, out.data(), ho, wo);
        auto bn1 = load_bn(w_, p + ".bn1");
        batch_norm_2d(out.data(), 1, 32, ho, wo, bn1.mean.data(), bn1.var.data(),
                      bn1.has_gamma ? bn1.gamma.data() : nullptr,
                      bn1.has_gamma ? bn1.beta.data() : nullptr);
        relu_inplace(out.data(), out.size());
        std::vector<float> out2(static_cast<size_t>(32) * ho * wo);
        conv2d(out.data(), 32, ho, wo, w_[p + ".conv2.weight"].data(), nullptr, 32,
               3, 3, 1, 1, 1, 1, out2.data(), ho, wo);
        auto bn2 = load_bn(w_, p + ".bn2");
        batch_norm_2d(out2.data(), 1, 32, ho, wo, bn2.mean.data(), bn2.var.data(),
                      bn2.has_gamma ? bn2.gamma.data() : nullptr,
                      bn2.has_gamma ? bn2.beta.data() : nullptr);
        // shortcut: stride=1 blocks are identity; stride=2 use 1x1 conv+BN.
        const std::string scw = p + ".shortcut.0.weight";
        if (w_.count(scw)) {
            std::vector<float> sc(static_cast<size_t>(32) * ho * wo);
            conv2d(img.data(), Cin, H, W, w_[scw].data(), nullptr, 32,
                   1, 1, sh, 1, 0, 0, sc.data(), ho, wo);
            auto bn3 = load_bn(w_, p + ".shortcut.1");
            batch_norm_2d(sc.data(), 1, 32, ho, wo, bn3.mean.data(), bn3.var.data(),
                          bn3.has_gamma ? bn3.gamma.data() : nullptr,
                          bn3.has_gamma ? bn3.beta.data() : nullptr);
            for (size_t i = 0; i < out2.size(); ++i) out2[i] += sc[i];
        } else {
            // identity shortcut (stride=1, same channels)
            for (size_t i = 0; i < out2.size(); ++i) out2[i] += img[i];
        }
        relu_inplace(out2.data(), out2.size());
        img.swap(out2);
        H = ho; W = wo;
    };
    resblock("head.layer1.0", 2);
    resblock("head.layer1.1", 1);
    resblock("head.layer2.0", 2);
    resblock("head.layer2.1", 1);
    // conv2: 32->32 k3 stride (2,1) pad 1, BN+ReLU
    {
        std::vector<float> y(static_cast<size_t>(32) * ((H + 0) / 2) * W);
        int ho, wo;
        conv2d(img.data(), 32, H, W, w_["head.conv2.weight"].data(), nullptr, 32,
               3, 3, 2, 1, 1, 1, y.data(), ho, wo);
        auto bn = load_bn(w_, "head.bn2");
        batch_norm_2d(y.data(), 1, 32, ho, wo, bn.mean.data(), bn.var.data(),
                      bn.has_gamma ? bn.gamma.data() : nullptr,
                      bn.has_gamma ? bn.beta.data() : nullptr);
        relu_inplace(y.data(), y.size());
        img.swap(y);
        H = ho; W = wo;
    }
    // reshape [N,C*H',W'] => channels = 32*H (H should be 10), time = W
    const int head_ch = 32 * H;
    // img layout [32,H,W] contiguous; reshape to [head_ch, W]
    std::vector<float> cx = img;  // already [C*H, W] contiguous if C outer

    // ===================== xvector =====================
    // tdnn: Conv1d(head_ch->128, k5, s2, pad2) + BN+ReLU
    {
        int to;
        std::vector<float> y(static_cast<size_t>(128) * ((W + 4 - 5) / 2 + 1));
        conv1d(cx.data(), head_ch, W, w_["xvector.tdnn.linear.weight"].data(), nullptr,
               128, 5, 2, 2, 1, 1, y.data(), to);
        auto bn = load_bn(w_, "xvector.tdnn.nonlinear.batchnorm");
        bn_relu_1d(y.data(), 128, to, bn.mean, bn.var,
                   bn.has_gamma ? &bn.gamma : nullptr, bn.has_gamma ? &bn.beta : nullptr);
        cx.swap(y); W = to;
    }

    // Dense blocks with CAMLayer. Channel progression: 128 -> (+12*32=512) -> transit 256
    // -> (+24*32=1024) -> transit 512 -> (+16*32=1024) -> transit 512.
    const int block_layers[3] = {12, 24, 16};
    const int block_dilation[3] = {1, 2, 2};
    int Cch = 128;
    for (int b = 0; b < 3; ++b) {
        for (int l = 1; l <= block_layers[b]; ++l) {
            const std::string p = "xvector.block" + std::to_string(b + 1) +
                                  ".tdnnd" + std::to_string(l) + ".";
            const int in_ch = Cch, bn_ch = 128, out_ch = 32;
            // nonlinear1 (BN+ReLU over in_ch), linear1 Conv1d(in_ch->bn_ch,k1)
            std::vector<float> a(cx);
            {
                auto bn = load_bn(w_, p + "nonlinear1.batchnorm");
                bn_relu_1d(a.data(), in_ch, W, bn.mean, bn.var,
                           bn.has_gamma ? &bn.gamma : nullptr,
                           bn.has_gamma ? &bn.beta : nullptr);
            }
            std::vector<float> z(static_cast<size_t>(bn_ch) * W);
            {
                int to;
                conv1d(a.data(), in_ch, W, w_[p + "linear1.weight"].data(), nullptr,
                       bn_ch, 1, 1, 0, 1, 1, z.data(), to);
            }
            // nonlinear2 (BN+ReLU over bn_ch)
            {
                auto bn = load_bn(w_, p + "nonlinear2.batchnorm");
                bn_relu_1d(z.data(), bn_ch, W, bn.mean, bn.var,
                           bn.has_gamma ? &bn.gamma : nullptr,
                           bn.has_gamma ? &bn.beta : nullptr);
            }
            // CAMLayer: linear_local + context gating
            const int dil = block_dilation[b], k = 3, pad = dil;
            std::vector<float> y(static_cast<size_t>(out_ch) * W);
            {
                int to;
                conv1d(z.data(), bn_ch, W, w_[p + "cam_layer.linear_local.weight"].data(),
                       nullptr, out_ch, k, 1, pad, dil, 1, y.data(), to);
            }
            {
                // context = mean over T + segment avg pool (seg_len=100, ceil mode)
                std::vector<float> ctx(static_cast<size_t>(bn_ch) * W);
                for (int c = 0; c < bn_ch; ++c) {
                    const float* row = &z[static_cast<size_t>(c) * W];
                    float mean = 0.0f;
                    for (int t = 0; t < W; ++t) mean += row[t];
                    mean /= W;
                    int nseg = (W + 99) / 100;
                    for (int s = 0; s < nseg; ++s) {
                        float sm = 0.0f;
                        int cnt = 0;
                        for (int t = s * 100; t < std::min(W, (s + 1) * 100); ++t) {
                            sm += row[t]; ++cnt;
                        }
                        float av = cnt ? sm / cnt : 0.0f;
                        for (int t = s * 100; t < std::min(W, (s + 1) * 100); ++t)
                            ctx[static_cast<size_t>(c) * W + t] = mean + av;
                    }
                }
                // linear1: bn_ch -> bn_ch/2, relu; linear2: -> out_ch, sigmoid
                int to;
                std::vector<float> h(static_cast<size_t>(bn_ch / 2) * W);
                conv1d(ctx.data(), bn_ch, W, w_[p + "cam_layer.linear1.weight"].data(),
                       w_[p + "cam_layer.linear1.bias"].data(), bn_ch / 2, 1, 1, 0, 1, 1,
                       h.data(), to);
                relu_inplace(h.data(), h.size());
                std::vector<float> m(static_cast<size_t>(out_ch) * W);
                conv1d(h.data(), bn_ch / 2, W, w_[p + "cam_layer.linear2.weight"].data(),
                       w_[p + "cam_layer.linear2.bias"].data(), out_ch, 1, 1, 0, 1, 1,
                       m.data(), to);
                for (size_t i = 0; i < m.size(); ++i) m[i] = 1.0f / (1.0f + std::exp(-m[i]));
                for (size_t i = 0; i < y.size(); ++i) y[i] *= m[i];
            }
            // concat [cx( in_ch), y(32) ] along channels
            std::vector<float> ncx(static_cast<size_t>(in_ch + out_ch) * W);
            std::memcpy(ncx.data(), cx.data(), static_cast<size_t>(in_ch) * W * sizeof(float));
            std::memcpy(ncx.data() + static_cast<size_t>(in_ch) * W, y.data(),
                        static_cast<size_t>(out_ch) * W * sizeof(float));
            cx.swap(ncx);
            Cch += out_ch;
        }
        // Transit: BN+ReLU then Conv1d(1x1) Cch -> Cch/2
        {
            auto bn = load_bn(w_, "xvector.transit" + std::to_string(b + 1) +
                                      ".nonlinear.batchnorm");
            bn_relu_1d(cx.data(), Cch, W, bn.mean, bn.var,
                       bn.has_gamma ? &bn.gamma : nullptr,
                       bn.has_gamma ? &bn.beta : nullptr);
            int to;
            std::vector<float> y(static_cast<size_t>(Cch / 2) * W);
            conv1d(cx.data(), Cch, W,
                   w_["xvector.transit" + std::to_string(b + 1) + ".linear.weight"].data(),
                   nullptr, Cch / 2, 1, 1, 0, 1, 1, y.data(), to);
            cx.swap(y);
            Cch /= 2;
        }
    }
    // out_nonlinear: BN+ReLU (affine? has weight)
    {
        auto bn = load_bn(w_, "xvector.out_nonlinear.batchnorm");
        bn_relu_1d(cx.data(), Cch, W, bn.mean, bn.var,
                   bn.has_gamma ? &bn.gamma : nullptr,
                   bn.has_gamma ? &bn.beta : nullptr);
    }
    // StatsPool: mean and unbiased std over T => [2*Cch]
    std::vector<float> stats(static_cast<size_t>(2) * Cch);
    for (int c = 0; c < Cch; ++c) {
        const float* row = &cx[static_cast<size_t>(c) * W];
        float m = 0.0f;
        for (int t = 0; t < W; ++t) m += row[t];
        m /= W;
        float v = 0.0f;
        for (int t = 0; t < W; ++t) v += (row[t] - m) * (row[t] - m);
        v /= std::max(1, W - 1);
        stats[c] = m;
        stats[Cch + c] = std::sqrt(v);  // statistics_pooling: x.std(unbiased=True)
    }
    // Dense: Linear(2*Cch -> 192, bias=False) + BN(affine=False)
    {
        std::vector<float> y(192);
        // DenseLayer.linear.weight [192, 1024] PyTorch layout
        const auto& w = w_["xvector.dense.linear.weight"];
        for (int o = 0; o < 192; ++o) {
            const float* row = &w[static_cast<size_t>(o) * (2 * Cch)];
            float s = 0.0f;
            for (int i = 0; i < 2 * Cch; ++i) s += row[i] * stats[i];
            y[o] = s;
        }
        auto bn = load_bn(w_, "xvector.dense.nonlinear.batchnorm");
        batch_norm_1d(y.data(), 192, 1, bn.mean.data(), bn.var.data(), nullptr, nullptr);
        std::memcpy(out, y.data(), 192 * sizeof(float));
    }
    return true;
}

}  // namespace indextts
}  // namespace tts
}  // namespace forge
