#include "forge/tts/s2pro/s2pro_codec_gpu.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#ifdef USE_CUDA
#    include <cuda_runtime.h>

#    include "forge/cuda_kernels.h"
#    include "forge/operator_embedding.h"
#    include "forge/operator_matmul.h"
#    include "forge/tts/s2pro/s2pro_gpu_kernels.h"
#endif

#include "forge/gguf_model.h"
#include "forge/tensor.h"
#include "forge/tts/common/nn_utils.h"

namespace forge {
namespace tts {
namespace s2pro {

namespace {
inline TensorPtr g2(int64_t r, int64_t c) {
    return std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{r, c}, DeviceType::CUDA);
}
inline TensorPtr gi(int64_t n) {
    return std::make_shared<Tensor>(DataType::INT32, std::vector<int64_t>{n}, DeviceType::CUDA);
}
inline TensorPtr gf(int64_t n) {
    return std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{n}, DeviceType::CUDA);
}
inline int extra_pad(int L, int K, int st, int pt) {
    double nf = (double)(L - K + pt) / st + 1.0;
    return (int)((long)(std::ceil(nf) - 1) * st + (K - pt) - L);
}
}  // namespace

TensorPtr S2ProCodecGPU::view2d(const TensorPtr& t, int rows, int cols) {
    return std::make_shared<Tensor>(Tensor::from_buffer(
        t->data(), DataType::FP16, std::vector<int64_t>{rows, cols}, DeviceType::CUDA, false));
}

bool S2ProCodecGPU::load(GgufModel& model, const S2ProConfig& cfg, std::string* err) {
#ifndef USE_CUDA
    if (err)
        *err = "s2pro GPU codec: not built with CUDA";
    return false;
#else
    sample_rate_ = cfg.sample_rate;
    latent_dim_ = cfg.latent_dim;
    auto f16w = [&](const std::string& n) { return model.get_tensor(n, DeviceType::CUDA); };
    auto f32w = [&](const std::string& n) -> TensorPtr {
        auto t = model.get_tensor(n, DeviceType::CPU);
        if (!t)
            return nullptr;
        auto f = load_weight_f32(t);
        auto g = gf((int64_t)f.size());
        if (!f.empty())
            cudaMemcpy(g->data(), f.data(), f.size() * 4, cudaMemcpyHostToDevice);
        return g;
    };
    auto od = [&](const TensorPtr& t) { return t ? (int)t->shape()[0] : 0; };

    vq_.resize(1 + cfg.quantizer_residual_codebooks);
    auto lb = [&](const std::string& pre, VQBook& b) -> bool {
        std::string k = pre + ".codebook.weight";
        auto t = model.get_tensor(k, DeviceType::CPU);
        if (!t)
            return false;
        auto s = model.get_tensor_shape(k);
        b.size = (int)s[0];
        b.dim = (int)s[1];
        b.cb = f16w(k);
        b.op = f16w(pre + ".out_proj.weight");
        b.ob = f32w(pre + ".out_proj.bias");
        return true;
    };
    if (!lb("c.quantizer.semantic_quantizer.quantizers.0", vq_[0])) {
        if (err)
            *err = "s2pro GPU codec: missing VQ";
        return false;
    }
    for (int i = 0; i < cfg.quantizer_residual_codebooks; ++i)
        if (!lb("c.quantizer.quantizer.quantizers." + std::to_string(i), vq_[i + 1]))
            return false;

    for (int i = 0; i < 8; ++i) {
        std::string s = "c.quantizer.post_module.layers." + std::to_string(i);
        TLayer L;
        L.wqkv = f16w(s + ".attention.wqkv.weight");
        L.wo = f16w(s + ".attention.wo.weight");
        L.w1 = f16w(s + ".feed_forward.w1.weight");
        L.w2 = f16w(s + ".feed_forward.w2.weight");
        L.w3 = f16w(s + ".feed_forward.w3.weight");
        L.attn_norm = f32w(s + ".attention_norm.weight");
        L.ffn_norm = f32w(s + ".ffn_norm.weight");
        L.attn_gamma = f32w(s + ".attention_layer_scale.gamma");
        L.ffn_gamma = f32w(s + ".ffn_layer_scale.gamma");
        L.ff = od(L.w1);
        post_.push_back(std::move(L));
    }
    post_norm_ = f32w("c.quantizer.post_module.norm.weight");

    up_.resize(cfg.quantizer_downsample_factor.size());
    for (size_t idx = 0; idx < up_.size(); ++idx) {
        std::string pre = "c.quantizer.upsample." + std::to_string((int)idx) + ".";
        UpStage& u = up_[idx];
        auto s = model.get_tensor_shape(pre + "0.conv.weight");
        u.conv.ic = (int)s[0];
        u.conv.oc = (int)s[1];
        u.conv.k = (int)s[2];
        u.conv.w = f16w(pre + "0.conv.weight");
        u.conv.b = f32w(pre + "0.conv.bias");
        auto dsh = model.get_tensor_shape(pre + "1.dwconv.conv.weight");
        u.cn.dw_ch = (int)dsh[0];
        u.cn.dw_k = (int)dsh[2];
        u.cn.dw_w = f16w(pre + "1.dwconv.conv.weight");
        u.cn.dw_b = f32w(pre + "1.dwconv.conv.bias");
        u.cn.norm_w = f32w(pre + "1.norm.weight");
        u.cn.norm_b = f32w(pre + "1.norm.bias");
        u.cn.pw1_w = f16w(pre + "1.pwconv1.weight");
        u.cn.pw1_b = f32w(pre + "1.pwconv1.bias");
        u.cn.pw2_w = f16w(pre + "1.pwconv2.weight");
        u.cn.pw2_b = f32w(pre + "1.pwconv2.bias");
        u.cn.gamma = f32w(pre + "1.gamma");
        u.cn.pw1_out = od(u.cn.pw1_w);
    }

    {
        auto s = model.get_tensor_shape("c.decoder.model.0.conv.weight");
        dec_init_.oc = (int)s[0];
        dec_init_.ic = (int)s[1];
        dec_init_.k = (int)s[2];
        dec_init_.w = f16w("c.decoder.model.0.conv.weight");
        dec_init_.b = f32w("c.decoder.model.0.conv.bias");
    }
    dec_blocks_.resize(cfg.decoder_rates.size());
    for (size_t s = 0; s < cfg.decoder_rates.size(); ++s) {
        std::string pre = "c.decoder.model." + std::to_string((int)s + 1);
        DecBlock& b = dec_blocks_[s];
        b.a0 = f32w(pre + ".block.0.alpha");
        auto cs = model.get_tensor_shape(pre + ".block.1.conv.weight");
        b.ct.ic = (int)cs[0];
        b.ct.oc = (int)cs[1];
        b.ct.k = (int)cs[2];
        b.ct.w = f16w(pre + ".block.1.conv.weight");
        b.ct.b = f32w(pre + ".block.1.conv.bias");
        b.stride = cfg.decoder_rates[s];
        auto lr = [&](int ri, ResUnit& r) {
            std::string p = pre + ".block." + std::to_string(ri);
            r.a0 = f32w(p + ".block.0.alpha");
            auto a = model.get_tensor_shape(p + ".block.1.conv.weight");
            r.c1.oc = (int)a[0];
            r.c1.ic = (int)a[1];
            r.c1.k = (int)a[2];
            r.c1.w = f16w(p + ".block.1.conv.weight");
            r.c1.b = f32w(p + ".block.1.conv.bias");
            r.a2 = f32w(p + ".block.2.alpha");
            auto d = model.get_tensor_shape(p + ".block.3.conv.weight");
            r.c3.oc = (int)d[0];
            r.c3.ic = (int)d[1];
            r.c3.k = (int)d[2];
            r.c3.w = f16w(p + ".block.3.conv.weight");
            r.c3.b = f32w(p + ".block.3.conv.bias");
        };
        lr(2, b.r2);
        lr(3, b.r3);
        lr(4, b.r4);
    }
    dec_tail_alpha_ = f32w("c.decoder.model.5.alpha");
    {
        auto s = model.get_tensor_shape("c.decoder.model.6.conv.weight");
        dec_tail_k_ = (int)s[s.size() - 1];
        dec_tail_w_ = f16w("c.decoder.model.6.conv.weight");
        dec_tail_b_ = f32w("c.decoder.model.6.conv.bias");
    }
    supported_ = true;
    return true;
#endif
}

#ifdef USE_CUDA
TensorPtr S2ProCodecGPU::conv1d(const TensorPtr& x, int seq, int C, const Conv& w, int stride,
                                int dil, int groups, int& outlen) {
    int K = w.k, OC = w.oc;
    int eff = (K - 1) * dil + 1, pad = eff - stride, extra = extra_pad(seq, eff, stride, pad);
    outlen = (seq + pad + extra - eff) / stride + 1;
    auto cols = g2(outlen, C * K);
    gpu::conv_im2col((const float*)x->data(), (float*)cols->data(), seq, C, K, outlen, stride, dil,
                     pad);
    auto w2 = view2d(w.w, OC, C * K);
    auto y = ops::matmul_transB(cols, w2);
    gpu::bias_broadcast_add((float*)y->data(), (const float*)w.b->data(), outlen, OC);
    (void)groups;
    return y;
}
TensorPtr S2ProCodecGPU::convT(const TensorPtr& x, int seq, int Cin, const Conv& w, int stride,
                               int crop, int& outlen) {
    int Cout = w.oc, K = w.k, full = (seq - 1) * stride + K;
    outlen = full - crop;
    auto y = g2(outlen, Cout);
    cudaMemset(y->data(), 0, y->nbytes());
    for (int kk = 0; kk < K; ++kk) {
        auto wkk = std::make_shared<Tensor>(DataType::FP16, std::vector<int64_t>{Cout, Cin},
                                            DeviceType::CUDA);
        gpu::convt_weight_slice((const uint16_t*)w.w->data(), (uint16_t*)wkk->data(), Cin, Cout, K,
                                kk);
        auto contrib = ops::matmul_transB(x, wkk);
        gpu::convT_scatter((const float*)contrib->data(), (float*)y->data(), seq, Cout, stride, kk,
                           outlen);
    }
    gpu::bias_broadcast_add((float*)y->data(), (const float*)w.b->data(), outlen, Cout);
    return y;
}
TensorPtr S2ProCodecGPU::transformer(const TensorPtr& x, int seq, int dim,
                                     const std::vector<TLayer>& layers, const TensorPtr& norm,
                                     int hd, int nh, int nkv, float base, float eps, int window) {
    auto cur = x;
    (void)window;
    for (const TLayer& L : layers) {
        auto xn = g2(seq, dim);
        cuda::launch_rms_norm((const float*)cur->data(), (const float*)L.attn_norm->data(),
                              (float*)xn->data(), seq, dim, eps);
        auto qkv = ops::matmul_transB(xn, L.wqkv);
        int row = (int)qkv->shape()[1];
        int qs = nh * hd, kvs = nkv * hd;
        auto q = g2(seq, qs), k = g2(seq, kvs), v = g2(seq, kvs);
        for (int t = 0; t < seq; ++t) {
            const float* b = (const float*)qkv->data() + (size_t)t * row;
            cudaMemcpy((char*)q->data() + (size_t)t * qs * 4, b, qs * 4, cudaMemcpyDeviceToDevice);
            cudaMemcpy((char*)k->data() + (size_t)t * kvs * 4, b + qs, kvs * 4,
                       cudaMemcpyDeviceToDevice);
            cudaMemcpy((char*)v->data() + (size_t)t * kvs * 4, b + qs + kvs, kvs * 4,
                       cudaMemcpyDeviceToDevice);
        }
        auto qr = g2(seq, qs), kr = g2(seq, kvs);
        gpu::rope_normal((const float*)q->data(), (float*)qr->data(), seq, nh, hd, 0, base);
        gpu::rope_normal((const float*)k->data(), (float*)kr->data(), seq, nkv, hd, 0, base);
        auto attn = g2(seq, qs);
        cuda::launch_flash_attention_gqa((const float*)qr->data(), (const float*)kr->data(),
                                         (const float*)v->data(), (float*)attn->data(), seq, seq,
                                         nh, nkv, hd, nullptr, true);
        auto ao = ops::matmul_transB(attn, L.wo);
        gpu::mul_channels((const float*)ao->data(), (const float*)L.attn_gamma->data(),
                          (float*)ao->data(), seq, dim);
        cuda::launch_scale_accumulate((const float*)ao->data(), (float*)cur->data(), 1.0f,
                                      (int)cur->numel());
        auto hn = g2(seq, dim);
        cuda::launch_rms_norm((const float*)cur->data(), (const float*)L.ffn_norm->data(),
                              (float*)hn->data(), seq, dim, eps);
        auto g = ops::matmul_transB(hn, L.w1), u = ops::matmul_transB(hn, L.w3);
        auto gu = g2(seq, L.ff);
        cuda::launch_silu_multiply((const float*)g->data(), (const float*)u->data(),
                                   (float*)gu->data(), (int)g->numel());
        auto fo = ops::matmul_transB(gu, L.w2);
        gpu::mul_channels((const float*)fo->data(), (const float*)L.ffn_gamma->data(),
                          (float*)fo->data(), seq, dim);
        cuda::launch_scale_accumulate((const float*)fo->data(), (float*)cur->data(), 1.0f,
                                      (int)cur->numel());
    }
    auto out = g2(seq, dim);
    cuda::launch_rms_norm((const float*)cur->data(), (const float*)norm->data(),
                          (float*)out->data(), seq, dim, eps);
    return out;
}
TensorPtr S2ProCodecGPU::convnext(const TensorPtr& x, int seq, int C, const ConvNeXt& cn) {
    int K = cn.dw_k, pad = K - 1, extra = extra_pad(seq, K, 1, pad);
    int ol = (seq + pad + extra - K) + 1;
    // depthwise conv: weight data (C,1,K) -> view [C,K] contiguous
    auto dw2 = std::make_shared<Tensor>(Tensor::from_buffer(
        cn.dw_w->data(), DataType::FP16, std::vector<int64_t>{C, K}, DeviceType::CUDA, false));
    auto dwout = g2(ol, C);
    gpu::depthwise_conv1d((const float*)x->data(), (const uint16_t*)dw2->data(),
                          (float*)dwout->data(), seq, C, K, ol, 1, 1, pad);
    gpu::bias_broadcast_add((float*)dwout->data(), (const float*)cn.dw_b->data(), ol, C);
    cuda::launch_layer_norm((const float*)dwout->data(), (const float*)cn.norm_w->data(),
                            (const float*)cn.norm_b->data(), (float*)dwout->data(), ol, C, 1e-6f);
    auto p1 = ops::matmul_transB(dwout, cn.pw1_w);
    gpu::bias_broadcast_add((float*)p1->data(), (const float*)cn.pw1_b->data(), ol, cn.pw1_out);
    cuda::launch_gelu((const float*)p1->data(), (float*)p1->data(), (int)p1->numel());
    auto p2 = ops::matmul_transB(p1, cn.pw2_w);
    gpu::bias_broadcast_add((float*)p2->data(), (const float*)cn.pw2_b->data(), ol, C);
    gpu::mul_channels((const float*)p2->data(), (const float*)cn.gamma->data(), (float*)p2->data(),
                      ol, C);
    cuda::launch_scale_accumulate((const float*)p2->data(), (float*)x->data(), 1.0f,
                                  (int)x->numel());
    return x;
}
TensorPtr S2ProCodecGPU::resunit(const TensorPtr& x, int seq, int C, const ResUnit& r, int dil) {
    auto y = g2(seq, C);
    gpu::snake_act((const float*)x->data(), (const float*)r.a0->data(), (float*)y->data(), seq, C);
    int l1;
    auto c1 = conv1d(y, seq, C, r.c1, 1, dil, 1, l1);
    gpu::snake_act((const float*)c1->data(), (const float*)r.a2->data(), (float*)c1->data(), l1, C);
    int l3;
    auto c3 = conv1d(c1, l1, C, r.c3, 1, 1, 1, l3);
    cuda::launch_scale_accumulate((const float*)c3->data(), (float*)x->data(), 1.0f,
                                  (int)x->numel());
    return x;
}
#endif

bool S2ProCodecGPU::decode(const int32_t* codes, int n_frames, std::vector<float>* out,
                           std::string* err) {
#ifndef USE_CUDA
    return false;
#else
    int nf = n_frames;
    auto z = g2(nf, latent_dim_);
    cudaMemset(z->data(), 0, z->nbytes());
    for (size_t b = 0; b < vq_.size(); ++b) {
        auto& bk = vq_[b];
        std::vector<int32_t> ids(nf);
        for (int t = 0; t < nf; ++t) {
            int c = codes[b * nf + t];
            if (c < 0)
                c = 0;
            if (c >= bk.size)
                c = bk.size - 1;
            ids[t] = c;
        }
        auto idg = gi(nf);
        cudaMemcpy(idg->data(), ids.data(), nf * 4, cudaMemcpyHostToDevice);
        auto e = ops::embedding(bk.cb, idg);
        auto op2 = view2d(bk.op, latent_dim_, bk.dim);
        auto pr = ops::matmul_transB(e, op2);
        gpu::bias_broadcast_add((float*)pr->data(), (const float*)bk.ob->data(), nf, latent_dim_);
        cuda::launch_scale_accumulate((const float*)pr->data(), (float*)z->data(), 1.0f,
                                      (int)z->numel());
    }
    int hd = 64, nh = latent_dim_ / hd;
    auto cur = transformer(z, nf, latent_dim_, post_, post_norm_, hd, nh, nh, 10000.0f, 1e-5f, 128);
    int seq = nf, C = latent_dim_;
    for (size_t ui = 0; ui < up_.size(); ++ui) {
        auto& u = up_[ui];
        int ol;
        auto y = convT(cur, seq, C, u.conv, 2, 0, ol);
        seq = ol;
        cur = convnext(y, seq, C, u.cn);
    }
    {
        int ol;
        auto y = conv1d(cur, seq, C, dec_init_, 1, 1, 1, ol);
        cur = y;
        seq = ol;
        C = dec_init_.oc;
    }
    for (auto& b : dec_blocks_) {
        gpu::snake_act((const float*)cur->data(), (const float*)b.a0->data(), (float*)cur->data(),
                       seq, C);
        int ol;
        auto y = convT(cur, seq, C, b.ct, b.stride, b.stride, ol);
        cur = y;
        seq = ol;
        C = b.ct.oc;
        cur = resunit(cur, seq, C, b.r2, 1);
        cur = resunit(cur, seq, C, b.r3, 3);
        cur = resunit(cur, seq, C, b.r4, 9);
    }
    gpu::snake_act((const float*)cur->data(), (const float*)dec_tail_alpha_->data(),
                   (float*)cur->data(), seq, C);
    // tail conv: (IC,K) F16 -> output 1 channel, causal pad K-1
    {
        int K = dec_tail_k_, pad = K - 1;
        int ol = seq;
        auto xp = g2(seq + pad, C);
        cudaMemset(xp->data(), 0, xp->nbytes());
        cudaMemcpy((char*)xp->data() + (size_t)pad * C * 4, cur->data(), (size_t)seq * C * 4,
                   cudaMemcpyDeviceToDevice);
        // weight data (OC=1? actually (IC,K)): gather into a [1, C*K] 2D view for matmul
        auto tv = std::make_shared<Tensor>(Tensor::from_buffer(dec_tail_w_->data(), DataType::FP16,
                                                               std::vector<int64_t>{1, C * K},
                                                               DeviceType::CUDA, false));
        auto cols = g2(seq, C * K);
        gpu::conv_im2col((const float*)xp->data(), (float*)cols->data(), seq + pad, C, K, seq, 1, 1,
                         0);
        auto o = ops::matmul_transB(cols, tv);  // [seq,1]
        float tail_bias = 0.0f;
        cudaMemcpy(&tail_bias, dec_tail_b_->data(), sizeof(float), cudaMemcpyDeviceToHost);
        auto tanh_out = gf(seq);
        gpu::tanh_add_bias((const float*)o->data(), tail_bias, (float*)tanh_out->data(), seq);
        out->assign(seq, 0.0f);
        cudaMemcpy(out->data(), tanh_out->data(), seq * sizeof(float), cudaMemcpyDeviceToHost);
        // add tail bias (scalar) then tanh again? reference: conv+b then tanh. Add bias before
        // tanh:
    }
    return true;
#endif
}

}  // namespace s2pro
}  // namespace tts
}  // namespace forge
