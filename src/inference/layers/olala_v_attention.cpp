#include "forge/inference/layers/olala_v_attention.h"

#ifdef USE_CUDA
#    include <cuda_runtime.h>

#    include "forge/cuda_kernels.h"
#    include "forge/cuda_olala.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "forge/inference/tensor_device_utils.h"
#include "forge/operator_matmul.h"

namespace forge {

namespace {
inline float silu_f(float x) {
    return x / (1.0f + std::exp(-x));
}

std::vector<float> to_f32_vec(const TensorPtr& t) {
    std::vector<float> v;
    if (!t)
        return v;
    auto cpu = ensure_cpu(t);
    v.resize(cpu->numel());
    if (cpu->dtype() == DataType::FP32) {
        std::memcpy(v.data(), cpu->data(), cpu->numel() * sizeof(float));
    } else {
        auto f = ops::dequantize_weight(cpu);
        auto fc = ensure_cpu(f);
        v.resize(fc->numel());
        std::memcpy(v.data(), fc->data(), fc->numel() * sizeof(float));
    }
    return v;
}
}  // namespace

TensorPtr OlalaVAttention::apply(const TensorPtr& normed, const LayerExecutionContext& lctx) {
#ifdef USE_CUDA
    if (normed->device() == DeviceType::CUDA)
        return apply_cuda(normed, lctx);
#endif
    const auto& cfg = lctx.config;
    const auto& lw = lctx.weights;
    const int seq_len = lctx.seq_len();
    const int layer_idx = lctx.layer_idx;
    const int seq_id = lctx.request.seq_id;

    const int H = cfg.num_signal_heads + cfg.num_noise_heads;  // 48
    const int Hn = cfg.num_noise_heads;                        // 12
    const int Hs = cfg.num_signal_heads;                       // 36
    const int R = cfg.tpa_rank;                                // 4
    const int Dh = cfg.head_dim;                               // 128
    const int snr = Hs / Hn;                                   // 3
    const float eps = cfg.layer_norm_eps > 0 ? cfg.layer_norm_eps : 1e-6f;
    const float gate_b = cfg.gate_bias;
    const float softcap = cfg.attn_logit_softcapping > 0 ? cfg.attn_logit_softcapping : 0.0f;
    const int G = H / Hn;

    TensorPtr wq = lw.get("wq"), wa_k = lw.get("attn_wa_k"), wb_k = lw.get("attn_wb_k");
    TensorPtr wa_v = lw.get("attn_wa_v"), wb_v = lw.get("attn_wb_v");
    TensorPtr shift_k = lw.get("attn_shift_k"), shift_v = lw.get("attn_shift_v");
    TensorPtr lambda = lw.get("attn_lambda"), gate = lw.get("attn_gate");
    TensorPtr q_norm = lw.get("attn_q_norm"), k_norm = lw.get("attn_k_norm");
    TensorPtr scaler = lw.get("attn_softmax_scaler"), wo = lw.get("wo");
    if (!wq || !wa_k || !wb_k || !wa_v || !wb_v || !shift_k || !shift_v || !lambda || !gate ||
        !q_norm || !k_norm || !scaler || !wo)
        return nullptr;

    auto nc = ensure_cpu(normed);
    const int Kdim = static_cast<int>(normed->shape()[1]);
    const float* x = static_cast<const float*>(nc->data());

    // projections via matmul_transB (handles quantized weights)
    auto proj = [&](const TensorPtr& w) {
        auto p = ops::matmul_transB(nc, w);
        auto c = ensure_cpu(p);
        return std::vector<float>(static_cast<const float*>(c->data()),
                                  static_cast<const float*>(c->data()) + c->numel());
    };
    auto Q = proj(wq);  // [L, H*Dh]
    auto Ak = proj(wa_k), Bk = proj(wb_k);
    auto Av = proj(wa_v), Bv = proj(wb_v);
    auto Sk = proj(shift_k), Sv = proj(shift_v);
    auto Lam = proj(lambda);
    auto Gt = proj(gate);
    auto qn = to_f32_vec(q_norm), kn = to_f32_vec(k_norm);
    auto sc = to_f32_vec(scaler);

    const size_t kvh = (size_t)Hn * Dh;
    // KV state (prev K/V per KV head), zero-init.
    const int64_t skey = (int64_t)seq_id * 4096 + layer_idx;
    auto& st = kv_state_[skey];
    if (st.data.size() != 2 * kvh)
        st.data.assign(2 * kvh, 0.0f);
    float* Kprev = st.data.data();
    float* Vprev = Kprev + kvh;

    // TPA K/V raw per token: K[t,hn,d] = sum_r B[t,r,d]*A[t,hn,r]/R
    auto tpa = [&](const std::vector<float>& A, const std::vector<float>& B,
                   std::vector<float>& out) {
        out.assign((size_t)seq_len * kvh, 0.0f);
        for (int t = 0; t < seq_len; ++t) {
            for (int hn = 0; hn < Hn; ++hn) {
                for (int d = 0; d < Dh; ++d) {
                    float s = 0.0f;
                    for (int rr = 0; rr < R; ++rr)
                        s += B[(size_t)t * R * Dh + rr * Dh + d] *
                             A[(size_t)t * Hn * R + hn * R + rr];
                    out[(size_t)t * kvh + hn * Dh + d] = s / (float)R;
                }
            }
        }
    };
    std::vector<float> Kraw, Vraw;
    tpa(Ak, Bk, Kraw);
    tpa(Av, Bv, Vraw);

    // QK norm on Q; Q transpose to [H,Dh] per token handled inline.
    std::vector<float> Qn((size_t)seq_len * H * Dh);
    for (int t = 0; t < seq_len; ++t)
        for (int hh = 0; hh < H; ++hh) {
            const float* q = Q.data() + ((size_t)t * H + hh) * Dh;
            double ss = 0;
            for (int d = 0; d < Dh; ++d)
                ss += (double)q[d] * q[d];
            float rs = 1.0f / std::sqrt((float)(ss / Dh) + eps);
            for (int d = 0; d < Dh; ++d)
                Qn[(size_t)t * H * Dh + hh * Dh + d] = q[d] * rs * qn[d];
        }

    // Token shift on K/V + K norm + writeback. For t>0 the "previous" K/V is
    // the preceding token's RAW K/V within this batch (t=0 uses the cached state).
    std::vector<float> Ks((size_t)seq_len * kvh), Vs((size_t)seq_len * kvh);
    for (int t = 0; t < seq_len; ++t) {
        float pmask = (t == 0) ? 0.0f : 1.0f;  // pos clamp(0,1)
        const float* kp = (t == 0) ? Kprev : Kraw.data() + (size_t)(t - 1) * kvh;
        const float* vp = (t == 0) ? Vprev : Vraw.data() + (size_t)(t - 1) * kvh;
        for (int hn = 0; hn < Hn; ++hn) {
            float ak = 1.0f / (1.0f + std::exp(-Sk[(size_t)t * Hn + hn])) * pmask;
            float av = 1.0f / (1.0f + std::exp(-Sv[(size_t)t * Hn + hn])) * pmask;
            for (int d = 0; d < Dh; ++d) {
                size_t idx = (size_t)t * kvh + hn * Dh + d;
                Ks[idx] = kp[hn * Dh + d] * ak + Kraw[idx] * (1.0f - ak);
                Vs[idx] = vp[hn * Dh + d] * av + Vraw[idx] * (1.0f - av);
            }
        }
    }
    // writeback: prev = last token's raw K/V
    std::memcpy(Kprev, Kraw.data() + (size_t)(seq_len - 1) * kvh, kvh * sizeof(float));
    std::memcpy(Vprev, Vraw.data() + (size_t)(seq_len - 1) * kvh, kvh * sizeof(float));

    if (std::getenv("OLALA_DUMP_Y")) {
        FILE* f = std::fopen("/tmp/ol_my_Kraw.bin", "wb");
        if (f) {
            fwrite(Kraw.data(), 4, Kraw.size(), f);
            fclose(f);
        }
        f = std::fopen("/tmp/ol_my_Ks.bin", "wb");
        if (f) {
            fwrite(Ks.data(), 4, Ks.size(), f);
            fclose(f);
        }
    }
    // K norm on shifted K.
    for (int t = 0; t < seq_len; ++t)
        for (int hn = 0; hn < Hn; ++hn) {
            const float* k = Ks.data() + (size_t)t * kvh + hn * Dh;
            double ss = 0;
            for (int d = 0; d < Dh; ++d)
                ss += (double)k[d] * k[d];
            float rs = 1.0f / std::sqrt((float)(ss / Dh) + eps);
            for (int d = 0; d < Dh; ++d)
                Ks[(size_t)t * kvh + hn * Dh + d] = k[d] * rs * kn[d];
        }

    // scalable softmax: Q *= scaler[h] * log(min(pos+1, wsize))
    const float wsize = 32768.0f;  // olala.attention.sliding_window; irrelevant for pos < 32768
    for (int t = 0; t < seq_len; ++t) {
        float lp = std::log(std::min((float)(t + 1), wsize));
        for (int hh = 0; hh < H; ++hh)
            for (int d = 0; d < Dh; ++d)
                Qn[(size_t)t * H * Dh + hh * Dh + d] *= lp * sc[hh];
    }

    // Causal attention with softcap, scale = 1/Dh, GQA head->kv = h/G.
    std::vector<float> attn((size_t)seq_len * H * Dh, 0.0f);
    const float kq_scale = 1.0f / (float)Dh;
    for (int t = 0; t < seq_len; ++t) {
        for (int hh = 0; hh < H; ++hh) {
            const int kvhh = hh / G;
            const float* q = Qn.data() + ((size_t)t * H + hh) * Dh;
            std::vector<float> scores(t + 1);
            for (int s = 0; s <= t; ++s) {
                const float* k = Ks.data() + ((size_t)s * Hn + kvhh) * Dh;
                float dot = 0;
                for (int d = 0; d < Dh; ++d)
                    dot += q[d] * k[d];
                dot *= kq_scale;
                if (softcap > 0)
                    dot = softcap * std::tanh(dot / softcap);
                scores[s] = dot;
            }
            float mx = *std::max_element(scores.begin(), scores.end());
            float sum = 0;
            std::vector<float> p(t + 1);
            for (int s = 0; s <= t; ++s) {
                p[s] = std::exp(scores[s] - mx);
                sum += p[s];
            }
            float* o = attn.data() + ((size_t)t * H + hh) * Dh;
            for (int s = 0; s <= t; ++s) {
                const float* v = Vs.data() + ((size_t)s * Hn + kvhh) * Dh;
                float w = p[s] / sum;
                for (int d = 0; d < Dh; ++d)
                    o[d] += w * v[d];
            }
        }
    }

    // Differential combine + gate.
    auto y = std::make_shared<Tensor>(
        DataType::FP32, std::vector<int64_t>{seq_len, (int64_t)Hs * Dh}, DeviceType::CPU);
    float* yd = static_cast<float*>(y->data());
    for (int t = 0; t < seq_len; ++t)
        for (int hn = 0; hn < Hn; ++hn) {
            const float* noise = attn.data() + ((size_t)t * H + hn * (snr + 1) + snr) * Dh;
            float l = 1.0f / (1.0f + std::exp(-Lam[(size_t)t * Hn + hn]));
            for (int kk = 0; kk < snr; ++kk) {
                const float* sig = attn.data() + ((size_t)t * H + hn * (snr + 1) + kk) * Dh;
                for (int d = 0; d < Dh; ++d) {
                    size_t oi = (size_t)t * Hs * Dh + (hn * snr + kk) * Dh + d;
                    yd[oi] = (sig[d] - noise[d] * l);
                }
            }
        }
    // gate
    for (size_t i = 0; i < (size_t)seq_len * Hs * Dh; ++i)
        yd[i] *= silu_f(Gt[i] + gate_b);

    if (std::getenv("OLALA_DUMP_Y")) {
        FILE* f = std::fopen("/tmp/ol_my_yattn.bin", "wb");
        if (f) {
            std::fwrite(yd, sizeof(float), (size_t)seq_len * Hs * Dh, f);
            std::fclose(f);
        }
    }

    return ops::matmul_transB(y, wo);
}

#ifdef USE_CUDA
namespace {
TensorPtr make_gpu_cuda(std::vector<int64_t> shape) {
    return std::make_shared<Tensor>(DataType::FP32, std::move(shape), DeviceType::CUDA);
}
}  // namespace

TensorPtr OlalaVAttention::apply_cuda(const TensorPtr& normed, const LayerExecutionContext& lctx) {
    const auto& cfg = lctx.config;
    const auto& lw = lctx.weights;
    const int seq_len = lctx.seq_len();
    const int layer_idx = lctx.layer_idx;
    const int seq_id = lctx.request.seq_id;
    const int H = cfg.num_signal_heads + cfg.num_noise_heads;
    const int Hn = cfg.num_noise_heads;
    const int Hs = cfg.num_signal_heads;
    const int R = cfg.tpa_rank;
    const int Dh = cfg.head_dim;
    const int snr = Hs / Hn;
    const int G = H / Hn;
    const float eps = cfg.layer_norm_eps > 0 ? cfg.layer_norm_eps : 1e-6f;
    const float gate_b = cfg.gate_bias;
    const float softcap = cfg.attn_logit_softcapping > 0 ? cfg.attn_logit_softcapping : 0.0f;
    cudaStream_t stream = 0;

    TensorPtr wq = lw.get("wq"), wa_k = lw.get("attn_wa_k"), wb_k = lw.get("attn_wb_k");
    TensorPtr wa_v = lw.get("attn_wa_v"), wb_v = lw.get("attn_wb_v");
    TensorPtr shift_k = lw.get("attn_shift_k"), shift_v = lw.get("attn_shift_v");
    TensorPtr lambda = lw.get("attn_lambda"), gate = lw.get("attn_gate");
    TensorPtr q_norm = lw.get("attn_q_norm"), k_norm = lw.get("attn_k_norm");
    TensorPtr scaler = lw.get("attn_softmax_scaler"), wo = lw.get("wo");
    if (!wq || !wa_k || !wb_k || !wa_v || !wb_v || !shift_k || !shift_v || !lambda || !gate ||
        !q_norm || !k_norm || !scaler || !wo)
        return nullptr;

    // ensure weights on GPU (matmul_transB requires same device)
    auto on_gpu = [&](const TensorPtr& w) {
        if (w->device() == DeviceType::CUDA)
            return w;
        auto g = std::make_shared<Tensor>(w->dtype(), w->shape(), DeviceType::CUDA);
        g->copy_from(*w);
        return g;
    };

    // 1) Projections (matmul_transB, CUDA)
    auto Q = ops::matmul_transB(normed, on_gpu(wq));     // [L, H*Dh]
    auto Ak = ops::matmul_transB(normed, on_gpu(wa_k));  // [L, Hn*R]
    auto Bk = ops::matmul_transB(normed, on_gpu(wb_k));  // [L, R*Dh]
    auto Av = ops::matmul_transB(normed, on_gpu(wa_v));
    auto Bv = ops::matmul_transB(normed, on_gpu(wb_v));
    auto Sk = ops::matmul_transB(normed, on_gpu(shift_k));  // [L, Hn]
    auto Sv = ops::matmul_transB(normed, on_gpu(shift_v));
    auto Lam = ops::matmul_transB(normed, on_gpu(lambda));  // [L, Hn]
    auto Gt = ops::matmul_transB(normed, on_gpu(gate));     // [L, Hs*Dh]

    // 2) TPA K/V expansion -> [L, Hn*Dh]
    auto Kraw = make_gpu_cuda({seq_len, (int64_t)Hn * Dh});
    auto Vraw = make_gpu_cuda({seq_len, (int64_t)Hn * Dh});
    cuda::launch_olala_tpa_expand((const float*)Ak->data(), (const float*)Bk->data(),
                                  (float*)Kraw->data(), seq_len, Hn, R, Dh, stream);
    cuda::launch_olala_tpa_expand((const float*)Av->data(), (const float*)Bv->data(),
                                  (float*)Vraw->data(), seq_len, Hn, R, Dh, stream);

    // 3) token shift. t=0 uses cached prev, t>0 uses this batch's t-1 raw.
    const size_t kvh = (size_t)Hn * Dh;
    const int64_t skey = (int64_t)seq_id * 4096 + layer_idx;
    auto& gst = kv_state_gpu_[skey];
    if (!gst)
        gst = make_gpu_cuda({2, (int64_t)kvh});
    float* Kprev = (float*)gst->data();
    float* Vprev = Kprev + kvh;
    auto Ks = make_gpu_cuda({seq_len, (int64_t)Hn * Dh});
    auto Vs = make_gpu_cuda({seq_len, (int64_t)Hn * Dh});
    cuda::launch_olala_token_shift((const float*)Kraw->data(), Kprev, (const float*)Sk->data(),
                                   (float*)Ks->data(), seq_len, Hn, Dh, stream);
    cuda::launch_olala_token_shift((const float*)Vraw->data(), Vprev, (const float*)Sv->data(),
                                   (float*)Vs->data(), seq_len, Hn, Dh, stream);
    // writeback cached prev = last token raw K/V (for next forward)
    cudaMemcpyAsync(Kprev, (const float*)Kraw->data() + (size_t)(seq_len - 1) * kvh,
                    kvh * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(Vprev, (const float*)Vraw->data() + (size_t)(seq_len - 1) * kvh,
                    kvh * sizeof(float), cudaMemcpyDeviceToDevice, stream);

    // 4) Q/K RMSNorm (per head over Dh) + weights
    auto Qn = make_gpu_cuda({seq_len, (int64_t)H * Dh});
    auto Kn = make_gpu_cuda({seq_len, (int64_t)Hn * Dh});
    auto qn_w = on_gpu(q_norm), kn_w = on_gpu(k_norm);
    cuda::launch_rms_norm((const float*)Q->data(), (const float*)qn_w->data(), (float*)Qn->data(),
                          seq_len * H, Dh, eps, stream);
    cuda::launch_rms_norm((const float*)Ks->data(), (const float*)kn_w->data(), (float*)Kn->data(),
                          seq_len * Hn, Dh, eps, stream);

    // 5) scalable softmax Q pre-scale
    auto sc_w = on_gpu(scaler);
    cuda::launch_olala_q_scale((const float*)Qn->data(), (const float*)sc_w->data(),
                               (float*)Qn->data(), seq_len, H, Dh, 32768.0f, stream);

    // 6) softcap attention
    auto attn = make_gpu_cuda({seq_len, (int64_t)H * Dh});
    cuda::launch_olala_softcap_attention((const float*)Qn->data(), (const float*)Kn->data(),
                                         (const float*)Vs->data(), (float*)attn->data(), seq_len,
                                         seq_len, H, Hn, Dh, softcap, stream);

    // 7) diff gate
    auto y = make_gpu_cuda({seq_len, (int64_t)Hs * Dh});
    cuda::launch_olala_diff_gate((const float*)attn->data(), (const float*)Lam->data(),
                                 (const float*)Gt->data(), (float*)y->data(), seq_len, Hn, snr, Dh,
                                 gate_b, stream);

    // 8) wo projection
    return ops::matmul_transB(y, on_gpu(wo));
}
#endif  // USE_CUDA
}  // namespace forge
