#include "forge/engines/inkling_engine.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <chrono>

#include "forge/operator_embedding.h"
#include "forge/operator_matmul.h"
#include "forge/operator_norm.h"
#include "forge/inference/tensor_device_utils.h"
#include "cpu/common/dequant.h"
#include "forge/quant_traits.h"
#ifdef USE_CUDA
#include <cuda_runtime.h>
#include "forge/cuda_kernels.h"
#endif

namespace forge {

namespace {

// Dequantize any tensor to a flat FP32 vector (host).
std::vector<float> to_f32(const TensorPtr& t) {
    std::vector<float> v;
    if (!t) return v;
    auto cpu = ensure_cpu(t);
    if (!cpu) return v;
    v.resize(cpu->numel());
    if (cpu->dtype() == DataType::FP32) {
        std::memcpy(v.data(), cpu->data(), cpu->numel() * sizeof(float));
    } else if (cpu->dtype() == DataType::BF16) {
        const uint16_t* b = static_cast<const uint16_t*>(cpu->data());
        for (size_t i = 0; i < cpu->numel(); ++i) {
            uint32_t u = (uint32_t)b[i] << 16;
            std::memcpy(&v[i], &u, 4);
        }
    } else if (cpu->dtype() == DataType::FP16) {
        const uint16_t* h = static_cast<const uint16_t*>(cpu->data());
        for (size_t i = 0; i < cpu->numel(); ++i) {
            uint32_t sign = (h[i] >> 15) & 1, exp = (h[i] >> 10) & 0x1f, mant = h[i] & 0x3ff;
            uint32_t u;
            if (exp == 0) u = (sign << 31) | (mant << 13);
            else if (exp == 31) u = (sign << 31) | 0x7f800000 | (mant << 13);
            else u = (sign << 31) | ((exp + 112) << 23) | (mant << 13);
            std::memcpy(&v[i], &u, 4);
        }
    } else {
        auto fn = get_dequant_row_fn(cpu->dtype());
        if (!fn) return v;
        const int64_t rows_dim = cpu->ndim() >= 2 ? cpu->shape()[cpu->ndim() - 1] : cpu->numel();
        const int K = (int)rows_dim;
        const int nrows = (int)(cpu->numel() / rows_dim);
        const uint8_t* qd = static_cast<const uint8_t*>(cpu->data());
        for (int r = 0; r < nrows; ++r)
            fn(qd, v.data() + (size_t)r * K, K, r);
    }
    return v;
}

inline float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// Fine-grained expert-GEMV timing (INK_TIMING=1).
struct ExpertTiming { double copy=0, dequant=0, matmul=0, d2h=0, alloc=0, calls=0; };
inline ExpertTiming g_et;


// Dequantize one expert slab [out, in] of a Forge 3D [n_expert, out, in] tensor.
std::vector<float> dequant_expert(const TensorPtr& t, int expert, int out, int in) {
    std::vector<float> v((size_t)out * in);
    if (!t) return v;
    auto cpu = ensure_cpu(t);
    if (!cpu) return v;
    DataType dt = cpu->dtype();
    if (dt == DataType::FP32) {
        size_t off = (size_t)expert * out * in;
        std::memcpy(v.data(), (const float*)cpu->data() + off, v.size()*sizeof(float));
        return v;
    }
    auto fn = get_dequant_row_fn(dt);
    if (!fn) return v;
    const size_t slab_bytes = compute_quantized_bytes((int64_t)out * in, dt);
    const uint8_t* qd = static_cast<const uint8_t*>(cpu->data()) + (size_t)expert * slab_bytes;
    for (int r = 0; r < out; ++r)
        fn(qd, v.data() + (size_t)r*in, in, r);
    return v;
}

// y = W * x, W stored row-major [out, in]: W[o*in + k].
void gemv_f32(const float* W, const float* x, float* y, int out, int in) {
    for (int o = 0; o < out; ++o) {
        const float* wr = W + (size_t)o * in;
        float s = 0.f;
        for (int k = 0; k < in; ++k) s += wr[k] * x[k];
        y[o] = s;
    }
}

// RMS norm of a vector, returns FP32.
void rmsnorm_vec(const float* x, float* y, int n, const float* w, float eps) {
    float ss = 0.f;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    float inv = 1.0f / std::sqrt(ss / n + eps);
    for (int i = 0; i < n; ++i) y[i] = x[i] * inv * (w ? w[i] : 1.f);
}

// L2 clip each "head" row of length hd to at most `threshold`, after per-channel scale.
void l2_clip_rows(const float* x, float* y, int n_heads, int hd, const float* scale, float threshold) {
    for (int h = 0; h < n_heads; ++h) {
        const float* xh = x + (size_t)h * hd;
        float* yh = y + (size_t)h * hd;
        float ss = 0.f;
        for (int j = 0; j < hd; ++j) {
            // scale is per-head-per-dim, Forge layout [n_head, hd]
            float v = xh[j] * (scale ? scale[(size_t)h*hd + j] : 1.f);
            yh[j] = v;
            ss += v * v;
        }
        float norm = std::sqrt(ss) + 1e-6f;
        float factor = std::min(1.0f, threshold / norm);
        for (int j = 0; j < hd; ++j) yh[j] *= factor;
    }
}

void softmax_vec(float* x, int n) {
    float mx = x[0];
    for (int i = 1; i < n; ++i) mx = std::max(mx, x[i]);
    float sum = 0.f;
    for (int i = 0; i < n; ++i) { x[i] = std::exp(x[i] - mx); sum += x[i]; }
    for (int i = 0; i < n; ++i) x[i] /= sum;
}

// llama.cpp mix(): softmax attention over block outputs + current state.
void depth_mix(const std::vector<std::vector<float>>& blocks,
               const std::vector<float>& cur,
               const std::vector<float>& query, int n_q, int n_embd,
               std::vector<std::vector<float>>& out) {
    int nb = (int)blocks.size() + 1;
    if (cur.empty() || n_q <= 0 || n_embd <= 0) return;
    std::vector<std::vector<float>> states(nb, std::vector<float>(n_embd));
    for (int i = 0; i < nb-1; ++i)
        rmsnorm_vec(blocks[i].data(), states[i].data(), n_embd, nullptr, 1e-6f);
    rmsnorm_vec(cur.data(), states[nb-1].data(), n_embd, nullptr, 1e-6f);
    out.assign(n_q, std::vector<float>(n_embd, 0.f));
    float inv_sqrt = 1.f/std::sqrt((float)n_embd);
    for (int j = 0; j < n_q; ++j) {
        const float* q = query.data() + (size_t)j*n_embd;
        std::vector<float> scores(nb); float mx=-1e30f;
        for (int i = 0; i < nb; ++i) {
            float sc=0.f; for(int k=0;k<n_embd;++k) sc+=q[k]*states[i][k];
            sc*=inv_sqrt; scores[i]=sc; if(sc>mx) mx=sc;
        }
        float sum=0.f;
        for(int i=0;i<nb;++i){ scores[i]=std::exp(scores[i]-mx); sum+=scores[i]; }
        for(int i=0;i<nb;++i){
            float p=scores[i]/sum;
            for(int k=0;k<n_embd;++k) out[j][k]+=p*states[i][k];
        }
    }
}

// causal depthwise conv: out[c] = sum_t seq[t,c]*w[t,c], seq = [state; cur].
void depthwise_conv(float* cur, const float* w, std::vector<float>& state,
                    int chans, int lcache, bool dynamic,
                    const float* dyn_w = nullptr, int head_dim = 0) {
    if (!w || lcache <= 1) return;
    std::vector<float> seq((size_t)lcache*chans, 0.f);
    for (int t = 0; t < lcache-1; ++t)
        for (int c = 0; c < chans; ++c) seq[(size_t)t*chans+c] = state[(size_t)t*chans+c];
    for (int c = 0; c < chans; ++c) seq[(size_t)(lcache-1)*chans+c] = cur[c];
    std::vector<float> out(chans, 0.f);
    std::vector<float> cur_input(chans);
    for (int c = 0; c < chans; ++c) cur_input[c] = cur[c];
    for (int t = 0; t < lcache; ++t)
        // Forge weight layout is [chans, lcache] (reversed GGUF [lcache, chans]).
        for (int c = 0; c < chans; ++c) out[c] += seq[(size_t)t*chans+c] * w[(size_t)c*lcache+t];
    // dynamic input-dependent taps (full-attention layers): tap[lag, head]
    if (dynamic && dyn_w && head_dim > 0) {
        int n_heads = chans / head_dim;
        for (int lag = 0; lag < lcache; ++lag)
            for (int c = 0; c < chans; ++c) {
                int h = c / head_dim;
                out[c] += seq[(size_t)(lcache-1-lag)*chans+c] * dyn_w[(size_t)h*lcache+lag];
            }
    }
    // llama.cpp convolve(): out = scale(cur + conv, 1/sqrt((dynamic?2:1)*n_conv+1))
    float inv = 1.0f/std::sqrt((float)((dynamic?2:1)*lcache + 1));
    for (int c = 0; c < chans; ++c) cur[c] = (cur[c] + out[c]) * inv;
    // llama.cpp build_conv_state_store(): state keeps the last (n_conv-1)
    // INPUT rows of x (past[1..] + current input), not the conv output.
    for (int t = 0; t < lcache-2; ++t)
        for (int c = 0; c < chans; ++c) state[(size_t)t*chans+c] = seq[(size_t)(t+1)*chans+c];
    for (int c = 0; c < chans; ++c) state[(size_t)(lcache-2)*chans+c] = cur_input[c];
}

static bool stored_has_arq(int p) { return p > 0; }

// llama.cpp control(): (1 - tanh(F h))*cur + tanh(G h)*msg,
// h = rms_norm([rms(cur); rms(msg)] @ D), D/G/F are rank-r gates.
void loop_control(float* cur, const std::vector<float>& msg,
                  const std::vector<float>& down, const std::vector<float>& gain,
                  const std::vector<float>& forget, int n_embd, int rank) {
    if (msg.empty() || down.empty() || gain.empty() || forget.empty()) return;
    if ((int)msg.size() < n_embd || (int)down.size() < rank*2*n_embd ||
        (int)gain.size() < n_embd*rank || (int)forget.size() < n_embd*rank) return;
    std::vector<float> h(2*n_embd);
    rmsnorm_vec(cur, h.data(), n_embd, nullptr, 1e-6f);
    rmsnorm_vec(msg.data(), h.data()+n_embd, n_embd, nullptr, 1e-6f);
    rmsnorm_vec(h.data(), h.data(), 2*n_embd, nullptr, 1e-6f);
    std::vector<float> hd(rank,0.f);
    gemv_f32(down.data(), h.data(), hd.data(), rank, 2*n_embd);
    std::vector<float> g(n_embd,0.f), f(n_embd,0.f);
    gemv_f32(gain.data(), hd.data(), g.data(), n_embd, rank);
    gemv_f32(forget.data(), hd.data(), f.data(), n_embd, rank);
    for (int i=0;i<n_embd;++i) {
        float fo=std::tanh(f[i]), ga=std::tanh(g[i]);
        cur[i] = (1.f-fo)*cur[i] + ga*msg[i];
    }
}

}  // namespace

InklingEngine::InklingEngine(Model& model, InferenceContext& ctx)
    : TransformerEngine(model, ctx) {
    if (!init_weights())
        throw std::runtime_error("InklingEngine: failed to initialize weights");
    const auto& cfg = model_.config();
    layers_.resize(cfg.num_layers);
}

bool InklingEngine::init_weights() {
    const auto& cfg = model_.config();
    if (!weights_.init(model_.weights(), cfg))
        return false;
    // Model-level weights
    weights_.token_embedding = model_.weights().get("token_embedding");
    weights_.token_embedding_fp32 = model_.weights().get("token_embedding_fp32");
    weights_.output_norm = model_.weights().get("output_norm");
    weights_.output_weight = model_.weights().get("output_weight");
    weights_.output_weight_fp32 = model_.weights().get("output_weight_fp32");
    return true;
}

void InklingEngine::reset() {
    TransformerEngine::reset();
    for (auto& s : layers_) {
        s.k_cache.clear(); s.v_cache.clear(); s.n_tokens = 0;
        s.k_conv_state.clear(); s.v_conv_state.clear();
    }
    prev_bank_.clear();
    prev_bank_last_.reset();
}

TensorPtr InklingEngine::forward_layer(const TensorPtr& hidden,
                                       const LayerExecutionContext& lctx) {
    // Single-layer entry is not used by InklingEngine's fused forward_request.
    (void)lctx;
    return hidden;
}

void InklingEngine::set_gpu_layers(int layers) {
    // Delegate to base: builds layer_devices_ (first N physical layers on GPU)
    // and moves those layers' weights to CUDA. The scalar forward loop below
    // queries layer_device_target() per visit to decide where to compute.
    n_gpu_layers_ = layers;
    TransformerEngine::set_gpu_layers(layers);
}

}  // namespace forge

namespace forge {

// Physical layer index for execution visit `il` (llama.cpp loop_layer).
static int ink_phys_layer(int il, int core_start, int core_end, int n_phys) {
    if (il < core_start) return il;
    const int n_core = core_end - core_start;
    if (il < core_start + 3 * n_core) return core_start + (il - core_start) % n_core;
    return core_start + n_core + (il - (core_start + 3 * n_core));
}

// Dequantized weights cache per physical layer (built once, reused across visits).
struct InkLayerCache {
    std::vector<float> wq, wk, wv, wo, gate, qclip, rel, relbias, relclip, sink;
    std::vector<float> kconv, vconv, postconv, ffnpostconv;
    std::vector<float> anorm, qnorm, knorm, vnorm, ffnnorm;
    std::vector<float> gate_inp, exp_b, up_exps, up_s, down_exps, down_s;
    std::vector<float> loop_down[4], loop_gain[4], loop_forget[4];
    bool ready = false;
};
static std::vector<InkLayerCache> g_cache;

TensorPtr InklingEngine::forward_request(const ForwardRequest& req) {
    const auto& cfg = model_.config();
    const int n_embd = cfg.hidden_dim;
    const int n_head = cfg.num_heads;
    const int n_kv = cfg.num_kv_heads;
    const int hd = cfg.head_dim;                 // 128
    const int n_ff = cfg.expert_feed_forward_length; // 1152
    const int n_exp = cfg.n_expert;
    const int n_used = cfg.n_expert_used;
    const int rel_len = cfg.relative_length;     // 16
    const int rel_extent = cfg.relative_extent;  // 1024
    const int lcache = cfg.shortconv_l_cache;    // 4
    const int block_size = cfg.attn_res_block_size ? cfg.attn_res_block_size : 6;
    const int core_start = cfg.loop_start, core_end = cfg.loop_end, n_core = core_end - core_start;
    const int n_phys = cfg.loop_phys_layers ? cfg.loop_phys_layers : cfg.num_layers;

    // Optional per-phase timing instrumentation (INK_TIMING=1).
    const bool do_timing = std::getenv("INK_TIMING") != nullptr;
    double t_moe_up = 0, t_moe_dn = 0, t_proj = 0, t_other = 0, t_situ = 0;
    auto now_ms = [](){ return std::chrono::duration<double,std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count(); };

    if (g_cache.size() < (size_t)n_phys) g_cache.resize(n_phys);

    // Prepare dequantized weights per physical layer (once).
    for (int p = 0; p < n_phys; ++p) {
        auto& c = g_cache[p];
        if (c.ready) continue;
        const auto& lw = weights_.layers[p];
        c.wq = to_f32(lw.get("wq")); c.wk = to_f32(lw.get("wk"));
        c.wv = to_f32(lw.get("wv")); c.wo = to_f32(lw.get("wo"));
        c.gate = to_f32(lw.get("attn_gate")); c.qclip = to_f32(lw.get("attn_q_clip"));
        c.rel = to_f32(lw.get("attn_rel")); c.relbias = to_f32(lw.get("attn_rel_bias"));
        c.relclip = to_f32(lw.get("attn_rel_clip")); c.sink = to_f32(lw.get("attn_sink_proj"));
        c.kconv = to_f32(lw.get("attn_k_conv")); c.vconv = to_f32(lw.get("attn_v_conv"));
        c.postconv = to_f32(lw.get("attn_post_conv")); c.ffnpostconv = to_f32(lw.get("ffn_post_conv"));
        c.anorm = to_f32(lw.get("attn_norm")); c.qnorm = to_f32(lw.get("attn_q_norm"));
        c.knorm = to_f32(lw.get("attn_k_norm")); c.vnorm = to_f32(lw.get("attn_v_norm"));
        c.ffnnorm = to_f32(lw.get("ffn_norm"));
        c.gate_inp = to_f32(lw.get("ffn_gate_inp")); c.exp_b = to_f32(lw.get("ffn_exp_probs_b"));
        // NOTE: expert weights (each ~2.7 GB FP32) are NOT cached — dequantized
        // on demand per MoE call and freed immediately, to avoid OOM (24 layers).
        c.up_s = to_f32(lw.get("ffn_gate_up_exps_s")); c.down_s = to_f32(lw.get("ffn_down_exps_s"));
        static const char* mods[4] = {"attn","k","v","mlp"};
        for (int m = 0; m < 4; ++m) {
            std::string pre = std::string("loop_") + mods[m] + "_";
            c.loop_down[m] = to_f32(lw.get(pre+"down"));
            c.loop_gain[m] = to_f32(lw.get(pre+"gain"));
            c.loop_forget[m] = to_f32(lw.get(pre+"forget"));
        }
        c.ready = true;
    }

    // Model-level weights (cache the two huge embedding/lm_head matrices once).
    static std::vector<float> s_emb_w, s_out_w, s_out_norm;
    if (s_emb_w.empty()) {
        s_emb_w = to_f32(weights_.token_embedding);
        s_out_w = to_f32(weights_.output_weight);
        s_out_norm = to_f32(weights_.output_norm);
    }
    const std::vector<float>& emb_w = s_emb_w;
    const std::vector<float>& out_w = s_out_w;
    const std::vector<float>& out_norm = s_out_norm;
    static std::vector<float> s_tok_norm;
    if (s_tok_norm.empty()) s_tok_norm = to_f32(model_.weights().get("token_embd_norm"));
    static std::vector<float> s_out_res_q;
    if (s_out_res_q.empty()) s_out_res_q = to_f32(model_.weights().get("output_res_query"));
    // log-scale tau for full-attention layers: 1 + alpha*log(max(1,(pos+1)/floor))
    auto tau_at = [&](int pos)->float {
        double p = (double)(pos+1)/(double)std::max(1.0f,cfg.log_scale_floor);
        if (p < 1.0) p = 1.0;
        return 1.0f + cfg.log_scale_alpha*(float)std::log(p);
    };
    const int vocab = cfg.vocab_size;

    auto inv_embed = [&](int token) -> std::vector<float> {
        std::vector<float> v(n_embd);
        if (!emb_w.empty()) std::memcpy(v.data(), emb_w.data() + (size_t)token*n_embd, n_embd*sizeof(float));
        return v;
    };


    // Device-aware projection: y = x @ W^T. Returns host FP32 vector.
    auto project = [&](const TensorPtr& w_dev, const std::vector<float>& x,
                       const std::vector<float>& w_cpu, int out_dim, int in_dim,
                       DeviceType dev, const TensorPtr& x_dev_override = nullptr) -> std::vector<float> {
        std::vector<float> y(out_dim, 0.f);
#ifdef USE_CUDA
        if (dev == DeviceType::CUDA && w_dev && w_dev->device() == DeviceType::CUDA) {
            TensorPtr xt = x_dev_override;
            if (!xt) {
                xt = std::make_shared<Tensor>(DataType::FP32,
                    std::vector<int64_t>{1, in_dim}, DeviceType::CUDA);
                cudaMemcpy(xt->data(), x.data(), in_dim*sizeof(float), cudaMemcpyHostToDevice);
            }
            auto ot = ops::matmul_transB(xt, w_dev);
            if (ot && ot->device() == DeviceType::CUDA) {
                cudaMemcpy(y.data(), ot->data(), out_dim*sizeof(float), cudaMemcpyDeviceToHost);
                return y;
            }
        }
#endif
        (void)w_dev; (void)dev;
        if (!w_cpu.empty()) gemv_f32(w_cpu.data(), x.data(), y.data(), out_dim, in_dim);
        return y;
    };

    // MoE expert GEMV on CUDA: slice one expert's quantized slab (already on
    // device), dequantize on device, then cuBLAS GEMV. Returns host FP32.
    auto expert_gemv_cuda = [&](const TensorPtr& w3d, int expert,
                                const std::vector<float>& x, int out_dim, int in_dim,
                                DataType dt, const TensorPtr& x_dev_override = nullptr) -> std::vector<float> {
        std::vector<float> y(out_dim, 0.f);
#ifdef USE_CUDA
        if (w3d) {
            auto T0 = g_et.calls==0 ? std::chrono::steady_clock::now() : std::chrono::steady_clock::now();
            const size_t slab_bytes = compute_quantized_bytes((int64_t)out_dim*in_dim, dt);
            auto w2 = std::make_shared<Tensor>(dt, std::vector<int64_t>{out_dim, in_dim}, DeviceType::CUDA);
            auto T1 = std::chrono::steady_clock::now();
            cudaMemcpyKind kind = (w3d->device() == DeviceType::CUDA)
                ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
            cudaMemcpy(w2->data(), (const uint8_t*)w3d->data()+expert*slab_bytes,
                       slab_bytes, kind);
            auto T2 = std::chrono::steady_clock::now();
            auto f32 = std::make_shared<Tensor>(DataType::FP32,
                std::vector<int64_t>{out_dim, in_dim}, DeviceType::CUDA);
            if (std::getenv("INK_DTYPE_DEBUG")) {
                static int seen[64]={0};
                if (seen[(int)dt]++==0) std::fprintf(stderr,"[DTYPE_DEBUG] dt=%u (%.0fMB slab)\n",
                    (unsigned)dt, slab_bytes/1048576.0);
            }
            bool dq_ok = true;
            switch (dt) {
                case DataType::IQ1_S:   forge::cuda::launch_dequant_iq1_s_matrix(w2->data(), (float*)f32->data(), out_dim, in_dim); break;
                case DataType::IQ2_S:   forge::cuda::launch_dequant_iq2_s_matrix(w2->data(), (float*)f32->data(), out_dim, in_dim); break;
                case DataType::IQ2_XXS: forge::cuda::launch_dequant_iq2_xxs_matrix(w2->data(), (float*)f32->data(), out_dim, in_dim); break;
                case DataType::IQ2_XS:  forge::cuda::launch_dequant_iq2_xs_matrix(w2->data(), (float*)f32->data(), out_dim, in_dim); break;
                case DataType::IQ3_S:   forge::cuda::launch_dequant_iq3_s_matrix(w2->data(), (float*)f32->data(), out_dim, in_dim); break;
                case DataType::IQ4_NL:  forge::cuda::launch_dequant_iq4_nl_matrix(w2->data(), (float*)f32->data(), out_dim, in_dim); break;
                case DataType::Q2_0:    forge::cuda::launch_dequant_q2_0_matrix(w2->data(), (float*)f32->data(), out_dim, in_dim); break;
                case DataType::NVFP4:   forge::cuda::launch_dequant_nvfp4_matrix(w2->data(), (float*)f32->data(), out_dim, in_dim); break;
                default: dq_ok = false; break;
            }
            if (dq_ok && std::getenv("INK_DEQUANT_DEBUG")) {
                static int seen[64]={0};
                if (seen[(int)dt]++==0) {
                    auto ref = dequant_expert(w3d, expert, out_dim, in_dim);
                    std::vector<float> got((size_t)out_dim*in_dim);
                    cudaMemcpy(got.data(), f32->data(), got.size()*sizeof(float), cudaMemcpyDeviceToHost);
                    float mx=0; double se=0;
                    for(size_t i=0;i<ref.size();++i){float e=fabsf(ref[i]-got[i]);mx=fmaxf(mx,e);se+=e;}
                    std::fprintf(stderr,"[DEQUANT_DEBUG] dt=%u maxerr=%.5f meanerr=%.6f ref[0]=%.4f got[0]=%.4f\n",
                        (unsigned)dt,mx,se/ref.size(),ref[0],got[0]);
                }
            }
            auto T3 = std::chrono::steady_clock::now();
            if (dq_ok) {
                TensorPtr xt = x_dev_override;
                if (!xt) {
                    xt = std::make_shared<Tensor>(DataType::FP32,
                        std::vector<int64_t>{1, in_dim}, DeviceType::CUDA);
                    cudaMemcpy(xt->data(), x.data(), in_dim*sizeof(float), cudaMemcpyHostToDevice);
                }
                auto T4 = std::chrono::steady_clock::now();
                auto ot = ops::matmul_transB(xt, f32);
                auto T5 = std::chrono::steady_clock::now();
                if (ot) { cudaMemcpy(y.data(), ot->data(), out_dim*sizeof(float), cudaMemcpyDeviceToHost); auto T6=std::chrono::steady_clock::now();
                    auto ms=[](auto a,auto b){return std::chrono::duration<double,std::milli>(b-a).count();};
                    g_et.alloc+=ms(T0,T1); g_et.copy+=ms(T1,T2); g_et.dequant+=ms(T2,T3);
                    g_et.matmul+=(ms(T3,T4)+ms(T4,T5)); g_et.d2h+=ms(T5,T6); g_et.calls++;
                    return y; }
            }
        }
#endif
        (void)w3d;(void)expert;(void)dt;
        auto W = dequant_expert(w3d, expert, out_dim, in_dim);
        gemv_f32(W.data(), x.data(), y.data(), out_dim, in_dim);
        return y;
    };

    // Gather n_used expert slabs from w3d into one pinned host buffer, then a
    // single H2D into a GPU byte buffer. Slots are laid out contiguously.
    auto gather_slabs = [&](const TensorPtr& w3d, const std::vector<int>& sel,
                            int n_used, size_t slab_bytes) -> TensorPtr {
#ifdef USE_CUDA
        if (!w3d) return nullptr;
        const size_t total = (size_t)n_used * slab_bytes;
        static uint8_t* pinned = nullptr;
        static size_t pinned_cap = 0;
        if (!pinned || pinned_cap < total) {
            if (pinned) cudaFreeHost(pinned);
            cudaHostAlloc(&pinned, total, cudaHostAllocDefault);
            pinned_cap = total;
        }
        const uint8_t* src = (const uint8_t*)w3d->data();
        if (w3d->device() == DeviceType::CUDA) {
            for (int i = 0; i < n_used; ++i)
                cudaMemcpy(pinned + i*slab_bytes, src + (size_t)sel[i]*slab_bytes,
                           slab_bytes, cudaMemcpyDeviceToHost);
        } else {
            for (int i = 0; i < n_used; ++i)
                std::memcpy(pinned + i*slab_bytes, src + (size_t)sel[i]*slab_bytes, slab_bytes);
        }
        auto dev = std::make_shared<Tensor>(DataType::INT8,
            std::vector<int64_t>{(int64_t)total}, DeviceType::CUDA);
        cudaMemcpy(dev->data(), pinned, total, cudaMemcpyHostToDevice);
        return dev;
#else
        (void)w3d;(void)sel;(void)n_used;(void)slab_bytes;
        return nullptr;
#endif
    };

    // Dequantize one slot of a gathered slab buffer and run GEMV on the device.
    // Returns GPU FP32 [out_dim], or nullptr on unsupported dtype.
    auto gemv_from_slabs = [&](const uint8_t* gpu_slabs, int slot, size_t slab_bytes,
                               const TensorPtr& x_dev, int out_dim, int in_dim,
                               DataType dt) -> TensorPtr {
#ifdef USE_CUDA
        if (!gpu_slabs || !x_dev) return nullptr;
        const uint8_t* src = gpu_slabs + (size_t)slot*slab_bytes;
        auto f32 = std::make_shared<Tensor>(DataType::FP32,
            std::vector<int64_t>{out_dim, in_dim}, DeviceType::CUDA);
        switch (dt) {
            case DataType::IQ1_S:   forge::cuda::launch_dequant_iq1_s_matrix(src, (float*)f32->data(), out_dim, in_dim); break;
            case DataType::IQ2_S:   forge::cuda::launch_dequant_iq2_s_matrix(src, (float*)f32->data(), out_dim, in_dim); break;
            case DataType::IQ2_XXS: forge::cuda::launch_dequant_iq2_xxs_matrix(src, (float*)f32->data(), out_dim, in_dim); break;
            case DataType::IQ2_XS:  forge::cuda::launch_dequant_iq2_xs_matrix(src, (float*)f32->data(), out_dim, in_dim); break;
            case DataType::IQ3_S:   forge::cuda::launch_dequant_iq3_s_matrix(src, (float*)f32->data(), out_dim, in_dim); break;
            case DataType::IQ4_NL:  forge::cuda::launch_dequant_iq4_nl_matrix(src, (float*)f32->data(), out_dim, in_dim); break;
            case DataType::Q2_0:    forge::cuda::launch_dequant_q2_0_matrix(src, (float*)f32->data(), out_dim, in_dim); break;
            case DataType::NVFP4:   forge::cuda::launch_dequant_nvfp4_matrix(src, (float*)f32->data(), out_dim, in_dim); break;
            default: return nullptr;
        }
        return ops::matmul_transB(x_dev, f32);
#else
        (void)gpu_slabs;(void)slot;(void)slab_bytes;(void)x_dev;(void)out_dim;(void)in_dim;(void)dt;
        return nullptr;
#endif
    };

    int n_tokens = req.n_tokens;
    if (n_tokens <= 0) n_tokens = 1;
    std::vector<int> toks(n_tokens, 0);
    if (req.input_ids) {
        auto ids_cpu = ensure_cpu(req.input_ids);
        if (ids_cpu && ids_cpu->numel() >= (size_t)n_tokens) {
            const int32_t* p = static_cast<const int32_t*>(ids_cpu->data());
            for (int i = 0; i < n_tokens; ++i) toks[i] = p[i];
        }
    }

    // A fresh sequence (start_pos 0) must clear all recurrent state. Warmup
    // leaves stale shortconv KV state behind (reset_kv_cache only clears KV),
    // which would corrupt the first real forward.
    if (req.start_pos == 0) {
        for (auto& s : layers_) {
            s.k_cache.clear(); s.v_cache.clear(); s.n_tokens = 0;
            s.k_conv_state.assign((lcache-1)*n_kv*hd, 0.f);
            s.v_conv_state.assign((lcache-1)*n_kv*hd, 0.f);
            s.post_conv_state.assign((lcache-1)*n_embd, 0.f);
            s.ffn_conv_state.assign((lcache-1)*n_embd, 0.f);
        }
    }

    std::vector<float> result;
    for (int ti = 0; ti < n_tokens; ++ti) {
        int token = toks[ti];
        int pos = (int)req.start_pos + ti;
        std::vector<float> x = inv_embed(token);
        if (const char* ld = std::getenv("INK_DUMP_LAYER")) {
            char fn[256]; snprintf(fn, sizeof(fn), "%s/DUMP_RAWEMB.step%d.bin", ld, ti);
            FILE* df = fopen(fn, "wb");
            if (df) { fwrite(x.data(), sizeof(float), x.size(), df); fclose(df); }
        }
        // token embedding norm (llama.cpp: build_norm(model.tok_norm))
        rmsnorm_vec(x.data(), x.data(), n_embd, s_tok_norm.empty()?nullptr:s_tok_norm.data(), kEps);
        if (const char* ld = std::getenv("INK_DUMP_LAYER")) {
            char fn[256]; snprintf(fn, sizeof(fn), "%s/DUMP_EMB.step%d.bin", ld, ti);
            FILE* df = fopen(fn, "wb");
            if (df) { fwrite(x.data(), sizeof(float), x.size(), df); fclose(df); }
        }

        std::vector<std::vector<float>> current_blocks;
        std::vector<std::vector<float>> prelude_blocks;
        std::vector<float> prelude_cur;
        std::vector<std::vector<float>> prev_pass_blocks;  // bank from previous pass
        std::vector<float> prev_pass_last;

        for (int il = 0; il < cfg.num_layers; ++il) {
            auto tl = std::chrono::steady_clock::now();
            int ip = ink_phys_layer(il, core_start, core_end, n_phys);
            bool in_core = (ip >= core_start && ip < core_end);
            int pass = in_core ? (il - core_start) / n_core : 0;
            auto& lc = g_cache[ip];
            auto& st = layers_[il];
            // Device for this physical layer (all loop visits of a physical
            // layer share the same device/weights).
            DeviceType dev = layer_device_target(ip).type;
            const auto& lw_ip = weights_.layers[ip];

            // ---- capture prelude / restart at first core layer ----
            if (in_core && ip == core_start) {
                if (pass == 0) {
                    prelude_cur = x;
                    prelude_blocks = current_blocks;
                } else {
                    // llama.cpp: bank = blocks[prelude_blocks.size()+1:] — the
                    // previous pass's core block outputs (skip the first core block,
                    // which is re-entered); bank_last = previous pass output.
                    prev_pass_last = x;
                    size_t skip = prelude_blocks.size() + 1;
                    prev_pass_blocks.clear();
                    if (skip < current_blocks.size())
                        prev_pass_blocks.assign(current_blocks.begin() + skip, current_blocks.end());
                    x = prelude_cur;
                    current_blocks = prelude_blocks;
                }
            }

            // ---- cross-pass messages (pass > 0) ----
            std::vector<float> msg_q, msg_k, msg_v, msg_mlp;
            if (in_core && pass > 0 && !prev_pass_blocks.empty()) {
                int row = 2*(ip - core_start);
                static std::vector<float> s_lrq, s_lkvq;
                if (s_lrq.empty()) {
                    s_lrq = to_f32(model_.weights().get("loop_res_query"));
                    s_lkvq = to_f32(model_.weights().get("loop_kv_res_query"));
                }
                std::vector<std::vector<float>> m_attn, m_kv;
                if (!s_lrq.empty() && (int)s_lrq.size() >= (row+2)*n_embd)
                    depth_mix(prev_pass_blocks, prev_pass_last,
                              std::vector<float>(s_lrq.begin()+row*n_embd, s_lrq.begin()+(row+2)*n_embd),
                              2, n_embd, m_attn);
                if (!s_lkvq.empty() && (int)s_lkvq.size() >= (row+2)*n_embd)
                    depth_mix(prev_pass_blocks, prev_pass_last,
                              std::vector<float>(s_lkvq.begin()+row*n_embd, s_lkvq.begin()+(row+2)*n_embd),
                              2, n_embd, m_kv);
                if (m_attn.size()>=2) { msg_q=m_attn[0]; msg_mlp=m_attn[1]; }
                if (m_kv.size()>=2) { msg_k=m_kv[0]; msg_v=m_kv[1]; }
            }

            std::vector<float> inp = x;
            bool is_swa = (ip < (int)cfg.swa_layers.size() && cfg.swa_layers[ip] == 1);

            // ---- depth residual mix (llama.cpp mix(blocks, cur, attn_res_query)) ----
            // With cross-pass messages, SWA layers also carry 3 distinct inputs
            // (Q/K/V) because each is mixed with its own message.
            bool has_msg = !msg_q.empty();
            int n_q = (is_swa && !has_msg) ? 1 : 3;
            std::vector<std::vector<float>> mixed_inputs(n_q, inp);
            auto arq_t = weights_.layers[ip].get("attn_res_query");
            if (stored_has_arq(ip) && !current_blocks.empty()) {
                auto arq = to_f32(arq_t);
                if (!arq.empty()) {
                    // gold: SWA uses view index 0 for all j; full uses 0/1/2
                    int arq_nq = is_swa ? 1 : 3;
                    std::vector<std::vector<float>> arq_mix;
                    depth_mix(current_blocks, inp, arq, arq_nq, n_embd, arq_mix);
                    for (int j = 0; j < n_q; ++j)
                        mixed_inputs[j] = arq_mix[is_swa ? 0 : j];
                }
            }

            // ---- loop control on the (mixed) attention inputs ----
            std::vector<float> ictl[3] = {msg_q, msg_k, msg_v};
            static const char* mods3[3] = {"attn","k","v"};
            for (int j=0; j<3 && j<(int)mixed_inputs.size(); ++j) {
                if (!ictl[j].empty()) {
                    auto dn=to_f32(weights_.layers[ip].get((std::string("loop_")+mods3[j]+"_down")));
                    auto gn=to_f32(weights_.layers[ip].get((std::string("loop_")+mods3[j]+"_gain")));
                    auto fn=to_f32(weights_.layers[ip].get((std::string("loop_")+mods3[j]+"_forget")));
                    loop_control(mixed_inputs[j].data(), ictl[j], dn, gn, fn, n_embd, cfg.loop_gate_rank);
                }
            }

            // ---- input norms ----
            std::vector<float> xq(n_embd), xk(n_embd), xv(n_embd);
            if (is_swa && !has_msg) {
                rmsnorm_vec(mixed_inputs[0].data(), xq.data(), n_embd, lc.anorm.empty()?nullptr:lc.anorm.data(), kEps);
                xk = xq; xv = xq;
            } else if (is_swa) {
                // SWA + messages: three separately controlled inputs, all with attn_norm
                for (int j=0;j<3;++j) {
                    float* dst = (j==0)?xq.data():(j==1)?xk.data():xv.data();
                    rmsnorm_vec(mixed_inputs[j].data(), dst, n_embd, lc.anorm.empty()?nullptr:lc.anorm.data(), kEps);
                }
            } else {
                rmsnorm_vec(mixed_inputs[0].data(), xq.data(), n_embd, lc.qnorm.empty()?nullptr:lc.qnorm.data(), kEps);
                rmsnorm_vec(mixed_inputs[1].data(), xk.data(), n_embd, lc.knorm.empty()?nullptr:lc.knorm.data(), kEps);
                rmsnorm_vec(mixed_inputs[2].data(), xv.data(), n_embd, lc.vnorm.empty()?nullptr:lc.vnorm.data(), kEps);
            }

            // ---- Q/K/V + R projections ----
#ifdef USE_CUDA
            // Upload shared activations once per layer; reuse across projections.
            TensorPtr xq_dev, xk_dev, xv_dev;
            if (dev == DeviceType::CUDA) {
                auto mk = [&](const std::vector<float>& v) {
                    auto t = std::make_shared<Tensor>(DataType::FP32,
                        std::vector<int64_t>{1, n_embd}, DeviceType::CUDA);
                    cudaMemcpy(t->data(), v.data(), n_embd*sizeof(float), cudaMemcpyHostToDevice);
                    return t;
                };
                xq_dev = mk(xq); xk_dev = mk(xk); xv_dev = mk(xv);
            }
#endif
            std::vector<float> Q(n_head*hd), K(n_kv*hd), V(n_kv*hd), R(n_head*rel_len);
            Q = project(lw_ip.get("wq"), xq, lc.wq, n_head*hd, n_embd, dev, xq_dev);
            K = project(lw_ip.get("wk"), xk, lc.wk, n_kv*hd, n_embd, dev, xk_dev);
            V = project(lw_ip.get("wv"), xv, lc.wv, n_kv*hd, n_embd, dev, xv_dev);
            R = project(lw_ip.get("attn_rel"), xq, lc.rel, n_head*rel_len, n_embd, dev, xq_dev);

            // ---- shortconv on K/V BEFORE clip/norm (llama.cpp order) ----
            if (st.k_conv_state.empty()) st.k_conv_state.assign((lcache-1)*n_kv*hd, 0.f);
            if (st.v_conv_state.empty()) st.v_conv_state.assign((lcache-1)*n_kv*hd, 0.f);
            static std::vector<float> s_kdyn, s_vdyn;
            const float* kdyn = nullptr, *vdyn = nullptr;
            if (!is_swa) {
                auto kdp = weights_.layers[ip].get("attn_k_conv_proj");
                auto vdp = weights_.layers[ip].get("attn_v_conv_proj");
                if (kdp) { s_kdyn = to_f32(kdp); std::vector<float> o(n_kv*lcache,0.f);
                    gemv_f32(s_kdyn.data(), xk.data(), o.data(), n_kv*lcache, n_embd); s_kdyn = o; kdyn = s_kdyn.data(); }
                if (vdp) { s_vdyn = to_f32(vdp); std::vector<float> o(n_kv*lcache,0.f);
                    gemv_f32(s_vdyn.data(), xv.data(), o.data(), n_kv*lcache, n_embd); s_vdyn = o; vdyn = s_vdyn.data(); }
            }
            depthwise_conv(K.data(), lc.kconv.empty()?nullptr:lc.kconv.data(), st.k_conv_state, n_kv*hd, lcache, !is_swa, kdyn, hd);
            depthwise_conv(V.data(), lc.vconv.empty()?nullptr:lc.vconv.data(), st.v_conv_state, n_kv*hd, lcache, !is_swa, vdyn, hd);

            // ---- clip Q/K/R and RMSNorm V AFTER conv (llama.cpp order) ----
            l2_clip_rows(Q.data(), Q.data(), n_head, hd, lc.qclip.empty()?nullptr:lc.qclip.data(), cfg.qk_clip);
            l2_clip_rows(K.data(), K.data(), n_kv, hd, nullptr, cfg.qk_clip);
            l2_clip_rows(R.data(), R.data(), n_head, rel_len, lc.relclip.empty()?nullptr:lc.relclip.data(), cfg.relative_clip);
            if (!is_swa) {
                float tau = tau_at(pos);
                for(auto& v:Q) v*=tau;
                for(auto& v:R) v*=tau;
            }
            for (int h = 0; h < n_kv; ++h) {
                float* vh = V.data()+h*hd; float ss=0.f;
                for (int j=0;j<hd;++j) ss+=vh[j]*vh[j];
                float inv=1.f/std::sqrt(ss/hd+kEps);
                for (int j=0;j<hd;++j) vh[j]*=inv;
            }

            // ---- write KV cache ----
            st.k_cache.insert(st.k_cache.end(), K.begin(), K.end());
            st.v_cache.insert(st.v_cache.end(), V.begin(), V.end());
            st.n_tokens++;
            int n_cached = st.n_tokens;

            // ---- relative-position bias table ----
            // table[h, d] = sum_l R[h,l] * relbias[d,l], d in [0, rel_extent)
            std::vector<float> table(n_head*rel_extent, 0.f);
            if (!lc.relbias.empty()) {
                for (int h=0;h<n_head;++h) {
                    const float* rh = R.data()+(size_t)h*rel_len;
                    for (int d=0;d<rel_extent;++d) {
                        float s=0.f;
                        // Forge layout (reversed GGUF dims): [extent, rel_len]
                        for (int l=0;l<rel_len;++l)
                            s += lc.relbias[(size_t)d*rel_len+l] * rh[l];
                        table[h*rel_extent+d]=s;
                    }
                }
            }
            // sink logits
            std::vector<float> sink(n_head,0.f);
            if (!lc.sink.empty()) sink = project(lw_ip.get("attn_sink_proj"), xq, lc.sink, n_head, n_embd, dev);

            // ---- attention ----
            std::vector<float> attn(n_head*hd, 0.f);
            float scale = 1.f/std::sqrt((float)hd);
            int swa_start = is_swa ? std::max(0, n_cached - cfg.n_swa) : 0;
            for (int h=0;h<n_head;++h) {
                int kh = h / (n_head/n_kv);
                const float* qh = Q.data()+(size_t)h*hd;
                std::vector<float> scores(n_cached);
                float mx=-1e30f;
                for (int t=0;t<n_cached;++t) {
                    if (t<swa_start) { scores[t]=-1e9f; continue; }
                    const float* kt = st.k_cache.data()+(size_t)t*n_kv*hd+kh*hd;
                    float s=0.f; for(int j=0;j<hd;++j) s+=qh[j]*kt[j];
                    s*=scale;
                    int dist = pos - (pos - n_cached + 1 + t);
                    int di = std::min(std::max(dist,0), rel_extent-1);
                    s += table[h*rel_extent+di];
                    if (s>mx) mx=s;
                    scores[t]=s;
                }
                float denom=std::exp(sink[h]-mx);
                for (int t=0;t<n_cached;++t) { if(scores[t]<-1e8f) continue; denom+=std::exp(scores[t]-mx); }
                for (int t=0;t<n_cached;++t) {
                    if(scores[t]<-1e8f) continue;
                    float p=std::exp(scores[t]-mx)/denom;
                    const float* vt=st.v_cache.data()+(size_t)t*n_kv*hd+kh*hd;
                    float* ah=attn.data()+(size_t)h*hd;
                    for(int j=0;j<hd;++j) ah[j]+=p*vt[j];
                }
            }
            // output gate: wqkv_gate projects to n_head*head_dim (same as attn output)
            const int n_qout = n_head*hd;
            std::vector<float> g(n_qout,0.f);
            if(!lc.gate.empty()) g = project(lw_ip.get("attn_gate"), xq, lc.gate, n_qout, n_embd, dev, xq_dev);
            for(int i=0;i<n_qout;++i) attn[i]*=sigmoid_f(g[i]);
            // wo projection: attn output [n_head*hd] -> n_embd
            std::vector<float> wo(n_embd,0.f);
#ifdef USE_CUDA
            TensorPtr attn_dev;
            if (dev == DeviceType::CUDA) {
                attn_dev = std::make_shared<Tensor>(DataType::FP32,
                    std::vector<int64_t>{1, n_qout}, DeviceType::CUDA);
                cudaMemcpy(attn_dev->data(), attn.data(), n_qout*sizeof(float), cudaMemcpyHostToDevice);
            }
#endif
            if(!lc.wo.empty()) wo = project(lw_ip.get("wo"), attn, lc.wo, n_embd, n_qout, dev, attn_dev);
            // post conv on wo (depthwise, n_embd channels)
            if (st.post_conv_state.empty()) st.post_conv_state.assign((lcache-1)*n_embd, 0.f);
            depthwise_conv(wo.data(), lc.postconv.empty()?nullptr:lc.postconv.data(),
                           st.post_conv_state, n_embd, lcache, false);

            // ---- residual ----
            if (ip % block_size == 0) {
                current_blocks.push_back(inp);  // block starts a new residual stream
                x = wo;
            } else {
                for(int i=0;i<n_embd;++i) x[i]+=wo[i];
            }

            // ---- MoE ----
            std::vector<float> ffn_in = x;
            // llama.cpp: cur = mix(blocks, cur, layer.ffn_res_query)
            auto frq_t = weights_.layers[ip].get("ffn_res_query");
            if (frq_t && !current_blocks.empty()) {
                auto frq = to_f32(frq_t);
                std::vector<std::vector<float>> fmix;
                if (!frq.empty()) depth_mix(current_blocks, x, frq, 1, n_embd, fmix);
                if (!fmix.empty()) ffn_in = fmix[0];
            }
            if (!msg_mlp.empty()) {
                auto dn=to_f32(weights_.layers[ip].get("loop_mlp_down"));
                auto gn=to_f32(weights_.layers[ip].get("loop_mlp_gain"));
                auto fn=to_f32(weights_.layers[ip].get("loop_mlp_forget"));
                loop_control(ffn_in.data(), msg_mlp, dn, gn, fn, n_embd, cfg.loop_gate_rank);
            }
#ifdef USE_CUDA
            const bool moe_cuda = (gpu_layers_ != 0);
#else
            const bool moe_cuda = false;
#endif
            std::vector<float> fnorm(n_embd);
            rmsnorm_vec(ffn_in.data(), fnorm.data(), n_embd, lc.ffnnorm.empty()?nullptr:lc.ffnnorm.data(), kEps);
#ifdef USE_CUDA
            TensorPtr fnorm_dev;
            if (dev == DeviceType::CUDA || moe_cuda) {
                fnorm_dev = std::make_shared<Tensor>(DataType::FP32,
                    std::vector<int64_t>{1, n_embd}, DeviceType::CUDA);
                cudaMemcpy(fnorm_dev->data(), fnorm.data(), n_embd*sizeof(float), cudaMemcpyHostToDevice);
            }
#endif
            std::vector<float> logits(n_exp,0.f);
            if(!lc.gate_inp.empty()) logits = project(lw_ip.get("ffn_gate_inp"), fnorm, lc.gate_inp, n_exp, n_embd, dev, fnorm_dev);
            for(int e=0;e<n_exp;++e) logits[e]=sigmoid_f(logits[e])+(e<(int)lc.exp_b.size()?lc.exp_b[e]:0.f);
            std::vector<int> sel(n_exp); for(int e=0;e<n_exp;++e) sel[e]=e;
            std::partial_sort(sel.begin(), sel.begin()+n_used, sel.end(),
                [&](int a,int b){return logits[a]>logits[b];});
            float wsum=0.f; for(int i=0;i<n_used;++i) wsum+=logits[sel[i]];
            if(wsum<=0.f) wsum=1.f;
            std::vector<float> moe(n_embd,0.f);
            const int up_out = 2*n_ff;
            auto up_t = weights_.layers[ip].get("ffn_gate_up_exps");
            auto down_t = weights_.layers[ip].get("ffn_down_exps");
            DataType up_dt = up_t ? up_t->dtype() : DataType::FP32;
            DataType dn_dt = down_t ? down_t->dtype() : DataType::FP32;
            const size_t up_slab = compute_quantized_bytes((int64_t)up_out*n_embd, up_dt);
            const size_t dn_slab = compute_quantized_bytes((int64_t)n_embd*n_ff, dn_dt);
#ifdef USE_CUDA
            TensorPtr moe_dev, up_slabs_dev, dn_slabs_dev;
            if (moe_cuda) {
                moe_dev = std::make_shared<Tensor>(DataType::FP32,
                    std::vector<int64_t>{n_embd}, DeviceType::CUDA);
                cudaMemset(moe_dev->data(), 0, n_embd*sizeof(float));
                up_slabs_dev = gather_slabs(up_t, sel, n_used, up_slab);
                dn_slabs_dev = gather_slabs(down_t, sel, n_used, dn_slab);
            }
#endif
            for(int i=0;i<n_used;++i){
                int e=sel[i]; float w=logits[e]/wsum*cfg.moe_weights_scale;
#ifdef USE_CUDA
                if (moe_cuda && up_slabs_dev && dn_slabs_dev) {
                    double _t0=do_timing?now_ms():0;
                    auto up_dev = gemv_from_slabs((const uint8_t*)up_slabs_dev->data(), i,
                        up_slab, fnorm_dev, up_out, n_embd, up_dt);
                    if (up_dev) {
                        float us = lc.up_s.empty()?1.f:lc.up_s[e];
                        if (us != 1.f) forge::cuda::launch_scale((float*)up_dev->data(), us, up_out);
                        auto act_dev = std::make_shared<Tensor>(DataType::FP32,
                            std::vector<int64_t>{1, n_ff}, DeviceType::CUDA);
                        forge::cuda::launch_situ_multiply((const float*)up_dev->data(),
                            (const float*)up_dev->data()+n_ff, (float*)act_dev->data(),
                            cfg.situ_beta, cfg.situ_linear_beta, n_ff);
                        auto dn_dev = gemv_from_slabs((const uint8_t*)dn_slabs_dev->data(), i,
                            dn_slab, act_dev, n_embd, n_ff, dn_dt);
                        if (dn_dev) {
                            float sc=lc.down_s.empty()?1.f:lc.down_s[e];
                            forge::cuda::launch_scale_accumulate((const float*)dn_dev->data(),
                                (float*)moe_dev->data(), w*sc, n_embd);
                        }
                    }
                    if(do_timing)t_moe_up+=now_ms()-_t0;
                } else
#endif
                {
                    std::vector<float> up(up_out), act(n_ff), dn(n_embd);
                    auto Wup = dequant_expert(up_t, e, up_out, n_embd);
                    gemv_f32(Wup.data(), fnorm.data(), up.data(), up_out, n_embd);
                    float us = lc.up_s.empty()?1.f:lc.up_s[e];
                    for(int j=0;j<up_out;++j) up[j]*=us;
                    for(int j=0;j<n_ff;++j){
                        float gt=cfg.situ_beta*std::tanh(up[j]/cfg.situ_beta)/(1.f+std::exp(-up[j]));
                        float ut=cfg.situ_linear_beta*std::tanh(up[n_ff+j]/cfg.situ_linear_beta);
                        act[j]=gt*ut;
                    }
                    auto Wdn = dequant_expert(down_t, e, n_embd, n_ff);
                    gemv_f32(Wdn.data(), act.data(), dn.data(), n_embd, n_ff);
                    float sc=lc.down_s.empty()?1.f:lc.down_s[e];
                    for(int j=0;j<n_embd;++j) moe[j]+=w*sc*dn[j];
                }
            }
#ifdef USE_CUDA
            if (moe_cuda && moe_dev)
                cudaMemcpy(moe.data(), moe_dev->data(), n_embd*sizeof(float), cudaMemcpyDeviceToHost);
#endif
            if (st.ffn_conv_state.empty()) st.ffn_conv_state.assign((lcache-1)*n_embd, 0.f);
            depthwise_conv(moe.data(), lc.ffnpostconv.empty()?nullptr:lc.ffnpostconv.data(),
                           st.ffn_conv_state, n_embd, lcache, false);
            // golden DUMP_Lxx captures ffn_out (MoE post-conv, before residual add)
            if (const char* ld = std::getenv("INK_DUMP_LAYER")) {
                char fn[256]; snprintf(fn, sizeof(fn), "%s/DUMP_L%02d.t%d.bin", ld, il, ti);
                FILE* df = fopen(fn, "wb");
                if (df) { fwrite(moe.data(), sizeof(float), moe.size(), df); fclose(df); }
            }
            for(int i=0;i<n_embd;++i) x[i]+=moe[i];

        }

        // ---- output ----
        // llama.cpp: cur = reshape(mix(blocks, cur, output_res_query))
        if (!s_out_res_q.empty()) {
            std::vector<std::vector<float>> omix;
            depth_mix(current_blocks, x, s_out_res_q, 1, n_embd, omix);
            if (!omix.empty()) x = omix[0];
        }
        rmsnorm_vec(x.data(), x.data(), n_embd, out_norm.empty()?nullptr:out_norm.data(), kEps);
        std::vector<float> logits(vocab,0.f);
        if(!out_w.empty()) gemv_f32(out_w.data(), x.data(), logits.data(), vocab, n_embd);
        float cap=cfg.f_final_logit_softcapping;
        if(cap>0.f) for(float& v:logits) v=cap*std::tanh(v/cap);
        result=logits;
    }

    if (const char* dump = std::getenv("INK_DUMP")) {
        FILE* tf = fopen("/tmp/ink_forge_tokens.txt", "w");
        if (tf) { for (int t : toks) fprintf(tf, "%d ", t); fclose(tf); }
        FILE* f = fopen(dump, "wb");
        if (f) { fwrite(result.data(), sizeof(float), result.size(), f); fclose(f); }
    }

    if (do_timing) {
        std::fprintf(stderr, "[INK_TIMING] moe_up=%.0fms moe_dn=%.0fms situ=%.0fms\n",
                     t_moe_up, t_moe_dn, t_situ);
        std::fprintf(stderr, "[EXPERT_TIMING] calls=%.0f alloc=%.0f copy=%.0f dequant=%.0f matmul=%.0f d2h=%.0f\n",
                     g_et.calls, g_et.alloc, g_et.copy, g_et.dequant, g_et.matmul, g_et.d2h);
    }
    auto out = std::make_shared<Tensor>(DataType::FP32,
        std::vector<int64_t>{(int64_t)n_tokens, (int64_t)cfg.vocab_size}, DeviceType::CPU);
    std::memcpy(out->data(), result.data(), result.size()*sizeof(float));
    return out;
}
}  // namespace forge
