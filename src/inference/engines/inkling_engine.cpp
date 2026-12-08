#include "forge/engines/inkling_engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "cpu/common/dequant.h"
#include "forge/inference/tensor_device_utils.h"
#include "forge/operator_embedding.h"
#include "forge/operator_matmul.h"
#include "forge/operator_norm.h"
#include "forge/quant_traits.h"
#ifdef USE_CUDA
#    include <cuda_runtime.h>

#    include "../../operators/cuda/cuda_gemv.h"
#    include "../../operators/cuda/cuda_inkling.h"
#    include "forge/cuda_kernels.h"
#endif

namespace forge {

namespace {

// Dequantize any tensor to a flat FP32 vector (host).
std::vector<float> to_f32(const TensorPtr& t) {
    std::vector<float> v;
    if (!t)
        return v;
    auto cpu = ensure_cpu(t);
    if (!cpu)
        return v;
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
            if (exp == 0)
                u = (sign << 31) | (mant << 13);
            else if (exp == 31)
                u = (sign << 31) | 0x7f800000 | (mant << 13);
            else
                u = (sign << 31) | ((exp + 112) << 23) | (mant << 13);
            std::memcpy(&v[i], &u, 4);
        }
    } else {
        auto fn = get_dequant_row_fn(cpu->dtype());
        if (!fn)
            return v;
        const int64_t rows_dim = cpu->ndim() >= 2 ? cpu->shape()[cpu->ndim() - 1] : cpu->numel();
        const int K = (int)rows_dim;
        const int nrows = (int)(cpu->numel() / rows_dim);
        const uint8_t* qd = static_cast<const uint8_t*>(cpu->data());
        for (int r = 0; r < nrows; ++r)
            fn(qd, v.data() + (size_t)r * K, K, r);
    }
    return v;
}

inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

// Fine-grained expert-GEMV timing (INK_TIMING=1).
struct ExpertTiming {
    double copy = 0, dequant = 0, matmul = 0, d2h = 0, alloc = 0, calls = 0;
};
inline ExpertTiming g_et;

// Dequantize one expert slab [out, in] of a Forge 3D [n_expert, out, in] tensor.
std::vector<float> dequant_expert(const TensorPtr& t, int expert, int out, int in) {
    std::vector<float> v((size_t)out * in);
    if (!t)
        return v;
    auto cpu = ensure_cpu(t);
    if (!cpu)
        return v;
    DataType dt = cpu->dtype();
    if (dt == DataType::FP32) {
        size_t off = (size_t)expert * out * in;
        std::memcpy(v.data(), (const float*)cpu->data() + off, v.size() * sizeof(float));
        return v;
    }
    auto fn = get_dequant_row_fn(dt);
    if (!fn)
        return v;
    const size_t slab_bytes = compute_quantized_bytes((int64_t)out * in, dt);
    const uint8_t* qd = static_cast<const uint8_t*>(cpu->data()) + (size_t)expert * slab_bytes;
    for (int r = 0; r < out; ++r)
        fn(qd, v.data() + (size_t)r * in, in, r);
    return v;
}

// y = W * x, W stored row-major [out, in]: W[o*in + k].
void gemv_f32(const float* W, const float* x, float* y, int out, int in) {
    for (int o = 0; o < out; ++o) {
        const float* wr = W + (size_t)o * in;
        float s = 0.f;
        for (int k = 0; k < in; ++k)
            s += wr[k] * x[k];
        y[o] = s;
    }
}

// RMS norm of a vector, returns FP32.
void rmsnorm_vec(const float* x, float* y, int n, const float* w, float eps) {
    float ss = 0.f;
    for (int i = 0; i < n; ++i)
        ss += x[i] * x[i];
    float inv = 1.0f / std::sqrt(ss / n + eps);
    for (int i = 0; i < n; ++i)
        y[i] = x[i] * inv * (w ? w[i] : 1.f);
}

// L2 clip each "head" row of length hd to at most `threshold`, after per-channel scale.
void l2_clip_rows(const float* x, float* y, int n_heads, int hd, const float* scale,
                  float threshold) {
    for (int h = 0; h < n_heads; ++h) {
        const float* xh = x + (size_t)h * hd;
        float* yh = y + (size_t)h * hd;
        float ss = 0.f;
        for (int j = 0; j < hd; ++j) {
            // scale is per-head-per-dim, Forge layout [n_head, hd]
            float v = xh[j] * (scale ? scale[(size_t)h * hd + j] : 1.f);
            yh[j] = v;
            ss += v * v;
        }
        float norm = std::sqrt(ss) + 1e-6f;
        float factor = std::min(1.0f, threshold / norm);
        for (int j = 0; j < hd; ++j)
            yh[j] *= factor;
    }
}

void softmax_vec(float* x, int n) {
    float mx = x[0];
    for (int i = 1; i < n; ++i)
        mx = std::max(mx, x[i]);
    float sum = 0.f;
    for (int i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] - mx);
        sum += x[i];
    }
    for (int i = 0; i < n; ++i)
        x[i] /= sum;
}

// llama.cpp mix(): softmax attention over block outputs + current state.
void depth_mix(const std::vector<std::vector<float>>& blocks, const std::vector<float>& cur,
               const std::vector<float>& query, int n_q, int n_embd,
               std::vector<std::vector<float>>& out) {
    int nb = (int)blocks.size() + 1;
    if (cur.empty() || n_q <= 0 || n_embd <= 0)
        return;
    std::vector<std::vector<float>> states(nb, std::vector<float>(n_embd));
    for (int i = 0; i < nb - 1; ++i)
        rmsnorm_vec(blocks[i].data(), states[i].data(), n_embd, nullptr, 1e-6f);
    rmsnorm_vec(cur.data(), states[nb - 1].data(), n_embd, nullptr, 1e-6f);
    out.assign(n_q, std::vector<float>(n_embd, 0.f));
    float inv_sqrt = 1.f / std::sqrt((float)n_embd);
    for (int j = 0; j < n_q; ++j) {
        const float* q = query.data() + (size_t)j * n_embd;
        std::vector<float> scores(nb);
        float mx = -1e30f;
        for (int i = 0; i < nb; ++i) {
            float sc = 0.f;
            for (int k = 0; k < n_embd; ++k)
                sc += q[k] * states[i][k];
            sc *= inv_sqrt;
            scores[i] = sc;
            if (sc > mx)
                mx = sc;
        }
        float sum = 0.f;
        for (int i = 0; i < nb; ++i) {
            scores[i] = std::exp(scores[i] - mx);
            sum += scores[i];
        }
        for (int i = 0; i < nb; ++i) {
            float p = scores[i] / sum;
            for (int k = 0; k < n_embd; ++k)
                out[j][k] += p * states[i][k];
        }
    }
}

// causal depthwise conv: out[c] = sum_t seq[t,c]*w[t,c], seq = [state; cur].
void depthwise_conv(float* cur, const float* w, std::vector<float>& state, int chans, int lcache,
                    bool dynamic, const float* dyn_w = nullptr, int head_dim = 0) {
    if (!w || lcache <= 1)
        return;
    std::vector<float> seq((size_t)lcache * chans, 0.f);
    for (int t = 0; t < lcache - 1; ++t)
        for (int c = 0; c < chans; ++c)
            seq[(size_t)t * chans + c] = state[(size_t)t * chans + c];
    for (int c = 0; c < chans; ++c)
        seq[(size_t)(lcache - 1) * chans + c] = cur[c];
    std::vector<float> out(chans, 0.f);
    std::vector<float> cur_input(chans);
    for (int c = 0; c < chans; ++c)
        cur_input[c] = cur[c];
    for (int t = 0; t < lcache; ++t)
        // Forge weight layout is [chans, lcache] (reversed GGUF [lcache, chans]).
        for (int c = 0; c < chans; ++c)
            out[c] += seq[(size_t)t * chans + c] * w[(size_t)c * lcache + t];
    // dynamic input-dependent taps (full-attention layers): tap[lag, head]
    if (dynamic && dyn_w && head_dim > 0) {
        int n_heads = chans / head_dim;
        for (int lag = 0; lag < lcache; ++lag)
            for (int c = 0; c < chans; ++c) {
                int h = c / head_dim;
                out[c] +=
                    seq[(size_t)(lcache - 1 - lag) * chans + c] * dyn_w[(size_t)h * lcache + lag];
            }
    }
    // llama.cpp convolve(): out = scale(cur + conv, 1/sqrt((dynamic?2:1)*n_conv+1))
    float inv = 1.0f / std::sqrt((float)((dynamic ? 2 : 1) * lcache + 1));
    for (int c = 0; c < chans; ++c)
        cur[c] = (cur[c] + out[c]) * inv;
    // llama.cpp build_conv_state_store(): state keeps the last (n_conv-1)
    // INPUT rows of x (past[1..] + current input), not the conv output.
    for (int t = 0; t < lcache - 2; ++t)
        for (int c = 0; c < chans; ++c)
            state[(size_t)t * chans + c] = seq[(size_t)(t + 1) * chans + c];
    for (int c = 0; c < chans; ++c)
        state[(size_t)(lcache - 2) * chans + c] = cur_input[c];
}

static bool stored_has_arq(int p) {
    return p > 0;
}

// llama.cpp control(): (1 - tanh(F h))*cur + tanh(G h)*msg,
// h = rms_norm([rms(cur); rms(msg)] @ D), D/G/F are rank-r gates.
void loop_control(float* cur, const std::vector<float>& msg, const std::vector<float>& down,
                  const std::vector<float>& gain, const std::vector<float>& forget, int n_embd,
                  int rank) {
    if (msg.empty() || down.empty() || gain.empty() || forget.empty())
        return;
    if ((int)msg.size() < n_embd || (int)down.size() < rank * 2 * n_embd ||
        (int)gain.size() < n_embd * rank || (int)forget.size() < n_embd * rank)
        return;
    std::vector<float> h(2 * n_embd);
    rmsnorm_vec(cur, h.data(), n_embd, nullptr, 1e-6f);
    rmsnorm_vec(msg.data(), h.data() + n_embd, n_embd, nullptr, 1e-6f);
    rmsnorm_vec(h.data(), h.data(), 2 * n_embd, nullptr, 1e-6f);
    std::vector<float> hd(rank, 0.f);
    gemv_f32(down.data(), h.data(), hd.data(), rank, 2 * n_embd);
    std::vector<float> g(n_embd, 0.f), f(n_embd, 0.f);
    gemv_f32(gain.data(), hd.data(), g.data(), n_embd, rank);
    gemv_f32(forget.data(), hd.data(), f.data(), n_embd, rank);
    for (int i = 0; i < n_embd; ++i) {
        float fo = std::tanh(f[i]), ga = std::tanh(g[i]);
        cur[i] = (1.f - fo) * cur[i] + ga * msg[i];
    }
}

}  // namespace

InklingEngine::InklingEngine(Model& model, InferenceContext& ctx) : TransformerEngine(model, ctx) {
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
        s.k_cache.clear();
        s.v_cache.clear();
        s.n_tokens = 0;
        s.k_conv_state.clear();
        s.v_conv_state.clear();
    }
    prev_bank_.clear();
    prev_bank_last_.reset();
}

TensorPtr InklingEngine::forward_layer(const TensorPtr& hidden, const LayerExecutionContext& lctx) {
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
    if (il < core_start)
        return il;
    const int n_core = core_end - core_start;
    if (il < core_start + 3 * n_core)
        return core_start + (il - core_start) % n_core;
    return core_start + n_core + (il - (core_start + 3 * n_core));
}

// Dequantized weights cache per physical layer (built once, reused across visits).
struct InkLayerCache {
    std::vector<float> wq, wk, wv, wo, gate, qclip, rel, relbias, relclip, sink;
    std::vector<float> kconv, vconv, postconv, ffnpostconv;
    std::vector<float> anorm, qnorm, knorm, vnorm, ffnnorm;
    std::vector<float> gate_inp, exp_b, up_exps, up_s, down_exps, down_s;
    std::vector<float> loop_down[4], loop_gain[4], loop_forget[4];
    std::vector<float> arq, frq, kdyn_proj, vdyn_proj;
    bool ready = false;
};
static std::vector<InkLayerCache> g_cache;

TensorPtr InklingEngine::forward_request(const ForwardRequest& req) {
#ifdef USE_CUDA
    // Device-resident forward is the default when CUDA offload is enabled:
    // ~8 tok/s vs ~0.2 tok/s for the scalar CPU path. It produces argmax-correct
    // output (corr 0.984 vs golden). Set INK_NO_GPU_RESIDENT=1 to force the
    // numerically-closest CPU path (corr 0.9947) for A/B validation.
    if (gpu_layers_ != 0 && !std::getenv("INK_NO_GPU_RESIDENT"))
        return forward_request_gpu(req);
#endif
    const auto& cfg = model_.config();
    const int n_embd = cfg.hidden_dim;
    const int n_head = cfg.num_heads;
    const int n_kv = cfg.num_kv_heads;
    const int hd = cfg.head_dim;                      // 128
    const int n_ff = cfg.expert_feed_forward_length;  // 1152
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
    auto now_ms = []() {
        return std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    };

    if (g_cache.size() < (size_t)n_phys)
        g_cache.resize(n_phys);

    // Prepare dequantized weights per physical layer (once).
    for (int p = 0; p < n_phys; ++p) {
        auto& c = g_cache[p];
        if (c.ready)
            continue;
        const auto& lw = weights_.layers[p];
        c.wq = to_f32(lw.get("wq"));
        c.wk = to_f32(lw.get("wk"));
        c.wv = to_f32(lw.get("wv"));
        c.wo = to_f32(lw.get("wo"));
        c.gate = to_f32(lw.get("attn_gate"));
        c.qclip = to_f32(lw.get("attn_q_clip"));
        c.rel = to_f32(lw.get("attn_rel"));
        c.relbias = to_f32(lw.get("attn_rel_bias"));
        c.relclip = to_f32(lw.get("attn_rel_clip"));
        c.sink = to_f32(lw.get("attn_sink_proj"));
        c.kconv = to_f32(lw.get("attn_k_conv"));
        c.vconv = to_f32(lw.get("attn_v_conv"));
        c.postconv = to_f32(lw.get("attn_post_conv"));
        c.ffnpostconv = to_f32(lw.get("ffn_post_conv"));
        c.anorm = to_f32(lw.get("attn_norm"));
        c.qnorm = to_f32(lw.get("attn_q_norm"));
        c.knorm = to_f32(lw.get("attn_k_norm"));
        c.vnorm = to_f32(lw.get("attn_v_norm"));
        c.ffnnorm = to_f32(lw.get("ffn_norm"));
        c.gate_inp = to_f32(lw.get("ffn_gate_inp"));
        c.exp_b = to_f32(lw.get("ffn_exp_probs_b"));
        // NOTE: expert weights (each ~2.7 GB FP32) are NOT cached — dequantized
        // on demand per MoE call and freed immediately, to avoid OOM (24 layers).
        c.up_s = to_f32(lw.get("ffn_gate_up_exps_s"));
        c.down_s = to_f32(lw.get("ffn_down_exps_s"));
        static const char* mods[4] = {"attn", "k", "v", "mlp"};
        for (int m = 0; m < 4; ++m) {
            std::string pre = std::string("loop_") + mods[m] + "_";
            c.loop_down[m] = to_f32(lw.get(pre + "down"));
            c.loop_gain[m] = to_f32(lw.get(pre + "gain"));
            c.loop_forget[m] = to_f32(lw.get(pre + "forget"));
        }
        c.arq = to_f32(lw.get("attn_res_query"));
        c.frq = to_f32(lw.get("ffn_res_query"));
        c.kdyn_proj = to_f32(lw.get("attn_k_conv_proj"));
        c.vdyn_proj = to_f32(lw.get("attn_v_conv_proj"));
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
    if (s_tok_norm.empty())
        s_tok_norm = to_f32(model_.weights().get("token_embd_norm"));
    static std::vector<float> s_out_res_q;
    if (s_out_res_q.empty())
        s_out_res_q = to_f32(model_.weights().get("output_res_query"));
    // log-scale tau for full-attention layers: 1 + alpha*log(max(1,(pos+1)/floor))
    auto tau_at = [&](int pos) -> float {
        double p = (double)(pos + 1) / (double)std::max(1.0f, cfg.log_scale_floor);
        if (p < 1.0)
            p = 1.0;
        return 1.0f + cfg.log_scale_alpha * (float)std::log(p);
    };
    const int vocab = cfg.vocab_size;

    auto inv_embed = [&](int token) -> std::vector<float> {
        std::vector<float> v(n_embd);
        if (!emb_w.empty())
            std::memcpy(v.data(), emb_w.data() + (size_t)token * n_embd, n_embd * sizeof(float));
        return v;
    };

    // Device-aware projection: y = x @ W^T. Returns host FP32 vector.
    auto project = [&](const TensorPtr& w_dev, const std::vector<float>& x,
                       const std::vector<float>& w_cpu, int out_dim, int in_dim, DeviceType dev,
                       const TensorPtr& x_dev_override = nullptr) -> std::vector<float> {
        std::vector<float> y(out_dim, 0.f);
#ifdef USE_CUDA
        if (dev == DeviceType::CUDA && w_dev && w_dev->device() == DeviceType::CUDA) {
            TensorPtr xt = x_dev_override;
            if (!xt) {
                xt = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{1, in_dim},
                                              DeviceType::CUDA);
                cudaMemcpy(xt->data(), x.data(), in_dim * sizeof(float), cudaMemcpyHostToDevice);
            }
            auto ot = ops::matmul_transB(xt, w_dev);
            if (ot && ot->device() == DeviceType::CUDA) {
                cudaMemcpy(y.data(), ot->data(), out_dim * sizeof(float), cudaMemcpyDeviceToHost);
                return y;
            }
        }
#endif
        (void)w_dev;
        (void)dev;
        if (!w_cpu.empty())
            gemv_f32(w_cpu.data(), x.data(), y.data(), out_dim, in_dim);
        return y;
    };

    // MoE expert GEMV on CUDA: slice one expert's quantized slab (already on
    // device), dequantize on device, then cuBLAS GEMV. Returns host FP32.
    auto expert_gemv_cuda = [&](const TensorPtr& w3d, int expert, const std::vector<float>& x,
                                int out_dim, int in_dim, DataType dt,
                                const TensorPtr& x_dev_override = nullptr) -> std::vector<float> {
        std::vector<float> y(out_dim, 0.f);
#ifdef USE_CUDA
        if (w3d) {
            auto T0 = g_et.calls == 0 ? std::chrono::steady_clock::now()
                                      : std::chrono::steady_clock::now();
            const size_t slab_bytes = compute_quantized_bytes((int64_t)out_dim * in_dim, dt);
            auto w2 = std::make_shared<Tensor>(dt, std::vector<int64_t>{out_dim, in_dim},
                                               DeviceType::CUDA);
            auto T1 = std::chrono::steady_clock::now();
            cudaMemcpyKind kind = (w3d->device() == DeviceType::CUDA) ? cudaMemcpyDeviceToDevice
                                                                      : cudaMemcpyHostToDevice;
            cudaMemcpy(w2->data(), (const uint8_t*)w3d->data() + expert * slab_bytes, slab_bytes,
                       kind);
            auto T2 = std::chrono::steady_clock::now();
            auto f32 = std::make_shared<Tensor>(
                DataType::FP32, std::vector<int64_t>{out_dim, in_dim}, DeviceType::CUDA);
            if (std::getenv("INK_DTYPE_DEBUG")) {
                static int seen[64] = {0};
                if (seen[(int)dt]++ == 0)
                    std::fprintf(stderr, "[DTYPE_DEBUG] dt=%u (%.0fMB slab)\n", (unsigned)dt,
                                 slab_bytes / 1048576.0);
            }
            bool dq_ok = true;
            switch (dt) {
            case DataType::IQ1_S:
                forge::cuda::launch_dequant_iq1_s_matrix(w2->data(), (float*)f32->data(), out_dim,
                                                         in_dim);
                break;
            case DataType::IQ2_S:
                forge::cuda::launch_dequant_iq2_s_matrix(w2->data(), (float*)f32->data(), out_dim,
                                                         in_dim);
                break;
            case DataType::IQ2_XXS:
                forge::cuda::launch_dequant_iq2_xxs_matrix(w2->data(), (float*)f32->data(), out_dim,
                                                           in_dim);
                break;
            case DataType::IQ2_XS:
                forge::cuda::launch_dequant_iq2_xs_matrix(w2->data(), (float*)f32->data(), out_dim,
                                                          in_dim);
                break;
            case DataType::IQ3_S:
                forge::cuda::launch_dequant_iq3_s_matrix(w2->data(), (float*)f32->data(), out_dim,
                                                         in_dim);
                break;
            case DataType::IQ4_NL:
                forge::cuda::launch_dequant_iq4_nl_matrix(w2->data(), (float*)f32->data(), out_dim,
                                                          in_dim);
                break;
            case DataType::Q2_0:
                forge::cuda::launch_dequant_q2_0_matrix(w2->data(), (float*)f32->data(), out_dim,
                                                        in_dim);
                break;
            case DataType::NVFP4:
                forge::cuda::launch_dequant_nvfp4_matrix(w2->data(), (float*)f32->data(), out_dim,
                                                         in_dim);
                break;
            default:
                dq_ok = false;
                break;
            }
            if (dq_ok && std::getenv("INK_DEQUANT_DEBUG")) {
                static int seen[64] = {0};
                if (seen[(int)dt]++ == 0) {
                    auto ref = dequant_expert(w3d, expert, out_dim, in_dim);
                    std::vector<float> got((size_t)out_dim * in_dim);
                    cudaMemcpy(got.data(), f32->data(), got.size() * sizeof(float),
                               cudaMemcpyDeviceToHost);
                    float mx = 0;
                    double se = 0;
                    for (size_t i = 0; i < ref.size(); ++i) {
                        float e = fabsf(ref[i] - got[i]);
                        mx = fmaxf(mx, e);
                        se += e;
                    }
                    std::fprintf(
                        stderr,
                        "[DEQUANT_DEBUG] dt=%u maxerr=%.5f meanerr=%.6f ref[0]=%.4f got[0]=%.4f\n",
                        (unsigned)dt, mx, se / ref.size(), ref[0], got[0]);
                }
            }
            auto T3 = std::chrono::steady_clock::now();
            if (dq_ok) {
                TensorPtr xt = x_dev_override;
                if (!xt) {
                    xt = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{1, in_dim},
                                                  DeviceType::CUDA);
                    cudaMemcpy(xt->data(), x.data(), in_dim * sizeof(float),
                               cudaMemcpyHostToDevice);
                }
                auto T4 = std::chrono::steady_clock::now();
                auto ot = ops::matmul_transB(xt, f32);
                auto T5 = std::chrono::steady_clock::now();
                if (ot) {
                    cudaMemcpy(y.data(), ot->data(), out_dim * sizeof(float),
                               cudaMemcpyDeviceToHost);
                    auto T6 = std::chrono::steady_clock::now();
                    auto ms = [](auto a, auto b) {
                        return std::chrono::duration<double, std::milli>(b - a).count();
                    };
                    g_et.alloc += ms(T0, T1);
                    g_et.copy += ms(T1, T2);
                    g_et.dequant += ms(T2, T3);
                    g_et.matmul += (ms(T3, T4) + ms(T4, T5));
                    g_et.d2h += ms(T5, T6);
                    g_et.calls++;
                    return y;
                }
            }
        }
#endif
        (void)w3d;
        (void)expert;
        (void)dt;
        auto W = dequant_expert(w3d, expert, out_dim, in_dim);
        gemv_f32(W.data(), x.data(), y.data(), out_dim, in_dim);
        return y;
    };

    // Gather n_used expert slabs from w3d into one pinned host buffer, then a
    // single H2D into a GPU byte buffer. Slots are laid out contiguously.
    auto gather_slabs = [&](const TensorPtr& w3d, const std::vector<int>& sel, int n_used,
                            size_t slab_bytes) -> TensorPtr {
#ifdef USE_CUDA
        if (!w3d)
            return nullptr;
        const size_t total = (size_t)n_used * slab_bytes;
        static uint8_t* pinned = nullptr;
        static size_t pinned_cap = 0;
        if (!pinned || pinned_cap < total) {
            if (pinned)
                cudaFreeHost(pinned);
            cudaHostAlloc(&pinned, total, cudaHostAllocDefault);
            pinned_cap = total;
        }
        const uint8_t* src = (const uint8_t*)w3d->data();
        if (w3d->device() == DeviceType::CUDA) {
            for (int i = 0; i < n_used; ++i)
                cudaMemcpy(pinned + i * slab_bytes, src + (size_t)sel[i] * slab_bytes, slab_bytes,
                           cudaMemcpyDeviceToHost);
        } else {
            for (int i = 0; i < n_used; ++i)
                std::memcpy(pinned + i * slab_bytes, src + (size_t)sel[i] * slab_bytes, slab_bytes);
        }
        auto dev = std::make_shared<Tensor>(DataType::INT8, std::vector<int64_t>{(int64_t)total},
                                            DeviceType::CUDA);
        cudaMemcpy(dev->data(), pinned, total, cudaMemcpyHostToDevice);
        return dev;
#else
        (void)w3d;
        (void)sel;
        (void)n_used;
        (void)slab_bytes;
        return nullptr;
#endif
    };

    // Dequantize one slot of a gathered slab buffer and run GEMV on the device.
    // Returns GPU FP32 [out_dim], or nullptr on unsupported dtype.
    auto gemv_from_slabs = [&](const uint8_t* gpu_slabs, int slot, size_t slab_bytes,
                               const TensorPtr& x_dev, int out_dim, int in_dim,
                               DataType dt) -> TensorPtr {
#ifdef USE_CUDA
        if (!gpu_slabs || !x_dev)
            return nullptr;
        const uint8_t* src = gpu_slabs + (size_t)slot * slab_bytes;
        auto f32 = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{out_dim, in_dim},
                                            DeviceType::CUDA);
        switch (dt) {
        case DataType::IQ1_S:
            forge::cuda::launch_dequant_iq1_s_matrix(src, (float*)f32->data(), out_dim, in_dim);
            break;
        case DataType::IQ2_S:
            forge::cuda::launch_dequant_iq2_s_matrix(src, (float*)f32->data(), out_dim, in_dim);
            break;
        case DataType::IQ2_XXS:
            forge::cuda::launch_dequant_iq2_xxs_matrix(src, (float*)f32->data(), out_dim, in_dim);
            break;
        case DataType::IQ2_XS:
            forge::cuda::launch_dequant_iq2_xs_matrix(src, (float*)f32->data(), out_dim, in_dim);
            break;
        case DataType::IQ3_S:
            forge::cuda::launch_dequant_iq3_s_matrix(src, (float*)f32->data(), out_dim, in_dim);
            break;
        case DataType::IQ4_NL:
            forge::cuda::launch_dequant_iq4_nl_matrix(src, (float*)f32->data(), out_dim, in_dim);
            break;
        case DataType::Q2_0:
            forge::cuda::launch_dequant_q2_0_matrix(src, (float*)f32->data(), out_dim, in_dim);
            break;
        case DataType::NVFP4:
            forge::cuda::launch_dequant_nvfp4_matrix(src, (float*)f32->data(), out_dim, in_dim);
            break;
        default:
            return nullptr;
        }
        return ops::matmul_transB(x_dev, f32);
#else
        (void)gpu_slabs;
        (void)slot;
        (void)slab_bytes;
        (void)x_dev;
        (void)out_dim;
        (void)in_dim;
        (void)dt;
        return nullptr;
#endif
    };

    int n_tokens = req.n_tokens;
    if (n_tokens <= 0)
        n_tokens = 1;
    std::vector<int> toks(n_tokens, 0);
    if (req.input_ids) {
        auto ids_cpu = ensure_cpu(req.input_ids);
        if (ids_cpu && ids_cpu->numel() >= (size_t)n_tokens) {
            const int32_t* p = static_cast<const int32_t*>(ids_cpu->data());
            for (int i = 0; i < n_tokens; ++i)
                toks[i] = p[i];
        }
    }

    // A fresh sequence (start_pos 0) must clear all recurrent state. Warmup
    // leaves stale shortconv KV state behind (reset_kv_cache only clears KV),
    // which would corrupt the first real forward.
    if (req.start_pos == 0) {
        for (auto& s : layers_) {
            s.k_cache.clear();
            s.v_cache.clear();
            s.n_tokens = 0;
            s.k_conv_state.assign((lcache - 1) * n_kv * hd, 0.f);
            s.v_conv_state.assign((lcache - 1) * n_kv * hd, 0.f);
            s.post_conv_state.assign((lcache - 1) * n_embd, 0.f);
            s.ffn_conv_state.assign((lcache - 1) * n_embd, 0.f);
        }
    }

    std::vector<float> result;
    for (int ti = 0; ti < n_tokens; ++ti) {
        int token = toks[ti];
        int pos = (int)req.start_pos + ti;
        std::vector<float> x = inv_embed(token);
        if (const char* ld = std::getenv("INK_DUMP_LAYER")) {
            char fn[256];
            snprintf(fn, sizeof(fn), "%s/DUMP_RAWEMB.step%d.bin", ld, ti);
            FILE* df = fopen(fn, "wb");
            if (df) {
                fwrite(x.data(), sizeof(float), x.size(), df);
                fclose(df);
            }
        }
        // token embedding norm (llama.cpp: build_norm(model.tok_norm))
        rmsnorm_vec(x.data(), x.data(), n_embd, s_tok_norm.empty() ? nullptr : s_tok_norm.data(),
                    kEps);
        if (const char* ld = std::getenv("INK_DUMP_LAYER")) {
            char fn[256];
            snprintf(fn, sizeof(fn), "%s/DUMP_EMB.step%d.bin", ld, ti);
            FILE* df = fopen(fn, "wb");
            if (df) {
                fwrite(x.data(), sizeof(float), x.size(), df);
                fclose(df);
            }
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
                        prev_pass_blocks.assign(current_blocks.begin() + skip,
                                                current_blocks.end());
                    x = prelude_cur;
                    current_blocks = prelude_blocks;
                }
            }

            // ---- cross-pass messages (pass > 0) ----
            std::vector<float> msg_q, msg_k, msg_v, msg_mlp;
            if (in_core && pass > 0 && !prev_pass_blocks.empty()) {
                int row = 2 * (ip - core_start);
                static std::vector<float> s_lrq, s_lkvq;
                if (s_lrq.empty()) {
                    s_lrq = to_f32(model_.weights().get("loop_res_query"));
                    s_lkvq = to_f32(model_.weights().get("loop_kv_res_query"));
                }
                std::vector<std::vector<float>> m_attn, m_kv;
                if (!s_lrq.empty() && (int)s_lrq.size() >= (row + 2) * n_embd)
                    depth_mix(prev_pass_blocks, prev_pass_last,
                              std::vector<float>(s_lrq.begin() + row * n_embd,
                                                 s_lrq.begin() + (row + 2) * n_embd),
                              2, n_embd, m_attn);
                if (!s_lkvq.empty() && (int)s_lkvq.size() >= (row + 2) * n_embd)
                    depth_mix(prev_pass_blocks, prev_pass_last,
                              std::vector<float>(s_lkvq.begin() + row * n_embd,
                                                 s_lkvq.begin() + (row + 2) * n_embd),
                              2, n_embd, m_kv);
                if (m_attn.size() >= 2) {
                    msg_q = m_attn[0];
                    msg_mlp = m_attn[1];
                }
                if (m_kv.size() >= 2) {
                    msg_k = m_kv[0];
                    msg_v = m_kv[1];
                }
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
                const auto& arq = lc.arq;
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
            static const char* mods3[3] = {"attn", "k", "v"};
            for (int j = 0; j < 3 && j < (int)mixed_inputs.size(); ++j) {
                if (!ictl[j].empty()) {
                    const auto& dn = lc.loop_down[j];
                    const auto& gn = lc.loop_gain[j];
                    const auto& fn = lc.loop_forget[j];
                    loop_control(mixed_inputs[j].data(), ictl[j], dn, gn, fn, n_embd,
                                 cfg.loop_gate_rank);
                }
            }

            // ---- input norms ----
            std::vector<float> xq(n_embd), xk(n_embd), xv(n_embd);
            if (is_swa && !has_msg) {
                rmsnorm_vec(mixed_inputs[0].data(), xq.data(), n_embd,
                            lc.anorm.empty() ? nullptr : lc.anorm.data(), kEps);
                xk = xq;
                xv = xq;
            } else if (is_swa) {
                // SWA + messages: three separately controlled inputs, all with attn_norm
                for (int j = 0; j < 3; ++j) {
                    float* dst = (j == 0) ? xq.data() : (j == 1) ? xk.data() : xv.data();
                    rmsnorm_vec(mixed_inputs[j].data(), dst, n_embd,
                                lc.anorm.empty() ? nullptr : lc.anorm.data(), kEps);
                }
            } else {
                rmsnorm_vec(mixed_inputs[0].data(), xq.data(), n_embd,
                            lc.qnorm.empty() ? nullptr : lc.qnorm.data(), kEps);
                rmsnorm_vec(mixed_inputs[1].data(), xk.data(), n_embd,
                            lc.knorm.empty() ? nullptr : lc.knorm.data(), kEps);
                rmsnorm_vec(mixed_inputs[2].data(), xv.data(), n_embd,
                            lc.vnorm.empty() ? nullptr : lc.vnorm.data(), kEps);
            }

            // ---- Q/K/V + R projections ----
            // CUDA scratch handles stay null on CPU-only builds; project() ignores them.
            TensorPtr xq_dev, xk_dev, xv_dev;
#ifdef USE_CUDA
            // Upload shared activations once per layer; reuse across projections.
            if (dev == DeviceType::CUDA) {
                auto mk = [&](const std::vector<float>& v) {
                    auto t = std::make_shared<Tensor>(
                        DataType::FP32, std::vector<int64_t>{1, n_embd}, DeviceType::CUDA);
                    cudaMemcpy(t->data(), v.data(), n_embd * sizeof(float), cudaMemcpyHostToDevice);
                    return t;
                };
                xq_dev = mk(xq);
                xk_dev = mk(xk);
                xv_dev = mk(xv);
            }
#endif
            std::vector<float> Q(n_head * hd), K(n_kv * hd), V(n_kv * hd), R(n_head * rel_len);
            Q = project(lw_ip.get("wq"), xq, lc.wq, n_head * hd, n_embd, dev, xq_dev);
            K = project(lw_ip.get("wk"), xk, lc.wk, n_kv * hd, n_embd, dev, xk_dev);
            V = project(lw_ip.get("wv"), xv, lc.wv, n_kv * hd, n_embd, dev, xv_dev);
            R = project(lw_ip.get("attn_rel"), xq, lc.rel, n_head * rel_len, n_embd, dev, xq_dev);
            if (il == 0 && std::getenv("INK_DUMP_DETAIL")) {
                const char* names[5] = {"xq", "Q", "K", "V", "R"};
                const std::vector<float>* arrs[5] = {&xq, &Q, &K, &V, &R};
                for (int z = 0; z < 5; ++z) {
                    char fn[128];
                    snprintf(fn, sizeof(fn), "/tmp/d_cpu_%s.bin", names[z]);
                    FILE* f = fopen(fn, "wb");
                    if (f) {
                        fwrite(arrs[z]->data(), 4, arrs[z]->size(), f);
                        fclose(f);
                    }
                }
            }

            // ---- shortconv on K/V BEFORE clip/norm (llama.cpp order) ----
            if (st.k_conv_state.empty())
                st.k_conv_state.assign((lcache - 1) * n_kv * hd, 0.f);
            if (st.v_conv_state.empty())
                st.v_conv_state.assign((lcache - 1) * n_kv * hd, 0.f);
            static std::vector<float> s_kdyn, s_vdyn;
            const float *kdyn = nullptr, *vdyn = nullptr;
            if (!is_swa) {
                if (!lc.kdyn_proj.empty()) {
                    s_kdyn = lc.kdyn_proj;
                    std::vector<float> o(n_kv * lcache, 0.f);
                    gemv_f32(s_kdyn.data(), xk.data(), o.data(), n_kv * lcache, n_embd);
                    s_kdyn = o;
                    kdyn = s_kdyn.data();
                }
                if (!lc.vdyn_proj.empty()) {
                    s_vdyn = lc.vdyn_proj;
                    std::vector<float> o(n_kv * lcache, 0.f);
                    gemv_f32(s_vdyn.data(), xv.data(), o.data(), n_kv * lcache, n_embd);
                    s_vdyn = o;
                    vdyn = s_vdyn.data();
                }
            }
            depthwise_conv(K.data(), lc.kconv.empty() ? nullptr : lc.kconv.data(), st.k_conv_state,
                           n_kv * hd, lcache, !is_swa, kdyn, hd);
            depthwise_conv(V.data(), lc.vconv.empty() ? nullptr : lc.vconv.data(), st.v_conv_state,
                           n_kv * hd, lcache, !is_swa, vdyn, hd);
            if (il == 0 && std::getenv("INK_DUMP_DETAIL")) {
                for (int z = 0; z < 2; ++z) {
                    char fn[128];
                    snprintf(fn, sizeof(fn), "/tmp/d_cpu_%s.bin", z ? "Vconv" : "Kconv");
                    const std::vector<float>* a = z ? &V : &K;
                    FILE* f = fopen(fn, "wb");
                    if (f) {
                        fwrite(a->data(), 4, a->size(), f);
                        fclose(f);
                    }
                }
            }

            // ---- clip Q/K/R and RMSNorm V AFTER conv (llama.cpp order) ----
            l2_clip_rows(Q.data(), Q.data(), n_head, hd,
                         lc.qclip.empty() ? nullptr : lc.qclip.data(), cfg.qk_clip);
            l2_clip_rows(K.data(), K.data(), n_kv, hd, nullptr, cfg.qk_clip);
            l2_clip_rows(R.data(), R.data(), n_head, rel_len,
                         lc.relclip.empty() ? nullptr : lc.relclip.data(), cfg.relative_clip);
            if (!is_swa) {
                float tau = tau_at(pos);
                for (auto& v : Q)
                    v *= tau;
                for (auto& v : R)
                    v *= tau;
            }
            for (int h = 0; h < n_kv; ++h) {
                float* vh = V.data() + h * hd;
                float ss = 0.f;
                for (int j = 0; j < hd; ++j)
                    ss += vh[j] * vh[j];
                float inv = 1.f / std::sqrt(ss / hd + kEps);
                for (int j = 0; j < hd; ++j)
                    vh[j] *= inv;
            }

            // ---- write KV cache ----
            st.k_cache.insert(st.k_cache.end(), K.begin(), K.end());
            st.v_cache.insert(st.v_cache.end(), V.begin(), V.end());
            st.n_tokens++;
            int n_cached = st.n_tokens;

            // ---- relative-position bias table ----
            // table[h, d] = sum_l R[h,l] * relbias[d,l], d in [0, rel_extent)
            std::vector<float> table(n_head * rel_extent, 0.f);
            if (!lc.relbias.empty()) {
                for (int h = 0; h < n_head; ++h) {
                    const float* rh = R.data() + (size_t)h * rel_len;
                    for (int d = 0; d < rel_extent; ++d) {
                        float s = 0.f;
                        // Forge layout (reversed GGUF dims): [extent, rel_len]
                        for (int l = 0; l < rel_len; ++l)
                            s += lc.relbias[(size_t)d * rel_len + l] * rh[l];
                        table[h * rel_extent + d] = s;
                    }
                }
            }
            // sink logits
            std::vector<float> sink(n_head, 0.f);
            if (!lc.sink.empty())
                sink = project(lw_ip.get("attn_sink_proj"), xq, lc.sink, n_head, n_embd, dev);
            if (il == 0 && std::getenv("INK_DUMP_DETAIL")) {
                for (int z = 0; z < 2; ++z) {
                    char fn[128];
                    snprintf(fn, sizeof(fn), "/tmp/d_cpu_%s.bin", z ? "sink" : "table");
                    const std::vector<float>* a = z ? &sink : &table;
                    FILE* f = fopen(fn, "wb");
                    if (f) {
                        fwrite(a->data(), 4, a->size(), f);
                        fclose(f);
                    }
                }
            }

            // ---- attention ----
            std::vector<float> attn(n_head * hd, 0.f);
            float scale = 1.f / std::sqrt((float)hd);
            int swa_start = is_swa ? std::max(0, n_cached - cfg.n_swa) : 0;
            for (int h = 0; h < n_head; ++h) {
                int kh = h / (n_head / n_kv);
                const float* qh = Q.data() + (size_t)h * hd;
                std::vector<float> scores(n_cached);
                float mx = -1e30f;
                for (int t = 0; t < n_cached; ++t) {
                    if (t < swa_start) {
                        scores[t] = -1e9f;
                        continue;
                    }
                    const float* kt = st.k_cache.data() + (size_t)t * n_kv * hd + kh * hd;
                    float s = 0.f;
                    for (int j = 0; j < hd; ++j)
                        s += qh[j] * kt[j];
                    s *= scale;
                    int dist = pos - (pos - n_cached + 1 + t);
                    int di = std::min(std::max(dist, 0), rel_extent - 1);
                    s += table[h * rel_extent + di];
                    if (s > mx)
                        mx = s;
                    scores[t] = s;
                }
                float denom = std::exp(sink[h] - mx);
                for (int t = 0; t < n_cached; ++t) {
                    if (scores[t] < -1e8f)
                        continue;
                    denom += std::exp(scores[t] - mx);
                }
                for (int t = 0; t < n_cached; ++t) {
                    if (scores[t] < -1e8f)
                        continue;
                    float p = std::exp(scores[t] - mx) / denom;
                    const float* vt = st.v_cache.data() + (size_t)t * n_kv * hd + kh * hd;
                    float* ah = attn.data() + (size_t)h * hd;
                    for (int j = 0; j < hd; ++j)
                        ah[j] += p * vt[j];
                }
            }
            if (il == 0 && std::getenv("INK_DUMP_DETAIL")) {
                FILE* f = fopen("/tmp/d_cpu_attn.bin", "wb");
                if (f) {
                    fwrite(attn.data(), 4, attn.size(), f);
                    fclose(f);
                }
            }
            // output gate: wqkv_gate projects to n_head*head_dim (same as attn output)
            const int n_qout = n_head * hd;
            std::vector<float> g(n_qout, 0.f);
            if (!lc.gate.empty())
                g = project(lw_ip.get("attn_gate"), xq, lc.gate, n_qout, n_embd, dev, xq_dev);
            for (int i = 0; i < n_qout; ++i)
                attn[i] *= sigmoid_f(g[i]);
            // wo projection: attn output [n_head*hd] -> n_embd
            std::vector<float> wo(n_embd, 0.f);
            TensorPtr attn_dev;
#ifdef USE_CUDA
            if (dev == DeviceType::CUDA) {
                attn_dev = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{1, n_qout},
                                                    DeviceType::CUDA);
                cudaMemcpy(attn_dev->data(), attn.data(), n_qout * sizeof(float),
                           cudaMemcpyHostToDevice);
            }
#endif
            if (!lc.wo.empty())
                wo = project(lw_ip.get("wo"), attn, lc.wo, n_embd, n_qout, dev, attn_dev);
            if (il == 0 && std::getenv("INK_DUMP_DETAIL")) {
                FILE* f = fopen("/tmp/d_cpu_wo.bin", "wb");
                if (f) {
                    fwrite(wo.data(), 4, wo.size(), f);
                    fclose(f);
                }
            }
            // post conv on wo (depthwise, n_embd channels)
            if (st.post_conv_state.empty())
                st.post_conv_state.assign((lcache - 1) * n_embd, 0.f);
            depthwise_conv(wo.data(), lc.postconv.empty() ? nullptr : lc.postconv.data(),
                           st.post_conv_state, n_embd, lcache, false);

            // ---- residual ----
            if (ip % block_size == 0) {
                current_blocks.push_back(inp);  // block starts a new residual stream
                x = wo;
            } else {
                for (int i = 0; i < n_embd; ++i)
                    x[i] += wo[i];
            }

            if (il == 0 && std::getenv("INK_DUMP_DETAIL")) {
                FILE* f = fopen("/tmp/d_cpu_xattn.bin", "wb");
                if (f) {
                    fwrite(x.data(), 4, x.size(), f);
                    fclose(f);
                }
            }
            // ---- MoE ----
            std::vector<float> ffn_in = x;
            // llama.cpp: cur = mix(blocks, cur, layer.ffn_res_query)
            auto frq_t = weights_.layers[ip].get("ffn_res_query");
            if (frq_t && !current_blocks.empty()) {
                const auto& frq = lc.frq;
                std::vector<std::vector<float>> fmix;
                if (!frq.empty())
                    depth_mix(current_blocks, x, frq, 1, n_embd, fmix);
                if (!fmix.empty())
                    ffn_in = fmix[0];
            }
            if (!msg_mlp.empty()) {
                const auto& dn = lc.loop_down[3];
                const auto& gn = lc.loop_gain[3];
                const auto& fn = lc.loop_forget[3];
                loop_control(ffn_in.data(), msg_mlp, dn, gn, fn, n_embd, cfg.loop_gate_rank);
            }
#ifdef USE_CUDA
            const bool moe_cuda = (gpu_layers_ != 0);
#else
            const bool moe_cuda = false;
#endif
            std::vector<float> fnorm(n_embd);
            rmsnorm_vec(ffn_in.data(), fnorm.data(), n_embd,
                        lc.ffnnorm.empty() ? nullptr : lc.ffnnorm.data(), kEps);
            if (il == 0 && std::getenv("INK_DUMP_DETAIL")) {
                for (int z = 0; z < 2; ++z) {
                    char fn[128];
                    snprintf(fn, sizeof(fn), "/tmp/d_cpu_%s.bin", z ? "fnorm" : "ffnin");
                    const std::vector<float>* a = z ? &fnorm : &ffn_in;
                    FILE* f = fopen(fn, "wb");
                    if (f) {
                        fwrite(a->data(), 4, a->size(), f);
                        fclose(f);
                    }
                }
            }
            TensorPtr fnorm_dev;
#ifdef USE_CUDA
            if (dev == DeviceType::CUDA || moe_cuda) {
                fnorm_dev = std::make_shared<Tensor>(
                    DataType::FP32, std::vector<int64_t>{1, n_embd}, DeviceType::CUDA);
                cudaMemcpy(fnorm_dev->data(), fnorm.data(), n_embd * sizeof(float),
                           cudaMemcpyHostToDevice);
            }
#endif
            std::vector<float> logits(n_exp, 0.f);
            if (!lc.gate_inp.empty())
                logits = project(lw_ip.get("ffn_gate_inp"), fnorm, lc.gate_inp, n_exp, n_embd, dev,
                                 fnorm_dev);
            for (int e = 0; e < n_exp; ++e)
                logits[e] = sigmoid_f(logits[e]) + (e < (int)lc.exp_b.size() ? lc.exp_b[e] : 0.f);
            std::vector<int> sel(n_exp);
            for (int e = 0; e < n_exp; ++e)
                sel[e] = e;
            std::partial_sort(sel.begin(), sel.begin() + n_used, sel.end(),
                              [&](int a, int b) { return logits[a] > logits[b]; });
            float wsum = 0.f;
            for (int i = 0; i < n_used; ++i)
                wsum += logits[sel[i]];
            if (wsum <= 0.f)
                wsum = 1.f;
            std::vector<float> moe(n_embd, 0.f);
            const int up_out = 2 * n_ff;
            auto up_t = weights_.layers[ip].get("ffn_gate_up_exps");
            auto down_t = weights_.layers[ip].get("ffn_down_exps");
            DataType up_dt = up_t ? up_t->dtype() : DataType::FP32;
            DataType dn_dt = down_t ? down_t->dtype() : DataType::FP32;
            const size_t up_slab = compute_quantized_bytes((int64_t)up_out * n_embd, up_dt);
            const size_t dn_slab = compute_quantized_bytes((int64_t)n_embd * n_ff, dn_dt);
#ifdef USE_CUDA
            TensorPtr moe_dev, up_slabs_dev, dn_slabs_dev;
            if (moe_cuda) {
                moe_dev = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{n_embd},
                                                   DeviceType::CUDA);
                cudaMemset(moe_dev->data(), 0, n_embd * sizeof(float));
                up_slabs_dev = gather_slabs(up_t, sel, n_used, up_slab);
                dn_slabs_dev = gather_slabs(down_t, sel, n_used, dn_slab);
            }
#endif
            for (int i = 0; i < n_used; ++i) {
                int e = sel[i];
                float w = logits[e] / wsum * cfg.moe_weights_scale;
#ifdef USE_CUDA
                if (moe_cuda && up_slabs_dev && dn_slabs_dev) {
                    double _t0 = do_timing ? now_ms() : 0;
                    auto up_dev = gemv_from_slabs((const uint8_t*)up_slabs_dev->data(), i, up_slab,
                                                  fnorm_dev, up_out, n_embd, up_dt);
                    if (up_dev) {
                        float us = lc.up_s.empty() ? 1.f : lc.up_s[e];
                        if (il == 0 && i == 0 && std::getenv("INK_DUMP_DETAIL")) {
                            std::vector<float> t(up_dev->numel());
                            cudaMemcpy(t.data(), up_dev->data(), t.size() * 4,
                                       cudaMemcpyDeviceToHost);
                            FILE* f = fopen("/tmp/d_cpu_up0.bin", "wb");
                            if (f) {
                                fwrite(t.data(), 4, t.size(), f);
                                fclose(f);
                            }
                        }
                        if (us != 1.f)
                            forge::cuda::launch_scale((float*)up_dev->data(), us, up_out);
                        auto act_dev = std::make_shared<Tensor>(
                            DataType::FP32, std::vector<int64_t>{1, n_ff}, DeviceType::CUDA);
                        forge::cuda::launch_situ_multiply(
                            (const float*)up_dev->data(), (const float*)up_dev->data() + n_ff,
                            (float*)act_dev->data(), cfg.situ_beta, cfg.situ_linear_beta, n_ff);
                        auto dn_dev = gemv_from_slabs((const uint8_t*)dn_slabs_dev->data(), i,
                                                      dn_slab, act_dev, n_embd, n_ff, dn_dt);
                        if (dn_dev) {
                            float sc = lc.down_s.empty() ? 1.f : lc.down_s[e];
                            if (il == 0 && i == 0 && std::getenv("INK_DUMP_DETAIL")) {
                                std::vector<float> t(act_dev->numel());
                                cudaMemcpy(t.data(), act_dev->data(), t.size() * 4,
                                           cudaMemcpyDeviceToHost);
                                FILE* f = fopen("/tmp/d_cpu_act0.bin", "wb");
                                if (f) {
                                    fwrite(t.data(), 4, t.size(), f);
                                    fclose(f);
                                }
                                std::vector<float> t2(dn_dev->numel());
                                cudaMemcpy(t2.data(), dn_dev->data(), t2.size() * 4,
                                           cudaMemcpyDeviceToHost);
                                FILE* f2 = fopen("/tmp/d_cpu_dn0.bin", "wb");
                                if (f2) {
                                    fwrite(t2.data(), 4, t2.size(), f2);
                                    fclose(f2);
                                }
                            }
                            forge::cuda::launch_scale_accumulate((const float*)dn_dev->data(),
                                                                 (float*)moe_dev->data(), w * sc,
                                                                 n_embd);
                        }
                    }
                    if (do_timing)
                        t_moe_up += now_ms() - _t0;
                } else
#endif
                {
                    std::vector<float> up(up_out), act(n_ff), dn(n_embd);
                    auto Wup = dequant_expert(up_t, e, up_out, n_embd);
                    gemv_f32(Wup.data(), fnorm.data(), up.data(), up_out, n_embd);
                    float us = lc.up_s.empty() ? 1.f : lc.up_s[e];
                    for (int j = 0; j < up_out; ++j)
                        up[j] *= us;
                    for (int j = 0; j < n_ff; ++j) {
                        float gt = cfg.situ_beta * std::tanh(up[j] / cfg.situ_beta) /
                                   (1.f + std::exp(-up[j]));
                        float ut =
                            cfg.situ_linear_beta * std::tanh(up[n_ff + j] / cfg.situ_linear_beta);
                        act[j] = gt * ut;
                    }
                    auto Wdn = dequant_expert(down_t, e, n_embd, n_ff);
                    gemv_f32(Wdn.data(), act.data(), dn.data(), n_embd, n_ff);
                    float sc = lc.down_s.empty() ? 1.f : lc.down_s[e];
                    for (int j = 0; j < n_embd; ++j)
                        moe[j] += w * sc * dn[j];
                }
            }
#ifdef USE_CUDA
            if (moe_cuda && moe_dev)
                cudaMemcpy(moe.data(), moe_dev->data(), n_embd * sizeof(float),
                           cudaMemcpyDeviceToHost);
#endif
            if (il == 0 && std::getenv("INK_DUMP_DETAIL")) {
                FILE* f = fopen("/tmp/d_cpu_moe.bin", "wb");
                if (f) {
                    fwrite(moe.data(), 4, moe.size(), f);
                    fclose(f);
                }
                FILE* f2 = fopen("/tmp/d_cpu_sel.bin", "wb");
                if (f2) {
                    fwrite(sel.data(), 4, n_used, f2);
                    fclose(f2);
                }
                FILE* f3 = fopen("/tmp/d_cpu_w.bin", "wb");
                if (f3) {
                    fwrite(logits.data(), 4, n_exp, f3);
                    fclose(f3);
                }
            }
            if (st.ffn_conv_state.empty())
                st.ffn_conv_state.assign((lcache - 1) * n_embd, 0.f);
            depthwise_conv(moe.data(), lc.ffnpostconv.empty() ? nullptr : lc.ffnpostconv.data(),
                           st.ffn_conv_state, n_embd, lcache, false);
            // golden DUMP_Lxx captures ffn_out (MoE post-conv, before residual add)
            if (const char* ld = std::getenv("INK_DUMP_LAYER")) {
                char fn[256];
                snprintf(fn, sizeof(fn), "%s/DUMP_L%02d.t%d.bin", ld, il, ti);
                FILE* df = fopen(fn, "wb");
                if (df) {
                    fwrite(moe.data(), sizeof(float), moe.size(), df);
                    fclose(df);
                }
            }
            for (int i = 0; i < n_embd; ++i)
                x[i] += moe[i];
            if (std::getenv("INK_DUMP_X")) {
                char fn[256];
                snprintf(fn, sizeof(fn), "/tmp/x_cpu_L%02d_t%d.bin", il, ti);
                FILE* df = fopen(fn, "wb");
                if (df) {
                    fwrite(x.data(), sizeof(float), x.size(), df);
                    fclose(df);
                }
            }
        }

        // ---- output ----
        // llama.cpp: cur = reshape(mix(blocks, cur, output_res_query))
        if (!s_out_res_q.empty()) {
            std::vector<std::vector<float>> omix;
            depth_mix(current_blocks, x, s_out_res_q, 1, n_embd, omix);
            if (!omix.empty())
                x = omix[0];
        }
        rmsnorm_vec(x.data(), x.data(), n_embd, out_norm.empty() ? nullptr : out_norm.data(), kEps);
        std::vector<float> logits(vocab, 0.f);
        if (!out_w.empty())
            gemv_f32(out_w.data(), x.data(), logits.data(), vocab, n_embd);
        float cap = cfg.f_final_logit_softcapping;
        if (cap > 0.f)
            for (float& v : logits)
                v = cap * std::tanh(v / cap);
        result = logits;
    }

    if (const char* dump = std::getenv("INK_DUMP")) {
        FILE* tf = fopen("/tmp/ink_forge_tokens.txt", "w");
        if (tf) {
            for (int t : toks)
                fprintf(tf, "%d ", t);
            fclose(tf);
        }
        FILE* f = fopen(dump, "wb");
        if (f) {
            fwrite(result.data(), sizeof(float), result.size(), f);
            fclose(f);
        }
    }

    if (do_timing) {
        std::fprintf(stderr, "[INK_TIMING] moe_up=%.0fms moe_dn=%.0fms situ=%.0fms\n", t_moe_up,
                     t_moe_dn, t_situ);
        std::fprintf(
            stderr,
            "[EXPERT_TIMING] calls=%.0f alloc=%.0f copy=%.0f dequant=%.0f matmul=%.0f d2h=%.0f\n",
            g_et.calls, g_et.alloc, g_et.copy, g_et.dequant, g_et.matmul, g_et.d2h);
    }
    // Sparse logits: only the final prompt token's logits are meaningful. The
    // generator samples from the LAST row; returning a [n_tokens, vocab] tensor
    // with only one row filled would make it read zeros (token 0 == "!").
    auto out = std::make_shared<Tensor>(
        DataType::FP32, std::vector<int64_t>{1, (int64_t)cfg.vocab_size}, DeviceType::CPU);
    std::memcpy(out->data(), result.data(), result.size() * sizeof(float));
    return out;
}

// ============================================================================
// Device-resident forward: hidden, block bank, KV cache and conv state stay on
// GPU across all 48 visits. Enabled with INK_GPU_RESIDENT=1; the validated CPU
// path above remains the fallback.
// ============================================================================
#ifdef USE_CUDA

// Per-physical-layer device weights (FP32 control tensors + quantized proj weights).
struct DevLayerW {
    TensorPtr wq, wk, wv, wo, gate, rel, sink, gate_inp;  // device (quantized)
    TensorPtr qclip, relclip, relbias, anorm, qnorm, knorm, vnorm, ffnnorm;
    TensorPtr kconv, vconv, postconv, ffnpostconv;
    TensorPtr loop_down[4], loop_gain[4], loop_forget[4];
    TensorPtr arq, frq, kdyn, vdyn;
    TensorPtr exp_b, up_s, down_s;
};

static TensorPtr dev_f32(const std::vector<float>& v, int64_t n) {
    auto t = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{n}, DeviceType::CUDA);
    if (n > 0)
        cudaMemcpy(t->data(), v.data(), (size_t)n * sizeof(float), cudaMemcpyHostToDevice);
    return t;
}
static TensorPtr dev_zeros(int64_t n) {
    auto t = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{1, n}, DeviceType::CUDA);
    cudaMemset(t->data(), 0, (size_t)n * sizeof(float));
    return t;
}
static TensorPtr dev_copy_new(const TensorPtr& src, int64_t n) {
    auto t = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{n}, DeviceType::CUDA);
    cudaMemcpy(t->data(), src->data(), (size_t)n * sizeof(float), cudaMemcpyDeviceToDevice);
    return t;
}
// device tensor view [rows, cols] -> re-shaped [1, rows*cols] for GEMV callers
static TensorPtr dev_flat(const TensorPtr& t, int64_t n) {
    return std::make_shared<Tensor>(t->dtype(), std::vector<int64_t>{1, n}, DeviceType::CUDA);
}

TensorPtr InklingEngine::forward_request_gpu(const ForwardRequest& req) {
    const auto& cfg = model_.config();
    const int E = cfg.hidden_dim, H = cfg.num_heads, KV = cfg.num_kv_heads;
    const int HD = cfg.head_dim, NF = cfg.expert_feed_forward_length;
    const int NE = cfg.n_expert, NU = cfg.n_expert_used;
    const int RL = cfg.relative_length, RE = cfg.relative_extent;
    const int LC = cfg.shortconv_l_cache;
    const int BS = cfg.attn_res_block_size ? cfg.attn_res_block_size : 6;
    const int CS = cfg.loop_start, CE = cfg.loop_end, NC = CE - CS;
    const int NP = cfg.loop_phys_layers ? cfg.loop_phys_layers : cfg.num_layers;
    const int NL = cfg.num_layers;
    const int vocab = cfg.vocab_size;
    const int max_seq = std::max(64, (int)req.start_pos + (int)req.n_tokens + 8);
    const int max_blocks = NL + 2;

    // Ensure the CPU-side dequant cache is populated (shared with CPU path).
    if (g_cache.size() < (size_t)NP)
        g_cache.resize(NP);
    for (int p = 0; p < NP; ++p) {
        auto& c = g_cache[p];
        if (c.ready)
            continue;
        const auto& lw = weights_.layers[p];
        c.wq = to_f32(lw.get("wq"));
        c.wk = to_f32(lw.get("wk"));
        c.wv = to_f32(lw.get("wv"));
        c.wo = to_f32(lw.get("wo"));
        c.gate = to_f32(lw.get("attn_gate"));
        c.qclip = to_f32(lw.get("attn_q_clip"));
        c.rel = to_f32(lw.get("attn_rel"));
        c.relbias = to_f32(lw.get("attn_rel_bias"));
        c.relclip = to_f32(lw.get("attn_rel_clip"));
        c.sink = to_f32(lw.get("attn_sink_proj"));
        c.kconv = to_f32(lw.get("attn_k_conv"));
        c.vconv = to_f32(lw.get("attn_v_conv"));
        c.postconv = to_f32(lw.get("attn_post_conv"));
        c.ffnpostconv = to_f32(lw.get("ffn_post_conv"));
        c.anorm = to_f32(lw.get("attn_norm"));
        c.qnorm = to_f32(lw.get("attn_q_norm"));
        c.knorm = to_f32(lw.get("attn_k_norm"));
        c.vnorm = to_f32(lw.get("attn_v_norm"));
        c.ffnnorm = to_f32(lw.get("ffn_norm"));
        c.gate_inp = to_f32(lw.get("ffn_gate_inp"));
        c.exp_b = to_f32(lw.get("ffn_exp_probs_b"));
        c.up_s = to_f32(lw.get("ffn_gate_up_exps_s"));
        c.down_s = to_f32(lw.get("ffn_down_exps_s"));
        static const char* mods[4] = {"attn", "k", "v", "mlp"};
        for (int m = 0; m < 4; ++m) {
            std::string pre = std::string("loop_") + mods[m] + "_";
            c.loop_down[m] = to_f32(lw.get(pre + "down"));
            c.loop_gain[m] = to_f32(lw.get(pre + "gain"));
            c.loop_forget[m] = to_f32(lw.get(pre + "forget"));
        }
        c.arq = to_f32(lw.get("attn_res_query"));
        c.frq = to_f32(lw.get("ffn_res_query"));
        c.kdyn_proj = to_f32(lw.get("attn_k_conv_proj"));
        c.vdyn_proj = to_f32(lw.get("attn_v_conv_proj"));
        c.ready = true;
    }

    // ---- device weight cache (uploaded once) ----
    static std::vector<DevLayerW> dw;
    static TensorPtr d_tok_norm, d_out_norm, d_out_res_q, d_emb, d_out_w;
    static std::vector<float> s_emb_fp32;  // host FP32 embedding (built once)
    static TensorPtr d_lrq, d_lkvq;
    if (dw.empty()) {
        dw.resize(NP);
        for (int p = 0; p < NP; ++p) {
            auto& d = dw[p];
            const auto& c = g_cache[p];
            const auto& lw = weights_.layers[p];
            auto q = [&](const char* k) -> TensorPtr {
                auto t = lw.get(k);
                if (!t)
                    return nullptr;
                auto d = std::make_shared<Tensor>(t->dtype(), t->shape(), DeviceType::CUDA);
                cudaMemcpy(d->data(), t->data(), t->nbytes(),
                           t->device() == DeviceType::CUDA ? cudaMemcpyDeviceToDevice
                                                           : cudaMemcpyHostToDevice);
                return d;
            };
            auto reshape = [&](const char* k, int64_t o, int64_t in) -> TensorPtr {
                auto t = q(k);
                if (!t)
                    return nullptr;
                if (t->ndim() == 2 && t->shape()[0] == o && t->shape()[1] == in)
                    return t;
                auto r = std::make_shared<Tensor>(t->dtype(), std::vector<int64_t>{o, in},
                                                  DeviceType::CUDA);
                cudaMemcpy(r->data(), t->data(), t->nbytes(), cudaMemcpyDeviceToDevice);
                return r;
            };
            d.wq = reshape("wq", (int64_t)H * HD, E);
            d.wk = reshape("wk", (int64_t)KV * HD, E);
            d.wv = reshape("wv", (int64_t)KV * HD, E);
            d.wo = reshape("wo", E, (int64_t)H * HD);
            d.gate = reshape("attn_gate", (int64_t)H * HD, E);
            d.rel = reshape("attn_rel", (int64_t)H * RL, E);
            d.sink = reshape("attn_sink_proj", H, E);
            d.gate_inp = reshape("ffn_gate_inp", NE, E);
            d.qclip = dev_f32(c.qclip, c.qclip.size());
            d.relclip = dev_f32(c.relclip, c.relclip.size());
            d.relbias = dev_f32(c.relbias, c.relbias.size());
            d.anorm = dev_f32(c.anorm, c.anorm.size());
            d.qnorm = dev_f32(c.qnorm, c.qnorm.size());
            d.knorm = dev_f32(c.knorm, c.knorm.size());
            d.vnorm = dev_f32(c.vnorm, c.vnorm.size());
            d.ffnnorm = dev_f32(c.ffnnorm, c.ffnnorm.size());
            d.kconv = dev_f32(c.kconv, c.kconv.size());
            d.vconv = dev_f32(c.vconv, c.vconv.size());
            d.postconv = dev_f32(c.postconv, c.postconv.size());
            d.ffnpostconv = dev_f32(c.ffnpostconv, c.ffnpostconv.size());
            for (int m = 0; m < 4; ++m) {
                d.loop_down[m] = dev_f32(c.loop_down[m], c.loop_down[m].size());
                d.loop_gain[m] = dev_f32(c.loop_gain[m], c.loop_gain[m].size());
                d.loop_forget[m] = dev_f32(c.loop_forget[m], c.loop_forget[m].size());
            }
            d.arq = dev_f32(c.arq, c.arq.size());
            d.frq = dev_f32(c.frq, c.frq.size());
            d.kdyn = std::make_shared<Tensor>(DataType::FP32,
                                              std::vector<int64_t>{(int64_t)KV * LC, (int64_t)E},
                                              DeviceType::CUDA);
            cudaMemcpy(d.kdyn->data(), c.kdyn_proj.data(), c.kdyn_proj.size() * sizeof(float),
                       cudaMemcpyHostToDevice);
            d.vdyn = std::make_shared<Tensor>(DataType::FP32,
                                              std::vector<int64_t>{(int64_t)KV * LC, (int64_t)E},
                                              DeviceType::CUDA);
            cudaMemcpy(d.vdyn->data(), c.vdyn_proj.data(), c.vdyn_proj.size() * sizeof(float),
                       cudaMemcpyHostToDevice);
            d.exp_b = dev_f32(c.exp_b, c.exp_b.size());
            d.up_s = dev_f32(c.up_s, c.up_s.size());
            d.down_s = dev_f32(c.down_s, c.down_s.size());
        }
        auto tok = to_f32(model_.weights().get("token_embd_norm"));
        d_tok_norm = dev_f32(tok, tok.size());
        auto on = to_f32(weights_.output_norm);
        d_out_norm = dev_f32(on, on.size());
        auto oq = to_f32(model_.weights().get("output_res_query"));
        d_out_res_q = dev_f32(oq, oq.size());
        auto lr = to_f32(model_.weights().get("loop_res_query"));
        d_lrq = dev_f32(lr, lr.size());
        auto lk = to_f32(model_.weights().get("loop_kv_res_query"));
        d_lkvq = dev_f32(lk, lk.size());
        // Startup optimization: embedding/output are IQ4_XS (246MB quantized,
        // 1.8GB as FP32). Do NOT upload 1.8GB FP32 matrices. Instead:
        //  - embedding: keep the host FP32 copy (already built for CPU path) and
        //    upload only the one requested row per token (9KB) at lookup time.
        //  - output: keep the quantized weight on device and use the fused
        //    IQ4_XS GEMV, which dequantizes on the fly (no FP32 materialization).
        d_emb = nullptr;  // per-token row uploaded in the loop
        d_out_w = weights_.output_weight;
        if (d_out_w && d_out_w->device() != DeviceType::CUDA) {
            auto c = std::make_shared<Tensor>(d_out_w->dtype(), d_out_w->shape(), DeviceType::CUDA);
            cudaMemcpy(c->data(), d_out_w->data(), d_out_w->nbytes(), cudaMemcpyHostToDevice);
            d_out_w = c;
        }
        if (s_emb_fp32.empty())
            s_emb_fp32 = to_f32(weights_.token_embedding);
    }

    // ---- persistent per-visit device state ----
    if (!gpu_resident_ready_ || (int)dev_layers_.size() != NL) {
        dev_layers_.resize(NL);
        for (int il = 0; il < NL; ++il) {
            auto& d = dev_layers_[il];
            d.k_cache = std::make_shared<Tensor>(
                DataType::FP32, std::vector<int64_t>{max_seq, KV * HD}, DeviceType::CUDA);
            d.v_cache = std::make_shared<Tensor>(
                DataType::FP32, std::vector<int64_t>{max_seq, KV * HD}, DeviceType::CUDA);
            d.k_conv_state = dev_zeros((LC - 1) * KV * HD);
            d.v_conv_state = dev_zeros((LC - 1) * KV * HD);
            d.post_conv_state = dev_zeros((LC - 1) * E);
            d.ffn_conv_state = dev_zeros((LC - 1) * E);
            d.k_cache->zero_();
            d.v_cache->zero_();
            d.n_tokens = 0;
        }
        gpu_resident_ready_ = true;
    }
    if (req.start_pos == 0)
        for (auto& d : dev_layers_) {
            d.k_cache->zero_();
            d.v_cache->zero_();
            d.k_conv_state->zero_();
            d.v_conv_state->zero_();
            d.post_conv_state->zero_();
            d.ffn_conv_state->zero_();
            d.n_tokens = 0;
        }

    // ---- scratch ----
    auto mk = [&](int64_t n) {
        return std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{1, n},
                                        DeviceType::CUDA);
    };
    auto rms = [&](const TensorPtr& x, const TensorPtr& w, TensorPtr out, int rows, int cols) {
        forge::cuda::launch_rms_norm((const float*)x->data(), w ? (const float*)w->data() : nullptr,
                                     (float*)out->data(), rows, cols, kEps);
        return out;
    };
    auto mm = [&](const TensorPtr& x, const TensorPtr& w) { return ops::matmul_transB(x, w); };
    auto tau_at = [&](int pos) {
        double p = (double)(pos + 1) / (double)std::max(1.0f, cfg.log_scale_floor);
        if (p < 1)
            p = 1;
        return 1.0f + cfg.log_scale_alpha * (float)std::log(p);
    };

    int NT = req.n_tokens > 0 ? req.n_tokens : 1;
    std::vector<int> toks(NT, 0);
    if (req.input_ids) {
        auto ic = ensure_cpu(req.input_ids);
        if (ic) {
            const int32_t* p = (const int32_t*)ic->data();
            for (int i = 0; i < NT; ++i)
                toks[i] = p[i];
        }
    }

    std::vector<float> result;
    for (int ti = 0; ti < NT; ++ti) {
        int pos = (int)req.start_pos + ti;
        // embedding + token norm
        auto x =
            std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{1, E}, DeviceType::CUDA);
        cudaMemcpy(x->data(), s_emb_fp32.data() + (size_t)toks[ti] * E, E * sizeof(float),
                   cudaMemcpyHostToDevice);
        rms(x, d_tok_norm, x, 1, E);

        TensorPtr blocks = mk((int64_t)max_blocks * E), prelude = mk((int64_t)max_blocks * E);
        TensorPtr prev_blk = mk((int64_t)max_blocks * E);
        TensorPtr prelude_cur = mk(E), prev_last = mk(E);
        int nb = 0, npre = 0, nprev = 0;

        for (int il = 0; il < NL; ++il) {
            TensorPtr msg_q, msg_k, msg_v, msg_mlp;  // per-visit, as in the CPU path
            int ip = ink_phys_layer(il, CS, CE, NP);
            bool core = (ip >= CS && ip < CE);
            int pass = core ? (il - CS) / NC : 0;
            auto& ds = dev_layers_[il];
            auto& d = dw[ip];

            if (core && ip == CS) {
                if (pass == 0) {
                    cudaMemcpy(prelude_cur->data(), x->data(), E * 4, cudaMemcpyDeviceToDevice);
                    cudaMemcpy(prelude->data(), blocks->data(), (size_t)nb * E * 4,
                               cudaMemcpyDeviceToDevice);
                    npre = nb;
                } else {
                    cudaMemcpy(prev_last->data(), x->data(), E * 4, cudaMemcpyDeviceToDevice);
                    int skip = npre + 1;
                    nprev = nb > skip ? nb - skip : 0;
                    if (nprev > 0)
                        cudaMemcpy(prev_blk->data(),
                                   (const float*)blocks->data() + (size_t)skip * E,
                                   (size_t)nprev * E * 4, cudaMemcpyDeviceToDevice);
                    cudaMemcpy(x->data(), prelude_cur->data(), E * 4, cudaMemcpyDeviceToDevice);
                    cudaMemcpy(blocks->data(), prelude->data(), (size_t)npre * E * 4,
                               cudaMemcpyDeviceToDevice);
                    nb = npre;
                }
            }

            bool is_swa = (ip < (int)cfg.swa_layers.size() && cfg.swa_layers[ip] == 1);
            bool has_msg = msg_q != nullptr;
            // ---- cross-pass messages ----
            if (core && pass > 0 && nprev > 0 && d_lrq && d_lkvq) {
                int row = 2 * (ip - CS);
                auto states = mk((int64_t)(nprev + 1) * E);
                cudaMemcpy(states->data(), prev_blk->data(), (size_t)nprev * E * 4,
                           cudaMemcpyDeviceToDevice);
                cudaMemcpy((float*)states->data() + (size_t)nprev * E, prev_last->data(), E * 4,
                           cudaMemcpyDeviceToDevice);
                auto qa = mk(2 * (int64_t)E), qk = mk(2 * (int64_t)E);
                cudaMemcpy(qa->data(), (const float*)d_lrq->data() + (size_t)row * E, 2 * E * 4,
                           cudaMemcpyDeviceToDevice);
                cudaMemcpy(qk->data(), (const float*)d_lkvq->data() + (size_t)row * E, 2 * E * 4,
                           cudaMemcpyDeviceToDevice);
                auto ma = mk(2 * (int64_t)E), mkv = mk(2 * (int64_t)E);
                forge::cuda::launch_depth_mix((const float*)states->data(),
                                              (const float*)qa->data(), (float*)ma->data(),
                                              nprev + 1, 2, E);
                forge::cuda::launch_depth_mix((const float*)states->data(),
                                              (const float*)qk->data(), (float*)mkv->data(),
                                              nprev + 1, 2, E);
                {
                    float* p = (float*)ma->data();
                    msg_q = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{1, E},
                                                     DeviceType::CUDA);
                    float* p2 = (float*)mkv->data();
                    msg_mlp = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{1, E},
                                                       DeviceType::CUDA);
                    cudaMemcpy(msg_q->data(), p, E * 4, cudaMemcpyDeviceToDevice);
                    cudaMemcpy(msg_mlp->data(), p + E, E * 4, cudaMemcpyDeviceToDevice);
                    msg_k = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{1, E},
                                                     DeviceType::CUDA);
                    msg_v = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{1, E},
                                                     DeviceType::CUDA);
                    cudaMemcpy(msg_k->data(), p2, E * 4, cudaMemcpyDeviceToDevice);
                    cudaMemcpy(msg_v->data(), p2 + E, E * 4, cudaMemcpyDeviceToDevice);
                }
            }

            // ---- attention-input depth mix ----
            int nq = (is_swa && !has_msg) ? 1 : 3;
            auto mixed = mk((int64_t)nq * E);
            if (ip > 0 && nb > 0 && d.arq) {
                int arqnq = is_swa ? 1 : 3;
                auto states = mk((int64_t)(nb + 1) * E);
                cudaMemcpy(states->data(), blocks->data(), (size_t)nb * E * 4,
                           cudaMemcpyDeviceToDevice);
                cudaMemcpy((float*)states->data() + (size_t)nb * E, x->data(), E * 4,
                           cudaMemcpyDeviceToDevice);
                forge::cuda::launch_depth_mix((const float*)states->data(),
                                              (const float*)d.arq->data(), (float*)mixed->data(),
                                              nb + 1, arqnq, E);
                if (is_swa) {
                    for (int j = 1; j < nq; ++j)
                        cudaMemcpy((float*)mixed->data() + (size_t)j * E, mixed->data(), E * 4,
                                   cudaMemcpyDeviceToDevice);
                }
            } else {
                for (int j = 0; j < nq; ++j)
                    cudaMemcpy((float*)mixed->data() + (size_t)j * E, x->data(), E * 4,
                               cudaMemcpyDeviceToDevice);
            }

            // ---- loop control (3 attention inputs) ----
            static const char* mods3[3] = {"attn", "k", "v"};
            TensorPtr ictl[3] = {msg_q, msg_k, msg_v};
            auto h1 = mk(2 * (int64_t)E), hd = mk(std::max(E, cfg.loop_gate_rank)), g = mk(E),
                 f = mk(E);
            for (int j = 0; j < 3 && j < nq; ++j) {
                if (ictl[j])
                    forge::cuda::launch_loop_control(
                        (float*)mixed->data() + (size_t)j * E, (const float*)ictl[j]->data(),
                        (const float*)d.loop_down[j]->data(), (const float*)d.loop_gain[j]->data(),
                        (const float*)d.loop_forget[j]->data(), (float*)h1->data(),
                        (float*)hd->data(), (float*)g->data(), (float*)f->data(), E,
                        cfg.loop_gate_rank);
            }

            // ---- input norms ----
            auto xq = mk(E), xk = mk(E), xv = mk(E);
            {
                const TensorPtr norms[3] = {d.anorm, d.anorm, d.anorm};
                const TensorPtr fullnorm[3] = {d.qnorm, d.knorm, d.vnorm};
                TensorPtr dsts[3] = {xq, xk, xv};
                int nj = (is_swa && !has_msg) ? 1 : 3;
                for (int j = 0; j < nj; ++j) {
                    auto row = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{1, E},
                                                        DeviceType::CUDA);
                    cudaMemcpy(row->data(), (const float*)mixed->data() + (size_t)j * E, E * 4,
                               cudaMemcpyDeviceToDevice);
                    rms(row, is_swa ? norms[j] : fullnorm[j], dsts[j], 1, E);
                }
                if (nj == 1) {
                    cudaMemcpy(xk->data(), xq->data(), E * 4, cudaMemcpyDeviceToDevice);
                    cudaMemcpy(xv->data(), xq->data(), E * 4, cudaMemcpyDeviceToDevice);
                }
            }

            // ---- projections ----
            auto Q = mm(xq, d.wq), Kp = mm(xk, d.wk), V = mm(xv, d.wv), R = mm(xq, d.rel);
            if (il == 0 && std::getenv("INK_DUMP_DETAIL")) {
                const char* names[5] = {"xq", "Q", "K", "V", "R"};
                const TensorPtr arrs[5] = {xq, Q, Kp, V, R};
                for (int z = 0; z < 5; ++z) {
                    char fn[128];
                    snprintf(fn, sizeof(fn), "/tmp/d_gpu_%s.bin", names[z]);
                    std::vector<float> tmp(arrs[z]->numel());
                    cudaMemcpy(tmp.data(), arrs[z]->data(), tmp.size() * 4, cudaMemcpyDeviceToHost);
                    FILE* f = fopen(fn, "wb");
                    if (f) {
                        fwrite(tmp.data(), 4, tmp.size(), f);
                        fclose(f);
                    }
                }
            }
            // dynamic conv taps = xk/xv @ proj^T (only full-attention layers)
            TensorPtr kdyn_t, vdyn_t;
            if (!is_swa && d.kdyn)
                kdyn_t = mm(xk, d.kdyn);
            if (!is_swa && d.vdyn)
                vdyn_t = mm(xv, d.vdyn);
            float invconv = 1.f / sqrtf((float)((is_swa ? 1 : 2) * LC + 1));
            forge::cuda::launch_shortconv((float*)Kp->data(), (const float*)d.kconv->data(),
                                          (float*)ds.k_conv_state->data(), KV * HD, LC, invconv,
                                          kdyn_t ? (const float*)kdyn_t->data() : nullptr, HD);
            forge::cuda::launch_shortconv((float*)V->data(), (const float*)d.vconv->data(),
                                          (float*)ds.v_conv_state->data(), KV * HD, LC, invconv,
                                          vdyn_t ? (const float*)vdyn_t->data() : nullptr, HD);
            if (il == 0 && std::getenv("INK_DUMP_DETAIL")) {
                TensorPtr ar[2] = {Kp, V};
                const char* nm[2] = {"Kconv", "Vconv"};
                for (int z = 0; z < 2; ++z) {
                    char fn[128];
                    snprintf(fn, sizeof(fn), "/tmp/d_gpu_%s.bin", nm[z]);
                    std::vector<float> t(ar[z]->numel());
                    cudaMemcpy(t.data(), ar[z]->data(), t.size() * 4, cudaMemcpyDeviceToHost);
                    FILE* f = fopen(fn, "wb");
                    if (f) {
                        fwrite(t.data(), 4, t.size(), f);
                        fclose(f);
                    }
                }
            }
            // clip
            forge::cuda::launch_l2_clip_rows((const float*)Q->data(), (const float*)d.qclip->data(),
                                             (float*)Q->data(), H, HD, cfg.qk_clip);
            forge::cuda::launch_l2_clip_rows((const float*)Kp->data(), nullptr, (float*)Kp->data(),
                                             KV, HD, cfg.qk_clip);
            forge::cuda::launch_l2_clip_rows((const float*)R->data(),
                                             (const float*)d.relclip->data(), (float*)R->data(), H,
                                             RL, cfg.relative_clip);
            float tau = is_swa ? 1.f : tau_at(pos);
            forge::cuda::launch_scale((float*)Q->data(), tau, H * HD);
            forge::cuda::launch_scale((float*)R->data(), tau, H * RL);
            forge::cuda::launch_rms_norm_unweighted((const float*)V->data(), (float*)V->data(), KV,
                                                    HD, kEps);
            // KV cache write
            cudaMemcpy((float*)ds.k_cache->data() + (size_t)pos * KV * HD, Kp->data(),
                       (size_t)KV * HD * 4, cudaMemcpyDeviceToDevice);
            cudaMemcpy((float*)ds.v_cache->data() + (size_t)pos * KV * HD, V->data(),
                       (size_t)KV * HD * 4, cudaMemcpyDeviceToDevice);
            ds.n_tokens = std::max(ds.n_tokens, pos + 1);
            int n_cached = ds.n_tokens;
            // rel table
            auto table = mk((int64_t)H * RE);
            forge::cuda::launch_ink_rel_table((const float*)R->data(),
                                              (const float*)d.relbias->data(),
                                              (float*)table->data(), H, RL, RE, 1.f);
            // sink
            auto sink = mm(xq, d.sink);
            if (il == 0 && std::getenv("INK_DUMP_DETAIL")) {
                TensorPtr ar[2] = {table, sink};
                const char* nm[2] = {"table", "sink"};
                for (int z = 0; z < 2; ++z) {
                    char fn[128];
                    snprintf(fn, sizeof(fn), "/tmp/d_gpu_%s.bin", nm[z]);
                    std::vector<float> t(ar[z]->numel());
                    cudaMemcpy(t.data(), ar[z]->data(), t.size() * 4, cudaMemcpyDeviceToHost);
                    FILE* f = fopen(fn, "wb");
                    if (f) {
                        fwrite(t.data(), 4, t.size(), f);
                        fclose(f);
                    }
                }
            }
            // attention
            auto attn = mk((int64_t)H * HD);
            int swa_start = is_swa ? std::max(0, n_cached - cfg.n_swa) : 0;
            forge::cuda::launch_attention_rel(
                (const float*)Q->data(), (const float*)ds.k_cache->data(),
                (const float*)ds.v_cache->data(), (const float*)table->data(),
                (const float*)sink->data(), (float*)attn->data(), H, KV, HD, n_cached, RE, pos,
                swa_start);
            if (il == 0 && std::getenv("INK_DUMP_DETAIL")) {
                std::vector<float> t(attn->numel());
                cudaMemcpy(t.data(), attn->data(), t.size() * 4, cudaMemcpyDeviceToHost);
                FILE* f = fopen("/tmp/d_gpu_attn.bin", "wb");
                if (f) {
                    fwrite(t.data(), 4, t.size(), f);
                    fclose(f);
                }
            }
            // gate
            auto gg = mm(xq, d.gate);
            forge::cuda::launch_sigmoid_mul((const float*)gg->data(), (float*)attn->data(),
                                            (float*)attn->data(), H * HD);
            // wo + postconv
            auto wo = mm(attn, d.wo);
            if (il == 0 && std::getenv("INK_DUMP_DETAIL")) {
                std::vector<float> t(wo->numel());
                cudaMemcpy(t.data(), wo->data(), t.size() * 4, cudaMemcpyDeviceToHost);
                FILE* f = fopen("/tmp/d_gpu_wo.bin", "wb");
                if (f) {
                    fwrite(t.data(), 4, t.size(), f);
                    fclose(f);
                }
            }
            forge::cuda::launch_shortconv((float*)wo->data(), (const float*)d.postconv->data(),
                                          (float*)ds.post_conv_state->data(), E, LC,
                                          1.f / sqrtf(LC + 1.f), nullptr, 0);
            if (il == 0 && std::getenv("INK_DUMP_DETAIL")) {
                std::vector<float> t(E);
                cudaMemcpy(t.data(), x->data(), E * 4, cudaMemcpyDeviceToHost);
                FILE* f = fopen("/tmp/d_gpu_xattn.bin", "wb");
                if (f) {
                    fwrite(t.data(), 4, E, f);
                    fclose(f);
                }
            }
            // residual
            if (ip % BS == 0) {
                cudaMemcpy((float*)blocks->data() + (size_t)nb * E, (const float*)x->data(), E * 4,
                           cudaMemcpyDeviceToDevice);
                nb++;
                cudaMemcpy(x->data(), wo->data(), E * 4, cudaMemcpyDeviceToDevice);
            } else
                forge::cuda::launch_scale_accumulate((const float*)wo->data(), (float*)x->data(),
                                                     1.f, E);

            // ---- FFN ----
            auto ffn_in = mk(E);
            if (nb > 0 && d.frq) {
                auto states = mk((int64_t)(nb + 1) * E);
                cudaMemcpy(states->data(), blocks->data(), (size_t)nb * E * 4,
                           cudaMemcpyDeviceToDevice);
                cudaMemcpy((float*)states->data() + (size_t)nb * E, x->data(), E * 4,
                           cudaMemcpyDeviceToDevice);
                forge::cuda::launch_depth_mix((const float*)states->data(),
                                              (const float*)d.frq->data(), (float*)ffn_in->data(),
                                              nb + 1, 1, E);
            } else
                cudaMemcpy(ffn_in->data(), x->data(), E * 4, cudaMemcpyDeviceToDevice);
            if (msg_mlp)
                forge::cuda::launch_loop_control(
                    (float*)ffn_in->data(), (const float*)msg_mlp->data(),
                    (const float*)d.loop_down[3]->data(), (const float*)d.loop_gain[3]->data(),
                    (const float*)d.loop_forget[3]->data(), (float*)h1->data(), (float*)hd->data(),
                    (float*)g->data(), (float*)f->data(), E, cfg.loop_gate_rank);
            auto fnorm = rms(ffn_in, d.ffnnorm, mk(E), 1, E);
            if (il == 0 && std::getenv("INK_DUMP_DETAIL")) {
                TensorPtr ar[2] = {ffn_in, fnorm};
                const char* nm[2] = {"ffnin", "fnorm"};
                for (int z = 0; z < 2; ++z) {
                    char fn[128];
                    snprintf(fn, sizeof(fn), "/tmp/d_gpu_%s.bin", nm[z]);
                    std::vector<float> t(ar[z]->numel());
                    cudaMemcpy(t.data(), ar[z]->data(), t.size() * 4, cudaMemcpyDeviceToHost);
                    FILE* f = fopen(fn, "wb");
                    if (f) {
                        fwrite(t.data(), 4, t.size(), f);
                        fclose(f);
                    }
                }
            }
            // router (device) -> sel/w to host
            auto lg = mm(fnorm, d.gate_inp);
            std::vector<int> sel(NU);
            std::vector<float> ww(NU);
            // One combined D2H instead of two: pack sel(int[NU]) + w(float[NU])
            // into a single device buffer and copy in one synchronous transfer.
            // Halves the 96 sync points per token (D2H was 78ms/token).
            static std::vector<uint8_t> router_host;
            static uint8_t* router_dev = nullptr;
            static size_t router_cap = 0;
            const size_t router_bytes = (size_t)NU * (sizeof(int) + sizeof(float));
            if (router_cap < router_bytes) {
                if (router_dev)
                    cudaFree(router_dev);
                cudaMalloc(&router_dev, router_bytes);
                router_host.resize(router_bytes);
                router_cap = router_bytes;
            }
            int* dsel = (int*)router_dev;
            float* dwt = (float*)(router_dev + (size_t)NU * sizeof(int));
            forge::cuda::launch_ink_router((const float*)lg->data(),
                                           d.exp_b ? (const float*)d.exp_b->data() : nullptr, dsel,
                                           dwt, NE, NU, cfg.moe_weights_scale);
            cudaMemcpy(router_host.data(), router_dev, router_bytes, cudaMemcpyDeviceToHost);
            std::memcpy(sel.data(), router_host.data(), NU * sizeof(int));
            std::memcpy(ww.data(), router_host.data() + NU * sizeof(int), NU * sizeof(float));
            if (std::getenv("INK_EXPERT_TRACE")) {
                FILE* tf = fopen("/tmp/ink_expert_trace.bin", "ab");
                if (tf) {
                    fprintf(tf, "%d %d %d", ti, il, ip);
                    for (int z = 0; z < NU; ++z)
                        fprintf(tf, " %d", sel[z]);
                    fprintf(tf, "\n");
                    fclose(tf);
                }
            }
            if (il == 0 && std::getenv("INK_DUMP_DETAIL")) {
                FILE* f = fopen("/tmp/d_gpu_sel.bin", "wb");
                if (f) {
                    fwrite(sel.data(), 4, NU, f);
                    fclose(f);
                }
                std::vector<float> lgh(lg->numel());
                cudaMemcpy(lgh.data(), lg->data(), lgh.size() * 4, cudaMemcpyDeviceToHost);
                FILE* f2 = fopen("/tmp/d_gpu_lg.bin", "wb");
                if (f2) {
                    fwrite(lgh.data(), 4, lgh.size(), f2);
                    fclose(f2);
                }
            }

            // ---- MoE (same batched device path as CPU-forward) ----
            auto moe = dev_zeros(E);
            const int up_out = 2 * NF;
            auto up_t = weights_.layers[ip].get("ffn_gate_up_exps"),
                 down_t = weights_.layers[ip].get("ffn_down_exps");
            DataType up_dt = up_t ? up_t->dtype() : DataType::FP32,
                     dn_dt = down_t ? down_t->dtype() : DataType::FP32;
            const size_t up_slab = compute_quantized_bytes((int64_t)up_out * E, up_dt);
            const size_t dn_slab = compute_quantized_bytes((int64_t)E * NF, dn_dt);
            // Device-resident LRU cache of quantized expert slabs. For host-resident
            // layers the selected slabs must be H2D'd each visit; ~74% of (layer,expert)
            // pairs repeat within a token, so caching avoids most transfers.
            struct SlabCache {
                enum { CAP = 768 };
                uint8_t* dev = nullptr;
                size_t slab = 0;
                int key[CAP];
                int lru[CAP];
                int tick = 0;
                int used = 0;
                bool init = false;
                void ensure(size_t s) {
                    if (init) {
                        if (s > slab) { /* grow: keep old data by re-copy not needed */
                            cudaFree(dev);
                            slab = s;
                            cudaMalloc(&dev, s * (size_t)CAP);
                            for (int i = 0; i < CAP; ++i) {
                                key[i] = -1;
                                lru[i] = 0;
                            }
                            used = 0;
                            tick = 0;
                        }
                        return;
                    }
                    slab = s;
                    cudaMalloc(&dev, s * (size_t)CAP);
                    for (int i = 0; i < CAP; ++i) {
                        key[i] = -1;
                        lru[i] = 0;
                    }
                    init = true;
                }
                // Return device pointer for (layer,expert,down); H2D only on a miss.
                // Uses a fixed stride `slab` (max of up/down slab sizes) so no
                // reallocation happens when switching between up and down experts.
                uint8_t* get(int layer, int expert, bool down, size_t s, const uint8_t* host_src) {
                    ensure(s);
                    const size_t stride = slab;
                    const int k = (layer * 128 + expert) * 2 + (down ? 1 : 0);
                    for (int i = 0; i < used; ++i)
                        if (key[i] == k) {
                            lru[i] = ++tick;
                            return dev + (size_t)i * stride;
                        }
                    int slot;
                    if (used < CAP) {
                        slot = used++;
                    } else {
                        slot = 0;
                        int oldest = lru[0];
                        for (int i = 1; i < used; ++i)
                            if (lru[i] < oldest) {
                                oldest = lru[i];
                                slot = i;
                            }
                    }
                    key[slot] = k;
                    lru[slot] = ++tick;
                    cudaMemcpy(dev + (size_t)slot * stride, host_src, s, cudaMemcpyHostToDevice);
                    return dev + (size_t)slot * stride;
                }
            };
            static SlabCache slab_cache;
            // Resolve the device pointer of each selected slab, with no D2D copy:
            // device-resident experts point into their weight tensor directly,
            // host experts point into the LRU cache (H2D only on a miss).
            const uint8_t *up_ptr[32], *dn_ptr[32];
            auto resolve = [&](const TensorPtr& w3d, size_t slab, int layer, bool down,
                               const uint8_t** out) {
                if (!w3d) {
                    for (int i = 0; i < NU; ++i)
                        out[i] = nullptr;
                    return;
                }
                const uint8_t* src = (const uint8_t*)w3d->data();
                if (w3d->device() == DeviceType::CUDA) {
                    for (int i = 0; i < NU; ++i)
                        out[i] = src + (size_t)sel[i] * slab;
                } else {
                    for (int i = 0; i < NU; ++i)
                        out[i] =
                            slab_cache.get(layer, sel[i], down, slab, src + (size_t)sel[i] * slab);
                }
            };
            // Fast path: experts for the offloaded layers are already on device.
            // Dequantize directly from the weight tensor with per-expert offsets,
            // avoiding a wasteful D2H -> pinned -> H2D round trip.
            const bool up_dev_res = up_t && up_t->device() == DeviceType::CUDA;
            const bool dn_dev_res = down_t && down_t->device() == DeviceType::CUDA;
            resolve(up_t, up_slab, ip, false, up_ptr);
            resolve(down_t, dn_slab, ip, true, dn_ptr);
            // Fused path: wrap the quantized slab in a Tensor view and let
            // matmul_transB dispatch to the fused Q8_1 GEMV (no 21MB FP32
            // materialization). Falls back to explicit dequant+GEMV for dtypes
            // without a fused kernel (Q2_0/NVFP4 down experts).
            auto fused_gemv = [&](const uint8_t* src, int o, int icol, DataType dt,
                                  const TensorPtr& xv) -> TensorPtr {
                // Build a non-owning CUDA Tensor whose data points at the slab.
                auto t =
                    std::make_shared<Tensor>(dt, std::vector<int64_t>{o, icol}, DeviceType::CUDA);
                // Override the allocation with a view into the cached slab.
                // Tensor has no public set-data; use placement via copy of the
                // slab bytes is NOT acceptable. Instead check the fused kernel
                // registry and call directly with the raw pointer.
                (void)t;
                if (dt == DataType::IQ1_S) {
                    auto out = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{1, o},
                                                        DeviceType::CUDA);
                    forge::cuda::launch_gemv_iq1_s_q8_1((const float*)xv->data(), src,
                                                        (float*)out->data(), icol, o);
                    return out;
                }
                if (dt == DataType::IQ2_S) {
                    auto out = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{1, o},
                                                        DeviceType::CUDA);
                    forge::cuda::launch_gemv_iq2_s_q8_1((const float*)xv->data(), src,
                                                        (float*)out->data(), icol, o);
                    return out;
                }
                if (dt == DataType::IQ2_XXS) {
                    auto out = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{1, o},
                                                        DeviceType::CUDA);
                    forge::cuda::launch_gemv_iq2_xxs_q8_1((const float*)xv->data(), src,
                                                          (float*)out->data(), icol, o);
                    return out;
                }
                if (dt == DataType::IQ2_XS) {
                    auto out = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{1, o},
                                                        DeviceType::CUDA);
                    forge::cuda::launch_gemv_iq2_xs_q8_1((const float*)xv->data(), src,
                                                         (float*)out->data(), icol, o);
                    return out;
                }
                // fallback: explicit dequant + GEMV
                return nullptr;
            };
            // Batch the 8 up GEMVs into 2 fused launches (4 segments each):
            // activation is q8-quantized once, 4 expert slabs computed per launch.
            const bool up_fused = (up_dt == DataType::IQ1_S || up_dt == DataType::IQ2_S ||
                                   up_dt == DataType::IQ2_XXS || up_dt == DataType::IQ3_S);
            TensorPtr up_batch[8];
            if (up_ptr[0] && up_fused) {
                const void* wseg[4];
                float* oseg[4];
                int ns[4] = {up_out, up_out, up_out, up_out};
                for (int i = 0; i < NU; i += 4) {
                    for (int j = 0; j < 4; ++j) {
                        wseg[j] = up_ptr[i + j];
                        up_batch[i + j] = mk(up_out);
                        oseg[j] = (float*)up_batch[i + j]->data();
                    }
                    forge::cuda::launch_gdn_proj_fused_dt(up_dt, (const float*)fnorm->data(), wseg,
                                                          oseg, ns, 4, E);
                }
            }
            if (up_ptr[0] && dn_ptr[0]) {
                for (int i = 0; i < NU; ++i) {
                    const uint8_t* ub = up_ptr[i];
                    const uint8_t* db2 = dn_ptr[i];
                    auto u = up_fused ? up_batch[i] : fused_gemv(ub, up_out, E, up_dt, fnorm);
                    if (!u) {  // fallback dequant+GEMV
                        auto t = std::make_shared<Tensor>(
                            DataType::FP32, std::vector<int64_t>{up_out, E}, DeviceType::CUDA);
                        switch (up_dt) {
                        case DataType::Q2_0:
                            forge::cuda::launch_dequant_q2_0_matrix(ub, (float*)t->data(), up_out,
                                                                    E);
                            break;
                        case DataType::NVFP4:
                            forge::cuda::launch_dequant_nvfp4_matrix(ub, (float*)t->data(), up_out,
                                                                     E);
                            break;
                        default:
                            forge::cuda::launch_dequant_iq1_s_matrix(ub, (float*)t->data(), up_out,
                                                                     E);
                            break;
                        }
                        u = ops::matmul_transB(fnorm, t);
                    }
                    if (!u)
                        continue;
                    if (il == 0 && i == 0 && std::getenv("INK_DUMP_DETAIL")) {
                        std::vector<float> t(u->numel());
                        cudaMemcpy(t.data(), u->data(), t.size() * 4, cudaMemcpyDeviceToHost);
                        FILE* f = fopen("/tmp/d_gpu_up0.bin", "wb");
                        if (f) {
                            fwrite(t.data(), 4, t.size(), f);
                            fclose(f);
                        }
                    }
                    float usc = 1.f;
                    if (g_cache[ip].up_s.size() > (size_t)sel[i])
                        usc = g_cache[ip].up_s[sel[i]];
                    if (usc != 1.f)
                        forge::cuda::launch_scale((float*)u->data(), usc, up_out);
                    auto ac = mk(NF);
                    forge::cuda::launch_situ_multiply(
                        (const float*)u->data(), (const float*)u->data() + NF, (float*)ac->data(),
                        cfg.situ_beta, cfg.situ_linear_beta, NF);
                    auto dnw = fused_gemv(db2, E, NF, dn_dt, ac);
                    if (!dnw) {
                        if (dn_dt == DataType::Q2_0) {
                            dnw = std::make_shared<Tensor>(
                                DataType::FP32, std::vector<int64_t>{1, E}, DeviceType::CUDA);
                            forge::cuda::launch_gemv_q2_0((const float*)ac->data(), db2,
                                                          (float*)dnw->data(), NF, E);
                        } else {
                            auto t = std::make_shared<Tensor>(
                                DataType::FP32, std::vector<int64_t>{E, NF}, DeviceType::CUDA);
                            switch (dn_dt) {
                            case DataType::NVFP4:
                                forge::cuda::launch_dequant_nvfp4_matrix(db2, (float*)t->data(), E,
                                                                         NF);
                                break;
                            default:
                                forge::cuda::launch_dequant_iq1_s_matrix(db2, (float*)t->data(), E,
                                                                         NF);
                                break;
                            }
                            dnw = ops::matmul_transB(ac, t);
                        }
                    }
                    if (!dnw)
                        continue;
                    if (il == 0 && i == 0 && std::getenv("INK_DUMP_DETAIL")) {
                        std::vector<float> t(ac->numel());
                        cudaMemcpy(t.data(), ac->data(), t.size() * 4, cudaMemcpyDeviceToHost);
                        FILE* f = fopen("/tmp/d_gpu_act0.bin", "wb");
                        if (f) {
                            fwrite(t.data(), 4, t.size(), f);
                            fclose(f);
                        }
                        std::vector<float> t2(dnw->numel());
                        cudaMemcpy(t2.data(), dnw->data(), t2.size() * 4, cudaMemcpyDeviceToHost);
                        FILE* f2 = fopen("/tmp/d_gpu_dn0.bin", "wb");
                        if (f2) {
                            fwrite(t2.data(), 4, t2.size(), f2);
                            fclose(f2);
                        }
                    }
                    float dsc = 1.f;
                    if (g_cache[ip].down_s.size() > (size_t)sel[i])
                        dsc = g_cache[ip].down_s[sel[i]];
                    forge::cuda::launch_scale_accumulate((const float*)dnw->data(),
                                                         (float*)moe->data(), ww[i] * dsc, E);
                }
            }
            if (il == 0 && std::getenv("INK_DUMP_DETAIL")) {
                std::vector<float> t(moe->numel());
                cudaMemcpy(t.data(), moe->data(), t.size() * 4, cudaMemcpyDeviceToHost);
                FILE* f = fopen("/tmp/d_gpu_moe.bin", "wb");
                if (f) {
                    fwrite(t.data(), 4, t.size(), f);
                    fclose(f);
                }
            }
            forge::cuda::launch_shortconv((float*)moe->data(), (const float*)d.ffnpostconv->data(),
                                          (float*)ds.ffn_conv_state->data(), E, LC,
                                          1.f / sqrtf(LC + 1.f), nullptr, 0);
            forge::cuda::launch_scale_accumulate((const float*)moe->data(), (float*)x->data(), 1.f,
                                                 E);
            if (std::getenv("INK_DUMP_X")) {
                char fn[256];
                snprintf(fn, sizeof(fn), "/tmp/x_gpu_L%02d_t%d.bin", il, ti);
                std::vector<float> tmp(E);
                cudaMemcpy(tmp.data(), x->data(), E * 4, cudaMemcpyDeviceToHost);
                FILE* df = fopen(fn, "wb");
                if (df) {
                    fwrite(tmp.data(), sizeof(float), E, df);
                    fclose(df);
                }
            }
        }

        // ---- output ----
        auto omix = mk(E);
        if (d_out_res_q) {
            auto states = mk((int64_t)(nb + 1) * E);
            cudaMemcpy(states->data(), blocks->data(), (size_t)nb * E * 4,
                       cudaMemcpyDeviceToDevice);
            cudaMemcpy((float*)states->data() + (size_t)nb * E, x->data(), E * 4,
                       cudaMemcpyDeviceToDevice);
            forge::cuda::launch_depth_mix((const float*)states->data(),
                                          (const float*)d_out_res_q->data(), (float*)omix->data(),
                                          nb + 1, 1, E);
        } else
            cudaMemcpy(omix->data(), x->data(), E * 4, cudaMemcpyDeviceToDevice);
        rms(omix, d_out_norm, omix, 1, E);
        auto logits_dev = std::make_shared<Tensor>(
            DataType::FP32, std::vector<int64_t>{1, (int64_t)vocab}, DeviceType::CUDA);
        if (d_out_w && d_out_w->dtype() == DataType::IQ4_XS)
            forge::cuda::launch_gemv_iq4_xs_q8_1((const float*)omix->data(), d_out_w->data(),
                                                 (float*)logits_dev->data(), E, vocab);
        else
            logits_dev = mm(omix, d_out_w);
        float cap = cfg.f_final_logit_softcapping;
        std::vector<float> logits(vocab);
        cudaMemcpy(logits.data(), logits_dev->data(), (size_t)vocab * sizeof(float),
                   cudaMemcpyDeviceToHost);
        if (cap > 0.f)
            for (float& v : logits)
                v = cap * std::tanh(v / cap);
        result = logits;
    }

    if (const char* dump = std::getenv("INK_DUMP")) {
        FILE* f = fopen(dump, "wb");
        if (f) {
            fwrite(result.data(), sizeof(float), result.size(), f);
            fclose(f);
        }
    }
    auto out = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{1, (int64_t)vocab},
                                        DeviceType::CPU);
    std::memcpy(out->data(), result.data(), result.size() * sizeof(float));
    return out;
}
#endif

}  // namespace forge
