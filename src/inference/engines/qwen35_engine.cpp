#include "forge/engines/qwen35_engine.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "forge/inference/layers/ffn_executor.h"
#include "forge/inference/tensor_device_utils.h"
#include "forge/logger.h"
#include "forge/operators.h"
#include "forge/perf_profiler.h"

#ifdef USE_CUDA
#include <cuda_runtime.h>
#endif

namespace forge {

Qwen35Engine::Qwen35Engine(Model& model, InferenceContext& ctx)
    : TransformerEngine(model, ctx),
      recurrent_memory_(*memory_.recurrent()),
      full_attention_(kv_cache_, kv_memory_.get()),
      linear_attention_(recurrent_memory_) {
    if (!init_weights()) {
        throw std::runtime_error("Qwen35Engine: failed to initialize weights");
    }
    recurrent_memory_.init(model_.config(), weights_);
    graph_runtime_.set_recurrent_memory(&recurrent_memory_);
    init_mtp();
}

bool Qwen35Engine::init_weights() {
    return weights_.init(model_.weights(), model_.config());
}

void Qwen35Engine::reset() {
    kv_cache_.reset();
    set_kv_cache_initialized(false);
    // Paged KV storage must be cleared here too (the base class reset that does
    // this is overridden by qwen35). Without it, a second generation reuses stale
    // pages and corrupts attention.
    if (kv_memory_) {
        kv_memory_->storage().reset();
    }
    // recurrent state 由 InferenceContext 的 memory 持有, 但 engine 仍需触发 reset。
    // memory_->reset() 会在 context 层调用, 这里不需要重复。
}

TensorPtr Qwen35Engine::forward_layer(const TensorPtr& hidden,
                                      const LayerExecutionContext& lctx) {
    const auto& cfg = lctx.config;
    const auto& lw = lctx.weights;

    // FORGE_EMBED_DUMP=1: layer 0's input IS the embedding output. Dump it
    // element-wise to compare against llama-debug's "model.input_embed".
    if (lctx.layer_idx == 0 && std::getenv("FORGE_EMBED_DUMP")) {
        TensorPtr c = hidden;
        if (c->device() == DeviceType::CUDA) {
            auto cpu = std::make_shared<Tensor>(DataType::FP32, c->shape(), DeviceType::CPU);
            cpu->copy_from(*c);
            c = cpu;
        }
        const float* p = static_cast<const float*>(c->data());
        const size_t n = static_cast<size_t>(c->numel());
        double sum = 0.0, sq = 0.0;
        for (size_t i = 0; i < n; ++i) {
            sum += p[i];
            sq += double(p[i]) * p[i];
        }
        const double mean = sum / std::max<size_t>(n, 1);
        const double stdv = std::sqrt(std::max(0.0, sq / std::max<size_t>(n, 1) - mean * mean));
        fprintf(stderr, "[embed] n=%zu sum=%.6f mean=%.6f std=%.6f first=", n, sum, mean, stdv);
        for (int i = 0; i < 8 && i < (int)n; ++i)
            fprintf(stderr, " %.6f", p[i]);
        fprintf(stderr, "\n");
    }

    if (!lw.attn_norm()) {
        LOG_ERROR("Qwen35Engine: layer " + std::to_string(lctx.layer_idx) + " missing attn_norm");
        return hidden;
    }

    auto normed = ops::rms_norm(hidden, lw.attn_norm(), cfg.rms_norm_eps);

    TensorPtr attn_out;
    if (lw.layer_type == LayerType::FullAttention) {
        attn_out = full_attention_.attend(normed, lctx);
    } else {
        attn_out = linear_attention_.apply(normed, lctx);
    }
    if (!attn_out) {
        return hidden;
    }

    auto hidden_after_attn = ops::add(hidden, attn_out);
    auto out = apply_ffn(hidden_after_attn, lctx);
    if (std::getenv("FORGE_LAYER_DUMP")) {
        TensorPtr c = out;
        if (c && c->device() == DeviceType::CUDA) {
            auto cpu = std::make_shared<Tensor>(DataType::FP32, c->shape(), DeviceType::CPU);
            cpu->copy_from(*c);
            c = cpu;
        }
        if (c) {
            const float* p = static_cast<const float*>(c->data());
            const size_t n = static_cast<size_t>(c->numel());
            double sum = 0.0;
            for (size_t i = 0; i < n; ++i)
                sum += p[i];
            fprintf(stderr, "[layer] %d n=%zu sum=%.6f first=%.6f %.6f %.6f %.6f\n",
                    lctx.layer_idx, n, sum, p[0], p[1], p[2], p[3]);
        }
    }
    return out;
}

TensorPtr Qwen35Engine::apply_ffn(const TensorPtr& hidden_after_attn,
                                  const LayerExecutionContext& lctx) {
    const auto& cfg = lctx.config;
    const auto& lw = lctx.weights;

    if (!lw.w1() || !lw.w3() || !lw.w2()) {
        return hidden_after_attn;
    }

    TensorPtr ffn_input = hidden_after_attn;
    if (lw.post_attention_norm()) {
        ffn_input = ops::rms_norm(hidden_after_attn, lw.post_attention_norm(), cfg.rms_norm_eps);
    }

    // Route through FfnExecutor so decode (M=1) uses the fused gate+up and
    // down+residual kernels (single OpenMP region each, x quantized once)
    // instead of four separate matmul/silu/add calls.
    int seq_len = static_cast<int>(ffn_input->shape()[0]);
    TensorPtr ffn_out;
    {
        PERF_SCOPE("layer/ffn");
        ffn_out = FfnExecutor::apply(ffn_input, hidden_after_attn, cfg, lw, seq_len,
                                     lctx.device.type);
    }
    if (FfnExecutor::residual_fused(cfg, lw, seq_len, lctx.device.type)) {
        return ffn_out;
    }
    return ops::add(hidden_after_attn, ffn_out);
}

// =========================================================================
// DeepSeek-MTP style nextn head
// =========================================================================

bool Qwen35Engine::init_mtp() {
    mtp_valid_ = false;
    const auto& cfg = model_.config();
    if (cfg.n_nextn_layers <= 0) {
        return false;
    }

    auto ws = [&](const std::string& k) { return model_.weights().get(k); };

    mtp_eh_proj_ = ws("mtp.eh_proj");
    mtp_enorm_ = ws("mtp.enorm");
    mtp_hnorm_ = ws("mtp.hnorm");
    if (!mtp_eh_proj_ || !mtp_enorm_ || !mtp_hnorm_) {
        LOG_WARN("qwen35: nextn_predict_layers>0 but MTP glue tensors missing; "
                 "MTP drafting disabled");
        return false;
    }
    // Optional explicit copies fall back to the shared trunk weights at use.
    mtp_shared_head_norm_ = ws("mtp.shared_head_norm");
    mtp_shared_head_head_ = ws("mtp.shared_head_head");

    // Decoder layer weights live under the canonical trunk-style keys
    // "layers.{trunk}.*" written by Model::load.
    const int layer_idx = cfg.num_layers;  // first trailing block
    if (!ws("layers." + std::to_string(layer_idx) + ".attn_q")) {
        LOG_WARN("qwen35: MTP decoder layer weights missing for blk." +
                 std::to_string(layer_idx));
        return false;
    }
    LayerWeightInitContext wctx{model_.weights(), cfg, layer_idx, mtp_lw_};
    WeightInitRegistry::instance().init_layer(cfg.arch_type, wctx);

    mtp_kv_layer_ = layer_idx;  // KV slot reserved by init_kv_cache
    mtp_valid_ = true;
    LOG_INFO("qwen35: MTP module initialized (kv layer " + std::to_string(mtp_kv_layer_) + ")");
    return true;
}

TensorPtr Qwen35Engine::mtp_step(int32_t token, const TensorPtr& h_prev, int64_t pos,
                                 int seq_id, TensorPtr* logits_out) {
    if (!mtp_valid_) {
        return nullptr;
    }
    const auto& cfg = model_.config();
    const DeviceType dev = h_prev->device();

    // token -> embedding ([1, H])
    auto ids = std::make_shared<Tensor>(DataType::INT32, std::vector<int64_t>{1},
                                        DeviceType::CPU);
    *static_cast<int32_t*>(ids->data()) = token;
    auto emb_w = model_.weights().get("token_embedding");
    // ops::embedding 的 CPU/CUDA 分支都假定 weight 与 indices 同设备:
    // token_embedding 被 offload 到 GPU 时, 若把 CPU 上的 ids 指针直接喂给
    // CUDA kernel, 会在设备侧索引主机内存 -> cudaMalloc 报 sticky
    // illegal memory access (见 dflash_engine::embed_via_target 同款注释)。
    if (emb_w && ids->device() != emb_w->device()) {
        ids->to_device(emb_w->device());
    }
    auto h = ops::embedding(emb_w, ids);
    if (!h) return nullptr;
    if (h->device() != dev) {
        h->to_device(dev);
    }

    // x = eh_proj([enorm(embed), hnorm(h_prev)])   [1, 2H] -> [1, H]
    auto e = ops::rms_norm(h, mtp_enorm_, cfg.rms_norm_eps);
    auto hn_in = h_prev;
    if (hn_in->device() != dev) hn_in->to_device(dev);
    auto hn = ops::rms_norm(hn_in, mtp_hnorm_, cfg.rms_norm_eps);

    const int64_t H = h->shape()[1];
    auto cat = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{1, 2 * H}, dev);
    float* dst = static_cast<float*>(cat->data());
#ifdef USE_CUDA
    if (dev == DeviceType::CUDA) {
        cudaMemcpyAsync(dst, e->data(), sizeof(float) * H, cudaMemcpyDeviceToDevice);
        cudaMemcpyAsync(dst + H, hn->data(), sizeof(float) * H, cudaMemcpyDeviceToDevice);
    } else {
        std::memcpy(dst, e->data(), sizeof(float) * H);
        std::memcpy(dst + H, hn->data(), sizeof(float) * H);
    }
#else
    std::memcpy(dst, e->data(), sizeof(float) * H);
    std::memcpy(dst + H, hn->data(), sizeof(float) * H);
#endif

    auto x = ops::matmul_transB(cat, mtp_eh_proj_);
    if (!x) return nullptr;
    if (x->device() != dev) x->to_device(dev);

    // Decoder layer with its own KV slot.
    ForwardRequest req = ForwardRequest::from_hidden(/*n_tokens=*/1, pos, seq_id);
    LayerExecutionContext lctx{cfg, mtp_lw_, req, mtp_kv_layer_, DeviceTarget(dev)};
    auto cur = forward_layer(x, lctx);
    if (!cur) return nullptr;

    // Head norm + LM head.
    auto norm_w = mtp_shared_head_norm_ ? mtp_shared_head_norm_
                                        : model_.weights().get("output_norm");
    auto h_next = ops::rms_norm(cur, norm_w, cfg.rms_norm_eps);

    auto lm_head = mtp_shared_head_head_ ? mtp_shared_head_head_
                                         : model_.weights().get("output_weight");
    if (lm_head && lm_head->device() != h_next->device()) {
        h_next->to_device(lm_head->device());
    }
    auto logits = ops::matmul_transB(h_next, lm_head);

    // Keep h_next on the caller's device for chaining.
    if (logits && logits->device() != dev) logits->to_device(dev);
    if (h_next->device() != dev) h_next->to_device(dev);

    if (logits_out) *logits_out = logits;
    return h_next;
}

}  // namespace forge
