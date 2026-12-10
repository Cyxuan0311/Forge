#include "forge/engines/qwen4exp_engine.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

#include "forge/inference/layers/qwen4exp_moe.h"
#include "forge/inference/tensor_device_utils.h"
#include "forge/operator_elementwise.h"

namespace forge {

Qwen4ExpEngine::Qwen4ExpEngine(Model& model, InferenceContext& ctx)
    : Qwen35Engine(model, ctx), hc_(model.config()), ple_(model.config(), model) {
    q4_cfg_ = &model.config();
    std::fprintf(stderr,
                 "[Qwen4Exp] engine init: layers=%d hidden=%d hc=%d low_rank=%d "
                 "experts=%d/%d indexer=%dx%d\n",
                 q4_cfg_->num_layers, q4_cfg_->hidden_dim, q4_cfg_->hc_count, q4_cfg_->hc_low_rank,
                 q4_cfg_->n_expert_used, q4_cfg_->n_expert, q4_cfg_->indexer_head_count,
                 q4_cfg_->indexer_key_length);
}

void Qwen4ExpEngine::reset() {
    Qwen35Engine::reset();
    streams_.reset();
    ple_.reset();
}

TensorPtr Qwen4ExpEngine::forward_layer(const TensorPtr& hidden,
                                        const LayerExecutionContext& lctx) {
    const auto& cfg = *q4_cfg_;
    const int i = lctx.layer_idx;
    const auto& lw = lctx.weights;

    // A/B escape hatch: keep qwen4exp attention/MoE weights but replace the
    // reconstructed 4-stream mHC residual with an ordinary single-stream one.
    static const bool mhc_disabled_by_env = std::getenv("FORGE_NO_MHC") != nullptr;
    if (mhc_disabled_by_env) {
        TensorPtr attn_out;
        if (lw.layer_type == LayerType::FullAttention)
            attn_out = full_attention_.attend(hidden, lctx);
        else
            attn_out = linear_attention_.apply(hidden, lctx);
        if (!attn_out)
            return hidden;
        auto h = ops::add(hidden, attn_out);
        auto ffn_out = Qwen4ExpMoe::apply(h, *q4_cfg_, lw, lctx, this);
        if (!ffn_out)
            return h;
        return ops::add(h, ffn_out);
    }

    if (i == 0 || !streams_ || static_cast<int>(streams_->shape()[0]) != lctx.seq_len())
        streams_ = hc_.init_streams(hidden, DeviceType::CPU);

    // Per-layer n-gram embedding injection (ple.layers, usually {1}). It folds
    // hashed n-gram information into the residual streams before the layer's
    // attention/FFN sublayers consume them.
    if (std::find(q4_cfg_->ple_layers.begin(), q4_cfg_->ple_layers.end(), i) !=
        q4_cfg_->ple_layers.end()) {
        ple_.apply(lctx, &streams_);
    }

    TensorPtr branch, code;
    if (!hc_.pre(streams_, lw, "attn", lctx, &branch, &code)) {
        // No mHC weights (e.g. an MTP/aux block): plain single-stream layer.
        return Qwen35Engine::forward_layer(hidden, lctx);
    }

    TensorPtr attn_out;
    if (lw.layer_type == LayerType::FullAttention) {
        attn_out = full_attention_.attend(branch, lctx);
    } else {
        attn_out = linear_attention_.apply(branch, lctx);
    }
    if (!attn_out)
        return hidden;
    streams_ = hc_.post(streams_, attn_out, code, "attn", DeviceType::CPU);

    if (!hc_.pre(streams_, lw, "ffn", lctx, &branch, &code))
        return hidden;
    TensorPtr ffn_out = Qwen4ExpMoe::apply(branch, *q4_cfg_, lw, lctx, this);
    if (ffn_out)
        streams_ = hc_.post(streams_, ffn_out, code, "ffn", DeviceType::CPU);

    if (i == cfg.num_layers - 1) {
        TensorPtr out = hc_.collapse(streams_, model_, lctx.device);
        streams_.reset();
        return out;
    }
    // Intermediate layers keep the streams as engine state; the return value is
    // only forwarded to the next layer, which ignores it (hidden_ is unused).
    return hidden;
}

}  // namespace forge
