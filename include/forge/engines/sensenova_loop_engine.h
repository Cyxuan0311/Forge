#pragma once

// SensenovaLoopEngine: Fish SenseNova-Loop-9B (looped block + two-stream mHC +
// hybrid GDN/full attention). Inherits Qwen35Engine to reuse its KV cache,
// recurrent (GDN) memory, MTP and quantized weight infrastructure. Overrides
// the layer-driving loop to implement the 56-execution loop with mHC routing.
//
// The attention/FFN *sublayers* are single-stream (reference routes a single
// branch out of the two streams, norms it, runs the sublayer, then merges back),
// so Qwen35's existing sublayer components are reused unchanged.

#include <vector>

#include "forge/engines/qwen35_engine.h"

namespace forge {

class SensenovaLoopEngine : public Qwen35Engine {
public:
    SensenovaLoopEngine(Model& model, InferenceContext& ctx);
    std::string name() const override { return "sensenova_loop"; }

    // The whole-layer graph closures pre-allocate dst tensors with the GPU
    // layout; under mixed CPU/GPU offload the CPU layers can write out of
    // bounds. Like Gemma4, require all layers on the same device for graph
    // decode (partial offload falls back to the imperative path).
    bool graph_requires_full_offload() const override { return true; }

    TensorPtr forward_request(const ForwardRequest& req) override;
    void reset() override;

protected:
    // One execution layer: plain Qwen35 layer or one mHC-wrapped attention+FFN
    // pair. Used by both the imperative loop and the whole-layer graph builder.
    TensorPtr forward_layer(const TensorPtr& hidden,
                            const LayerExecutionContext& lctx) override;

private:
    // Run one mHC-wrapped attention or FFN sublayer for the current token(s).
    // a, b are the two residual streams (updated in place). w/bias are the
    // router tensors for this sublayer; norm_w is the sublayer input norm.
    void mhcSublayer(TensorPtr& a, TensorPtr& b, int layer_idx,
                     const TensorPtr& w, const TensorPtr& bias,
                     const TensorPtr& norm_w, bool is_attn,
                     const ForwardRequest& req, DeviceTarget dev);

    const ModelConfig* sn_cfg_ = nullptr;
    // Streaming mHC state across layers within one forward.
    TensorPtr stream_b_;
    bool in_mhc_ = false;
};

}  // namespace forge
