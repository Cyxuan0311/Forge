#pragma once

// MuseSparkEngine: Muse-Spark (MobileLLM-R2) decoder layer.
//
// Reuses GenericEngine for the embedding path, KV-cache allocation and the
// final norm / lm_head / logit softcap, but replaces the layer graph:
//   norm -> qkv (+ per-head QK-norm) -> RoPE -> attention -> per-head
//   weightless RMSNorm -> sigmoid(attn_gate * x) -> wo -> weightless post norm
//   -> norm-preserving residual (alpha/beta) -> latent MoE (single expert)
//   -> latent up -> scale + weightless post norm -> residual (alpha/beta).
// Reference: llama.cpp src/models/muse-spark.cpp.

#include "forge/engines/generic_engine.h"
#include "forge/inference/layers/attention_executor.h"
#include "forge/inference/layers/rope_executor.h"

namespace forge {

class MuseSparkEngine : public GenericEngine {
public:
    MuseSparkEngine(Model& model, InferenceContext& ctx);
    ~MuseSparkEngine() override;

    std::string name() const override { return "muse-spark"; }

protected:
    TensorPtr forward_layer(const TensorPtr& hidden, const LayerExecutionContext& lctx) override;

private:
    RopeExecutor rope_executor_;
    AttentionExecutor attention_executor_;
};

}  // namespace forge
