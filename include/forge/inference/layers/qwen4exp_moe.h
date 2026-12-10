#pragma once

// Qwen4-EXP MoE FFN: softmax top-k router, fused/quantized expert paths and a
// SiLU shared expert with a sigmoid input gate.
//
// Extracted from Qwen4ExpEngine::apply_moe. The optional TransformerEngine
// pointer preserves the expert-activation hook used by the paging phase.

#include "forge/inference/layer_execution_context.h"
#include "forge/model.h"

namespace forge {

class TransformerEngine;

class Qwen4ExpMoe {
public:
    static TensorPtr apply(const TensorPtr& x, const ModelConfig& cfg, const LayerWeights& lw,
                           const LayerExecutionContext& lctx, TransformerEngine* engine = nullptr);
};

}  // namespace forge
