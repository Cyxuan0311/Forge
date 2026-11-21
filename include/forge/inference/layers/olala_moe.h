#pragma once

// Olala latent-MoE block (CPU): sigmoid router with per-expert bias, top-k
// (DeepSeek-V3 style), rank-reduced expert up/down with ReLU^2, shared expert,
// and latent up-projection. No persistent state.

#include "forge/inference/layer_execution_context.h"
#include "forge/model.h"

namespace forge {

TensorPtr olala_moe(const TensorPtr& x, const LayerExecutionContext& lctx);
#ifdef USE_CUDA
TensorPtr olala_moe_cuda(const TensorPtr& x, const LayerExecutionContext& lctx);
#endif

}  // namespace forge
