#pragma once

// Olala Diff-TPA-V2 attention. Consumes a normed residual, runs the low-rank
// TPA K/V expansion + token shift + QK-norm + scalable-softmax causal attention
// (softcap) + differential signal/noise combine + silu gate, then the wo
// projection. State (previous K/V per KV head) is per seq/layer.

#include <unordered_map>
#include <vector>

#include "forge/inference/layer_execution_context.h"
#include "forge/model.h"
#include "forge/tensor.h"

namespace forge {

class OlalaVAttention {
public:
    OlalaVAttention() = default;
    TensorPtr apply(const TensorPtr& normed, const LayerExecutionContext& lctx);
    void reset() {
        kv_state_.clear();
#ifdef USE_CUDA
        kv_state_gpu_.clear();
#endif
    }

private:
    // CPU state: key = seq_id*4096+layer_idx ; value = [K_prev | V_prev].
    struct KVState {
        std::vector<float> data;
    };
    std::unordered_map<int64_t, KVState> kv_state_;
#ifdef USE_CUDA
    // GPU state for the CUDA path (same layout, device tensors).
    std::unordered_map<int64_t, TensorPtr> kv_state_gpu_;
    TensorPtr apply_cuda(const TensorPtr& normed, const LayerExecutionContext& lctx);
#endif
};

}  // namespace forge
