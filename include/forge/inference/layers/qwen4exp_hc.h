#pragma once

// Qwen4-EXP hyper-connections (mHC) residual algebra.
//
// Extracted from Qwen4ExpEngine. The mixer is stateless: streams remain engine
// state, while this class only builds a layer input, injects a sublayer output
// back into the streams, and collapses streams at the final layer.

#include <unordered_map>

#include "forge/inference/layer_execution_context.h"
#include "forge/model.h"

namespace forge {

class Qwen4ExpHcMixer {
public:
    explicit Qwen4ExpHcMixer(const ModelConfig& cfg) : cfg_(&cfg) {}

    TensorPtr init_streams(const TensorPtr& hidden, DeviceTarget dev) const;

    bool pre(const TensorPtr& streams, const LayerWeights& lw, const char* tag,
             const LayerExecutionContext& lctx, TensorPtr* branch, TensorPtr* code) const;

    TensorPtr post(const TensorPtr& streams, const TensorPtr& sub_out, const TensorPtr& code,
                   const char* tag, DeviceTarget dev) const;

    TensorPtr collapse(const TensorPtr& streams, const Model& model, DeviceTarget dev) const;

private:
    static TensorPtr grouped_norm(const TensorPtr& streams, const TensorPtr& gamma, int H, int S,
                                  float eps);

    TensorPtr cpu_weight(const TensorPtr& w) const;

    const ModelConfig* cfg_ = nullptr;
    mutable std::unordered_map<const Tensor*, TensorPtr> weight_cache_;
};

}  // namespace forge
