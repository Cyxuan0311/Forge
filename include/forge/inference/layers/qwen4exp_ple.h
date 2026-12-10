#pragma once

// Qwen4-EXP PLE: hashed n-gram per-layer embedding injection.
//
// Extracted from Qwen4ExpEngine. This module owns the PLE weights and the
// per-sequence token history; it mutates the residual stream tensor passed by
// the engine at configured PLE layers.

#include <cstdint>
#include <unordered_map>
#include <vector>

#include "forge/inference/layer_execution_context.h"
#include "forge/model.h"

namespace forge {

class Qwen4ExpPle {
public:
    Qwen4ExpPle(const ModelConfig& cfg, Model& model) : cfg_(&cfg), model_(&model) {}

    void reset();
    bool apply(const LayerExecutionContext& lctx, TensorPtr* streams_inout);

private:
    bool weights_ready(const LayerWeights& lw);
    void record_tokens(const LayerExecutionContext& lctx);
    bool build_ngram_feature(const ForwardRequest& req, std::vector<float>* feat);

    static TensorPtr grouped_norm(const TensorPtr& streams, const TensorPtr& gamma, int H, int S,
                                  float eps);

    const ModelConfig* cfg_ = nullptr;
    Model* model_ = nullptr;

    bool ready_ = false;
    bool disabled_ = false;
    bool applied_ = false;
    TensorPtr table_;
    TensorPtr key_;
    TensorPtr value_;
    TensorPtr conv1d_;
    TensorPtr norm_conv_;
    TensorPtr norm_key_;
    TensorPtr norm_query_;
    std::unordered_map<int, std::vector<int32_t>> token_hist_;
    int32_t pad_id_ = 0;
    int dim_ = 0;
    int heads_ = 0;
};

}  // namespace forge
