#pragma once

// MuseSparkGraphBuilder: typed CUDA-graph decode layer for Muse-Spark
// (MobileLLM-R2). Mirrors MuseSparkEngine::forward_layer node for node so that
// the captured graph is numerically equivalent to the imperative path:
//   norm -> QKV + per-head QK-norm -> RoPE -> KV -> attention ->
//   weightless per-head norm -> sigmoid gate -> wo -> weightless post norm ->
//   residual (alpha/beta) -> latent MoE (single expert) -> latent up ->
//   scale + weightless post norm -> residual (alpha/beta).

#include "forge/inference/graph/layer_graph_builder.h"

namespace forge {

class MuseSparkGraphBuilder : public LayerGraphBuilder {
public:
    std::string name() const override { return "muse-spark"; }

    int build_layer(const GraphBuildContext& bctx) override;

    int build_output(ComputeGraph& graph, int hidden_idx, const ModelWeights& weights,
                     const ModelConfig& cfg, DeviceType dev) override;
};

}  // namespace forge
