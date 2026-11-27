#pragma once

#include "forge/inference/graph/layer_graph_builder.h"

namespace forge {

// SenseNova-Loop graph builder. The arch keeps stateful dual-stream mHC and
// GDN recurrence on the engine, so each layer is one whole-layer closure that
// calls engine->graph_forward_layer() (the exact imperative per-layer forward).
// Output norm + projection are typed nodes. The closure nodes are not
// CUDA-Graph-capturable; see docs/sensenova_loop_cuda_perf.md.
class SensenovaLoopGraphBuilder : public LayerGraphBuilder {
public:
    std::string name() const override { return "sensenova_loop"; }

    int build_layer(const GraphBuildContext& bctx) override;

    int build_output(ComputeGraph& graph, int hidden_idx, const ModelWeights& weights,
                     const ModelConfig& cfg, DeviceType dev) override;
};

}  // namespace forge
