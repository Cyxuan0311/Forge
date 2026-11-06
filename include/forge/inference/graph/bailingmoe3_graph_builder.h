#pragma once

#include "forge/inference/graph/layer_graph_builder.h"

namespace forge {

// Registers the CUDA dst kernels for the BM3_* typed stage nodes. Called from
// create_graph_builder() before any graph is built; idempotent.
void register_bm3_graph_kernels();

// BailingMoE3 (Ling 3.0) graph builder.
//
// bailingmoe3 is a hybrid architecture: each layer is one of three kinds --
//   - GDN/KDA recurrent layer   (head_count_kv[layer] == 0)
//   - absorbed MLA layer        (kv heads == 1)
//   - FFN: dense before leading_dense_block_count layers, MoE (sigmoid router +
//     shared expert) afterwards.
// On top of that it carries whole-model device state (GDN conv state, MLA latent
// history) that lives on the engine and is advanced per token.
//
// The first deliverable is a WHOLE-LAYER CLOSURE: each layer is a single node
// whose compute_fn calls engine->graph_forward_layer(), i.e. the exact
// imperative forward_layer (attention + FFN + residual). This makes
// --cuda-graph produce bit-identical output to the command path and exercises
// the graph execution machinery without any new typed kernels. It deliberately
// does NOT enable a CUDA Graph capture (the closure holds host-side engine state
// updates and dynamic positions), so there is no capture win yet -- but it is
// the correct, low-risk baseline from which individual ops (MLA low-rank
// projection, GDN conv, MoE) can later be lifted into typed nodes for the real
// speed-up, exactly as the other closure builders do.
class Bailingmoe3GraphBuilder : public LayerGraphBuilder {
public:
    std::string name() const override { return "bailingmoe3"; }

    int build_layer(const GraphBuildContext& bctx) override;

    int build_output(ComputeGraph& graph, int hidden_idx, const ModelWeights& weights,
                     const ModelConfig& cfg, DeviceType dev) override;
};

}  // namespace forge
