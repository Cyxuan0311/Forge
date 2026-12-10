#include "forge/inference/graph/nanbeige_graph_builder.h"

#include <cstring>
#include <string>

#include "forge/engines/transformer_engine.h"
#include "forge/op_enum.h"

namespace forge {

namespace {

inline int ref(int node_idx) {
    return -(node_idx + 1);
}

}  // namespace

int NanbeigeGraphBuilder::build_layer(const GraphBuildContext& bctx) {
    int hidden_idx = LlamaGraphBuilder::build_layer(bctx);
    if (hidden_idx < 0)
        return hidden_idx;

    const auto& cfg = bctx.config;
    if (cfg.loop_shift <= 0 || !cfg.loop_final_norm || !bctx.engine)
        return hidden_idx;
    if ((bctx.layer_idx + 1) % cfg.loop_shift != 0 || bctx.layer_idx + 1 >= cfg.num_layers)
        return hidden_idx;

    auto out_norm = bctx.engine->weights().output_norm;
    if (!out_norm)
        return hidden_idx;

    ComputeGraph& graph = bctx.graph;
    int norm_w_idx = graph.add_input(out_norm);
    int32_t eps_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
    std::memcpy(eps_params, &cfg.rms_norm_eps, sizeof(float));
    return graph.add_node("loop_norm", OpType::RMS_NORM, {ref(hidden_idx), norm_w_idx}, eps_params,
                          bctx.device);
}

}  // namespace forge
