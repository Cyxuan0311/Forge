#include "forge/inference/graph/sensenova_loop_graph_builder.h"

#include <cstring>

#include "forge/engines/sensenova_loop_engine.h"
#include "forge/inference/forward_request.h"
#include "forge/inference/layer_execution_context.h"
#include "forge/op_enum.h"

namespace forge {

namespace {

// GraphNode::input_indices uses negative encoding for node references.
inline int ref(int node_idx) {
    return -(node_idx + 1);
}

// LayerExecutionContext holds a const ForwardRequest&, so the request must live
// on the closure's stack frame for the whole call.
inline ForwardRequest make_lctx_req(GraphRuntimeStatePtr runtime, int seq_len) {
    ForwardRequest req;
    req.n_tokens = seq_len;
    req.start_pos = runtime ? runtime->start_pos : 0;
    req.seq_id = runtime ? runtime->seq_id : 0;
    req.is_prefill = seq_len > 1;
    req.rope_pos_offset = 0;
    return req;
}

inline LayerExecutionContext make_lctx(const ModelConfig& cfg, const LayerWeights& lw,
                                       const ForwardRequest& req, int layer_idx, DeviceType dev) {
    return LayerExecutionContext{cfg, lw, req, layer_idx, DeviceTarget{dev}};
}

}  // namespace

int SensenovaLoopGraphBuilder::build_layer(const GraphBuildContext& bctx) {
    // The whole-layer closure runs the imperative per-layer forward, which
    // transfers hidden/stream tensors between CPU and CUDA layers on the
    // legacy stream. Running such a graph on the capture stream would break
    // stream ordering (and capture is rejected anyway), so keep it on stream 0.
    bctx.graph.set_force_legacy_stream(true);

    auto* engine = static_cast<SensenovaLoopEngine*>(bctx.engine);
    auto runtime = bctx.runtime;
    const ModelConfig& cfg = bctx.config;
    const LayerWeights lw = bctx.weights;
    const int layer_idx = bctx.layer_idx;
    const int seq_len = bctx.seq_len;
    const DeviceType dev = bctx.device;
    return bctx.graph.add_node(
        "sensenova_layer", "sensenova_layer", {bctx.hidden_idx},
        [engine, runtime, cfg, lw, layer_idx, seq_len,
         dev](const std::vector<TensorPtr>& inputs) -> TensorPtr {
            if (!engine)
                return inputs.empty() ? nullptr : inputs[0];
            ForwardRequest req = make_lctx_req(runtime, seq_len);
            LayerExecutionContext lctx = make_lctx(cfg, lw, req, layer_idx, dev);
            return engine->graph_forward_layer(inputs.empty() ? nullptr : inputs[0], lctx);
        },
        dev);
}

int SensenovaLoopGraphBuilder::build_output(ComputeGraph& graph, int hidden_idx,
                                            const ModelWeights& weights, const ModelConfig& cfg,
                                            DeviceType dev) {
    int out_norm_w_idx = graph.add_input(weights.output_norm);
    float out_eps = cfg.rms_norm_eps;
    int32_t out_eps_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
    std::memcpy(out_eps_params, &out_eps, sizeof(float));
    int norm_idx = graph.add_node("output_norm", OpType::RMS_NORM,
                                  {ref(hidden_idx), out_norm_w_idx}, out_eps_params, dev);

    auto output_weight = weights.output_weight;
    if (!output_weight && cfg.tie_embeddings)
        output_weight = weights.token_embedding;
    int out_w_idx = graph.add_input(output_weight);
    return graph.add_node("output_proj", OpType::OUTPUT_PROJ, {ref(norm_idx), out_w_idx}, nullptr,
                          dev);
}

}  // namespace forge
