#pragma once

#include <unordered_map>

#include "forge/inference/graph/layer_graph_builder.h"

namespace forge {

// Gemma4 graph builder.
//
// Gemma4 diverges from the standard GQA decoder in several ways that make a
// straight typed nodeization awkward:
//   - custom NeoX-style RoPE with a sqrt(head_dim) Q prescale and per-full-attn-
//     layer frequency factors (launch_rope_gemma4_gqa),
//   - per-head Q/K/V RMS norms (not a single row norm),
//   - a shared-expert + routed-expert MoE FFN with an exact-erf GeGLU gate,
//   - per-layer embedding residual and a layer-output scale.
//
// The first deliverable is a WHOLE-LAYER CLOSURE (each layer = one node whose
// compute_fn calls engine->graph_forward_layer, i.e. the exact imperative
// forward_layer). This makes --cuda-graph produce bit-identical output to the
// command path and exercises the graph execution machinery. It deliberately
// does NOT enable a CUDA Graph capture (the closure holds host KV writes and
// dynamic positions), so there is no capture win yet -- but it is the correct,
// low-risk baseline from which individual ops (matmuls, norms, FFN) can later
// be lifted into typed nodes for the real speed-up.
class Gemma4GraphBuilder : public LayerGraphBuilder {
public:
    std::string name() const override { return "gemma4"; }

    int build_layer(const GraphBuildContext& bctx) override;

    int build_output(ComputeGraph& graph, int hidden_idx, const ModelWeights& weights,
                     const ModelConfig& cfg, DeviceType dev) override;

private:
    // [head_dim] 全 1 权重, 供无学习权重的 V per-head RMSNorm 使用: QK_NORM 内核
    // 需要一个权重张量, 而乘以 1.0f 是 IEEE 精确运算, 因此全 1 向量与
    // launch_rms_norm_unweighted 逐位一致。按 head_dim 缓存 (SWA/full 维度不同)。
    std::unordered_map<int, TensorPtr> v_norm_ones_;

    // Proportional-RoPE freq factors 的 CUDA 常驻副本 (反量化/跨设备拷贝后持有,
    // 让烤进 ROPE_GEMMA4 params 的设备指针在图生命周期内有效)。
    TensorPtr rope_freqs_dev_;

    TensorPtr ones_weight(int head_dim, DeviceType dev);
};

}  // namespace forge
