#pragma once

#include "forge/inference/graph/layer_graph_builder.h"

namespace forge {

// phimoe device-path builder.
//
// Mirrors PhimoeEngine::forward_layer as a compute graph:
//   attn_norm(+bias) -> QKV(+qkv bias) -> RoPE -> KV write -> flash attn
//   -> out_proj(+bias) -> residual -> ffn_norm(+bias) -> router -> MoE -> residual
//
// Attention is nodeized via the shared DecodeKit (rope/cpy/attn are graph-safe
// and capture-eligible when the KV cache is FP32/F16). The MoE is emitted as a
// closure in this first cut (it still calls the same per-expert GEMV ops the
// imperative path uses, so it is numerically identical); turning it into a
// graph-safe node requires a grouped IQ2_XS/IQ4_NL MoE kernel and is the
// remaining step for CUDA-Graph capture of phimoe decode.
class PhimoeGraphBuilder : public LayerGraphBuilder {
public:
    std::string name() const override { return "phimoe"; }

    int build_layer(const GraphBuildContext& bctx) override;

    int build_output(ComputeGraph& graph, int hidden_idx, const ModelWeights& weights,
                     const ModelConfig& cfg, DeviceType dev) override;
};

}  // namespace forge
