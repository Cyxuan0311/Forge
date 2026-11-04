#pragma once

#include "forge/inference/graph/layer_graph_builder.h"

#include <vector>

#include "forge/tensor.h"

namespace forge {

// Graph builder for LiquidAI LFM2 / LFM3.
//
// Both families interleave two layer kinds inside one decoder stack:
//   * FullAttention - standard GQA with per-head QK-norm + NeoX RoPE.
//   * ShortConv     - depthwise causal conv over a projected stream, with a
//                     persistent per-layer conv state (recurrent across steps).
//
// Full-attention layers map cleanly onto the shared decode kit. Shortconv
// layers map onto typed nodes too: in_proj -> bcx split -> SSM_CONV1D (state
// pointer baked into op_params, the same trick qwen35 uses) -> elementwise gate
// multiply -> out_proj. Only the bcx split needed a new operator.
//
// lfm3 additionally carries sandwich norms (post_attention_norm / post_ffn_norm
// applied to the op output BEFORE the residual add), a custom RoPE driven by
// global rope_freqs frequency factors, and a per-head sigmoid output gate.
// Those need ops/weight plumbing not present yet, so a builder instance is
// pinned to one family and only lfm2 is registered for now.
class LfmGraphBuilder : public LayerGraphBuilder {
public:
    explicit LfmGraphBuilder(bool is_lfm3 = false) : is_lfm3_(is_lfm3) {}

    std::string name() const override { return is_lfm3_ ? "lfm3" : "lfm2"; }

    int build_layer(const GraphBuildContext& bctx) override;

    int build_output(ComputeGraph& graph, int hidden_idx, const ModelWeights& weights,
                     const ModelConfig& cfg, DeviceType dev) override;

private:
    int build_attention(const GraphBuildContext& bctx, int normed_idx);
    int build_shortconv(const GraphBuildContext& bctx, int normed_idx);

    // Per-layer persistent conv state [d_conv-1, hidden_dim]. Owned by the
    // builder so the baked pointer stays stable across rebuilds/replays; zeroed
    // on a positional gap (see build_shortconv) so a re-prefill or a new request
    // never inherits another forward's history rows.
    std::vector<TensorPtr> conv_states_;
    // Expected next start_pos after this layer's last-built forward, used for
    // gap detection that mirrors Lfm2Engine::conv_state's next_pos check.
    std::vector<int64_t> conv_next_pos_;
    bool is_lfm3_ = false;
};

}  // namespace forge
