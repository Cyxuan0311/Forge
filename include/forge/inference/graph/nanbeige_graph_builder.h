#pragma once

#include "forge/inference/graph/llama_graph_builder.h"

namespace forge {

// Nanbeige4.3: llama-shaped GQA layers with a looped block. The per-layer graph
// is identical to LlamaGraphBuilder; the only difference is an output RMSNorm
// node at each loop boundary except the last.
class NanbeigeGraphBuilder : public LlamaGraphBuilder {
public:
    std::string name() const override { return "nanbeige"; }

    int build_layer(const GraphBuildContext& bctx) override;
};

}  // namespace forge
