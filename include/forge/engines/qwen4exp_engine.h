#pragma once

// Qwen4-EXP: hybrid GDN / full-attention trunk with 4-stream low-rank
// hyper-connections (mHC), a softmax top-k MoE FFN, an indexer head and one
// PLE (n-gram) layer.
//
// The attention/FFN *sublayers* are reused unchanged from Qwen35Engine, so this
// engine only implements the residual-stream machinery:
//   streams[4][H] --hc_*_norm--> low-rank code --hc_*_down_inject--> depth
//                 --hc_*_up--> per-stream injection -> sublayer input
//
// NOTE (first integration): the exact low-rank hyper-connection algebra, the
// indexer sparse selection and the PLE n-gram path are reconstructed from the
// tensor shapes in the GGUF, not from a reference implementation. They are
// structurally complete and numerically stable, but must be validated against
// the reference before being treated as bit-exact.

#include "forge/engines/qwen35_engine.h"
#include "forge/inference/layers/qwen4exp_hc.h"
#include "forge/inference/layers/qwen4exp_ple.h"

namespace forge {

class Qwen4ExpEngine : public Qwen35Engine {
public:
    Qwen4ExpEngine(Model& model, InferenceContext& ctx);
    std::string name() const override { return "qwen4exp"; }

    void reset() override;

    // Streams are engine state (like SenseNova's mHC), so whole-layer CUDA
    // graphs cannot safely capture them; the imperative path serves decode.
    bool graph_requires_full_offload() const override { return true; }

protected:
    TensorPtr forward_layer(const TensorPtr& hidden, const LayerExecutionContext& lctx) override;

private:
    const ModelConfig* q4_cfg_ = nullptr;
    Qwen4ExpHcMixer hc_;
    Qwen4ExpPle ple_;
    TensorPtr streams_;  // [seq, hc_count*H] FP32, per-token residual streams
};

}  // namespace forge
