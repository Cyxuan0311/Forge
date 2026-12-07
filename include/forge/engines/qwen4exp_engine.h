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

#include <cstdint>
#include <unordered_map>
#include <vector>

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
    // One low-rank mHC pre-mix. Returns the sublayer input [seq,H] (branch) and
    // the low-rank code [seq,low_rank] used by hc_post.
    bool hc_pre(const TensorPtr& streams, const LayerWeights& lw, const char* tag,
                const LayerExecutionContext& lctx, TensorPtr* branch, TensorPtr* code);

    // Inject a sublayer output back into the streams:
    //   streams[s] += expand(code)[s] * sub_out
    bool hc_post(const TensorPtr& sub_out, const TensorPtr& code, const LayerWeights& lw,
                 const char* tag, DeviceTarget dev);

    // MoE FFN (softmax top-k router + one SiLU shared expert). `x` is already
    // normalized by hc_*_norm.
    TensorPtr apply_moe(const TensorPtr& x, const LayerWeights& lw,
                        const LayerExecutionContext& lctx);

    // Collapse the 4 streams back to [seq,H] through output_hc_down/up.
    TensorPtr collapse_streams(const TensorPtr& streams, DeviceTarget dev);

    void init_streams(const TensorPtr& hidden);

    // ---- PLE (hashed n-gram per-layer embedding) ----
    // Applies on the configured PLE layer(s) (ple.layers, typically {1}).
    // Keeps the 21.8 GB Q8_0 table mmap-backed and dequantizes only the rows
    // actually hashed for this batch.
    bool apply_ple(const LayerExecutionContext& lctx);
    bool ple_weights_ready(const LayerWeights& lw);
    void record_tokens(const LayerExecutionContext& lctx);
    bool build_ngram_feature(const ForwardRequest& req, std::vector<float>* feat);
    static TensorPtr to_fp32_cpu(const TensorPtr& t);

    bool ple_ready_ = false;
    bool ple_disabled_ = false;
    bool ple_applied_ = false;
    TensorPtr ple_table_;
    TensorPtr ple_key_;
    TensorPtr ple_value_;
    TensorPtr ple_conv1d_;
    TensorPtr ple_norm_conv_;
    TensorPtr ple_norm_key_;
    TensorPtr ple_norm_query_;
    std::unordered_map<int, std::vector<int32_t>> token_hist_;
    int32_t ple_pad_id_ = 0;
    int ple_dim_ = 0;    // per-head embedding width (128)
    int ple_heads_ = 0;  // number of hash heads (16)

    const ModelConfig* q4_cfg_ = nullptr;
    TensorPtr streams_;  // [seq, hc_count*H] FP32, per-token residual streams
};

}  // namespace forge
