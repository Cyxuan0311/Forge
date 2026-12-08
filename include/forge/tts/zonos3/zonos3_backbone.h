#pragma once

// ============================================================================
// ZONOS3-Mini backbone numerics (llama.cpp src/models/zonos3.cpp port).
//
// Self-contained FP32 implementation: loads all `blk.*` / embedding / norm
// tensors from the GGUF, holds recurrent + KV state, and runs one token at a
// time. Mirrors the reference graph: weightless emb norm -> per-layer
// (AttnRes route -> RMSNorm -> GDN or global-attention -> AttnRes push ->
//  AttnRes route -> RMSNorm -> dense or latent-MoE FFN -> AttnRes push) ->
//  final AttnRes route -> RMSNorm.
// ============================================================================

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "forge/gguf_model.h"
#include "forge/tts/zonos3/zonos3_config.h"

namespace forge {
namespace tts {
namespace zonos3 {

class Zonos3Backbone {
public:
    bool load(GgufModel& gguf, std::string* err = nullptr);
    const Zonos3Config& config() const { return cfg_; }

    // Reset recurrent / KV / AttnRes state for a new sequence.
    void reset();

    // Prefill one row (an already-composed embedding vector of size dim).
    // The returned hidden is the final result_norm output [dim].
    bool forward_row(const float* emb, float* hidden, std::string* err = nullptr);

private:
    Zonos3Config cfg_;
    std::unordered_map<std::string, std::vector<float>> w_;

    // Per-layer recurrent (GDN) state: [n_v_heads, head_v_dim, head_v_dim].
    std::vector<std::vector<float>> gdn_state_;  // one buffer per recurrent layer
    // Per-layer GDN conv state: [(d_conv-1) * conv_channels].
    std::vector<std::vector<float>> conv_state_;
    // Global-attention KV cache per layer: [2, max_seq, n_kv*head_dim].
    std::vector<std::vector<float>> kv_cache_;
    int cache_len_ = 0;
    int cache_cap_ = 0;

    // Attention-residual bank: sources laid out [n_src, dim]; one row per token.
    // We keep it per current position (bank has n_src = 1 + 2*n_layer).
    std::vector<float> bank_;  // [n_src * dim]
    int n_src_ = 0;

    // Raw Q8_0 weight blocks (owned by the GGUF model). ggml multiplies a
    // quantized weight by re-quantizing the F32 activation to Q8_0 per 32-elem
    // block and doing integer dot products; keeping the raw blocks lets the
    // host matmul reproduce that path bit-for-bit.
    struct Q8Raw {
        const uint8_t* data;
        int64_t rows;
        int64_t cols;
    };
    std::unordered_map<std::string, Q8Raw> q8w_;
    struct KRaw {
        const uint8_t* data;
        int64_t rows;
        int64_t cols;
        int dtype;
    };
    std::unordered_map<std::string, KRaw> kw_;

    const float* W(const std::string& k) const { return w_.at(k).data(); }
};

}  // namespace zonos3
}  // namespace tts
}  // namespace forge
