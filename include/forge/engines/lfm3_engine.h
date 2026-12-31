#pragma once

// Lfm3Engine: LiquidAI LFM3 hybrid architecture.
//
// Same hybrid shortconv/GQA topology as LFM2 (this class subclasses Lfm2Engine
// and reuses the shortconv machinery wholesale), with LFM3's additions taken
// from llama.cpp src/models/lfm3.cpp:
//   1. Sandwich norms: op output is rms(post_attention_norm)-ed BEFORE the
//      residual add; FFN output is rms(post_ffn_norm)-ed likewise.
//   2. Per-head sigmoid output gate: gate = sigmoid(attn_gate · normed) is
//      multiplied into the attention output per head before the output proj.
//   3. Interleaved SWA: cfg.swa_layers marks which attention layers use the
//      sliding window (n_swa); SWA layers rotate with rope_theta_swa.
//   4. Partial RoPE via freq factors: only !swa layers rotate, with the same
//      NeoX split-half math but the global rope_freqs.weight acting as a
//      frequency divisor (values 1.0 / 1e30 => dims 64..127 frozen; the
//      attention scale stays the plain 1/sqrt(head_dim) inside the SDPA).

#include "forge/engines/lfm2_engine.h"

namespace forge {

class Lfm3Engine : public Lfm2Engine {
public:
    explicit Lfm3Engine(Model& model, InferenceContext& ctx);

    std::string name() const override { return "lfm3"; }

protected:
    bool handles_ring_prefill_chunks() const override;
    TensorPtr forward_layer(const TensorPtr& hidden, const LayerExecutionContext& lctx) override;
    TensorPtr apply_ffn(const TensorPtr& hidden_after_attn,
                        const LayerExecutionContext& lctx) override;
    TensorPtr attention_cpu(const TensorPtr& normed, const LayerExecutionContext& lctx) override;
#ifdef USE_CUDA
    TensorPtr attention_cuda(const TensorPtr& normed, const LayerExecutionContext& lctx) override;
#endif

private:
    bool is_swa_layer(int layer_idx) const;

    // Global rope_freqs.weight [head_dim/2] frequency divisors (full-attention
    // layers only). Cached host/device copies resolve like Gemma4's.
    const float* freq_factors_cpu();
#ifdef USE_CUDA
    const float* freq_factors_cuda(const TensorPtr& ref);
#endif
    TensorPtr rope_freqs_;
    TensorPtr rope_freqs_cpu_;
};

}  // namespace forge
