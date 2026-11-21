#pragma once

// OlalaEngine: Olala-v1.0-mini-7A1B (36-layer hybrid Mamba3-MIMO 'M' +
// Diff-TPA-V2 'V' + latent MoE + geodesic residual). Overrides the layer
// loop to implement the per-layer mixer->geo->MoE->geo flow and the
// no-final-norm output head. CPU path is complete; CUDA path uses the same
// ops where available (quant matmul / MoE) with device-aware state.

#include <vector>

#include "forge/engines/transformer_engine.h"
#include "forge/inference/layers/olala_mamba3.h"
#include "forge/inference/layers/olala_mamba3_memory.h"
#include "forge/inference/layers/olala_v_attention.h"

namespace forge {

class OlalaEngine : public TransformerEngine {
public:
    OlalaEngine(Model& model, InferenceContext& ctx);
    std::string name() const override { return "olala"; }

    TensorPtr forward_request(const ForwardRequest& req) override;
    void reset() override;
    // Olala's mixers/MoE/geodesic are currently CPU-only. Offloading weights
    // to GPU while activations stay on CPU makes the CPU quant-GEMM kernels
    // dereference device pointers (segfault). Force CPU placement until the
    // device-side operators exist.
    void set_gpu_layers(int gpu_layers) override;

    bool prefix_cache_supported() const override { return false; }

protected:
    // Not used by OlalaEngine's own forward_request (which drives the full
    // 36-layer loop); provided to satisfy the TransformerEngine interface.
    TensorPtr forward_layer(const TensorPtr& hidden, const LayerExecutionContext& lctx) override;

private:
    bool init_weights() override;
    OlalaMamba3Dims make_mamba3_dims() const;

    OlalaMamba3Memory mamba3_memory_;
    OlalaMamba3 mamba3_;
    OlalaVAttention v_attn_;
};

}  // namespace forge
