#pragma once

#include "forge/engines/transformer_engine.h"
#include "forge/model.h"

namespace forge {

// Inkling-2-Mini engine: looped MoE transformer (24 physical layers, 48 visits)
// with hybrid SWA/full attention, relative-position logits, learned sinks,
// shortconv, and cross-pass message controllers. CPU path first.
class InklingEngine : public TransformerEngine {
public:
    InklingEngine(Model& model, InferenceContext& ctx);

    TensorPtr forward_request(const ForwardRequest& req) override;
    TensorPtr forward_layer(const TensorPtr& hidden,
                            const LayerExecutionContext& lctx) override;
    std::string name() const override { return "inkling2"; }
    void reset() override;
    void set_gpu_layers(int layers) override;
    bool uses_gpu() const override { return gpu_layers_ != 0; }

private:
    bool init_weights();

    // Per-layer state (48 execution visits, each owns KV + shortconv state)
    struct LayerState {
        std::vector<float> k_cache;  // [n_tokens, n_kv, head_dim]
        std::vector<float> v_cache;
        int n_tokens = 0;
        std::vector<float> k_conv_state;  // [(l_cache-1), n_kv, head_dim]
        std::vector<float> v_conv_state;
        std::vector<float> post_conv_state;  // [(l_cache-1), n_embd]
        std::vector<float> ffn_conv_state;   // [(l_cache-1), n_embd]
    };
    std::vector<LayerState> layers_;

    // Cross-pass message banks: block outputs from the previous pass.
    std::vector<std::vector<TensorPtr>> prev_bank_;  // [core layer][block]
    TensorPtr prev_bank_last_;

    int n_gpu_layers_ = 0;

    // Device-resident forward state: all hidden/state live on GPU across the
    // 48 visits; only the final logits are copied to host.
    struct DevLayerState {
        TensorPtr k_cache;       // [max_seq, n_kv*hd] FP32 CUDA
        TensorPtr v_cache;
        TensorPtr k_conv_state;  // [(lcache-1)*n_kv*hd]
        TensorPtr v_conv_state;
        TensorPtr post_conv_state;   // [(lcache-1)*n_embd]
        TensorPtr ffn_conv_state;
        int n_tokens = 0;
    };
    std::vector<DevLayerState> dev_layers_;
    TensorPtr forward_request_gpu(const ForwardRequest& req);
    bool gpu_resident_ready_ = false;

    static constexpr float kEps = 1e-6f;
};

}  // namespace forge
