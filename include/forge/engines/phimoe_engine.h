#pragma once

// PhimoeEngine: dedicated engine for Phi-mini-MoE-instruct (arch "phimoe").
//
// Architecture characteristics that prevent reuse of GenericEngine:
//   - MoE FFN (SiLU-gated, top-2 of 16 experts, no shared expert)
//   - RMSNorm followed by additive norm bias (attn_norm.bias, ffn_norm.bias, output_norm.bias)
//   - Attention output bias (attn_output.bias) and output projection bias (output.bias)
//   - NeoX RoPE (weights pre-permuted to half-split format in model.cpp)
//
// The base TransformerEngine head (rms_norm + matmul_transB) has no bias support,
// so forward_request is overridden to apply output_norm_bias and output_bias.

#include "forge/engines/transformer_engine.h"
#include "forge/inference/layers/attention_executor.h"
#include "forge/inference/layers/rope_executor.h"

namespace forge {

class PhimoeEngine : public TransformerEngine {
public:
    PhimoeEngine(Model& model, InferenceContext& ctx);
    ~PhimoeEngine() override = default;

    std::string name() const override { return "phimoe"; }

    TensorPtr forward_request(const ForwardRequest& req) override;

    // forward_batch 批量 decode 门控/图/flat 全部由基类公共路径负责;
    // 差异点(fallback/extra_gates/head)见 private 区。

protected:
    bool init_weights() override;
    TensorPtr forward_layer(const TensorPtr& hidden, const LayerExecutionContext& lctx) override;

    // 批式图路径差异点: 逐序列回退 / MoE 捕获安全 gate / bias head。
    TensorPtr forward_batch_fallback(const InferenceBatch& batch) override;
    bool batch_graph_extra_gates(const InferenceBatch& batch) const override;
    TensorPtr batch_graph_head(TensorPtr h, const ModelConfig& cfg,
                               bool set_last_hidden) override;

private:
    // Apply RMSNorm then add bias (broadcast 1D bias over rows). bias may be null.
    static TensorPtr rms_norm_with_bias(const TensorPtr& x, const TensorPtr& weight,
                                        const TensorPtr& bias, float eps);

    // MoE FFN (CPU router path). SiLU-gated, top-k, no shared expert.
    TensorPtr moe_ffn_cpu(const TensorPtr& ffn_normed, const LayerWeights& lw,
                          const ModelConfig& cfg, int seq_len, int layer_idx);

#ifdef USE_CUDA
    // MoE FFN fully on GPU: device router (softmax+top-k) + per-expert CUDA
    // GEMV dispatch. Reused scratch buffers avoid per-layer pool allocations.
    TensorPtr moe_ffn_cuda(const TensorPtr& ffn_normed, const LayerWeights& lw,
                           const ModelConfig& cfg, int seq_len, int layer_idx);

    // Reused across moe_ffn_cuda invocations (device router outputs, softmax
    // buffer, host mirror of routing, and the per-layer expert accumulator).
    TensorPtr moe_router_indices_;
    TensorPtr moe_router_weights_;
    TensorPtr moe_router_softmax_;
    TensorPtr moe_indices_h_;
    TensorPtr moe_weights_h_;
    // Packed routing staging: [n_ids int32 indices][n_ids float weights] laid out
    // contiguously on both sides, so the per-layer routing read-back is ONE
    // blocking D2H instead of two. Each blocking copy drains the whole launch
    // queue, and at 32 layers that was 64 drains per generated token.
    TensorPtr moe_packed_dev_;
    TensorPtr moe_packed_h_;
    TensorPtr moe_expert_out_;
    TensorPtr moe_gate_out_;
    TensorPtr moe_up_out_;
    TensorPtr moe_gated_out_;
#endif

    RopeExecutor rope_executor_;
    AttentionExecutor attention_executor_;

private:
    // ---- 批量 decode(paged)支持 ----
    // 架构门控: 批式 RoPE 内核覆盖 NeoX 数学(phimoe 权重已预置换为 half-split);
    // MoE 路由/专家内核逐行独立, 可直接在 [rows, ·] 上运行。
    bool batch_decode_supported(const ModelConfig& cfg) const override;
    TensorPtr forward_batch_per_seq(const InferenceBatch& batch);  // 原逐序列回退
};

}  // namespace forge
