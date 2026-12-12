#pragma once

// GenericEngine: unified transformer layer implementation driven by ModelConfig.
// Replaces LlamaEngine, GemmaEngine, FalconEngine with a single class.
//
// 阶段 3 之后本类只做编排: 创建 executor、按 ModelConfig 决定调用顺序、
// 管理 KV cache 与 embedding/output。具体算子实现位于 inference/layers/*。

#include "forge/engines/transformer_engine.h"
#include "forge/inference/layers/attention_executor.h"
#include "forge/inference/layers/attn_rot_executor.h"
#include "forge/inference/layers/ffn_executor.h"
#include "forge/inference/layers/norm_executor.h"
#include "forge/inference/layers/rope_executor.h"

namespace forge {

class GenericEngine : public TransformerEngine {
public:
    GenericEngine(Model& model, InferenceContext& ctx);
    ~GenericEngine() override;

    std::string name() const override { return "generic"; }

    // Override forward_request() to handle embedding scaling and logit softcapping
    TensorPtr forward_request(const ForwardRequest& req) override;

    // forward_batch 批量 decode 门控/图/flat 全部由基类公共路径负责
    // (batch_decode_supported + batch_graph_* 差异点见 private 区)。

protected:
    bool init_weights() override;

    // ---- Main forward_layer (dispatches by ModelConfig) ----
    TensorPtr forward_layer(const TensorPtr& hidden, const LayerExecutionContext& lctx) override;

    // ---- Gemma4-specific overrides ----
    void init_kv_cache(const ModelConfig& cfg) override;

    // 批式图路径差异点: rope 旋转等捕获安全 gate + head(logit 后处理)。
    bool batch_graph_extra_gates(const InferenceBatch& batch) const override;
    TensorPtr batch_graph_head(TensorPtr h, const ModelConfig& cfg, bool set_last_hidden) override;

private:
    RopeExecutor rope_executor_;
    // Hadamard rotation state. rotating_ records whether this decode step's K/V
    // rows went in rotated, so the attention output knows whether to un-rotate.
    // It is per-step, not a one-shot latch: every token needs its own row rotated.
    AttnRotExecutor rot_;
    bool rotating_ = false;
    AttentionExecutor attention_executor_;

    // ---- 批量 decode(paged)支持 ----
    // 架构门控: 批式 RoPE 内核只覆盖 NeoX/Proportional 数学; SWA/MoE/sinks/
    // qk-norm/LayerNorm/embedding scale 的模型保持基类逐序列路径。
    bool batch_decode_supported(const ModelConfig& cfg) const override;
    // 批式路径的 logit 后处理(GPU softcap + suppress, 与基类 CPU 语义一致)。
    void apply_batch_logit_postprocess(TensorPtr& logits, const ModelConfig& cfg);
    // Proportional RoPE 频率因子的设备指针(惰性缓存一份设备副本; 缓存可变,
    // 允许在 const 的 extra_gates gate 内预热)。
    const float* batch_rope_freq_factors(const ModelConfig& cfg) const;
    mutable TensorPtr batch_freq_gpu_;
    TensorPtr synth_rope_freqs_;  // metadata-derived YaRN table (no rope_freqs tensor)
    TensorPtr suppress_tokens_gpu_;
};

}  // namespace forge
