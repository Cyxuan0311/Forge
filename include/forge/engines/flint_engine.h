#pragma once

// FlintEngine: llama.cpp arch "flint"。
//
// 每层: rms_norm → QKV (无 bias) → per-head Q/K RMSNorm → 条件 RoPE
//       (attention.rope_pattern[i] 为 true 的层才旋转) → attention
//       (per-head attn_sinks logit) → wo → 残差
//       → rms_norm(ffn_norm) → leading dense 块 silu FFN /
//          sigmoid 无分组 MoE + 共享专家 → 残差。
// SWA: llama.cpp swa_type = STANDARD (window = attention.sliding_window,
//       per-layer bool pattern)。KV cache / SWA ring buffer 用
//       TransformerEngine 基类的 per-layer 实现。MoE 无分组路由
//       (moe_group_count=0): sigmoid 门控 + 可选 top-k 权重归一 + scale。

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "forge/engines/transformer_engine.h"
#include "forge/inference/layers/attention_executor.h"
#include "forge/inference/layers/rope_executor.h"

namespace forge {

class FlintEngine : public TransformerEngine {
public:
    FlintEngine(Model& model, InferenceContext& ctx);
    ~FlintEngine() override = default;

    std::string name() const override { return "FlintEngine"; }

    // 批量 decode(paged KV, 每序列恰好 1 token, bs>1): 门控/图/flat 全部由
    // 基类公共路径负责(条件 RoPE / per-head QK-norm / fused sigmoid MoE 均
    // 行独立, per-head sinks 参与 softmax); 差异点见 private/protected 区。

protected:
    TensorPtr forward_layer(const TensorPtr& hidden, const LayerExecutionContext& lctx) override;
    bool init_weights() override;

    // 批式图路径差异点: decode 入口预备(sinks 表 + dtype 白名单)与
    // fused MoE/sinks/qk-norm 捕获安全 gate。
    bool batch_decode_entry_ready() override;
    bool batch_graph_extra_gates(const InferenceBatch& batch) const override;

private:
    TensorPtr apply_dense_ffn(const TensorPtr& x, const LayerExecutionContext& lctx);
    TensorPtr apply_moe_ffn(const TensorPtr& x, const LayerExecutionContext& lctx);

    struct PrepackedExperts {
        bool valid = false;
        DataType down_dtype = DataType::FP32;
        int K = 0, N = 0;              // gate/up: [N, K]
        int down_K = 0, down_N = 0;    // down:    [down_N, down_K]
        int n_expert = 0;
        TensorPtr gate_w, up_w, down_w;
        std::mutex mutex;              // guards lazy pointer fills only
        std::unique_ptr<std::atomic<const uint8_t*>[]> gate, up, down;
    };
    std::shared_ptr<PrepackedExperts> get_prepacked_experts(const LayerWeights& lw,
                                                            int layer_idx);
    bool ensure_prepacked_expert(const std::shared_ptr<PrepackedExperts>& cache, int e);

    // ---- 批量 decode(paged)支持 ----
    bool batch_decode_supported(const ModelConfig& cfg) const override;
    // 惰性构建 [num_layers, num_heads] FP32 CUDA sinks 表(decode 入口图外
    // 执行, 指针跨重放稳定, 供批式 paged attention 内核)。
    void ensure_batch_sinks_dev();

    AttentionExecutor attn_;  // KVCache 引用自基类 kv_cache_
    RopeExecutor rope_executor_;
    TensorPtr batch_sinks_dev_;

    // MoE CUDA scratch (按需扩容, 跨层/跨步复用; 布局与 bailingmoe3 相同)。
    struct MoeCudaScratch {
        TensorPtr idx_h, w_h;                   // host   [seq*k]  int32 / fp32
        TensorPtr idx_d, w_d;                   // device [seq*k]
        TensorPtr gate_out, up_out, gated_out;  // device [seq*k, n_ff]
        TensorPtr expert_out;                   // device [seq, hidden]
        TensorPtr down_part;                    // device [seq*k, hidden] (v3 down 逐 slot 部分和)
    };
    MoeCudaScratch moe_;

    std::mutex prepack_mutex_;
    std::unordered_map<int, std::shared_ptr<PrepackedExperts>> prepack_cache_;
};

}  // namespace forge
