#pragma once

#include <memory>
#include <unordered_map>

#include "forge/inference/layers/gemma4_attention.h"
#include "forge/inference/layers/gemma4_embedding.h"
#include "transformer_engine.h"

namespace forge {

class Gemma4Engine : public TransformerEngine {
public:
    Gemma4Engine(Model& model, InferenceContext& ctx);
    ~Gemma4Engine() override;

    std::string name() const override { return "Gemma4Engine"; }

    // Gemma4 graph builder 把 Q/K/V/wo/gate/up/down 都节点化为 MUL_MAT_TRANSB;
    // 混合 offload 时 CPU 层经 graph 预分配 dst 跑 CPU transB 内核会越界崩溃
    // (见 transformer_engine.h graph_requires_full_offload 注释), 故要求全层
    // 在 GPU 上才启用单请求 graph decode。
    bool graph_requires_full_offload() const override { return true; }

    TensorPtr forward_request(const ForwardRequest& req) override;

    // 批量 decode(paged KV, 每序列恰好 1 token, bs>1): 门控/图/flat 全部由
    // 基类公共路径负责(per-layer embedding / 共享 KV 映射经差异点注入);
    // prefill / mixed batches 保持 per-sequence 循环(见 forward_batch_
    // fallback override)。gate 为弱化版(不要求全层同设备, flat 路径按层
    // cudaSetDevice)。

    // Graph builder hooks: run individual sub-blocks of one layer exactly as the
    // imperative forward_layer does, so a nodeized layer (FFN gate/up/down matmuls
    // lifted into MUL_MAT_TRANSB nodes; attention / per-layer embedding / layer
    // scale kept as closures) stays bit-identical to the command path. forward_layer
    // itself calls these, so the two paths share one implementation.
    TensorPtr graph_attention_block(const TensorPtr& normed, const LayerExecutionContext& lctx);
    TensorPtr graph_apply_per_layer(const TensorPtr& output, const LayerExecutionContext& lctx);
    TensorPtr graph_layer_scale(const TensorPtr& output, const LayerExecutionContext& lctx);

protected:
    TensorPtr forward_layer(const TensorPtr& hidden, const LayerExecutionContext& lctx) override;
    bool init_weights() override;
    void init_kv_cache(const ModelConfig& cfg) override;

    // ---- 批式图路径差异点(共享 KV 布局 + per-layer embedding 是 Gemma4 特有) ----
    bool batched_decode_gate(const InferenceBatch& batch) override;
    TensorPtr forward_batch_fallback(const InferenceBatch& batch) override;
    TensorPtr forward_batch_decode(const InferenceBatch& batch) override;
    bool batch_decode_supported(const ModelConfig& cfg) const override;
    TensorPtr batch_graph_embed(const TensorPtr& ids_on_dev, int rows) override;
    TensorPtr batch_graph_head(TensorPtr h, const ModelConfig& cfg,
                               bool set_last_hidden) override;
    bool batch_graph_layer_has_kv(int layer) const override;
    int batch_graph_kv_read_layer(int layer) const override;

private:
    // final logit softcapping + suppress tokens。
    void apply_logit_postprocess(TensorPtr& logits, const ModelConfig& cfg);

    Gemma4Embedding embedding_;
    Gemma4Attention attention_;

    // GPU-side cache for suppress tokens (used by logit softcap kernel)
    TensorPtr suppress_tokens_gpu_;   // [num_suppress] int32 on CUDA

    // 每层 layer_out_scale 标量缓存(层索引 -> 标量)。权重常驻 CUDA, 直接读要
    // 付出同步 D2H, 且在批量图捕获步内非法; warmup(非活跃捕获)首次解码后,
    // 捕获步直接命中缓存。
    std::unordered_map<int, float> layer_scale_cache_;
};

}  // namespace forge
