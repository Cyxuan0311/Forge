#pragma once

// Gemma4Embedding: Gemma4 的 token embedding 与 per-layer embedding。
//
// 从 Gemma4Engine::forward_request 的 embedding 段和 forward_layer 末尾的
// per-layer embedding 残差抽出。两处共用 per_layer_input_cache_, 因此放在同一组件,
// 由 engine 持有, layer executor 只引用。

#include "forge/inference/layer_execution_context.h"
#include "forge/model.h"
#include "forge/model_weights.h"

namespace forge {

class Gemma4Embedding {
public:
    // token embedding + sqrt(n_embd) 缩放, 并填充 per-layer proj / input 缓存。
    TensorPtr embed(const TensorPtr& ids_on_dev, const TensorPtr& token_emb,
                    const ModelWeights& weights, const ModelConfig& cfg, DeviceType dev,
                    int seq_len);

    // 层输出上的 per-layer embedding 残差。无 per-layer 权重时原样返回。
    TensorPtr apply_per_layer(const TensorPtr& output, const LayerExecutionContext& lctx);

    // 稳定设备缓冲（per_layer_input_cache_ 的 CUDA 镜像）。指针恒定, 供图路径的
    // per-layer embedding 节点作为图输入（按层偏移切视图）读取, 从而 CUDA Graph
    // 捕获可跨步复用。每步由 GraphRuntime 经 pinned staging 上传刷新。
    TensorPtr ple_device_buffer() const { return ple_dev_; }

    // 分配/刷新稳定设备镜像 ple_dev_（尺寸变化才重分配; 内容随 host 缓存刷新）。
    // embed() 与 apply_per_layer 的 CUDA 路径共用, 保证图构建前 ple_dev_ 已就绪。
    void ensure_ple_dev();

    // 把当前 host 缓存与稳定设备缓冲登记给 GraphRuntime, 使其每步上传刷新。
    // host 缓存指针随请求重建而变化, 故每次 forward 都要调用。
    void register_with_runtime(class GraphRuntime& rt);

private:
    TensorPtr per_layer_proj_cache_;   // [n_tokens, n_layer * n_embd_per_layer]
    TensorPtr per_layer_input_cache_;  // [n_tokens, n_layer * n_embd_per_layer]

    // Device mirror of per_layer_input_cache_, 稳定分配（指针恒定）。embed() 每步
    // 重建 host 缓存, 但设备缓冲只按尺寸变化才重分配, 因此图路径可烤入其指针。
    TensorPtr ple_dev_;
    TensorPtr cached_host_;
};

}  // namespace forge
