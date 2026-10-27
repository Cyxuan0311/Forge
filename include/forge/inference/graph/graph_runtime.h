#pragma once

// GraphRuntime: graph 模式的构建、缓存与执行。
//
// 重构前这部分逻辑内联在 TransformerEngine::forward_layers_graph 里, 缓存判别只有
// 三个字段, 且 start_pos 被构建时固化。GraphRuntime 把它们收敛为一个组件:
//   - 缓存判别用完整的 GraphKey;
//   - start_pos / seq_id 每次执行前注入 GraphRuntimeState 与 op_params;
//   - engine 只需提供权重和 per-layer 设备, 不再关心图的生命周期。

#include <memory>
#include <string>
#include <vector>

#include "forge/compute_graph.h"
#include "forge/inference/forward_request.h"
#include "forge/inference/graph/graph_key.h"
#include "forge/inference/graph/layer_graph_builder.h"
#include "forge/kv_cache.h"
#include "forge/model.h"

#ifdef USE_CUDA
#    include "forge/cuda_graph_runner.h"
#endif

namespace forge {

class Qwen35RecurrentMemory;
class KVMemory;

class GraphRuntime {
public:
    GraphRuntime() : runtime_state_(std::make_shared<GraphRuntimeState>()) {}
    // 6-A-6.4: destroys the owned capture stream (if created).
    ~GraphRuntime();

    void set_builder(std::shared_ptr<LayerGraphBuilder> builder) {
        builder_ = std::move(builder);
        invalidate();
    }
    bool has_builder() const { return builder_ != nullptr; }
    const LayerGraphBuilder* builder() const { return builder_.get(); }

    // Qwen3.5 循环状态 (Gated Delta Net)。非 Qwen3.5 架构时为 nullptr。
    void set_recurrent_memory(Qwen35RecurrentMemory* mem) { recurrent_memory_ = mem; }

    // Paged KV 存储（可为 null）。builder 经 bctx.kv_memory 读到: 非 null 且
    // is_paged() 时, 解码层的 KV 写/读不得用 typed 节点（它们固定绑定连续
    // KVCache）, 必须退回闭包。
    void set_kv_memory(KVMemory* mem) { kv_memory_ = mem; }

    void invalidate() {
        graph_.reset();
        decode_graph_.reset();
        cached_key_ = GraphKey{};
        decode_cached_key_ = GraphKey{};
        start_pos_slots_.clear();
        decode_start_pos_slots_.clear();
#ifdef USE_CUDA
        if (cuda_graph_runner_) cuda_graph_runner_->invalidate();
#endif
    }

    // 仅使 CUDA Graph 捕获失效(因 reset 后 KV 缓存指针可能变化), 保留 CPU 计算图。
    // decode 图(seq_len==1)独立缓存, 跨 reset_kv_cache 复用, 消除每轮首 token 重建图的开销。
    void invalidate_cuda_graph() {
#ifdef USE_CUDA
        if (cuda_graph_runner_) cuda_graph_runner_->invalidate();
#endif
    }

    // 执行一次前向。图不可复用时先重建。返回 logits。
    TensorPtr run(const TensorPtr& hidden, const ForwardRequest& req, const GraphKey& key,
                  const ModelConfig& cfg, ModelWeights& weights, KVCache& kv_cache,
                  const std::vector<DeviceTarget>& layer_devices, DeviceType default_device);

    int num_nodes() const {
        if (decode_graph_) return decode_graph_->num_nodes();
        return graph_ ? graph_->num_nodes() : 0;
    }

    // CUDA Graph control (Phase 10). Default off; enable for decode path.
    void set_cuda_graph_enabled(bool v);
    bool cuda_graph_enabled() const;

private:
    void build(const TensorPtr& hidden, const ModelConfig& cfg, ModelWeights& weights,
               KVCache& kv_cache, const std::vector<DeviceTarget>& layer_devices,
               DeviceType default_device, int seq_len);

    // 把本次请求的 start_pos / seq_id 写入图: 闭包节点通过 runtime_state_ 读,
    // OpDispatch 节点通过回填 op_params 读。
    void inject_runtime(ComputeGraph& graph, std::vector<StartPosSlot>& slots,
                        const ForwardRequest& req);

    std::shared_ptr<LayerGraphBuilder> builder_;
    std::unique_ptr<ComputeGraph> graph_;
    // seq_len==1 的 decode 图独立缓存, 与 prefill 图共存, 跨 reset_kv_cache 复用。
    std::unique_ptr<ComputeGraph> decode_graph_;
    GraphKey cached_key_;
    GraphKey decode_cached_key_;
    GraphRuntimeStatePtr runtime_state_;
    std::vector<StartPosSlot> start_pos_slots_;
    std::vector<StartPosSlot> decode_start_pos_slots_;
    Qwen35RecurrentMemory* recurrent_memory_ = nullptr;
    KVMemory* kv_memory_ = nullptr;

    // Decode 图设备侧动态参数缓冲（捕获路径）: host_dyn_ 是 pinned 暂存,
    // dev_dyn_ 是其 device 镜像。ROPE/CPY_K/ATTN 节点在构建时把 dev_dyn_
    // 烤进 op_params；每次重放由图首的 memcpy 节点刷新 [0]=start_pos / [1]=kv_len。
    // 分配失败则保持 null → 节点回退 host 参数路径, 不捕获。
    int64_t* host_dyn_ = nullptr;
    int64_t* dev_dyn_ = nullptr;
    int64_t* host_dyn_i64() { return host_dyn_; }

    // 使用 typed CPY_K 写 KV 的层（非闭包）: 图执行后对这些层补元数据记账
    // （typed 内核不经过 kv_cache.update()）。
    std::vector<int> kv_write_layers_;
    std::vector<int> decode_kv_write_layers_;

    // decode 图稳定输入缓冲: hidden 每步地址不同, 重放图读烤死的指针, 故先拷入此缓冲。
    TensorPtr decode_input_buf_;
    bool decode_warmed_ = false;  // warmup-before-capture 标志

    // Phase 10: CUDA Graph runner (lazy-created when enabled)
#ifdef USE_CUDA
    std::unique_ptr<CudaGraphRunner> cuda_graph_runner_;
    // 6-A-6.4: single execution/capture stream, owned by GraphRuntime lifetime.
    // Created lazily on first CUDA Graph use; valid across capture ->
    // instantiate -> replay; destroyed in ~GraphRuntime only. Never destroyed
    // between capture and replay. No sync policy change: execute() stays async,
    // callers synchronize when they need results.
    cudaStream_t capture_stream_ = nullptr;
    cudaStream_t capture_stream();

    // 惰性创建动态参数缓冲（pinned host + device 镜像）。失败返回 false → 回退 host 路径。
    bool ensure_dyn_params();
    // 确保 decode 稳定输入缓冲与 hidden 形状/dtype 一致; 形状变化时 graph_invalidated=true。
    bool ensure_decode_input_buf(const TensorPtr& hidden, bool& graph_invalidated);
#endif
};

}  // namespace forge
