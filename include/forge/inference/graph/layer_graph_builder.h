#pragma once

// LayerGraphBuilder: 按架构声明单层计算图。
//
// 与重构前的差别有三点:
//   1. 位置参数收敛为 GraphBuildContext, 与 LayerExecutionContext 保持同一形态,
//      新增一个运行期量不再需要修改所有 builder 的签名。
//   2. start_pos 不再由 builder 捕获。builder 只在 op_params 里留出槽位并登记,
//      具体值由 GraphRuntime 在每次执行前回填, 因此缓存图可以跨 start_pos 复用。
//   3. 注册从静态对象改为显式函数调用, 不再依赖静态库的 force-link 行为。

#include <memory>
#include <string>
#include <vector>

#include "forge/compute_graph.h"
#include "forge/inference/graph/graph_runtime_state.h"
#include "forge/kv_cache.h"
#include "forge/model.h"

namespace forge {

class Qwen35RecurrentMemory;
class KVMemory;
class TransformerEngine;  // graph builders (whole-layer closure) reach the engine
                          // to run one layer exactly as the imperative path.

struct GraphBuildContext {
    ComputeGraph& graph;
    const ModelConfig& config;
    const LayerWeights& weights;
    KVCache& kv_cache;

    // 执行期共享状态。builder 把它按值捕获进 lambda(shared_ptr 拷贝),
    // 节点执行时读到的是 engine 最新写入的 start_pos / seq_id。
    GraphRuntimeStatePtr runtime;

    // builder 登记需要执行前回填 start_pos 的 op_params 槽。
    std::vector<StartPosSlot>* start_pos_slots = nullptr;

    // CUDA Graph 设备侧动态参数缓冲（dev_dyn_）。非空时 bake 进 ROPE/CPY_K/ATTN
    // 的 op_params，使捕获图每步经前导 memcpy 节点刷新位置/kv_len；null 时回退
    // host 参数路径（record_*_slot 每步打补丁），不捕获。
    const int64_t* dev_dyn_params = nullptr;

    // 使用 typed CPY_K 写入 KV 的层（非闭包）。GraphRuntime 在每步后对这些层
    // 调 note_graph_write() 补元数据记账，因为 typed 内核不经过 kv_cache.update()。
    std::vector<int>* kv_write_layers = nullptr;

    // 拥有本图的 engine 指针。整层闭包 builder（gemma4 等自定义架构）捕获它,
    // 以 graph_forward_layer() 运行与命令式完全一致的单层前向。非自定义架构时为
    // nullptr, builder 不得使用。
    TransformerEngine* engine = nullptr;

    int hidden_idx = 0;
    int layer_idx = 0;
    int seq_len = 0;
    DeviceType device = DeviceType::CPU;

    // Qwen3.5 循环状态 (Gated Delta Net 的 conv_state / ssm_state)。
    // 非 Qwen3.5 架构时为 nullptr, builder 无需关心。
    Qwen35RecurrentMemory* recurrent_memory = nullptr;

    // Paged KV 存储（KVMemory）。非 null 且 is_paged() 时 KV 写/读必须走
    // paged 路径 —— builder 不得发射针对连续 KVCache 的 typed KV 节点, 应退回
    // 闭包（闭包内经 kv_memory_->write_kv 分派）。null = 纯连续 KVCache。
    KVMemory* kv_memory = nullptr;

    // SSM typed 链烤入状态指针时把 req.seq_id 写进 *baked_seq_slot（构建开始
    // 时 GraphRuntime 先清为 -1）。运行期 GraphRuntime 每步比对 req.seq_id,
    // 变化则重建图 —— 状态缓冲按 seq_id 惰性分配, 烤死的指针跨 seq 无效。
    int64_t* baked_seq_slot = nullptr;

    // LFM3 global proportional-RoPE freq-factor divisor mask (rope_freqs.weight).
    // nullptr for architectures without it (LFM2). The builder bakes the device
    // pointer into the ROPE_LFM3 node params; stable for the graph's lifetime.
    const TensorPtr* lfm3_freq_factors = nullptr;

    // Gemma4 per-layer embedding stable device buffer (pointer constant across
    // decode steps, refreshed each step by GraphRuntime via pinned staging). The
    // builder bakes views of it into the GELU_MUL_PER_LAYER node params so the
    // per-layer embedding gate is CUDA-Graph capture-safe. nullptr when the emb
    // should stay a closure (prefill / no per-layer embedding / non-CUDA).
    TensorPtr ple_device_buffer;

    void record_start_pos_slot(int node_idx, int int32_offset) const {
        if (start_pos_slots) {
            start_pos_slots->push_back(StartPosSlot{node_idx, int32_offset,
                                                    GraphParamSlotKind::StartPos});
        }
    }

    // Phase 11: 登记一个“注意力可见 KV 行数”参数槽，执行前回填 req.end_pos()。
    // window>0（SWA ring 层）时回填 min(end_pos, window)。
    void record_kv_len_slot(int node_idx, int int32_offset, int window = 0) const {
        if (start_pos_slots) {
            start_pos_slots->push_back(
                StartPosSlot{node_idx, int32_offset, GraphParamSlotKind::KvLen, window});
        }
    }
};

class LayerGraphBuilder {
public:
    virtual ~LayerGraphBuilder() = default;

    virtual std::string name() const = 0;

    // 返回本层输出节点在图中的下标。
    virtual int build_layer(const GraphBuildContext& bctx) = 0;

    // 输出头(output norm + projection)。不涉及运行期状态。
    // dev: 输出段设备, 调用方传最后一层的设备——hidden 已驻留该设备, 把输出段
    // 落到别处(如默认 CPU)会插入跨设备拷贝并让 CPU kernel 读到 GPU 权重指针。
    virtual int build_output(ComputeGraph& graph, int hidden_idx, const ModelWeights& weights,
                            const ModelConfig& cfg, DeviceType dev) = 0;
};

// 显式创建内建 graph builder。返回 nullptr 表示该架构不支持 graph 执行。
//
// 重构前依赖静态初始化对象注册 + GraphBuilderRegistry 单例查表, 而 builder 位于
// 静态库中: 若没有其他符号引用该 translation unit, 链接器会整体丢弃, 注册表在运行
// 时为空, 表现为"某架构突然不支持 graph"。阶段 8 删除了 registry, 改为显式工厂函数,
// ExecutionPlan 在构建期直接调用, 消除对链接顺序的隐式依赖。
std::shared_ptr<LayerGraphBuilder> create_graph_builder(const std::string& arch);

}  // namespace forge
