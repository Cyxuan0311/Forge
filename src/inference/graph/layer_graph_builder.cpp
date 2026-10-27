#include "forge/inference/graph/layer_graph_builder.h"

#include "forge/inference/graph/deepseek_graph_builder.h"
#include "forge/inference/graph/llama_graph_builder.h"
#include "forge/inference/graph/qwen35_graph_builder.h"
#include "forge/inference/graph/qwen3vl_graph_builder.h"

namespace forge {

// 阶段 8: 删除了 GraphBuilderRegistry 单例, 改为直接工厂函数。
// ExecutionPlan 在构建期调用此函数, 不再经过注册表查表。
std::shared_ptr<LayerGraphBuilder> create_graph_builder(const std::string& arch) {
    // GQA 系列: llama / mistral / qwen / qwen2 / yi 共用同一 builder。
    // 注意: lfm2 执行计划虽与 llama 同构 (generic+gqa+silu_gated+neox+kv),
    // 但实测其 output_weight 为 null 且未走 tie_embeddings, 直接复用会让
    // output_proj 节点拿到空输入并抛 "needs a and b"。需要专用 builder。
    if (arch == "llama" || arch == "mistral" || arch == "qwen" ||
        arch == "qwen2" || arch == "yi") {
        return std::make_shared<LlamaGraphBuilder>();
    }

    // DeepSeek 系列: deepseek / deepseek_v2 / deepseek_v3 共用同一 builder。
    if (arch == "deepseek" || arch == "deepseek_v2" || arch == "deepseek_v3") {
        return std::make_shared<DeepSeekGraphBuilder>();
    }

    // Qwen3.5 (SSM hybrid: FullAttention + LinearAttention with Gated Delta Net)。
    if (arch == "qwen35") {
        return std::make_shared<Qwen35GraphBuilder>();
    }

    // Qwen3-VL: standard GQA decoder with per-head QK-Norm + MRoPE.
    if (arch == "qwen3vl") {
        return std::make_shared<Qwen3vlGraphBuilder>();
    }

    return nullptr;
}

}  // namespace forge
