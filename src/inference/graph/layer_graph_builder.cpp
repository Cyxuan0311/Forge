#include "forge/inference/graph/layer_graph_builder.h"

#include "forge/inference/graph/bailingmoe3_graph_builder.h"
#include "forge/inference/graph/deepseek_graph_builder.h"
#include "forge/inference/graph/gemma4_graph_builder.h"
#include "forge/inference/graph/lfm_graph_builder.h"
#include "forge/inference/graph/llama_graph_builder.h"
#include "forge/inference/graph/muse_spark_graph_builder.h"
#include "forge/inference/graph/nanbeige_graph_builder.h"
#include "forge/inference/graph/phimoe_graph_builder.h"
#include "forge/inference/graph/qwen35_graph_builder.h"
#include "forge/inference/graph/qwen3vl_graph_builder.h"
#include "forge/inference/graph/sensenova_loop_graph_builder.h"
#include "forge/inference/graph/spark25_graph_builder.h"

namespace forge {

// 阶段 8: 删除了 GraphBuilderRegistry 单例, 改为直接工厂函数。
// ExecutionPlan 在构建期调用此函数, 不再经过注册表查表。
std::shared_ptr<LayerGraphBuilder> create_graph_builder(const std::string& arch) {
    // GQA 系列: llama / mistral / qwen / qwen2 / yi 共用同一 builder。
    // 注意: lfm2 执行计划虽与 llama 同构 (generic+gqa+silu_gated+neox+kv),
    // 但实测其 output_weight 为 null 且未走 tie_embeddings, 直接复用会让
    // output_proj 节点拿到空输入并抛 "needs a and b"。需要专用 builder。
    if (arch == "llama" || arch == "mistral" || arch == "qwen" || arch == "qwen2" || arch == "yi" ||
        arch == "k2-horizon") {
        return std::make_shared<LlamaGraphBuilder>();
    }

    // Nanbeige4.3: same typed GQA layer as llama, plus an output RMSNorm at
    // each loop boundary except the last.
    if (arch == "nanbeige") {
        return std::make_shared<NanbeigeGraphBuilder>();
    }

    // Muse-Spark (MobileLLM-R2): typed per-layer graph (QK-norm + weightless
    // per-head attention norm + sigmoid gate + residual alpha/beta + latent MoE).
    // All nodes are capture-safe, enabling CUDA Graph replay for decode.
    if (arch == "muse-spark") {
        return std::make_shared<MuseSparkGraphBuilder>();
    }

    // Gemma4: whole-layer closure builder (graph path, bit-identical to the
    // command path; no CUDA Graph capture yet -- the closure holds host KV
    // writes and dynamic positions). Nodeization for the decode speed-up is the
    // next step.
    if (arch == "gemma4") {
        return std::make_shared<Gemma4GraphBuilder>();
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

    // Phi-MoE: standard GQA decoder with a top-k MoE FFN. The device builder
    // nodes the attention (+ norm/qkv biases) and routes the MoE through the
    // same per-expert GEMV ops as the imperative path.
    if (arch == "phimoe") {
        return std::make_shared<PhimoeGraphBuilder>();
    }

    // BailingMoE3 (Ling 3.0): hybrid absorbed-MLA + GDN/KDA recurrent layers with
    // a MoE FFN. The builder emits a whole-layer closure calling
    // engine->graph_forward_layer() (the exact imperative forward_layer), so the
    // graph path is bit-identical to the command path. No CUDA Graph capture yet
    // (the closure advances host-side engine state), matching gemma4's baseline.
    if (arch == "bailingmoe3") {
        return std::make_shared<Bailingmoe3GraphBuilder>();
    }

    // LiquidAI LFM2: hybrid full-attention / shortconv decoder. Both layer kinds
    // are nodeized with typed ops (the shortconv's persistent state is baked into
    // SSM_CONV1D params), so the decode graph carries no host closures.
    // lfm3 shares this stack plus sandwich norms, frequency-factor RoPE and a
    // per-head sigmoid gate; those are nodeized (ROPE_LFM3 / SIGMOID_MUL_HEAD /
    // RMS_NORM+ADD) and A/B-verified text-identical against Lfm3Engine.
    if (arch == "lfm2") {
        return std::make_shared<LfmGraphBuilder>(/*is_lfm3=*/false);
    }
    if (arch == "lfm3") {
        return std::make_shared<LfmGraphBuilder>(/*is_lfm3=*/true);
    }

    // Spark-X2.5 (iFlytek SparkLLM): hybrid SWA/full attention, dual RoPE
    // (SWA: full 256-dim @ 10k; full: partial 64-dim @ 5M), per-head sigmoid
    // output gate, GELU-gated dense FFN. Attention runs as a whole-layer
    // closure (bit-identical to Spark25Engine); FFN is nodeized.
    if (arch == "spark2_5") {
        return std::make_shared<Spark25GraphBuilder>();
    }

    // SenseNova-Loop: stateful dual-stream mHC + GDN recurrence. Whole-layer
    // closures call the exact imperative per-layer forward; output head typed.
    if (arch == "sensenova_loop") {
        return std::make_shared<SensenovaLoopGraphBuilder>();
    }

    return nullptr;
}

}  // namespace forge
