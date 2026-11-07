#include "forge/inference/graph/llama_graph_builder.h"

#include <cstring>
#include <vector>

#include "forge/cuda_kernels.h"
#include "forge/inference/graph/graph_decode_kit.h"
#include "forge/op_enum.h"
#include "forge/operators.h"

#ifdef USE_CUDA
#    include <cuda_runtime.h>
#endif

namespace forge {

namespace {

// 图内节点引用使用负数编码, 与 GraphNode::input_indices 约定一致。
inline int ref(int node_idx) {
    return -(node_idx + 1);
}

}  // namespace

int LlamaGraphBuilder::build_layer(const GraphBuildContext& bctx) {
    ComputeGraph& graph = bctx.graph;
    const auto& cfg = bctx.config;
    const auto& lw = bctx.weights;
    const int hidden_idx = bctx.hidden_idx;
    const DeviceType dev = bctx.device;

    // M4: 全层解码模板（emit_decode_layer）为默认路径, 其默认 DecodeLayerHooks{}
    // 即 llama/qwen2/deepseek 标准 GQA 行为（wq/wk/wv/wo + QKV bias + 无 QK-Norm
    // + 无门控 + SiLUGated + CPU 融合 out_proj+残差）。FORGE_NO_KIT_LAYER=1 回退
    // 到下方手工序列做 A/B 对照（与 lfm2/lfm3/spark25/qwen35 一致的全局开关）。
    DecodeKitConfig kcfg;
    kcfg.num_heads = cfg.num_heads;
    kcfg.num_kv_heads = cfg.num_kv_heads;
    kcfg.head_dim = cfg.head_dim;
    kcfg.rope_theta = cfg.rope_theta;
    kcfg.use_neox_rope = cfg.use_neox_rope;
    if (std::getenv("FORGE_NO_KIT_LAYER") == nullptr) {
        return emit_decode_layer(bctx, kcfg);
    }

    // Phase 11: 解码层构件（RoPE / KV / 注意力 / FFN）全部来自公共 kit,
    // 与 deepseek / qwen35 / qwen3vl 共用同一份实现。

    // === Attention ===

    int attn_w_idx = graph.add_input(lw.attn_norm());
    int32_t eps_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
    std::memcpy(eps_params, &cfg.rms_norm_eps, sizeof(float));
    int normed_idx =
        graph.add_node("attn_norm", OpType::RMS_NORM, {hidden_idx, attn_w_idx}, eps_params, dev);

    int wq_idx = graph.add_input(lw.wq());
    // Phase 11-B4: q/k/v 共享一次 x 量化（仅 decode / Q4_0|Q4_K / 无分发覆写时）。
    maybe_emit_shared_x_quant(bctx, normed_idx);
    std::vector<int> q_inputs = {ref(normed_idx), wq_idx};
    if (lw.bq()) q_inputs.push_back(graph.add_input(lw.bq()));
    int q_idx = graph.add_node("q_proj", OpType::MUL_MAT_TRANSB, q_inputs, nullptr, dev);

    int wk_idx = graph.add_input(lw.wk());
    std::vector<int> k_inputs = {ref(normed_idx), wk_idx};
    if (lw.bk()) k_inputs.push_back(graph.add_input(lw.bk()));
    int k_idx = graph.add_node("k_proj", OpType::MUL_MAT_TRANSB, k_inputs, nullptr, dev);

    int wv_idx = graph.add_input(lw.wv());
    std::vector<int> v_inputs = {ref(normed_idx), wv_idx};
    if (lw.bv()) v_inputs.push_back(graph.add_input(lw.bv()));
    int v_idx = graph.add_node("v_proj", OpType::MUL_MAT_TRANSB, v_inputs, nullptr, dev);

    int q_rope_idx = emit_rope_node(bctx, q_idx, /*is_q=*/1, cfg.num_heads, kcfg);
    int k_rope_idx = emit_rope_node(bctx, k_idx, /*is_q=*/0, cfg.num_kv_heads, kcfg);

    KVNodes kv = emit_kv_nodes(bctx, k_rope_idx, v_idx);
    int attn_idx = emit_flash_attn_node(bctx, q_rope_idx, kv, kcfg);

    int wo_idx = graph.add_input(lw.wo());

    // CPU decode 的融合 attn 输出投影 + 残差
    bool use_attn_proj_fused =
        (dev == DeviceType::CPU && bctx.seq_len == 1 &&
         (lw.wo()->dtype() == DataType::Q4_0 || lw.wo()->dtype() == DataType::Q4_K ||
          lw.wo()->dtype() == DataType::Q5_K || lw.wo()->dtype() == DataType::Q6_K ||
          lw.wo()->dtype() == DataType::Q2_K || lw.wo()->dtype() == DataType::Q3_K));

    int after_attn_idx;
    if (use_attn_proj_fused) {
        after_attn_idx = graph.add_node(
            "attn_proj_fused", "attn_proj_fused", {ref(attn_idx), hidden_idx},
            [&lw](const std::vector<TensorPtr>& inputs) -> TensorPtr {
                auto wo_dtype = lw.wo()->dtype();
                if (wo_dtype == DataType::Q4_0) {
                    return ops::matmul_transB_fused_attn_proj_residual_q4_0(inputs[0], lw.wo(),
                                                                             inputs[1]);
                } else if (wo_dtype == DataType::Q4_K) {
                    return ops::matmul_transB_fused_attn_proj_residual_q4_k(inputs[0], lw.wo(),
                                                                             inputs[1]);
                } else if (wo_dtype == DataType::Q5_K) {
                    return ops::matmul_transB_fused_attn_proj_residual_q5_k(inputs[0], lw.wo(),
                                                                             inputs[1]);
                } else if (wo_dtype == DataType::Q6_K) {
                    return ops::matmul_transB_fused_attn_proj_residual_q6_k(inputs[0], lw.wo(),
                                                                             inputs[1]);
                } else if (wo_dtype == DataType::Q2_K) {
                    return ops::matmul_transB_fused_attn_proj_residual_q2_k(inputs[0], lw.wo(),
                                                                             inputs[1]);
                } else if (wo_dtype == DataType::Q3_K) {
                    return ops::matmul_transB_fused_attn_proj_residual_q3_k(inputs[0], lw.wo(),
                                                                             inputs[1]);
                }
                return ops::add(inputs[1], ops::matmul_transB(inputs[0], lw.wo()));
            },
            dev);
    } else {
        int proj_idx = graph.add_node("out_proj", OpType::MUL_MAT_TRANSB,
                                      {ref(attn_idx), wo_idx}, nullptr, dev);
        after_attn_idx =
            graph.add_node("residual_add", OpType::ADD, {hidden_idx, ref(proj_idx)}, nullptr, dev);
    }

    // === FFN ===
    return emit_ffn(bctx, after_attn_idx);
}

int LlamaGraphBuilder::build_output(ComputeGraph& graph, int hidden_idx,
                                    const ModelWeights& weights, const ModelConfig& cfg,
                                    DeviceType dev) {
    int out_norm_w_idx = graph.add_input(weights.output_norm);
    float out_eps = cfg.rms_norm_eps;
    int32_t out_eps_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
    std::memcpy(out_eps_params, &out_eps, sizeof(float));
    int norm_idx = graph.add_node("output_norm", OpType::RMS_NORM, {ref(hidden_idx), out_norm_w_idx},
                                  out_eps_params, dev);

    // Phase 11: typed OUTPUT_PROJ 节点。tie_embeddings 在构建期静态解析。
    auto output_weight = weights.output_weight;
    if (!output_weight && cfg.tie_embeddings) {
        output_weight = weights.token_embedding;
    }
    int out_w_idx = graph.add_input(output_weight);
    return graph.add_node("output_proj", OpType::OUTPUT_PROJ, {ref(norm_idx), out_w_idx}, nullptr,
                          dev);
}

}  // namespace forge
