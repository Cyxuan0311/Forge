#include "forge/inference/graph/qwen35_graph_builder.h"

#include <cstring>

#include "forge/cuda_kernels.h"
#include "forge/inference/forward_request.h"
#include "forge/inference/graph/graph_decode_kit.h"
#include "forge/inference/layers/qwen35_full_attention.h"
#include "forge/inference/layers/qwen35_linear_attention.h"
#include "forge/inference/layers/qwen35_recurrent_memory.h"
#include "forge/inference/layers/qwen35_rope.h"
#include "forge/kv_memory.h"
#include "forge/op_enum.h"
#include "forge/operators.h"

namespace forge {

namespace {

inline int ref(int node_idx) {
    return -(node_idx + 1);
}

}  // namespace

int Qwen35GraphBuilder::build_layer(const GraphBuildContext& bctx) {
    if (bctx.weights.layer_type == LayerType::LinearAttention) {
        return build_linear_attn_layer(bctx);
    }
    return build_full_attn_layer(bctx);
}

int Qwen35GraphBuilder::build_full_attn_layer(const GraphBuildContext& bctx) {
    ComputeGraph& graph = bctx.graph;
    const auto& cfg = bctx.config;
    const auto& lw = bctx.weights;
    KVCache& kv_cache = bctx.kv_cache;
    const int hidden_idx = bctx.hidden_idx;
    const int layer_idx = bctx.layer_idx;
    const int seq_len = bctx.seq_len;
    const DeviceType dev = bctx.device;
    auto runtime = bctx.runtime;

    const float rms_eps = cfg.rms_norm_eps;

    int32_t eps_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
    std::memcpy(eps_params, &rms_eps, sizeof(float));

    int attn_w_idx = graph.add_input(lw.attn_norm());
    int normed_idx =
        graph.add_node("attn_norm", OpType::RMS_NORM, {hidden_idx, attn_w_idx}, eps_params, dev);

    // Typed full-attention chain（捕获可达）。门控条件:
    //   - CUDA: 只有 CUDA 才有 dst 内核 + 捕获收益; CPU 保持闭包（数值同一路径）。
    //   - 连续 KVCache: paged 存储的写/读走 kv_memory, typed KV 节点绑定连续
    //     store, 不能用。
    //   - rope 变体: rope dst 内核实现 rotate-half（含 n_rot 部分旋转, 与
    //     Qwen35Rope::apply_cpu 同约定）。文本 MRoPE 退化为单位置旋转, 可用;
    //     Proportional（yarn 类缩放）无 dst 内核, 退回闭包。
    const bool contiguous_kv = (bctx.kv_memory == nullptr || !bctx.kv_memory->is_paged());
    const bool rope_supported =
        (cfg.rope_type != RopeType::Proportional && cfg.rope_type != RopeType::None);
    if (dev == DeviceType::CUDA && contiguous_kv && rope_supported) {
        DecodeKitConfig kcfg;
        kcfg.num_heads = cfg.num_heads;
        kcfg.num_kv_heads = cfg.num_kv_heads;
        kcfg.head_dim = cfg.head_dim;
        kcfg.rope_theta = cfg.rope_theta;
        // Qwen35Rope::apply_cpu 是 rotate-half 约定（[d, d+half]）, 与 ROPE 内核
        // 的 neox 分支一致。
        kcfg.use_neox_rope = true;
        // 部分旋转维度（MRoPE/rope_dimension_count < head_dim 时 < head_dim;
        // 内核只旋转前 n_rot 维, 尾部透传）。
        kcfg.rope_rot_dim = Qwen35Rope::rot_dim(cfg);

        int q_full_idx =
            graph.add_node("q_proj", OpType::MUL_MAT_TRANSB,
                           {ref(normed_idx), graph.add_input(lw.attn_q())}, nullptr, dev);
        int k_idx = graph.add_node("k_proj", OpType::MUL_MAT_TRANSB,
                                   {ref(normed_idx), graph.add_input(lw.attn_k())}, nullptr, dev);
        int v_idx = graph.add_node("v_proj", OpType::MUL_MAT_TRANSB,
                                   {ref(normed_idx), graph.add_input(lw.attn_v())}, nullptr, dev);

        // qwen3.5 把 Q 与 gate 一起投影（attn_q: [2*q_dim, hidden], 每 head [Q|gate]）,
        // SPLIT_Q / SPLIT_Q_GATE 各取一半。
        int32_t split_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
        split_params[0] = cfg.num_heads;
        split_params[1] = cfg.head_dim;
        int q_idx =
            graph.add_node("split_q", OpType::SPLIT_Q, {ref(q_full_idx)}, split_params, dev);
        int gate_idx = graph.add_node("split_q_gate", OpType::SPLIT_Q_GATE, {ref(q_full_idx)},
                                      split_params, dev);

        // Per-head Q/K RMS norm（可无）。rows = seq*heads, width = head_dim。
        if (lw.attn_q_norm()) {
            int32_t qk_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
            qk_params[0] = cfg.num_heads;
            qk_params[1] = cfg.head_dim;
            std::memcpy(qk_params + 2, &cfg.rms_norm_eps, sizeof(float));
            q_idx = graph.add_node("q_norm", OpType::QK_NORM,
                                   {ref(q_idx), graph.add_input(lw.attn_q_norm())}, qk_params, dev);
        }
        if (lw.attn_k_norm()) {
            int32_t qk_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
            qk_params[0] = cfg.num_kv_heads;
            qk_params[1] = cfg.head_dim;
            std::memcpy(qk_params + 2, &cfg.rms_norm_eps, sizeof(float));
            k_idx = graph.add_node("k_norm", OpType::QK_NORM,
                                   {ref(k_idx), graph.add_input(lw.attn_k_norm())}, qk_params, dev);
        }

        int q_rope_idx = emit_rope_node(bctx, q_idx, /*is_q=*/1, cfg.num_heads, kcfg);
        int k_rope_idx = emit_rope_node(bctx, k_idx, /*is_q=*/0, cfg.num_kv_heads, kcfg);

        KVNodes kv = emit_kv_nodes(bctx, k_rope_idx, v_idx);
        int attn_idx = emit_flash_attn_node(bctx, q_rope_idx, kv, kcfg);

        // Gated attention: out = attn * sigmoid(gate), 再 attn_output 投影 + 残差。
        int gated_idx = graph.add_node("attn_gate", OpType::SIGMOID_MUL,
                                       {ref(gate_idx), ref(attn_idx)}, nullptr, dev);
        int proj_idx =
            graph.add_node("out_proj", OpType::MUL_MAT_TRANSB,
                           {ref(gated_idx), graph.add_input(lw.attn_output())}, nullptr, dev);
        return graph.add_node("residual_add", OpType::ADD, {hidden_idx, ref(proj_idx)}, nullptr,
                              dev);
    }

    // Fallback: 单体闭包（paged KV / partial rotary / CPU 路径保持原行为）。
    // Full attention: encapsulate Qwen35FullAttention::attend as a single node.
    // This handles split_q_gate, per-head QK-Norm, MRoPE, KV cache update, SDPA,
    // sigmoid(gate)*attn_out, and attn_output projection internally.
    Qwen35FullAttention full_attn(kv_cache);
    int attn_out_idx = graph.add_node(
        "full_attn", "full_attn", {ref(normed_idx)},
        [full_attn = std::move(full_attn), &cfg, &lw, runtime, layer_idx, seq_len,
         dev](const std::vector<TensorPtr>& inputs) mutable -> TensorPtr {
            ForwardRequest req = ForwardRequest::from_hidden(seq_len, runtime->start_pos,
                                                             runtime->seq_id);
            LayerExecutionContext lctx{cfg, lw, req, layer_idx, dev};
            return full_attn.attend(inputs[0], lctx);
        },
        dev);

    int after_attn_idx =
        graph.add_node("residual_add", OpType::ADD, {hidden_idx, ref(attn_out_idx)}, nullptr, dev);

    // FFN: follows Qwen35Engine::apply_ffn exactly.
    // Uses post_attention_norm (not ffn_norm) as the FFN input normalization.
    int ffn_in_idx = after_attn_idx;
    if (lw.post_attention_norm()) {
        int post_norm_w_idx = graph.add_input(lw.post_attention_norm());
        ffn_in_idx = graph.add_node("post_attn_norm", OpType::RMS_NORM,
                                    {ref(after_attn_idx), post_norm_w_idx}, eps_params, dev);
    }

    int w1_idx = graph.add_input(lw.w1());
    int gate_idx = graph.add_node("gate_proj", OpType::MUL_MAT_TRANSB,
                                  {ref(ffn_in_idx), w1_idx}, nullptr, dev);

    int w3_idx = graph.add_input(lw.w3());
    int up_idx = graph.add_node("up_proj", OpType::MUL_MAT_TRANSB,
                                {ref(ffn_in_idx), w3_idx}, nullptr, dev);

    // Phase 11: silu(gate) * up 拆成两个 typed 节点 (SILU / MUL 都有 dst 内核)。
    // 闭包版每步分配一个 [M, inter] 张量再拷回 planner 缓冲; 拆开后全程 dst 注入,
    // 零分配。逐元素运算、无归约, 数值与闭包版完全一致。
    int silu_idx = graph.add_node("gate_silu", OpType::SILU, {ref(gate_idx)}, nullptr, dev);
    int ffn_mid_idx = graph.add_node("silu_multiply", OpType::MUL,
                                     {ref(silu_idx), ref(up_idx)}, nullptr, dev);

    int w2_idx = graph.add_input(lw.w2());
    int down_idx = graph.add_node("down_proj", OpType::MUL_MAT_TRANSB,
                                  {ref(ffn_mid_idx), w2_idx}, nullptr, dev);

    return graph.add_node("ffn_residual_add", OpType::ADD,
                          {ref(after_attn_idx), ref(down_idx)}, nullptr, dev);
}

int Qwen35GraphBuilder::build_linear_attn_layer(const GraphBuildContext& bctx) {
    ComputeGraph& graph = bctx.graph;
    const auto& cfg = bctx.config;
    const auto& lw = bctx.weights;
    KVCache& kv_cache = bctx.kv_cache;
    const int hidden_idx = bctx.hidden_idx;
    const int layer_idx = bctx.layer_idx;
    const int seq_len = bctx.seq_len;
    const DeviceType dev = bctx.device;
    auto runtime = bctx.runtime;
    auto* recurrent_memory = bctx.recurrent_memory;

    const float rms_eps = cfg.rms_norm_eps;

    int32_t eps_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
    std::memcpy(eps_params, &rms_eps, sizeof(float));

    int attn_w_idx = graph.add_input(lw.attn_norm());
    int normed_idx =
        graph.add_node("attn_norm", OpType::RMS_NORM, {hidden_idx, attn_w_idx}, eps_params, dev);

    // Linear attention: encapsulate Qwen35LinearAttention::apply as a single node.
    // This handles all SSM operations internally, including conv_state and ssm_state updates.
    if (!recurrent_memory) {
        return hidden_idx;
    }

    Qwen35LinearAttention linear_attn(*recurrent_memory);
    int attn_out_idx = graph.add_node(
        "linear_attn", "linear_attn", {ref(normed_idx)},
        [linear_attn = std::move(linear_attn), &cfg, &lw, runtime, layer_idx, seq_len,
         dev](const std::vector<TensorPtr>& inputs) mutable -> TensorPtr {
            ForwardRequest req = ForwardRequest::from_hidden(seq_len, runtime->start_pos,
                                                             runtime->seq_id);
            LayerExecutionContext lctx{cfg, lw, req, layer_idx, dev};
            return linear_attn.apply(inputs[0], lctx);
        },
        dev);

    int after_attn_idx =
        graph.add_node("residual_add", OpType::ADD, {hidden_idx, ref(attn_out_idx)}, nullptr, dev);

    // FFN (same as FullAttention layer)
    int ffn_in_idx = after_attn_idx;
    if (lw.post_attention_norm()) {
        int post_norm_w_idx = graph.add_input(lw.post_attention_norm());
        ffn_in_idx = graph.add_node("post_attn_norm", OpType::RMS_NORM,
                                    {ref(after_attn_idx), post_norm_w_idx}, eps_params, dev);
    }

    int w1_idx = graph.add_input(lw.w1());
    int gate_idx = graph.add_node("gate_proj", OpType::MUL_MAT_TRANSB,
                                  {ref(ffn_in_idx), w1_idx}, nullptr, dev);

    int w3_idx = graph.add_input(lw.w3());
    int up_idx = graph.add_node("up_proj", OpType::MUL_MAT_TRANSB,
                                {ref(ffn_in_idx), w3_idx}, nullptr, dev);

    // Phase 11: silu(gate) * up 拆成两个 typed 节点 (SILU / MUL 都有 dst 内核)。
    // 闭包版每步分配一个 [M, inter] 张量再拷回 planner 缓冲; 拆开后全程 dst 注入,
    // 零分配。逐元素运算、无归约, 数值与闭包版完全一致。
    int silu_idx = graph.add_node("gate_silu", OpType::SILU, {ref(gate_idx)}, nullptr, dev);
    int ffn_mid_idx = graph.add_node("silu_multiply", OpType::MUL,
                                     {ref(silu_idx), ref(up_idx)}, nullptr, dev);

    int w2_idx = graph.add_input(lw.w2());
    int down_idx = graph.add_node("down_proj", OpType::MUL_MAT_TRANSB,
                                  {ref(ffn_mid_idx), w2_idx}, nullptr, dev);

    return graph.add_node("ffn_residual_add", OpType::ADD,
                          {ref(after_attn_idx), ref(down_idx)}, nullptr, dev);
}

int Qwen35GraphBuilder::build_output(ComputeGraph& graph, int hidden_idx,
                                     const ModelWeights& weights, const ModelConfig& cfg,
                                     DeviceType dev) {
    int out_norm_w_idx = graph.add_input(weights.output_norm);
    float out_eps = cfg.rms_norm_eps;
    int32_t out_eps_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
    std::memcpy(out_eps_params, &out_eps, sizeof(float));
    int norm_idx = graph.add_node("output_norm", OpType::RMS_NORM, {ref(hidden_idx), out_norm_w_idx},
                                  out_eps_params, dev);

    auto output_weight = weights.output_weight;
    if (!output_weight && cfg.tie_embeddings) {
        output_weight = weights.token_embedding;
    }
    int out_w_idx = graph.add_input(output_weight);
    return graph.add_node("output_proj", OpType::MUL_MAT_TRANSB, {ref(norm_idx), out_w_idx},
                          nullptr, dev);
}

}  // namespace forge
