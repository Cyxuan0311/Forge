#include "forge/inference/graph/spark25_graph_builder.h"

#include <cstring>

#include "forge/inference/graph/graph_decode_kit.h"
#include "forge/op_enum.h"
#include "forge/operators.h"

namespace forge {

// 图内节点引用使用负数编码, 与 GraphNode::input_indices 约定一致。
inline int ref(int node_idx) {
    return -(node_idx + 1);
}

int Spark25GraphBuilder::build_layer(const GraphBuildContext& bctx) {
    ComputeGraph& graph = bctx.graph;
    const int hidden_idx = bctx.hidden_idx;
    const DeviceType dev = bctx.device;
    const auto& cfg = bctx.config;
    const auto& lw = bctx.weights;
    const int layer_idx = bctx.layer_idx;
    const int seq_len = bctx.seq_len;

    // M4: kit 路径（FORGE_KIT_LAYER=1 门控, 默认仍手工）。spark2_5 仍是标准
    // GQA + 残差 + FFN, 差异仅 RoPE_PARTIAL（per-layer n_rot/theta + dev_dyn 位置）
    // 与 headwise 输出门控 + GeGLU FFN, 全部由 hooks 注入。
    if (std::getenv("FORGE_KIT_LAYER")) {
        DecodeKitConfig kcfg;
        kcfg.num_heads = cfg.num_heads;
        kcfg.num_kv_heads = cfg.num_kv_heads;
        kcfg.head_dim = cfg.head_dim;
        kcfg.rope_theta = cfg.rope_theta;
        DecodeLayerHooks h;
        h.attn_gate = DecodeLayerHooks::AttnGate::HeadwiseMulHead;  // SIGMOID_MUL_HEAD
        h.ffn_gelu = true;                                          // GeGLU
        h.rope = [](const GraphBuildContext& b, int src, int is_q, int num_h) -> int {
            const auto& c = b.config;
            const int layer = b.layer_idx;
            const int sl = b.seq_len;
            const bool is_swa =
                (layer < static_cast<int>(c.swa_layers.size()) && c.swa_layers[layer] == 1);
            const int n_rot = is_swa
                                  ? (c.rope_dim_count_swa > 0 ? c.rope_dim_count_swa : c.head_dim)
                                  : (c.rope_dim_count > 0 ? c.rope_dim_count : c.head_dim);
            const float theta = is_swa ? c.rope_theta_swa : c.rope_theta;
            const bool use_dev_pos = (b.dev_dyn_params != nullptr);
            ComputeGraph& g = b.graph;
            const DeviceType dv = b.device;
            int32_t params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
            params[0] = num_h;
            params[1] = c.head_dim;
            params[2] = sl;
            std::memcpy(params + 6, &theta, sizeof(float));
            params[7] = n_rot;
            params[9] = (dv == DeviceType::CUDA) ? 1 : 0;
            params[8] = use_dev_pos ? 1 : 0;
            std::memcpy(params + 10, &b.dev_dyn_params, sizeof(void*));
            int idx = g.add_node((is_q ? "L" + std::to_string(layer) + ":q_rope"
                                       : "L" + std::to_string(layer) + ":k_rope"),
                                 OpType::ROPE_PARTIAL, {ref(src)}, params, dv);
            b.record_start_pos_slot(idx, 4);
            return idx;
        };
        return emit_decode_layer(bctx, kcfg, h);
    }

    // RMS_NORM 的 eps 烘焙进 op_params (与 llama / gemma4 builder 同约定)。
    float eps = cfg.rms_norm_eps;
    int32_t eps_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
    std::memcpy(eps_params, &eps, sizeof(float));

    // ---- Attention norm ----
    int attn_norm_w_idx = graph.add_input(lw.attn_norm());
    int attn_normed_idx = graph.add_node("attn_norm", OpType::RMS_NORM,
                                         {hidden_idx, attn_norm_w_idx}, eps_params, dev);

    // ---- Per-layer RoPE config: SWA 层旋转完整 256 维 @10k, full 层仅旋转前
    //      64 维 @5M (split-half)。n_rot/theta 每层不同, 烘焙进 rope 节点参数。----
    bool is_swa = (layer_idx < (int)cfg.swa_layers.size() && cfg.swa_layers[layer_idx] == 1);
    int n_rot = is_swa ? (cfg.rope_dim_count_swa > 0 ? cfg.rope_dim_count_swa : cfg.head_dim)
                       : (cfg.rope_dim_count > 0 ? cfg.rope_dim_count : cfg.head_dim);
    float theta = is_swa ? cfg.rope_theta_swa : cfg.rope_theta;
    int num_heads = cfg.num_heads;
    int num_kv_heads = cfg.num_kv_heads;
    int head_dim = cfg.head_dim;

    // ---- QKV projection (loader 已把 fused attn_qkv 切分为 wq/wk/wv) ----
    int wq_idx = graph.add_input(lw.wq());
    int wk_idx = graph.add_input(lw.wk());
    int wv_idx = graph.add_input(lw.wv());
    int q_idx = graph.add_node("q_proj", OpType::MUL_MAT_TRANSB, {ref(attn_normed_idx), wq_idx},
                               nullptr, dev);
    int k_idx = graph.add_node("k_proj", OpType::MUL_MAT_TRANSB, {ref(attn_normed_idx), wk_idx},
                               nullptr, dev);
    int v_idx = graph.add_node("v_proj", OpType::MUL_MAT_TRANSB, {ref(attn_normed_idx), wv_idx},
                               nullptr, dev);

    // ---- RoPE (split-half partial, 单边 n_rot/theta 烘焙; start_pos 捕获安全:
    //      [8] 旗标 + [10..11] dev_dyn 指针, 内核读 dev_dyn[0] 取每步位置;
    //      无设备缓冲时退回 params[4..5]（record_start_pos_slot 每步打补丁）。
    //      缺省 dev_dyn 路径时捕获图会烤死构建期位置 → token-1 对、token-2+ 偏。----
    const bool q_use_dev_pos = (bctx.dev_dyn_params != nullptr);
    int32_t q_rope_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
    q_rope_params[0] = num_heads;
    q_rope_params[1] = head_dim;
    q_rope_params[2] = seq_len;
    std::memcpy(q_rope_params + 6, &theta, sizeof(float));
    q_rope_params[7] = n_rot;
    q_rope_params[9] = (dev == DeviceType::CUDA) ? 1 : 0;
    q_rope_params[8] = q_use_dev_pos ? 1 : 0;
    std::memcpy(q_rope_params + 10, &bctx.dev_dyn_params, sizeof(void*));
    int q_rope_idx =
        graph.add_node("q_rope", OpType::ROPE_PARTIAL, {ref(q_idx)}, q_rope_params, dev);
    bctx.record_start_pos_slot(q_rope_idx, 4);

    int32_t k_rope_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
    k_rope_params[0] = num_kv_heads;
    k_rope_params[1] = head_dim;
    k_rope_params[2] = seq_len;
    std::memcpy(k_rope_params + 6, &theta, sizeof(float));
    k_rope_params[7] = n_rot;
    k_rope_params[9] = (dev == DeviceType::CUDA) ? 1 : 0;
    k_rope_params[8] = q_use_dev_pos ? 1 : 0;
    std::memcpy(k_rope_params + 10, &bctx.dev_dyn_params, sizeof(void*));
    int k_rope_idx =
        graph.add_node("k_rope", OpType::ROPE_PARTIAL, {ref(k_idx)}, k_rope_params, dev);
    bctx.record_start_pos_slot(k_rope_idx, 4);

    // ---- KV write + read (emit_kv_nodes 对 SWA ring 层自动退切片 / RING_GATHER) ----
    KVNodes kv = emit_kv_nodes(bctx, k_rope_idx, v_idx, /*full_view=*/true);

    // ---- GQA flash attention (kv_len 槽位由 emit_flash_attn_node 记录, ring 层夹到窗口) ----
    DecodeKitConfig kcfg;
    kcfg.num_heads = num_heads;
    kcfg.num_kv_heads = num_kv_heads;
    kcfg.head_dim = head_dim;
    kcfg.rope_theta = theta;
    int attn_out_idx = emit_flash_attn_node(bctx, q_rope_idx, kv, kcfg);

    // ---- Per-head sigmoid 输出门控: gate = matmul(normed, attn_gate) ----
    // 复用 OpType::SIGMOID_MUL_HEAD (输入 gate[M,n_head]、x[M,n_head*head_dim],
    // 逐头 x[s,h*head_dim+d] *= sigmoid(gate[s,h]), 与引擎 headwise_sigmoid_gate
    // 逐位一致, 无需新 op)。
    int attn_gate_w_idx = graph.add_input(lw.attn_gate());
    int gate_idx = graph.add_node("attn_gate_proj", OpType::MUL_MAT_TRANSB,
                                  {ref(attn_normed_idx), attn_gate_w_idx}, nullptr, dev);
    int gated_idx = graph.add_node("attn_gate", OpType::SIGMOID_MUL_HEAD,
                                   {ref(gate_idx), ref(attn_out_idx)}, nullptr, dev);

    // ---- Output projection ----
    int wo_idx = graph.add_input(lw.wo());
    int attn_proj_idx =
        graph.add_node("attn_proj", OpType::MUL_MAT_TRANSB, {ref(gated_idx), wo_idx}, nullptr, dev);

    int attn_residual_idx = graph.add_node("attn_residual", OpType::ADD,
                                           {hidden_idx, ref(attn_proj_idx)}, nullptr, dev);

    // ---- FFN (GeGLU: gelu(gate)*up, 精确 erf GELU; 节点化, 逐位一致) ----
    // 复用公共 kit emit_ffn(gelu=true): ffn_norm -> (FFN_UP_FUSED_GELU[Q4_K 融合]
    // | gate+up+GELU_MUL 拆分) -> (FFN_DOWN_FUSED | down+残差)。Q4_K 走融合 up
    // 节点(共享 x 量化), 其它 dtype 走 GELU_MUL 拆分 —— 与改动前逐位一致。
    return emit_ffn(bctx, attn_residual_idx, /*gelu=*/true);
}

int Spark25GraphBuilder::build_output(ComputeGraph& graph, int hidden_idx,
                                      const ModelWeights& weights, const ModelConfig& cfg,
                                      DeviceType dev) {
    // Mirror TransformerEngine::forward_layers tail: optional output_norm
    // (RMS_NORM) followed by the LM-head projection. Only decode (seq_len == 1)
    // reaches the graph path, so the OUTPUT_PROJ node only needs its M == 1
    // fast path.
    int normed_idx = hidden_idx;
    if (weights.output_norm) {
        int out_norm_w_idx = graph.add_input(weights.output_norm);
        float out_eps = cfg.rms_norm_eps;
        int32_t out_eps_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
        std::memcpy(out_eps_params, &out_eps, sizeof(float));
        normed_idx = graph.add_node("output_norm", OpType::RMS_NORM,
                                    {ref(hidden_idx), out_norm_w_idx}, out_eps_params, dev);
    }

    auto output_weight = weights.output_weight;
    if (!output_weight && cfg.tie_embeddings) {
        output_weight = weights.token_embedding;
    }
    if (output_weight) {
        int out_w_idx = graph.add_input(output_weight);
        return graph.add_node("output_proj", OpType::OUTPUT_PROJ, {ref(normed_idx), out_w_idx},
                              nullptr, dev);
    }
    return normed_idx;
}

}  // namespace forge
