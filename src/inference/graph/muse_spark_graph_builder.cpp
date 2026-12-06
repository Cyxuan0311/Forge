#include "forge/inference/graph/muse_spark_graph_builder.h"

#include <cstring>
#include <string>

#include "forge/inference/graph/graph_decode_kit.h"
#include "forge/op_enum.h"
#include "forge/operators.h"

namespace forge {

// 图内节点引用使用负数编码, 与 GraphNode::input_indices 约定一致。
namespace {
inline int ref(int node_idx) { return -(node_idx + 1); }

int32_t* bake_eps(int32_t* p, float eps) {
    std::memcpy(p, &eps, sizeof(float));
    return p;
}
}  // namespace

int MuseSparkGraphBuilder::build_layer(const GraphBuildContext& bctx) {
    ComputeGraph& graph = bctx.graph;
    const auto& cfg = bctx.config;
    const auto& lw = bctx.weights;
    const int hidden_idx = bctx.hidden_idx;
    const DeviceType dev = bctx.device;
    const std::string L = "L" + std::to_string(bctx.layer_idx) + ":";

    const int num_heads = cfg.num_heads;
    const int num_kv_heads = cfg.num_kv_heads;
    const int head_dim = cfg.head_dim;
    const float post_eps = cfg.post_norm_eps > 0.0f ? cfg.post_norm_eps : cfg.rms_norm_eps;

    int32_t rms_eps[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
    bake_eps(rms_eps, cfg.rms_norm_eps);
    int32_t post_eps_p[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
    bake_eps(post_eps_p, post_eps);

    // ---- 1. Pre-attention norm + QKV + attention output gate ----
    int attn_normed = graph.add_node(L + "attn_norm", OpType::RMS_NORM,
                                     {hidden_idx, graph.add_input(lw.attn_norm())}, rms_eps, dev);
    maybe_emit_shared_x_quant(bctx, attn_normed);

    int q_idx = graph.add_node(L + "q_proj", OpType::MUL_MAT_TRANSB,
                               {ref(attn_normed), graph.add_input(lw.wq())}, nullptr, dev);
    int k_idx = graph.add_node(L + "k_proj", OpType::MUL_MAT_TRANSB,
                               {ref(attn_normed), graph.add_input(lw.wk())}, nullptr, dev);
    int v_idx = graph.add_node(L + "v_proj", OpType::MUL_MAT_TRANSB,
                               {ref(attn_normed), graph.add_input(lw.wv())}, nullptr, dev);
    int gate_idx = graph.add_node(L + "attn_gate_proj", OpType::MUL_MAT_TRANSB,
                                  {ref(attn_normed), graph.add_input(lw.attn_gate())}, nullptr,
                                  dev);

    // ---- 2. Per-head QK-norm (weighted, before RoPE) ----
    int32_t qk_q[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
    qk_q[0] = num_heads;
    qk_q[1] = head_dim;
    bake_eps(qk_q + 2, cfg.rms_norm_eps);
    q_idx = graph.add_node(L + "q_norm", OpType::QK_NORM,
                           {ref(q_idx), graph.add_input(lw.attn_q_norm())}, qk_q, dev);

    int32_t qk_k[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
    qk_k[0] = num_kv_heads;
    qk_k[1] = head_dim;
    bake_eps(qk_k + 2, cfg.rms_norm_eps);
    k_idx = graph.add_node(L + "k_norm", OpType::QK_NORM,
                           {ref(k_idx), graph.add_input(lw.attn_k_norm())}, qk_k, dev);

    // ---- 3. RoPE + KV write/read + attention ----
    DecodeKitConfig kcfg;
    kcfg.num_heads = num_heads;
    kcfg.num_kv_heads = num_kv_heads;
    kcfg.head_dim = head_dim;
    kcfg.rope_theta = cfg.rope_theta;
    kcfg.use_neox_rope = cfg.use_neox_rope;
    kcfg.rope_rot_dim = cfg.rope_dim_count > 0 ? cfg.rope_dim_count : 0;

    int q_rope_idx = emit_rope_node(bctx, q_idx, 1, num_heads, kcfg);
    int k_rope_idx = emit_rope_node(bctx, k_idx, 0, num_kv_heads, kcfg);
    KVNodes kv = emit_kv_nodes(bctx, k_rope_idx, v_idx, /*full_view=*/true);
    int attn_out_idx = emit_flash_attn_node(bctx, q_rope_idx, kv, kcfg);

    // ---- 4. Weightless per-head norm of the attention output ----
    int32_t attn_o_norm_p[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
    attn_o_norm_p[0] = num_heads;
    attn_o_norm_p[1] = head_dim;
    bake_eps(attn_o_norm_p + 2, cfg.rms_norm_eps);
    int attn_normed_o = graph.add_node(L + "attn_o_norm", OpType::QK_NORM, {ref(attn_out_idx)},
                                       attn_o_norm_p, dev);

    // ---- 5. Elementwise attention output gate (full hidden vector) ----
    int gated_idx = graph.add_node(L + "attn_gate", OpType::SIGMOID_MUL,
                                   {ref(gate_idx), ref(attn_normed_o)}, nullptr, dev);
    int attn_proj_idx = graph.add_node(L + "attn_proj", OpType::MUL_MAT_TRANSB,
                                       {ref(gated_idx), graph.add_input(lw.wo())}, nullptr, dev);

    // ---- 6. Weightless post-attention norm ----
    int attn_post_idx = graph.add_node(L + "post_attn_norm", OpType::RMS_NORM,
                                       {ref(attn_proj_idx)}, post_eps_p, dev);

    // ---- 7. ffn_inp = hidden*alpha + attn*beta ----
    int ha_idx = graph.add_node(L + "attn_resid_a", OpType::MUL,
                                {hidden_idx, graph.add_input(lw.get("attn_resid_alpha"))}, nullptr,
                                dev);
    int pb_idx = graph.add_node(L + "attn_resid_b", OpType::MUL,
                                {ref(attn_post_idx), graph.add_input(lw.get("attn_resid_beta"))},
                                nullptr, dev);
    int ffn_inp_idx = graph.add_node(L + "attn_residual", OpType::ADD, {ref(ha_idx), ref(pb_idx)},
                                     nullptr, dev);

    // ---- 8. Latent MoE FFN (single expert: router is a no-op) ----
    int ffn_normed = graph.add_node(L + "ffn_norm", OpType::RMS_NORM,
                                    {ref(ffn_inp_idx), graph.add_input(lw.ffn_norm())}, rms_eps,
                                    dev);
    int latent_idx = graph.add_node(L + "latent_down", OpType::MUL_MAT_TRANSB,
                                    {ref(ffn_normed), graph.add_input(lw.get("ffn_latent_down"))},
                                    nullptr, dev);
    int latent_norm_idx = graph.add_node(
        L + "pre_exp_norm", OpType::RMS_NORM,
        {ref(latent_idx), graph.add_input(lw.get("ffn_pre_exp_norm"))}, rms_eps, dev);

    int exp_gate_idx = graph.add_node(L + "ffn_gate", OpType::MUL_MAT_TRANSB,
                                      {ref(latent_norm_idx), graph.add_input(lw.get("ffn_gate_exps"))},
                                      nullptr, dev);
    int exp_up_idx = graph.add_node(L + "ffn_up", OpType::MUL_MAT_TRANSB,
                                    {ref(latent_norm_idx), graph.add_input(lw.get("ffn_up_exps"))},
                                    nullptr, dev);
    int act_idx = graph.add_node(L + "ffn_act", OpType::SILU_MUL, {ref(exp_gate_idx), ref(exp_up_idx)},
                                 nullptr, dev);
    int exp_down_idx = graph.add_node(L + "ffn_down", OpType::MUL_MAT_TRANSB,
                                      {ref(act_idx), graph.add_input(lw.get("ffn_down_exps"))},
                                      nullptr, dev);

    // post_exp_norm: scale then weightless RMSNorm.
    int down_scaled_idx = graph.add_node(
        L + "post_exp_scale", OpType::MUL,
        {ref(exp_down_idx), graph.add_input(lw.get("ffn_post_exp_norm"))}, nullptr, dev);
    int down_norm_idx = graph.add_node(L + "post_exp_norm", OpType::RMS_NORM,
                                       {ref(down_scaled_idx)}, post_eps_p, dev);

    int latent_up_idx = graph.add_node(L + "latent_up", OpType::MUL_MAT_TRANSB,
                                       {ref(down_norm_idx), graph.add_input(lw.get("ffn_latent_up"))},
                                       nullptr, dev);

    // ---- 9. Post-FFN norm: scale then weightless RMSNorm ----
    int ffn_scaled_idx = graph.add_node(L + "post_ffn_scale", OpType::MUL,
                                        {ref(latent_up_idx), graph.add_input(lw.get("post_ffn_norm"))},
                                        nullptr, dev);
    int ffn_normed_out = graph.add_node(L + "post_ffn_norm", OpType::RMS_NORM,
                                        {ref(ffn_scaled_idx)}, post_eps_p, dev);

    // ---- 10. ffn residual = ffn_inp*alpha + out*beta ----
    int fa_idx = graph.add_node(L + "ffn_resid_a", OpType::MUL,
                                {ref(ffn_inp_idx), graph.add_input(lw.get("ffn_resid_alpha"))},
                                nullptr, dev);
    int fb_idx = graph.add_node(L + "ffn_resid_b", OpType::MUL,
                                {ref(ffn_normed_out), graph.add_input(lw.get("ffn_resid_beta"))},
                                nullptr, dev);
    return graph.add_node(L + "ffn_residual", OpType::ADD, {ref(fa_idx), ref(fb_idx)}, nullptr,
                          dev);
}

int MuseSparkGraphBuilder::build_output(ComputeGraph& graph, int hidden_idx,
                                        const ModelWeights& weights, const ModelConfig& cfg,
                                        DeviceType dev) {
    int normed_idx = hidden_idx;
    if (weights.output_norm) {
        int32_t eps_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
        bake_eps(eps_params, cfg.rms_norm_eps);
        normed_idx = graph.add_node("output_norm", OpType::RMS_NORM,
                                    {ref(hidden_idx), graph.add_input(weights.output_norm)},
                                    eps_params, dev);
    }

    auto output_weight = weights.output_weight;
    if (!output_weight && cfg.tie_embeddings)
        output_weight = weights.token_embedding;
    if (output_weight) {
        int out_w_idx = graph.add_input(output_weight);
        return graph.add_node("output_proj", OpType::OUTPUT_PROJ, {ref(normed_idx), out_w_idx},
                              nullptr, dev);
    }
    return normed_idx;
}

}  // namespace forge
