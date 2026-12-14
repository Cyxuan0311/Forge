#include "forge/arch_registry.h"
#include "forge/arch_weight_inits.h"
#include "forge/logger.h"
#include "forge/weight_store.h"

namespace forge {

// ============================================================================
// WeightInitRegistry implementation
// ============================================================================

WeightInitRegistry& WeightInitRegistry::instance() {
    static WeightInitRegistry registry;
    return registry;
}

void WeightInitRegistry::register_init(const std::string& arch, LayerWeightInitFn fn) {
    inits_[arch] = std::move(fn);
}

bool WeightInitRegistry::has(const std::string& arch) const {
    return inits_.find(arch) != inits_.end();
}

void WeightInitRegistry::init_layer(const std::string& arch, LayerWeightInitContext& ctx) const {
    auto it = inits_.find(arch);
    if (it != inits_.end()) {
        it->second(ctx);
    }
}

WeightInitAutoRegister::WeightInitAutoRegister(const std::string& arch, LayerWeightInitFn fn) {
    WeightInitRegistry::instance().register_init(arch, std::move(fn));
}

// ============================================================================
// Architecture-specific weight init functions (named, non-static)
// ============================================================================

static void load_if_present(const WeightStore& store, LayerWeights& lw,
                            const std::string& canonical, const std::string& store_name) {
    auto t = store.get(store_name);
    if (t)
        lw.set(canonical, t);
}

void init_gqa_layer_weights(LayerWeightInitContext& ctx) {
    const auto& store = ctx.store;
    auto& lw = ctx.lw;
    std::string base = "layers." + std::to_string(ctx.layer_idx);

    load_if_present(store, lw, "attn_norm", base + ".attn_norm");
    load_if_present(store, lw, "ffn_norm", base + ".ffn_norm");
    load_if_present(store, lw, "w1", base + ".gate_proj");
    load_if_present(store, lw, "w2", base + ".down_proj");
    load_if_present(store, lw, "w3", base + ".up_proj");
    load_if_present(store, lw, "wq", base + ".wq");
    load_if_present(store, lw, "wk", base + ".wk");
    load_if_present(store, lw, "wv", base + ".wv");
    load_if_present(store, lw, "wo", base + ".wo");
    load_if_present(store, lw, "bq", base + ".bq");
    load_if_present(store, lw, "bk", base + ".bk");
    load_if_present(store, lw, "bv", base + ".bv");
    load_if_present(store, lw, "attn_q_norm", base + ".attn_q_norm");
    load_if_present(store, lw, "attn_k_norm", base + ".attn_k_norm");

    // DFlash2 block-causal dynamic conv (only dflash arch carries these keys;
    // load_if_present is a no-op for every other GQA arch).
    load_if_present(store, lw, "dflash_attn_conv_base", base + ".dflash_attn_conv_base");
    load_if_present(store, lw, "dflash_attn_conv_proj", base + ".dflash_attn_conv_proj");
    load_if_present(store, lw, "dflash_ffn_conv_base", base + ".dflash_ffn_conv_base");
    load_if_present(store, lw, "dflash_ffn_conv_proj", base + ".dflash_ffn_conv_proj");
}

// Muse-Glimmer: llama-shaped GQA slots plus per-head QK norms (loaded by
// init_gqa_layer_weights), sandwich post norms and the elementwise attention
// output gate.
void init_muse_glimmer_layer_weights(LayerWeightInitContext& ctx) {
    init_gqa_layer_weights(ctx);
    const auto& store = ctx.store;
    auto& lw = ctx.lw;
    std::string base = "layers." + std::to_string(ctx.layer_idx);
    load_if_present(store, lw, "post_attention_norm", base + ".post_attention_norm");
    load_if_present(store, lw, "post_ffn_norm", base + ".post_ffn_norm");
    load_if_present(store, lw, "attn_gate", base + ".attn_gate");
}

// GLM-4.6V: llama-shaped GQA slots plus the two sandwich post norms
// (post_attention_norm / post_ffw_norm). The fused ffn_up tensor is split into
// gate_proj/up_proj by model.cpp, so the GQA loader stays untouched.
void init_glm4_layer_weights(LayerWeightInitContext& ctx) {
    init_gqa_layer_weights(ctx);
    const auto& store = ctx.store;
    auto& lw = ctx.lw;
    std::string base = "layers." + std::to_string(ctx.layer_idx);
    load_if_present(store, lw, "post_attention_norm", base + ".post_attention_norm");
    load_if_present(store, lw, "post_ffn_norm", base + ".post_ffn_norm");
}

void init_mla_layer_weights(LayerWeightInitContext& ctx) {
    const auto& store = ctx.store;
    auto& lw = ctx.lw;
    std::string base = "layers." + std::to_string(ctx.layer_idx);

    load_if_present(store, lw, "attn_norm", base + ".attn_norm");
    load_if_present(store, lw, "ffn_norm", base + ".ffn_norm");
    load_if_present(store, lw, "w1", base + ".gate_proj");
    load_if_present(store, lw, "w2", base + ".down_proj");
    load_if_present(store, lw, "w3", base + ".up_proj");
    load_if_present(store, lw, "wq_a", base + ".wq_a");
    load_if_present(store, lw, "wq_b", base + ".wq_b");
    load_if_present(store, lw, "kv_a_proj", base + ".kv_a_proj");
    load_if_present(store, lw, "kv_b_proj", base + ".kv_b_proj");
    load_if_present(store, lw, "wo", base + ".wo");
}

// GigaChat3 / deepseek2: absorbed MLA with full Q projection + sigmoid MoE,
// no mHC streams. Only load the slots this arch actually has.
void init_deepseek2_layer_weights(LayerWeightInitContext& ctx) {
    const auto& store = ctx.store;
    auto& lw = ctx.lw;
    std::string base = "layers." + std::to_string(ctx.layer_idx);

    load_if_present(store, lw, "attn_norm", base + ".attn_norm");
    load_if_present(store, lw, "ffn_norm", base + ".ffn_norm");
    // full Q projection (no q_a/q_b low-rank split)
    load_if_present(store, lw, "wq", base + ".wq");
    load_if_present(store, lw, "kv_a_proj", base + ".kv_a_proj");
    load_if_present(store, lw, "kv_a_norm", base + ".kv_a_norm");
    load_if_present(store, lw, "attn_k_b", base + ".attn_k_b");
    load_if_present(store, lw, "attn_v_b", base + ".attn_v_b");
    load_if_present(store, lw, "wo", base + ".wo");

    if (ctx.layer_idx >= (int)ctx.config.leading_dense_block_count) {
        load_if_present(store, lw, "ffn_gate_inp", base + ".ffn_gate_inp");
        load_if_present(store, lw, "ffn_exp_probs_b", base + ".ffn_exp_probs_b");
        load_if_present(store, lw, "ffn_gate_exps", base + ".ffn_gate_exps");
        load_if_present(store, lw, "ffn_up_exps", base + ".ffn_up_exps");
        load_if_present(store, lw, "ffn_down_exps", base + ".ffn_down_exps");
        load_if_present(store, lw, "ffn_gate_shexp", base + ".ffn_gate_shexp");
        load_if_present(store, lw, "ffn_up_shexp", base + ".ffn_up_shexp");
        load_if_present(store, lw, "ffn_down_shexp", base + ".ffn_down_shexp");
    } else {
        load_if_present(store, lw, "w1", base + ".gate_proj");
        load_if_present(store, lw, "w2", base + ".down_proj");
        load_if_present(store, lw, "w3", base + ".up_proj");
    }
}

// qwen4exp: qwen35-style hybrid attention slots plus the 4-stream low-rank mHC
// mixers, MoE FFN, the sparse-attention indexer and the PLE n-gram tensors.
void init_qwen4exp_layer_weights(LayerWeightInitContext& ctx) {
    const auto& store = ctx.store;
    auto& lw = ctx.lw;
    std::string base = "layers." + std::to_string(ctx.layer_idx);

    // Full attention (gated Q, per-head QK norm; RoPE handled by Qwen35).
    load_if_present(store, lw, "attn_q", base + ".attn_q");
    load_if_present(store, lw, "attn_k", base + ".attn_k");
    load_if_present(store, lw, "attn_v", base + ".attn_v");
    load_if_present(store, lw, "attn_output", base + ".attn_output");
    load_if_present(store, lw, "attn_q_norm", base + ".attn_q_norm");
    load_if_present(store, lw, "attn_k_norm", base + ".attn_k_norm");

    // GDN recurrent branch (fused qkv+gate / beta+alpha were split by model.cpp).
    load_if_present(store, lw, "attn_qkv", base + ".attn_qkv");
    load_if_present(store, lw, "attn_gate", base + ".attn_gate");
    load_if_present(store, lw, "ssm_conv1d", base + ".ssm_conv1d");
    load_if_present(store, lw, "ssm_dt", base + ".ssm_dt");
    load_if_present(store, lw, "ssm_a", base + ".ssm_a");
    load_if_present(store, lw, "ssm_alpha", base + ".ssm_alpha");
    load_if_present(store, lw, "ssm_beta", base + ".ssm_beta");
    load_if_present(store, lw, "ssm_norm", base + ".ssm_norm");
    load_if_present(store, lw, "ssm_out", base + ".ssm_out");

    // Low-rank hyper-connections (4 residual streams).
    load_if_present(store, lw, "hc_attn_norm", base + ".hc_attn_norm");
    load_if_present(store, lw, "hc_attn_up", base + ".hc_attn_up");
    load_if_present(store, lw, "hc_attn_down_inject", base + ".hc_attn_down_inject");
    load_if_present(store, lw, "hc_ffn_norm", base + ".hc_ffn_norm");
    load_if_present(store, lw, "hc_ffn_up", base + ".hc_ffn_up");
    load_if_present(store, lw, "hc_ffn_down_inject", base + ".hc_ffn_down_inject");

    // MoE FFN (softmax router + one SiLU shared expert).
    load_if_present(store, lw, "ffn_gate_inp", base + ".ffn_gate_inp");
    load_if_present(store, lw, "ffn_gate_inp_shexp", base + ".ffn_gate_inp_shexp");
    load_if_present(store, lw, "ffn_gate_exps", base + ".ffn_gate_exps");
    load_if_present(store, lw, "ffn_up_exps", base + ".ffn_up_exps");
    load_if_present(store, lw, "ffn_down_exps", base + ".ffn_down_exps");
    load_if_present(store, lw, "ffn_gate_shexp", base + ".ffn_gate_shexp");
    load_if_present(store, lw, "ffn_up_shexp", base + ".ffn_up_shexp");
    load_if_present(store, lw, "ffn_down_shexp", base + ".ffn_down_shexp");

    // Sparse-attention indexer.
    load_if_present(store, lw, "indexer_q_proj", base + ".indexer_q_proj");
    load_if_present(store, lw, "indexer_k_proj", base + ".indexer_k_proj");
    load_if_present(store, lw, "indexer_q_norm", base + ".indexer_q_norm");
    load_if_present(store, lw, "indexer_k_norm", base + ".indexer_k_norm");

    // Per-layer n-gram embeddings (PLE), present only on the configured layer(s).
    load_if_present(store, lw, "ple_conv1d", base + ".ple_conv1d");
    load_if_present(store, lw, "ple_key", base + ".ple_key");
    load_if_present(store, lw, "ple_value", base + ".ple_value");
    load_if_present(store, lw, "ple_norm_conv", base + ".ple_norm_conv");
    load_if_present(store, lw, "ple_norm_key", base + ".ple_norm_key");
    load_if_present(store, lw, "ple_norm_query", base + ".ple_norm_query");
}

void init_qwen35_layer_weights(LayerWeightInitContext& ctx) {
    const auto& store = ctx.store;
    auto& lw = ctx.lw;
    std::string base = "layers." + std::to_string(ctx.layer_idx);

    load_if_present(store, lw, "attn_norm", base + ".attn_norm");
    load_if_present(store, lw, "ffn_norm", base + ".ffn_norm");
    load_if_present(store, lw, "w1", base + ".gate_proj");
    load_if_present(store, lw, "w2", base + ".down_proj");
    load_if_present(store, lw, "w3", base + ".up_proj");

    load_if_present(store, lw, "attn_q", base + ".attn_q");
    load_if_present(store, lw, "attn_k", base + ".attn_k");
    load_if_present(store, lw, "attn_v", base + ".attn_v");
    load_if_present(store, lw, "attn_output", base + ".attn_output");
    load_if_present(store, lw, "attn_q_norm", base + ".attn_q_norm");
    load_if_present(store, lw, "attn_k_norm", base + ".attn_k_norm");
    load_if_present(store, lw, "post_attention_norm", base + ".post_attention_norm");

    load_if_present(store, lw, "attn_qkv", base + ".attn_qkv");
    load_if_present(store, lw, "attn_gate", base + ".attn_gate");
    load_if_present(store, lw, "ssm_conv1d", base + ".ssm_conv1d");
    load_if_present(store, lw, "ssm_dt", base + ".ssm_dt");
    load_if_present(store, lw, "ssm_a", base + ".ssm_a");
    load_if_present(store, lw, "ssm_alpha", base + ".ssm_alpha");
    load_if_present(store, lw, "ssm_beta", base + ".ssm_beta");
    load_if_present(store, lw, "ssm_norm", base + ".ssm_norm");
    load_if_present(store, lw, "ssm_out", base + ".ssm_out");
    // SenseNova-Loop mHC routing weights (no-op for plain qwen35).
    load_if_present(store, lw, "hc_attn_w", base + ".hc_attn_w");
    load_if_present(store, lw, "hc_attn_b", base + ".hc_attn_b");
    load_if_present(store, lw, "hc_ffn_w", base + ".hc_ffn_w");
    load_if_present(store, lw, "hc_ffn_b", base + ".hc_ffn_b");
}

// LFM2 / LFM2.5: hybrid shortconv + GQA attention. Attention layers use the
// qwen35-style canonical attn_* names (no wq/wk/wv); shortconv layers carry
// conv/in_proj/out_proj. FFN slots (w1/w2/w3) are shared by both block kinds.
void init_lfm2_layer_weights(LayerWeightInitContext& ctx) {
    const auto& store = ctx.store;
    auto& lw = ctx.lw;
    std::string base = "layers." + std::to_string(ctx.layer_idx);

    load_if_present(store, lw, "attn_norm", base + ".attn_norm");
    load_if_present(store, lw, "ffn_norm", base + ".ffn_norm");
    load_if_present(store, lw, "w1", base + ".gate_proj");
    load_if_present(store, lw, "w2", base + ".down_proj");
    load_if_present(store, lw, "w3", base + ".up_proj");

    load_if_present(store, lw, "attn_q", base + ".attn_q");
    load_if_present(store, lw, "attn_k", base + ".attn_k");
    load_if_present(store, lw, "attn_v", base + ".attn_v");
    load_if_present(store, lw, "attn_output", base + ".attn_output");
    load_if_present(store, lw, "attn_q_norm", base + ".attn_q_norm");
    load_if_present(store, lw, "attn_k_norm", base + ".attn_k_norm");

    load_if_present(store, lw, "shortconv_conv", base + ".shortconv_conv");
    load_if_present(store, lw, "shortconv_in_proj", base + ".shortconv_in_proj");
    load_if_present(store, lw, "shortconv_out_proj", base + ".shortconv_out_proj");

    // LFM3 extras, load_if_present no-ops for LFM2/LFM2.5 GGUFs (tensors
    // absent): sandwich post norms + per-head sigmoid attention output gate.
    load_if_present(store, lw, "attn_gate", base + ".attn_gate");
    load_if_present(store, lw, "post_attention_norm", base + ".post_attention_norm");
    load_if_present(store, lw, "post_ffn_norm", base + ".post_ffn_norm");
}

// Spark-X2.5: standard GQA slots (fused attn_qkv already split into wq/wk/wv by
// the model loader) plus the per-head sigmoid attention output gate.
void init_spark25_layer_weights(LayerWeightInitContext& ctx) {
    init_gqa_layer_weights(ctx);
    const auto& store = ctx.store;
    auto& lw = ctx.lw;
    std::string base = "layers." + std::to_string(ctx.layer_idx);
    load_if_present(store, lw, "attn_gate", base + ".attn_gate");
}

void init_falcon_layer_weights(LayerWeightInitContext& ctx) {
    const auto& store = ctx.store;
    auto& lw = ctx.lw;
    std::string base = "layers." + std::to_string(ctx.layer_idx);

    load_if_present(store, lw, "attn_norm", base + ".attn_norm");
    load_if_present(store, lw, "ffn_norm", base + ".ffn_norm");
    load_if_present(store, lw, "ffn_norm_bias", base + ".ffn_norm_bias");
    load_if_present(store, lw, "wq", base + ".wq");
    load_if_present(store, lw, "wk", base + ".wk");
    load_if_present(store, lw, "wv", base + ".wv");
    load_if_present(store, lw, "wo", base + ".wo");
    // Falcon FFN: up + down only (no gate/w1)
    load_if_present(store, lw, "w3", base + ".up_proj");
    load_if_present(store, lw, "w2", base + ".down_proj");
    // Optional attn_norm_2 (Falcon-40B)
    load_if_present(store, lw, "attn_norm_2", base + ".attn_norm_2");
    load_if_present(store, lw, "attn_norm_2_bias", base + ".attn_norm_2_bias");
}

void init_gemma4_layer_weights(LayerWeightInitContext& ctx) {
    const auto& store = ctx.store;
    auto& lw = ctx.lw;
    std::string base = "layers." + std::to_string(ctx.layer_idx);

    // Attention weights
    load_if_present(store, lw, "attn_norm", base + ".attn_norm");
    load_if_present(store, lw, "wq", base + ".wq");
    load_if_present(store, lw, "wk", base + ".wk");
    load_if_present(store, lw, "wv", base + ".wv");
    load_if_present(store, lw, "wo", base + ".wo");
    load_if_present(store, lw, "attn_q_norm", base + ".attn_q_norm");
    load_if_present(store, lw, "attn_k_norm", base + ".attn_k_norm");
    load_if_present(store, lw, "attn_post_norm", base + ".attn_post_norm");

    // FFN weights (shared expert / dense FFN)
    load_if_present(store, lw, "ffn_norm", base + ".ffn_norm");
    load_if_present(store, lw, "w1", base + ".gate_proj");
    load_if_present(store, lw, "w2", base + ".down_proj");
    load_if_present(store, lw, "w3", base + ".up_proj");
    load_if_present(store, lw, "post_ffn_norm", base + ".ffn_post_norm");

    // MoE weights (optional - only for MoE layers)
    load_if_present(store, lw, "ffn_gate_inp", base + ".ffn_gate_inp");
    load_if_present(store, lw, "ffn_gate_inp_s", base + ".ffn_gate_inp_s");
    load_if_present(store, lw, "ffn_gate_exps", base + ".ffn_gate_exps");
    load_if_present(store, lw, "ffn_up_exps", base + ".ffn_up_exps");
    load_if_present(store, lw, "ffn_down_exps", base + ".ffn_down_exps");
    load_if_present(store, lw, "ffn_gate_up_exps", base + ".ffn_gate_up_exps");
    load_if_present(store, lw, "ffn_pre_norm_2", base + ".ffn_pre_norm_2");
    load_if_present(store, lw, "ffn_post_norm_1", base + ".ffn_post_norm_1");
    load_if_present(store, lw, "ffn_post_norm_2", base + ".ffn_post_norm_2");

    // Per-layer embeddings (optional)
    load_if_present(store, lw, "per_layer_inp_gate", base + ".per_layer_inp_gate");
    load_if_present(store, lw, "per_layer_proj", base + ".per_layer_proj");
    load_if_present(store, lw, "per_layer_post_norm", base + ".per_layer_post_norm");

    // Layer output scale (optional)
    load_if_present(store, lw, "layer_out_scale", base + ".layer_out_scale");

    // Proportional RoPE frequency factors (full-attention layers only, optional)
    load_if_present(store, lw, "rope_freqs", base + ".rope_freqs");
}

void init_phimoe_layer_weights(LayerWeightInitContext& ctx) {
    const auto& store = ctx.store;
    auto& lw = ctx.lw;
    std::string base = "layers." + std::to_string(ctx.layer_idx);

    // Attention weights (GQA + NeoX RoPE, weights already half-split permuted in model.cpp)
    load_if_present(store, lw, "attn_norm", base + ".attn_norm");
    load_if_present(store, lw, "attn_norm_bias", base + ".attn_norm_bias");
    load_if_present(store, lw, "wq", base + ".wq");
    load_if_present(store, lw, "wk", base + ".wk");
    load_if_present(store, lw, "wv", base + ".wv");
    load_if_present(store, lw, "wo", base + ".wo");
    load_if_present(store, lw, "bo", base + ".bo");
    load_if_present(store, lw, "bq", base + ".bq");
    load_if_present(store, lw, "bk", base + ".bk");
    load_if_present(store, lw, "bv", base + ".bv");

    // FFN norm + MoE weights
    load_if_present(store, lw, "ffn_norm", base + ".ffn_norm");
    load_if_present(store, lw, "ffn_norm_bias", base + ".ffn_norm_bias");
    load_if_present(store, lw, "ffn_gate_inp", base + ".ffn_gate_inp");
    load_if_present(store, lw, "ffn_gate_exps", base + ".ffn_gate_exps");
    load_if_present(store, lw, "ffn_up_exps", base + ".ffn_up_exps");
    load_if_present(store, lw, "ffn_down_exps", base + ".ffn_down_exps");
}

// Flint: plain GQA (gemma4-style canonical names) + per-head QK-norm +
// per-head attention sinks + lead-dense / sigmoid-MoE + shared expert.
void init_flint_layer_weights(LayerWeightInitContext& ctx) {
    const auto& store = ctx.store;
    auto& lw = ctx.lw;
    std::string base = "layers." + std::to_string(ctx.layer_idx);

    // Attention weights
    load_if_present(store, lw, "attn_norm", base + ".attn_norm");
    load_if_present(store, lw, "wq", base + ".wq");
    load_if_present(store, lw, "wk", base + ".wk");
    load_if_present(store, lw, "wv", base + ".wv");
    load_if_present(store, lw, "wo", base + ".wo");
    load_if_present(store, lw, "attn_q_norm", base + ".attn_q_norm");
    load_if_present(store, lw, "attn_k_norm", base + ".attn_k_norm");
    load_if_present(store, lw, "attn_sinks", base + ".attn_sinks");

    // FFN norm + dense FFN (leading_dense_block_count layers; common
    // gate_proj/down_proj/up_proj store keys, see the bailingmoe3 dense note)
    load_if_present(store, lw, "ffn_norm", base + ".ffn_norm");
    load_if_present(store, lw, "w1", base + ".gate_proj");
    load_if_present(store, lw, "w2", base + ".down_proj");
    load_if_present(store, lw, "w3", base + ".up_proj");

    // MoE weights (layers >= leading_dense_block_count) + shared expert
    load_if_present(store, lw, "ffn_gate_inp", base + ".ffn_gate_inp");
    load_if_present(store, lw, "ffn_gate_exps", base + ".ffn_gate_exps");
    load_if_present(store, lw, "ffn_up_exps", base + ".ffn_up_exps");
    load_if_present(store, lw, "ffn_down_exps", base + ".ffn_down_exps");
    load_if_present(store, lw, "ffn_gate_shexp", base + ".ffn_gate_shexp");
    load_if_present(store, lw, "ffn_up_shexp", base + ".ffn_up_shexp");
    load_if_present(store, lw, "ffn_down_shexp", base + ".ffn_down_shexp");
}

// MiniCPM5-MoE: plain GQA + attn_gate + lead-dense / sigmoid MoE with routing
// bias and one shared expert.
void init_minicpm5_moe_layer_weights(LayerWeightInitContext& ctx) {
    const auto& store = ctx.store;
    auto& lw = ctx.lw;
    std::string base = "layers." + std::to_string(ctx.layer_idx);

    load_if_present(store, lw, "attn_norm", base + ".attn_norm");
    load_if_present(store, lw, "wq", base + ".wq");
    load_if_present(store, lw, "wk", base + ".wk");
    load_if_present(store, lw, "wv", base + ".wv");
    load_if_present(store, lw, "wo", base + ".wo");
    load_if_present(store, lw, "attn_gate", base + ".attn_gate");

    load_if_present(store, lw, "ffn_norm", base + ".ffn_norm");
    load_if_present(store, lw, "w1", base + ".gate_proj");
    load_if_present(store, lw, "w2", base + ".down_proj");
    load_if_present(store, lw, "w3", base + ".up_proj");

    load_if_present(store, lw, "ffn_gate_inp", base + ".ffn_gate_inp");
    load_if_present(store, lw, "ffn_exp_probs_b", base + ".ffn_exp_probs_b");
    load_if_present(store, lw, "ffn_gate_exps", base + ".ffn_gate_exps");
    load_if_present(store, lw, "ffn_up_exps", base + ".ffn_up_exps");
    load_if_present(store, lw, "ffn_down_exps", base + ".ffn_down_exps");
    load_if_present(store, lw, "ffn_gate_shexp", base + ".ffn_gate_shexp");
    load_if_present(store, lw, "ffn_up_shexp", base + ".ffn_up_shexp");
    load_if_present(store, lw, "ffn_down_shexp", base + ".ffn_down_shexp");
}

// Bienenelfe-1: flint-shaped GQA/MoE slots plus the two sandwich post norms
// (post_attention_norm / post_ffw_norm) and the routing bias (exp_probs_b).
void init_bienenelfe1_layer_weights(LayerWeightInitContext& ctx) {
    const auto& store = ctx.store;
    auto& lw = ctx.lw;
    std::string base = "layers." + std::to_string(ctx.layer_idx);

    load_if_present(store, lw, "attn_norm", base + ".attn_norm");
    load_if_present(store, lw, "wq", base + ".wq");
    load_if_present(store, lw, "wk", base + ".wk");
    load_if_present(store, lw, "wv", base + ".wv");
    load_if_present(store, lw, "wo", base + ".wo");
    load_if_present(store, lw, "attn_q_norm", base + ".attn_q_norm");
    load_if_present(store, lw, "attn_k_norm", base + ".attn_k_norm");
    load_if_present(store, lw, "post_attention_norm", base + ".post_attention_norm");

    // FFN norm + optional leading dense FFN (Bienenelfe-1.1 dense prefix).
    load_if_present(store, lw, "ffn_norm", base + ".ffn_norm");
    load_if_present(store, lw, "w1", base + ".gate_proj");
    load_if_present(store, lw, "w2", base + ".down_proj");
    load_if_present(store, lw, "w3", base + ".up_proj");
    load_if_present(store, lw, "post_ffn_norm", base + ".post_ffn_norm");

    // MoE: sigmoid routing with logit bias + one shared expert.
    load_if_present(store, lw, "ffn_gate_inp", base + ".ffn_gate_inp");
    load_if_present(store, lw, "ffn_exp_probs_b", base + ".ffn_exp_probs_b");
    load_if_present(store, lw, "ffn_gate_exps", base + ".ffn_gate_exps");
    load_if_present(store, lw, "ffn_up_exps", base + ".ffn_up_exps");
    load_if_present(store, lw, "ffn_down_exps", base + ".ffn_down_exps");
    load_if_present(store, lw, "ffn_gate_shexp", base + ".ffn_gate_shexp");
    load_if_present(store, lw, "ffn_up_shexp", base + ".ffn_up_shexp");
    load_if_present(store, lw, "ffn_down_shexp", base + ".ffn_down_shexp");
}

void init_bailingmoe3_layer_weights(LayerWeightInitContext& ctx) {
    const auto& store = ctx.store;
    auto& lw = ctx.lw;
    std::string base = "layers." + std::to_string(ctx.layer_idx);

    load_if_present(store, lw, "attn_norm", base + ".attn_norm");
    load_if_present(store, lw, "ffn_norm", base + ".ffn_norm");

    // Per-layer branch: head_count_kv[i]==0 => GDN recurrent, >0 => absorbed MLA.
    bool is_recurrent = (ctx.layer_idx < (int)ctx.config.head_count_kv.size()) &&
                        ctx.config.head_count_kv[ctx.layer_idx] == 0;
    if (is_recurrent) {
        load_if_present(store, lw, "ssm_conv1d_q", base + ".ssm_conv1d_q");
        load_if_present(store, lw, "ssm_conv1d_k", base + ".ssm_conv1d_k");
        load_if_present(store, lw, "ssm_conv1d_v", base + ".ssm_conv1d_v");
        load_if_present(store, lw, "attn_q", base + ".attn_q");
        load_if_present(store, lw, "attn_k", base + ".attn_k");
        load_if_present(store, lw, "attn_v", base + ".attn_v");
        load_if_present(store, lw, "ssm_f_a", base + ".ssm_f_a");
        load_if_present(store, lw, "ssm_beta", base + ".ssm_beta");
        load_if_present(store, lw, "ssm_a", base + ".ssm_a");
        load_if_present(store, lw, "ssm_dt", base + ".ssm_dt");
        load_if_present(store, lw, "ssm_g_a", base + ".ssm_g_a");
        load_if_present(store, lw, "ssm_norm", base + ".ssm_norm");
        load_if_present(store, lw, "wo", base + ".wo");
    } else {
        load_if_present(store, lw, "wq_a", base + ".wq_a");
        load_if_present(store, lw, "attn_q_a_norm", base + ".attn_q_a_norm");
        load_if_present(store, lw, "wq_b", base + ".wq_b");
        load_if_present(store, lw, "kv_a_proj", base + ".kv_a_proj");
        load_if_present(store, lw, "kv_a_norm", base + ".kv_a_norm");
        load_if_present(store, lw, "attn_k_b", base + ".attn_k_b");
        load_if_present(store, lw, "attn_v_b", base + ".attn_v_b");
        load_if_present(store, lw, "attn_gate", base + ".attn_gate");
        load_if_present(store, lw, "wo", base + ".wo");
    }

    // FFN: leading dense blocks vs MoE (sigmoid routing + shared expert)
    if (ctx.layer_idx >= ctx.config.leading_dense_block_count) {
        load_if_present(store, lw, "ffn_gate_inp", base + ".ffn_gate_inp");
        load_if_present(store, lw, "ffn_exp_probs_b", base + ".ffn_exp_probs_b");
        load_if_present(store, lw, "ffn_gate_exps", base + ".ffn_gate_exps");
        load_if_present(store, lw, "ffn_up_exps", base + ".ffn_up_exps");
        load_if_present(store, lw, "ffn_down_exps", base + ".ffn_down_exps");
        load_if_present(store, lw, "ffn_gate_shexp", base + ".ffn_gate_shexp");
        load_if_present(store, lw, "ffn_up_shexp", base + ".ffn_up_shexp");
        load_if_present(store, lw, "ffn_down_shexp", base + ".ffn_down_shexp");
    } else {
        // Dense FFN. The GGUF loader canonicalizes blk.N.ffn_{gate,down,up}.weight
        // into the common {gate_proj,down_proj,up_proj} store keys (model.cpp), NOT
        // "ffn_gate" — mapping against the raw GGUF names left w1/w2/w3 null and
        // silently zeroed the dense layer's FFN contribution.
        load_if_present(store, lw, "w1", base + ".gate_proj");
        load_if_present(store, lw, "w2", base + ".down_proj");
        load_if_present(store, lw, "w3", base + ".up_proj");
    }
}

// Xing4.0: absorbed MLA (no attn_gate) + mHC hyper-connection tensors +
// leading dense FFN / sigmoid-routed MoE with shared expert.
void init_xing4_0_layer_weights(LayerWeightInitContext& ctx) {
    const auto& store = ctx.store;
    auto& lw = ctx.lw;
    std::string base = "layers." + std::to_string(ctx.layer_idx);

    load_if_present(store, lw, "attn_norm", base + ".attn_norm");
    load_if_present(store, lw, "ffn_norm", base + ".ffn_norm");

    // Absorbed MLA low-rank branch (deepseek2 conventions, no output gate).
    load_if_present(store, lw, "wq_a", base + ".wq_a");
    load_if_present(store, lw, "attn_q_a_norm", base + ".attn_q_a_norm");
    load_if_present(store, lw, "wq_b", base + ".wq_b");
    load_if_present(store, lw, "kv_a_proj", base + ".kv_a_proj");
    load_if_present(store, lw, "kv_a_norm", base + ".kv_a_norm");
    load_if_present(store, lw, "attn_k_b", base + ".attn_k_b");
    load_if_present(store, lw, "attn_v_b", base + ".attn_v_b");
    load_if_present(store, lw, "wo", base + ".wo");

    // mHC per-layer mixers.
    load_if_present(store, lw, "hc_attn_fn", base + ".hc_attn_fn");
    load_if_present(store, lw, "hc_attn_base", base + ".hc_attn_base");
    load_if_present(store, lw, "hc_attn_scale", base + ".hc_attn_scale");
    load_if_present(store, lw, "hc_ffn_fn", base + ".hc_ffn_fn");
    load_if_present(store, lw, "hc_ffn_base", base + ".hc_ffn_base");
    load_if_present(store, lw, "hc_ffn_scale", base + ".hc_ffn_scale");

    // FFN: leading dense blocks vs MoE (same store keys as bailingmoe3: the
    // GGUF loader canonicalizes blk.N.ffn_{gate,down,up} into gate/down/up_proj).
    if (ctx.layer_idx >= ctx.config.leading_dense_block_count) {
        load_if_present(store, lw, "ffn_gate_inp", base + ".ffn_gate_inp");
        load_if_present(store, lw, "ffn_exp_probs_b", base + ".ffn_exp_probs_b");
        load_if_present(store, lw, "ffn_gate_exps", base + ".ffn_gate_exps");
        load_if_present(store, lw, "ffn_up_exps", base + ".ffn_up_exps");
        load_if_present(store, lw, "ffn_down_exps", base + ".ffn_down_exps");
        load_if_present(store, lw, "ffn_gate_shexp", base + ".ffn_gate_shexp");
        load_if_present(store, lw, "ffn_up_shexp", base + ".ffn_up_shexp");
        load_if_present(store, lw, "ffn_down_shexp", base + ".ffn_down_shexp");
    } else {
        load_if_present(store, lw, "w1", base + ".gate_proj");
        load_if_present(store, lw, "w2", base + ".down_proj");
        load_if_present(store, lw, "w3", base + ".up_proj");
    }
}

// Olala 7A1B: every block has geodesic scalars + latent MoE; the mixer is
// Mamba3-MIMO ('M', recurrent) or Diff-TPA-V2 ('V', attention) per layer_types.
void init_inkling2_layer_weights(LayerWeightInitContext& ctx) {
    const auto& store = ctx.store;
    auto& lw = ctx.lw;
    std::string base = "layers." + std::to_string(ctx.layer_idx);
    const auto& cfg = ctx.config;
    const bool is_swa =
        (ctx.layer_idx < (int)cfg.swa_layers.size()) && cfg.swa_layers[ctx.layer_idx] == 1;

    lw.layer_type = is_swa ? LayerType::LinearAttention : LayerType::FullAttention;

    // Norms
    if (is_swa)
        load_if_present(store, lw, "attn_norm", base + ".attn_norm");
    else {
        load_if_present(store, lw, "attn_q_norm", base + ".attn_q_norm");
        load_if_present(store, lw, "attn_k_norm", base + ".attn_k_norm");
        load_if_present(store, lw, "attn_v_norm", base + ".attn_v_norm");
    }
    load_if_present(store, lw, "ffn_norm", base + ".ffn_norm");

    // Attention
    load_if_present(store, lw, "wq", base + ".wq");
    load_if_present(store, lw, "wk", base + ".wk");
    load_if_present(store, lw, "wv", base + ".wv");
    load_if_present(store, lw, "wo", base + ".wo");
    load_if_present(store, lw, "attn_gate", base + ".attn_gate");
    load_if_present(store, lw, "attn_q_clip", base + ".attn_q_clip");
    load_if_present(store, lw, "attn_rel", base + ".attn_rel");
    load_if_present(store, lw, "attn_rel_bias", base + ".attn_rel_bias");
    load_if_present(store, lw, "attn_rel_clip", base + ".attn_rel_clip");
    load_if_present(store, lw, "attn_sink_proj", base + ".attn_sink_proj");
    load_if_present(store, lw, "attn_k_conv", base + ".attn_k_conv");
    load_if_present(store, lw, "attn_v_conv", base + ".attn_v_conv");
    load_if_present(store, lw, "attn_post_conv", base + ".attn_post_conv");
    load_if_present(store, lw, "attn_k_conv_proj", base + ".attn_k_conv_proj");
    load_if_present(store, lw, "attn_v_conv_proj", base + ".attn_v_conv_proj");
    load_if_present(store, lw, "attn_res_query", base + ".attn_res_query");
    load_if_present(store, lw, "ffn_res_query", base + ".ffn_res_query");
    load_if_present(store, lw, "ffn_post_conv", base + ".ffn_post_conv");

    // MoE
    load_if_present(store, lw, "ffn_gate_inp", base + ".ffn_gate_inp");
    load_if_present(store, lw, "ffn_exp_probs_b", base + ".ffn_exp_probs_b");
    load_if_present(store, lw, "ffn_gate_up_exps", base + ".ffn_gate_up_exps");
    load_if_present(store, lw, "ffn_gate_up_exps_s", base + ".ffn_gate_up_exps_s");
    load_if_present(store, lw, "ffn_down_exps", base + ".ffn_down_exps");
    load_if_present(store, lw, "ffn_down_exps_s", base + ".ffn_down_exps_s");

    // Loop controllers
    static const char* mods[4] = {"attn", "k", "v", "mlp"};
    for (int m = 0; m < 4; ++m) {
        std::string p = std::string(".loop_") + mods[m] + "_";
        load_if_present(store, lw, std::string("loop_") + mods[m] + "_down", base + p + "down");
        load_if_present(store, lw, std::string("loop_") + mods[m] + "_gain", base + p + "gain");
        load_if_present(store, lw, std::string("loop_") + mods[m] + "_forget", base + p + "forget");
    }
}

void init_olala_layer_weights(LayerWeightInitContext& ctx) {
    const auto& store = ctx.store;
    auto& lw = ctx.lw;
    std::string base = "layers." + std::to_string(ctx.layer_idx);

    const bool is_m = (ctx.layer_idx < (int)ctx.config.layer_types.size()) &&
                      ctx.config.layer_types[ctx.layer_idx] == 'M';
    lw.layer_type = is_m ? LayerType::LinearAttention : LayerType::FullAttention;

    // Geodesic residual scalars + shared mixer output projection.
    load_if_present(store, lw, "geo_mixer_scale", base + ".geo_mixer_scale");
    load_if_present(store, lw, "geo_mixer_bias", base + ".geo_mixer_bias");
    load_if_present(store, lw, "geo_mlp_scale", base + ".geo_mlp_scale");
    load_if_present(store, lw, "geo_mlp_bias", base + ".geo_mlp_bias");
    load_if_present(store, lw, "wo", base + ".wo");

    if (is_m) {
        load_if_present(store, lw, "ssm_in", base + ".ssm_in");
        load_if_present(store, lw, "ssm_in_dyn", base + ".ssm_in_dyn");
        load_if_present(store, lw, "ssm_b_norm", base + ".ssm_b_norm");
        load_if_present(store, lw, "ssm_c_norm", base + ".ssm_c_norm");
        load_if_present(store, lw, "ssm_b_bias", base + ".ssm_b_bias");
        load_if_present(store, lw, "ssm_c_bias", base + ".ssm_c_bias");
        load_if_present(store, lw, "ssm_dt_bias", base + ".ssm_dt_bias");
        load_if_present(store, lw, "ssm_d", base + ".ssm_d");
        load_if_present(store, lw, "ssm_mimo_x", base + ".ssm_mimo_x");
        load_if_present(store, lw, "ssm_mimo_z", base + ".ssm_mimo_z");
        load_if_present(store, lw, "ssm_mimo_o", base + ".ssm_mimo_o");
        load_if_present(store, lw, "ssm_m3_bias", base + ".ssm_m3_bias");
        load_if_present(store, lw, "ssm_m3_mxz", base + ".ssm_m3_mxz");
        load_if_present(store, lw, "ssm_m3_norms", base + ".ssm_m3_norms");
        load_if_present(store, lw, "ssm_m3_misc", base + ".ssm_m3_misc");
    } else {
        load_if_present(store, lw, "wq", base + ".wq");
        load_if_present(store, lw, "attn_wa_k", base + ".attn_wa_k");
        load_if_present(store, lw, "attn_wa_v", base + ".attn_wa_v");
        load_if_present(store, lw, "attn_wb_k", base + ".attn_wb_k");
        load_if_present(store, lw, "attn_wb_v", base + ".attn_wb_v");
        load_if_present(store, lw, "attn_shift_k", base + ".attn_shift_k");
        load_if_present(store, lw, "attn_shift_v", base + ".attn_shift_v");
        load_if_present(store, lw, "attn_lambda", base + ".attn_lambda");
        load_if_present(store, lw, "attn_softmax_scaler", base + ".attn_softmax_scaler");
        load_if_present(store, lw, "attn_q_norm", base + ".attn_q_norm");
        load_if_present(store, lw, "attn_k_norm", base + ".attn_k_norm");
        load_if_present(store, lw, "attn_gate", base + ".attn_gate");
    }

    // Latent MoE (every block): router + latent projections + experts + shared.
    load_if_present(store, lw, "ffn_gate_inp", base + ".ffn_gate_inp");
    load_if_present(store, lw, "ffn_exp_probs_b", base + ".ffn_exp_probs_b");
    load_if_present(store, lw, "ffn_latent_down", base + ".ffn_latent_down");
    load_if_present(store, lw, "ffn_latent_up", base + ".ffn_latent_up");
    load_if_present(store, lw, "ffn_up_exps", base + ".ffn_up_exps");
    load_if_present(store, lw, "ffn_down_exps", base + ".ffn_down_exps");
    load_if_present(store, lw, "ffn_up_shexp", base + ".ffn_up_shexp");
    load_if_present(store, lw, "ffn_down_shexp", base + ".ffn_down_shexp");
}

// Muse-Spark: llama-shaped GQA slots (loaded by init_gqa_layer_weights, which
// includes the per-head QK norms) plus the attention output gate, the
// norm-preserving residual scalings and the latent-MoE FFN slots.
void init_muse_spark_layer_weights(LayerWeightInitContext& ctx) {
    init_gqa_layer_weights(ctx);
    const auto& store = ctx.store;
    auto& lw = ctx.lw;
    std::string base = "layers." + std::to_string(ctx.layer_idx);
    load_if_present(store, lw, "attn_gate", base + ".attn_gate");
    load_if_present(store, lw, "attn_resid_alpha", base + ".attn_resid_alpha");
    load_if_present(store, lw, "attn_resid_beta", base + ".attn_resid_beta");
    load_if_present(store, lw, "post_ffn_norm", base + ".post_ffn_norm");
    load_if_present(store, lw, "ffn_resid_alpha", base + ".ffn_resid_alpha");
    load_if_present(store, lw, "ffn_resid_beta", base + ".ffn_resid_beta");
    load_if_present(store, lw, "ffn_latent_down", base + ".ffn_latent_down");
    load_if_present(store, lw, "ffn_latent_up", base + ".ffn_latent_up");
    load_if_present(store, lw, "ffn_pre_exp_norm", base + ".ffn_pre_exp_norm");
    load_if_present(store, lw, "ffn_post_exp_norm", base + ".ffn_post_exp_norm");
    load_if_present(store, lw, "ffn_gate_inp", base + ".ffn_gate_inp");
    load_if_present(store, lw, "ffn_exp_probs_b", base + ".ffn_exp_probs_b");
    load_if_present(store, lw, "ffn_gate_exps", base + ".ffn_gate_exps");
    load_if_present(store, lw, "ffn_up_exps", base + ".ffn_up_exps");
    load_if_present(store, lw, "ffn_down_exps", base + ".ffn_down_exps");
}

}  // namespace forge
