#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "model_loader.h"
#include "quant_policy.h"
#include "tensor.h"
#include "types.h"

namespace forge {

enum class NormType : int { RMSNorm, LayerNorm };
enum class ActivationType : int { SiLU_GELU, GELU, ReLU, GeGLU, SiTU };
enum class RopeType : int { None, Standard, LinearScaling, NTK_Scaled, NeoX, MRoPE, Proportional };
enum class FFNType : int { SiLUGated, GeGLU, SimpleGELU, MoE };

struct ModelConfig {
    int vocab_size = 0;
    int hidden_dim = 0;
    int intermediate_dim = 0;
    int num_layers = 0;
    // DeepSeek-MTP style trailing nextn layers (blk.N.nextn.*). Excluded from
    // num_layers (trunk) and loaded separately under "mtp.*" keys.
    int n_nextn_layers = 0;
    int num_heads = 0;
    int num_kv_heads = 0;
    int head_dim = 0;

    float rope_theta = 10000.0f;
    float rope_scaling_factor = 1.0f;

    // YaRN rope scaling (llama.cpp: rope_ext + yarn_attn_factor_adjust).
    // rope_yarn_enabled == false means plain rope (freq_scale 1, mscale 1).
    bool rope_yarn_enabled = false;
    float rope_yarn_freq_scale = 1.0f;   // 1 / rope.scaling.factor
    float rope_yarn_ext_factor = 0.0f;   // 1 when scaling type is yarn
    float rope_yarn_attn_factor = 1.0f;  // cparams.yarn_attn_factor
    float rope_yarn_beta_fast = 32.0f;
    float rope_yarn_beta_slow = 1.0f;
    float rope_yarn_log_mul = 0.0f;  // mscale_all_dim (1.0 for xing4_0)
    int rope_yarn_orig_ctx = 0;      // rope.scaling.original_context_length

    float rms_norm_eps = 1e-6f;
    float layer_norm_eps = 1e-12f;
    // muse-spark 的 weightless 后置 RMSNorm (attention 输出 / post-FFN) 使用
    // <arch>.post_norm_epsilon, 与 attention 的 rms eps 分开。<=0 时回退 rms_norm_eps。
    float post_norm_eps = 0.0f;

    int max_seq_len = 4096;

    std::string arch_type = "llama";
    NormType norm_type = NormType::RMSNorm;
    ActivationType ffn_activation = ActivationType::SiLU_GELU;
    RopeType rope_type = RopeType::Standard;
    bool tie_embeddings = false;
    bool use_gqa = true;
    bool use_neox_rope = false;

    int kv_lora_rank = 0;
    int q_lora_rank = 0;
    bool use_mla = false;
    int n_routed_experts = 0;
    int n_shared_experts = 0;
    int num_expert_per_tok = 0;

    // SSM/Mamba hybrid layer support (e.g., Qwen3.5, MiniCPM-V 4.6)
    int ssm_group_count = 0;          // number of SSM groups (n_group)
    int ssm_time_step_rank = 0;       // rank of SSM time step (dt_rank)
    int ssm_inner_size = 0;           // SSM inner size (d_inner)
    int ssm_state_size = 0;           // SSM state size (d_state = head_k_dim)
    int ssm_conv_kernel = 0;          // SSM conv kernel size (d_conv)
    int full_attention_interval = 0;  // attention layer interval in hybrid arch
    bool use_ssm = false;             // whether model has SSM layers

    // LFM2 shortconv operator layers: total conv window length (l_cache).
    // Kernel width = l_cache; recurrent state keeps the last (l_cache - 1) rows.
    int shortconv_l_cache = 0;

    // MRoPE (Multi-dimensional RoPE) support for Qwen3.5
    int rope_dimension_count = 0;                   // number of dimensions to apply RoPE (e.g., 64)
    int rope_dimension_sections[4] = {0, 0, 0, 0};  // sections for MRoPE [t, h, w, extra]
    bool use_mrope = false;                         // whether to use MRoPE instead of standard RoPE

    // Gemma2 softcapping
    float f_attn_logit_softcapping = 0.0f;
    float f_final_logit_softcapping = 0.0f;
    // Output logit scale (muse-glimmer): logits *= f_output_logit_scale before
    // the final softcap. 1.0 = disabled (every other architecture).
    float f_output_logit_scale = 1.0f;

    bool use_parallel_residual = false;

    // GenericEngine: FFN type and rope Q-scaling
    FFNType ffn_type = FFNType::SiLUGated;
    float rope_q_scale = 0.0f;  // >0 means apply 1/sqrt(head_dim) scaling to Q after RoPE
    bool has_post_attention_norm = false;
    bool has_post_ffn_norm = false;
    // Elementwise sigmoid gate on the attention output (muse-glimmer):
    // attn_out *= sigmoid(normed_input @ attn_gate^T), applied before wo.
    bool has_attn_output_gate = false;
    // qwen4exp GDN applies sigmoid(z) (not SiLU(z)) to the normed delta output.
    bool gdn_sigmoid_output_gate = false;
    // Normalize the token embedding rows (weightless RMSNorm) before layer 0
    // (muse-glimmer: normalize_tok_embeddings = true).
    bool normalize_token_embeddings = false;

    // Gemma4-specific fields
    int n_embd_per_layer = 0;       // per-layer embedding dimension (0 = disabled)
    int n_ff_exp = 0;               // expert FFN intermediate dimension
    int n_expert = 0;               // total number of experts
    int n_expert_used = 0;          // number of experts per token (top-K)
    int n_swa = 0;                  // sliding window attention size
    std::vector<int> swa_layers;    // which layers use SWA (1=SWA, 0=full attention)
    int n_layer_kv_from_start = 0;  // layers with own KV cache (from start)
    bool use_qk_norm = false;       // whether to apply QK-norm in attention
    // Hunyuan-dense (and Tencent HunYuanDenseV1) apply the per-head Q/K RMSNorm
    // AFTER RoPE instead of before it (unlike Qwen3). When true, GenericEngine
    // runs RoPE first and applies the Q/K norms to the rotated tensors.
    bool qk_norm_after_rope = false;
    int head_dim_swa = 0;      // head dimension for SWA layers (0 = same as head_dim)
    int num_heads_swa = 0;     // number of attention heads for SWA layers (0 = same as num_heads)
    int num_kv_heads_swa = 0;  // number of KV heads for SWA layers (0 = same as num_kv_heads)
    std::vector<int> num_kv_heads_per_layer;  // per-layer KV head count (Gemma4
                                              // attention.head_count_kv array). Empty when the
                                              // GGUF only provides a scalar.

    // KV head count for `layer`. Falls back to the SWA / full scalar when the GGUF
    // has no per-layer array, which keeps every other architecture unchanged.
    int kv_heads_for_layer(int layer, bool is_swa) const {
        if (layer >= 0 && layer < static_cast<int>(num_kv_heads_per_layer.size()) &&
            num_kv_heads_per_layer[layer] > 0)
            return num_kv_heads_per_layer[layer];
        return (is_swa && num_kv_heads_swa > 0) ? num_kv_heads_swa : num_kv_heads;
    }

    // flint: per-layer RoPE enable pattern (LLM_KV_ATTENTION_ROPE_PATTERN).
    // When set, layer il applies RoPE iff rope_pattern[il] != 0; when unset
    // every layer ropes (plain transformer behavior).
    std::vector<int> rope_pattern;
    bool has_rope(int layer) const {
        if (layer < 0 || layer >= static_cast<int>(rope_pattern.size()))
            return true;
        return rope_pattern[layer] != 0;
    }

    // flint: per-head attention-sink logits (blk.{i}.attn_sinks, [num_heads]
    // F32). Configured by the arch parser; drives execution-plan engine
    // selection and the attention executor's materialized-softmax requirement.
    bool has_attn_sinks = false;

    float rope_theta_swa = 10000.0f;  // RoPE freq base for SWA layers
    int rope_dim_count = 0;           // RoPE dimension count for full-attention layers
    int rope_dim_count_swa = 0;       // RoPE dimension count for SWA layers
    std::vector<int32_t>
        suppress_tokens;  // tokens to suppress during generation (set to -INF in logits)

    // Embedding-model fields (gemma-embedding2 / EmbeddingGemma)
    bool non_causal_attention = false;  // bidirectional attention (no causal mask)
    int n_embd_out = 0;                 // output projection dimension (0 = no projection)
    int pooling_type = 0;               // 1 = MEAN (LLAMA_POOLING_TYPE_MEAN)

    // ---- DFlash / DSPark standalone draft model (speculative decoding) ----
    // The drafter is a lightweight transformer that shares the target model's
    // token embedding and lm_head; its encoder consumes target hidden states.
    std::vector<int32_t> target_layers;   // target layer indices feeding the draft encoder
    int target_hidden_size = 0;           // hidden size of the paired target model
    int n_embd_inp_enc = 0;               // encoder input width = |target_layers| * hidden_dim
    int parallel_drafting_token_id = -1;  // MASK/noise token of the parallel query block

    // ---- DFlash2 (speculative.cpp PR #27342): conv + selector ----
    // Presence of dflash_selector_top_k > 0 marks a DFlash2 model: the decoder
    // applies a block-causal dynamic depthwise conv before/after each
    // attn/ffn, and the selector packs a top-k lattice (candidate ids + pairwise
    // transition scores) into the nextn output slot for the CPU-side greedy walk.
    int dflash_block_size = 0;        // tokens per noise block
    int dflash_conv_kernel_size = 0;  // conv kernel width
    int dflash_conv_group_size = 0;   // channels per conv group (n_embd % group == 0)
    int dflash_selector_rank = 0;     // selector embed rank
    int dflash_selector_top_k = 0;    // top-k candidates per block position
    float f_logit_scale = 0.0f;       // target logit scale fed to the selector (0 = disabled)

    // DSpark sample_from_anchor (vLLM dspark/_sample_sequential): when true, the
    // anchor is query position 0 and ALL n_spec query rows predict a draft token
    // (row i -> draft token i), with the markov walk seeded by the anchor token.
    // When false (plain DFlash 1+N), row 0 is a bonus prediction of last_token
    // itself and is skipped, so only the MASK rows (1..n_block) feed the draft.
    bool sample_from_anchor = false;

    // DSpark truncated candidate re-ranking (vLLM apply_bias_gathered): when > 0,
    // the markov bias is applied only to the top-k base-logit candidates per
    // position (the rest are excluded from the argmax). 0 = full-vocab, matching
    // vLLM's default when dspark_draft_topk is unset.
    int dspark_markov_top_k = 0;
    // DSpark confidence-head adaptive draft truncation: keep a drafted position only
    // while its confidence (sigmoid of conf_proj over [hidden; markov_embed]) stays
    // >= this threshold (vLLM adaptive verification, single-request form).
    float dspark_confidence_threshold = 0.5f;

    // ---- BailingMoE3 (Ling 3.0) hybrid MoE + MLA + SSM/KDA ----
    int kda_head_dim = 0;                // attention.key_length (576) for the SSM/linear branch
    int kda_value_dim = 0;               // attention.value_length (128)
    int mla_key_dim = 0;                 // attention.key_length_mla (192)
    int mla_value_dim = 0;               // attention.value_length_mla (128)
    int moe_group_count = 0;             // expert_group_count (8)
    int moe_group_used_count = 0;        // expert_group_used_count (4)
    int moe_gating_func = 0;             // expert_gating_func (2)
    float moe_weights_scale = 0.0f;      // expert_weights_scale (2.5)
    bool moe_weights_norm = false;       // expert_weights_norm
    float swiglu_clamp_exp = 0.0f;       // Maple: MoE SwiGLU gate/up clamp (7.0)
    int expert_feed_forward_length = 0;  // expert_feed_forward_length (512)
    int expert_shared_feed_forward_length = 0;  // expert_shared_feed_forward_length (512)
    int leading_dense_block_count = 0;          // leading_dense_block_count (1)
    bool has_routing_bias = false;              // exp_probs_b bias present
    // Routing bias applied to the LOGITS before top-k selection (bienenelfe1:
    // llama.cpp selection = logits + bias, weights = sigmoid(unbiased logits)).
    // When false the bias is added to the sigmoid probabilities instead
    // (minicpm5-moe / muse-spark style).
    bool moe_bias_on_logits = false;
    float kda_safe_gate = 0.0f;                 // kda.safe_gate (-5.0)
    float kda_gate_lower_bound = 0.0f;          // kda.gate_lower_bound
    std::vector<int32_t> head_count_kv;  // per-layer KV heads: 0 => SSM/linear branch, >0 => MLA
    int expert_shared_count = 0;         // shared expert count (derived; usually 1)

    // ---- Olala 7A1B (Mamba3-MIMO 'M' + Diff-TPA-V2 'V' + latent MoE + geodesic) ----
    std::string layer_types;              // per-layer 'M' (Mamba3) / 'V' (attention)
    int mamba_mimo_dim = 0;               // mamba_mimo_dim (R=4)
    int mamba_headdim = 0;                // mamba_headdim (64, = ssm dt_rank)
    int num_signal_heads = 0;             // signal attention heads (36)
    int num_noise_heads = 0;              // noise/KV attention heads (12)
    int num_rope_angles = 0;              // Mamba3 rotary angle count (32)
    int tpa_rank = 0;                     // Diff-TPA low rank (4)
    int moe_latent_size = 0;              // latent MoE projection dim (384)
    float attn_logit_softcapping = 0.0f;  // scalable-softmax softcap (150)
    float gate_bias = 0.0f;               // gdn/attn gate bias (1.15)
    bool zero_centered_gamma = false;     // RMSNorm zero-centered gamma
    bool final_norm = true;               // Olala has no final norm

    // ---- Xing4.0 mHC (Manifold-Constrained Hyper-Connections) ----
    // 4-way residual stream: each layer runs hc_pre -> norm -> body -> hc_post
    // twice (attn + ffn); streams are averaged before the output head.
    int hc_count = 0;            // residual stream count (4); 0 = no mHC
    int hc_sinkhorn_iters = 20;  // hyper_connection.sinkhorn_iterations
    float hc_epsilon = 1e-6f;    // hyper_connection.epsilon (denominators only)
    float hc_magnitude = 2.0f;   // hyper_connection.magnitude (post gate factor)
    // qwen4exp low-rank hyper-connection (hc_*_{norm,up,down_inject}): the
    // 4-stream residual is compressed to hc_low_rank before the injection
    // projections. 0 = no low-rank mHC (xing4_0's full mixing).
    int hc_low_rank = 0;

    // ---- qwen4exp sparse-attention indexer + per-layer n-gram embeddings ----
    int indexer_head_count = 0;    // attention.indexer.head_count (4)
    int indexer_key_length = 0;    // attention.indexer.key_length (128)
    int indexer_top_k = 0;         // attention.indexer.top_k (2048)
    int ple_embedding_length = 0;  // embedding_length_per_layer_input (128)
    int ple_ngram_size = 0;        // ple.ngram_size (3)
    int ple_heads_per_ngram = 0;   // ple.heads_per_ngram (8)
    int ple_conv_kernel = 0;       // ple.conv_kernel (4)
    std::vector<int> ple_layers;   // ple.layers (e.g. [1])
    // Hashed n-gram embedding table (per_layer_token_embd.weight):
    // head h owns rows [head_offsets[h], head_offsets[h]+head_vocab_sizes[h]).
    // layer_multipliers[o] mixes the o-th token of an n-gram into the hash.
    std::vector<int64_t> ple_head_offsets;
    std::vector<int64_t> ple_head_vocab_sizes;
    std::vector<int64_t> ple_layer_multipliers;
    int ple_eos_token_id = -1;  // padding token for truncated n-grams
    int ple_image_token_id = -1;
    float situ_beta = 4.0f;             // activation.situ_beta (gate tanh scale)
    float situ_linear_beta = 25.0f;     // activation.situ_linear_beta (up tanh scale)
    float latent_rms_norm_eps = -1.0f;  // attention.latent_norm_rms_epsilon; <0 -> use rms_norm_eps

    // ---- SenseNova-Loop: looped block + two-stream mHC ----
    // The GGUF stores 32 decoder blocks but executes 56 per forward pass: layers
    // [loop_start, loop_end) are re-entered `loop_count` times with shared weights.
    int loop_start = 0;
    int loop_end = 0;
    int loop_count = 1;
    // mHC residual streams (2 for SenseNova-Loop). Per-layer kind:
    // 0 = plain residual, 1 = enter/in-loop mHC, 2 = leave mHC (average streams).
    int mhc_streams = 0;
    int mhc_iterations = 20;
    float mhc_pre_scale = 1.0f;
    bool mhc_fixed_identity = false;
    std::vector<int> mhc_layer_kinds;  // size = num_layers + n_nextn_layers
    // Per-layer attention type: 1 = recurrent (GDN/linear), 0 = full attention.
    // Empty => derive from full_attention_interval.
    std::vector<int> recurrent_layers;
    // Offset between the first and second visit of the looped block (stored
    // blocks are aliased). 0 when no loop.
    int loop_shift = 0;
    // Nanbeige: apply output_norm at the end of every loop except the last.
    bool loop_final_norm = false;

    // ---- Inkling2: relative-position attention + looped core ----
    float qk_clip = 0.0f;          // attention.qk_clip (L2 clip on Q/K)
    float relative_clip = 0.0f;    // attention.relative_clip (L2 clip on R)
    int relative_length = 0;       // attention.relative_length (R dim per head)
    int relative_extent = 0;       // attention.relative_extent (bias table rows)
    float log_scale_alpha = 0.0f;  // attention.log_scale_alpha
    float log_scale_floor = 0.0f;  // attention.log_scale_floor
    int attn_res_block_size = 0;   // attn_res.block_size
    int loop_gate_rank = 0;        // loop.gate_rank
    int loop_phys_layers =
        0;  // number of physical layers (0 = no loop); execution layers = num_layers
};

class WeightStore {
public:
    void set(const std::string& name, TensorPtr tensor);
    TensorPtr get(const std::string& name) const;
    TensorPtr get_or_null(const std::string& name) const;
    bool has(const std::string& name) const;
    const std::unordered_map<std::string, TensorPtr>& all() const;
    size_t size() const;
    void clear();
    size_t total_bytes() const;

    std::vector<std::string> weight_names() const;

    void to_device(DeviceType device);
    void to_device_layer(int layer_idx, DeviceType device,
                         const std::string& prefix_pattern = "model.layers.{}");

private:
    std::unordered_map<std::string, TensorPtr> weights_;
};

// ============================================================================
// Unified Weight Representation
// ============================================================================
// Replaces architecture-specific weight structs (LlamaWeights, DeepSeekWeights,
// Qwen35Weights) with a single unified model that uses canonical weight names.
//
// Canonical naming convention:
//   Model-level:  "token_embedding", "output_norm", "output_weight"
//   Layer-level:  "layers.{i}.{field}" where field is one of:
//     Common:       attn_norm, ffn_norm, wo, w1(gate_proj), w2(down_proj), w3(up_proj)
//     GQA Attn:     wq, wk, wv, bq, bk, bv
//     MLA Attn:     wq_a, wq_b, kv_a_proj, kv_b_proj
//     Qwen35 Attn:  attn_q, attn_k, attn_v, attn_output, attn_q_norm, attn_k_norm,
//                   post_attention_norm, attn_qkv, attn_gate
//     Qwen35 SSM:   ssm_conv1d, ssm_dt, ssm_a, ssm_alpha, ssm_beta, ssm_norm, ssm_out
// ============================================================================

// Layer type classification for hybrid architectures (e.g., Qwen3.5)
enum class LayerType : int {
    FullAttention = 0,    // Standard full attention layer
    LinearAttention = 1,  // Linear/recurrent attention (e.g., Gated Delta Net)
    MLA = 2,              // Multi-head Latent Attention (DeepSeek V2/V3)
    ShortConv = 3,        // Causal depthwise short conv (LFM2 operator layers)
};

// Per-layer weight container using canonical names
struct LayerWeights {
    // Raw storage: canonical_name -> tensor
    std::unordered_map<std::string, TensorPtr> weights;

    // Layer type (for hybrid architectures)
    LayerType layer_type = LayerType::FullAttention;

    // --- Accessors ---
    TensorPtr get(const std::string& name) const {
        auto it = weights.find(name);
        return it != weights.end() ? it->second : nullptr;
    }

    void set(const std::string& name, TensorPtr tensor) { weights[name] = std::move(tensor); }

    bool has(const std::string& name) const { return weights.find(name) != weights.end(); }

    // Move all weights to target device
    void to_device(DeviceType device);

    // --- Common convenience accessors ---
    TensorPtr attn_norm() const { return get("attn_norm"); }
    TensorPtr ffn_norm() const { return get("ffn_norm"); }
    TensorPtr wo() const { return get("wo"); }
    TensorPtr w1() const { return get("w1"); }
    TensorPtr w2() const { return get("w2"); }
    TensorPtr w3() const { return get("w3"); }

    // GQA attention
    TensorPtr wq() const { return get("wq"); }
    TensorPtr wk() const { return get("wk"); }
    TensorPtr wv() const { return get("wv"); }
    TensorPtr bq() const { return get("bq"); }
    TensorPtr bk() const { return get("bk"); }
    TensorPtr bv() const { return get("bv"); }

    // Attention output bias + norm biases (phimoe)
    TensorPtr bo() const { return get("bo"); }
    TensorPtr attn_norm_bias() const { return get("attn_norm_bias"); }
    TensorPtr ffn_norm_bias() const { return get("ffn_norm_bias"); }

    // MLA attention
    TensorPtr wq_a() const { return get("wq_a"); }
    TensorPtr wq_b() const { return get("wq_b"); }
    TensorPtr kv_a_proj() const { return get("kv_a_proj"); }
    TensorPtr kv_b_proj() const { return get("kv_b_proj"); }

    // Qwen35 full attention
    TensorPtr attn_q() const { return get("attn_q"); }
    TensorPtr attn_k() const { return get("attn_k"); }
    TensorPtr attn_v() const { return get("attn_v"); }
    TensorPtr attn_output() const { return get("attn_output"); }
    TensorPtr attn_q_norm() const { return get("attn_q_norm"); }
    TensorPtr attn_k_norm() const { return get("attn_k_norm"); }
    TensorPtr post_attention_norm() const { return get("post_attention_norm"); }
    TensorPtr post_ffn_norm() const { return get("post_ffn_norm"); }

    // LFM2 shortconv operator layers
    TensorPtr shortconv_conv() const { return get("shortconv_conv"); }
    TensorPtr shortconv_in_proj() const { return get("shortconv_in_proj"); }
    TensorPtr shortconv_out_proj() const { return get("shortconv_out_proj"); }

    // Qwen35 linear attention / SSM
    TensorPtr attn_qkv() const { return get("attn_qkv"); }
    TensorPtr attn_gate() const { return get("attn_gate"); }
    TensorPtr ssm_conv1d() const { return get("ssm_conv1d"); }
    TensorPtr ssm_dt() const { return get("ssm_dt"); }
    TensorPtr ssm_a() const { return get("ssm_a"); }
    TensorPtr ssm_alpha() const { return get("ssm_alpha"); }
    TensorPtr ssm_beta() const { return get("ssm_beta"); }
    TensorPtr ssm_norm() const { return get("ssm_norm"); }
    TensorPtr ssm_out() const { return get("ssm_out"); }

    // BailingMoE3 (Ling 3.0) GDN recurrent branch
    TensorPtr ssm_conv1d_q() const { return get("ssm_conv1d_q"); }
    TensorPtr ssm_conv1d_k() const { return get("ssm_conv1d_k"); }
    TensorPtr ssm_conv1d_v() const { return get("ssm_conv1d_v"); }
    TensorPtr ssm_f_a() const { return get("ssm_f_a"); }
    TensorPtr ssm_g_a() const { return get("ssm_g_a"); }

    // BailingMoE3 absorbed MLA branch (per-head k_b/v_b + output gate)
    TensorPtr attn_q_a_norm() const { return get("attn_q_a_norm"); }
    TensorPtr kv_a_norm() const { return get("kv_a_norm"); }
    TensorPtr attn_k_b() const { return get("attn_k_b"); }
    TensorPtr attn_v_b() const { return get("attn_v_b"); }

    // BailingMoE3 MoE (sigmoid routing + shared expert)
    TensorPtr ffn_exp_probs_b() const { return get("ffn_exp_probs_b"); }
    TensorPtr ffn_gate_shexp() const { return get("ffn_gate_shexp"); }
    TensorPtr ffn_up_shexp() const { return get("ffn_up_shexp"); }
    TensorPtr ffn_down_shexp() const { return get("ffn_down_shexp"); }

    // Gemma4 attention norms
    TensorPtr attn_post_norm() const { return get("attn_post_norm"); }

    // Attention-sink logits ([num_heads] FP32, flint style). Present per layer.
    TensorPtr attn_sinks() const { return get("attn_sinks"); }

    // Gemma4 MoE weights
    TensorPtr ffn_gate_inp() const { return get("ffn_gate_inp"); }
    TensorPtr ffn_gate_inp_s() const { return get("ffn_gate_inp_s"); }
    TensorPtr ffn_gate_exps() const { return get("ffn_gate_exps"); }
    TensorPtr ffn_up_exps() const { return get("ffn_up_exps"); }
    TensorPtr ffn_down_exps() const { return get("ffn_down_exps"); }
    TensorPtr ffn_gate_up_exps() const { return get("ffn_gate_up_exps"); }
    TensorPtr ffn_pre_norm_2() const { return get("ffn_pre_norm_2"); }
    TensorPtr ffn_post_norm_1() const { return get("ffn_post_norm_1"); }
    TensorPtr ffn_post_norm_2() const { return get("ffn_post_norm_2"); }
    TensorPtr layer_out_scale() const { return get("layer_out_scale"); }

    // Gemma4 per-layer embeddings
    TensorPtr per_layer_inp_gate() const { return get("per_layer_inp_gate"); }
    TensorPtr per_layer_proj() const { return get("per_layer_proj"); }
    TensorPtr per_layer_post_norm() const { return get("per_layer_post_norm"); }

    // Gemma4 proportional RoPE frequency factors (per-layer, full-attention layers only)
    TensorPtr rope_freqs() const { return get("rope_freqs"); }

    // DFlash2 block-causal dynamic conv (per-layer, present only for DFlash2)
    TensorPtr dflash_attn_conv_base() const { return get("dflash_attn_conv_base"); }
    TensorPtr dflash_attn_conv_proj() const { return get("dflash_attn_conv_proj"); }
    TensorPtr dflash_ffn_conv_base() const { return get("dflash_ffn_conv_base"); }
    TensorPtr dflash_ffn_conv_proj() const { return get("dflash_ffn_conv_proj"); }
};

// Unified model-level weight container
struct ModelWeights {
    TensorPtr token_embedding;
    TensorPtr token_embedding_fp32;  // Pre-dequantized FP32 cache for CPU transposed embedding
    TensorPtr output_norm;
    TensorPtr output_norm_bias;  // Optional output norm bias (phimoe)
    TensorPtr output_weight;
    TensorPtr output_bias;         // Optional output projection bias (phimoe)
    TensorPtr output_weight_fp32;  // Pre-dequantized FP32 cache for CPU output_proj
    std::vector<LayerWeights> layers;

    // DFlash / DSPark draft encoder weights. The drafter shares the target
    // model's token embedding and lm_head (borrowed at runtime), but carries its
    // own encoder projector and encoder output norm.
    TensorPtr dflash_fc;               // encoder projector: [n_embd_inp_enc, hidden]
    TensorPtr dflash_output_norm_enc;  // encoder output norm (RMSNorm)

    // DSPark sequential Markov head (absent for plain DFlash). The drafter feeds
    // the previously sampled token through markov_embed and adds markov_bias to
    // the next position's logits, injecting intra-block dependence.
    TensorPtr dflash_markov_embed;  // [target_vocab, d]
    TensorPtr dflash_markov_bias;   // [target_vocab, d]
    // Optional reduced draft vocab: draft logits are over a smaller vocabulary and
    // each draft id is mapped back to the target id via this int32 table.
    // [draft_vocab] int32 ADDITIVE offset table (vLLM map_draft_to_target:
    // target_id = draft_id + table[draft_id]), not an index map. 0 = unchanged.
    TensorPtr dflash_draft_id_to_target_id;

    // DSpark per-position confidence head (vLLM confidence_head.proj). Input is
    // [draft_hidden; markov_embed] of dim conf_in_dim, output is a single scalar.
    TensorPtr dflash_conf_proj_weight;  // [conf_in_dim, 1]
    TensorPtr dflash_conf_proj_bias;    // [1]

    // ---- DFlash2 selector (present only for DFlash2) ----
    // selector_prev/next embed the predecessor/successor candidate ids into a
    // rank-dim vector; selector_hidden projects t_embd into the same rank. The
    // pairwise transition score is <selector_prev[prev] * gate, selector_next[succ]>.
    // Forge shapes are row-major (GGUF dims reversed): prev/next are
    // [n_vocab, rank] (one rank-row per token), hidden is [rank, n_embd].
    TensorPtr dflash_selector_prev;    // [n_vocab, rank] float
    TensorPtr dflash_selector_next;    // [n_vocab, rank] float
    TensorPtr dflash_selector_hidden;  // [rank, n_embd] float

    // Gemma4 per-layer embedding weights
    TensorPtr per_layer_tok_embd;
    TensorPtr per_layer_model_proj;
    TensorPtr per_layer_proj_norm;

    // LFM3 global proportional-RoPE freq-factor divisor mask (rope_freqs.weight).
    // Stored once at the model level (not per-layer); the graph builder reads it
    // via GraphBuildContext::lfm3_freq_factors. nullptr when absent (e.g. LFM2).
    TensorPtr rope_freqs;

    bool init(const WeightStore& store, const ModelConfig& config);

    // Move output-level weights to target device
    void move_output_weights(DeviceType target_dev);

    // Move a specific layer's weights to target device
    void move_layer_weights(int layer_idx, DeviceType target_dev);
};

// ============================================================================
// Weight Name Mapping System
// ============================================================================
// Maps raw weight names (from GGUF/ninf files) to canonical names used by
// the unified LayerWeights/ModelWeights structures.
// ============================================================================

struct WeightAlias {
    std::vector<std::string> names;
};

struct LayerWeightMapping {
    // Common fields
    WeightAlias attn_norm;
    WeightAlias ffn_norm;
    WeightAlias wo;
    WeightAlias gate_proj;
    WeightAlias down_proj;
    WeightAlias up_proj;

    // GQA attention
    WeightAlias wq;
    WeightAlias wk;
    WeightAlias wv;

    // MLA attention (DeepSeek V2/V3)
    WeightAlias wq_a;
    WeightAlias wq_b;
    WeightAlias kv_a_proj;
    WeightAlias kv_b_proj;

    // Qwen35 full attention
    WeightAlias attn_q;
    WeightAlias attn_k;
    WeightAlias attn_v;
    WeightAlias attn_output;
    WeightAlias attn_q_norm;
    WeightAlias attn_k_norm;
    WeightAlias post_attention_norm;

    // Qwen35 linear attention / SSM
    WeightAlias attn_qkv;
    WeightAlias attn_gate;
    WeightAlias ssm_conv1d;
    WeightAlias ssm_dt;
    WeightAlias ssm_a;
    WeightAlias ssm_alpha;
    WeightAlias ssm_beta;
    WeightAlias ssm_norm;
    WeightAlias ssm_out;
};

struct ArchWeightMapping {
    WeightAlias token_embedding;
    WeightAlias output_norm;
    WeightAlias output_weight;
    LayerWeightMapping layer;
    std::string layer_prefix_pattern = "model.layers.{}";
    bool tie_embeddings = false;
};

class WeightMapper {
public:
    static const ArchWeightMapping& get_mapping(const std::string& arch_type);
    static std::string format_layer_prefix(const std::string& pattern, int layer_idx);
    static TensorPtr resolve(const WeightStore& store, const WeightAlias& alias,
                             const std::string& prefix = "");
};

// ============================================================================
// Config Parser Registry
// ============================================================================
// Allows each architecture to register its own config parsing logic,
// replacing the monolithic if-else chain in parse_config_from_gguf.
// ============================================================================

using ConfigParseFn = std::function<ModelConfig(ModelLoader& loader, const std::string& arch)>;

class ConfigParserRegistry {
public:
    static ConfigParserRegistry& instance();

    void register_parser(const std::string& arch, ConfigParseFn fn);
    bool has(const std::string& arch) const;
    ModelConfig parse(ModelLoader& loader, const std::string& arch) const;

private:
    ConfigParserRegistry() = default;
    std::unordered_map<std::string, ConfigParseFn> parsers_;
};

struct ConfigParserAutoRegister {
    ConfigParserAutoRegister(const std::string& arch, ConfigParseFn fn);
};

#define FORGE_REGISTER_CONFIG_PARSER_IMPL2(line, arch, fn) \
    static ::forge::ConfigParserAutoRegister _config_parser_reg_##line(arch, fn)

#define FORGE_REGISTER_CONFIG_PARSER_IMPL(line, arch, fn) \
    FORGE_REGISTER_CONFIG_PARSER_IMPL2(line, arch, fn)

#define FORGE_REGISTER_CONFIG_PARSER(arch, fn) FORGE_REGISTER_CONFIG_PARSER_IMPL(__LINE__, arch, fn)

// ============================================================================
// Weight Init Registry
// ============================================================================
// Allows each architecture to register its own layer weight loading logic,
// replacing the if-else chain in ModelWeights::init.
// ============================================================================

struct LayerWeightInitContext {
    const WeightStore& store;
    const ModelConfig& config;
    int layer_idx;
    LayerWeights& lw;
};

using LayerWeightInitFn = std::function<void(LayerWeightInitContext& ctx)>;

class WeightInitRegistry {
public:
    static WeightInitRegistry& instance();

    void register_init(const std::string& arch, LayerWeightInitFn fn);
    bool has(const std::string& arch) const;
    void init_layer(const std::string& arch, LayerWeightInitContext& ctx) const;

private:
    WeightInitRegistry() = default;
    std::unordered_map<std::string, LayerWeightInitFn> inits_;
};

struct WeightInitAutoRegister {
    WeightInitAutoRegister(const std::string& arch, LayerWeightInitFn fn);
};

#define FORGE_REGISTER_WEIGHT_INIT_IMPL2(line, arch, fn) \
    static ::forge::WeightInitAutoRegister _weight_init_reg_##line(arch, fn)

#define FORGE_REGISTER_WEIGHT_INIT_IMPL(line, arch, fn) \
    FORGE_REGISTER_WEIGHT_INIT_IMPL2(line, arch, fn)

#define FORGE_REGISTER_WEIGHT_INIT(arch, fn) FORGE_REGISTER_WEIGHT_INIT_IMPL(__LINE__, arch, fn)

// ============================================================================
// Architecture Capability Description
// ============================================================================
// Describes the computational capabilities of an architecture, enabling
// automatic engine selection when no explicit engine is registered.
// ============================================================================

struct ArchCapability {
    bool use_gqa = false;
    bool use_mla = false;
    bool use_ssm = false;
    bool use_mrope = false;
    bool use_neox_rope = false;
    ActivationType ffn_activation = ActivationType::SiLU_GELU;
    NormType norm_type = NormType::RMSNorm;
    bool has_qkv_bias = false;
    bool has_norm_bias = false;
    bool use_parallel_residual = false;
    bool use_qk_norm = false;
    bool embedding_scale = false;
    bool has_post_attention_norm = false;
    bool has_post_ffn_norm = false;
};

class ArchCapabilityRegistry {
public:
    static ArchCapabilityRegistry& instance();

    void register_capability(const std::string& arch, const ArchCapability& cap);
    bool has(const std::string& arch) const;
    ArchCapability get(const std::string& arch) const;
    const std::unordered_map<std::string, ArchCapability>& all() const { return capabilities_; }

private:
    ArchCapabilityRegistry() = default;
    std::unordered_map<std::string, ArchCapability> capabilities_;
};

struct ArchCapabilityAutoRegister {
    ArchCapabilityAutoRegister(const std::string& arch, const ArchCapability& cap);
};

#define FORGE_REGISTER_ARCH_CAPABILITY_IMPL2(line, arch, cap) \
    static ::forge::ArchCapabilityAutoRegister _arch_cap_reg_##line(arch, cap)

#define FORGE_REGISTER_ARCH_CAPABILITY_IMPL(line, arch, cap) \
    FORGE_REGISTER_ARCH_CAPABILITY_IMPL2(line, arch, cap)

#define FORGE_REGISTER_ARCH_CAPABILITY(arch, cap) \
    FORGE_REGISTER_ARCH_CAPABILITY_IMPL(__LINE__, arch, cap)

// ============================================================================
// Unified Architecture Registration
// ============================================================================
// Single macro to register all aspects of a new architecture in one place.
// This registers: engine, config parser, weight init, and architecture capability.
//
// Usage example (in a single .cpp file):
//   FORGE_REGISTER_ARCH("gemma",
//       /*engine=*/[](Model& m, InferenceContext& ctx) { return std::make_unique<GenericEngine>(m,
//       ctx); },
//       /*config_parser=*/parse_gemma_config,
//       /*weight_init=*/init_gqa_layer_weights,
//       /*capability=*/ArchCapability{.use_gqa = true, .use_neox_rope = true}
//   );
//
// For architectures without a dedicated engine (falls back to capability-based lookup):
//   FORGE_REGISTER_ARCH_NO_ENGINE("phi3",
//       parse_phi3_config,
//       init_gqa_layer_weights,
//       ArchCapability{.use_gqa = true, .use_neox_rope = true}
//   );
// ============================================================================

// Full registration (with engine)
#define FORGE_REGISTER_ARCH_IMPL2(line, arch, engine_creator, config_fn, weight_init_fn, cap) \
    static ::forge::EngineAutoRegister _engine_reg_##line(arch, engine_creator);              \
    static ::forge::ConfigParserAutoRegister _config_parser_reg_##line(arch, config_fn);      \
    static ::forge::WeightInitAutoRegister _weight_init_reg_##line(arch, weight_init_fn);     \
    static ::forge::ArchCapabilityAutoRegister _arch_cap_reg_##line(arch, cap)

#define FORGE_REGISTER_ARCH_IMPL(line, arch, engine_creator, config_fn, weight_init_fn, cap) \
    FORGE_REGISTER_ARCH_IMPL2(line, arch, engine_creator, config_fn, weight_init_fn, cap)

#define FORGE_REGISTER_ARCH(arch, engine_creator, config_fn, weight_init_fn, cap) \
    FORGE_REGISTER_ARCH_IMPL(__LINE__, arch, engine_creator, config_fn, weight_init_fn, cap)

// Registration without engine (for architectures that fall back to capability-based lookup)
#define FORGE_REGISTER_ARCH_NO_ENGINE_IMPL2(line, arch, config_fn, weight_init_fn, cap)   \
    static ::forge::ConfigParserAutoRegister _config_parser_reg_##line(arch, config_fn);  \
    static ::forge::WeightInitAutoRegister _weight_init_reg_##line(arch, weight_init_fn); \
    static ::forge::ArchCapabilityAutoRegister _arch_cap_reg_##line(arch, cap)

#define FORGE_REGISTER_ARCH_NO_ENGINE_IMPL(line, arch, config_fn, weight_init_fn, cap) \
    FORGE_REGISTER_ARCH_NO_ENGINE_IMPL2(line, arch, config_fn, weight_init_fn, cap)

#define FORGE_REGISTER_ARCH_NO_ENGINE(arch, config_fn, weight_init_fn, cap) \
    FORGE_REGISTER_ARCH_NO_ENGINE_IMPL(__LINE__, arch, config_fn, weight_init_fn, cap)

class Model {
public:
    Model() = default;
    ~Model() = default;

    // Original overload: single device for all layers (backward compatible)
    bool load(const std::string& model_path, DeviceType device = DeviceType::CUDA);

    // New overload: per-layer device placement via n_gpu_layers.
    // n_gpu_layers < 0 = all layers on device; 0 = all CPU;
    // n_gpu_layers > 0 = first N layers on CUDA, remainder on CPU.
    bool load(const std::string& model_path, int n_gpu_layers);

    // Explicit per-layer device vector (for future multi-GPU / tensor split)
    bool load(const std::string& model_path, const std::vector<DeviceType>& layer_devices);

    // Multi-GPU per-layer device vector with device_id (Phase 5)
    bool load(const std::string& model_path, const std::vector<DeviceTarget>& layer_devices);

    bool load_with_config(const std::string& model_path, const ModelConfig& config,
                          DeviceType device = DeviceType::CUDA);
    bool load_with_config(const std::string& model_path, const ModelConfig& config,
                          const std::vector<DeviceType>& layer_devices);

    // Load vision/mmproj weights from a separate GGUF file (e.g., mmproj-model-f16.gguf)
    bool load_vision_weights(const std::string& mmproj_path, DeviceType device = DeviceType::CPU);

    const ModelConfig& config() const { return config_; }
    const WeightStore& weights() const { return weight_store_; }
    WeightStore& weights() { return weight_store_; }
    DeviceType device() const { return device_; }
    const std::string& path() const { return model_path_; }
    const std::string& format() const { return format_name_; }
    bool is_loaded() const { return is_loaded_; }

    void set_config(const ModelConfig& config);
    void set_device(DeviceType device);
    void set_quant_policy(const QuantPolicy& policy);

    // Load mode: "mmap" (default), "mlock" (pin CPU weights in RAM), "mmap_mlock"
    // Only affects CPU-side weights. Must be set before calling load().
    void set_load_mode(const std::string& mode) { load_mode_ = mode; }
    const std::string& load_mode() const { return load_mode_; }

    // When true (default), warm the model file's kernel page cache at load time
    // (GgufModel::prefetch_pages). Eliminates the cold-start page-fault storm on
    // the first forward pass for models on slow storage. Must be set before load.
    void set_prefetch(bool v) { prefetch_ = v; }
    bool prefetch() const { return prefetch_; }

    // When true (default), token_embedding follows the first layer's device.
    // When false, token_embedding stays on CPU during partial offload (aligns with llama.cpp).
    void set_offload_embedding(bool v) { offload_embedding_ = v; }
    bool offload_embedding() const { return offload_embedding_; }

    TensorPtr get_weight(const std::string& name) const;

    // Forward GGUF/ninf metadata queries to the backing loader (kept alive by
    // this Model). Used e.g. by the DFlash drafter to resolve its MASK token id
    // from "tokenizer.ggml.mask_token_id" when no explicit config key exists.
    int64_t metadata_int(const std::string& key, int64_t default_val = 0) const;
    std::string metadata_str(const std::string& key, const std::string& default_val = "") const;

    static std::string detect_format(const std::string& path);

private:
    bool load_from_loader(ModelLoader& loader, const std::vector<DeviceType>& layer_devices);
    bool load_from_loader(ModelLoader& loader, const std::vector<DeviceTarget>& layer_devices);
    ModelConfig parse_config_from_gguf(ModelLoader& loader);
    ModelConfig parse_config_from_ninf(ModelLoader& loader);
    void apply_load_post_steps();  // mlock / page prefetch after loader_->load()

    ModelConfig config_;
    WeightStore weight_store_;
    DeviceType device_ = DeviceType::CPU;
    QuantPolicy quant_policy_;
    std::string model_path_;
    std::string format_name_;
    bool is_loaded_ = false;

    // Keep loader alive so mmap'd data remains valid for zero-copy tensors
    ModelLoaderPtr loader_;
    ModelLoaderPtr vision_loader_;  // For mmproj/vision weights

    std::string load_mode_;          // "mmap" (default), "mlock", "mmap_mlock"
    bool offload_embedding_ = true;  // default: follow first layer device
    bool prefetch_ = true;           // warm page cache at load (see set_prefetch)
};

}  // namespace forge
