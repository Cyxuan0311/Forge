#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "forge/arch_config_parsers.h"
#include "forge/arch_registry.h"
#include "forge/gguf_model.h"
#include "forge/logger.h"
#include "forge/model_loader.h"

namespace forge {

// ============================================================================
// ConfigParserRegistry implementation
// ============================================================================

ConfigParserRegistry& ConfigParserRegistry::instance() {
    static ConfigParserRegistry registry;
    return registry;
}

void ConfigParserRegistry::register_parser(const std::string& arch, ConfigParseFn fn) {
    parsers_[arch] = std::move(fn);
}

bool ConfigParserRegistry::has(const std::string& arch) const {
    return parsers_.find(arch) != parsers_.end();
}

ModelConfig ConfigParserRegistry::parse(ModelLoader& loader, const std::string& arch) const {
    auto it = parsers_.find(arch);
    if (it != parsers_.end())
        return it->second(loader, arch);
    return ModelConfig{};
}

ConfigParserAutoRegister::ConfigParserAutoRegister(const std::string& arch, ConfigParseFn fn) {
    ConfigParserRegistry::instance().register_parser(arch, std::move(fn));
}

// ============================================================================
// Default config parsing: common fields shared by all architectures
// ============================================================================

static ModelConfig parse_common_gguf_config(ModelLoader& loader, const std::string& arch) {
    ModelConfig cfg;
    cfg.vocab_size = static_cast<int>(loader.get_metadata_int(arch + ".vocab_size", 0));
    cfg.hidden_dim = static_cast<int>(loader.get_metadata_int(arch + ".embedding_length", 4096));
    cfg.intermediate_dim =
        static_cast<int>(loader.get_metadata_int(arch + ".feed_forward_length", 11008));
    cfg.num_layers = static_cast<int>(loader.get_metadata_int(arch + ".block_count", 32));
    cfg.num_heads = static_cast<int>(loader.get_metadata_int(arch + ".attention.head_count", 32));
    cfg.num_kv_heads =
        static_cast<int>(loader.get_metadata_int(arch + ".attention.head_count_kv", cfg.num_heads));
    cfg.head_dim = static_cast<int>(loader.get_metadata_int(arch + ".attention.key_length", 0));
    if (cfg.head_dim == 0)
        cfg.head_dim = cfg.hidden_dim / cfg.num_heads;
    cfg.rope_theta =
        static_cast<float>(loader.get_metadata_float(arch + ".rope.freq_base", 10000.0));
    cfg.rms_norm_eps = static_cast<float>(
        loader.get_metadata_float(arch + ".attention.layer_norm_rms_epsilon", 1e-6));
    cfg.max_seq_len = static_cast<int>(loader.get_metadata_int(arch + ".context_length", 4096));
    cfg.arch_type = arch;
    cfg.norm_type = NormType::RMSNorm;
    cfg.ffn_activation = ActivationType::SiLU_GELU;
    cfg.use_gqa = (cfg.num_kv_heads != cfg.num_heads);

    if (cfg.vocab_size == 0) {
        auto embd_shape = loader.get_tensor_shape("token_embd.weight");
        if (!embd_shape.empty() && embd_shape.size() >= 2) {
            cfg.vocab_size = static_cast<int>(embd_shape[0]);
        } else if (loader.has_tensor("token_embd.weight")) {
            cfg.vocab_size = 32000;
        }
        if (cfg.vocab_size == 0)
            cfg.vocab_size = 32000;
    }

    return cfg;
}

// ============================================================================
// Architecture-specific config parsers (named functions)
// ============================================================================

ModelConfig parse_llama_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);
    cfg.use_neox_rope = true;
    cfg.rope_type = RopeType::NeoX;
    cfg.ffn_type = FFNType::SiLUGated;
    return cfg;
}

// IBM Granite (dense 3.x): llama-shaped stack (RMSNorm + GQA + SiLU-gated FFN)
// with four extra scalar transforms (llama.cpp src/models/granite.cpp):
//   logits *= 1/logit_scale, residual *= residual_scale (x2), embedding *=
//   embedding_scale, and kq_scale = attention.scale > 0 ? attention.scale
//   : 1/sqrt(head_dim).
// Granite's attention.scale uses 1/d instead of 1/sqrt(d), which is
// mathematically IDENTICAL to a standard attention (1/sqrt(d)) whose Q was
// pre-scaled by attention.scale * sqrt(head_dim) == 1/sqrt(head_dim) -- exactly
// the existing rope_q_scale mechanism (rope_executor applies it after RoPE on
// every path that feeds attention/KV-write). We reuse that; no kernel changes.
// The other three scales are rejected unless identity (=1): Forge has no
// generic embedding/residual scaling, and silently mis-scaling would produce
// plausible-looking garbage. Logits use 1/logit_scale, so identity is 1 there
// as well. GenericEngine has no graph builder (create_graph_builder returns
// null for granite), so the imperative path below is the whole story.
ModelConfig parse_granite_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);

    const float embedding_scale =
        static_cast<float>(loader.get_metadata_float(arch + ".embedding_scale", 1.0));
    const float residual_scale =
        static_cast<float>(loader.get_metadata_float(arch + ".residual_scale", 1.0));
    const float logit_scale =
        static_cast<float>(loader.get_metadata_float(arch + ".logit_scale", 1.0));
    if (embedding_scale != 1.0f || residual_scale != 1.0f || logit_scale != 1.0f) {
        throw std::runtime_error(
            "granite: only identity embedding/residual/logit scales (=1) are supported; "
            "this checkpoint has embedding_scale=" +
            std::to_string(embedding_scale) + " residual_scale=" + std::to_string(residual_scale) +
            " logit_scale=" + std::to_string(logit_scale));
    }

    // attention.scale -> standard attention with a Gemma-style Q pre-scale.
    // llama.cpp: kq_scale = f_attention_scale > 0 ? f_attention_scale
    //                                          : 1/sqrt(head_dim).
    const float attention_scale =
        static_cast<float>(loader.get_metadata_float(arch + ".attention.scale", 0.0));
    if (attention_scale > 0.0f) {
        // Attention's own kq scale becomes attention_scale, i.e. the standard
        // 1/sqrt(head_dim) times (attention_scale * sqrt(head_dim)) applied to
        // Q. The transform is exact for ANY attention_scale: the kq product
        // QK is linear in Q, so pre-scaling Q by attention_scale*sqrt(head_dim)
        // reproduces kq_scale == attention_scale with the untouched kernels.
        cfg.rope_q_scale = attention_scale * std::sqrt(static_cast<float>(cfg.head_dim));
    }

    cfg.use_neox_rope = true;  // llama.cpp-converted weights: interleaved layout
    cfg.rope_type = RopeType::NeoX;
    cfg.ffn_type = FFNType::SiLUGated;
    return cfg;
}

// DFlash / DSPark: lightweight standalone drafter for speculative decoding.
// Decoder layers are plain GQA transformer blocks; the target model's token
// embedding and lm_head are shared, and the encoder fuses hidden states taken
// from the target layers listed in <arch>.target_layers.
ModelConfig parse_dflash_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);
    cfg.ffn_type = FFNType::SiLUGated;
    cfg.rope_type = RopeType::Standard;  // Qwen-style RoPE (no NeoX interleave)
    cfg.use_qk_norm = true;              // dflash carries attn_q_norm / attn_k_norm

    cfg.target_layers = loader.get_metadata_int_array(arch + ".target_layers", {});
    cfg.target_hidden_size =
        static_cast<int>(loader.get_metadata_int(arch + ".target_hidden_size", 0));
    cfg.parallel_drafting_token_id =
        static_cast<int>(loader.get_metadata_int(arch + ".parallel_drafting_token_id", -1));

    // Encoder input width = concatenated target features, one per extracted
    // layer (mirrors llama.cpp: n_embd_inp_enc = target_layers.size() * n_embd).
    if (!cfg.target_layers.empty()) {
        cfg.n_embd_inp_enc = static_cast<int>(cfg.target_layers.size()) * cfg.hidden_dim;
    } else {
        LOG_WARN("dflash: metadata '" + arch +
                 ".target_layers' missing; draft encoder input cannot be sized");
    }

    // iSWA (interleaved sliding window attention): a BOOL pattern marks which
    // draft layers use a sliding window of size `attention.sliding_window`
    // (the rest use full attention). Forge routes this via the KV-cache ring
    // buffer (see TransformerEngine::init_kv_cache), exactly like Gemma4.
    // Without populating these fields, n_swa stays 0 and every layer runs full
    // attention, diverging from the reference drafter (Qwen3.6-35B-A3B-DFlash:
    // window=4096, pattern=[1,1,1,1,1,0] -> 5 SWA + 1 full layer).
    cfg.n_swa = static_cast<int>(loader.get_metadata_int(arch + ".attention.sliding_window", 0));
    auto swa_pattern =
        loader.get_metadata_int_array(arch + ".attention.sliding_window_pattern", {});
    cfg.swa_layers.resize(cfg.num_layers, 0);
    for (size_t i = 0; i < swa_pattern.size() && i < (size_t)cfg.num_layers; ++i) {
        cfg.swa_layers[i] = static_cast<int>(swa_pattern[i]);
    }

    // ---- DFlash2 metadata (llama.cpp PR #27342) ----
    // All five keys are optional; the model is treated as DFlash2 only when the
    // GGUF actually carries the selector weights (dflash_selector_top_k > 0).
    cfg.dflash_block_size = static_cast<int>(loader.get_metadata_int(arch + ".block_size", 0));
    cfg.dflash_conv_kernel_size =
        static_cast<int>(loader.get_metadata_int(arch + ".conv_kernel_size", 0));
    cfg.dflash_conv_group_size =
        static_cast<int>(loader.get_metadata_int(arch + ".conv_group_size", 0));
    cfg.dflash_selector_rank =
        static_cast<int>(loader.get_metadata_int(arch + ".selector_rank", 0));
    cfg.dflash_selector_top_k =
        static_cast<int>(loader.get_metadata_int(arch + ".selector_top_k", 0));
    cfg.sample_from_anchor = loader.get_metadata_int(arch + ".sample_from_anchor", 0) != 0;

    // DSpark truncated candidate re-ranking (vLLM dspark_draft_topk / apply_bias_gathered).
    // When unset the checkpoint uses the full-vocab markov bias (topk == 0).
    cfg.dspark_markov_top_k = static_cast<int>(loader.get_metadata_int("dspark_draft_topk", 0));
    if (cfg.dspark_markov_top_k == 0)
        cfg.dspark_markov_top_k =
            static_cast<int>(loader.get_metadata_int(arch + ".draft_topk", 0));
    // Confidence-head adaptive draft truncation threshold (forge-side knob; the
    // checkpoint does not carry it, vLLM defaults to a fixed sigmoid + budget).
    cfg.dspark_confidence_threshold =
        static_cast<float>(loader.get_metadata_float(arch + ".confidence_threshold", 0.5));

    // 部分 RoPE (partial rope): Qwen3 系 DFlash 转换器把旋转维度写成
    // rope.dimension_sections (mrope 四段布局, [64,0,0,0] = 仅旋转前 64 维,
    // 第 4 段为不旋转的透传维)。漏解析时 rot_dim 回退 head_dim=128, 位置编码
    // 与训练不符, 直接摧毁 drafter 接受率。
    auto rope_sections = loader.get_metadata_int_array(arch + ".rope.dimension_sections", {});
    if (!rope_sections.empty()) {
        for (size_t i = 0; i < rope_sections.size() && i < 4; ++i) {
            cfg.rope_dimension_sections[i] = rope_sections[i];
        }
        if (cfg.rope_dimension_count <= 0)
            cfg.rope_dimension_count = rope_sections[0] + rope_sections[1] + rope_sections[2];
    }
    if (cfg.rope_dimension_count <= 0) {
        cfg.rope_dimension_count =
            static_cast<int>(loader.get_metadata_int(arch + ".rope.dimension_count", 0));
    }

    // Target logits fed to the DFlash2 selector go through the target's output
    // transforms: logit_scale scaling + final_logit_softcapping tanh cap.
    cfg.f_logit_scale = static_cast<float>(loader.get_metadata_float(arch + ".logit_scale", 0.0));
    cfg.f_final_logit_softcapping =
        static_cast<float>(loader.get_metadata_float(arch + ".final_logit_softcapping", 0.0));

    return cfg;
}

ModelConfig parse_mistral_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);
    cfg.use_neox_rope = true;
    cfg.rope_type = RopeType::NeoX;
    cfg.ffn_type = FFNType::SiLUGated;
    return cfg;
}

// Ministral 3 (llama.cpp `mistral3` arch; text-only checkpoint): llama-shaped
// dense GQA stack -- 26 layers, hidden 3072, 32 heads / 8 KV heads, head_dim 128
// (Q/O are 4096-wide, so head_dim must come from attention.key_length), SwiGLU
// FFN 9216, RMSNorm, tied lm_head (the GGUF carries no output.weight).
//
// YaRN: rope.scaling = {type: yarn, factor: 16, orig_ctx: 16384, beta_fast: 32,
// beta_slow: 1, log_multiplier: 1}. llama.cpp blends the interpolated
// frequencies at EVERY position, so the per-dim table has to be reproduced;
// GenericEngine::init_weights synthesizes it into the Proportional rope path.
// ggml folds mscale = 1 + 0.1*ln(factor) into cos/sin (i.e. both Q and K);
// this path rotates with Q scaling only, so rope_q_scale carries mscale^2.
//
// attention.temperature_scale (0.1) is the long-context attention temperature
// whose floor is original_context_length (16k) -- inactive for normal prompts.
ModelConfig parse_mistral3_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);
    // GGUF stores Q/K in llama.cpp's NORMAL (interleaved) layout: keep the
    // load-time half-split permutation that use_neox_rope triggers.
    cfg.use_neox_rope = true;
    cfg.rope_type = RopeType::NeoX;
    cfg.ffn_type = FFNType::SiLUGated;
    cfg.tie_embeddings = true;
    cfg.rope_dimension_count =
        static_cast<int>(loader.get_metadata_int(arch + ".rope.dimension_count", 0));

    const std::string scaling_type = loader.get_metadata_str(arch + ".rope.scaling.type", "");
    const double factor = loader.get_metadata_float(arch + ".rope.scaling.factor", 0.0);
    if (scaling_type == "yarn" && factor > 1.0) {
        const float f = static_cast<float>(factor);
        cfg.rope_yarn_enabled = true;
        cfg.rope_yarn_freq_scale = 1.0f / f;
        cfg.rope_yarn_orig_ctx = static_cast<int>(
            loader.get_metadata_int(arch + ".rope.scaling.original_context_length", 0));
        cfg.rope_yarn_beta_fast = static_cast<float>(
            loader.get_metadata_float(arch + ".rope.scaling.yarn_beta_fast", 32.0));
        cfg.rope_yarn_beta_slow = static_cast<float>(
            loader.get_metadata_float(arch + ".rope.scaling.yarn_beta_slow", 1.0));
        cfg.rope_yarn_log_mul = static_cast<float>(
            loader.get_metadata_float(arch + ".rope.scaling.yarn_log_multiplier", 1.0));
        cfg.rope_yarn_ext_factor = 1.0f;
        // llama-context.cpp: with rope_yarn_log_mul == 1 the two get_mscale()
        // terms cancel, so yarn_attn_factor == 1; ggml's rope_yarn() then uses
        // mscale = 1 + 0.1*ln(1/freq_scale) == 1 + 0.1*ln(factor).
        cfg.rope_yarn_attn_factor = 1.0f;
        const float mscale = 1.0f + 0.1f * std::log(f);
        cfg.rope_q_scale = mscale * mscale;
        cfg.rope_type = RopeType::Proportional;  // half-split + per-dim factors
        LOG_INFO("mistral3: YaRN enabled (factor " + std::to_string(f) + ", freq_scale " +
                 std::to_string(cfg.rope_yarn_freq_scale) + ", orig_ctx " +
                 std::to_string(cfg.rope_yarn_orig_ctx) + ", mscale " +
                 std::to_string(mscale) + ")");
    }
    return cfg;
}

ModelConfig parse_qwen_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);
    cfg.tie_embeddings = true;
    cfg.ffn_type = FFNType::SiLUGated;
    return cfg;
}

ModelConfig parse_qwen2_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);
    cfg.tie_embeddings = true;
    cfg.ffn_type = FFNType::SiLUGated;
    return cfg;
}

// Nanbeige4.3: llama.cpp-style dense GQA stack (RMSNorm + llama RoPE +
// SiLU-gated FFN) with a looped block: the 22 stored decoder blocks are visited
// twice. Its GGUF metadata omits attention.key_length and feed_forward_length,
// and its head_dim (128) is not hidden_dim/num_heads (64), so derive geometry
// from tensor shapes / rope.dimension_count.
ModelConfig parse_nanbeige_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);

    const int rope_dim =
        static_cast<int>(loader.get_metadata_int(arch + ".rope.dimension_count", 0));
    auto q_shape = loader.get_tensor_shape("blk.0.attn_q.weight");
    if (q_shape.size() >= 2 && cfg.num_heads > 0)
        cfg.head_dim = static_cast<int>(q_shape[0]) / cfg.num_heads;
    else if (rope_dim > 0)
        cfg.head_dim = rope_dim;
    if (cfg.head_dim <= 0 && rope_dim > 0)
        cfg.head_dim = rope_dim;

    auto gate_shape = loader.get_tensor_shape("blk.0.ffn_gate.weight");
    if (gate_shape.size() >= 2)
        cfg.intermediate_dim = static_cast<int>(gate_shape[0]);

    // Nanbeige 3B re-enters its whole stored block stack. The presence of
    // skip_loop_final_norm identifies the looped GGUF variant.
    const int skip_final_norm =
        static_cast<int>(loader.get_metadata_int(arch + ".skip_loop_final_norm", -1));
    if (skip_final_norm >= 0 && cfg.num_layers > 0) {
        int loops = static_cast<int>(loader.get_metadata_int(arch + ".num_loops", 2));
        if (loops < 2)
            loops = 2;
        cfg.loop_start = 0;
        cfg.loop_end = cfg.num_layers;
        cfg.loop_count = loops;
        cfg.loop_shift = cfg.num_layers;
        cfg.loop_final_norm = (skip_final_norm == 0);
        cfg.num_layers *= loops;
    }

    cfg.tie_embeddings = false;  // output.weight is present and independent.
    cfg.use_neox_rope = false;   // llama.cpp-style Standard (interleaved) RoPE.
    cfg.rope_type = RopeType::Standard;
    cfg.ffn_type = FFNType::SiLUGated;
    return cfg;
}

ModelConfig parse_qwen3vl_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);
    cfg.tie_embeddings = true;
    cfg.use_mrope = true;
    cfg.rope_type = RopeType::MRoPE;
    cfg.use_qk_norm = true;
    cfg.ffn_type = FFNType::SiLUGated;

    cfg.rope_dimension_count =
        static_cast<int>(loader.get_metadata_int(arch + ".rope.dimension_count", 0));
    if (cfg.rope_dimension_count <= 0) {
        cfg.rope_dimension_count = cfg.head_dim;
    }
    auto sections = loader.get_metadata_int_array(arch + ".rope.dimension_sections", {});
    if (!sections.empty()) {
        for (size_t i = 0; i < sections.size() && i < 4; ++i) {
            cfg.rope_dimension_sections[i] = sections[i];
        }
    }
    return cfg;
}

ModelConfig parse_qwen3tts_config(ModelLoader& loader, const std::string& arch) {
    // Qwen3-TTS text decoder: a qwen3-shaped GQA stack (per-head QK-norm +
    // MRoPE + SiLU-gated FFN) that emits codec tokens instead of text. Same
    // graph family as qwen3vl, with three differences handled here:
    //   1. output.weight is a real tensor in the file (not tied embeddings) --
    //      its logits select the first codec token (codec_0 region).
    //   2. MRoPE sections [24,20,20,0] are counted in *pairs* (128/2), so the
    //      full 128-dim head is rotated; rope_dimension_count is head_dim.
    //      Measured against llama.cpp: rotating only the 64-dim section sum
    //      leaves the last-token hidden state at cos 0.9905 vs 0.999997.
    //   3. tokenizer.ggml.suppress_tokens masks everything outside the codec
    //      region so plain sampling can only emit codec tokens.
    auto cfg = parse_common_gguf_config(loader, arch);
    cfg.use_mrope = true;
    cfg.rope_type = RopeType::MRoPE;
    cfg.use_qk_norm = true;
    cfg.ffn_type = FFNType::SiLUGated;
    cfg.tie_embeddings = false;  // output.weight present in the GGUF

    cfg.rope_dimension_count =
        static_cast<int>(loader.get_metadata_int(arch + ".rope.dimension_count", 0));
    if (cfg.rope_dimension_count <= 0) {
        cfg.rope_dimension_count = cfg.head_dim;
    }
    auto sections = loader.get_metadata_int_array(arch + ".rope.dimension_sections", {});
    if (!sections.empty()) {
        for (size_t i = 0; i < sections.size() && i < 4; ++i) {
            cfg.rope_dimension_sections[i] = sections[i];
        }
    }
    // Suppression list lives under the tokenizer key; ids are vocab-absolute
    // (the engine's full-vocab logits use the same space).
    cfg.suppress_tokens = loader.get_metadata_int_array("tokenizer.ggml.suppress_tokens", {});
    return cfg;
}

// GLM-4.6V (llama.cpp `glm4` arch; text-only GGUF, no mmproj).
//
// Dense GQA stack with three deviations from a plain llama block
// (llama.cpp src/models/glm4.cpp):
//   1. Sandwich norms: an extra RMSNorm on the attention output
//      (post_attention_norm) applied BEFORE the residual add, and one on the
//      FFN output (post_ffw_norm) before its residual add.
//   2. q/k/v biases (attn_q/k/v.bias) -- loaded by model.cpp into bq/bk/bv,
//      consumed by AttentionExecutor::project_qkv.
//   3. Fused FFN up projection: a single `ffn_up` tensor of [2*n_ff, n_embd]
//      holding gate rows first and up rows second (llama.cpp feeds it to
//      ggml_swiglu, which computes silu(first half) * second half). model.cpp
//      splits it into the canonical gate_proj/up_proj pair.
//
// RoPE: MRoPE with partial rotation. The GGUF stores rope.dimension_count = 64
// (half of head_dim) and dimension_sections = [8,12,12,0]; for text-only
// inference all three axes share the token position, so the MRoPE kernel
// degenerates to split-half rotation over the first 64 dims. The GLM converter
// already permutes Q/K rows into that split-half (NeoX) layout for the rotary
// part, so use_neox_rope must stay FALSE (no load-time permutation).
ModelConfig parse_glm4_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);
    cfg.ffn_type = FFNType::SiLUGated;
    cfg.tie_embeddings = false;  // output.weight is a real (untied) tensor
    cfg.has_post_attention_norm = true;
    cfg.has_post_ffn_norm = true;

    cfg.use_mrope = true;
    cfg.rope_type = RopeType::MRoPE;
    cfg.rope_dimension_count =
        static_cast<int>(loader.get_metadata_int(arch + ".rope.dimension_count", 0));
    if (cfg.rope_dimension_count <= 0)
        cfg.rope_dimension_count = cfg.head_dim;
    auto sections = loader.get_metadata_int_array(arch + ".rope.dimension_sections", {});
    for (size_t i = 0; i < sections.size() && i < 4; ++i) {
        cfg.rope_dimension_sections[i] = sections[i];
    }
    return cfg;
}

ModelConfig parse_yi_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);
    cfg.use_neox_rope = true;
    cfg.rope_type = RopeType::NeoX;
    cfg.ffn_type = FFNType::SiLUGated;
    return cfg;
}

ModelConfig parse_deepseek_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);
    cfg.ffn_type = FFNType::SiLUGated;
    return cfg;
}

ModelConfig parse_deepseek_v2_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);
    cfg.kv_lora_rank = static_cast<int>(loader.get_metadata_int(arch + ".kv_lora_rank", 0));
    cfg.q_lora_rank = static_cast<int>(loader.get_metadata_int(arch + ".q_lora_rank", 0));
    cfg.use_mla = (cfg.kv_lora_rank > 0);
    cfg.n_routed_experts = static_cast<int>(loader.get_metadata_int(arch + ".n_routed_experts", 0));
    cfg.n_shared_experts = static_cast<int>(loader.get_metadata_int(arch + ".n_shared_experts", 0));
    cfg.num_expert_per_tok =
        static_cast<int>(loader.get_metadata_int(arch + ".num_expert_per_tok", 0));
    if (cfg.kv_lora_rank > 0) {
        cfg.num_kv_heads = 1;
        cfg.head_dim = cfg.kv_lora_rank;
    }
    return cfg;
}

ModelConfig parse_deepseek_v3_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);
    cfg.kv_lora_rank = static_cast<int>(loader.get_metadata_int(arch + ".kv_lora_rank", 0));
    cfg.q_lora_rank = static_cast<int>(loader.get_metadata_int(arch + ".q_lora_rank", 0));
    cfg.use_mla = (cfg.kv_lora_rank > 0);
    cfg.n_routed_experts = static_cast<int>(loader.get_metadata_int(arch + ".n_routed_experts", 0));
    cfg.n_shared_experts = static_cast<int>(loader.get_metadata_int(arch + ".n_shared_experts", 0));
    cfg.num_expert_per_tok =
        static_cast<int>(loader.get_metadata_int(arch + ".num_expert_per_tok", 0));
    if (cfg.kv_lora_rank > 0) {
        cfg.num_kv_heads = 1;
        cfg.head_dim = cfg.kv_lora_rank;
    }
    return cfg;
}

ModelConfig parse_qwen35_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);
    cfg.tie_embeddings = true;
    cfg.use_ssm = true;
    // DeepSeek-MTP style trailing nextn block(s): blk.{N}.* carries a full
    // decoder layer plus nextn.{eh_proj,enorm,hnorm,...}. Exclude from trunk.
    cfg.n_nextn_layers =
        static_cast<int>(loader.get_metadata_int(arch + ".nextn_predict_layers", 0));
    if (cfg.n_nextn_layers > 0 && cfg.num_layers > cfg.n_nextn_layers) {
        LOG_INFO("qwen35: " + std::to_string(cfg.n_nextn_layers) +
                 " nextn MTP layer(s) present; trunk layers = " +
                 std::to_string(cfg.num_layers - cfg.n_nextn_layers));
        cfg.num_layers -= cfg.n_nextn_layers;
    } else {
        cfg.n_nextn_layers = 0;
    }
    cfg.ssm_group_count = static_cast<int>(loader.get_metadata_int(arch + ".ssm.group_count", 0));
    cfg.ssm_time_step_rank =
        static_cast<int>(loader.get_metadata_int(arch + ".ssm.time_step_rank", 0));
    cfg.ssm_inner_size = static_cast<int>(loader.get_metadata_int(arch + ".ssm.inner_size", 0));
    cfg.ssm_state_size = static_cast<int>(loader.get_metadata_int(arch + ".ssm.state_size", 0));
    cfg.ssm_conv_kernel = static_cast<int>(loader.get_metadata_int(arch + ".ssm.conv_kernel", 0));
    cfg.full_attention_interval =
        static_cast<int>(loader.get_metadata_int(arch + ".full_attention_interval", 0));

    cfg.rope_dimension_count =
        static_cast<int>(loader.get_metadata_int(arch + ".rope.dimension_count", 0));
    auto sections = loader.get_metadata_int_array(arch + ".rope.dimension_sections", {});
    if (!sections.empty() && cfg.rope_dimension_count > 0) {
        cfg.use_mrope = true;
        for (size_t i = 0; i < sections.size() && i < 4; ++i) {
            cfg.rope_dimension_sections[i] = sections[i];
        }
    }
    return cfg;
}

// ============================================================================
// Qwen4-EXP (Qwen4 35B A3B GSQ-RCO): hybrid GDN / full-attention trunk with
// 4-stream low-rank mHC, softmax top-k MoE, an indexer head and one PLE
// (n-gram) layer. Closely related to qwen35 (same GDN + gated Q + MRoPE + MTP
// conventions) plus qwen4exp-specific hc/indexer/ple metadata.
// ============================================================================
ModelConfig parse_qwen4exp_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);
    cfg.tie_embeddings = false;  // separate output.weight
    cfg.use_ssm = true;
    cfg.use_qk_norm = true;
    cfg.gdn_sigmoid_output_gate = true;
    cfg.ffn_type = FFNType::MoE;
    cfg.ffn_activation = ActivationType::SiLU_GELU;

    // MTP: the trailing blk.{N} block is a nextn head, not a trunk layer.
    cfg.n_nextn_layers =
        static_cast<int>(loader.get_metadata_int(arch + ".nextn_predict_layers", 0));
    const int n_layer_all = cfg.num_layers;
    if (cfg.n_nextn_layers > 0 && cfg.num_layers > cfg.n_nextn_layers)
        cfg.num_layers -= cfg.n_nextn_layers;
    else
        cfg.n_nextn_layers = 0;

    // GDN / linear-attention geometry (identical metadata to qwen35).
    cfg.ssm_group_count = static_cast<int>(loader.get_metadata_int(arch + ".ssm.group_count", 0));
    cfg.ssm_time_step_rank =
        static_cast<int>(loader.get_metadata_int(arch + ".ssm.time_step_rank", 0));
    cfg.ssm_inner_size = static_cast<int>(loader.get_metadata_int(arch + ".ssm.inner_size", 0));
    cfg.ssm_state_size = static_cast<int>(loader.get_metadata_int(arch + ".ssm.state_size", 0));
    cfg.ssm_conv_kernel = static_cast<int>(loader.get_metadata_int(arch + ".ssm.conv_kernel", 0));
    cfg.full_attention_interval =
        static_cast<int>(loader.get_metadata_int(arch + ".full_attention_interval", 0));

    // Per-layer recurrent flag (1 = GDN, 0 = full attention), covering every
    // stored block (trunk + MTP).
    cfg.recurrent_layers = loader.get_metadata_int_array(arch + ".attention.recurrent_layers", {});
    if (static_cast<int>(cfg.recurrent_layers.size()) < n_layer_all) {
        cfg.recurrent_layers.assign(n_layer_all, 1);
        for (int i = 0; i < cfg.num_layers; ++i) {
            cfg.recurrent_layers[i] =
                (cfg.full_attention_interval > 0 && (i + 1) % cfg.full_attention_interval == 0) ? 0
                                                                                                : 1;
        }
        for (int i = cfg.num_layers; i < n_layer_all; ++i)
            cfg.recurrent_layers[i] = 0;
    }

    // MRoPE (dimension_count = 64, sections [11,11,10,0]).
    cfg.rope_dimension_count =
        static_cast<int>(loader.get_metadata_int(arch + ".rope.dimension_count", 0));
    auto sections = loader.get_metadata_int_array(arch + ".rope.dimension_sections", {});
    if (!sections.empty() && cfg.rope_dimension_count > 0) {
        cfg.use_mrope = true;
        for (size_t i = 0; i < sections.size() && i < 4; ++i)
            cfg.rope_dimension_sections[i] = sections[i];
    }

    // MoE: softmax router, top-8 of 256, one SiLU shared expert.
    cfg.n_expert = static_cast<int>(loader.get_metadata_int(arch + ".expert_count", 0));
    cfg.n_expert_used = static_cast<int>(loader.get_metadata_int(arch + ".expert_used_count", 0));
    cfg.n_ff_exp =
        static_cast<int>(loader.get_metadata_int(arch + ".expert_feed_forward_length", 0));
    cfg.expert_feed_forward_length = cfg.n_ff_exp;
    cfg.expert_shared_feed_forward_length =
        static_cast<int>(loader.get_metadata_int(arch + ".expert_shared_feed_forward_length", 0));
    if (cfg.expert_shared_feed_forward_length == 0)
        cfg.expert_shared_feed_forward_length = cfg.n_ff_exp;
    cfg.expert_shared_count = 1;
    cfg.moe_gating_func = 1;  // softmax (no expert_gating_func metadata)
    cfg.leading_dense_block_count = 0;
    if (cfg.n_ff_exp > 0)
        cfg.intermediate_dim = cfg.expert_shared_feed_forward_length;

    // Low-rank hyper-connections (4 residual streams).
    cfg.hc_count = static_cast<int>(loader.get_metadata_int(arch + ".hyper_connection.count", 0));
    cfg.hc_low_rank =
        static_cast<int>(loader.get_metadata_int(arch + ".hyper_connection.low_rank", 0));

    // Sparse-attention indexer.
    cfg.indexer_head_count =
        static_cast<int>(loader.get_metadata_int(arch + ".attention.indexer.head_count", 0));
    cfg.indexer_key_length =
        static_cast<int>(loader.get_metadata_int(arch + ".attention.indexer.key_length", 0));
    cfg.indexer_top_k =
        static_cast<int>(loader.get_metadata_int(arch + ".attention.indexer.top_k", 0));

    // Per-layer n-gram embedding (PLE).
    cfg.ple_embedding_length =
        static_cast<int>(loader.get_metadata_int(arch + ".embedding_length_per_layer_input", 0));
    cfg.ple_ngram_size = static_cast<int>(loader.get_metadata_int(arch + ".ple.ngram_size", 0));
    cfg.ple_heads_per_ngram =
        static_cast<int>(loader.get_metadata_int(arch + ".ple.heads_per_ngram", 0));
    cfg.ple_conv_kernel = static_cast<int>(loader.get_metadata_int(arch + ".ple.conv_kernel", 0));
    cfg.ple_layers = loader.get_metadata_int_array(arch + ".ple.layers", {});
    cfg.ple_eos_token_id =
        static_cast<int>(loader.get_metadata_int(arch + ".ple.eos_token_id", -1));
    cfg.ple_image_token_id =
        static_cast<int>(loader.get_metadata_int(arch + ".ple.image_token_id", -1));
    // These are UINT64 arrays in the GGUF (values exceed int32: the multipliers
    // are ~2e13), so they need the int64 getter.
    if (auto* gguf = dynamic_cast<GgufModel*>(&loader)) {
        cfg.ple_head_offsets = gguf->get_metadata_int64_array(arch + ".ple.head_offsets", {});
        cfg.ple_head_vocab_sizes =
            gguf->get_metadata_int64_array(arch + ".ple.head_vocab_sizes", {});
        cfg.ple_layer_multipliers =
            gguf->get_metadata_int64_array(arch + ".ple.layer_multipliers", {});
    }

    LOG_INFO(
        "qwen4exp: trunk=" + std::to_string(cfg.num_layers) +
        " mtp=" + std::to_string(cfg.n_nextn_layers) + " hidden=" + std::to_string(cfg.hidden_dim) +
        " expert=" + std::to_string(cfg.n_expert) + "x" + std::to_string(cfg.n_ff_exp) +
        " used=" + std::to_string(cfg.n_expert_used) + " hc=" + std::to_string(cfg.hc_count) + "/" +
        std::to_string(cfg.hc_low_rank) + " indexer=" + std::to_string(cfg.indexer_head_count) +
        "x" + std::to_string(cfg.indexer_key_length) + "@" + std::to_string(cfg.indexer_top_k) +
        " ple_layers=" + std::to_string(cfg.ple_layers.size()));
    return cfg;
}

// ============================================================================
// Aion (Aion-1.0-Instruct, Microsoft Edge on-device model):
// dense GQA transformer with QK-norm, YaRN RoPE scaling and sliding-window
// attention. Standard llama/qwen-style block layout (attn_q/k/v/output +
// attn_norm/ffn_norm + ffn_gate/up/down), no custom kernels needed.
// ============================================================================
ModelConfig parse_aion_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);
    cfg.use_neox_rope = true;
    cfg.rope_type = RopeType::NeoX;
    cfg.ffn_type = FFNType::SiLUGated;
    cfg.ffn_activation = ActivationType::SiLU_GELU;
    cfg.tie_embeddings = false;
    cfg.use_qk_norm = true;  // blk.*.attn_q_norm / attn_k_norm

    // Sliding window: pattern array marks which layers use SWA (1) vs full (0).
    cfg.n_swa = static_cast<int>(loader.get_metadata_int(arch + ".attention.sliding_window", 0));
    auto swa_pattern =
        loader.get_metadata_int_array(arch + ".attention.sliding_window_pattern", {});
    cfg.swa_layers.assign(cfg.num_layers, 0);
    if (!swa_pattern.empty()) {
        for (size_t i = 0; i < swa_pattern.size() && i < (size_t)cfg.num_layers; ++i)
            cfg.swa_layers[i] = static_cast<int>(swa_pattern[i]);
    } else if (cfg.n_swa > 0) {
        cfg.swa_layers.assign(cfg.num_layers, 1);
    }

    // Head geometry: key_length/value_length = 128, separate SWA rope base.
    cfg.head_dim_swa = cfg.head_dim;
    cfg.num_heads_swa = cfg.num_heads;
    cfg.num_kv_heads_swa = cfg.num_kv_heads;
    cfg.rope_theta_swa =
        static_cast<float>(loader.get_metadata_float(arch + ".rope.freq_base_swa", cfg.rope_theta));
    cfg.rope_dim_count = cfg.head_dim;
    cfg.rope_dim_count_swa = cfg.head_dim;

    // YaRN scaling applies to every layer (llama.cpp applies it at all positions).
    const double yarn_factor = loader.get_metadata_float(arch + ".rope.scaling.factor", 0.0);
    if (yarn_factor > 0.0) {
        const float factor = static_cast<float>(yarn_factor);
        cfg.rope_yarn_enabled = true;
        cfg.rope_yarn_freq_scale = 1.0f / factor;
        cfg.rope_yarn_orig_ctx = static_cast<int>(
            loader.get_metadata_int(arch + ".rope.scaling.original_context_length", 2048));
        cfg.rope_yarn_ext_factor = 1.0f;
        cfg.rope_yarn_attn_factor =
            static_cast<float>(loader.get_metadata_float(arch + ".rope.scaling.attn_factor", 1.0f));
        cfg.rope_yarn_beta_fast = static_cast<float>(
            loader.get_metadata_float(arch + ".rope.scaling.yarn_beta_fast", 32.0f));
        cfg.rope_yarn_beta_slow = static_cast<float>(
            loader.get_metadata_float(arch + ".rope.scaling.yarn_beta_slow", 1.0f));
        cfg.rope_yarn_log_mul = static_cast<float>(
            loader.get_metadata_float(arch + ".rope.scaling.yarn_log_multiplier", 0.0f));
        cfg.rope_dimension_count = cfg.head_dim;
    }

    LOG_INFO("aion: layers=" + std::to_string(cfg.num_layers) + " hidden=" +
             std::to_string(cfg.hidden_dim) + " heads=" + std::to_string(cfg.num_heads) + "/" +
             std::to_string(cfg.num_kv_heads) + " n_swa=" + std::to_string(cfg.n_swa));
    return cfg;
}

// ============================================================================
// SenseNova-Loop: looped decoder block + two-stream mHC + hybrid GDN/full attn.
// 32 stored blocks, 56 executed (layers [4,28) re-entered twice with shared
// weights). Closely related to qwen35 (same GDN + QK-norm + MRoPE + MTP), plus
// a two-stream manifold-constrained hyper-connection router on looped layers.
// ============================================================================
ModelConfig parse_sensenova_loop_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);
    cfg.tie_embeddings = true;
    cfg.use_ssm = true;

    // MTP: trailing nextn block is a decoder layer + nextn glue, not a trunk layer.
    cfg.n_nextn_layers =
        static_cast<int>(loader.get_metadata_int(arch + ".nextn_predict_layers", 0));
    const int n_layer_all = cfg.num_layers;
    if (cfg.n_nextn_layers > 0 && cfg.num_layers > cfg.n_nextn_layers)
        cfg.num_layers -= cfg.n_nextn_layers;
    else
        cfg.n_nextn_layers = 0;

    // GDN / linear-attention dimensions.
    cfg.ssm_group_count = static_cast<int>(loader.get_metadata_int(arch + ".ssm.group_count", 0));
    cfg.ssm_time_step_rank =
        static_cast<int>(loader.get_metadata_int(arch + ".ssm.time_step_rank", 0));
    cfg.ssm_inner_size = static_cast<int>(loader.get_metadata_int(arch + ".ssm.inner_size", 0));
    cfg.ssm_state_size = static_cast<int>(loader.get_metadata_int(arch + ".ssm.state_size", 0));
    cfg.ssm_conv_kernel = static_cast<int>(loader.get_metadata_int(arch + ".ssm.conv_kernel", 0));
    cfg.full_attention_interval =
        static_cast<int>(loader.get_metadata_int(arch + ".full_attention_interval", 4));

    // Per-layer recurrent flag (1 = GDN, 0 = full). Covers all stored blocks.
    cfg.recurrent_layers = loader.get_metadata_int_array(arch + ".attention.recurrent_layers", {});
    // Fallback derives from the interval: layer i is full when (i+1)%interval==0.
    if (static_cast<int>(cfg.recurrent_layers.size()) < n_layer_all) {
        cfg.recurrent_layers.assign(n_layer_all, 1);
        for (int i = 0; i < cfg.num_layers; ++i)
            cfg.recurrent_layers[i] =
                (cfg.full_attention_interval > 0 && (i + 1) % cfg.full_attention_interval == 0) ? 0
                                                                                                : 1;
        for (int i = cfg.num_layers; i < n_layer_all; ++i)
            cfg.recurrent_layers[i] = 0;  // MTP block is full-attention
    }

    // MRoPE sections.
    cfg.rope_dimension_count =
        static_cast<int>(loader.get_metadata_int(arch + ".rope.dimension_count", 0));
    auto sections = loader.get_metadata_int_array(arch + ".rope.dimension_sections", {});
    if (!sections.empty() && cfg.rope_dimension_count > 0) {
        cfg.use_mrope = true;
        for (size_t i = 0; i < sections.size() && i < 4; ++i)
            cfg.rope_dimension_sections[i] = sections[i];
    }

    // YaRN scaling (full-attention layers).
    const double yarn_factor = loader.get_metadata_float(arch + ".rope.scaling.factor", 0.0);
    if (yarn_factor > 0.0) {
        const float factor = static_cast<float>(yarn_factor);
        cfg.rope_yarn_enabled = true;
        cfg.rope_yarn_freq_scale = 1.0f / factor;
        cfg.rope_yarn_orig_ctx = static_cast<int>(
            loader.get_metadata_int(arch + ".rope.scaling.original_context_length", 0));
        cfg.rope_yarn_ext_factor = 1.0f;
        cfg.rope_yarn_attn_factor =
            static_cast<float>(loader.get_metadata_float(arch + ".rope.scaling.attn_factor", 1.0));
        cfg.rope_yarn_beta_fast = static_cast<float>(
            loader.get_metadata_float(arch + ".rope.scaling.yarn_beta_fast", 32.0));
        cfg.rope_yarn_beta_slow = static_cast<float>(
            loader.get_metadata_float(arch + ".rope.scaling.yarn_beta_slow", 1.0));
        // SenseNova uses MRoPE with dimension_count=64 (sections [11,11,10,0]
        // => 32 rotation pairs). Do NOT overwrite it with head_dim=256; only
        // the first 64 dims rotate and the rest pass through unchanged.
        if (arch != "sensenova_loop")
            cfg.rope_dimension_count = cfg.head_dim;
    }

    // Loop + mHC.
    cfg.loop_start = static_cast<int>(loader.get_metadata_int(arch + ".loop.start", 0));
    cfg.loop_end = static_cast<int>(loader.get_metadata_int(arch + ".loop.end", 0));
    cfg.loop_count = static_cast<int>(loader.get_metadata_int(arch + ".loop.count", 1));
    cfg.mhc_streams = static_cast<int>(loader.get_metadata_int(arch + ".mhc.streams", 0));
    cfg.mhc_iterations = static_cast<int>(loader.get_metadata_int(arch + ".mhc.iterations", 20));
    cfg.mhc_pre_scale = static_cast<float>(loader.get_metadata_float(arch + ".mhc.pre_scale", 1.0));
    cfg.mhc_fixed_identity = loader.get_metadata_int(arch + ".mhc.fixed_identity", 0) != 0;
    cfg.mhc_layer_kinds = loader.get_metadata_int_array(arch + ".mhc.layer_kinds", {});

    const int mhc_start =
        static_cast<int>(loader.get_metadata_int(arch + ".mhc.start", cfg.loop_start));
    const int mhc_end = static_cast<int>(loader.get_metadata_int(arch + ".mhc.end", cfg.loop_end));

    // Derive loop shift: the block [loop_start, loop_end) is stored once and
    // re-entered `loop_count` times. The second visit begins at loop_start+shift.
    cfg.loop_shift =
        (cfg.loop_count > 1 && cfg.loop_end > cfg.loop_start) ? (cfg.loop_end - cfg.loop_start) : 0;

    // Derive mHC layer kinds exactly like the official converter
    // (conversion/sensenova.py execution_plan + mhc_kinds), keyed by *execution*
    // layer index. Kinds: 0 none, 1 enter streams, 2 leave streams, 3 both,
    // 4 plain router (inside, neither enter nor leave).
    if (static_cast<int>(cfg.mhc_layer_kinds.size()) < n_layer_all && cfg.mhc_streams > 0) {
        // execution plan: layers[0,loop_start) + loop block * count + [loop_end,n_phys)
        // block_count is the number of *virtual* decoder blocks (loop expanded).
        // Recover the physical layer count by removing the extra loop visits.
        int n_phys = n_layer_all - cfg.n_nextn_layers;
        if (cfg.loop_count > 1 && cfg.loop_end > cfg.loop_start)
            n_phys -= (cfg.loop_count - 1) * (cfg.loop_end - cfg.loop_start);
        std::vector<int> plan;
        for (int i = 0; i < cfg.loop_start; ++i)
            plan.push_back(i);
        for (int c = 0; c < cfg.loop_count; ++c)
            for (int i = cfg.loop_start; i < cfg.loop_end; ++i)
                plan.push_back(i);
        for (int i = cfg.loop_end; i < n_phys; ++i)
            plan.push_back(i);

        auto inside = [&](int p) { return p >= mhc_start && p < mhc_end; };
        cfg.mhc_layer_kinds.assign(plan.size(), 0);
        for (size_t v = 0; v < plan.size(); ++v) {
            const int p = plan[v];
            if (!inside(p))
                continue;
            const int prev_p = (v > 0) ? plan[v - 1] : -1;
            const int next_p = (v + 1 < plan.size()) ? plan[v + 1] : -1;
            const bool enters = !inside(prev_p) || p <= prev_p;
            const bool leaves = !inside(next_p) || next_p <= p;
            cfg.mhc_layer_kinds[v] = (enters && leaves) ? 3 : enters ? 1 : leaves ? 2 : 4;
        }
        // MTP layers (trailing) get kind 0.
        while ((int)cfg.mhc_layer_kinds.size() < n_layer_all)
            cfg.mhc_layer_kinds.push_back(0);
    }

    LOG_INFO("sensenova_loop: trunk=" + std::to_string(cfg.num_layers) +
             " mtp=" + std::to_string(cfg.n_nextn_layers) + " loop=[" +
             std::to_string(cfg.loop_start) + "," + std::to_string(cfg.loop_end) + ")x" +
             std::to_string(cfg.loop_count) + " shift=" + std::to_string(cfg.loop_shift) +
             " mhc_streams=" + std::to_string(cfg.mhc_streams));
    return cfg;
}

// ============================================================================
// LFM2 / LFM2.5 (LiquidAI): hybrid shortconv + full attention, tied embeddings.
// Per-layer `attention.head_count_kv`: 0 => shortconv operator layer,
// >0 => GQA full attention (QK-norm, NeoX RoPE). No GDN/SSM layers.
// ============================================================================
ModelConfig parse_lfm2_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);
    cfg.tie_embeddings = true;
    // LFM2 GGUF stores Q/K in the HF rotate-half layout (llama.cpp converts it
    // with NEOX rope kernels and no load-time permute), so keep the weights
    // as-is: use_neox_rope=false skips inverse_neox_permute_rows (same reason
    // as phimoe/spark2_5). rope_type=NeoX still selects half-split RoPE pairing.
    cfg.use_neox_rope = false;
    cfg.rope_type = RopeType::NeoX;
    cfg.use_qk_norm = true;

    // Hybrid layer topology from the per-layer head_count_kv array. The scalar
    // read in parse_common_gguf_config sees an array and falls back to
    // num_heads, so re-derive it here.
    auto kv_heads = loader.get_metadata_int_array(arch + ".attention.head_count_kv", {});
    cfg.head_count_kv.assign(kv_heads.begin(), kv_heads.end());
    if (!cfg.head_count_kv.empty()) {
        int max_kv = 0;
        for (int h : cfg.head_count_kv)
            max_kv = std::max(max_kv, h);
        cfg.num_kv_heads = max_kv > 0 ? max_kv : cfg.num_kv_heads;
    } else {
        // Scalar (or missing) KV heads: uniform model, treat all layers as
        // full attention unless shortconv tensors say otherwise (they do).
        cfg.head_count_kv.assign(cfg.num_layers, cfg.num_kv_heads);
    }
    cfg.use_gqa = (cfg.num_kv_heads != cfg.num_heads);

    cfg.shortconv_l_cache =
        static_cast<int>(loader.get_metadata_int(arch + ".shortconv.l_cache", 0));
    cfg.rope_dimension_count =
        static_cast<int>(loader.get_metadata_int(arch + ".rope.dimension_count", 0));
    return cfg;
}

// ============================================================================
// LFM3 (LiquidAI): same hybrid shortconv + GQA topology as LFM2 (layer
// classification semantics are identical), plus: sandwich norms, per-head
// sigmoid output gate, interleaved SWA (per-layer rope theta) and partial
// RoPE expressed as a global rope_freqs.weight divisor mask.
// ============================================================================
ModelConfig parse_lfm3_config(ModelLoader& loader, const std::string& arch) {
    // Everything LFM2 parses applies verbatim (tie_embeddings, NeoX rope with
    // the HF weight layout, per-layer head_count_kv topology, shortconv
    // l_cache, rope dimension_count).
    auto cfg = parse_lfm2_config(loader, arch);

    // SWA: sliding_window_pattern marks which layers use the window; those
    // layers additionally rotate with rope.freq_base_swa while full-attention
    // layers use rope.freq_base (parse_common_gguf_config already read it).
    cfg.n_swa = static_cast<int>(loader.get_metadata_int(arch + ".attention.sliding_window", 0));
    auto swa_pattern =
        loader.get_metadata_int_array(arch + ".attention.sliding_window_pattern", {});
    cfg.swa_layers.assign(cfg.num_layers, 0);
    for (size_t i = 0; i < swa_pattern.size() && i < (size_t)cfg.num_layers; ++i) {
        cfg.swa_layers[i] = static_cast<int>(swa_pattern[i]);
    }
    cfg.rope_theta_swa =
        static_cast<float>(loader.get_metadata_float(arch + ".rope.freq_base_swa", 10000.0));
    return cfg;
}

// ============================================================================
// BailingMoE3 (Ling 3.0): hybrid MoE + MLA + SSM/KDA recurrent attention.
// Per-layer `attention.head_count_kv`: 0 => SSM/KDA recurrent branch,
// >0 => MLA branch (kv heads = 1). Rope is NORM-style (interleaved pairs).
// ============================================================================
ModelConfig parse_bailingmoe3_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);
    cfg.tie_embeddings = true;
    cfg.ffn_type = FFNType::MoE;
    cfg.ffn_activation = ActivationType::SiLU_GELU;
    cfg.use_neox_rope = false;
    cfg.rope_type = RopeType::Standard;

    // Hybrid layer topology from the per-layer head_count_kv array.
    auto kv_heads = loader.get_metadata_int_array(arch + ".attention.head_count_kv", {});
    cfg.head_count_kv.assign(kv_heads.begin(), kv_heads.end());
    if (cfg.head_count_kv.empty()) {
        cfg.head_count_kv.assign(cfg.num_layers, 1);  // scalar fallback: all MLA
    }
    cfg.num_kv_heads = 1;  // MLA layers use a single compressed-KV "head"
    cfg.use_mla = true;
    cfg.use_ssm = true;

    // MLA low-rank dims
    cfg.kv_lora_rank =
        static_cast<int>(loader.get_metadata_int(arch + ".attention.kv_lora_rank", 0));
    cfg.q_lora_rank = static_cast<int>(loader.get_metadata_int(arch + ".attention.q_lora_rank", 0));
    cfg.mla_key_dim =
        static_cast<int>(loader.get_metadata_int(arch + ".attention.key_length_mla", 0));
    cfg.mla_value_dim =
        static_cast<int>(loader.get_metadata_int(arch + ".attention.value_length_mla", 0));
    // RoPE dim of the MLA pe part (n_rot in llama.cpp terms)
    cfg.rope_dimension_count =
        static_cast<int>(loader.get_metadata_int(arch + ".rope.dimension_count", 0));

    // SSM / KDA recurrent branch
    cfg.ssm_conv_kernel = static_cast<int>(loader.get_metadata_int(arch + ".ssm.conv_kernel", 4));
    cfg.kda_head_dim = static_cast<int>(loader.get_metadata_int(arch + ".kda.head_dim", 0));
    // kda.safe_gate 在 GGUF 中是 BOOL（加载器归入 int 表），默认 true。
    cfg.kda_safe_gate = static_cast<float>(loader.get_metadata_int(arch + ".kda.safe_gate", 1));
    cfg.kda_gate_lower_bound =
        static_cast<float>(loader.get_metadata_float(arch + ".kda.gate_lower_bound", 0.0f));

    // MoE routing / expert dims
    cfg.n_expert = static_cast<int>(loader.get_metadata_int(arch + ".expert_count", 0));
    cfg.n_expert_used = static_cast<int>(loader.get_metadata_int(arch + ".expert_used_count", 0));
    cfg.moe_group_count =
        static_cast<int>(loader.get_metadata_int(arch + ".expert_group_count", 0));
    cfg.moe_group_used_count =
        static_cast<int>(loader.get_metadata_int(arch + ".expert_group_used_count", 0));
    cfg.moe_gating_func =
        static_cast<int>(loader.get_metadata_int(arch + ".expert_gating_func", 1));
    cfg.moe_weights_scale =
        static_cast<float>(loader.get_metadata_float(arch + ".expert_weights_scale", 0.0f));
    cfg.moe_weights_norm = loader.get_metadata_int(arch + ".expert_weights_norm", 0) != 0;
    // expert_feed_forward_length may be scalar or per-layer array (uniform in practice)
    cfg.expert_feed_forward_length =
        static_cast<int>(loader.get_metadata_int(arch + ".expert_feed_forward_length", 0));
    if (cfg.expert_feed_forward_length == 0) {
        auto arr = loader.get_metadata_int_array(arch + ".expert_feed_forward_length", {});
        if (!arr.empty())
            cfg.expert_feed_forward_length = static_cast<int>(arr[0]);
    }
    cfg.expert_shared_feed_forward_length =
        static_cast<int>(loader.get_metadata_int(arch + ".expert_shared_feed_forward_length", 0));
    if (cfg.expert_shared_feed_forward_length == 0) {
        cfg.expert_shared_feed_forward_length =
            cfg.expert_feed_forward_length * std::max(1, static_cast<int>(loader.get_metadata_int(
                                                             arch + ".expert_shared_count", 1)));
    }
    cfg.expert_shared_count =
        static_cast<int>(loader.get_metadata_int(arch + ".expert_shared_count", 1));
    cfg.leading_dense_block_count =
        static_cast<int>(loader.get_metadata_int(arch + ".leading_dense_block_count", 0));

    // DeepSeek-MTP style trailing NextN block(s), if present
    cfg.n_nextn_layers =
        static_cast<int>(loader.get_metadata_int(arch + ".nextn_predict_layers", 0));
    if (cfg.n_nextn_layers > 0 && cfg.num_layers > cfg.n_nextn_layers) {
        LOG_INFO("bailingmoe3: " + std::to_string(cfg.n_nextn_layers) +
                 " nextn MTP layer(s) present; trunk layers = " +
                 std::to_string(cfg.num_layers - cfg.n_nextn_layers));
        cfg.num_layers -= cfg.n_nextn_layers;
    } else {
        cfg.n_nextn_layers = 0;
    }
    return cfg;
}

// ============================================================================
// Bienenelfe-1 / Bienenelfe-1.1 (Aleph Alpha; llama.cpp src/models/bienenelfe1.cpp)
//
// Per layer: rms_norm(attn_norm) → QKV → per-head Q/K RMSNorm → RoPE on the
// SLIDING-WINDOW layers only (the global layers are NoPE) → attention →
// x += rms_norm(a @ Wo^T, post_attention_norm)   [sandwich]
//  → rms_norm(ffn_norm) → sigmoid top-k MoE (384 experts, top-6, routing bias
//    added to the LOGITS before top-k, weights = sigmoid of the unbiased
//    logits) + one shared expert → x += rms_norm(ffn_out, post_ffw_norm).
//
// SWA is a per-layer bool pattern (4 sliding layers + 1 global per group of 5).
// The rope pattern is the same sliding-window pattern (global layers are NoPE).
// This GGUF is the pre-1.1 layout: no indexer/KV-source metadata, so every
// layer owns its K/V. A dedicated sparse-attention path is NOT implemented;
// reject checkpoints that carry the 1.1 indexer keys instead of silently
// running dense attention over them.
// ============================================================================
ModelConfig parse_bienenelfe1_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);
    cfg.ffn_type = FFNType::MoE;
    cfg.ffn_activation = ActivationType::SiLU_GELU;
    // llama.cpp reports LLAMA_ROPE_TYPE_NEOX for bienenelfe1, and the converter
    // (AfmoeModel -> LlamaModel) permutes Q/K to the interleaved GGUF layout.
    // Forge's llama.cpp-converted path therefore permutes back to half-split
    // and runs NeoX pairing.
    cfg.use_neox_rope = true;
    cfg.rope_type = RopeType::NeoX;
    cfg.use_qk_norm = true;
    cfg.has_post_attention_norm = true;
    cfg.has_post_ffn_norm = true;
    cfg.has_attn_sinks = false;

    const int indexer_top_k =
        static_cast<int>(loader.get_metadata_int(arch + ".attention.indexer_top_k", 0));
    if (indexer_top_k > 0) {
        throw std::runtime_error(
            "bienenelfe1: sparse-attention checkpoints (Bienenelfe-1.1, "
            "attention.indexer_top_k=" +
            std::to_string(indexer_top_k) + ") are not supported");
    }

    // MoE: sigmoid gating, no grouped routing, routing bias on the logits.
    cfg.n_expert = static_cast<int>(loader.get_metadata_int(arch + ".expert_count", 0));
    cfg.n_expert_used = static_cast<int>(loader.get_metadata_int(arch + ".expert_used_count", 0));
    cfg.n_ff_exp =
        static_cast<int>(loader.get_metadata_int(arch + ".expert_feed_forward_length", 0));
    cfg.moe_gating_func =
        static_cast<int>(loader.get_metadata_int(arch + ".expert_gating_func", 2));
    cfg.moe_weights_norm = loader.get_metadata_int(arch + ".expert_weights_norm", 0) != 0;
    cfg.moe_weights_scale =
        static_cast<float>(loader.get_metadata_float(arch + ".expert_weights_scale", 0.0f));
    cfg.expert_shared_count =
        static_cast<int>(loader.get_metadata_int(arch + ".expert_shared_count", 1));
    cfg.expert_shared_feed_forward_length = static_cast<int>(
        loader.get_metadata_int(arch + ".expert_shared_feed_forward_length", cfg.n_ff_exp));
    cfg.leading_dense_block_count =
        static_cast<int>(loader.get_metadata_int(arch + ".leading_dense_block_count", 0));
    cfg.has_routing_bias = loader.has_tensor("blk.0.exp_probs_b.bias");
    cfg.moe_bias_on_logits = true;

    // SWA: per-layer bool pattern + standard sliding window.
    cfg.n_swa = static_cast<int>(loader.get_metadata_int(arch + ".attention.sliding_window", 0));
    auto swa_pattern = loader.get_metadata_int_array(arch + ".attention.sliding_window_pattern", {});
    cfg.swa_layers.assign(cfg.num_layers, 0);
    for (size_t i = 0; i < swa_pattern.size() && i < (size_t)cfg.num_layers; ++i)
        cfg.swa_layers[i] = swa_pattern[i] != 0 ? 1 : 0;

    // llama.cpp: hparams.rope_pattern = is_swa_impl, so RoPE runs only on the
    // sliding-window layers.
    cfg.rope_pattern.assign(cfg.num_layers, 0);
    for (int i = 0; i < cfg.num_layers; ++i)
        cfg.rope_pattern[i] =
            (i < (int)cfg.swa_layers.size() && cfg.swa_layers[i] != 0) ? 1 : 0;

    // Every layer owns its K/V; SWA and full layers share the geometry/theta.
    cfg.head_dim_swa = cfg.head_dim;
    cfg.num_heads_swa = cfg.num_heads;
    cfg.num_kv_heads_swa = cfg.num_kv_heads;
    cfg.rope_theta_swa = cfg.rope_theta;
    cfg.rope_dim_count = cfg.head_dim;
    cfg.rope_dim_count_swa = cfg.head_dim;
    cfg.rope_dimension_count = cfg.head_dim;
    cfg.n_layer_kv_from_start = cfg.num_layers;

    LOG_INFO("bienenelfe1: n_expert=" + std::to_string(cfg.n_expert) + " topk=" +
             std::to_string(cfg.n_expert_used) + " n_ff_exp=" + std::to_string(cfg.n_ff_exp) +
             " shexp=" + std::to_string(cfg.expert_shared_feed_forward_length) +
             " dense_lead=" + std::to_string(cfg.leading_dense_block_count) +
             " n_swa=" + std::to_string(cfg.n_swa) + " rope_theta=" +
             std::to_string(cfg.rope_theta) + " bias=" + (cfg.has_routing_bias ? "logits" : "none"));
    return cfg;
}

// ============================================================================
// Flint: GQA + per-head QK-norm + per-head attention sinks + per-layer RoPE
// pattern + SWA (standard ring) + lead-dense / sigmoid MoE with shared expert
// (mirrors llama.cpp flint.cpp). No MLA/SSM, no MoE routing bias tensor.
// RoPE is plain half-split (rope_dimension_count = head_dim), applied only to
// layers whose `attention.rope_pattern[i]` is true.
// ============================================================================
ModelConfig parse_flint_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);
    cfg.ffn_type = FFNType::MoE;
    cfg.ffn_activation = ActivationType::SiLU_GELU;  // expert & shexp use SiLU(gate)*up
    cfg.use_neox_rope = false;
    cfg.rope_type = RopeType::Standard;
    cfg.use_qk_norm = true;  // attn_q_norm / attn_k_norm (per-head RMS)

    // MoE: sigmoid gating (expert_gating_func), no grouped routing, optional
    // top-k weight normalization + scale, shared expert with its own FF length.
    cfg.n_expert = static_cast<int>(loader.get_metadata_int(arch + ".expert_count", 0));
    cfg.n_expert_used = static_cast<int>(loader.get_metadata_int(arch + ".expert_used_count", 0));
    cfg.n_ff_exp =
        static_cast<int>(loader.get_metadata_int(arch + ".expert_feed_forward_length", 0));
    if (cfg.n_ff_exp == 0) {
        auto arr = loader.get_metadata_int_array(arch + ".expert_feed_forward_length", {});
        if (!arr.empty())
            cfg.n_ff_exp = static_cast<int>(arr[0]);
    }
    cfg.moe_gating_func =
        static_cast<int>(loader.get_metadata_int(arch + ".expert_gating_func", 1));
    cfg.moe_weights_scale =
        static_cast<float>(loader.get_metadata_float(arch + ".expert_weights_scale", 0.0f));
    cfg.moe_weights_norm = loader.get_metadata_int(arch + ".expert_weights_norm", 0) != 0;
    cfg.expert_shared_feed_forward_length =
        static_cast<int>(loader.get_metadata_int(arch + ".expert_shared_feed_forward_length", 0));
    if (cfg.expert_shared_feed_forward_length == 0) {
        cfg.expert_shared_feed_forward_length =
            cfg.n_ff_exp * std::max(1, static_cast<int>(loader.get_metadata_int(
                                           arch + ".expert_shared_count", 1)));
    }
    cfg.expert_shared_count =
        static_cast<int>(loader.get_metadata_int(arch + ".expert_shared_count", 1));
    cfg.leading_dense_block_count =
        static_cast<int>(loader.get_metadata_int(arch + ".leading_dense_block_count", 0));
    cfg.has_routing_bias = false;  // flint has no ffn_exp_probs_b

    // SWA: explicit per-layer bool pattern + standard sliding window size
    // (TransformerEngine ring semantics, llama.cpp swa_type STANDARD).
    cfg.n_swa = static_cast<int>(loader.get_metadata_int(arch + ".attention.sliding_window", 0));
    auto swa_pattern =
        loader.get_metadata_int_array(arch + ".attention.sliding_window_pattern", {});
    cfg.swa_layers.assign(cfg.num_layers, 0);
    for (size_t i = 0; i < swa_pattern.size() && i < (size_t)cfg.num_layers; ++i) {
        cfg.swa_layers[i] = static_cast<int>(swa_pattern[i]);
    }
    // Per-layer KV geometry: scalar head_count_kv for every layer.
    cfg.head_dim_swa = cfg.head_dim;
    cfg.num_heads_swa = cfg.num_heads;
    cfg.num_kv_heads_swa = cfg.num_kv_heads;
    cfg.rope_theta_swa = cfg.rope_theta;  // no separate SWA theta in flint
    cfg.rope_dim_count = cfg.head_dim;
    cfg.rope_dim_count_swa = cfg.head_dim;
    cfg.rope_dimension_count = cfg.head_dim;
    cfg.n_layer_kv_from_start = cfg.num_layers;

    // Attention-sink capability: flint carries blk.{i}.attn_sinks [n_head] F32.
    cfg.has_attn_sinks = loader.has_tensor("blk.0.attn_sinks.weight");

    // Per-layer RoPE pattern: layer i rotates iff rope_pattern[i] is true.
    auto rope_pat = loader.get_metadata_int_array(arch + ".attention.rope_pattern", {});
    cfg.rope_pattern.assign(cfg.num_layers, 1);
    if (!rope_pat.empty()) {
        for (size_t i = 0; i < rope_pat.size() && i < (size_t)cfg.num_layers; ++i)
            cfg.rope_pattern[i] = static_cast<int>(rope_pat[i]);
    }

    LOG_INFO("flint: n_expert=" + std::to_string(cfg.n_expert) + " n_expert_used=" +
             std::to_string(cfg.n_expert_used) + " n_ff_exp=" + std::to_string(cfg.n_ff_exp) +
             " shexp=" + std::to_string(cfg.expert_shared_feed_forward_length) + " dense_lead=" +
             std::to_string(cfg.leading_dense_block_count) + " n_swa=" + std::to_string(cfg.n_swa) +
             " sinks=" + (cfg.has_attn_sinks ? "yes" : "no"));
    return cfg;
}

// MiniCPM5-MoE: plain GQA with an elementwise attention output gate,
// sigmoid top-k MoE with routing bias + one shared expert, and one leading
// dense block. Mirrors llama.cpp minicpm5-moe semantics.
ModelConfig parse_minicpm5_moe_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);
    cfg.ffn_type = FFNType::MoE;
    cfg.ffn_activation = ActivationType::SiLU_GELU;
    // A/B: treat the GGUF Q/K matrices as already split-half (rotate_half) and
    // skip inverse_neox_permute_rows. With use_neox_rope=true the executor both
    // forces NeoX and permutes the weights at load time; setting rope_type alone
    // would therefore be a no-op.
    cfg.use_neox_rope = false;
    cfg.rope_type = RopeType::Standard;
    cfg.use_qk_norm = false;
    cfg.has_attn_sinks = false;
    cfg.rope_dim_count = cfg.head_dim;
    cfg.rope_dimension_count = cfg.head_dim;
    cfg.n_layer_kv_from_start = cfg.num_layers;

    cfg.n_expert = static_cast<int>(loader.get_metadata_int(arch + ".expert_count", 0));
    cfg.n_expert_used = static_cast<int>(loader.get_metadata_int(arch + ".expert_used_count", 1));
    cfg.n_ff_exp =
        static_cast<int>(loader.get_metadata_int(arch + ".expert_feed_forward_length", 512));
    cfg.moe_gating_func =
        static_cast<int>(loader.get_metadata_int(arch + ".expert_gating_func", 2));
    cfg.moe_weights_scale =
        static_cast<float>(loader.get_metadata_float(arch + ".expert_weights_scale", 0.0f));
    cfg.moe_weights_norm = loader.get_metadata_int(arch + ".expert_weights_norm", 0) != 0;
    cfg.expert_shared_count =
        static_cast<int>(loader.get_metadata_int(arch + ".expert_shared_count", 1));
    cfg.expert_shared_feed_forward_length = static_cast<int>(
        loader.get_metadata_int(arch + ".expert_shared_feed_forward_length", cfg.n_ff_exp));
    cfg.leading_dense_block_count =
        static_cast<int>(loader.get_metadata_int(arch + ".leading_dense_block_count", 0));
    cfg.has_routing_bias = loader.has_tensor("blk.1.exp_probs_b.bias");

    LOG_INFO("minicpm5_moe: n_expert=" + std::to_string(cfg.n_expert) + " topk=" +
             std::to_string(cfg.n_expert_used) + " n_ff_exp=" + std::to_string(cfg.n_ff_exp) +
             " scale=" + std::to_string(cfg.moe_weights_scale) +
             " dense_lead=" + std::to_string(cfg.leading_dense_block_count));
    return cfg;
}

// Xing4.0 (China Telecom): DeepSeek-V3 style absorbed MLA + sigmoid-routed MoE,
// wrapped in Manifold-Constrained Hyper-Connections (mHC): a 4-way residual
// stream mixed per layer by hc_{attn,ffn}_{fn,scale,base} tensors (Sinkhorn-
// normalized 4x4 combiner). Mirrors llama.cpp PR #29012 xing4_0.cpp.
ModelConfig parse_xing4_0_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);
    cfg.tie_embeddings = false;  // separate output.weight (Q5_K)
    cfg.ffn_type = FFNType::MoE;
    cfg.ffn_activation = ActivationType::SiLU_GELU;
    cfg.use_neox_rope = false;
    cfg.rope_type = RopeType::Standard;  // NORM interleaved rope on the MLA pe part
    cfg.use_mla = true;
    cfg.use_ssm = false;

    // MLA low-rank dims (deepseek2 conventions)
    cfg.kv_lora_rank =
        static_cast<int>(loader.get_metadata_int(arch + ".attention.kv_lora_rank", 0));
    cfg.q_lora_rank = static_cast<int>(loader.get_metadata_int(arch + ".attention.q_lora_rank", 0));
    cfg.mla_key_dim =
        static_cast<int>(loader.get_metadata_int(arch + ".attention.key_length_mla", 0));
    cfg.mla_value_dim =
        static_cast<int>(loader.get_metadata_int(arch + ".attention.value_length_mla", 0));
    cfg.rope_dimension_count =
        static_cast<int>(loader.get_metadata_int(arch + ".rope.dimension_count", 0));

    // MoE routing / expert dims (sigmoid gating + shared expert)
    cfg.n_expert = static_cast<int>(loader.get_metadata_int(arch + ".expert_count", 0));
    cfg.n_expert_used = static_cast<int>(loader.get_metadata_int(arch + ".expert_used_count", 0));
    cfg.moe_group_count =
        static_cast<int>(loader.get_metadata_int(arch + ".expert_group_count", 0));
    cfg.moe_group_used_count =
        static_cast<int>(loader.get_metadata_int(arch + ".expert_group_used_count", 0));
    cfg.moe_gating_func =
        static_cast<int>(loader.get_metadata_int(arch + ".expert_gating_func", 2));
    cfg.moe_weights_scale =
        static_cast<float>(loader.get_metadata_float(arch + ".expert_weights_scale", 0.0f));
    cfg.moe_weights_norm = loader.get_metadata_int(arch + ".expert_weights_norm", 0) != 0;
    cfg.expert_feed_forward_length =
        static_cast<int>(loader.get_metadata_int(arch + ".expert_feed_forward_length", 0));
    cfg.expert_shared_count =
        static_cast<int>(loader.get_metadata_int(arch + ".expert_shared_count", 1));
    cfg.expert_shared_feed_forward_length =
        static_cast<int>(loader.get_metadata_int(arch + ".expert_shared_feed_forward_length", 0));
    if (cfg.expert_shared_feed_forward_length == 0)
        cfg.expert_shared_feed_forward_length = cfg.expert_feed_forward_length;
    cfg.leading_dense_block_count =
        static_cast<int>(loader.get_metadata_int(arch + ".leading_dense_block_count", 0));

    // mHC hyper-connections
    cfg.hc_count = static_cast<int>(loader.get_metadata_int(arch + ".hyper_connection.count", 0));
    cfg.hc_sinkhorn_iters = static_cast<int>(
        loader.get_metadata_int(arch + ".hyper_connection.sinkhorn_iterations", 20));
    cfg.hc_epsilon =
        static_cast<float>(loader.get_metadata_float(arch + ".hyper_connection.epsilon", 1e-6f));
    if (cfg.hc_count != 0 && cfg.hc_count != 4)
        throw std::runtime_error("xing4_0: only hyper_connection.count == 4 is supported");

    // nextn_predict_layers = 1 in the metadata but this GGUF carries NO MTP
    // tensors (no blk.40.* / nextn.* weights), so trunk = block_count. Force 0:
    // subtracting would silently drop a real layer.
    cfg.n_nextn_layers = 0;

    // YaRN rope scaling. llama.cpp applies the interpolated frequencies at
    // EVERY position (rope_yarn(): theta = freq_scale*theta_extrap blended by
    // the ext_factor ramp) — it is NOT a no-op below the original context.
    // Parameters follow llama-context.cpp's yarn_attn_factor_adjust.
    const double yarn_factor = loader.get_metadata_float(arch + ".rope.scaling.factor", 0.0);
    if (yarn_factor > 0.0) {
        const float factor = static_cast<float>(yarn_factor);
        cfg.rope_yarn_enabled = true;
        cfg.rope_yarn_freq_scale = 1.0f / factor;
        cfg.rope_yarn_orig_ctx = static_cast<int>(
            loader.get_metadata_int(arch + ".rope.scaling.original_context_length", 0));
        cfg.rope_yarn_beta_fast = static_cast<float>(
            loader.get_metadata_float(arch + ".rope.scaling.yarn_beta_fast", 32.0));
        cfg.rope_yarn_beta_slow = static_cast<float>(
            loader.get_metadata_float(arch + ".rope.scaling.yarn_beta_slow", 1.0));
        // The converter writes mscale_all_dim pre-multiplied by 0.1; llama.cpp
        // cancels that in the xing4_0 loader (rope_yarn_log_mul /= 0.1f).
        cfg.rope_yarn_log_mul = static_cast<float>(loader.get_metadata_float(
                                    arch + ".rope.scaling.yarn_log_multiplier", 0.0)) /
                                0.1f;
        // llama-context.cpp: yarn_ext_factor defaults to 1.0 for LLAMA_ROPE_SCALING_TYPE_YARN
        cfg.rope_yarn_ext_factor = 1.0f;

        auto get_mscale = [](float s, float m) {
            return s <= 1.0f ? 1.0f : (0.1f * m * std::log(s) + 1.0f);
        };
        float attn = 1.0f;
        if (cfg.rope_yarn_ext_factor != 0.0f) {
            if (cfg.rope_yarn_log_mul != 0.0f) {
                // note: llama.cpp assumes mscale == 1.0f unless arch == DEEPSEEK2
                attn = get_mscale(factor, 1.0f) / get_mscale(factor, cfg.rope_yarn_log_mul);
            } else {
                attn = get_mscale(factor, 1.0f);
            }
            // cancel the factor ggml's rope_yarn() re-applies
            attn *= 1.0f / (1.0f + 0.1f * std::log(factor));
        }
        // rope.scaling.attn_factor is absent in this GGUF -> hparams value 1.0
        cfg.rope_yarn_attn_factor = attn;

        LOG_INFO("xing4_0: YaRN enabled (factor " + std::to_string(factor) + ", freq_scale " +
                 std::to_string(cfg.rope_yarn_freq_scale) + ", orig_ctx " +
                 std::to_string(cfg.rope_yarn_orig_ctx) + ", ext_factor " +
                 std::to_string(cfg.rope_yarn_ext_factor) + ", attn_factor " +
                 std::to_string(cfg.rope_yarn_attn_factor) + ", log_mul " +
                 std::to_string(cfg.rope_yarn_log_mul) + ")");
    }
    return cfg;
}

// GigaChat3 / DeepSeek-V2 lite (llama.cpp `deepseek2` arch): absorbed MLA +
// sigmoid MoE, no mHC, full (non-low-rank) Q projection. Field names and YaRN
// handling are identical to xing4_0 except hyper_connection.* and q_lora_rank
// are absent; parse_xing4_0_config already handles those as 0.
ModelConfig parse_deepseek2_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_xing4_0_config(loader, arch);
    if (cfg.hc_count != 0)
        throw std::runtime_error("deepseek2: unexpected hyper_connection.count");
    cfg.ffn_activation = ActivationType::SiLU_GELU;
    // output.weight absent in this GGUF -> tie to token embedding.
    cfg.tie_embeddings = !loader.has_tensor("output.weight");
    LOG_INFO("deepseek2: kv_lora=" + std::to_string(cfg.kv_lora_rank) + " mla_k=" +
             std::to_string(cfg.mla_key_dim) + " mla_v=" + std::to_string(cfg.mla_value_dim) +
             " q_lora=" + std::to_string(cfg.q_lora_rank) + " experts=" +
             std::to_string(cfg.n_expert) + " topk=" + std::to_string(cfg.n_expert_used) +
             " dense_layers=" + std::to_string(cfg.leading_dense_block_count) +
             " tie_emb=" + std::to_string(cfg.tie_embeddings));
    return cfg;
}

ModelConfig parse_phi3_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);
    cfg.use_neox_rope = true;
    cfg.rope_type = RopeType::NeoX;
    cfg.ffn_type = FFNType::SiLUGated;
    return cfg;
}

ModelConfig parse_phimoe_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);
    // PhiMoE (Phi-3 based, like LLaMA) stores Q/K weights in standard format and
    // expects half-split RoPE (rotating pairs (d, d+half_dim)) applied directly.
    // Keep rope_type=NeoX so the NeoX kernel (half-split rotation) is used, but
    // set use_neox_rope=false to skip inverse_neox_permute_rows, which would
    // wrongly convert the RoPE convention to interleaved.
    cfg.use_neox_rope = false;
    cfg.rope_type = RopeType::NeoX;
    cfg.ffn_type = FFNType::MoE;
    cfg.ffn_activation = ActivationType::SiLU_GELU;
    cfg.n_expert = static_cast<int>(loader.get_metadata_int(arch + ".expert_count", 0));
    cfg.n_expert_used = static_cast<int>(loader.get_metadata_int(arch + ".expert_used_count", 0));
    cfg.n_ff_exp = static_cast<int>(loader.get_metadata_int(arch + ".feed_forward_length", 0));
    // phimoe uses full attention (sliding_window metadata exists but is NOT used).
    // Do NOT read attention.sliding_window.
    return cfg;
}

ModelConfig parse_gemma_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);
    cfg.use_neox_rope = true;
    cfg.rope_type = RopeType::NeoX;
    cfg.tie_embeddings = true;
    cfg.ffn_activation = ActivationType::GeGLU;
    cfg.ffn_type = FFNType::GeGLU;
    cfg.rope_q_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
    return cfg;
}

ModelConfig parse_gemma2_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);
    cfg.use_neox_rope = true;
    cfg.rope_type = RopeType::NeoX;
    cfg.tie_embeddings = true;
    cfg.ffn_activation = ActivationType::GeGLU;
    cfg.ffn_type = FFNType::GeGLU;
    cfg.rope_q_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
    cfg.f_attn_logit_softcapping =
        static_cast<float>(loader.get_metadata_float(arch + ".attn_logit_softcapping", 50.0f));
    cfg.f_final_logit_softcapping =
        static_cast<float>(loader.get_metadata_float(arch + ".final_logit_softcapping", 30.0f));
    cfg.has_post_attention_norm = true;
    cfg.has_post_ffn_norm = true;
    return cfg;
}

ModelConfig parse_falcon_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);
    cfg.norm_type = NormType::LayerNorm;
    cfg.layer_norm_eps = static_cast<float>(
        loader.get_metadata_float(arch + ".attention.layer_norm_epsilon", 1e-5f));
    cfg.ffn_activation = ActivationType::GELU;
    cfg.ffn_type = FFNType::SimpleGELU;
    cfg.use_parallel_residual = true;
    return cfg;
}

ModelConfig parse_gemma4_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);
    cfg.use_neox_rope = false;           // Gemma4 GGUF already stores weights in half-split format
    cfg.rope_type = RopeType::Standard;  // Half-split format → standard RoPE pairing
    cfg.tie_embeddings = true;
    cfg.ffn_activation = ActivationType::GeGLU;
    cfg.ffn_type = FFNType::MoE;
    cfg.use_qk_norm = true;
    cfg.rope_q_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));

    // Per-layer embeddings
    cfg.n_embd_per_layer =
        static_cast<int>(loader.get_metadata_int(arch + ".embedding_length_per_layer_input", 0));

    // Expert FFN intermediate dim
    cfg.n_ff_exp =
        static_cast<int>(loader.get_metadata_int(arch + ".expert_feed_forward_length", 0));

    // MoE configuration
    cfg.n_expert = static_cast<int>(loader.get_metadata_int(arch + ".expert_count", 0));
    cfg.n_expert_used = static_cast<int>(loader.get_metadata_int(arch + ".expert_used_count", 0));

    // Sliding Window Attention
    cfg.n_swa = static_cast<int>(loader.get_metadata_int(arch + ".attention.sliding_window", 0));

    // SWA layer pattern (BOOL array, now supported by gguf_model.cpp)
    auto swa_pattern =
        loader.get_metadata_int_array(arch + ".attention.sliding_window_pattern", {});
    cfg.swa_layers.resize(cfg.num_layers, 0);
    for (size_t i = 0; i < swa_pattern.size() && i < (size_t)cfg.num_layers; ++i) {
        cfg.swa_layers[i] = static_cast<int>(swa_pattern[i]);
    }

    // KV shared layers
    int n_kv_shared =
        static_cast<int>(loader.get_metadata_int(arch + ".attention.shared_kv_layers", 0));
    cfg.n_layer_kv_from_start = cfg.num_layers - n_kv_shared;

    // Final logit softcapping
    cfg.f_final_logit_softcapping =
        static_cast<float>(loader.get_metadata_float(arch + ".final_logit_softcapping", 0.0f));

    // SWA-specific dimensions from GGUF metadata
    int key_length_swa =
        static_cast<int>(loader.get_metadata_int(arch + ".attention.key_length_swa", 0));
    int value_length_swa =
        static_cast<int>(loader.get_metadata_int(arch + ".attention.value_length_swa", 0));

    if (key_length_swa > 0) {
        // Use metadata values directly
        cfg.head_dim_swa = key_length_swa;
        cfg.num_kv_heads_swa = cfg.num_kv_heads;  // Same KV head count
    } else if (!cfg.swa_layers.empty()) {
        // Fallback: infer from tensor shapes
        for (int i = 0; i < cfg.num_layers; ++i) {
            if (cfg.swa_layers[i] == 1) {
                auto k_norm_shape =
                    loader.get_tensor_shape("blk." + std::to_string(i) + ".attn_k_norm.weight");
                if (k_norm_shape.size() >= 1 && k_norm_shape[0] > 0) {
                    cfg.head_dim_swa = static_cast<int>(k_norm_shape[0]);
                    cfg.num_kv_heads_swa = cfg.num_kv_heads;
                }
                break;
            }
        }
    }

    // Gemma4 SWA layers use the same number of Q heads as full-attention layers
    if (cfg.num_heads_swa == 0) {
        cfg.num_heads_swa = cfg.num_heads;
    }

    // Fallback: if no SWA layers detected, default to same as full-attention
    if (cfg.head_dim_swa == 0) {
        cfg.head_dim_swa = cfg.head_dim;
        cfg.num_heads_swa = cfg.num_heads;
        cfg.num_kv_heads_swa = cfg.num_kv_heads;
    }

    // Per-layer KV head counts. Gemma4 stores attention.head_count_kv as an array
    // because SWA and full-attention layers can use different KV head counts --
    // Gemma-4-12B is 8 for the five SWA layers of each group and 1 for the
    // full-attention layer (blk.5.attn_k.weight is [3840, 512] = 1 x 512, while
    // blk.0.attn_k.weight is [3840, 2048] = 8 x 256). parse_common_gguf_config can
    // only read the first element, so without this every layer is sized with the
    // SWA head count and the full-attention layers' K/V run past their tensor.
    auto kv_heads_per_layer = loader.get_metadata_int_array(arch + ".attention.head_count_kv", {});
    if ((int)kv_heads_per_layer.size() >= cfg.num_layers) {
        cfg.num_kv_heads_per_layer.resize(cfg.num_layers);
        for (int i = 0; i < cfg.num_layers; ++i)
            cfg.num_kv_heads_per_layer[i] = static_cast<int>(kv_heads_per_layer[i]);
    }

    // SWA RoPE frequency base
    cfg.rope_theta_swa =
        static_cast<float>(loader.get_metadata_float(arch + ".rope.freq_base_swa", cfg.rope_theta));

    // RoPE dimension counts
    cfg.rope_dim_count =
        static_cast<int>(loader.get_metadata_int(arch + ".rope.dimension_count", 0));
    cfg.rope_dim_count_swa =
        static_cast<int>(loader.get_metadata_int(arch + ".rope.dimension_count_swa", 0));

    // Suppress tokens: read from GGUF metadata, fallback to known Gemma4 tokens
    cfg.suppress_tokens = loader.get_metadata_int_array("tokenizer.ggml.suppress_tokens", {});
    if (cfg.suppress_tokens.empty()) {
        // Gemma4 models should suppress <image|> and <audio|> tokens to avoid
        // degenerate repetition loops in generated output
        cfg.suppress_tokens = {258882, 258883};
    }

    return cfg;
}

// ============================================================================
// Mellum (llama.cpp arch "mellum": GQA + per-head Q/K norm + SWA/full 交错
// + 路由-only SiLU MoE + 全注意力层 yarn)。计算图对齐 src/models/mellum.cpp。
// ============================================================================

ModelConfig parse_mellum_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);
    cfg.use_neox_rope = false;
    cfg.rope_type = RopeType::Standard;  // GGUF 权重已是 half-split 排布
    cfg.ffn_type = FFNType::MoE;
    cfg.ffn_activation = ActivationType::SiLU_GELU;  // 路由专家用 SiLU(gate)*up
    cfg.use_qk_norm = true;                          // attn_q_norm / attn_k_norm (per-head)

    // MoE 路由 (softmax-all + top-k + topk 归一, 无共享专家)
    cfg.n_expert = static_cast<int>(loader.get_metadata_int(arch + ".expert_count", 0));
    cfg.n_expert_used = static_cast<int>(loader.get_metadata_int(arch + ".expert_used_count", 0));
    cfg.n_ff_exp =
        static_cast<int>(loader.get_metadata_int(arch + ".expert_feed_forward_length", 0));
    // mellum 的 feed_forward_length 是 8 专家激活总宽 (8*896=7168), 每专家宽度以
    // expert_feed_forward_length 为准, 用它修正 activation 估算用的 intermediate_dim。
    if (cfg.n_ff_exp > 0)
        cfg.intermediate_dim = cfg.n_ff_exp;

    // SWA: llama.cpp load_swa_pattern(ml, 4) — 周期 4, i%4!=3 为 SWA 层。
    // GGUF 不带显式 pattern 数组时按该周期生成; 带了则以数组为准。
    cfg.n_swa = static_cast<int>(loader.get_metadata_int(arch + ".attention.sliding_window", 0));
    auto swa_pattern =
        loader.get_metadata_int_array(arch + ".attention.sliding_window_pattern", {});
    cfg.swa_layers.assign(cfg.num_layers, 0);
    if (!swa_pattern.empty()) {
        for (size_t i = 0; i < swa_pattern.size() && i < (size_t)cfg.num_layers; ++i)
            cfg.swa_layers[i] = static_cast<int>(swa_pattern[i]);
    } else if (cfg.n_swa > 0) {
        for (int i = 0; i < cfg.num_layers; ++i)
            cfg.swa_layers[i] = (i % 4 != 3) ? 1 : 0;
    }

    // 每层都有独立 KV (mellum 无 KV 共享), 与 gemma4 的 shared_kv_layers=0 语义一致
    cfg.n_layer_kv_from_start = cfg.num_layers;

    // SWA 层与全注意力层同 head 几何 (key_length_swa 缺省 → 同 head_dim)
    cfg.head_dim_swa = cfg.head_dim;
    cfg.num_heads_swa = cfg.num_heads;
    cfg.num_kv_heads_swa = cfg.num_kv_heads;
    cfg.rope_theta_swa =
        static_cast<float>(loader.get_metadata_float(arch + ".rope.freq_base_swa", cfg.rope_theta));
    cfg.rope_dim_count = cfg.head_dim;
    cfg.rope_dim_count_swa = cfg.head_dim;

    // YaRN 只作用于全注意力层 (i%4==3); SWA 层用 plain rope。字段按 xing4 的
    // build_yarn_table 消费约定填: attn_factor=1.0 (GGUF 的旧式 yarn_attn_factor
    // key llama.cpp 读不到, ctx 侧调整后 net mscale = 1+0.1*ln(factor), 由
    // build_yarn_table 的 mscale 公式复原), log_mul=0。
    const double yarn_factor = loader.get_metadata_float(arch + ".rope.scaling.factor", 0.0);
    if (yarn_factor > 0.0) {
        const float factor = static_cast<float>(yarn_factor);
        cfg.rope_yarn_enabled = true;
        cfg.rope_yarn_freq_scale = 1.0f / factor;
        cfg.rope_yarn_orig_ctx = static_cast<int>(
            loader.get_metadata_int(arch + ".rope.scaling.original_context_length", 0));
        cfg.rope_yarn_beta_fast = static_cast<float>(
            loader.get_metadata_float(arch + ".rope.scaling.yarn_beta_fast", 32.0));
        cfg.rope_yarn_beta_slow = static_cast<float>(
            loader.get_metadata_float(arch + ".rope.scaling.yarn_beta_slow", 1.0));
        cfg.rope_yarn_ext_factor = 1.0f;  // llama.cpp: yarn 默认 ext_factor=1
        cfg.rope_yarn_attn_factor =
            static_cast<float>(loader.get_metadata_float(arch + ".rope.scaling.attn_factor", 1.0f));
        cfg.rope_yarn_log_mul = static_cast<float>(
            loader.get_metadata_float(arch + ".rope.scaling.yarn_log_multiplier", 0.0));
        // build_yarn_table 需要 rope_dimension_count 作为 corr-dims 的 dim
        cfg.rope_dimension_count = cfg.head_dim;
        LOG_INFO("mellum: YaRN enabled (factor " + std::to_string(factor) + ", orig_ctx " +
                 std::to_string(cfg.rope_yarn_orig_ctx) + ") — full-attention layers only");
    }

    LOG_INFO("mellum: MoE n_expert=" + std::to_string(cfg.n_expert) +
             " n_expert_used=" + std::to_string(cfg.n_expert_used) +
             " n_ff_exp=" + std::to_string(cfg.n_ff_exp) + " n_swa=" + std::to_string(cfg.n_swa));

    return cfg;
}

// ============================================================================
// Muse-Glimmer (Muse-Glimmer-30B): Llama4-family dense GQA stack.
//
// Block layout (per layer):
//   h  = rms_norm(x, attn_norm)
//   q  = h @ Wq^T, k = h @ Wk^T, v = h @ Wv^T
//   q  = per-head RMSNorm(q, attn_q_norm)
//   k  = per-head RMSNorm(k, attn_k_norm)
//   q,k = RoPE(theta=500000)
//   a  = attention(q, k, v)
//   a *= sigmoid(h @ Wgate^T)            (elementwise output gate)
//   x += rms_norm(a @ Wo^T, post_attention_norm)
//   x += rms_norm(ffn(rms_norm(x, ffn_norm)), post_ffw_norm)
// and logits = tanh(logits*logit_scale / 20) * 20.
//
// iRoPE-style SWA: `attention.sliding_window_pattern` is a scalar stride (4),
// so layers with i%4 != 3 use the 2048-token window and i%4 == 3 are global.
// GGUF Q/K carry llama.cpp's interleaved layout (llama4-family converter), so
// the load-time inverse permutation runs (use_neox_rope = true).
// ============================================================================
ModelConfig parse_muse_glimmer_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);
    cfg.use_neox_rope = true;
    cfg.rope_type = RopeType::NeoX;
    cfg.ffn_type = FFNType::SiLUGated;
    cfg.ffn_activation = ActivationType::SiLU_GELU;
    cfg.use_qk_norm = true;
    cfg.has_post_attention_norm = true;
    cfg.has_post_ffn_norm = true;
    cfg.has_attn_output_gate = true;
    cfg.normalize_token_embeddings = true;
    cfg.qk_norm_after_rope = false;

    cfg.f_final_logit_softcapping =
        static_cast<float>(loader.get_metadata_float(arch + ".final_logit_softcapping", 0.0));
    cfg.f_output_logit_scale =
        static_cast<float>(loader.get_metadata_float(arch + ".logit_scale", 1.0));

    // SWA: scalar stride pattern (llama.cpp load_swa_pattern(ml, 4)).
    cfg.n_swa = static_cast<int>(loader.get_metadata_int(arch + ".attention.sliding_window", 0));
    auto swa_pattern =
        loader.get_metadata_int_array(arch + ".attention.sliding_window_pattern", {});
    cfg.swa_layers.assign(cfg.num_layers, 0);
    if (!swa_pattern.empty()) {
        for (size_t i = 0; i < swa_pattern.size() && i < (size_t)cfg.num_layers; ++i)
            cfg.swa_layers[i] = static_cast<int>(swa_pattern[i]);
    } else if (cfg.n_swa > 0) {
        for (int i = 0; i < cfg.num_layers; ++i)
            cfg.swa_layers[i] = (i % 4 != 3) ? 1 : 0;
    }

    // iRoPE: RoPE is applied to the local (sliding-window) layers only; the
    // global layers (one per 4) are NoPE and rely on the positional signal
    // accumulated by the surrounding local layers.
    cfg.rope_pattern.assign(cfg.num_layers, 1);
    for (int i = 0; i < cfg.num_layers; ++i)
        cfg.rope_pattern[i] = (i % 4 != 3) ? 1 : 0;

    // SWA and full layers share the same head geometry / rope base.
    cfg.head_dim_swa = cfg.head_dim;
    cfg.num_heads_swa = cfg.num_heads;
    cfg.num_kv_heads_swa = cfg.num_kv_heads;
    cfg.rope_theta_swa = cfg.rope_theta;

    LOG_INFO("muse-glimmer: layers=" + std::to_string(cfg.num_layers) + " hidden=" +
             std::to_string(cfg.hidden_dim) + " heads=" + std::to_string(cfg.num_heads) +
             " kv_heads=" + std::to_string(cfg.num_kv_heads) +
             " head_dim=" + std::to_string(cfg.head_dim) + " n_swa=" + std::to_string(cfg.n_swa) +
             " logit_scale=" + std::to_string(cfg.f_output_logit_scale) +
             " softcap=" + std::to_string(cfg.f_final_logit_softcapping));
    return cfg;
}

// ============================================================================
// Maple (DeepGrove Maple Preview): Mellum-shaped MoE with partial rotary
// ============================================================================
ModelConfig parse_maple_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);
    cfg.use_neox_rope = false;
    cfg.rope_type = RopeType::Standard;  // GGUF Q/K 已是 half-split 排布
    cfg.ffn_type = FFNType::MoE;
    cfg.ffn_activation = ActivationType::SiLU_GELU;
    cfg.use_qk_norm = true;

    cfg.n_expert = static_cast<int>(loader.get_metadata_int(arch + ".expert_count", 0));
    cfg.n_expert_used = static_cast<int>(loader.get_metadata_int(arch + ".expert_used_count", 0));
    cfg.n_ff_exp =
        static_cast<int>(loader.get_metadata_int(arch + ".expert_feed_forward_length", 0));
    if (cfg.n_ff_exp > 0)
        cfg.intermediate_dim = cfg.n_ff_exp;

    cfg.moe_gating_func =
        static_cast<int>(loader.get_metadata_int(arch + ".expert_gating_func", 1));
    cfg.moe_weights_norm = loader.get_metadata_int(arch + ".expert_weights_norm", 1) != 0;
    cfg.moe_weights_scale =
        static_cast<float>(loader.get_metadata_float(arch + ".expert_weights_scale", 1.0));

    // Reference clamps the MoE SwiGLU gate/up at 7.0 (one value per layer).
    auto clamps = loader.get_metadata_float_array(arch + ".swiglu_clamp_exp", {});
    cfg.swiglu_clamp_exp = clamps.empty() ? 0.0f : clamps[0];

    // SWA pattern is explicit in the GGUF; the [1,1,1,0] fallback mirrors
    // Mellum when the array is absent.
    cfg.n_swa = static_cast<int>(loader.get_metadata_int(arch + ".attention.sliding_window", 0));
    auto swa_pattern =
        loader.get_metadata_int_array(arch + ".attention.sliding_window_pattern", {});
    cfg.swa_layers.assign(cfg.num_layers, 0);
    if (!swa_pattern.empty()) {
        for (size_t i = 0; i < swa_pattern.size() && i < (size_t)cfg.num_layers; ++i)
            cfg.swa_layers[i] = static_cast<int>(swa_pattern[i]);
    } else if (cfg.n_swa > 0) {
        for (int i = 0; i < cfg.num_layers; ++i)
            cfg.swa_layers[i] = (i % 4 != 3) ? 1 : 0;
    }
    cfg.n_layer_kv_from_start = cfg.num_layers;
    cfg.head_dim_swa = cfg.head_dim;
    cfg.num_heads_swa = cfg.num_heads;
    cfg.num_kv_heads_swa = cfg.num_kv_heads;
    cfg.rope_theta_swa =
        static_cast<float>(loader.get_metadata_float(arch + ".rope.freq_base_swa", cfg.rope_theta));

    // Partial rotary: head_dim=128 but only the first 64 dims rotate. The
    // unrotated tail must stay in the KV cache at full head_dim.
    const int rope_dim =
        static_cast<int>(loader.get_metadata_int(arch + ".rope.dimension_count", cfg.head_dim));
    cfg.rope_dimension_count = rope_dim;
    cfg.rope_dim_count = rope_dim;
    cfg.rope_dim_count_swa = rope_dim;

    LOG_INFO("maple: MoE n_expert=" + std::to_string(cfg.n_expert) + " n_expert_used=" +
             std::to_string(cfg.n_expert_used) + " n_ff_exp=" + std::to_string(cfg.n_ff_exp) +
             " rope_dim=" + std::to_string(cfg.rope_dimension_count) +
             " swiglu_clamp=" + std::to_string(cfg.swiglu_clamp_exp));
    return cfg;
}

// ============================================================================
// gemma-embedding2 (EmbeddingGemma 2): embedding-only Gemma4 block stack
// ============================================================================
// Gemma4 blocks (QK-norm + SWA/global mix + per-layer embeddings + out_scale)
// with embedding-model differences: bidirectional attention (no causal mask),
// symmetric SWA window, no KV cache (whole prompt attends at once), exact-erf
// GELU everywhere, and a final output projection to n_embd_out (768).

ModelConfig parse_gemma_embedding2_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);
    cfg.use_neox_rope = false;           // GGUF already stores weights in half-split format
    cfg.rope_type = RopeType::Standard;  // Half-split format → standard RoPE pairing
    cfg.tie_embeddings = false;          // real output projection to n_embd_out
    cfg.ffn_activation = ActivationType::GeGLU;
    cfg.ffn_type = FFNType::GeGLU;  // exact-erf gelu(gate)*up
    cfg.use_qk_norm = true;
    cfg.non_causal_attention = true;
    cfg.pooling_type = static_cast<int>(loader.get_metadata_int(arch + ".pooling_type", 1));

    // Per-layer embeddings (projection only; no per-layer token embd in this arch)
    cfg.n_embd_per_layer =
        static_cast<int>(loader.get_metadata_int(arch + ".embedding_length_per_layer_input", 0));
    cfg.n_embd_out = static_cast<int>(loader.get_metadata_int(arch + ".embedding_length_out", 0));

    // Sliding Window Attention (symmetric: mask when |i-j| > n_swa/2)
    cfg.n_swa = static_cast<int>(loader.get_metadata_int(arch + ".attention.sliding_window", 0));

    // SWA layer pattern (BOOL array)
    auto swa_pattern =
        loader.get_metadata_int_array(arch + ".attention.sliding_window_pattern", {});
    cfg.swa_layers.resize(cfg.num_layers, 0);
    for (size_t i = 0; i < swa_pattern.size() && i < (size_t)cfg.num_layers; ++i) {
        cfg.swa_layers[i] = static_cast<int>(swa_pattern[i]);
    }

    // Every layer has its own KV (unused at runtime — no KV cache for embeddings)
    int n_kv_shared =
        static_cast<int>(loader.get_metadata_int(arch + ".attention.shared_kv_layers", 0));
    cfg.n_layer_kv_from_start = cfg.num_layers - n_kv_shared;

    // SWA-specific head geometry
    int key_length_swa =
        static_cast<int>(loader.get_metadata_int(arch + ".attention.key_length_swa", 0));
    if (key_length_swa > 0) {
        cfg.head_dim_swa = key_length_swa;
    } else {
        cfg.head_dim_swa = cfg.head_dim;
    }
    cfg.num_heads_swa = cfg.num_heads;

    // Per-layer KV head counts: attention.head_count_kv is an ARRAY here
    // (e.g. [2,2,2,2,2,1] pattern) — SWA layers carry 2, global layers 1.
    auto kv_heads_arr = loader.get_metadata_int_array(arch + ".attention.head_count_kv", {});
    if (!kv_heads_arr.empty()) {
        int global_kv = -1, swa_kv = -1;
        for (size_t i = 0; i < kv_heads_arr.size() && i < (size_t)cfg.num_layers; ++i) {
            if (cfg.swa_layers[i] == 1) {
                if (swa_kv < 0)
                    swa_kv = static_cast<int>(kv_heads_arr[i]);
            } else if (global_kv < 0) {
                global_kv = static_cast<int>(kv_heads_arr[i]);
            }
        }
        if (global_kv > 0)
            cfg.num_kv_heads = global_kv;
        if (swa_kv > 0) {
            cfg.num_kv_heads_swa = swa_kv;
        } else {
            cfg.num_kv_heads_swa = cfg.num_kv_heads;
        }
    } else {
        cfg.num_kv_heads_swa = cfg.num_kv_heads;
    }
    cfg.use_gqa = (cfg.num_kv_heads != cfg.num_heads) || (cfg.num_kv_heads_swa != cfg.num_heads);

    // Dual RoPE frequency bases (global vs SWA layers)
    cfg.rope_theta_swa =
        static_cast<float>(loader.get_metadata_float(arch + ".rope.freq_base_swa", cfg.rope_theta));

    // RoPE dimension counts (both equal the full head dims here)
    cfg.rope_dim_count =
        static_cast<int>(loader.get_metadata_int(arch + ".rope.dimension_count", 0));
    cfg.rope_dim_count_swa =
        static_cast<int>(loader.get_metadata_int(arch + ".rope.dimension_count_swa", 0));

    return cfg;
}

// ============================================================================
// Spark-X2.5 (iFlytek SparkLLM, arch spark2_5)
// ============================================================================
// Mixed attention (3 SWA + 1 full), dual RoPE (SWA: full 256-dim @ 10k;
// full-attention: partial 64-dim @ 5M), per-head sigmoid output gate,
// GELU-gated FFN, tied embeddings.

ModelConfig parse_spark25_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);
    // GGUF 权重已是半拆 (split-half) 布局, 不可再做 neox 权重重排,
    // 否则会把半拆权重翻成交错布局, 与引擎的半拆 RoPE 配对冲突 → Q/K 错乱。
    // (同 Gemma4: "GGUF already stores weights in half-split format")
    cfg.use_neox_rope = false;
    cfg.rope_type = RopeType::NeoX;
    cfg.tie_embeddings = true;
    cfg.ffn_activation = ActivationType::GeGLU;
    cfg.ffn_type = FFNType::GeGLU;  // gelu(gate)*up (exact GELU, not tanh)

    // Sliding window attention
    cfg.n_swa = static_cast<int>(loader.get_metadata_int(arch + ".attention.sliding_window", 0));

    // SWA layer pattern (bool array: 1=SWA, 0=full attention)
    auto swa_pattern =
        loader.get_metadata_int_array(arch + ".attention.sliding_window_pattern", {});
    cfg.swa_layers.resize(cfg.num_layers, 0);
    for (size_t i = 0; i < swa_pattern.size() && i < (size_t)cfg.num_layers; ++i) {
        cfg.swa_layers[i] = static_cast<int>(swa_pattern[i]);
    }
    cfg.n_layer_kv_from_start = cfg.num_layers;  // every layer has its own KV

    // Dual RoPE: full-attention layers use rope.freq_base + rope.dimension_count
    // (partial rotary, 64 of 256 dims); SWA layers use the *_swa variants.
    cfg.rope_theta_swa =
        static_cast<float>(loader.get_metadata_float(arch + ".rope.freq_base_swa", cfg.rope_theta));
    cfg.rope_dim_count =
        static_cast<int>(loader.get_metadata_int(arch + ".rope.dimension_count", 0));
    cfg.rope_dim_count_swa =
        static_cast<int>(loader.get_metadata_int(arch + ".rope.dimension_count_swa", 0));

    // All layers share the same head geometry (attention.key_length = 256)
    cfg.head_dim_swa = cfg.head_dim;
    cfg.num_heads_swa = cfg.num_heads;
    cfg.num_kv_heads_swa = cfg.num_kv_heads;

    return cfg;
}

// ============================================================================
// Raon-1 mini (KRAFTON, Raon1MiniForCausalLM): hybrid RDA (linear, KDA-like
// with decoupled erase/write gates) + gated NoPE MLA, MoE (sigmoid routing),
// SiTU-GLU everywhere, 4-stream Raon-mHC residuals, untied lm_head.
// Layer topology comes from the per-layer attention.head_count_kv array
// (0 => RDA recurrent layer, 1 => MLA layer).
// The MLA "rope" tail (rope.dimension_count) is never rotated (NoPE).
// ============================================================================
ModelConfig parse_raon1_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);
    cfg.tie_embeddings = false;  // untied lm_head
    cfg.num_kv_heads = 1;        // MLA layers carry a single compressed KV chain
    cfg.ffn_type = FFNType::MoE;
    cfg.ffn_activation = ActivationType::SiTU;
    cfg.use_mla = true;
    cfg.use_ssm = true;
    cfg.rope_type = RopeType::None;  // NoPE: positional encoding is absent
    cfg.use_neox_rope = false;

    // Per-layer hybrid topology from attention.head_count_kv.
    auto kv_heads = loader.get_metadata_int_array(arch + ".attention.head_count_kv", {});
    cfg.head_count_kv.assign(kv_heads.begin(), kv_heads.end());
    if (cfg.head_count_kv.empty())
        cfg.head_count_kv.assign(cfg.num_layers, 1);  // scalar fallback: all MLA
    for (int h : cfg.head_count_kv) {
        if (h != 0 && h != 1) {
            LOG_WARN("raon1: unexpected attention.head_count_kv entry " + std::to_string(h) +
                     " (expected 0=RDA or 1=MLA)");
        }
    }

    // MLA low-rank dims
    cfg.kv_lora_rank =
        static_cast<int>(loader.get_metadata_int(arch + ".attention.kv_lora_rank", 0));
    cfg.q_lora_rank = static_cast<int>(loader.get_metadata_int(arch + ".attention.q_lora_rank", 0));
    cfg.mla_key_dim =
        static_cast<int>(loader.get_metadata_int(arch + ".attention.key_length_mla", 0));
    cfg.mla_value_dim =
        static_cast<int>(loader.get_metadata_int(arch + ".attention.value_length_mla", 0));
    // qk_rope_head_dim (NoPE: never rotated, but carried in the latent)
    cfg.rope_dimension_count =
        static_cast<int>(loader.get_metadata_int(arch + ".rope.dimension_count", 0));
    cfg.latent_rms_norm_eps = static_cast<float>(
        loader.get_metadata_float(arch + ".attention.latent_norm_rms_epsilon", 1e-6));

    // SSM / RDA recurrent branch
    cfg.ssm_conv_kernel = static_cast<int>(loader.get_metadata_int(arch + ".ssm.conv_kernel", 4));
    cfg.ssm_time_step_rank =
        static_cast<int>(loader.get_metadata_int(arch + ".ssm.time_step_rank", 128));
    cfg.kda_head_dim = static_cast<int>(loader.get_metadata_int(arch + ".kda.head_dim", 128));
    cfg.kda_value_dim = cfg.kda_head_dim;
    cfg.kda_gate_lower_bound =
        static_cast<float>(loader.get_metadata_float(arch + ".kda.gate_lower_bound", -5.0f));

    // MoE routing / expert dims
    cfg.n_expert = static_cast<int>(loader.get_metadata_int(arch + ".expert_count", 0));
    cfg.n_expert_used = static_cast<int>(loader.get_metadata_int(arch + ".expert_used_count", 0));
    cfg.moe_gating_func =
        static_cast<int>(loader.get_metadata_int(arch + ".expert_gating_func", 2));  // 2 = sigmoid
    cfg.moe_weights_scale =
        static_cast<float>(loader.get_metadata_float(arch + ".expert_weights_scale", 1.0f));
    cfg.moe_weights_norm = loader.get_metadata_int(arch + ".expert_weights_norm", 0) != 0;
    cfg.expert_feed_forward_length =
        static_cast<int>(loader.get_metadata_int(arch + ".expert_feed_forward_length", 0));
    if (cfg.expert_feed_forward_length == 0) {
        auto arr = loader.get_metadata_int_array(arch + ".expert_feed_forward_length", {});
        if (!arr.empty())
            cfg.expert_feed_forward_length = static_cast<int>(arr[0]);
    }
    cfg.expert_shared_feed_forward_length =
        static_cast<int>(loader.get_metadata_int(arch + ".expert_shared_feed_forward_length", 0));
    if (cfg.expert_shared_feed_forward_length == 0) {
        cfg.expert_shared_count =
            static_cast<int>(loader.get_metadata_int(arch + ".expert_shared_count", 1));
        cfg.expert_shared_feed_forward_length =
            cfg.expert_feed_forward_length * std::max(1, cfg.expert_shared_count);
    } else {
        cfg.expert_shared_count =
            static_cast<int>(loader.get_metadata_int(arch + ".expert_shared_count", 1));
    }
    cfg.expert_shared_count =
        static_cast<int>(loader.get_metadata_int(arch + ".expert_shared_count", 1));
    cfg.leading_dense_block_count =
        static_cast<int>(loader.get_metadata_int(arch + ".leading_dense_block_count", 0));

    // Raon-mHC: 4 streams, eps denominator, post gate magnitude, no sinkhorn.
    cfg.hc_count = static_cast<int>(loader.get_metadata_int(arch + ".hyper_connection.count", 4));
    cfg.hc_epsilon =
        static_cast<float>(loader.get_metadata_float(arch + ".hyper_connection.epsilon", 1e-5f));
    cfg.hc_magnitude =
        static_cast<float>(loader.get_metadata_float(arch + ".hyper_connection.magnitude", 2.0f));

    // SiTU-GLU activation
    cfg.situ_beta =
        static_cast<float>(loader.get_metadata_float(arch + ".activation.situ_beta", 4.0f));
    cfg.situ_linear_beta =
        static_cast<float>(loader.get_metadata_float(arch + ".activation.situ_linear_beta", 25.0f));

    LOG_INFO("raon1: layers=" + std::to_string(cfg.num_layers) + " rda=" +
             std::to_string(std::count(cfg.head_count_kv.begin(), cfg.head_count_kv.end(), 0)) +
             " mla=" +
             std::to_string(std::count(cfg.head_count_kv.begin(), cfg.head_count_kv.end(), 1)) +
             " experts=" + std::to_string(cfg.n_expert) + "/" + std::to_string(cfg.n_expert_used) +
             " hc=" + std::to_string(cfg.hc_count) + " situ=(" + std::to_string(cfg.situ_beta) +
             ", " + std::to_string(cfg.situ_linear_beta) + ")");
    return cfg;
}

// ============================================================================
// Hunyuan-dense (Tencent HunYuanDenseV1, e.g. Hy-MT2-7B): plain GQA decoder
// with per-head Q/K RMSNorm (QK-norm) applied AFTER RoPE — the reverse of the
// Qwen3 order — and tied embeddings. Mirrors llama.cpp arch "hunyuan-dense"
// (LLM_ARCH_HUNYUAN_DENSE → NEOX rope, no weight permute: the GGUF stores Q/K
// in the HF rotate-half layout, like phimoe/lfm2). The NTK-aware alpha scaling
// is already baked into rope.freq_base at conversion time (e.g. 11158840.0 for
// 7B) and scaling.type is "none", so rope_theta is used as-is.
// ============================================================================
ModelConfig parse_hunyuan_dense_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);
    cfg.tie_embeddings = true;
    cfg.use_neox_rope = false;  // GGUF Q/K already in half-split (rotate-half) layout
    cfg.rope_type = RopeType::NeoX;
    cfg.use_qk_norm = true;
    cfg.qk_norm_after_rope = true;  // Tencent: RoPE first, then Q/K RMSNorm
    cfg.ffn_type = FFNType::SiLUGated;
    cfg.ffn_activation = ActivationType::SiLU_GELU;
    return cfg;
}

// ============================================================================
// Olala 7A1B — hybrid Mamba3-MIMO ('M') + Diff-TPA-V2 ('V') + latent MoE with
// geodesic residual. Each block is mixer -> geodesic -> MoE -> geodesic; there
// is no final norm (lm_head directly follows the last block).
// ============================================================================
// Inkling-2-Mini: looped (24 physical layers -> 48 visits) MoE transformer with
// hybrid SWA/full attention, relative-position logits + learned sinks, shortconv,
// and cross-pass message controllers. No RoPE.
ModelConfig parse_inkling2_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);
    cfg.tie_embeddings = false;
    cfg.use_gqa = true;
    cfg.ffn_type = FFNType::MoE;
    cfg.rope_type = RopeType::None;
    cfg.final_norm = true;

    // block_count in this GGUF is the LOGICAL visit count (48). Keep all 48
    // execution layers (each visit owns a KV/conv slot); weights are shared
    // per physical layer via loop_phys_layers when the model loads tensors.
    cfg.loop_start = static_cast<int>(loader.get_metadata_int(arch + ".loop.core_start", 0));
    cfg.loop_end = static_cast<int>(loader.get_metadata_int(arch + ".loop.core_end", 0));
    cfg.loop_count = static_cast<int>(loader.get_metadata_int(arch + ".num_loops", 1));
    cfg.loop_gate_rank = static_cast<int>(loader.get_metadata_int(arch + ".loop.gate_rank", 0));
    if (cfg.loop_count > 1 && cfg.loop_end > cfg.loop_start) {
        cfg.loop_phys_layers =
            cfg.num_layers - (cfg.loop_count - 1) * (cfg.loop_end - cfg.loop_start);
    }

    cfg.attn_res_block_size =
        static_cast<int>(loader.get_metadata_int(arch + ".attn_res.block_size", 6));
    cfg.qk_clip = static_cast<float>(loader.get_metadata_float(arch + ".attention.qk_clip", 0.0));
    cfg.relative_clip =
        static_cast<float>(loader.get_metadata_float(arch + ".attention.relative_clip", 0.0));
    cfg.relative_length =
        static_cast<int>(loader.get_metadata_int(arch + ".attention.relative_length", 0));
    cfg.relative_extent =
        static_cast<int>(loader.get_metadata_int(arch + ".attention.relative_extent", 0));
    cfg.log_scale_alpha =
        static_cast<float>(loader.get_metadata_float(arch + ".attention.log_scale_alpha", 0.0));
    cfg.log_scale_floor =
        static_cast<float>(loader.get_metadata_float(arch + ".attention.log_scale_floor", 0.0));
    cfg.n_swa = static_cast<int>(loader.get_metadata_int(arch + ".attention.sliding_window", 0));

    auto pattern = loader.get_metadata_int_array(arch + ".attention.sliding_window_pattern", {});
    if (!pattern.empty())
        cfg.swa_layers = pattern;

    // head counts are per-layer arrays in this GGUF; get_metadata_int cannot read arrays.
    auto head_arr = loader.get_metadata_int_array(arch + ".attention.head_count", {});
    auto kv_arr = loader.get_metadata_int_array(arch + ".attention.head_count_kv", {});
    if (!head_arr.empty())
        cfg.num_heads = head_arr[0];
    if (!kv_arr.empty()) {
        cfg.num_kv_heads = kv_arr[0];
        cfg.num_kv_heads_per_layer.assign(kv_arr.begin(), kv_arr.end());
    }

    cfg.n_expert = static_cast<int>(loader.get_metadata_int(arch + ".expert_count", 128));
    cfg.n_expert_used = static_cast<int>(loader.get_metadata_int(arch + ".expert_used_count", 8));
    cfg.expert_feed_forward_length =
        static_cast<int>(loader.get_metadata_int(arch + ".expert_feed_forward_length", 1152));
    cfg.moe_weights_scale =
        static_cast<float>(loader.get_metadata_float(arch + ".expert_weights_scale", 8.0));
    cfg.moe_gating_func = 2;  // SIGMOID

    cfg.situ_beta =
        static_cast<float>(loader.get_metadata_float(arch + ".activation.situ_beta", 4.0));
    cfg.situ_linear_beta =
        static_cast<float>(loader.get_metadata_float(arch + ".activation.situ_linear_beta", 25.0));
    cfg.shortconv_l_cache =
        static_cast<int>(loader.get_metadata_int(arch + ".shortconv.l_cache", 4));
    cfg.f_final_logit_softcapping =
        static_cast<float>(loader.get_metadata_float(arch + ".final_logit_softcapping", 30.0));

    return cfg;
}

ModelConfig parse_olala_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);
    cfg.tie_embeddings = false;
    cfg.use_gqa = true;
    cfg.ffn_type = FFNType::MoE;
    cfg.use_ssm = true;
    cfg.final_norm = false;
    cfg.rope_type = RopeType::NeoX;  // Mamba3 rotary on q/k pairs; V uses no standard rope

    cfg.layer_types = loader.get_metadata_str(arch + ".layer_types", "");
    cfg.ssm_inner_size = static_cast<int>(loader.get_metadata_int(arch + ".ssm.inner_size", 3072));
    cfg.ssm_state_size = static_cast<int>(loader.get_metadata_int(arch + ".ssm.state_size", 128));
    cfg.ssm_group_count = static_cast<int>(loader.get_metadata_int(arch + ".ssm.group_count", 1));
    cfg.ssm_time_step_rank =
        static_cast<int>(loader.get_metadata_int(arch + ".ssm.time_step_rank", 64));
    cfg.mamba_mimo_dim = static_cast<int>(loader.get_metadata_int(arch + ".mamba_mimo_dim", 4));
    cfg.mamba_headdim = static_cast<int>(loader.get_metadata_int(arch + ".mamba_headdim", 64));
    cfg.num_signal_heads =
        static_cast<int>(loader.get_metadata_int(arch + ".num_signal_heads", 36));
    cfg.num_noise_heads = static_cast<int>(loader.get_metadata_int(arch + ".num_noise_heads", 12));
    cfg.num_rope_angles = static_cast<int>(loader.get_metadata_int(arch + ".num_rope_angles", 32));
    cfg.tpa_rank = static_cast<int>(loader.get_metadata_int(arch + ".tpa_rank", 4));
    cfg.moe_latent_size = static_cast<int>(loader.get_metadata_int(arch + ".moe_latent_size", 384));
    cfg.attn_logit_softcapping =
        static_cast<float>(loader.get_metadata_float(arch + ".attn_logit_softcapping", 150.0f));
    cfg.gate_bias = static_cast<float>(loader.get_metadata_float(arch + ".gate_bias", 1.15f));
    cfg.zero_centered_gamma = loader.get_metadata_int(arch + ".zero_centered_gamma", 0) != 0;

    // MoE routing / expert dims (reuse existing MoE config fields)
    cfg.n_expert = static_cast<int>(loader.get_metadata_int(arch + ".expert_count", 256));
    cfg.n_expert_used = static_cast<int>(loader.get_metadata_int(arch + ".expert_used_count", 6));
    cfg.moe_gating_func =
        static_cast<int>(loader.get_metadata_int(arch + ".expert_gating_func", 2));
    cfg.moe_weights_scale =
        static_cast<float>(loader.get_metadata_float(arch + ".expert_weights_scale", 2.45f));
    cfg.expert_feed_forward_length =
        static_cast<int>(loader.get_metadata_int(arch + ".expert_feed_forward_length", 768));
    cfg.expert_shared_feed_forward_length = static_cast<int>(
        loader.get_metadata_int(arch + ".expert_shared_feed_forward_length", 1536));
    cfg.expert_shared_count =
        static_cast<int>(loader.get_metadata_int(arch + ".expert_shared_count", 1));

    LOG_INFO("olala: layers=" + std::to_string(cfg.num_layers) + " M/V layer_types='" +
             cfg.layer_types + "'" + " experts=" + std::to_string(cfg.n_expert) + "/" +
             std::to_string(cfg.n_expert_used) + " latent=" + std::to_string(cfg.moe_latent_size) +
             " mimo_R=" + std::to_string(cfg.mamba_mimo_dim));
    return cfg;
}

// Muse-Spark (MobileLLM-R2): llama-shaped GQA (32 heads / 8 KV, head_dim 64)
// with per-head QK-norm, latent-MoE FFN (a single expert, so the router is a
// no-op), sandwich weightless post norms and norm-preserving residual scalings.
// The authoritative graph is llama.cpp src/models/muse-spark.cpp.
ModelConfig parse_muse_spark_config(ModelLoader& loader, const std::string& arch) {
    auto cfg = parse_common_gguf_config(loader, arch);

    cfg.use_gqa = true;
    cfg.use_qk_norm = true;
    cfg.ffn_type = FFNType::SiLUGated;
    // llama.cpp: llama_model_rope_type(MUSE_SPARK) == LLAMA_ROPE_TYPE_NORM
    // (consecutive-pair rotation on llama-style permuted Q/K rows), which Forge
    // reproduces by inverse-permuting those rows at load time (use_neox_rope).
    cfg.rope_type = RopeType::Standard;
    cfg.use_neox_rope = true;

    cfg.normalize_token_embeddings = true;
    cfg.f_output_logit_scale =
        static_cast<float>(loader.get_metadata_float(arch + ".logit_scale", 1.0));
    cfg.f_final_logit_softcapping =
        static_cast<float>(loader.get_metadata_float(arch + ".final_logit_softcapping", 0.0));
    cfg.post_norm_eps =
        static_cast<float>(loader.get_metadata_float(arch + ".post_norm_epsilon", 0.0));
    if (cfg.post_norm_eps <= 0.0f)
        cfg.post_norm_eps = cfg.rms_norm_eps;

    cfg.n_expert = static_cast<int>(loader.get_metadata_int(arch + ".expert_count", 1));
    cfg.n_expert_used = static_cast<int>(loader.get_metadata_int(arch + ".expert_used_count", 1));
    cfg.n_ff_exp =
        static_cast<int>(loader.get_metadata_int(arch + ".expert_feed_forward_length", 0));
    cfg.expert_feed_forward_length = cfg.n_ff_exp;
    if (cfg.n_ff_exp > 0)
        cfg.intermediate_dim = cfg.n_ff_exp;
    cfg.moe_latent_size = static_cast<int>(loader.get_metadata_int(arch + ".moe_latent_size", 0));
    cfg.moe_gating_func =
        static_cast<int>(loader.get_metadata_int(arch + ".expert_gating_func", 0));
    cfg.moe_weights_norm = loader.get_metadata_int(arch + ".expert_weights_norm", 0) != 0;
    cfg.moe_weights_scale =
        static_cast<float>(loader.get_metadata_float(arch + ".expert_weights_scale", 1.0));

    // attention.sliding_window == context_length and the pattern is all ones:
    // every layer is effectively full attention, so n_swa stays 0 (base KV cache).

    LOG_INFO("muse-spark: layers=" + std::to_string(cfg.num_layers) + " hidden=" +
             std::to_string(cfg.hidden_dim) + " heads=" + std::to_string(cfg.num_heads) + "/" +
             std::to_string(cfg.num_kv_heads) + " head_dim=" + std::to_string(cfg.head_dim) +
             " latent=" + std::to_string(cfg.moe_latent_size) +
             " n_ff_exp=" + std::to_string(cfg.n_ff_exp));
    return cfg;
}

}  // namespace forge
