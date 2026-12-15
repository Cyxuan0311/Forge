#include "forge/inference/graph/lfm_graph_builder.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "forge/cuda_kernels.h"
#include "forge/engines/transformer_engine.h"
#include "forge/inference/graph/graph_decode_kit.h"
#include "forge/inference/graph/graph_runtime_state.h"
#include "forge/model.h"
#include "forge/op_enum.h"
#include "forge/operator_attention.h"
#include "forge/operators.h"
#include "forge/tensor.h"

namespace forge {

// Node references use negative indices, matching GraphNode::input_indices.
inline int ref(int node_idx) {
    return -(node_idx + 1);
}

namespace {

// Width of the shortconv depthwise kernel: cfg.shortconv_l_cache, else derived
// from the conv weight shape, else the LFM2 default of 3 (llama.cpp conv_L_cache).
int conv_kernel_width(const ModelConfig& cfg, const LayerWeights& lw) {
    if (cfg.shortconv_l_cache > 0)
        return cfg.shortconv_l_cache;
    auto w = lw.shortconv_conv();
    if (w && w->shape().size() == 2 && w->shape()[1] > 1)
        return static_cast<int>(w->shape()[1]);
    return 3;
}

// LFM3 partial RoPE node: Gemma4 math (q_scale 1.0) with an optional per-dim
// freq-factor divisor (rope_freqs). SWA layers pass freq_factors == nullptr and
// rope_theta_swa instead. params layout (mirrors rope_lfm3_kernel_dst):
//   [0] is_q, [1] num_h, [2] head_dim, [4..5] start_pos i64, [6..7] theta,
//   [8] dev_type, [9..10] freq_factors device ptr, [11..12] dev_dyn ptr (capture).
int emit_lfm3_rope_node(const GraphBuildContext& bctx, int input_idx, int num_h, bool is_q,
                        float theta, const float* freq_factors) {
    ComputeGraph& graph = bctx.graph;
    const DeviceType dev = bctx.device;
    int32_t params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
    params[0] = is_q ? 1 : 0;
    params[1] = num_h;
    params[2] = bctx.config.head_dim;
    float theta_f = theta;
    std::memcpy(params + 6, &theta_f, sizeof(float));
    params[8] = (dev == DeviceType::CUDA) ? 1 : 0;
    std::memcpy(params + 9, &freq_factors, sizeof(void*));
    if (bctx.dev_dyn_params) {
        std::memcpy(params + 11, &bctx.dev_dyn_params, sizeof(void*));
    }
    int rope_idx = graph.add_node("rope", OpType::ROPE_LFM3, {ref(input_idx)}, params, dev);
    bctx.record_start_pos_slot(rope_idx, 4);
    return rope_idx;
}

}  // namespace

int LfmGraphBuilder::build_layer(const GraphBuildContext& bctx) {
    ComputeGraph& graph = bctx.graph;
    const auto& cfg = bctx.config;
    const auto& lw = bctx.weights;
    const DeviceType dev = bctx.device;

    // M4: kit 路径为 FullAttention 层默认路径（用 hooks 注入 lfm 系差异: attn_q/k/v
    // 访问器、QK-Norm、ROPE_LFM3、headwise gate、post-attn-norm）。FORGE_NO_KIT_LAYER=1
    // 回退到手工路径。shortconv 层始终手写。
    if (lw.layer_type == LayerType::FullAttention && std::getenv("FORGE_NO_KIT_LAYER") == nullptr) {
        DecodeKitConfig kcfg;
        kcfg.num_heads = cfg.num_heads;
        kcfg.num_kv_heads = cfg.num_kv_heads;
        kcfg.head_dim = cfg.head_dim;
        kcfg.rope_theta = cfg.rope_theta;
        kcfg.use_neox_rope = (cfg.rope_type == RopeType::NeoX);
        kcfg.rope_rot_dim = cfg.rope_dimension_count;
        DecodeLayerHooks h;
        h.use_attn_qkv_accessors = true;  // attn_q/attn_k/attn_v/attn_output
        // QK-Norm 在 attn_q_norm/attn_k_norm 存在时应用（lfm2/lfm3 都有, 由
        // emit_decode_layer 内部按权重存在性守卫）。
        h.use_qk_norm = true;
        if (is_lfm3_) {
            h.attn_gate = DecodeLayerHooks::AttnGate::HeadwiseMulHead;
            h.post_attn_norm = true;
            h.rope = [](const GraphBuildContext& b, int src, int is_q, int num_h) -> int {
                const auto& c = b.config;
                const bool is_swa = b.layer_idx < static_cast<int>(c.swa_layers.size()) &&
                                    c.swa_layers[b.layer_idx] == 1;
                const float theta = is_swa ? c.rope_theta_swa : c.rope_theta;
                const float* freq = nullptr;
                if (!is_swa && b.lfm3_freq_factors && *b.lfm3_freq_factors) {
                    const TensorPtr& rf = *b.lfm3_freq_factors;
                    if (rf->device() == b.device)
                        freq = static_cast<const float*>(rf->data());
                }
                return emit_lfm3_rope_node(b, src, num_h, is_q == 1, theta, freq);
            };
        }
        return emit_decode_layer(bctx, kcfg, h);
    }

    // Pre-attention norm (shared by both layer kinds).
    int attn_w_idx = graph.add_input(lw.attn_norm());
    int32_t eps_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
    std::memcpy(eps_params, &cfg.rms_norm_eps, sizeof(float));
    int normed_idx = graph.add_node("attn_norm", OpType::RMS_NORM, {bctx.hidden_idx, attn_w_idx},
                                    eps_params, dev);

    const int op_out_idx = (lw.layer_type == LayerType::FullAttention)
                               ? build_attention(bctx, normed_idx)
                               : build_shortconv(bctx, normed_idx);

    // Residual add. LFM3 sandwich-norm models apply rms_norm(post_attention_norm)
    // to the attention output BEFORE the residual add.
    int after_attn_idx;
    if (is_lfm3_ && lw.post_attention_norm()) {
        int pan_w_idx = graph.add_input(lw.post_attention_norm());
        int32_t pan_eps[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
        std::memcpy(pan_eps, &cfg.rms_norm_eps, sizeof(float));
        int pan_idx = graph.add_node("post_attn_norm", OpType::RMS_NORM,
                                     {ref(op_out_idx), pan_w_idx}, pan_eps, dev);
        after_attn_idx = graph.add_node("residual_add", OpType::ADD,
                                        {bctx.hidden_idx, ref(pan_idx)}, nullptr, dev);
    } else {
        after_attn_idx = graph.add_node("residual_add", OpType::ADD,
                                        {bctx.hidden_idx, ref(op_out_idx)}, nullptr, dev);
    }
    // Skip FFN weights missing -> identity layer (matches Lfm2Engine::apply_ffn).
    if (!lw.w1() || !lw.w3() || !lw.w2())
        return after_attn_idx;
    return emit_ffn(bctx, after_attn_idx);
}

int LfmGraphBuilder::build_attention(const GraphBuildContext& bctx, int normed_idx) {
    ComputeGraph& graph = bctx.graph;
    const auto& cfg = bctx.config;
    const auto& lw = bctx.weights;
    const DeviceType dev = bctx.device;

    DecodeKitConfig kcfg;
    kcfg.num_heads = cfg.num_heads;
    kcfg.num_kv_heads = cfg.num_kv_heads;
    kcfg.head_dim = cfg.head_dim;
    kcfg.rope_theta = cfg.rope_theta;
    // LFM2/LFM3 stores Q/K in the HF rotate-half layout, so load-time inverse
    // permute is skipped (use_neox_rope=false in the parser). But the compute
    // pairing must still be NeoX half-split; that is driven by rope_type, not by
    // use_neox_rope. Using the parser flag here would rotate interleaved and
    // silently corrupt the full-attention layers.
    kcfg.use_neox_rope = (cfg.rope_type == RopeType::NeoX);
    kcfg.rope_rot_dim = cfg.rope_dimension_count;

    // Q/K/V projections. Phase 11-B4: 共享一次 x 量化 (仅 decode / Q4_0|Q4_K|Q8_0 / 无分发覆写时)。
    maybe_emit_shared_x_quant(bctx, normed_idx);
    int q_idx = graph.add_node("q_proj", OpType::MUL_MAT_TRANSB,
                               {ref(normed_idx), graph.add_input(lw.attn_q())}, nullptr, dev);
    int k_idx = graph.add_node("k_proj", OpType::MUL_MAT_TRANSB,
                               {ref(normed_idx), graph.add_input(lw.attn_k())}, nullptr, dev);
    int v_idx = graph.add_node("v_proj", OpType::MUL_MAT_TRANSB,
                               {ref(normed_idx), graph.add_input(lw.attn_v())}, nullptr, dev);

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

    // LFM3 uses a proportional RoPE driven by global rope_freqs (full-attention
    // layers) or a full rotation with rope_theta_swa (SWA layers). LFM2 uses the
    // standard RoPE node.
    // SWA predicate: cfg.swa_layers marks 1 per sliding-window layer (same
    // convention model.cpp uses for the imperative path).
    const bool is_swa = bctx.layer_idx < static_cast<int>(cfg.swa_layers.size()) &&
                        cfg.swa_layers[bctx.layer_idx] == 1;
    const float rope_theta = is_swa ? cfg.rope_theta_swa : cfg.rope_theta;
    // rope_freqs is [head_dim/2] divisors indexed by dim d (values 1e30 freeze a
    // dim). The engine passes rope_freqs_->data() with NO offset — do not add one.
    // It must also live on the same device as the rope kernel: a host tensor's
    // pointer cannot be dereferenced by the CUDA kernel.
    const float* freq_factors = nullptr;
    if (!is_swa && bctx.lfm3_freq_factors && *bctx.lfm3_freq_factors) {
        const TensorPtr& rf = *bctx.lfm3_freq_factors;
        // Only usable when the factors already live on the kernel's device: a host
        // pointer can't be dereferenced by the CUDA kernel and vice versa.
        if (rf->device() == dev)
            freq_factors = static_cast<const float*>(rf->data());
    }

    int q_rope_idx, k_rope_idx;
    if (is_lfm3_) {
        q_rope_idx = emit_lfm3_rope_node(bctx, q_idx, cfg.num_heads, /*is_q=*/true, rope_theta,
                                         freq_factors);
        k_rope_idx = emit_lfm3_rope_node(bctx, k_idx, cfg.num_kv_heads, /*is_q=*/false, rope_theta,
                                         freq_factors);
    } else {
        q_rope_idx = emit_rope_node(bctx, q_idx, /*is_q=*/1, cfg.num_heads, kcfg);
        k_rope_idx = emit_rope_node(bctx, k_idx, /*is_q=*/0, cfg.num_kv_heads, kcfg);
    }

    KVNodes kv = emit_kv_nodes(bctx, k_rope_idx, v_idx);  // keep KV write for store update

    // Production FLASH_ATTN_GQA node (launches launch_flash_attention_gqa_decode via the dst
    // kernel).
    int attn_idx = emit_flash_attn_node(bctx, q_rope_idx, kv, kcfg);

    // LFM3 per-head sigmoid output gate: attn_out *= sigmoid(gate), gate[s,h]
    // broadcast across head_dim. Applied BEFORE out_proj (matches Lfm3Engine).
    if (is_lfm3_) {
        int gate_w_idx = graph.add_input(lw.attn_gate());
        int gate_idx = graph.add_node("attn_gate", OpType::MUL_MAT_TRANSB,
                                      {ref(normed_idx), gate_w_idx}, nullptr, dev);
        int gated_idx = graph.add_node("attn_gate_mul", OpType::SIGMOID_MUL_HEAD,
                                       {ref(gate_idx), ref(attn_idx)}, nullptr, dev);
        return graph.add_node("out_proj", OpType::MUL_MAT_TRANSB,
                              {ref(gated_idx), graph.add_input(lw.attn_output())}, nullptr, dev);
    }

    return graph.add_node("out_proj", OpType::MUL_MAT_TRANSB,
                          {ref(attn_idx), graph.add_input(lw.attn_output())}, nullptr, dev);
}

int LfmGraphBuilder::build_shortconv(const GraphBuildContext& bctx, int normed_idx) {
    ComputeGraph& graph = bctx.graph;
    const auto& cfg = bctx.config;
    const auto& lw = bctx.weights;
    const DeviceType dev = bctx.device;
    const int layer = bctx.layer_idx;
    const int H = cfg.hidden_dim;
    const int KW = conv_kernel_width(cfg, lw);
    const int SR = KW - 1;  // recurrent state rows

    // Persistent conv state. The window MUST be the engine's own buffer: the
    // imperative prefill path (Lfm2Engine::shortconv_*) advances that buffer, and
    // the decode graph has to continue from exactly where the prefill stopped.
    // Keeping a builder-private copy (the original design) made every graph
    // decode start from a zeroed/stale window -- the probe decode at start_pos=2
    // left rows that the following prefill never fed in, so the first replayed
    // token was already wrong ("Paris is on the capital of France?" instead of
    // "Paris."). Only fall back to a private buffer when no engine is attached
    // (bare-builder tests).
    int64_t start_pos = bctx.runtime ? bctx.runtime->start_pos : 0;
    const int seq_len = bctx.seq_len;
    const int64_t seq_id = bctx.runtime ? bctx.runtime->seq_id : 0;
    // A fresh sequence / re-prefill always starts at position 0; anything else
    // continues the window the prefill just wrote.
    const bool reset_state = (start_pos == 0);

    TensorPtr state;
    if (bctx.engine) {
        state = bctx.engine->graph_recurrent_state(seq_id, layer, dev, SR, H, reset_state);
        // The baked pointer belongs to this seq_id's buffer; ask GraphRuntime to
        // drop the cached graph when the sequence changes.
        if (bctx.baked_seq_slot)
            *bctx.baked_seq_slot = seq_id;
    }
    if (!state) {
        if (static_cast<int>(conv_states_.size()) <= layer) {
            conv_states_.resize(static_cast<size_t>(layer) + 1);
            conv_next_pos_.resize(conv_states_.size(), -1);
        }
        auto& own = conv_states_[layer];
        if (!own || own->shape()[0] != SR || own->shape()[1] != H || own->device() != dev) {
            own = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{SR, H}, dev);
            own->zero_();
            conv_next_pos_[layer] = -1;
        }
        if (conv_next_pos_[layer] != start_pos)
            own->zero_();
        conv_next_pos_[layer] = start_pos + seq_len;
        state = own;
    }

    // bcx = in_proj(normed): [T, 3H], row layout [b | c | x].
    int bcx_idx =
        graph.add_node("shortconv_in_proj", OpType::MUL_MAT_TRANSB,
                       {ref(normed_idx), graph.add_input(lw.shortconv_in_proj())}, nullptr, dev);

    // Two reads of the same packed buffer: bx = b ⊙ x (conv input), gate = c.
    int32_t split_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
    split_params[0] = 0;
    int bx_idx =
        graph.add_node("shortconv_bx", OpType::LFM_BCX_SPLIT, {ref(bcx_idx)}, split_params, dev);
    split_params[0] = 1;
    int gate_idx =
        graph.add_node("shortconv_gate", OpType::LFM_BCX_SPLIT, {ref(bcx_idx)}, split_params, dev);

    // Causal conv1d: conv_state pointer baked into op_params (the same trick
    // qwen35 uses). The recurrent state must persist across decode steps, so the
    // pointer is stable for the graph's lifetime.
    int32_t conv_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
    void* state_ptr = state->data();
    std::memcpy(conv_params + 0, &state_ptr, sizeof(void*));
    conv_params[2] = H;
    conv_params[3] = KW;
    int conv_w_idx = graph.add_input(lw.shortconv_conv());
    int y_idx = graph.add_node("shortconv_conv1d", OpType::SSM_CONV1D, {ref(bx_idx), conv_w_idx},
                               conv_params, dev);

    // y = c ⊙ conv_out
    int gated_idx = graph.add_node("shortconv_gate_mul", OpType::MUL, {ref(gate_idx), ref(y_idx)},
                                   nullptr, dev);

    return graph.add_node("shortconv_out_proj", OpType::MUL_MAT_TRANSB,
                          {ref(gated_idx), graph.add_input(lw.shortconv_out_proj())}, nullptr, dev);
}

int LfmGraphBuilder::build_output(ComputeGraph& graph, int hidden_idx, const ModelWeights& weights,
                                  const ModelConfig& cfg, DeviceType dev) {
    int out_norm_w_idx = graph.add_input(weights.output_norm);
    int32_t eps_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
    std::memcpy(eps_params, &cfg.rms_norm_eps, sizeof(float));
    int norm_idx = graph.add_node("output_norm", OpType::RMS_NORM,
                                  {ref(hidden_idx), out_norm_w_idx}, eps_params, dev);

    auto output_weight = weights.output_weight;
    if (!output_weight && cfg.tie_embeddings) {
        output_weight = weights.token_embedding;
    }
    int logits_idx = graph.add_node("output_proj", OpType::OUTPUT_PROJ,
                                    {ref(norm_idx), graph.add_input(output_weight)}, nullptr, dev);

    return logits_idx;
}

}  // namespace forge
