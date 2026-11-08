#include "forge/inference/graph/gemma4_graph_builder.h"

#include <cstring>

#include "forge/engines/gemma4_engine.h"
#include "forge/inference/graph/graph_decode_kit.h"
#include "forge/inference/layers/gemma4_moe.h"
#include "forge/inference/tensor_device_utils.h"
#include "forge/kv_cache_dtype.h"
#include "forge/op_enum.h"
#include "forge/operators.h"

namespace forge {

// 图内节点引用使用负数编码, 与 GraphNode::input_indices 约定一致。
inline int ref(int node_idx) { return -(node_idx + 1); }

// LayerExecutionContext 持有 `const ForwardRequest&`（引用, 见
// layer_execution_context.h）。因此 req 必须由调用方在其栈帧内持有, 闭包执行期间
// 一直存活; 绝不能在 helper 里建局部 req 再返回引用 —— 那样会悬垂（此前实测
// decode 读到 ~9.6e13 的垃圾 start_pos, 仅 DBG 打印时读到的还是活值, 极具迷惑性）。
// 这里只负责把「存活的 req」包成 context。
inline LayerExecutionContext make_lctx(const ModelConfig& cfg, const LayerWeights& lw,
                                      const ForwardRequest& req, int layer_idx,
                                      DeviceType dev) {
    return LayerExecutionContext{cfg, lw, req, layer_idx, DeviceTarget{dev}};
}

// 从共享 GraphRuntimeState 构建一份按值持有的 ForwardRequest（start_pos / seq_id
// 由 GraphRuntime 每步前刷新）。返回按值, 调用方存进自己的栈变量即可全程引用。
inline ForwardRequest make_lctx_req(GraphRuntimeStatePtr runtime, int seq_len) {
    ForwardRequest req;
    req.n_tokens = seq_len;
    req.start_pos = runtime ? runtime->start_pos : 0;
    req.seq_id = runtime ? runtime->seq_id : 0;
    req.is_prefill = seq_len > 1;
    req.rope_pos_offset = 0;
    return req;
}

TensorPtr Gemma4GraphBuilder::ones_weight(int head_dim, DeviceType dev) {
    auto it = v_norm_ones_.find(head_dim);
    if (it != v_norm_ones_.end())
        return it->second;
    auto cpu =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{head_dim}, DeviceType::CPU);
    float* p = static_cast<float*>(cpu->data());
    for (int i = 0; i < head_dim; ++i)
        p[i] = 1.0f;
    auto dev_t = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{head_dim}, dev);
    dev_t->copy_from(*cpu);
    v_norm_ones_[head_dim] = dev_t;
    return dev_t;
}

int Gemma4GraphBuilder::build_layer(const GraphBuildContext& bctx) {
    ComputeGraph& graph = bctx.graph;
    const int hidden_idx = bctx.hidden_idx;
    const DeviceType dev = bctx.device;
    auto engine = bctx.engine;
    auto runtime = bctx.runtime;
    const auto& cfg = bctx.config;
    const auto& lw = bctx.weights;
    const int layer_idx = bctx.layer_idx;
    const int seq_len = bctx.seq_len;

    // RMS_NORM 的 eps 烘焙进 op_params（与 llama builder 同约定）。
    float eps = cfg.rms_norm_eps;
    int32_t eps_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
    std::memcpy(eps_params, &eps, sizeof(float));

    // ---- Attention norm ----
    int attn_norm_w_idx = graph.add_input(lw.attn_norm());
    int attn_normed_idx =
        graph.add_node("attn_norm", OpType::RMS_NORM,
                       {hidden_idx, attn_norm_w_idx}, eps_params, dev);

    // ---- Attention 几何（与 Gemma4Attention::attend 一致）----
    const bool is_swa_layer =
        (layer_idx < static_cast<int>(cfg.swa_layers.size()) && cfg.swa_layers[layer_idx] == 1);
    const bool has_kv = (layer_idx < cfg.n_layer_kv_from_start);
    const int head_dim = is_swa_layer ? cfg.head_dim_swa : cfg.head_dim;
    const int num_heads = is_swa_layer ? cfg.num_heads_swa : cfg.num_heads;
    const int num_kv_heads = cfg.kv_heads_for_layer(layer_idx, is_swa_layer);

    // 实际读取 KV 的层: 无自有 KV 的层（Gemma4 共享-KV）从源层 store 读, 与
    // attend() 完全一致（SWA 共享层取 n_layer_kv_from_start-2, 全共享层取 -1）。
    const int read_layer =
        has_kv ? layer_idx
               : (is_swa_layer ? cfg.n_layer_kv_from_start - 2
                               : cfg.n_layer_kv_from_start - 1);
    const bool read_is_swa =
        (read_layer < static_cast<int>(cfg.swa_layers.size()) &&
         cfg.swa_layers[read_layer] == 1);
    const int read_num_kv_heads = cfg.kv_heads_for_layer(read_layer, read_is_swa);
    const int read_head_dim = read_is_swa ? cfg.head_dim_swa : cfg.head_dim;

    DecodeKitConfig kcfg;
    kcfg.num_heads = num_heads;
    kcfg.num_kv_heads = read_num_kv_heads;
    kcfg.head_dim = read_head_dim;
    kcfg.rope_theta = is_swa_layer ? cfg.rope_theta_swa : cfg.rope_theta;
    // typed 分支门控（与整块闭包互斥）。
    // FP32 KV: SWA 层启用 ring, 走 ring gather（原有路径）。
    // F16 KV（默认）: ring 被禁用（量化 store 没有实时 FP32 mirror, ring wrap 会
    // 覆盖 dequantize_layer 增量游标之下的物理行）, 窗口改在读取侧执行。现在由
    // emit_kv_nodes 的 linear tail-window gather typed 节点等价表达, 因此 F16 也
    // 放行 —— 注意力输入改用 FP32 mirror（与命令式 scaled_dot_product_attention
    // 的 FP32 K/V 一致）, 不再是 FP16 fused-decode 快通道。
    // kv_memory 对所有架构非空（paged 时才有意义）, 正确判定是 is_paged()。
    const bool kv_read_ring = bctx.kv_cache.use_ring_buffer(read_layer);
    const bool kv_f16 = bctx.kv_cache.kv_dtype() == KVCacheDType::F16;
    // A/B veto: fall back to the whole-layer attention closure (pre-fix path).
    const bool f16_typed_allowed =
        kv_f16 && std::getenv("FORGE_NO_G4_F16_TYPED") == nullptr;
    const bool attn_typed =
        dev == DeviceType::CUDA && seq_len == 1 &&
        !(bctx.kv_memory && bctx.kv_memory->is_paged()) &&
        (bctx.kv_cache.kv_dtype() == KVCacheDType::FP32 ||
         (kv_f16 && f16_typed_allowed)) &&
        num_kv_heads < num_heads &&
        (!read_is_swa || kv_read_ring || f16_typed_allowed) &&
        lw.wq() && lw.wk() && lw.wv() && lw.wo();
    // F16 且非 ring 的 SWA read 层: 线性窗口 = min(n_swa, store 行数)。
    // 非 SWA 层传 0（读整块 FP32 mirror, kv_len 用 end_pos）。
    const int linear_window =
        (kv_f16 && !kv_read_ring && read_is_swa && cfg.n_swa > 0) ? cfg.n_swa : 0;

    // Proportional-RoPE freq factors（仅 full-attention 层; SWA 层为 nullptr）。
    // rope_freqs 与 LFM3 共用 ModelWeights::rope_freqs / GraphBuildContext::
    // lfm3_freq_factors 通道（model.cpp 的 gemma4 分支会加载 rope_freqs.weight）。
    // 需要时在构建期反量化/上传 CUDA, 指针烤进 params 后跨步恒定（捕获安全）。
    const float* freq_factors = nullptr;
    if (!is_swa_layer && bctx.lfm3_freq_factors && *bctx.lfm3_freq_factors) {
        TensorPtr rf = *bctx.lfm3_freq_factors;
        if (rf->dtype() != DataType::FP32)
            rf = ops::dequantize_weight(rf);
        if (rf->device() != DeviceType::CUDA) {
            if (!rope_freqs_dev_ || rope_freqs_dev_->device() != DeviceType::CUDA ||
                rope_freqs_dev_->numel() != rf->numel()) {
                auto dev_copy =
                    std::make_shared<Tensor>(DataType::FP32, rf->shape(), DeviceType::CUDA);
                dev_copy->copy_from(*rf);
                rope_freqs_dev_ = dev_copy;
            }
        } else {
            rope_freqs_dev_ = rf;
        }
        freq_factors = static_cast<const float*>(rope_freqs_dev_->data());
    }

    auto fill_rope_params = [&](int32_t* p, int is_q) {
        p[0] = is_q;
        p[1] = is_q ? num_heads : kcfg.num_kv_heads;
        p[2] = head_dim;
        int64_t zero_pos = 0;
        std::memcpy(p + 4, &zero_pos, sizeof(int64_t));
        float theta = kcfg.rope_theta;
        std::memcpy(p + 6, &theta, sizeof(float));
        p[8] = (dev == DeviceType::CUDA) ? 1 : 0;
        std::memcpy(p + 9, &freq_factors, sizeof(void*));
        std::memcpy(p + 11, &bctx.dev_dyn_params, sizeof(void*));
    };
    auto fill_qk_norm_params = [&](int32_t* p, int heads) {
        p[0] = heads;
        p[1] = head_dim;
        std::memcpy(p + 2, &eps, sizeof(float));
    };

    // ---- Attention block ----
    // typed 分支（CUDA + decode + 连续 FP32 KV + GQA + read 侧可捕获）: 逐节点与
    // Gemma4Attention::attend 的命令式步骤一一对应, 全部 dst 内核, 可被 CUDA
    // Graph 捕获。不满足时退回整块闭包。
    int attn_out_idx;
    if (attn_typed) {
        // Q: 投影 -> per-head RMSNorm -> Gemma4 RoPE（Q 侧 sqrt(head_dim) 预缩放）
        int wq_idx = graph.add_input(lw.wq());
        int q_idx = graph.add_node("q_proj", OpType::MUL_MAT_TRANSB,
                                   {ref(attn_normed_idx), wq_idx}, nullptr, dev);
        int q_normed_idx = q_idx;
        if (lw.attn_q_norm()) {
            int qw_idx = graph.add_input(lw.attn_q_norm());
            int32_t qn_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
            fill_qk_norm_params(qn_params, num_heads);
            q_normed_idx = graph.add_node("q_norm", OpType::QK_NORM,
                                          {ref(q_idx), qw_idx}, qn_params, dev);
        }
        int32_t q_rope_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
        fill_rope_params(q_rope_params, 1);
        int q_rope_idx = graph.add_node("q_rope", OpType::ROPE_GEMMA4,
                                        {ref(q_normed_idx)}, q_rope_params, dev);
        bctx.record_start_pos_slot(q_rope_idx, 4);

        KVNodes kv;
        if (has_kv) {
            // K: 投影 -> per-head RMSNorm -> RoPE（K 侧 scale 1.0）
            int wk_idx = graph.add_input(lw.wk());
            int k_idx = graph.add_node("k_proj", OpType::MUL_MAT_TRANSB,
                                       {ref(attn_normed_idx), wk_idx}, nullptr, dev);
            int k_normed_idx = k_idx;
            if (lw.attn_k_norm()) {
                int kw_idx = graph.add_input(lw.attn_k_norm());
                int32_t kn_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
                fill_qk_norm_params(kn_params, num_kv_heads);
                k_normed_idx = graph.add_node("k_norm", OpType::QK_NORM,
                                              {ref(k_idx), kw_idx}, kn_params, dev);
            }
            int32_t k_rope_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
            fill_rope_params(k_rope_params, 0);
            int k_rope_idx = graph.add_node("k_rope", OpType::ROPE_GEMMA4,
                                            {ref(k_normed_idx)}, k_rope_params, dev);
            bctx.record_start_pos_slot(k_rope_idx, 4);

            // V: 投影 -> 无权重 per-head RMSNorm（ones 权重, IEEE 精确等价
            // launch_rms_norm_unweighted）。V 必须在 KV 写入之前完成 norm。
            int wv_idx = graph.add_input(lw.wv());
            int v_idx = graph.add_node("v_proj", OpType::MUL_MAT_TRANSB,
                                       {ref(attn_normed_idx), wv_idx}, nullptr, dev);
            int32_t vn_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
            fill_qk_norm_params(vn_params, num_kv_heads);
            int v_normed_idx = graph.add_node(
                "v_norm", OpType::QK_NORM,
                {ref(v_idx), graph.add_input(ones_weight(head_dim, dev))}, vn_params, dev);

            // KV 写 + 读（graph_decode_kit: FP32 dst 路径 typed CPY_K, 写行来自
            // dev_dyn[0]; ring/SWA 层自动 RING_GATHER 重排 + 窗口夹紧 kv_len）
            kv = emit_kv_nodes(bctx, k_rope_idx, v_normed_idx, /*full_view=*/true,
                               /*read_layer=*/-1, /*do_write=*/true, linear_window,
                               /*fp32_mirror_view=*/kv_f16);
        } else {
            // 共享-KV 层: 不投影/不写 KV, 直接读源层 store（只读, do_write=false）。
            kv = emit_kv_nodes(bctx, -1, -1, /*full_view=*/true, read_layer,
                               /*do_write=*/false, linear_window,
                               /*fp32_mirror_view=*/kv_f16);
        }

        // GQA 注意力（dst 内核内部调 ops::scaled_dot_product_attention_2d_gqa,
        // 与命令式 attend() 同一函数; kcfg 使用 read 侧 KV 几何）
        int attn_idx = emit_flash_attn_node(bctx, q_rope_idx, kv, kcfg);

        // 输出投影 + post-norm
        int wo_idx = graph.add_input(lw.wo());
        attn_out_idx = graph.add_node("wo", OpType::MUL_MAT_TRANSB,
                                      {ref(attn_idx), wo_idx}, nullptr, dev);
        if (lw.attn_post_norm()) {
            int pn_idx = graph.add_input(lw.attn_post_norm());
            attn_out_idx = graph.add_node("attn_post_norm", OpType::RMS_NORM,
                                          {ref(attn_out_idx), pn_idx}, eps_params, dev);
        }
    } else {
        // 闭包回退（CPU / paged / 量化 KV / 无自有 KV / 非 GQA）。
        attn_out_idx = graph.add_node(
            "gemma4_attn", "gemma4_attn", {ref(attn_normed_idx)},
            [engine, runtime, cfg, lw, layer_idx, seq_len, dev](
                const std::vector<TensorPtr>& inputs) -> TensorPtr {
                ForwardRequest req = make_lctx_req(runtime, seq_len);
                LayerExecutionContext lctx = make_lctx(cfg, lw, req, layer_idx, dev);
                return static_cast<Gemma4Engine*>(engine)->graph_attention_block(inputs[0], lctx);
            },
            dev);
    }

    int attn_residual_idx =
        graph.add_node("attn_residual", OpType::ADD,
                       {hidden_idx, ref(attn_out_idx)}, nullptr, dev);

    // ---- FFN ----
    int after_ffn_idx;
    if (lw.ffn_gate_inp()) {
        // MoE: 整个 FFN 走闭包 (Gemma4Moe::apply); 节点化需新的 grouped-MoE dst
        // 内核, 留待后续。apply 返回 shared+routed 组合, 需与 attn_residual 相加。
        int moe_out_idx = graph.add_node(
            "gemma4_moe", "gemma4_moe", {ref(attn_residual_idx)},
            [engine, runtime, cfg, lw, layer_idx, seq_len, dev](
                const std::vector<TensorPtr>& inputs) -> TensorPtr {
                ForwardRequest req = make_lctx_req(runtime, seq_len);
                LayerExecutionContext lctx = make_lctx(cfg, lw, req, layer_idx, dev);
                return Gemma4Moe::apply(inputs[0], lctx, engine);
            },
            dev);
        after_ffn_idx = graph.add_node("ffn_residual", OpType::ADD,
                                      {ref(attn_residual_idx), ref(moe_out_idx)}, nullptr, dev);
    } else {
        // Dense GeGLU FFN: 节点化 gate/up/down 三个大 matmul, gelu 仍走闭包
        // (GELU 无 dst 内核)。节点化版与命令式 else 分支逐位一致 (同一 matmul
        // 内核 + 同一 ops::gelu_multiply); Q4_K_M 本就走该分支, Q4_K 融合路径仅
        // 差 1-ulp (良性)。
        int ffn_norm_w_idx = graph.add_input(lw.ffn_norm());
        int ffn_normed_idx =
            graph.add_node("ffn_norm", OpType::RMS_NORM,
                           {ref(attn_residual_idx), ffn_norm_w_idx}, eps_params, dev);

        int w1_idx = graph.add_input(lw.w1());
        int w3_idx = graph.add_input(lw.w3());
        int gate_idx = graph.add_node("ffn_gate", OpType::MUL_MAT_TRANSB,
                                     {ref(ffn_normed_idx), w1_idx}, nullptr, dev);
        int up_idx = graph.add_node("ffn_up", OpType::MUL_MAT_TRANSB,
                                   {ref(ffn_normed_idx), w3_idx}, nullptr, dev);

        int gated_idx = graph.add_node("ffn_gelu", OpType::GELU_MUL,
                                       {ref(gate_idx), ref(up_idx)}, nullptr, dev);

        int w2_idx = graph.add_input(lw.w2());
        int down_idx = graph.add_node("ffn_down", OpType::MUL_MAT_TRANSB,
                                     {ref(gated_idx), w2_idx}, nullptr, dev);

        int ffn_out_idx = down_idx;
        if (lw.post_ffn_norm()) {
            int post_ffn_norm_w_idx = graph.add_input(lw.post_ffn_norm());
            ffn_out_idx = graph.add_node("post_ffn_norm", OpType::RMS_NORM,
                                         {ref(down_idx), post_ffn_norm_w_idx}, eps_params, dev);
        }
        after_ffn_idx = graph.add_node("ffn_residual", OpType::ADD,
                                       {ref(attn_residual_idx), ref(ffn_out_idx)}, nullptr, dev);
    }

    // ---- Per-layer embedding ----
    // Typed 节点化（decode）: 精确复制 apply_per_layer 的 CUDA 路径。ple 缓存是
    // STABLE 设备缓冲（指针烤进节点, 内容每步由 GraphRuntime 经 pinned staging
    // 上传刷新）, 行基址恒为 0（每步缓存只有本次前向的 seq_len 行）, 故可捕获。
    // prefill / 无 per-layer embedding / 非 CUDA 退回闭包。
    int after_emb_idx;
    // No per-layer embedding weights (e.g. Gemma-4-12B-It): the imperative
    // apply_per_layer() returns `output` unchanged. Emitting an identity
    // closure here would needlessly make the whole decode graph ineligible for
    // capture, so wire the input straight through instead.
    const bool has_ple = static_cast<bool>(lw.per_layer_inp_gate()) &&
                         static_cast<bool>(lw.per_layer_proj());
    bool emb_typed = dev == DeviceType::CUDA && seq_len == 1 && bctx.ple_device_buffer &&
                     has_ple;
    if (!has_ple) {
        after_emb_idx = after_ffn_idx;
    } else if (emb_typed) {
        const int n_per = cfg.n_embd_per_layer;
        const int n_layer = cfg.num_layers;
        int gate_idx = graph.add_node("ple_gate", OpType::MUL_MAT_TRANSB,
                                      {ref(after_ffn_idx), graph.add_input(lw.per_layer_inp_gate())},
                                      nullptr, dev);
        int32_t ple_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
        ple_params[0] = n_per;
        ple_params[1] = n_layer;
        ple_params[2] = layer_idx;
        // Row base 0: the per-layer cache is request-local with exactly seq_len
        // rows (decode = 1 row at index 0), so no per-step offset is needed and
        // the node needs no dev_dyn scalar / start_pos patch slot.
        ple_params[4] = 0;
        int ple_inp = graph.add_input(bctx.ple_device_buffer);
        int gated_idx = graph.add_node("ple_gelu", OpType::GELU_MUL_PER_LAYER,
                                       {ref(gate_idx), ple_inp}, ple_params, dev);
        int pe_idx = graph.add_node("ple_proj", OpType::MUL_MAT_TRANSB,
                                    {ref(gated_idx), graph.add_input(lw.per_layer_proj())},
                                    nullptr, dev);
        int pe_out_idx = pe_idx;
        if (lw.per_layer_post_norm()) {
            int pn_idx = graph.add_input(lw.per_layer_post_norm());
            pe_out_idx = graph.add_node("ple_post_norm", OpType::RMS_NORM,
                                        {ref(pe_idx), pn_idx}, eps_params, dev);
        }
        after_emb_idx = graph.add_node("ple_residual", OpType::ADD,
                                       {ref(after_ffn_idx), ref(pe_out_idx)}, nullptr, dev);
    } else {
        after_emb_idx = graph.add_node(
            "gemma4_emb", "gemma4_emb", {ref(after_ffn_idx)},
            [engine, runtime, cfg, lw, layer_idx, seq_len, dev](
                const std::vector<TensorPtr>& inputs) -> TensorPtr {
                ForwardRequest req = make_lctx_req(runtime, seq_len);
                LayerExecutionContext lctx = make_lctx(cfg, lw, req, layer_idx, dev);
                return static_cast<Gemma4Engine*>(engine)->graph_apply_per_layer(inputs[0], lctx);
            },
            dev);
    }

    // ---- Layer output scale（typed SCALE 节点; 标量构建期读出并烘焙进 params,
    // 跨步恒定, 捕获安全）----
    int out_idx;
    if (lw.layer_out_scale()) {
        auto s_cpu = ensure_cpu(lw.layer_out_scale());
        float s = static_cast<const float*>(s_cpu->data())[0];
        int32_t sp[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
        std::memcpy(sp, &s, sizeof(float));
        out_idx = graph.add_node("layer_out_scale", OpType::SCALE,
                                 {ref(after_emb_idx)}, sp, dev);
    } else {
        out_idx = after_emb_idx;
    }
    return out_idx;
}

int Gemma4GraphBuilder::build_output(ComputeGraph& graph, int hidden_idx,
                                     const ModelWeights& weights, const ModelConfig& cfg,
                                     DeviceType dev) {
    // Mirror TransformerEngine::forward_layers tail: optional output_norm
    // (RMS_NORM) followed by the LM-head projection. Only decode (seq_len == 1)
    // reaches the graph path (prefill stays on the command path), so the
    // OUTPUT_PROJ node only needs its M == 1 fast path.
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
        return graph.add_node("output_proj", OpType::OUTPUT_PROJ,
                              {ref(normed_idx), out_w_idx}, nullptr, dev);
    }
    return normed_idx;
}

}  // namespace forge
