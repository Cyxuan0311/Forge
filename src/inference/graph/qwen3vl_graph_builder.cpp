#include "forge/inference/graph/qwen3vl_graph_builder.h"

#include <cstring>

#include "forge/cuda_kernels.h"
#include "forge/inference/graph/graph_decode_kit.h"
#include "forge/kv_memory.h"
#include "forge/inference/forward_request.h"
#include "forge/inference/layer_execution_context.h"
#include "forge/inference/layers/ffn_executor.h"
#include "forge/inference/layers/norm_executor.h"
#include "forge/inference/layers/qwen3vl_full_attention.h"
#include "forge/op_enum.h"
#include "forge/operators.h"

namespace forge {

namespace {

inline int ref(int node_idx) {
    return -(node_idx + 1);
}

}  // namespace

int Qwen3vlGraphBuilder::build_layer(const GraphBuildContext& bctx) {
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

    // Typed full-attention chain (捕获可达)。门控与 qwen35 一致: CUDA + 连续 KV
    // 后端。MRoPE 通过 kit 的 emit_rope_node (use_mrope) 实现 t/h/w 三段位置旋转;
    // 文本退化情形 t=h=w=pos 时退化为单位置 partial rotary, 与命令式引擎一致。
    // 闭包路径(Qwen3vlFullAttention)保留为 paged KV / 非 CUDA 的回退。
    const bool contiguous_kv = (bctx.kv_memory == nullptr || !bctx.kv_memory->is_paged());
    int after_attn_idx = hidden_idx;
    if (dev == DeviceType::CUDA && contiguous_kv) {
        DecodeKitConfig kcfg;
        kcfg.num_heads = cfg.num_heads;
        kcfg.num_kv_heads = cfg.num_kv_heads;
        kcfg.head_dim = cfg.head_dim;
        kcfg.rope_theta = cfg.rope_theta;
        // Qwen3-VL 的 MRoPE 用 rotate-half 布局（head_dim 前半为偶数维）。
        kcfg.use_neox_rope = true;
        kcfg.use_mrope = true;
        kcfg.rope_rot_dim = cfg.rope_dimension_count > 0 ? cfg.rope_dimension_count : cfg.head_dim;
        kcfg.full_kv_view = true;

        // Q/K/V 投影（Q3_K 等无融合 qkv 内核的量化走独立 GEMV, 与命令式 qkv
        // 投影逐元素一致; 可选 QKV bias 作为第 3 输入透传给 MUL_MAT_TRANSB）。
        // 注意: qwen3vl 的权重命名为 wq/wk/wv/wo（命令式引擎 project_qkv 同），
        // 而非 attn_q/attn_k/attn_v/attn_output。
        auto proj = [&](const char* name, const TensorPtr& w, const TensorPtr& bias) -> int {
            if (bias && bias->numel() > 0) {
                return graph.add_node(name, OpType::MUL_MAT_TRANSB,
                                      {ref(normed_idx), graph.add_input(w), graph.add_input(bias)},
                                      nullptr, dev);
            }
            return graph.add_node(name, OpType::MUL_MAT_TRANSB, {ref(normed_idx), graph.add_input(w)},
                                  nullptr, dev);
        };
        int q_idx = proj("q_proj", lw.wq(), lw.bq());
        int k_idx = proj("k_proj", lw.wk(), lw.bk());
        int v_idx = proj("v_proj", lw.wv(), lw.bv());

        // Per-head Q/K RMS norm。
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

        int proj_idx = graph.add_node("out_proj", OpType::MUL_MAT_TRANSB,
                                       {ref(attn_idx), graph.add_input(lw.wo())}, nullptr,
                                       dev);
        after_attn_idx =
            graph.add_node("residual_add", OpType::ADD, {hidden_idx, ref(proj_idx)}, nullptr, dev);
    } else {
        // Fallback: 单体闭包（paged KV / CPU 路径保持原行为）。
        Qwen3vlFullAttention full_attn(kv_cache);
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
        after_attn_idx = graph.add_node("residual_add", OpType::ADD, {hidden_idx, ref(attn_out_idx)},
                                        nullptr, dev);
    }

    // Phase 11: FFN 半段改用公共 kit 的 typed 构件（ffn_norm -> FFN_UP_FUSED ->
    // FFN_DOWN_FUSED + 残差），与 llama builder 同一实现。原闭包之所以保留
    // FfnExecutor::apply，是为了让 kernel 选择与命令式路径一致；emit_ffn 走的
    // 是同一批融合内核（M==1 + 量化权重），因此数值一致，同时消除了闭包每步的
    // 临时张量分配与拷贝。
    return emit_ffn(bctx, after_attn_idx);
}

int Qwen3vlGraphBuilder::build_output(ComputeGraph& graph, int hidden_idx,
                                     const ModelWeights& weights, const ModelConfig& cfg,
                                     DeviceType dev) {
    int out_norm_w_idx = graph.add_input(weights.output_norm);
    float out_eps = cfg.rms_norm_eps;
    int32_t out_eps_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
    std::memcpy(out_eps_params, &out_eps, sizeof(float));
    int norm_idx = graph.add_node("output_norm", OpType::RMS_NORM,
                                  {ref(hidden_idx), out_norm_w_idx}, out_eps_params, dev);

    auto output_weight = weights.output_weight;
    if (!output_weight && cfg.tie_embeddings) {
        output_weight = weights.token_embedding;
    }
    int out_w_idx = graph.add_input(output_weight);
    // Phase 11: typed OUTPUT_PROJ（与 llama builder 一致）。kernel 侧按 M / 权重
    // dtype 分发到同一批 launch_output_proj_q4_0/q4_k/q5_k/q6_k 内核，位级一致，
    // 且不再有闭包分配，可被 CUDA Graph 捕获。
    return graph.add_node("output_proj", OpType::OUTPUT_PROJ, {ref(norm_idx), out_w_idx}, nullptr,
                          dev);
}

}  // namespace forge
