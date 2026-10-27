#include "forge/inference/graph/qwen3vl_graph_builder.h"

#include <cstring>

#include "forge/cuda_kernels.h"
#include "forge/inference/graph/graph_decode_kit.h"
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

    // Full attention: encapsulate Qwen3vlFullAttention::attend as a single node.
    // This handles per-head QK-Norm, MRoPE, KV cache update, SDPA and the
    // attn_output projection internally, reusing GenericEngine's exact executors.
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

    int after_attn_idx =
        graph.add_node("residual_add", OpType::ADD, {hidden_idx, ref(attn_out_idx)}, nullptr, dev);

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
