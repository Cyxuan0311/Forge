#include "forge/inference/graph/qwen35_graph_builder.h"

#include <cmath>
#include <cstdlib>
#include <cstring>

#include "forge/cuda_kernels.h"
#include "forge/inference/forward_request.h"
#include "forge/inference/graph/graph_decode_kit.h"
#include "forge/inference/layers/qwen35_full_attention.h"
#include "forge/inference/layers/qwen35_linear_attention.h"
#include "forge/inference/layers/qwen35_recurrent_memory.h"
#include "forge/inference/layers/qwen35_rope.h"
#include "forge/kv_memory.h"
#include "forge/op_dispatch.h"
#include "forge/op_enum.h"
#include "forge/operators.h"

namespace forge {

namespace {

inline int ref(int node_idx) {
    return -(node_idx + 1);
}

// FFN 尾段（两条层路径共用）: post_attention_norm -> gate/up -> silu*mul ->
// down + 残差, follows Qwen35Engine::apply_ffn。CUDA M=1 时改发射
// FFN_UP_FUSED / FFN_DOWN_FUSED —— 与 FfnExecutor 命令式解码路径
// （ops::ffn_up_fused / launch_ffn_down_fused_*）完全相同的内核, 消除
// cuda_graph 与命令式路径的内核组成差异（数值也逐位一致）。门控与 kit 的
// emit_ffn 一致: 融合内核只实现 M==1（prefill 保持拆分节点）, 且要求无
// post-FFN sandwich norm（qwen35 无此结构, 保守保留判断）。
int build_ffn_tail(const GraphBuildContext& bctx, int after_attn_idx) {
    ComputeGraph& graph = bctx.graph;
    const auto& lw = bctx.weights;
    const DeviceType dev = bctx.device;
    const int seq_len = bctx.seq_len;

    // Uses post_attention_norm (not ffn_norm) as the FFN input normalization。
    int ffn_in_idx = after_attn_idx;
    if (lw.post_attention_norm()) {
        int32_t eps_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
        std::memcpy(eps_params, &bctx.config.rms_norm_eps, sizeof(float));
        int post_norm_w_idx = graph.add_input(lw.post_attention_norm());
        ffn_in_idx = graph.add_node("post_attn_norm", OpType::RMS_NORM,
                                    {ref(after_attn_idx), post_norm_w_idx}, eps_params, dev);
    }

    // FFN 融合节点默认关闭（FORGE_FFN_FUSED=1 opt-in）。此前图内 fused 比
    // 拆分 GEMV 链慢 ~18%, 一度怀疑 planner dst 缓冲对齐; 三轮 A/B 已排除:
    // 图 fused(dst 注入) 与命令式 fused(独立分配 Tensor) 同为 ~40 ms/tok,
    // FORGE_NO_DST 的 legacy 分配路径反而更慢, 而拆分 GEMV 是 ~33.5 ms/tok。
    // 真因是 fused 内核的 block-per-lane 任务映射: K=hidden=2560 时只有
    // 10/32 lanes 有活。up/down 及 Q3_K/Q2_K/IQ4_XS 的 fused 内核已统一改为
    // (super-block, iqs/sub-block) 二维铺开（FORGE_FFN_OLD_MAP=1 回退全部旧
    // 映射, FORGE_FFN_OLD_DOWN_MAP=1 只回退 down）。修复后命令式
    // 25.6→36.2 t/s、图 fused 24.6→34.0 t/s, 已明显快于拆分链 30.5 t/s。
    // 默认仍保留拆分链以控制风险; 要吃这 ~11% 收益可把门控改为默认启用。
    const bool ffn_fused_enabled = (std::getenv("FORGE_FFN_FUSED") != nullptr);
    bool use_ffn_up_fused =
        (ffn_fused_enabled && dev == DeviceType::CUDA && seq_len == 1 && lw.w1() && lw.w3() &&
         ((lw.w1()->dtype() == DataType::Q4_0 && lw.w3()->dtype() == DataType::Q4_0) ||
          (lw.w1()->dtype() == DataType::Q4_K && lw.w3()->dtype() == DataType::Q4_K) ||
          (lw.w1()->dtype() == DataType::Q5_K && lw.w3()->dtype() == DataType::Q5_K) ||
          (lw.w1()->dtype() == DataType::Q8_0 && lw.w3()->dtype() == DataType::Q8_0)));
    int ffn_mid_idx;
    if (use_ffn_up_fused) {
        int w1_idx = graph.add_input(lw.w1());
        int w3_idx = graph.add_input(lw.w3());
        ffn_mid_idx = graph.add_node("ffn_up_fused", OpType::FFN_UP_FUSED,
                                     {ref(ffn_in_idx), w1_idx, w3_idx}, nullptr, dev);
    } else {
        int w1_idx = graph.add_input(lw.w1());
        int gate_idx = graph.add_node("gate_proj", OpType::MUL_MAT_TRANSB,
                                      {ref(ffn_in_idx), w1_idx}, nullptr, dev);
        int w3_idx = graph.add_input(lw.w3());
        int up_idx = graph.add_node("up_proj", OpType::MUL_MAT_TRANSB,
                                    {ref(ffn_in_idx), w3_idx}, nullptr, dev);
        int silu_idx = graph.add_node("gate_silu", OpType::SILU, {ref(gate_idx)}, nullptr, dev);
        ffn_mid_idx = graph.add_node("silu_multiply", OpType::MUL,
                                     {ref(silu_idx), ref(up_idx)}, nullptr, dev);
    }

    bool use_ffn_down_fused =
        (ffn_fused_enabled && dev == DeviceType::CUDA && seq_len == 1 && !lw.post_ffn_norm() &&
         lw.w2() &&
         (lw.w2()->dtype() == DataType::Q4_0 || lw.w2()->dtype() == DataType::Q4_K ||
          lw.w2()->dtype() == DataType::Q5_K || lw.w2()->dtype() == DataType::Q6_K ||
          lw.w2()->dtype() == DataType::Q8_0));
    int w2_idx = graph.add_input(lw.w2());
    if (use_ffn_down_fused) {
        return graph.add_node("ffn_down_fused", OpType::FFN_DOWN_FUSED,
                              {ref(ffn_mid_idx), w2_idx, ref(after_attn_idx)}, nullptr, dev);
    }
    int down_idx = graph.add_node("down_proj", OpType::MUL_MAT_TRANSB,
                                  {ref(ffn_mid_idx), w2_idx}, nullptr, dev);
    return graph.add_node("ffn_residual_add", OpType::ADD,
                          {ref(after_attn_idx), ref(down_idx)}, nullptr, dev);
}

}  // namespace

int Qwen35GraphBuilder::build_layer(const GraphBuildContext& bctx) {
    return (bctx.weights.layer_type == LayerType::LinearAttention)
               ? build_linear_attn_layer(bctx)
               : build_full_attn_layer(bctx);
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
    int after_attn_idx = hidden_idx;
    if (dev == DeviceType::CUDA && contiguous_kv && rope_supported) {
        // 共享 x 量化: q/k/v 三个 GEMV 复用一份 Q8_1（消费走 gemv_take_x_q8,
        // 与命令式路径的逐 GEMV 自量化同内核, 数值逐位一致）。
        maybe_emit_shared_x_quant(bctx, normed_idx);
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
        after_attn_idx = graph.add_node("residual_add", OpType::ADD, {hidden_idx, ref(proj_idx)},
                                        nullptr, dev);
    } else {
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
        after_attn_idx =
            graph.add_node("residual_add", OpType::ADD, {hidden_idx, ref(attn_out_idx)}, nullptr,
                           dev);
    }

    // FFN 尾段（两条层路径共用, 含 CUDA M=1 fused 内核分支）。
    return build_ffn_tail(bctx, after_attn_idx);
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

    // Linear attention (Gated Delta Net)。typed 链（CUDA）: 与闭包内
    // Qwen35LinearAttention::apply_cuda 相同的内核序列 —— 4 个 GEMV 投影 +
    // ssm preprocess/conv1d/silu split/l2norm/gated delta net/gated norm。
    // conv/ssm 状态指针烤进 params（按 seq_id 惰性分配, 稳定）; GraphRuntime
    // 在 req.seq_id 变化时重建图。CPU 路径保持闭包。
    const bool can_type_ssm =
        (dev == DeviceType::CUDA && recurrent_memory && bctx.baked_seq_slot && runtime &&
         lw.attn_qkv() && lw.attn_gate() && lw.ssm_alpha() && lw.ssm_beta() &&
         lw.ssm_conv1d() && lw.ssm_dt() && lw.ssm_a() && lw.ssm_norm() && lw.ssm_out());
    int after_attn_idx = hidden_idx;
    if (can_type_ssm) {
        // 共享 x 量化: qkvz 四个投影 GEMV 复用一份 Q8_1（uses=4 必须与紧随其后的
        // 消费 GEMV 数一致, 否则槽残留可能污染后续 matmul）。
        maybe_emit_shared_x_quant_ws(bctx, normed_idx,
                                     {lw.attn_qkv(), lw.attn_gate(), lw.ssm_alpha(),
                                      lw.ssm_beta()},
                                     /*uses=*/4);
        const auto& dims = recurrent_memory->dims();
        const int num_v_heads = dims.num_v_heads();
        const int num_k_heads = dims.num_k_heads();
        const int head_k_dim = dims.head_k_dim();
        const int head_v_dim = dims.head_v_dim;

        // 小权重（dt_bias/ssm_a/conv1d/ssm_norm）确保 CUDA FP32 驻留 —— 内核
        // 直接解引用 float*。张量由 graph add_input 持有, 指针跨 step 恒定。
        auto ensure_fp32_cuda = [](const TensorPtr& t) -> TensorPtr {
            if (!t)
                return nullptr;
            if (t->device() == DeviceType::CUDA && t->dtype() == DataType::FP32)
                return t;
            auto gpu = std::make_shared<Tensor>(DataType::FP32, t->shape(), DeviceType::CUDA);
            gpu->copy_from(*t);
            return gpu;
        };

        int qkv_idx = graph.add_node("ssm_qkv_proj", OpType::MUL_MAT_TRANSB,
                                     {ref(normed_idx), graph.add_input(lw.attn_qkv())}, nullptr,
                                     dev);
        int z_idx = graph.add_node("ssm_gate_proj", OpType::MUL_MAT_TRANSB,
                                   {ref(normed_idx), graph.add_input(lw.attn_gate())}, nullptr,
                                   dev);
        int alpha_idx = graph.add_node("ssm_alpha_proj", OpType::MUL_MAT_TRANSB,
                                       {ref(normed_idx), graph.add_input(lw.ssm_alpha())},
                                       nullptr, dev);
        int beta_idx = graph.add_node("ssm_beta_proj", OpType::MUL_MAT_TRANSB,
                                      {ref(normed_idx), graph.add_input(lw.ssm_beta())}, nullptr,
                                      dev);

        // preprocess 双输出拆两个节点（part 参数）。dt_bias/ssm_a 作为图输入。
        int32_t pre_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
        pre_params[1] = num_v_heads;
        int dt_idx = graph.add_input(ensure_fp32_cuda(lw.ssm_dt()));
        int ssm_a_idx = graph.add_input(ensure_fp32_cuda(lw.ssm_a()));
        pre_params[0] = 0;
        int gate_idx = graph.add_node("ssm_pre_gate", OpType::SSM_PREPROCESS,
                                      {ref(alpha_idx), ref(beta_idx), dt_idx, ssm_a_idx},
                                      pre_params, dev);
        pre_params[0] = 1;
        int beta_out_idx = graph.add_node("ssm_pre_beta", OpType::SSM_PREPROCESS,
                                          {ref(alpha_idx), ref(beta_idx), dt_idx, ssm_a_idx},
                                          pre_params, dev);

        // causal conv1d: conv_state 指针烤入（当前 seq 稳定）。
        int32_t conv_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
        void* conv_state = recurrent_memory->conv_state_gpu(runtime->seq_id, layer_idx);
        std::memcpy(conv_params + 0, &conv_state, sizeof(void*));
        conv_params[2] = dims.conv_channels;
        conv_params[3] = dims.d_conv;
        int conv_out_idx = graph.add_node(
            "ssm_conv1d", OpType::SSM_CONV1D,
            {ref(qkv_idx), graph.add_input(ensure_fp32_cuda(lw.ssm_conv1d()))}, conv_params, dev);

        // silu + 三路拆分, 每路一个节点。
        int32_t split_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
        split_params[1] = dims.key_dim();
        split_params[2] = dims.value_dim();
        split_params[0] = 0;
        int q_conv_idx = graph.add_node("ssm_q_conv", OpType::SSM_SILU_SPLIT,
                                        {ref(conv_out_idx)}, split_params, dev);
        split_params[0] = 1;
        int k_conv_idx = graph.add_node("ssm_k_conv", OpType::SSM_SILU_SPLIT,
                                        {ref(conv_out_idx)}, split_params, dev);
        split_params[0] = 2;
        int v_conv_idx = graph.add_node("ssm_v_conv", OpType::SSM_SILU_SPLIT,
                                        {ref(conv_out_idx)}, split_params, dev);

        // per-head L2 norm（q/k）。
        int32_t l2_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
        l2_params[0] = num_k_heads;
        l2_params[1] = head_k_dim;
        std::memcpy(l2_params + 2, &rms_eps, sizeof(float));
        int q_norm_idx = graph.add_node("ssm_q_l2norm", OpType::SSM_L2NORM,
                                        {ref(q_conv_idx)}, l2_params, dev);
        int k_norm_idx = graph.add_node("ssm_k_l2norm", OpType::SSM_L2NORM,
                                        {ref(k_conv_idx)}, l2_params, dev);

        // gated delta rule 核心（ssm_state 指针烤入, 就地更新）。
        int32_t gdn_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
        void* ssm_state = recurrent_memory->ssm_state_gpu(runtime->seq_id, layer_idx);
        std::memcpy(gdn_params + 0, &ssm_state, sizeof(void*));
        gdn_params[2] = head_k_dim;
        gdn_params[3] = head_v_dim;
        gdn_params[4] = num_k_heads;
        gdn_params[5] = num_v_heads;
        int dn_idx = graph.add_node("ssm_gdn", OpType::SSM_GATED_DELTA_NET,
                                    {ref(q_norm_idx), ref(k_norm_idx), ref(v_conv_idx),
                                     ref(gate_idx), ref(beta_out_idx)},
                                    gdn_params, dev);

        // gated norm: per-head RMS * silu(z)（norm_w 作为图输入）。
        int32_t gn_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
        gn_params[0] = head_v_dim;
        gn_params[1] = num_v_heads;
        std::memcpy(gn_params + 2, &rms_eps, sizeof(float));

        int gn_idx = graph.add_node("ssm_gated_norm", OpType::SSM_GATED_NORM,
                                    {ref(dn_idx), ref(z_idx),
                                     graph.add_input(ensure_fp32_cuda(lw.ssm_norm()))},
                                    gn_params, dev);
        int attn_out_idx = graph.add_node("ssm_out_proj", OpType::MUL_MAT_TRANSB,
                                          {ref(gn_idx), graph.add_input(lw.ssm_out())}, nullptr,
                                          dev);

        if (bctx.baked_seq_slot)
            *bctx.baked_seq_slot = runtime->seq_id;

        after_attn_idx = graph.add_node("residual_add", OpType::ADD, {hidden_idx, ref(attn_out_idx)},
                                        nullptr, dev);
    } else {
        // Fallback: 单体闭包（CPU / 状态指针缺失时保持原行为）。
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

        after_attn_idx =
            graph.add_node("residual_add", OpType::ADD, {hidden_idx, ref(attn_out_idx)}, nullptr,
                           dev);
    }

    // FFN 尾段（与 full-attn 层共用, 含 CUDA M=1 fused 内核分支）。
    return build_ffn_tail(bctx, after_attn_idx);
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
