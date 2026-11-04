#include "forge/inference/graph/phimoe_graph_builder.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

#include "forge/cuda_kernels.h"
#include "forge/inference/graph/graph_decode_kit.h"
#include "forge/inference/tensor_device_utils.h"
#include "forge/op_enum.h"
#include "forge/operator_elementwise.h"
#include "forge/operator_matmul.h"
#include "forge/operators.h"

#ifdef USE_CUDA
#    include <cuda_runtime.h>
#endif

namespace forge {

// 图内节点引用使用负数编码, 与 GraphNode::input_indices 约定一致。
inline int ref(int node_idx) { return -(node_idx + 1); }

namespace {

// Graph-side MoE FFN. Mirrors PhimoeEngine::moe_ffn_cuda's per-expert fallback
// (the path Phi-mini-MoE actually takes: gate/up are IQ2_XS, down is IQ4_NL,
// so the IQ2_S grouped kernel is not taken). Kept as a closure node so the
// graph stays numerically identical to the imperative path; turning it into a
// capture-safe OpType needs a grouped IQ2_XS/IQ4_NL MoE kernel.
//
// Scratch is thread_local: decode is sequential per thread and the closure is
// never captured (compute_fn), so no capture-time allocation occurs.
TensorPtr phimoe_moe_ffn(const LayerWeights& lw, const ModelConfig& cfg,
                          const TensorPtr& ffn_normed, int seq_len, int layer_idx) {
    const int n_expert = cfg.n_expert;
    const int n_expert_used = cfg.n_expert_used > 0 ? cfg.n_expert_used : 1;
    const int hidden_dim = cfg.hidden_dim;

#ifdef USE_CUDA
    if (ffn_normed->device() == DeviceType::CUDA) {
        auto check_err = [](const char* tag) {
            cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess)
                throw std::runtime_error(std::string("phimoe_moe_ffn[") + tag + "]: " +
                                         cudaGetErrorString(e));
        };

        static thread_local TensorPtr router_indices, router_weights, router_softmax;
        static thread_local TensorPtr packed_dev, packed_h, expert_out;
        const int n_ids = seq_len * n_expert_used;
        const int n_sm = seq_len * n_expert;
        if (!router_indices || router_indices->numel() < n_ids) {
            router_indices = std::make_shared<Tensor>(DataType::INT32,
                                                      std::vector<int64_t>{n_ids}, DeviceType::CUDA);
            router_weights = std::make_shared<Tensor>(DataType::FP32,
                                                      std::vector<int64_t>{n_ids}, DeviceType::CUDA);
            router_softmax = std::make_shared<Tensor>(DataType::FP32,
                                                      std::vector<int64_t>{n_sm}, DeviceType::CUDA);
            packed_dev = std::make_shared<Tensor>(DataType::INT32,
                                                  std::vector<int64_t>{(int64_t)n_ids * 2},
                                                  DeviceType::CUDA);
            packed_h = std::make_shared<Tensor>(DataType::INT32,
                                                std::vector<int64_t>{(int64_t)n_ids * 2},
                                                DeviceType::CPU);
        }
        if (!expert_out || expert_out->numel() < (size_t)seq_len * hidden_dim) {
            expert_out = std::make_shared<Tensor>(DataType::FP32,
                                                   std::vector<int64_t>{seq_len, hidden_dim},
                                                   DeviceType::CUDA);
        }

        auto router_logits = ops::matmul_transB(ffn_normed, lw.ffn_gate_inp());
        check_err("router_logits");

        cuda::launch_moe_router(static_cast<const float*>(router_logits->data()),
                                static_cast<int*>(router_indices->data()),
                                static_cast<float*>(router_weights->data()),
                                static_cast<float*>(router_softmax->data()), n_expert,
                                n_expert_used, seq_len);
        check_err("router");

        {
            const size_t nb = (size_t)n_ids * sizeof(int32_t);
            char* pd = static_cast<char*>(packed_dev->data());
            cudaMemcpyAsync(pd, router_indices->data(), nb, cudaMemcpyDeviceToDevice);
            cudaMemcpyAsync(pd + nb, router_weights->data(), nb, cudaMemcpyDeviceToDevice);
            packed_h->copy_from(*packed_dev);
        }
        char* packed = static_cast<char*>(packed_h->data());
        const int* idx_data = reinterpret_cast<const int*>(packed);
        const float* w_data = reinterpret_cast<const float*>(packed + (size_t)n_ids * sizeof(int32_t));

        expert_out->zero_();
        check_err("zero_");
        float* out_data = static_cast<float*>(expert_out->data());

        auto extract_expert_2d = [](const TensorPtr& w3d, int expert_idx) -> TensorPtr {
            if (!w3d) return nullptr;
            auto& shp = w3d->shape();
            if (shp.size() < 2) return w3d;
            if (shp.size() == 3 && expert_idx < shp[0]) {
                auto expert_slice = w3d->slice(0, expert_idx, expert_idx + 1);
                return std::make_shared<Tensor>(Tensor::from_buffer(
                    expert_slice.data(), w3d->dtype(), std::vector<int64_t>{shp[1], shp[2]},
                    w3d->device(), /*own=*/false));
            }
            return w3d;
        };

        for (int s = 0; s < seq_len; ++s) {
            auto token_hidden =
                std::make_shared<Tensor>(ffn_normed->slice(0, s, s + 1).view({1, hidden_dim}));
            for (int k = 0; k < n_expert_used; ++k) {
                const int expert_idx = idx_data[s * n_expert_used + k];
                const float weight = w_data[s * n_expert_used + k];
                auto gate_w = extract_expert_2d(lw.ffn_gate_exps(), expert_idx);
                auto up_w = extract_expert_2d(lw.ffn_up_exps(), expert_idx);
                auto down_w = extract_expert_2d(lw.ffn_down_exps(), expert_idx);
                if (!gate_w || !up_w || !down_w) continue;
                auto gate = ops::matmul_transB(token_hidden, gate_w);
                check_err("gate gemv");
                auto up = ops::matmul_transB(token_hidden, up_w);
                check_err("up gemv");
                auto gated = ops::silu_multiply(gate, up);
                check_err("silu_multiply");
                auto down = ops::matmul_transB(gated, down_w);
                check_err("down gemv");
                cuda::launch_scale_accumulate(static_cast<const float*>(down->data()),
                                              out_data + s * hidden_dim, weight, hidden_dim);
                check_err("scale_accumulate");
            }
        }
        return expert_out;
    }
#endif

    // CPU path: mirror of PhimoeEngine::moe_ffn_cpu (no paging).
    auto router_logits = ops::matmul_transB(ffn_normed, lw.ffn_gate_inp());
    auto logits_cpu = ensure_cpu(router_logits);
    auto ffn_in_cpu = ensure_cpu(ffn_normed);
    const float* logits_data = static_cast<const float*>(logits_cpu->data());
    const float* ffn_in_data = static_cast<const float*>(ffn_in_cpu->data());

    auto expert_out = std::make_shared<Tensor>(DataType::FP32,
                                               std::vector<int64_t>{seq_len, hidden_dim},
                                               DeviceType::CPU);
    float* expert_out_data = static_cast<float*>(expert_out->data());
    std::fill_n(expert_out_data, (size_t)seq_len * hidden_dim, 0.0f);

    auto extract_expert_2d = [&](const TensorPtr& w3d, int expert_idx) -> TensorPtr {
        if (!w3d) return nullptr;
        auto& shp = w3d->shape();
        if (shp.size() < 2) return w3d;
        if (shp.size() == 3 && expert_idx < shp[0]) {
            auto expert_slice = w3d->slice(0, expert_idx, expert_idx + 1);
            return std::make_shared<Tensor>(Tensor::from_buffer(
                expert_slice.data(), w3d->dtype(), std::vector<int64_t>{shp[1], shp[2]},
                w3d->device(), /*own=*/false));
        }
        return w3d;
    };

    for (int s = 0; s < seq_len; ++s) {
        std::vector<float> probs(n_expert);
        float max_logit = -std::numeric_limits<float>::infinity();
        for (int e = 0; e < n_expert; ++e) {
            probs[e] = logits_data[s * n_expert + e];
            if (probs[e] > max_logit) max_logit = probs[e];
        }
        float sum_exp = 0.0f;
        for (int e = 0; e < n_expert; ++e) {
            probs[e] = std::exp(probs[e] - max_logit);
            sum_exp += probs[e];
        }
        for (int e = 0; e < n_expert; ++e) probs[e] /= sum_exp;

        std::vector<int> indices(n_expert);
        std::iota(indices.begin(), indices.end(), 0);
        std::partial_sort(indices.begin(), indices.begin() + n_expert_used, indices.end(),
                          [&](int a, int b) { return probs[a] > probs[b]; });

        float topk_sum = 0.0f;
        for (int k = 0; k < n_expert_used; ++k) topk_sum += probs[indices[k]];

        std::vector<TensorPtr> gate_w_k(n_expert_used), up_w_k(n_expert_used),
            down_w_k(n_expert_used);
        std::vector<float> route_w(n_expert_used);
        for (int k = 0; k < n_expert_used; ++k) {
            int expert_idx = indices[k];
            gate_w_k[k] = extract_expert_2d(lw.ffn_gate_exps(), expert_idx);
            up_w_k[k] = extract_expert_2d(lw.ffn_up_exps(), expert_idx);
            down_w_k[k] = extract_expert_2d(lw.ffn_down_exps(), expert_idx);
            route_w[k] = probs[expert_idx] / topk_sum;
        }

        auto token_hidden = std::make_shared<Tensor>(DataType::FP32,
                                                     std::vector<int64_t>{1, hidden_dim},
                                                     DeviceType::CPU);
        std::memcpy(token_hidden->data(), ffn_in_data + s * hidden_dim, hidden_dim * sizeof(float));
        float* out_row = expert_out_data + s * hidden_dim;

        std::vector<TensorPtr> gate_up_w;
        gate_up_w.reserve(2 * n_expert_used);
        for (int k = 0; k < n_expert_used; ++k) gate_up_w.push_back(gate_w_k[k]);
        for (int k = 0; k < n_expert_used; ++k) gate_up_w.push_back(up_w_k[k]);
        auto gate_up_out = ops::matmul_transB_shared_input(token_hidden, gate_up_w);
        const int n_ff = static_cast<int>(gate_w_k[0]->shape()[0]);
        const float* gu_data = static_cast<const float*>(gate_up_out->data());

        auto gated_stack = std::make_shared<Tensor>(DataType::FP32,
                                                    std::vector<int64_t>{n_expert_used, n_ff},
                                                    DeviceType::CPU);
        float* gated_data = static_cast<float*>(gated_stack->data());
        for (int k = 0; k < n_expert_used; ++k) {
            const float* gate_row = gu_data + (size_t)k * n_ff;
            const float* up_row = gu_data + (size_t)(n_expert_used + k) * n_ff;
            float* out_row_k = gated_data + (size_t)k * n_ff;
            for (int i = 0; i < n_ff; ++i) {
                float g = gate_row[i];
                out_row_k[i] = g / (1.0f + std::exp(-g)) * up_row[i];
            }
        }

        auto down_out = ops::matmul_transB_batched_pairs(gated_stack, down_w_k);
        const float* do_data = static_cast<const float*>(down_out->data());
        for (int k = 0; k < n_expert_used; ++k) {
            const float w = route_w[k];
            const float* er_data = do_data + (size_t)k * hidden_dim;
            for (int d = 0; d < hidden_dim; ++d) out_row[d] += w * er_data[d];
        }
    }
    return expert_out;
}

}  // namespace

int PhimoeGraphBuilder::build_layer(const GraphBuildContext& bctx) {
    ComputeGraph& graph = bctx.graph;
    const auto& cfg = bctx.config;
    const auto& lw = bctx.weights;
    const int hidden_idx = bctx.hidden_idx;
    const DeviceType dev = bctx.device;
    const int seq_len = bctx.seq_len;

    DecodeKitConfig kcfg;
    kcfg.num_heads = cfg.num_heads;
    kcfg.num_kv_heads = cfg.num_kv_heads;
    kcfg.head_dim = cfg.head_dim;
    kcfg.rope_theta = cfg.rope_theta;
    kcfg.use_neox_rope = cfg.use_neox_rope;

    // ---- 1. Pre-attention norm (+ bias) ----
    int attn_w_idx = graph.add_input(lw.attn_norm());
    int32_t eps_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
    std::memcpy(eps_params, &cfg.rms_norm_eps, sizeof(float));
    int normed_idx = graph.add_node("attn_norm", OpType::RMS_NORM, {hidden_idx, attn_w_idx},
                                    eps_params, dev);
    if (lw.attn_norm_bias()) {
        int bias_idx = graph.add_input(lw.attn_norm_bias());
        normed_idx = graph.add_node("attn_norm_bias", OpType::ADD_BIAS,
                                    {ref(normed_idx), bias_idx}, nullptr, dev);
    }

    // ---- 2. QKV projection (+ qkv bias) ----
    int wq_idx = graph.add_input(lw.wq());
    std::vector<int> q_inputs = {ref(normed_idx), wq_idx};
    if (lw.bq()) q_inputs.push_back(graph.add_input(lw.bq()));
    int q_idx = graph.add_node("q_proj", OpType::MUL_MAT_TRANSB, q_inputs, nullptr, dev);

    int wk_idx = graph.add_input(lw.wk());
    std::vector<int> k_inputs = {ref(normed_idx), wk_idx};
    if (lw.bk()) k_inputs.push_back(graph.add_input(lw.bk()));
    int k_idx = graph.add_node("k_proj", OpType::MUL_MAT_TRANSB, k_inputs, nullptr, dev);

    int wv_idx = graph.add_input(lw.wv());
    std::vector<int> v_inputs = {ref(normed_idx), wv_idx};
    if (lw.bv()) v_inputs.push_back(graph.add_input(lw.bv()));
    int v_idx = graph.add_node("v_proj", OpType::MUL_MAT_TRANSB, v_inputs, nullptr, dev);

    // ---- 3. RoPE ----
    int q_rope_idx = emit_rope_node(bctx, q_idx, /*is_q=*/1, cfg.num_heads, kcfg);
    int k_rope_idx = emit_rope_node(bctx, k_idx, /*is_q=*/0, cfg.num_kv_heads, kcfg);

    // ---- 4. KV write + read ----
    KVNodes kv = emit_kv_nodes(bctx, k_rope_idx, v_idx);

    // ---- 5. Attention ----
    int attn_idx = emit_flash_attn_node(bctx, q_rope_idx, kv, kcfg);

    // ---- 6. Output projection (+ bias) + residual ----
    int wo_idx = graph.add_input(lw.wo());
    std::vector<int> wo_inputs = {ref(attn_idx), wo_idx};
    if (lw.bo()) wo_inputs.push_back(graph.add_input(lw.bo()));
    int proj_idx = graph.add_node("out_proj", OpType::MUL_MAT_TRANSB, wo_inputs, nullptr, dev);
    int after_attn_idx = graph.add_node("residual_add", OpType::ADD,
                                        {hidden_idx, ref(proj_idx)}, nullptr, dev);

    // ---- 7. FFN norm (+ bias) ----
    int ffn_w_idx = graph.add_input(lw.ffn_norm());
    int ffn_normed_idx = graph.add_node("ffn_norm", OpType::RMS_NORM,
                                        {ref(after_attn_idx), ffn_w_idx}, eps_params, dev);
    if (lw.ffn_norm_bias()) {
        int fbias_idx = graph.add_input(lw.ffn_norm_bias());
        ffn_normed_idx = graph.add_node("ffn_norm_bias", OpType::ADD_BIAS,
                                        {ref(ffn_normed_idx), fbias_idx}, nullptr, dev);
    }

    // ---- 8. MoE FFN ----
    // Typed all-device path (CUDA + grouped-capable dtypes): router -> gateup ->
    // silu-mul -> down, all capture-safe kernel launches on planned buffers.
    // Otherwise fall back to the per-expert closure (numerically identical, but
    // contains a blocking D2H so the graph can never be captured).
    auto gate3d_chk = lw.ffn_gate_exps();
    auto up3d_chk = lw.ffn_up_exps();
    auto down3d_chk = lw.ffn_down_exps();
    const bool moe_typed =
        dev == DeviceType::CUDA && gate3d_chk && up3d_chk && down3d_chk &&
        gate3d_chk->dtype() == up3d_chk->dtype() &&
        ((gate3d_chk->dtype() == DataType::IQ2_XS &&
          down3d_chk->dtype() == DataType::IQ4_NL) ||
         (gate3d_chk->dtype() == DataType::IQ2_S &&
          down3d_chk->dtype() == DataType::IQ2_S));

    int moe_idx;
    if (moe_typed) {
        const int n_expert = cfg.n_expert;
        const int n_expert_used = cfg.n_expert_used > 0 ? cfg.n_expert_used : 1;
        const int n_ff = static_cast<int>(gate3d_chk->shape()[1]);
        int32_t moe_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
        moe_params[0] = seq_len;
        moe_params[1] = n_expert_used;
        moe_params[2] = n_expert;
        // gateup: K=hidden, N=n_ff; down: K=n_ff, N=hidden
        int32_t gateup_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
        gateup_params[0] = seq_len;
        gateup_params[1] = n_expert_used;
        gateup_params[2] = n_expert;
        gateup_params[3] = cfg.hidden_dim;
        gateup_params[4] = n_ff;
        int32_t down_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
        down_params[0] = seq_len;
        down_params[1] = n_expert_used;
        down_params[2] = n_expert;
        down_params[3] = n_ff;
        down_params[4] = cfg.hidden_dim;

        int logits_idx =
            graph.add_node("moe_router_logits", OpType::MUL_MAT_TRANSB,
                           {ref(ffn_normed_idx), graph.add_input(lw.ffn_gate_inp())}, nullptr,
                           dev);
        int router_idx =
            graph.add_node("moe_router", OpType::MOE_ROUTER, {ref(logits_idx)}, moe_params, dev);
        int gateup_idx = graph.add_node("moe_gateup", OpType::MOE_GATEUP,
                                        {ref(ffn_normed_idx), graph.add_input(gate3d_chk),
                                         graph.add_input(up3d_chk), ref(router_idx)},
                                        gateup_params, dev);
        int gated_idx =
            graph.add_node("moe_silu_mul", OpType::MOE_SILU_MUL, {ref(gateup_idx)},
                           gateup_params, dev);
        moe_idx = graph.add_node("moe_down", OpType::MOE_DOWN,
                                 {ref(gated_idx), graph.add_input(down3d_chk),
                                  ref(router_idx)},
                                 down_params, dev);
    } else {
        // The router is computed inside phimoe_moe_ffn (it needs the normalized
        // FFN input, not the router logits), so the closure takes ffn_normed
        // directly and recomputes the router logits.
        moe_idx = graph.add_node(
            "moe_ffn", "moe_ffn", {ref(ffn_normed_idx)},
            [lw, cfg, seq_len = bctx.seq_len, layer_idx = bctx.layer_idx](
                const std::vector<TensorPtr>& inputs) -> TensorPtr {
                return phimoe_moe_ffn(lw, cfg, inputs[0], seq_len, layer_idx);
            },
            dev);
    }

    // ---- 10. Output residual ----
    return graph.add_node("ffn_residual_add", OpType::ADD,
                          {ref(after_attn_idx), ref(moe_idx)}, nullptr, dev);
}

int PhimoeGraphBuilder::build_output(ComputeGraph& graph, int hidden_idx,
                                     const ModelWeights& weights, const ModelConfig& cfg,
                                     DeviceType dev) {
    int out_norm_w_idx = graph.add_input(weights.output_norm);
    float out_eps = cfg.rms_norm_eps;
    int32_t out_eps_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
    std::memcpy(out_eps_params, &out_eps, sizeof(float));
    int norm_idx = graph.add_node("output_norm", OpType::RMS_NORM,
                                  {ref(hidden_idx), out_norm_w_idx}, out_eps_params, dev);

    if (weights.output_norm_bias) {
        int onb_idx = graph.add_input(weights.output_norm_bias);
        norm_idx = graph.add_node("output_norm_bias", OpType::ADD_BIAS,
                                  {ref(norm_idx), onb_idx}, nullptr, dev);
    }

    auto output_weight = weights.output_weight;
    if (!output_weight && cfg.tie_embeddings) {
        output_weight = weights.token_embedding;
    }
    int out_w_idx = graph.add_input(output_weight);
    int proj_idx = graph.add_node("output_proj", OpType::OUTPUT_PROJ,
                                  {ref(norm_idx), out_w_idx}, nullptr, dev);

    if (weights.output_bias) {
        int ob_idx = graph.add_input(weights.output_bias);
        proj_idx = graph.add_node("output_bias", OpType::ADD_BIAS,
                                  {ref(proj_idx), ob_idx}, nullptr, dev);
    }
    return proj_idx;
}

}  // namespace forge
