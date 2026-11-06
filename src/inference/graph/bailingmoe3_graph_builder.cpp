#include "forge/inference/graph/bailingmoe3_graph_builder.h"

#include <cstdlib>
#include <cstring>
#include <mutex>

#include "cpu/gdn.h"
#include "forge/engines/bailingmoe3_engine.h"
#include "forge/inference/forward_request.h"
#include "forge/inference/graph/graph_runtime_state.h"
#include "forge/op_dispatch.h"
#include "forge/op_enum.h"
#include "forge/operators.h"

namespace forge {

// ---------------------------------------------------------------------------
// Typed-stage dst kernels
// ---------------------------------------------------------------------------
// The three BM3_* nodes each wrap a stateful kernel group (absorbed-MLA
// latent/history/attention, GDN conv + recurrence, MoE router + experts).
// op_params bakes the engine pointer and the GraphRuntimeState pointer; both
// are stable for the lifetime of the graph, and GraphRuntime::inject_runtime
// refreshes start_pos / seq_id in that state before every execute().
//
// These nodes are intentionally NOT in CudaGraphRunner's safe-op whitelist:
// the underlying cuda_mla / cuda_gdn launchers target the legacy stream and
// the engine still allocates host-side scratch and grows MLA history. Capture
// is therefore rejected and the graph runs eagerly — the same execution mode
// the whole-layer closure used. What changes is that all the GEMMs, norms,
// gates and residuals are now typed dst-injected nodes instead of host code.
namespace {

// op_params layout (int32 slots; 64 bytes total):
//   [0..1]  Bailingmoe3Engine*      [2..3]  const GraphRuntimeState*
//   [4]     layer_idx               [5]     seq_len
//   [6]     kind                    [7]     device
//   [8]     rows                    [9]     cols
//   [10..11] const int64_t* dev_dyn (device scalar array, start_pos at [0])
constexpr int kBm3LayerIdx = 4;
constexpr int kBm3SeqLen = 5;
constexpr int kBm3Kind = 6;
constexpr int kBm3Dev = 7;
constexpr int kBm3Rows = 8;
constexpr int kBm3Cols = 9;
constexpr int kBm3PosDev = 10;

void bm3_stage_kernel_dst(const std::vector<TensorPtr>& inputs, TensorPtr dst,
                          const int32_t* params, cudaStream_t stream) {
    Bailingmoe3Engine* engine = nullptr;
    const GraphRuntimeState* rt = nullptr;
    const int64_t* pos_dev = nullptr;
    if (!params)
        throw std::runtime_error("BM3 stage: missing op_params");
    std::memcpy(&engine, params, sizeof(engine));
    std::memcpy(&rt, params + 2, sizeof(rt));
    std::memcpy(&pos_dev, params + kBm3PosDev, sizeof(pos_dev));
    if (!engine || !dst)
        throw std::runtime_error("BM3 stage: null engine or dst");
    const int64_t start_pos = rt ? rt->start_pos : 0;
    const int seq_id = rt ? rt->seq_id : 0;
    engine->graph_stage(params[kBm3Kind], inputs, dst, params[kBm3LayerIdx],
                        params[kBm3SeqLen], start_pos, seq_id,
                        static_cast<DeviceType>(params[kBm3Dev]), stream, pos_dev);
}

}  // namespace

void register_bm3_graph_kernels() {
    static std::once_flag once;
    std::call_once(once, [] {
        auto& d = OpDispatch::instance();
        d.register_kernel_dst(OpType::BM3_MLA_ATTN, DeviceType::CUDA,
                              bm3_stage_kernel_dst);
        d.register_kernel_dst(OpType::BM3_GDN_CONV, DeviceType::CUDA,
                              bm3_stage_kernel_dst);
        d.register_kernel_dst(OpType::BM3_MOE, DeviceType::CUDA,
                              bm3_stage_kernel_dst);
    });
}

// ---------------------------------------------------------------------------
// Whole-layer closure (verified baseline / per-component rollback)
// ---------------------------------------------------------------------------
namespace {

inline int ref(int node_idx) { return -(node_idx + 1); }

// LayerExecutionContext holds `const ForwardRequest&`, so the request must be
// owned by a stack frame that outlives the closure body. Never return a context
// built from a helper-local request (dangling reference -> garbage start_pos).
inline LayerExecutionContext make_lctx(const ModelConfig& cfg, const LayerWeights& lw,
                                       const ForwardRequest& req, int layer_idx,
                                       DeviceType dev) {
    return LayerExecutionContext{cfg, lw, req, layer_idx, DeviceTarget{dev}};
}

inline ForwardRequest make_lctx_req(GraphRuntimeStatePtr runtime, int seq_len) {
    ForwardRequest req;
    req.n_tokens = seq_len;
    req.start_pos = runtime ? runtime->start_pos : 0;
    req.seq_id = runtime ? runtime->seq_id : 0;
    req.is_prefill = seq_len > 1;
    req.rope_pos_offset = 0;
    return req;
}

// Bitmask: bit0 = MLA attention, bit1 = GDN conv, bit2 = MoE FFN,
// bit3 = dense FFN. A layer uses the fully typed chain only when every bit it
// needs is set; otherwise it falls back to the whole-layer closure. Setting
// FORGE_BM3_TYPED=0 restores the exact pre-change graph.
int bm3_typed_mask() {
    static const int mask = [] {
        const char* s = std::getenv("FORGE_BM3_TYPED");
        return s ? std::atoi(s) : 15;
    }();
    return mask;
}

int add_closure_layer(const GraphBuildContext& bctx) {
    auto engine = static_cast<Bailingmoe3Engine*>(bctx.engine);
    auto runtime = bctx.runtime;
    const ModelConfig& cfg = bctx.config;
    const LayerWeights& lw = bctx.weights;
    const int layer_idx = bctx.layer_idx;
    const int seq_len = bctx.seq_len;
    const DeviceType dev = bctx.device;
    return bctx.graph.add_node(
        "bailingmoe3_layer", "bailingmoe3_layer", {bctx.hidden_idx},
        [engine, runtime, cfg, lw, layer_idx, seq_len, dev](
            const std::vector<TensorPtr>& inputs) -> TensorPtr {
            ForwardRequest req = make_lctx_req(runtime, seq_len);
            LayerExecutionContext lctx = make_lctx(cfg, lw, req, layer_idx, dev);
            return engine->graph_forward_layer(inputs[0], lctx);
        },
        dev);
}

// Pack a BM3_* stage node's op_params.
void pack_stage(int32_t* p, const GraphBuildContext& bctx, int kind, int rows, int cols) {
    Bailingmoe3Engine* engine = static_cast<Bailingmoe3Engine*>(bctx.engine);
    const GraphRuntimeState* rt = bctx.runtime.get();
    const int64_t* pos_dev = bctx.dev_dyn_params;
    std::memset(p, 0, OP_PARAMS_MAX_SIZE);
    std::memcpy(p, &engine, sizeof(engine));
    std::memcpy(p + 2, &rt, sizeof(rt));
    std::memcpy(p + kBm3PosDev, &pos_dev, sizeof(pos_dev));
    p[kBm3LayerIdx] = bctx.layer_idx;
    p[kBm3SeqLen] = bctx.seq_len;
    p[kBm3Kind] = kind;
    p[kBm3Dev] = static_cast<int>(bctx.device);
    p[kBm3Rows] = rows;
    p[kBm3Cols] = cols;
}

}  // namespace

// ---------------------------------------------------------------------------
// Typed layer chain
// ---------------------------------------------------------------------------
int Bailingmoe3GraphBuilder::build_layer(const GraphBuildContext& bctx) {
    register_bm3_graph_kernels();

    ComputeGraph& graph = bctx.graph;
    const ModelConfig& cfg = bctx.config;
    const LayerWeights& lw = bctx.weights;
    const int layer_idx = bctx.layer_idx;
    const int seq_len = bctx.seq_len;
    const DeviceType dev = bctx.device;

    const bool is_recurrent =
        (layer_idx < static_cast<int>(cfg.head_count_kv.size())) &&
        cfg.head_count_kv[layer_idx] == 0;
    const bool is_dense = layer_idx < cfg.leading_dense_block_count;
    const int needed = (is_recurrent ? 2 : 1) | (is_dense ? 8 : 4);
    const bool typed = dev == DeviceType::CUDA && bctx.engine && bctx.runtime &&
                       ((bm3_typed_mask() & needed) == needed);

    if (!typed)
        return add_closure_layer(bctx);

    auto* engine = static_cast<Bailingmoe3Engine*>(bctx.engine);
    // Capture is only safe when every stage stays on the graph stream: device
    // dynamic params must be available (decode graph), and every MoE layer must
    // take the fully-device grouped path (no per-expert D2H sync).
    const bool capture_ok = bctx.dev_dyn_params != nullptr && engine->graph_capture_ready();
    if (!capture_ok) {
        // Eager on stream 0: legacy-stream kernels would otherwise be silently
        // dropped by cudaStreamCaptureModeGlobal.
        graph.set_force_legacy_stream(true);
    }

    // Allocate every device buffer/cache the stages will touch BEFORE capture.
    // Called once per layer; idempotent and sized at fixed capacity so the
    // baked pointers never change between prefill and decode graph builds.
    engine->graph_prewarm(bctx.runtime->seq_id, seq_len);

    // The fixed MLA store and recurrent state are per-seq; a captured graph
    // bakes their device pointers, so a seq change must force a rebuild.
    if (bctx.baked_seq_slot)
        *bctx.baked_seq_slot = bctx.runtime->seq_id;

    int32_t rms_p[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
    std::memcpy(rms_p, &cfg.rms_norm_eps, sizeof(float));

    auto add_w = [&](const TensorPtr& w) { return graph.add_input(w); };
    auto mm = [&](const char* name, int src, const TensorPtr& w) {
        return graph.add_node(name, OpType::MUL_MAT_TRANSB, {ref(src), add_w(w)},
                              nullptr, dev);
    };
    auto rms = [&](const char* name, int src, const TensorPtr& w) {
        return graph.add_node(name, OpType::RMS_NORM, {ref(src), add_w(w)}, rms_p, dev);
    };
    auto add = [&](const char* name, int a, int b) {
        return graph.add_node(name, OpType::ADD, {ref(a), ref(b)}, nullptr, dev);
    };
    auto silu_mul = [&](const char* name, int gate, int up) {
        return graph.add_node(name, OpType::SILU_MUL, {ref(gate), ref(up)}, nullptr, dev);
    };
    auto stage = [&](OpType op, const char* name, int kind,
                     const std::vector<int>& inputs, int cols) {
        int32_t p[OP_PARAMS_MAX_SIZE / sizeof(int32_t)];
        pack_stage(p, bctx, kind, seq_len, cols);
        return graph.add_node(name, op, inputs, p, dev);
    };

    // ---- attention norm ----
    const int normed = graph.add_node("attn_norm", OpType::RMS_NORM,
                                      {bctx.hidden_idx, add_w(lw.attn_norm())}, rms_p, dev);

    int attn_proj;
    if (!is_recurrent) {
        // ---- absorbed MLA: low-rank projections as typed nodes ----
        const int q_low = mm("q_a_proj", normed, lw.wq_a());
        const int q_low_norm = rms("q_a_norm", q_low, lw.attn_q_a_norm());
        const int q_flat = mm("q_b_proj", q_low_norm, ops::flatten_rows(lw.wq_b()));
        const int c_cur = mm("kv_a_proj", normed, lw.kv_a_proj());
        const int gate = mm("attn_gate", normed, lw.attn_gate());

        const int v_dim = cfg.mla_value_dim > 0 ? cfg.mla_value_dim : 128;
        const int attn_out = stage(OpType::BM3_MLA_ATTN, "mla_attn", 0,
                                   {ref(q_flat), ref(c_cur), ref(gate)},
                                   cfg.num_heads * v_dim);
        attn_proj = mm("attn_wo", attn_out, lw.wo());
    } else {
        // ---- GDN / KDA: six projections as typed nodes ----
        const int q0 = mm("gdn_q", normed, lw.attn_q());
        const int k0 = mm("gdn_k", normed, lw.attn_k());
        const int v0 = mm("gdn_v", normed, lw.attn_v());
        const int decay = mm("gdn_decay", normed, lw.ssm_f_a());
        const int beta = mm("gdn_beta", normed, lw.ssm_beta());
        const int out_gate = mm("gdn_out_gate", normed, lw.ssm_g_a());

        const int d_inner = static_cast<Bailingmoe3Engine*>(bctx.engine)
                                ->bailingmoe3_recurrent()->dims().d_inner();
        const int gdn_out = stage(OpType::BM3_GDN_CONV, "gdn_conv", 1,
                                  {ref(q0), ref(k0), ref(v0), ref(decay), ref(beta),
                                   ref(out_gate)},
                                  d_inner);
        attn_proj = mm("attn_wo", gdn_out, lw.wo());
    }

    const int after_attn = graph.add_node("attn_residual", OpType::ADD,
                                          {bctx.hidden_idx, ref(attn_proj)}, nullptr, dev);

    // ---- FFN norm ----
    const int ffn_normed = rms("ffn_norm", after_attn, lw.ffn_norm());

    if (is_dense) {
        const int gate = mm("ffn_gate", ffn_normed, lw.w1());
        const int up = mm("ffn_up", ffn_normed, lw.w3());
        const int gated = silu_mul("ffn_silu_mul", gate, up);
        const int down = mm("ffn_down", gated, lw.w2());
        return add("ffn_residual", after_attn, down);
    }

    // ---- MoE: shared expert + router logits as typed nodes ----
    const int s_gate = mm("moe_shared_gate", ffn_normed, lw.ffn_gate_shexp());
    const int s_up = mm("moe_shared_up", ffn_normed, lw.ffn_up_shexp());
    const int s_gated = silu_mul("moe_shared_silu_mul", s_gate, s_up);
    const int shared = mm("moe_shared_down", s_gated, lw.ffn_down_shexp());
    const int router_logits = mm("moe_router_logits", ffn_normed, lw.ffn_gate_inp());

    // The engine stage applies both residual adds, so this is the layer output.
    return stage(OpType::BM3_MOE, "moe_experts", 2,
                 {ref(ffn_normed), ref(router_logits), ref(shared), ref(after_attn)},
                 cfg.hidden_dim);
}

int Bailingmoe3GraphBuilder::build_output(ComputeGraph& graph, int hidden_idx,
                                         const ModelWeights& weights, const ModelConfig& cfg,
                                         DeviceType dev) {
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
        return graph.add_node("output_proj", OpType::MUL_MAT_TRANSB,
                              {ref(normed_idx), out_w_idx}, nullptr, dev);
    }
    return normed_idx;
}

}  // namespace forge
