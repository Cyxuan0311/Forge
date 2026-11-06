#pragma once

#include <unordered_map>
#include <vector>

#include "forge/engines/transformer_engine.h"
#include "forge/inference/layers/bailingmoe3_recurrent_memory.h"

#ifdef USE_CUDA
#    include <cuda_runtime.h>
#else
struct CUstream_st;
typedef CUstream_st* cudaStream_t;
#endif

namespace forge {

// BailingMoE3 (Ling 3.0) 推理引擎。
//
// 混合架构: 每个层是以下三类分支之一 ——
//   1. GDN/KDA 循环注意力层  (head_count_kv[layer] == 0)
//   2. absorbed MLA 层        (head_count_kv[layer] > 0, kv heads = 1)
//   3. FFN: leading_dense_block_count 层之前为稠密 FFN, 之后为 MoE
//      (sigmoid 路由 + 共享专家)
//
// 自定义 GDN/MLA orchestration 仍在 CPU 上执行；矩阵乘法可按 layer device
// 使用 CUDA 权重和 GEMV，结果在需要 CPU recurrence/attention 时显式回传。
class Bailingmoe3Engine : public TransformerEngine {
public:
    explicit Bailingmoe3Engine(Model& model, InferenceContext& ctx);

    std::string name() const override { return "bailingmoe3"; }

    void reset() override;

    // GDN/KDA 层状态在 Bailingmoe3RecurrentMemory, MLA latent 历史由引擎自管,
    // 都不在 paged KV 里; prefix hit 会以零状态续算后缀。禁用 radix 前缀缓存。
    bool prefix_cache_supported() const override { return false; }

    // gpu_layers == 0: all CPU. gpu_layers > 0: all CUDA (rejected until the
    // GDN/MLA CUDA path lands). Partial offload is intentionally rejected
    // because the recurrent/MLA paths have whole-model device state and cannot
    // safely mix CPU pointers with CUDA weights.
    void set_gpu_layers(int gpu_layers) override;
    // bailingmoe3 currently cannot offload, so uses_gpu() is false even when
    // -ngl -1 was requested (the base would have reported "on GPU").
    bool uses_gpu() const override { return cuda_mode_; }

    TensorPtr forward_request(const ForwardRequest& req) override;

    Bailingmoe3RecurrentMemory* bailingmoe3_recurrent() { return &recurrent_memory_; }
    const Bailingmoe3RecurrentMemory* bailingmoe3_recurrent() const { return &recurrent_memory_; }

    // ---- CUDA Graph typed-stage entry point ----
    // The builder emits typed MUL_MAT_TRANSB / RMS_NORM nodes for the cheap
    // projections and one typed BM3_* node for each stateful kernel group.
    // `proj` holds those precomputed tensors; `dst` is the planner buffer the
    // stage must write into. This dispatches to the SAME apply_mla_cuda /
    // apply_gdn_cuda / apply_moe_ffn the imperative path uses, so there is one
    // implementation of each kernel sequence rather than a graph-path copy.
    //
    // kind 0 = absorbed MLA attention, proj = {q_flat, c_cur, gate}
    // kind 1 = GDN conv + recurrence,  proj = {q, k, v, decay, beta, out_gate}
    // kind 2 = MoE router + experts,   proj = {ffn_normed, router_logits, shared, x}
    //
    // `stream` is the graph's execution stream (the capture stream during
    // cudaStreamBeginCapture). `pos_dev` points at dev_dyn[0] = start_pos; a
    // replayed graph re-reads it on the GPU instead of trusting the host value
    // that was baked into the kernel arguments at capture time.
    TensorPtr graph_stage(int kind, const std::vector<TensorPtr>& proj,
                          const TensorPtr& dst, int layer_idx, int seq_len,
                          int64_t start_pos, int seq_id, DeviceType dev,
                          cudaStream_t stream = 0, const int64_t* pos_dev = nullptr);

    // ---- Capture preparation (called by the builder at graph-build time) ----
    // Eagerly allocate every device buffer / cache the typed stages will touch:
    // fixed-capacity MLA history stores, per-step MLA scratch, GDN cache,
    // per-seq recurrent state, grouped-MoE scratch, the CPU router bias and
    // the MLA q_abs scratch pool. Nothing may cudaMalloc during capture.
    void graph_prewarm(int seq_id, int seq_len);

    // True when every MoE layer takes the fully-device grouped path. The
    // per-expert fallback does a D2H sync each step and cannot be captured;
    // the builder keeps such graphs on the legacy stream instead.
    bool graph_capture_ready() const;

    // Rows in the fixed MLA history store (derived from the requested context).
    int mla_history_capacity() const;

protected:
    TensorPtr forward_layer(const TensorPtr& hidden, const LayerExecutionContext& lctx) override;
    bool init_weights() override;

    void init_kv_cache(const ModelConfig& cfg) override;

private:
    // 注意力分支
    TensorPtr apply_attention(const TensorPtr& normed, const LayerExecutionContext& lctx);
    TensorPtr apply_mla(const TensorPtr& normed, const LayerExecutionContext& lctx);
    TensorPtr apply_gdn(const TensorPtr& normed, const LayerExecutionContext& lctx);

    // CUDA 后端分支 (设备感知)。输入/输出均为 CUDA 张量, 状态缓冲由
    // recurrent_memory_ 的设备后端持有。仅在 USE_CUDA 构建中可用; CPU-only
    // 构建走 apply_mla/apply_gdn, 故此处声明一并守卫, 避免链接器为
    // 未编译的 cuda::* 符号报 undefined reference。
#ifdef USE_CUDA
    // `proj` / `out` non-null only on the typed-graph stage path. `stream` and
    // `pos_dev` are capture plumbing; defaults keep imperative callers intact.
    TensorPtr apply_mla_cuda(const TensorPtr& normed, const LayerExecutionContext& lctx,
                             const std::vector<TensorPtr>* proj = nullptr,
                             const TensorPtr& out = nullptr,
                             cudaStream_t stream = 0,
                             const int64_t* pos_dev = nullptr);
    TensorPtr apply_gdn_cuda(const TensorPtr& normed, const LayerExecutionContext& lctx,
                             const std::vector<TensorPtr>* proj = nullptr,
                             const TensorPtr& out = nullptr,
                             cudaStream_t stream = 0);
#endif

    // FFN 分支
    TensorPtr apply_ffn(const TensorPtr& attn_residual, const LayerExecutionContext& lctx);
    TensorPtr apply_dense_ffn(const TensorPtr& x, const LayerExecutionContext& lctx);
    TensorPtr apply_moe_ffn(const TensorPtr& x, const LayerExecutionContext& lctx,
                            const std::vector<TensorPtr>* proj = nullptr,
                            const TensorPtr& out = nullptr,
                            cudaStream_t stream = 0);

    // Idempotent per-layer GDN cache init. Called from graph_prewarm (build
    // time, never inside capture) and defensively from apply_gdn_cuda.
    void ensure_gdn_cache(int layer_idx);
    // Idempotent MLA weight-cache init (FP32 dequant + device upload).
    void ensure_mla_cache(int layer_idx);

    Bailingmoe3RecurrentMemory& recurrent_memory_;
    int n_layers_ = 0;
    bool cuda_mode_ = false;

    struct MlaCache {
        TensorPtr kb_fp32;
        TensorPtr vb_fp32;
        TensorPtr kb_fp32_dev;  // CUDA 后端复用的设备副本
        TensorPtr vb_fp32_dev;
        // wq_b 的展平视图 [n_head*qk_head_dim, q_lora]: 视图共享权重存储
        // (无拷贝、无 host 往返), 按层缓存以避免每 token 重建 Tensor。
        TensorPtr wq_b_flat;
    };
    std::vector<MlaCache> mla_cache_;

    // GDN 层逐层缓存: 卷积权重与极小的 bias/a/nw 常量全部驻留设备端,
    // init 时一次性上传。若逐次 H2D (cudaMemcpy), 每步 18 层 × 3 次阻塞拷贝
    // 会把默认流流水线整条排空。
    struct GdnCache {
        TensorPtr conv_w_q;   // 设备端 [d_inner, d_conv]
        TensorPtr conv_w_k;
        TensorPtr conv_w_v;
        TensorPtr bias_d;     // 设备端 [d_inner]
        TensorPtr a_d;        // 设备端 [num_heads]
        TensorPtr nw_d;       // 设备端 [head_dim]
        bool init = false;
    };
    std::vector<GdnCache> gdn_cache_;

    // MoE grouped CUDA scratch (按需扩容, 跨层/跨步复用)。分组 top-k 路由是
    // host 控制流: 路由结果先写入 host 数组再整块上传设备; gate/up/gated
    // [seq*k, n_ff] 与 expert_out [seq, hidden] 全程驻留设备, 消除逐专家的
    // D2D 拷贝与临时张量分配 (每层 launch 数 ~55 -> ~5)。
    struct MoeCudaScratch {
        TensorPtr idx_h, w_h;                   // host   [seq*k]  int32 / fp32
        TensorPtr idx_d, w_d;                   // device [seq*k]
        TensorPtr gate_out, up_out, gated_out;  // device [seq*k, n_ff]
        TensorPtr expert_out;                   // device [seq, hidden]
        TensorPtr ffn_sum;                      // device [max_seq, hidden] add scratch
        TensorPtr bias_host;                    // cached CPU copy of ffn_exp_probs_b
    };
    MoeCudaScratch moe_;

    // CPU-only path: per-(layer, seq) growing derived history. Still used by
    // apply_mla() on the CPU; the CUDA path uses the fixed device store below.
    struct MlaDerived {
        TensorPtr c_nope_norm;  // [total, kv_lora]
        TensorPtr k_pe_rot;     // [total, rope_dim]
        TensorPtr v_all;        // [total, n_head*v_dim]
    };
    std::vector<std::unordered_map<int, MlaDerived>> mla_derived_hist_;

    // ---- Capture-safe fixed-capacity MLA history (CUDA typed graph only) ----
    // One store per (layer, seq_id). Pointers are stable for the engine's
    // lifetime, so they can be baked into a captured graph. New rows are
    // scattered into row `start_pos` by a device kernel reading dev_dyn[0];
    // attention reads rows [0, start_pos+seq_len). No append_rows, no
    // per-step cudaMalloc and no synchronous D2D copies.
    struct MlaDevStore {
        TensorPtr c_nope_norm;  // [cap, kv_lora]
        TensorPtr k_pe_rot;     // [cap, rope_dim]
        TensorPtr v_all;        // [cap, n_head*v_dim]
        int cap = 0;
    };
    std::vector<std::unordered_map<int, MlaDevStore>> mla_dev_store_;

    // Per-step derived-row scratch, shared across layers (stages run strictly
    // in order on one stream). Sized for the largest chunk a graph can see.
    struct MlaDevScratch {
        TensorPtr c_nope_raw;     // [rows, kv_lora]
        TensorPtr c_rope_raw;     // [rows, rope_dim]
        TensorPtr c_nope_norm;    // [rows, kv_lora]
        TensorPtr k_pe_rot;       // [rows, rope_dim]
        TensorPtr v_all;          // [rows, n_head*v_dim]
        TensorPtr gdn_attn;       // [rows, d_inner] recurrence output
        int rows = 0;
    };
    MlaDevScratch mla_scratch_;
};

}  // namespace forge
