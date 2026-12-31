#pragma once

#include "forge/context.h"
#include "forge/engine.h"
#include "forge/engines/expert_page_cache.h"
#include "forge/engines/expert_slot_bank.h"
#include "forge/inference/execution_plan.h"
#include "forge/inference/graph/batch_graph_runner.h"
#include "forge/inference/graph/graph_runtime.h"
#include "forge/inference/layer_execution_context.h"
#include "forge/kv_cache.h"
#include "forge/kv_memory.h"
#include "forge/model.h"

namespace forge {

class TransformerEngine;
class CommonBatchGraphHooks;  // 批式图共享钩子(定义于 inference/graph)

class TransformerEngine : public InferenceEngine {
public:
    explicit TransformerEngine(Model& model, InferenceContext& ctx);

    TensorPtr forward_request(const ForwardRequest& req) override;
    TensorPtr forward_batch(const InferenceBatch& batch) override;
    TensorPtr forward_from_hidden(const TensorPtr& hidden, int64_t start_pos,
                                  bool return_all_logits = true) override;
    void reset() override;
    void set_gpu_layers(int gpu_layers) override;
    // Multi-GPU overload: gpu_layers_per_dev[i] = layers on GPU i
    void set_gpu_layers(int gpu_layers, const std::vector<int>& gpu_layers_per_dev);
    int gpu_layers() const override { return gpu_layers_; }
    // Whether this engine will actually execute on CUDA. Base: any non-zero
    // n_gpu_layers (explicit >0 or auto -1) means "on GPU". Engines that cannot
    // offload (e.g. bailingmoe3, until its GDN/MLA CUDA path lands) override to
    // report the real backend, so the CLI still auto-tunes CPU threads instead
    // of silently leaving them at the default when GPU is unavailable.
    virtual bool uses_gpu() const { return gpu_layers_ != 0; }
    // 单请求 graph decode 是否要求全部层都在 GPU 上。混合 offload 时部分层的
    // matmul 落在 CPU 执行, graph 节点为 GPU 布局预分配的 dst 缓冲与 CPU 内核
    // 的内存布局预期不一致(实测 gemma4 + Q3_K CPU 层在 gemm_q3_K_avx2 内越界
    // 崩溃), 需要禁用 graph 的引擎 override 返回 true, forward_layers 会回退
    // imperative 并给出告警。
    virtual bool graph_requires_full_offload() const { return false; }
    void set_kv_cache_dtype(KVCacheDType dtype) {
        kv_cache_dtype_ = dtype;
        kv_cache_type_config_.type_k = dtype;
        kv_cache_type_config_.type_v = dtype;
    }
    // Per-K/V cache types. set_kv_cache_dtype() collapses both to one value,
    // which is the only thing the old --kv-cache-dtype could express; this is
    // what -ctk / -ctv need. The KV cache and its storage already carry
    // asymmetric types (KVCacheTypeConfig, KVCache::kv_config()), so nothing
    // downstream had to change -- the types were only ever forced to agree here.
    // Runtime inference setting, not a model property: the model is held by const
    // reference, and whether rotation is worth it depends on the KV dtype chosen
    // at run time, not on what the GGUF says.
    void set_rope_k_quant(bool v) { rope_k_quant_ = v; }
    bool rope_k_quant() const { return rope_k_quant_; }

    void set_kv_cache_type_config(const KVCacheTypeConfig& cfg) {
        kv_cache_type_config_ = cfg;
        // Keep the legacy scalar in sync so any reader that has not been
        // converted sees K's type rather than a stale default.
        kv_cache_dtype_ = cfg.type_k;
    }
    const KVCacheTypeConfig& kv_cache_type_config() const { return kv_cache_type_config_; }
    // User-requested KV cache context size (0 = auto: min(model max_seq_len,
    // KV_MAX_SEQ_CAP)). Larger values let long agent sessions (e.g. opencode)
    // keep more history; the CUDA free-memory check still shrinks if needed.
    void set_kv_cache_max_seq_len(int n) { kv_cache_max_seq_len_ = n; }

    // LM head row window: project only output_weight rows [start, start+rows)
    // and return a logits row of `rows` entries relative to `start`. 0 rows =
    // the full vocab (default). Callers whose sampler can only ever reach a
    // contiguous vocab slice (e.g. a TTS audio-token range) use this to skip
    // both the weight traffic and the logits D2H for everything outside it.
    void set_lm_head_window(int start, int rows) {
        lm_head_start_ = start > 0 ? start : 0;
        lm_head_rows_ = rows > 0 ? rows : 0;
    }
    int lm_head_start() const { return lm_head_start_; }
    int lm_head_rows() const { return lm_head_rows_; }

    // M3: the shared RequestScheduler tells the batch-decode CUDA Graph runner
    // its concurrency ceiling (max_num_seqs). The runner then allocates all
    // stable row buffers once, instead of destroying and re-capturing every
    // cached graph exec whenever bs grows. 0 = legacy grow-on-demand.
    void set_batch_graph_rows_reserve(int n) { batch_graph_rows_reserve_ = n > 0 ? n : 0; }

    // ---- Expert-level placement (MoE partial-activation, Phase P0+) ----
    // P0 brings the per-expert physical-location mapping into view and exposes
    // a sync hook; it does NOT change weight movement or computation. Later
    // phases (ExpertPageCache) use expert_device() to page experts in/out.
    //
    // Assign which experts of a MoE layer live on the GPU. Default (never
    // called) = every expert inherits the layer's device (current behavior).
    void set_expert_placement(int layer, const std::vector<int>& gpu_experts, int n_expert);
    // Same, but with an explicit fallback device for experts not listed in
    // `gpu_experts`. Used by --cpu-moe to pin whole layers' experts to CPU.
    void set_expert_placement(int layer, const std::vector<int>& gpu_experts, int n_expert,
                              DeviceTarget fallback);
    // Where a specific (layer, expert) currently resides. Falls back to the
    // layer device when no explicit placement was configured.
    DeviceTarget expert_device(int layer, int expert) const;
    bool has_expert_placement() const { return !expert_devices_.empty(); }

    // MoE expert-activation hook. Called by MoE operators right after the
    // router picks the top-k experts for a token, before any expert GEMV runs.
    // P1: records the routed experts in ExpertPageCache (and, when paging is
    // enabled, moves each per-expert weight view onto its target device).
    virtual void sync_experts_resident(int layer, const std::vector<int>& active_experts) const;

    // Enable per-expert movement (ExpertPageCache::record_active paging_enabled).
    // Off by default: P1 only collects router statistics, behavior unchanged.
    void set_expert_paging(bool on);
    bool expert_paging_enabled() const { return expert_paging_enabled_; }
    // Print the accumulated router-distribution report (--expert-stats).
    std::string expert_stats_report() const;

    // ---- P2: per-expert residency control ------------------------------------
    // VRAM budget for resident (non-CPU) experts. 0 = unbounded.
    void set_expert_budget_bytes(int64_t b);
    int64_t expert_budget_bytes() const { return expert_page_cache_.budget_bytes(); }
    int64_t expert_resident_bytes() const { return expert_page_cache_.resident_bytes(); }

    // Generic GPU expert slot bank (opt-in via --expert-slot-bank).
    void set_expert_slot_bank(bool on, int64_t budget_bytes);
    bool expert_slot_bank_enabled() const { return expert_slot_bank_.enabled(); }
    TensorPtr expert_slot_weight(int layer, int expert, ExpertSlot slot) const {
        return expert_slot_bank_.weight(layer, expert, slot);
    }

    // Preferred expert lookup for MoE compute paths: slot bank -> page cache ->
    // caller-provided fallback view. `want` decides which residency is usable.
    TensorPtr expert_weight_for_compute(int layer, int expert, ExpertSlot slot,
                                        const TensorPtr& fallback, DeviceTarget want) const;
    DeviceTarget layer_target(int layer_idx) const { return layer_device_target(layer_idx); }

    // Per-expert weight lookup for compute paths. Returns nullptr when paging is
    // off or the expert has not been materialised yet, so callers fall back to
    // slicing the monolithic 3D tensor (keeps the non-paging path unchanged).
    TensorPtr expert_weight(int layer, int expert, ExpertSlot slot) const {
        return expert_page_cache_.expert_weight(layer, expert, slot);
    }
    bool expert_materialized(int layer, int expert) const {
        return expert_page_cache_.is_materialized(layer, expert);
    }
    KVCacheDType kv_cache_dtype() const { return kv_cache_dtype_; }

    KVCache* kv_cache() override { return &kv_cache_; }
    const KVCache* kv_cache() const override { return &kv_cache_; }

    TensorPtr take_last_hidden() override {
        auto h = last_hidden_;
        last_hidden_ = nullptr;
        return h;
    }

    // DFlash/DSPark: retain every layer's hidden state from the last forward so
    // the draft engine can pull concatenated multi-layer target features.
    bool captures_layer_hiddens() const override { return capture_layer_hiddens_; }
    // Opt-in: a draft provider flips this on so forward_layers stashes per-layer
    // hiddens. Off by default so normal generation has zero overhead / uses graphs.
    void set_capture_layer_hiddens(bool on) { capture_layer_hiddens_ = on; }
    TensorPtr take_layer_hiddens(const std::vector<int>& layers) override;
    KVCache& kv_cache_ref() { return kv_cache_; }
    const KVCache& kv_cache_ref() const { return kv_cache_; }

    KVMemory* kv_memory() override { return kv_memory_.get(); }
    const KVMemory* kv_memory() const override { return kv_memory_.get(); }

    // InferenceContext 通过此入口在首次 forward 之前完成 KV cache 分配,
    // 使 CLI/bindings 可以在推理前读取 cache 统计信息。
    void init_memory() override { init_kv_cache(model_.config()); }

    // Post-warmup: grow the paged KV pool to the post-warmup device budget
    // (no-op for contiguous mode).
    bool resize_paged_kv_pool() override;

    // Access to unified model weights
    const ModelWeights& weights() const { return weights_; }
    ModelWeights& weights() { return weights_; }

    // Graph-based execution mode
    void set_use_graph(bool use_graph) { use_graph_ = use_graph; }
    bool use_graph() const { return use_graph_; }

    // CUDA Graph for decode (Phase 10). Default off.
    // Requires graph mode (use_graph_=true) and CUDA device.
    void set_cuda_graph_enabled(bool v) { graph_runtime_.set_cuda_graph_enabled(v); }
    bool cuda_graph_enabled() const { return graph_runtime_.cuda_graph_enabled(); }

    // 本 engine 的执行计划。在构造时生成一次, 执行期只读。
    const ExecutionPlan& plan() const { return plan_; }

    // Graph builder hook: run one layer exactly as the imperative path does.
    // Virtual so a whole-layer closure (e.g. Gemma4GraphBuilder) dispatches to the
    // concrete engine's forward_layer. The closure captures the engine pointer via
    // GraphBuildContext::engine and calls this with a per-step LayerExecutionContext
    // built from GraphRuntimeState (start_pos / seq_id). Public so graph builders
    // (separate translation units) can invoke it.
    virtual TensorPtr graph_forward_layer(const TensorPtr& hidden,
                                          const LayerExecutionContext& lctx) {
        return forward_layer(hidden, lctx);
    }

    // Hybrid recurrent state shared with the graph builder (shortconv window for
    // LFM2/LFM3). Returning the SAME tensor as the imperative path is what keeps
    // prefill and decode consistent: an imperative prefill advances the window,
    // the cached decode graph must continue from it. The builder may only bake
    // the returned pointer because the tensor is owned by the engine and kept
    // stable for a given (seq_id, layer, shape, device). `reset` (new sequence /
    // re-prefill) zeroes the window before use. nullptr = architecture has no
    // such state (builder falls back to its own buffer).
    virtual TensorPtr graph_recurrent_state(int /*seq_id*/, int /*layer_idx*/, DeviceType /*dev*/,
                                            int /*state_rows*/, int /*hidden_dim*/,
                                            bool /*reset*/) {
        return nullptr;
    }

protected:
    // 单层前向。所有运行时状态由 LayerExecutionContext 携带, 不再使用位置参数。
    virtual TensorPtr forward_layer(const TensorPtr& hidden, const LayerExecutionContext& lctx) = 0;
    virtual bool init_weights() = 0;

    // When true, forward_layers skips whole-layer chunked prefill (chunk_len =
    // seq_len) and the engine itself handles SWA ring KV writes/attention in
    // window-sized chunks inside forward_layer. This lets FFN and non-ring
    // layers run once at M = seq_len instead of being repeated per chunk.
    virtual bool handles_ring_prefill_chunks() const { return false; }

    virtual void init_kv_cache(const ModelConfig& cfg);

    // KV cache 是否已分配。状态存放在 context 持有的 InferenceMemory 上,
    // engine 不再自己维护一份, 避免两个所有者各自 init。
    bool kv_cache_initialized() const { return memory_.initialized(); }
    void set_kv_cache_initialized(bool v) { memory_.set_initialized(v); }

    // 按层构造 LayerExecutionContext。集中处理权重查找和 per-layer device 分配,
    // 避免每个 engine 各自实现一套。
    LayerExecutionContext make_layer_context(int layer_idx, const ForwardRequest& req,
                                             DeviceTarget dev) const;

    // Request-based layer driving. The ForwardRequest carries n_tokens, start_pos
    // and seq_id, so no layer can silently drop or reorder them.
    TensorPtr forward_layers(const TensorPtr& hidden, const ForwardRequest& req);

    DeviceType layer_device(int layer_idx) const;
    DeviceTarget layer_device_target(int layer_idx) const;
    const std::vector<DeviceTarget>& layer_devices() const { return layer_devices_; }
    TensorPtr transfer_hidden(const TensorPtr& hidden, DeviceTarget target) const;

    // Estimate the peak grow-only dequant scratch: largest CUDA quantized
    // weight's FP16 form = max(N*K)*2 bytes. Also accumulates the total FP16
    // dequant of all CUDA quantized weights and pushes both to the allocator
    // (cuda::set_dequant_*_bytes), feeding the VRAM-aware quantized-weight policy
    // (resolve_quant_policy_vram_aware). Returns the scratch peak.
    size_t estimate_dequant_scratch_peak_bytes();

    void apply_rope_standard(const float* q_data, const float* k_data, float* q_out, float* k_out,
                             int seq_len, int num_heads, int num_kv_heads, int head_dim,
                             int64_t start_pos, float theta);

    TensorPtr expand_kv_heads(const TensorPtr& kv, int seq_len, int num_heads, int num_kv_heads,
                              int head_dim, DeviceType dev);

    Model& model_;
    InferenceContext& ctx_;
    ExecutionPlan plan_;
    // Memory 由 InferenceContext 持有, engine 只引用。
    InferenceMemory& memory_;
    KVCache& kv_cache_;
    TensorPtr last_hidden_;  // post-final-norm hidden from last forward_request
    std::vector<TensorPtr>
        layer_hiddens_;  // per-layer hidden [seq,H] from the last forward (when capturing)
    bool capture_layer_hiddens_ = false;  // opt-in flag flipped on by a draft provider
    std::unique_ptr<KVMemory> kv_memory_;
    ModelWeights weights_;
    KVCacheDType kv_cache_dtype_ = KVCacheDType::Q8_0;
    // Authoritative K/V pair; kv_cache_dtype_ mirrors type_k for legacy readers.
    KVCacheTypeConfig kv_cache_type_config_{KVCacheDType::Q8_0, KVCacheDType::Q8_0};
    bool rope_k_quant_ = false;
    int kv_cache_max_seq_len_ = 0;  // 0 = auto cap
    int lm_head_start_ = 0;         // LM head row window start
    int lm_head_rows_ = 0;          // 0 = project the whole vocab
    int gpu_layers_ = -1;
    std::vector<DeviceTarget> layer_devices_;  // per-layer (device_type, device_id) assignment
    // Per-(layer, expert) device assignment for MoE partial activation.
    // Empty until set_expert_placement() is called for at least one layer.
    std::vector<std::vector<DeviceTarget>> expert_devices_;

    // Build the (src3d, slots, expert_dim) triple describing a layer's expert
    // weights, used for lazy materialisation. Returns false if not a MoE layer.
    bool expert_source(int layer, std::vector<TensorPtr>& src3d, std::vector<ExpertSlot>& slots,
                       int& expert_dim) const;

    // Move a layer's monolithic 3D expert tensors to `dev`. Used when a whole
    // layer's experts are pinned to CPU so the GPU copy is released.
    void move_expert_3d_to_device(int layer, DeviceType dev, bool include_dense = true);

    // Phase P1: per-expert residency + router stats for partial activation.
    mutable ExpertPageCache expert_page_cache_;
    mutable ExpertSlotBank expert_slot_bank_;
    bool expert_paging_enabled_ = false;
    mutable int64_t expert_step_ = 0;  // generation step counter for LRU
    bool use_graph_ = false;
    // graph 的构建/缓存/执行全部由 GraphRuntime 负责, builder 来自 ExecutionPlan。
    GraphRuntime graph_runtime_;

    // ---- 批式 decode(paged KV)公共路径 —— 五引擎共享 ------------------------
    // (从 generic/phimoe/mellum/flint/gemma4 各自内嵌的实现上收; 差异点经
    //  下方 batch_graph_* 虚函数注入, 不变量在基类与 CommonBatchGraphHooks。)
    //
    // forward_batch: gate 命中 → forward_batch_decode(图优先, 失败落 flat);
    // 否则 → forward_batch_fallback(默认 = 原 micro-batch 逐序列实现)。
    virtual bool batched_decode_gate(const InferenceBatch& batch);
    virtual TensorPtr forward_batch_fallback(const InferenceBatch& batch);
    // 公共 decode 入口: 线程/设备/init_kv_cache/dtype gate + entry_ready +
    // try_batch_graph + flat。
    virtual TensorPtr forward_batch_decode(const InferenceBatch& batch);
    // 无图 flat 批式路径: flat ids → batch_graph_embed → layer 循环 → head。
    TensorPtr forward_batch_decode_flat(const InferenceBatch& batch);
    // hooks/runner 惰性创建(FORGE_BATCH_GRAPH=flat 跳过) + run; nullptr → 回退。
    TensorPtr try_batch_graph(const InferenceBatch& batch);

    // ---- 引擎差异点(默认实现 = llama 系 plain 行为; 各引擎按需 override) ----
    // 架构门控: 模型是否支持批式 decode(环境/设备/KV 检查由公共骨架负责)。
    virtual bool batch_decode_supported(const ModelConfig& cfg) const;
    // 捕获安全附加 gate(引擎特有: MoE fused 内核/rope 旋转/sinks 齐备等)。
    virtual bool batch_graph_extra_gates(const InferenceBatch& batch) const;
    // decode 入口预备(flint: sinks 表构建 + sinks dtype 白名单)。false → 回退。
    virtual bool batch_decode_entry_ready();
    // 行嵌入(图外 staging 与 flat 路径共用; gemma4: per-layer embedding + ple)。
    virtual TensorPtr batch_graph_embed(const TensorPtr& ids_on_dev, int rows);
    // layer 输出 → logits: 设备对齐 + 输出 norm + lm_head(+ bias/后处理)。
    // set_last_hidden=true(flat 路径)时回填 last_hidden_; 与解耦前各引擎的
    // flat/region 行为一致(generic/gemma4 两路都回填, 在各自 override 内)。
    virtual TensorPtr batch_graph_head(TensorPtr h, const ModelConfig& cfg, bool set_last_hidden);
    // 共享 KV 布局: 本层是否有自有 KV(写账/写页表过滤; gemma4 部分 KV 布局)。
    virtual bool batch_graph_layer_has_kv(int layer) const;
    // 本层 attention 实际读取 KV 的层(共享-KV 层读别的层; 默认 = 自身)。
    virtual int batch_graph_kv_read_layer(int layer) const;

#ifdef USE_CUDA
    // 批式图状态: 共享钩子 + runner(档位/稳定缓冲/捕获协议/重放)。
    std::unique_ptr<BatchGraphHooks> batch_graph_hooks_;  // CommonBatchGraphHooks
    std::unique_ptr<BatchGraphRunner> batch_graph_runner_;
    int batch_graph_rows_reserve_ = 0;  // M3: set by RequestScheduler
#else
    int batch_graph_rows_reserve_ = 0;  // keep the accessor usable without CUDA
#endif
    friend class CommonBatchGraphHooks;
};

}  // namespace forge
