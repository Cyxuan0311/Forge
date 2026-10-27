#include "forge/inference/graph/graph_runtime.h"

#include <chrono>

#include "forge/backend_scheduler.h"
#include "forge/logger.h"

#ifdef USE_CUDA
#    include <cuda_runtime.h>
#endif

namespace forge {

#ifdef USE_CUDA
GraphRuntime::~GraphRuntime() {
    // 6-A-6.4: capture stream dies with GraphRuntime, never between
    // capture and replay.
    if (capture_stream_) {
        cudaStreamDestroy(capture_stream_);
        capture_stream_ = nullptr;
    }
    if (host_dyn_) {
        cudaFreeHost(host_dyn_);
        host_dyn_ = nullptr;
    }
    if (dev_dyn_) {
        cudaFree(dev_dyn_);
        dev_dyn_ = nullptr;
    }
}

// Lazily create (once) the owned capture stream.
cudaStream_t GraphRuntime::capture_stream() {
    if (!capture_stream_) {
        cudaError_t err = cudaStreamCreate(&capture_stream_);
        if (err != cudaSuccess) {
            LOG_ERROR("GraphRuntime: cudaStreamCreate failed: " +
                      std::string(cudaGetErrorString(err)));
            capture_stream_ = nullptr;
        }
    }
    return capture_stream_;
}

// Lazy creation of the dynamic-param staging: pinned host buffer + device
// mirror. Decode graphs bake dev_dyn_ into ROPE/ATTN/CPY_K kernel params so
// the captured memcpy node refreshes per-step positions on every replay.
// Allocation failure is non-fatal: dev_dyn_ stays null, nodes fall back to
// host-side param patching (current behavior) and capture simply never
// happens.
bool GraphRuntime::ensure_dyn_params() {
    // FORGE_NO_DYN_PARAMS=1: keep the host-side param path (dev_dyn_ stays
    // null). Diagnostic A/B for the device-scalar rope pos / KV row / kv_len
    // path; also the escape hatch when that path misbehaves.
    static const bool no_dyn = (std::getenv("FORGE_NO_DYN_PARAMS") != nullptr);
    if (no_dyn)
        return false;
    if (dev_dyn_)
        return true;
    if (!host_dyn_) {
        cudaError_t err = cudaHostAlloc(&host_dyn_, 2 * sizeof(int64_t), cudaHostAllocDefault);
        if (err != cudaSuccess) {
            LOG_WARN("GraphRuntime: cudaHostAlloc for dyn params failed: " +
                     std::string(cudaGetErrorString(err)));
            return false;
        }
    }
    cudaError_t err = cudaMalloc(&dev_dyn_, 2 * sizeof(int64_t));
    if (err != cudaSuccess) {
        LOG_WARN("GraphRuntime: cudaMalloc for dyn params failed: " +
                 std::string(cudaGetErrorString(err)));
        cudaFreeHost(host_dyn_);
        host_dyn_ = nullptr;
        return false;
    }
    return true;
}

// Decode graphs need a STABLE input buffer: `hidden` lands at a new address
// every step, but a replaying graph reads a baked pointer. We copy hidden into
// decode_input_buf_ before execution. Re-creating the buffer (shape/dtype
// change — should never happen in steady state) invalidates any captured graph
// that references the old address.
bool GraphRuntime::ensure_decode_input_buf(const TensorPtr& hidden, bool& graph_invalidated) {
    const bool ok_shape = decode_input_buf_ && decode_input_buf_->dtype() == hidden->dtype() &&
                          decode_input_buf_->shape() == hidden->shape();
    if (ok_shape)
        return true;
    decode_input_buf_ = std::make_shared<Tensor>(hidden->dtype(), hidden->shape(), DeviceType::CUDA);
    graph_invalidated = true;
    return decode_input_buf_ != nullptr;
}
#else
GraphRuntime::~GraphRuntime() = default;
#endif

void GraphRuntime::inject_runtime(ComputeGraph& graph, std::vector<StartPosSlot>& slots,
                                  const ForwardRequest& req) {
    runtime_state_->start_pos = req.start_pos;
    runtime_state_->seq_id = req.seq_id;
    for (const auto& slot : slots) {
        const int64_t value = (slot.kind == GraphParamSlotKind::KvLen)
                                  ? req.end_pos()      // start_pos + n_tokens
                                  : req.start_pos;
        graph.patch_node_param_i64(slot.node_idx, slot.int32_offset, value);
    }
#ifdef USE_CUDA
    // Stage the per-step dynamic values for the device-side param path. The
    // captured memcpy node re-reads this pinned buffer on every replay; the
    // explicit H2D for non-captured execution happens right before execute().
    if (host_dyn_) {
        host_dyn_i64()[0] = req.start_pos;
        host_dyn_i64()[1] = req.end_pos();
    }
#endif
}

void GraphRuntime::build(const TensorPtr& hidden, const ModelConfig& cfg, ModelWeights& weights,
                         KVCache& kv_cache, const std::vector<DeviceTarget>& layer_devices,
                         DeviceType default_device, int seq_len) {
    graph_ = std::make_unique<ComputeGraph>();
    start_pos_slots_.clear();
    kv_write_layers_.clear();

    int cur_idx = graph_->add_input(hidden);

    for (int layer = 0; layer < cfg.num_layers; ++layer) {
        DeviceType dev = (layer < static_cast<int>(layer_devices.size())) ? layer_devices[layer].type
                                                                         : default_device;
        // 第一层 hidden_idx=0 是 graph input; 后续层 cur_idx 是节点索引,
        // 必须用负数引用(ref)以免被 execute() 误当作 graph input。
        int hidden_ref = (layer == 0) ? cur_idx : -(cur_idx + 1);
        GraphBuildContext bctx{*graph_,     cfg,   weights.layers[layer], kv_cache,
                               runtime_state_, &start_pos_slots_,
                               /*dev_dyn_params=*/{}, /*kv_write_layers=*/{},
                               hidden_ref, layer,
                               seq_len,     dev,   recurrent_memory_};
        bctx.dev_dyn_params = dev_dyn_;  // null → host-param fallback, no capture
        bctx.kv_write_layers = &kv_write_layers_;
        bctx.kv_memory = kv_memory_;
        cur_idx = builder_->build_layer(bctx);
    }

    // 输出段跟随最后一层设备: hidden 已驻留该设备, 落到别处会引入跨设备拷贝,
    // 且 CPU output_norm 会直接解引用 GPU 权重指针 (segmentation fault)。
    DeviceType out_dev = (!layer_devices.empty())
                             ? layer_devices.back().type
                             : default_device;
    int output_idx = builder_->build_output(*graph_, cur_idx, weights, cfg, out_dev);
    (void)output_idx;

    BackendScheduler scheduler;
    SchedulingPlan sched = scheduler.schedule(*graph_);
    if (sched.valid) {
        graph_->apply_schedule(sched);
    }

    // Phase 3: insert cross-device copy nodes after device assignment.
    // This converts implicit auto_transfer() calls into explicit graph COPY nodes,
    // enabling proper lifetime tracking and per-backend buffer planning.
    int copies_inserted = graph_->insert_copy_nodes();
    if (copies_inserted > 0) {
        LOG_INFO("GraphRuntime: " + std::to_string(copies_inserted) +
                 " cross-device copies inserted");
    }
}

void GraphRuntime::set_cuda_graph_enabled(bool v) {
#ifdef USE_CUDA
    if (v && !cuda_graph_runner_) {
        cuda_graph_runner_ = std::make_unique<CudaGraphRunner>();
    }
    if (cuda_graph_runner_) {
        cuda_graph_runner_->set_enabled(v);
    }
#else
    (void)v;
#endif
}

bool GraphRuntime::cuda_graph_enabled() const {
#ifdef USE_CUDA
    return cuda_graph_runner_ && cuda_graph_runner_->enabled();
#else
    return false;
#endif
}

TensorPtr GraphRuntime::run(const TensorPtr& hidden, const ForwardRequest& req, const GraphKey& key,
                            const ModelConfig& cfg, ModelWeights& weights, KVCache& kv_cache,
                            const std::vector<DeviceTarget>& layer_devices,
                            DeviceType default_device) {
    if (!builder_) return nullptr;

    auto t0 = std::chrono::steady_clock::now();

    // decode (non-prefill, seq_len==1) 使用独立图槽, 与 prefill 图共存; 跨
    // reset_kv_cache 复用, 避免每轮首 token 重建 decode 图(1757ms 级别的一次性开销)。
    const bool is_decode = !key.is_prefill;
    std::unique_ptr<ComputeGraph>& active_graph = is_decode ? decode_graph_ : graph_;
    GraphKey& active_cached_key = is_decode ? decode_cached_key_ : cached_key_;
    std::vector<StartPosSlot>& active_slots = is_decode ? decode_start_pos_slots_ : start_pos_slots_;

    const bool reuse = active_graph && key == active_cached_key;
    if (reuse) {
        active_graph->set_input(0, hidden);
    } else {
#ifdef USE_CUDA
        // Decode 图可能引用设备侧动态参数缓冲, 必须在构建前就绪（指针烘焙进
        // op_params）。失败时保持 null → 节点回退 host 参数路径。
        if (is_decode && cuda_graph_enabled()) {
            ensure_dyn_params();
        }
#endif
        build(hidden, cfg, weights, kv_cache, layer_devices, default_device, req.n_tokens);
        // build() 写入 graph_ / start_pos_slots_, 搬运到当前槽位。
        active_graph = std::move(graph_);
        active_cached_key = key;
        // prefill 时 active_slots 就是 start_pos_slots_ 本身; 自移动赋值会把
        // builder 刚登记的槽位清空(向量进入 unspecified 状态), 于是 prefill
        // 永远用构建时烘焙的 0 值。只在 decode 分支搬运。
        if (is_decode) {
            active_slots = std::move(start_pos_slots_);
            decode_kv_write_layers_ = std::move(kv_write_layers_);
            // 新图可能触碰新的 scratch 尺寸, 重置 warmup 标志。
            decode_warmed_ = false;
        } else {
            kv_write_layers_.clear();
        }
#ifdef USE_CUDA
        if (cuda_graph_runner_) cuda_graph_runner_->invalidate();
#endif
    }

    inject_runtime(*active_graph, active_slots, req);

    // Phase 10: Try CUDA Graph replay/capture first.
    // CUDA Graph is only used for decode (non-prefill) on compatible graphs.
    bool used_cuda_graph = false;
    bool executed = false;

#ifdef USE_CUDA
    const bool try_cuda_graph =
        is_decode && cuda_graph_runner_ && cuda_graph_runner_->enabled();
    if (try_cuda_graph) {
        // 6-A-6.4: capture/replay on the owned capture stream; the execute_fn
        // forwards the same stream so every kernel + D2D copy is capturable.
        // Falls back to stream 0 if stream creation failed.
        cudaStream_t cs = capture_stream();
        if (cs) {
            // Decode graphs read a STABLE input buffer: hidden lands at a new
            // address every step, but a replaying graph reads a baked pointer.
            bool graph_invalidated = false;
            if (ensure_decode_input_buf(hidden, graph_invalidated)) {
                if (graph_invalidated && cuda_graph_runner_)
                    cuda_graph_runner_->invalidate();
                cudaMemcpyAsync(decode_input_buf_->data(), hidden->data(), hidden->nbytes(),
                                hidden->device() == DeviceType::CUDA ? cudaMemcpyDeviceToDevice
                                                                     : cudaMemcpyHostToDevice,
                                cs);
                active_graph->set_input(0, decode_input_buf_);

                // dev_dyn upload is part of the lambda: during capture it is
                // recorded as the graph's leading memcpy node (replay re-reads
                // the pinned staging); on the plain-execute fallback it is a
                // regular ordered H2D.
                auto execute_fn = [this, cs, g = active_graph.get()]() {
                    if (dev_dyn_) {
                        cudaMemcpyAsync(dev_dyn_, host_dyn_, 2 * sizeof(int64_t),
                                        cudaMemcpyHostToDevice, cs);
                    }
                    g->execute(cs);
                };

                // Warmup-before-capture: (重)建图后的首个 decode 步先真执行,
                // 让惰性设备资源（gemv Q8_1 scratch pool、cuBLAS workspace、
                // dequant scratch）在捕获尝试前就绪 —— 捕获内的首次 cudaMalloc
                // 会使整个 capture 失效（llama.cpp/vLLM 的标准做法）。
                const bool warmup = !decode_warmed_;
                used_cuda_graph =
                    !warmup && cuda_graph_runner_->try_replay_or_capture(*active_graph,
                                                                         execute_fn, cs);
                if (!used_cuda_graph) {
                    // Warmup run, or capture not possible (incompatible graph /
                    // first-attempt failure): run for real on the capture stream.
                    execute_fn();
                }
                decode_warmed_ = true;
                executed = true;
            }
        }
    }
#endif

    TensorPtr result;
    if (!executed) {
        // Normal execution path (fallback or CUDA Graph disabled)
#ifdef USE_CUDA
        // Per-step dynamic values reach the kernels via dev_dyn_ when the graph
        // was built with it; upload before the stream-0 kernels read it.
        if (dev_dyn_) {
            cudaMemcpyAsync(dev_dyn_, host_dyn_, 2 * sizeof(int64_t), cudaMemcpyHostToDevice, 0);
        }
#endif
        result = active_graph->execute();
    } else {
        result = active_graph->last_output();
    }

#ifdef USE_CUDA
    // Typed CPY_K kernels write KV rows directly into the stores and do NOT do
    // the metadata bookkeeping KVCache::update() would have done — record it
    // now that this step's kernels are (async-)in flight. Host-side counters
    // only, so no ordering constraint with the stream. Only fully-typed graphs
    // ever capture; mixed graphs keep closure layers doing their own update().
    if (is_decode && !decode_kv_write_layers_.empty()) {
        for (int layer : decode_kv_write_layers_) {
            kv_cache.note_graph_write(layer, req.seq_id, req.start_pos, /*seq_len=*/1);
        }
    }
#endif

    auto t1 = std::chrono::steady_clock::now();
    double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::string mode = reuse ? "reused" : "built";
    if (used_cuda_graph) mode = "cuda_graph";
    // NOTE: must use active_graph, NOT graph_. On a decode build the freshly
    // created graph_ is std::move'd into decode_graph_, leaving graph_ null
    // (prefill is a self-move, which is why it survived). Reading graph_ here
    // dereferences a null unique_ptr -> SIGSEGV. The argument is only evaluated
    // when LOG_INFO is enabled, so the crash only showed up at
    // FORGE_LOG_LEVEL=info (and never in the default WARN build).
    LOG_INFO(std::string("Forward (graph, ") + mode +
             ") total: " + std::to_string((int)total_ms) + "ms (" + key.to_string() +
             ", start_pos=" + std::to_string(req.start_pos) +
             ", nodes=" + std::to_string(active_graph->num_nodes()) + ")");

    return result;
}

}  // namespace forge
