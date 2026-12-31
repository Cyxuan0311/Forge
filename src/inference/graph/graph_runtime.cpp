#include "forge/inference/graph/graph_runtime.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "forge/backend_scheduler.h"
#include "forge/cuda_graph_runner.h"
#include "forge/engines/transformer_engine.h"
#include "forge/inference/layers/qwen35_recurrent_memory.h"
#include "forge/logger.h"
#include "forge/op_enum.h"

#ifdef USE_CUDA
#    include <cuda_runtime.h>
#endif

namespace forge {

// dev_dyn_ 动态参数槽数量: [0]=start_pos [1]=kv_len [2]=ring kv_len（窗口夹紧）。
static constexpr int kNumDynParams = 3;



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
    if (ple_host_staging_) {
        cudaFreeHost(ple_host_staging_->data());
        ple_host_staging_ = nullptr;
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
        cudaError_t err =
            cudaHostAlloc(&host_dyn_, kNumDynParams * sizeof(int64_t), cudaHostAllocDefault);
        if (err != cudaSuccess) {
            LOG_WARN("GraphRuntime: cudaHostAlloc for dyn params failed: " +
                     std::string(cudaGetErrorString(err)));
            return false;
        }
    }
    cudaError_t err = cudaMalloc(&dev_dyn_, kNumDynParams * sizeof(int64_t));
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
    decode_input_buf_ =
        std::make_shared<Tensor>(hidden->dtype(), hidden->shape(), DeviceType::CUDA);
    graph_invalidated = true;
    return decode_input_buf_ != nullptr;
}

// 每步把 per-layer embedding 的 host 缓存拷入恒定 pinned staging。捕获的 H2D
// 节点引用恒定的 staging 指针, 重放读到刷新后的内容; 直接拷自每步重建的
// pageable host 指针会在捕获中烤死（重放读悬垂内存 → 发散）。staging 只增不减
// （指针跨请求恒定, 已捕获图的 H2D 节点不会指向被释放的内存）; 上传字节数取
// 本步实际大小, 不用 staging 容量, 否则会写穿较小的 decode 设备缓冲。
void GraphRuntime::refresh_ple_staging() {
    if (!ple_dev_buf_ || !ple_host_cache_)
        return;
    const size_t nbytes = ple_host_cache_->nbytes();
    if (!ple_host_staging_ || ple_host_staging_->nbytes() < nbytes) {
        if (ple_host_staging_) {
            cudaFreeHost(ple_host_staging_->data());
            ple_host_staging_ = nullptr;
        }
        void* p = nullptr;
        cudaError_t err = cudaHostAlloc(&p, nbytes, cudaHostAllocDefault);
        if (err != cudaSuccess) {
            LOG_WARN("GraphRuntime: cudaHostAlloc for ple staging failed: " +
                     std::string(cudaGetErrorString(err)));
            ple_staging_bytes_ = 0;
            return;
        }
        ple_host_staging_ = std::make_shared<Tensor>(Tensor::from_buffer(
            p, DataType::FP32, std::vector<int64_t>{static_cast<int64_t>(nbytes / sizeof(float))},
            DeviceType::CPU,
            /*own=*/false));
    }
    std::memcpy(ple_host_staging_->data(), ple_host_cache_->data(), nbytes);
    ple_staging_bytes_ = nbytes;
}
#else
GraphRuntime::~GraphRuntime() = default;
#endif

void GraphRuntime::set_ple(const TensorPtr& host_cache, const TensorPtr& dev_buf) {
    // The builder bakes the per-layer device buffer pointer into GELU_MUL_PER_LAYER
    // params. That pointer is stable within one request, but reallocates when the
    // cache row count changes (prefill N rows -> decode 1 row). A graph built with
    // the old pointer would replay against the stale buffer, so rebuild whenever
    // the pointer changes.
    const bool ptr_changed = ple_dev_buf_ && dev_buf && ple_dev_buf_->data() != dev_buf->data();
    ple_host_cache_ = host_cache;
    ple_dev_buf_ = dev_buf;
    if (ptr_changed)
        invalidate();
}

GraphReuseParams GraphRuntime::capture_reuse_params(const TensorPtr& hidden,
                                                    const ForwardRequest& req, const GraphKey& key,
                                                    const KVCache& kv_cache) const {
    GraphReuseParams p;
    p.key = key;
    if (hidden) {
        p.input_shape = hidden->shape();
        p.input_dtype = hidden->dtype();
        p.input_device = hidden->device();
    }
    p.kv_cache = &kv_cache;
    p.kv_window = static_cast<int64_t>(kv_cache.window_size());
    if (TensorPtr k0 = kv_cache.get_key(0))
        p.kv_store_base = k0->data();
    p.dev_dyn = dev_dyn_;
    p.ple_dev_buf = ple_dev_buf_ ? ple_dev_buf_->data() : nullptr;
    p.ssm_baked_seq = ssm_baked_seq_;
    p.return_all_logits = req.return_all_logits;
    p.batch = req.batch;
    p.batch_graph = req.batch_graph;
    return p;
}

void GraphRuntime::inject_runtime(ComputeGraph& graph, std::vector<StartPosSlot>& slots,
                                  const ForwardRequest& req) {
    runtime_state_->start_pos = req.start_pos;
    runtime_state_->seq_id = req.seq_id;
    for (const auto& slot : slots) {
        int64_t value;
        if (slot.kind == GraphParamSlotKind::KvLen) {
            value = req.end_pos();  // start_pos + n_tokens
            if (slot.window > 0 && value > slot.window)
                value = slot.window;  // SWA ring: 可见长度不超过窗口
        } else {
            value = req.start_pos;
        }
        graph.patch_node_param_i64(slot.node_idx, slot.int32_offset, value);
    }
#ifdef USE_CUDA
    // Stage the per-step dynamic values for the device-side param path. The
    // captured memcpy node re-reads this pinned buffer on every replay; the
    // explicit H2D for non-captured execution happens right before execute().
    if (host_dyn_) {
        host_dyn_i64()[0] = req.start_pos;
        host_dyn_i64()[1] = req.end_pos();
        // [2] = SWA ring 层的可见长度: end_pos 超过窗口时必须夹紧, 否则注意力
        // 会读越出 ring 窗口的未定义行。非 ring 模型 window<=0 → 与 [1] 相同。
        const int64_t end_pos = req.end_pos();
        host_dyn_i64()[2] =
            (dyn_ring_window_ > 0 && end_pos > dyn_ring_window_) ? dyn_ring_window_ : end_pos;
    }
#endif
}

void GraphRuntime::build(const TensorPtr& hidden, const ModelConfig& cfg, ModelWeights& weights,
                         KVCache& kv_cache, const std::vector<DeviceTarget>& layer_devices,
                         DeviceType default_device, int seq_len) {
    graph_ = std::make_unique<ComputeGraph>();
    start_pos_slots_.clear();
    kv_write_layers_.clear();
    ssm_baked_seq_ = -1;  // builder 在烤入状态指针时重写（见 baked_seq_slot）

    int cur_idx = graph_->add_input(hidden);

    // TEMP diagnostic (FORGE_DUMP_GRAPH=1): print the decoded node list once
    // per build so the graph's op sequence can be diffed against the
    // imperative path. Done after the full build below.
    static const bool dump_graph = (std::getenv("FORGE_DUMP_GRAPH") != nullptr);

    for (int layer = 0; layer < cfg.num_layers; ++layer) {
        DeviceType dev = (layer < static_cast<int>(layer_devices.size()))
                             ? layer_devices[layer].type
                             : default_device;
        // 第一层 hidden_idx=0 是 graph input; 后续层 cur_idx 是节点索引,
        // 必须用负数引用(ref)以免被 execute() 误当作 graph input。
        int hidden_ref = (layer == 0) ? cur_idx : -(cur_idx + 1);
        GraphBuildContext bctx{*graph_,
                               cfg,
                               weights.layers[layer],
                               kv_cache,
                               runtime_state_,
                               &start_pos_slots_,
                               /*dev_dyn_params=*/{},
                               /*kv_write_layers=*/{},
                               /*engine=*/engine_,
                               hidden_ref,
                               layer,
                               seq_len,
                               dev,
                               recurrent_memory_};
        bctx.dev_dyn_params = dev_dyn_;  // null → host-param fallback, no capture
        bctx.kv_write_layers = &kv_write_layers_;
        bctx.kv_memory = kv_memory_;
        bctx.baked_seq_slot = &ssm_baked_seq_;
        bctx.lfm3_freq_factors = weights.rope_freqs ? &weights.rope_freqs : nullptr;
        bctx.engine = engine_;
        bctx.ple_device_buffer = ple_dev_buf_;
        cur_idx = builder_->build_layer(bctx);
    }

    // 输出段跟随最后一层设备: hidden 已驻留该设备, 落到别处会引入跨设备拷贝,
    // 且 CPU output_norm 会直接解引用 GPU 权重指针 (segmentation fault)。
    DeviceType out_dev = (!layer_devices.empty()) ? layer_devices.back().type : default_device;
    // LM head row window: the graph's OUTPUT_PROJ node must project the same
    // vocab slice as the imperative path, otherwise capture/replay would emit
    // full-vocab logits while the sampler indexes a window-relative row (a
    // silent out-of-range token). Only the output segment sees the sliced
    // weights; layers above were already built from the original `weights`.
    ModelWeights graph_weights = weights;
    if (engine_ && engine_->lm_head_rows() > 0) {
        const int start_req = engine_->lm_head_start();
        const int rows_req = engine_->lm_head_rows();
        auto slice_head = [start_req, rows_req](const TensorPtr& w) -> TensorPtr {
            if (!w || w->shape().size() < 2)
                return w;
            const int total = static_cast<int>(w->shape()[0]);
            const int start = std::min(start_req, total);
            const int rows = std::min(rows_req, total - start);
            if (rows <= 0 || rows >= total)
                return w;
            return std::make_shared<Tensor>(w->slice(0, start, start + rows));
        };
        graph_weights.output_weight = slice_head(graph_weights.output_weight);
        // Tied heads have no output_weight: builders fall back to the embedding.
        if (!graph_weights.output_weight)
            graph_weights.token_embedding = slice_head(graph_weights.token_embedding);
    }
    int output_idx = builder_->build_output(*graph_, cur_idx, graph_weights, cfg, out_dev);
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

    if (dump_graph) {
        auto shape_to_str = [](const TensorPtr& t) {
            if (!t)
                return std::string("null");
            std::string s = "[";
            for (size_t i = 0; i < t->shape().size(); ++i) {
                if (i)
                    s += ",";
                s += std::to_string(t->shape()[i]);
            }
            s += "]";
            return s;
        };
        for (int i = 0; i < graph_->num_nodes(); ++i) {
            const auto& n = graph_->node(i);
            std::string shapes;
            for (const auto& in : n.resolved_inputs) {
                shapes += shape_to_str(in) + ";";
            }
            shapes += " -> " + shape_to_str(n.output);
            std::fprintf(stderr, "[graph-dump] %4d %-22s %s\n", i, op_type_name(n.op_type).c_str(),
                         shapes.c_str());
        }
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
    if (!builder_)
        return nullptr;

    auto t0 = std::chrono::steady_clock::now();

    // 构建期 bake（SSM conv/ssm 状态指针、start_pos 槽初值）读取
    // runtime_state_。它原本只在 inject_runtime（build 之后）更新 —— 首次
    // 构建会拿到构造初值而不是本请求的值。提前在这里刷新, inject_runtime
    // 再写一遍是幂等的。
    runtime_state_->start_pos = req.start_pos;
    runtime_state_->seq_id = req.seq_id;

    // decode (non-prefill, seq_len==1) 使用独立图槽, 与 prefill 图共存; 跨
    // reset_kv_cache 复用, 避免每轮首 token 重建 decode 图(1757ms 级别的一次性开销)。
    const bool is_decode = !key.is_prefill;
    std::unique_ptr<ComputeGraph>& active_graph = is_decode ? decode_graph_ : graph_;
    GraphKey& active_cached_key = is_decode ? decode_cached_key_ : cached_key_;
    std::vector<StartPosSlot>& active_slots =
        is_decode ? decode_start_pos_slots_ : start_pos_slots_;

    // SSM typed 链把 conv/ssm 状态指针（按 seq_id 惰性分配）烤进 op_params。
    // seq 变化（新会话/分支）使烤死指针失效, 必须丢弃缓存图重建。
    if (ssm_baked_seq_ >= 0 && ssm_baked_seq_ != req.seq_id) {
        graph_.reset();
        decode_graph_.reset();
        cached_key_ = GraphKey{};
        decode_cached_key_ = GraphKey{};
        ssm_baked_seq_ = -1;
#ifdef USE_CUDA
        if (cuda_graph_runner_)
            cuda_graph_runner_->invalidate();
#endif
    }

    GraphReuseState& active_reuse = is_decode ? decode_reuse_ : reuse_;
    const GraphReuseParams cur_params = capture_reuse_params(hidden, req, key, kv_cache);
    const bool reuse = active_reuse.can_reuse(cur_params);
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
        // Persist the build parameters and register per-input checks, matching
        // llama.cpp's llm_graph_context -> res->set_params(params) + add_input().
        active_reuse.reset();
        // Snapshot AFTER build(): ensure_dyn_params() / KV store allocation may
        // establish stable device pointers that were null at the decision point.
        active_reuse.set_params(capture_reuse_params(hidden, req, key, kv_cache));
        active_reuse.set_has_graph(active_graph != nullptr);
        // Per-input checks, mirroring llm_graph_input_i::can_reuse: verify the
        // graph's input tensor descriptor still matches the current hidden and
        // that runtime slots/KV bindings recorded at build time are intact.
        ComputeGraph* built = active_graph.get();
        active_reuse.add_input({"hidden", [built](const GraphReuseParams& p) {
                                   if (!built || built->inputs().empty())
                                       return false;
                                   const TensorPtr& in0 = built->inputs()[0];
                                   return in0 && in0->shape() == p.input_shape &&
                                          in0->dtype() == p.input_dtype &&
                                          in0->device() == p.input_device;
                               }});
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
        if (cuda_graph_runner_)
            cuda_graph_runner_->invalidate();
#endif
    }

    // ring（SWA）窗口每次请求都刷新: inject_runtime 用它夹紧 dev_dyn_[2]。
    if (is_decode && !reuse) {
#ifdef USE_CUDA
        // WP4 plan-B diagnostic (§11 决策点 2): only on (re)build of the
        // decode graph, never per-step. Gated inside by FORGE_ISLAND_PROFILE.
        analyze_decode_graph_islands(*active_graph);
        // WP4 plan-B segmentation: compute islands+gap partition once per build.
        // Opt-in via FORGE_CUDA_GRAPH_ISLANDS; the all-or-nothing path is
        // unchanged when it is unset (decode_segments_ stays empty).
        static const bool islands_enabled = (std::getenv("FORGE_CUDA_GRAPH_ISLANDS") != nullptr);
        decode_segments_ =
            islands_enabled ? compute_capture_segments(*active_graph) : std::vector<GraphSegment>{};
#endif
    }
    dyn_ring_window_ = static_cast<int64_t>(kv_cache.window_size());
    inject_runtime(*active_graph, active_slots, req);

    // 每步把 per-layer embedding host 缓存拷入恒定 pinned staging（host 拷贝,
    // 在捕获/执行前完成）。捕获的 H2D 节点引用恒定的 staging 指针, 重放读到
    // 刷新后的内容; 直接拷自每步重建的 pageable host 指针会在捕获中烤死。
#ifdef USE_CUDA
    refresh_ple_staging();
#endif

    // Phase 10: Try CUDA Graph replay/capture first.
    // CUDA Graph is only used for decode (non-prefill) on compatible graphs.
    bool used_cuda_graph = false;
    bool executed = false;

#ifdef USE_CUDA
    // FORGE_NO_CAPTURE=1: build the graph but never capture/replay — every step
    // runs graph->execute() host dispatch. Diagnostic A/B to separate "the built
    // graph's kernels are slower" from "capture/replay overhead".
    static const bool no_capture = (std::getenv("FORGE_NO_CAPTURE") != nullptr);
    // Graphs with legacy-stream-only stage nodes must stay on stream 0: running
    // them on the capture stream would force an implicit sync at every stage.
    const bool legacy_stream_only = active_graph && active_graph->force_legacy_stream();
    const bool try_cuda_graph = is_decode && !no_capture && !legacy_stream_only &&
                                cuda_graph_runner_ && cuda_graph_runner_->enabled();
    if (try_cuda_graph) {
        // 6-A-6.4: capture/replay on the owned capture stream; the execute_fn
        // forwards the same stream so every kernel + D2D copy is capturable.
        // Falls back to stream 0 if stream creation failed.
        cudaStream_t cs = capture_stream();
        // TEMP diagnostic (FORGE_STEP_GPU_TIME=1): GPU busy time of one decode
        // step on the capture stream. Measurement only — forces a per-step
        // drain, never enable in real runs.
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        static const bool step_gpu_time = (std::getenv("FORGE_STEP_GPU_TIME") != nullptr);
        if (step_gpu_time) {
            cudaEventCreate(&ev0);
            cudaEventCreate(&ev1);
            cudaEventRecord(ev0, cs);
        }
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

                // NOTE: the per-step dev_dyn / PLE uploads deliberately stay
                // OUTSIDE this lambda (see the eager H2D right below). Capturing
                // them bakes the refresh into the graph, so replays stop
                // updating rope position / KV write row / kv_len: e.g. lfm3's
                // decode graph then emits fluent-looking but wrong text
                // ("Paris is on the capital of France? No..."), because every
                // replay still rotates at the capture step's position and
                // overwrites the same KV row. The kernels read the stable
                // dev_dyn_ / ple_dev_buf_ pointers, so an eager H2D on the same
                // stream before cudaGraphLaunch is enough (identical to the
                // plan-B island path).
                auto execute_fn = [g = active_graph.get(), cs]() { g->execute(cs); };

                // Warmup-before-capture: (重)建图后的首个 decode 步先真执行,
                // 让惰性设备资源（gemv Q8_1 scratch pool、cuBLAS workspace、
                // dequant scratch）在捕获尝试前就绪 —— 捕获内的首次 cudaMalloc
                // 会使整个 capture 失效（llama.cpp/vLLM 的标准做法）。
                // 每次执行（warmup、捕获、失败回退、以及后续重放）前都在流上做
                // 一次 eager H2D。重放图引用的是恒定的 dev_dyn_ / ple_dev_buf_
                // 指针, 因此重放读到的是本次刷新后的值; 绝不能把这次拷贝烤进捕获
                // （见上面 execute_fn 的说明）。
                if (dev_dyn_) {
                    cudaMemcpyAsync(dev_dyn_, host_dyn_, kNumDynParams * sizeof(int64_t),
                                    cudaMemcpyHostToDevice, cs);
                }
                if (ple_dev_buf_ && ple_host_staging_ && ple_staging_bytes_ > 0) {
                    cudaMemcpyAsync(ple_dev_buf_->data(), ple_host_staging_->data(),
                                    ple_staging_bytes_, cudaMemcpyHostToDevice, cs);
                }

                const bool warmup = !decode_warmed_;
                if (!decode_segments_.empty()) {
                    // WP4 plan-B: replay each island via CUDA Graph; closure gaps
                    // run eagerly between them on the same stream. Stream ordering
                    // preserves dependencies, so no host-side boundary sync needed.
                    auto gap_fn = [g = active_graph.get(), cs](int s, int e) {
                        g->execute_range(s, e, cs);
                    };
                    used_cuda_graph = !warmup && cuda_graph_runner_->try_replay_or_capture_segments(
                                                     *active_graph, decode_segments_, cs, gap_fn);
                    if (!used_cuda_graph) {
                        // Warmup run, or segment capture failed: run for real.
                        execute_fn();
                    }
                } else {
                    used_cuda_graph = !warmup && cuda_graph_runner_->try_replay_or_capture(
                                                     *active_graph, execute_fn, cs);
                    if (!used_cuda_graph) {
                        // Warmup run, or capture not possible (incompatible graph /
                        // first-attempt failure): run for real on the capture stream.
                        execute_fn();
                    }
                }
                decode_warmed_ = true;
                executed = true;
            }
        }
        if (step_gpu_time && ev0) {
            cudaEventRecord(ev1, cs);
            cudaEventSynchronize(ev1);
            float ms = 0.f;
            cudaEventElapsedTime(&ms, ev0, ev1);
            static int n = 0;
            static double acc = 0;
            acc += ms;
            if (++n % 16 == 0) {
                std::fprintf(stderr, "[step-gpu] cuda_graph avg %.3f ms over 16 steps\n", acc / 16);
                acc = 0;
            }
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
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
            cudaMemcpyAsync(dev_dyn_, host_dyn_, kNumDynParams * sizeof(int64_t),
                            cudaMemcpyHostToDevice, 0);
        }
        // Per-layer embedding cache upload (non-captured execute path).
        if (ple_dev_buf_ && ple_host_staging_ && ple_staging_bytes_ > 0) {
            cudaMemcpyAsync(ple_dev_buf_->data(), ple_host_staging_->data(), ple_staging_bytes_,
                            cudaMemcpyHostToDevice, 0);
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
    if (used_cuda_graph)
        mode = "cuda_graph";
    // NOTE: must use active_graph, NOT graph_. On a decode build the freshly
    // created graph_ is std::move'd into decode_graph_, leaving graph_ null
    // (prefill is a self-move, which is why it survived). Reading graph_ here
    // dereferences a null unique_ptr -> SIGSEGV. The argument is only evaluated
    // when LOG_INFO is enabled, so the crash only showed up at
    // FORGE_LOG_LEVEL=info (and never in the default WARN build).
    LOG_INFO(std::string("Forward (graph, ") + mode + ") total: " + std::to_string((int)total_ms) +
             "ms (" + key.to_string() + ", start_pos=" + std::to_string(req.start_pos) +
             ", nodes=" + std::to_string(active_graph->num_nodes()) + ")");

    return result;
}

}  // namespace forge
