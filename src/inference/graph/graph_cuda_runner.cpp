#include "forge/cuda_graph_runner.h"

#ifdef USE_CUDA

#    include <chrono>
#    include <sstream>

#    include "forge/compute_graph.h"
#    include "forge/cuda_stream_route.h"
#    include "forge/logger.h"
#    include "forge/op_enum.h"

namespace forge {

// ---- Op compatibility table ----
// Ops safe for CUDA Graph capture: no synchronization, no allocation,
// no host-side control flow that would break capture.
static bool is_graph_safe_op(OpType op) {
    switch (op) {
    // Shape/data movement — safe (no sync, no alloc when dst-injected)
    case OpType::VIEW:
    case OpType::PERMUTE:
    case OpType::RESHAPE:
    case OpType::TRANSPOSE:
    case OpType::GET_ROWS:
    case OpType::CPY:
    case OpType::CONT:
    case OpType::REPEAT:
    case OpType::CONCAT:
    case OpType::PAD:
    // Unary element-wise — safe
    case OpType::SILU:
    case OpType::GELU:
    case OpType::GELU_TANH:
    case OpType::GELU_MUL:
    case OpType::GELU_MUL_PER_LAYER:
    case OpType::RELU:
    case OpType::NEG:
    case OpType::SQR:
    case OpType::SQRT:
    case OpType::EXP:
    case OpType::LOG:
    // Binary element-wise — safe
    case OpType::ADD:
    case OpType::ADD_BIAS:
    case OpType::LFM_BCX_SPLIT:
    case OpType::SUB:
    case OpType::MUL:
    case OpType::DIV:
    case OpType::SCALE:
    // Normalization — safe (no sync)
    case OpType::RMS_NORM:
    case OpType::LAYER_NORM:
    case OpType::GROUP_NORM:
    // Matrix multiply — safe (kernel launch only)
    case OpType::MUL_MAT:
    case OpType::MUL_MAT_TRANSB:
    case OpType::GEMV_PAIR:
    case OpType::SPLIT_PAIR_HALF:
    case OpType::MUL_MAT_ID:
    case OpType::OUT_PROD:
    // Attention — safe (kernel launch only)
    case OpType::SOFT_MAX:
    case OpType::SOFT_MAX_MASKED:
    case OpType::FLASH_ATTN_EXT:
    case OpType::FLASH_ATTN_GQA:
    // Position encoding — safe
    case OpType::ROPE:
    case OpType::ROPE_MROPE:
    // LFM3 proportional RoPE — safe: the freq-factor pointer is a model weight
    // (stable address) and the position comes from the device dynamic-param
    // buffer, so replays stay correct without re-issuing params.
    case OpType::ROPE_LFM3:
    // Gemma4 proportional RoPE — same safety profile as ROPE_LFM3: the
    // freq-factor pointer is a model weight (stable address) and the position
    // comes from the device dynamic-param buffer.
    case OpType::ROPE_GEMMA4:
    // Spark-X2.5 split-half partial RoPE — position comes from the device
    // dynamic-param buffer (dev_dyn[0]) when captured, otherwise from the
    // record_start_pos_slot host patch, so replay tracks per-step position.
    case OpType::ROPE_PARTIAL:
    // Embedding — safe
    case OpType::EMBEDDING:
    // GLU — safe
    case OpType::GLU:
    // KV cache ops — safe when using fixed-address dst injection
    case OpType::CPY_K:
    case OpType::CPY_V:
    case OpType::GET_K:
    case OpType::GET_V:
    case OpType::RING_GATHER:
    // Fused FFN / output projection — pure kernel launches writing into
    // planned dst buffers (no alloc, no sync, stable pointers)
    case OpType::FFN_UP_FUSED:
    case OpType::FFN_DOWN_FUSED:
    case OpType::OUTPUT_PROJ:
    // Qwen3.5 typed full-attn primitives — pure kernel launches on planned
    // buffers (split/norm/elementwise; no sync, no alloc)
    case OpType::SPLIT_Q:
    case OpType::SPLIT_Q_GATE:
    case OpType::QK_NORM:
    case OpType::SIGMOID_MUL:
    // LFM3 per-head sigmoid gate — pure kernel launch, no allocation.
    case OpType::SIGMOID_MUL_HEAD:
    // Qwen3.5 SSM (Gated Delta Net) primitives — pure kernel launches; the
    // baked conv/ssm state pointers are stable device buffers (graph is
    // invalidated on seq change), so replays stay address-stable.
    case OpType::SSM_PREPROCESS:
    case OpType::SSM_CONV1D:
    case OpType::SSM_SILU_SPLIT:
    case OpType::SSM_L2NORM:
    case OpType::SSM_PROLOGUE_FUSED:
    case OpType::SSM_GATED_DELTA_NET:
    case OpType::SSM_GATED_NORM:
    case OpType::SSM_GDN_GATED_NORM_FUSED:
    // Shared-x quantization — one quantize kernel launch + host slot
    // bookkeeping; scratch comes from the pooled pool (no sync/alloc steady-state)
    case OpType::SHARED_X_QUANT:
    // Phimoe typed MoE — pure kernel launches (grouped slots GEMVs + router);
    // scratch from the pooled pool, router indices/weights live in the planned
    // dst buffer. No sync, no D2H, no steady-state alloc.
    case OpType::MOE_ROUTER:
    case OpType::MOE_GATEUP:
    case OpType::MOE_SILU_MUL:
    case OpType::MOE_DOWN:
    // Fused SiLU gate: one elementwise kernel, no sync/alloc, honours stream.
    case OpType::SILU_MUL:
    // BailingMoE3 stateful stages. Capture-safe since the launchers take an
    // explicit stream + route(), the MLA history is a fixed-capacity device
    // store written at dev_dyn[0], and all lazy caches are prewarmed at graph
    // build time. The builder vetoes capture (force_legacy_stream) when any
    // MoE layer would fall back to the per-expert host path.
    case OpType::BM3_MLA_ATTN:
    case OpType::BM3_GDN_CONV:
    case OpType::BM3_MOE:
        return true;

    // Reduction — may involve synchronization; conservatively unsafe
    case OpType::SUM:
    case OpType::MEAN:
    case OpType::ARGMAX:
        return false;

    // NONE / CUSTOM — unsafe by default (may have closures with sync/alloc)
    case OpType::NONE:
    case OpType::CUSTOM:
    case OpType::COUNT:
        return false;
    }
    return false;
}

// ---- CudaGraphRunner ----

CudaGraphRunner::CudaGraphRunner() = default;

CudaGraphRunner::~CudaGraphRunner() {
    destroy_graph();
}

void CudaGraphRunner::destroy_graph() {
    if (graph_exec_) {
        cudaGraphExecDestroy(graph_exec_);
        graph_exec_ = nullptr;
    }
    if (graph_) {
        cudaGraphDestroy(graph_);
        graph_ = nullptr;
    }
    for (cudaGraphExec_t ex : island_execs_) {
        if (ex)
            cudaGraphExecDestroy(ex);
    }
    island_execs_.clear();
    segments_.clear();
    islands_valid_ = false;
    cached_key_ = CudaGraphKey{};
    cached_node_count_ = -1;
    node_snapshots_.clear();
    needs_capture_ = true;
}

void CudaGraphRunner::invalidate() {
    destroy_graph();
}

GraphCompatResult CudaGraphRunner::is_compatible(const ComputeGraph& graph) {
    GraphCompatResult res;
    for (int i = 0; i < graph.num_nodes(); ++i) {
        const auto& node = graph.node(i);

        // Skip NONE nodes (fused/no-op)
        if (node.op_type == OpType::NONE)
            continue;

        // Must be on CUDA
        if (node.device != DeviceType::CUDA) {
            res.ok = false;
            res.node_index = i;
            res.reason = "node not on CUDA";
            res.op = node.op_type;
            res.node_name = node.name;
            return res;
        }

        // Closure-based nodes are unsafe: they may allocate, sync, or
        // use host-side control flow.
        if (node.compute_fn) {
            res.ok = false;
            res.node_index = i;
            res.reason = "closure node";
            res.op = node.op_type;
            res.node_name = node.name;
            return res;
        }

        // Check op compatibility
        if (!is_graph_safe_op(node.op_type)) {
            res.ok = false;
            res.node_index = i;
            res.reason = "op not graph-safe";
            res.op = node.op_type;
            res.node_name = node.name;
            return res;
        }
    }
    res.ok = true;
    return res;
}

// WP4 plan-B diagnostic (§11 决策点 2). Classify the decode graph into
// capture-safe "islands" (maximal runs of CUDA + graph-safe + non-closure
// nodes) separated by closure/sync nodes, and quantify the marginal host
// overhead of per-layer degradation: every island costs one cudaGraphLaunch,
// and every sync-bearing closure costs one cudaStreamSynchronize at the
// boundary. No-op unless FORGE_ISLAND_PROFILE is set.
std::vector<GraphSegment> compute_capture_segments(const ComputeGraph& graph) {
    std::vector<GraphSegment> segs;
    const int n = graph.num_nodes();
    auto island_eligible = [&](int i) -> bool {
        const auto& node = graph.node(i);
        // OpType::NONE with no compute_fn is a fused/no-op placeholder — it is
        // transparent and absorbed into the surrounding island run (executed but
        // skipped in execute_range), so it never breaks an island.
        if (node.op_type == OpType::NONE && !node.compute_fn)
            return true;
        if (node.device != DeviceType::CUDA)
            return false;
        if (node.compute_fn)
            return false;
        return is_graph_safe_op(node.op_type);
    };

    // FORGE_FORCE_ISLAND_GAP=N (diagnostic, default OFF): force a gap every N
    // capture-safe nodes so the multi-island + eager-gap replay path is exercised
    // even on graphs that would otherwise be a single island (e.g. fully
    // node-ized decode graphs with 0 closures). The forced-gap nodes are ordinary
    // capture-safe ops run eagerly between two captured islands; downstream
    // islands read their (graph-resident) outputs exactly like a real closure
    // gap. Only active when N>0; no effect unless FORGE_CUDA_GRAPH_ISLANDS is set
    // (the only caller). Zero behavior change at N<=0 / unset.
    static const int force_gap = []() {
        const char* e = std::getenv("FORGE_FORCE_ISLAND_GAP");
        const int v = e ? std::atoi(e) : 0;
        return v > 0 ? v : 0;
    }();
    std::vector<char> forced_gap;
    if (force_gap > 0) {
        forced_gap.assign(static_cast<size_t>(n), 0);
        int safe_idx = 0;
        for (int i = 0; i < n; ++i) {
            if (island_eligible(i)) {
                if ((safe_idx + 1) % force_gap == 0)
                    forced_gap[static_cast<size_t>(i)] = 1;
                ++safe_idx;
            }
        }
    }
    auto eligible = [&](int i) -> bool {
        if (!forced_gap.empty() && forced_gap[static_cast<size_t>(i)])
            return false;
        return island_eligible(i);
    };

    int i = 0;
    while (i < n) {
        if (eligible(i)) {
            int s = i;
            while (i < n && eligible(i))
                ++i;
            segs.push_back({s, i, true});
        } else {
            int s = i;
            while (i < n && !eligible(i))
                ++i;
            segs.push_back({s, i, false});
        }
    }

    if (force_gap > 0) {
        int n_isl = 0, n_gap = 0;
        for (const auto& sg : segs)
            sg.is_island ? ++n_isl : ++n_gap;
        LOG_INFO("compute_capture_segments: FORGE_FORCE_ISLAND_GAP=" + std::to_string(force_gap) +
                 " -> " + std::to_string(n_isl) + " islands + " + std::to_string(n_gap) +
                 " eager gaps (incl. forced)");
    }
    return segs;
}

bool CudaGraphRunner::try_replay_or_capture_segments(ComputeGraph& graph,
                                                     const std::vector<GraphSegment>& segments,
                                                     cudaStream_t stream,
                                                     std::function<void(int, int)> execute_gap_fn) {
    // O(1) replay guard: topology unchanged since capture (GraphRuntime calls
    // invalidate() on every rebuild; per-step mutations never change node
    // count/topology). Degrades to whole-graph capture when segments_ holds a
    // single island (no gaps) -> identical to try_replay_or_capture.
    if (islands_valid_ && !segments_.empty() && graph.num_nodes() == cached_node_count_) {
        for (size_t k = 0; k < segments_.size(); ++k) {
            if (segments_[k].is_island) {
                cudaGraphExec_t ex = island_execs_[k];
                cudaError_t err = cudaGraphLaunch(ex, stream);
                if (err != cudaSuccess) {
                    destroy_graph();
                    return false;
                }
            } else {
                execute_gap_fn(segments_[k].start, segments_[k].end);
            }
        }
        replay_count_++;
        return true;
    }

    // Capture pass: one CUDA graph per island; gaps run eagerly on the same
    // stream, interleaved in index order so stream ordering preserves deps.
    cudaGetLastError();  // clear any sticky error from a prior failed attempt
    destroy_graph();
    segments_ = segments;
    island_execs_.assign(segments.size(), nullptr);

    if (!graph.allocate_graph()) {
        destroy_graph();
        return false;
    }

    bool ok = true;
    for (size_t k = 0; k < segments.size(); ++k) {
        if (segments[k].is_island) {
            cudaError_t err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
            if (err != cudaSuccess) {
                ok = false;
                break;
            }
            forge::cuda::route_target = stream;
            graph.execute_range(segments[k].start, segments[k].end, stream);
            forge::cuda::route_target = nullptr;
            cudaGraph_t cg = nullptr;
            err = cudaStreamEndCapture(stream, &cg);
            if (err != cudaSuccess || !cg) {
                ok = false;
                break;
            }
            cudaGraphExec_t ex = nullptr;
            err = cudaGraphInstantiate(&ex, cg, 0);
            cudaGraphDestroy(cg);
            if (err != cudaSuccess) {
                ok = false;
                break;
            }
            island_execs_[k] = ex;
            // Launch immediately so this (first captured) step produces output.
            err = cudaGraphLaunch(ex, stream);
            if (err != cudaSuccess) {
                ok = false;
                break;
            }
        } else {
            // Gap (closure / unsafe node): run eagerly, outside any capture window.
            execute_gap_fn(segments[k].start, segments[k].end);
        }
    }

    if (ok) {
        islands_valid_ = true;
        cached_node_count_ = graph.num_nodes();
        capture_count_++;
        int n_islands = 0, n_gaps = 0;
        for (cudaGraphExec_t ex : island_execs_)
            ex ? ++n_islands : ++n_gaps;
        LOG_INFO("CudaGraphRunner: plan-B captured " + std::to_string(n_islands) + " islands + " +
                 std::to_string(n_gaps) + " eager gaps for " + std::to_string(graph.num_nodes()) +
                 " nodes (capture #" + std::to_string(capture_count_) + ")");
        return true;
    }

    // Capture failed: tear down island graphs; caller falls back to eager.
    for (cudaGraphExec_t ex : island_execs_)
        if (ex)
            cudaGraphExecDestroy(ex);
    island_execs_.clear();
    segments_.clear();
    islands_valid_ = false;
    fallback_count_++;
    last_reject_reason_ = "segment capture failed";
    cudaGetLastError();  // clear sticky error so eager fallback runs clean
    return false;
}

void analyze_decode_graph_islands(const ComputeGraph& graph) {
    static const bool enabled = (std::getenv("FORGE_ISLAND_PROFILE") != nullptr);
    if (!enabled)
        return;

    const int n = graph.num_nodes();
    int n_closures = 0, n_safe = 0;
    std::vector<bool> safe(n, false);

    struct ClosureInfo {
        int idx;
        std::string name;
        DeviceType dev;
        bool sync_free;  // view/async closures (get_k/get_v/cache_cpy) don't sync
    };
    std::vector<ClosureInfo> closures;

    for (int i = 0; i < n; ++i) {
        const auto& node = graph.node(i);
        if (node.compute_fn) {
            // View/async closures: get_key_filled returns a store view,
            // update/dequantize_layer are device-async kernels — no stream sync.
            // Other closures (e.g. phimoe MoE per-expert D2H) DO sync and are
            // flagged for inspection.
            const bool sync_free = (node.name.find("get_k") != std::string::npos ||
                                    node.name.find("get_v") != std::string::npos ||
                                    node.name.find("cache_cpy") != std::string::npos);
            closures.push_back({i, node.name, node.device, sync_free});
            ++n_closures;
        } else if (node.device == DeviceType::CUDA && is_graph_safe_op(node.op_type)) {
            safe[i] = true;
            ++n_safe;
        }
    }

    // Islands = maximal runs of capture-safe nodes; closures / unsafe ops break.
    struct Island {
        int start, end, size;
    };
    std::vector<Island> islands;
    for (int i = 0; i < n;) {
        if (safe[i]) {
            int s = i;
            while (i < n && safe[i])
                ++i;
            islands.push_back({s, i - 1, i - s});
        } else {
            ++i;
        }
    }

    // Micro-benchmark the two marginal costs plan B would pay per decode step:
    // (a) cudaGraphLaunch host overhead on a real (tiny) captured graph, and
    // (b) cudaStreamSynchronize host overhead. Use a dedicated stream so the
    // measurement never perturbs in-flight work on the default stream.
    double launch_us = 0.0, sync_us = 0.0;
    cudaStream_t s = nullptr;
    cudaStreamCreate(&s);
    if (s) {
        void* d = nullptr;
        void* h = nullptr;
        cudaMalloc(&d, 64);
        cudaHostAlloc(&h, 64, cudaHostAllocDefault);
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ex = nullptr;
        cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
        if (d && h)
            cudaMemcpyAsync(d, h, 64, cudaMemcpyHostToDevice, s);
        cudaStreamEndCapture(s, &g);
        if (g) {
            cudaGraphInstantiate(&ex, g, 0);
            const int iters = 2000;
            auto t0 = std::chrono::steady_clock::now();
            for (int k = 0; k < iters; ++k)
                cudaGraphLaunch(ex, s);
            cudaStreamSynchronize(s);
            auto t1 = std::chrono::steady_clock::now();
            launch_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
            if (ex)
                cudaGraphExecDestroy(ex);
            cudaGraphDestroy(g);
        }
        {
            const int iters = 2000;
            auto t0 = std::chrono::steady_clock::now();
            for (int k = 0; k < iters; ++k)
                cudaStreamSynchronize(s);
            auto t1 = std::chrono::steady_clock::now();
            sync_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
        }
        if (d)
            cudaFree(d);
        if (h)
            cudaFreeHost(h);
        cudaStreamDestroy(s);
    }

    // Report.
    std::fprintf(stderr, "[island] nodes=%d safe=%d closures=%d unsafe_op=%d\n", n, n_safe,
                 n_closures, n - n_safe - n_closures);
    std::fprintf(stderr, "[island] islands=%zu sizes:", islands.size());
    for (const auto& isl : islands)
        std::fprintf(stderr, " %d", isl.size);
    std::fprintf(stderr, "\n");
    int sync_bearing = 0;
    for (const auto& c : closures) {
        if (!c.sync_free)
            ++sync_bearing;
        std::fprintf(stderr, "[island] closure @%-4d dev=%d sync_free=%d %s\n", c.idx,
                     static_cast<int>(c.dev), c.sync_free, c.name.c_str());
    }
    const double planB_launch_us = islands.size() * launch_us;
    const double planB_sync_us = sync_bearing * sync_us;
    std::fprintf(stderr, "[island] micro: cudaGraphLaunch=%.3f us  cudaStreamSynchronize=%.3f us\n",
                 launch_us, sync_us);
    std::fprintf(stderr, "[island] plan-B marginal host ≈ %zu*launch=%.2f us (+ %d*sync=%.2f us)\n",
                 islands.size(), planB_launch_us, sync_bearing, planB_sync_us);
    std::fprintf(stderr,
                 "[island] note: view/async closures need NO boundary sync (stream ordering "
                 "suffices), so their islands replay for free; only sync-bearing closures "
                 "(e.g. phimoe MoE D2H) add boundary sync cost.\n");
}

CudaGraphKey CudaGraphRunner::compute_key(const ComputeGraph& graph) const {
    CudaGraphKey key;
    std::ostringstream ops, shapes;

    for (int i = 0; i < graph.num_nodes(); ++i) {
        const auto& node = graph.node(i);

        // Op sequence
        ops << static_cast<uint32_t>(node.op_type) << ",";

        // Shape signature: for each input and output, record shape dimensions
        for (const auto& input : node.resolved_inputs) {
            if (input) {
                for (auto d : input->shape())
                    shapes << d << "x";
                shapes << ";";
            }
        }
        if (node.output) {
            for (auto d : node.output->shape())
                shapes << d << "x";
            shapes << "|";
        }
        shapes << ",";
    }

    key.op_sequence = ops.str();
    key.shape_signature = shapes.str();
    return key;
}

void CudaGraphRunner::snapshot_nodes(const ComputeGraph& graph) {
    node_snapshots_.clear();
    node_snapshots_.resize(graph.num_nodes());

    for (int i = 0; i < graph.num_nodes(); ++i) {
        const auto& node = graph.node(i);
        auto& snap = node_snapshots_[i];

        // Snapshot input pointers
        snap.input_ptrs.clear();
        for (const auto& input : node.resolved_inputs) {
            snap.input_ptrs.push_back(input ? input->data() : nullptr);
        }

        // Snapshot output pointer and shape
        snap.output_ptr = node.output ? node.output->data() : nullptr;
        snap.shape_sig.clear();
        if (node.output) {
            for (auto d : node.output->shape())
                snap.shape_sig += std::to_string(d) + "x";
        }
    }
}

bool CudaGraphRunner::try_replay_or_capture(ComputeGraph& graph, std::function<void()> execute_fn,
                                            cudaStream_t stream) {
    if (!enabled_) {
        return false;
    }

    // --- Fast path: replay existing captured graph ---
    if (has_graph() && !needs_capture_) {
        // O(1) topology guard instead of compute_key(): the key walk is
        // O(nodes) with string building (~ms for 500+ node decode graphs) and
        // runs per replay step while the GPU sits idle (the previous step's
        // logits D2H already drained it), so it added directly to step
        // latency. Correctness relies on the GraphRuntime contract: invalidate()
        // fires on every graph rebuild (topology / baked-pointer change);
        // per-step mutations (set_input with same-shape tensor, op-param
        // patching) do not alter the captured topology. A node-count change
        // (graph swap, shape-driven rebuild that skipped invalidate) falls
        // back to re-capture, which recomputes the full key.
        if (graph.num_nodes() == cached_node_count_) {
            // Replay the captured graph
            cudaError_t err = cudaGraphLaunch(graph_exec_, stream);
            if (err == cudaSuccess) {
                replay_count_++;
                return true;
            }

            // Replay failed — destroy and re-capture on next call
            LOG_WARN("CudaGraphRunner: cudaGraphLaunch failed: " +
                     std::string(cudaGetErrorString(err)) + ", destroying graph");
            fallback_count_++;
            destroy_graph();
            return false;
        }

        // Key changed — need re-capture
        LOG_INFO("CudaGraphRunner: node count " + std::to_string(graph.num_nodes()) +
                 " != captured " + std::to_string(cached_node_count_) + ", re-capturing");
        destroy_graph();
        // Fall through to capture
    }

    // --- Check compatibility before capture ---
    GraphCompatResult compat = is_compatible(graph);
    if (!compat.ok) {
        // Diagnose the first offending node (visible at FORGE_LOG_LEVEL=info).
        // The node name is prefixed with its layer index by the kit
        // (e.g. "L7/attention"), so the log points at the exact layer/op.
        std::string msg = "CudaGraphRunner: capture rejected at node " +
                          std::to_string(compat.node_index) + "/" +
                          std::to_string(graph.num_nodes());
        if (compat.reason)
            msg += std::string(" (") + compat.reason + ")";
        msg += ", op=" + op_type_name(compat.op) + ", name=" + compat.node_name;
        LOG_INFO(msg);
        last_reject_reason_ = msg;
        reject_count_++;
        return false;
    }

    // --- Capture path ---
    // We use cudaStreamCaptureModeGlobal which captures all work on the stream.
    // All CUDA kernels launched during execute_fn() will be captured into the graph.

    // Step 0: allocate per-backend buffers BEFORE capture. execute() would do
    // it lazily on first run, but cudaMalloc inside an active capture is
    // illegal and would invalidate the whole capture.
    if (!graph.has_per_backend_buffers() && !graph.allocate_graph()) {
        LOG_WARN("CudaGraphRunner: graph buffer allocation failed, skipping capture");
        return false;
    }

    // Step 1: Begin stream capture
    cudaError_t err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    if (err != cudaSuccess) {
        LOG_WARN("CudaGraphRunner: cudaStreamBeginCapture failed: " +
                 std::string(cudaGetErrorString(err)));
        fallback_count_++;
        return false;
    }

    // Step 2: Execute the graph normally — all kernel launches are captured.
    // NOTE: the captured kernels do NOT really run during capture; the graph
    // is launched once right after instantiation below, so this step still
    // produces this step's real result (output buffer + KV writes).
    //
    // Launchers that still receive stream 0 are routed onto the capture stream
    // through route_target (same contract as BatchGraphRunner). Without this,
    // cudaStreamCaptureModeGlobal treats a legacy-stream launch as an error
    // and EndCapture fails with a sticky "previous error during capture".
    forge::cuda::route_target = stream;
    execute_fn();
    forge::cuda::route_target = nullptr;

    // Step 3: End stream capture
    cudaGraph_t captured_graph = nullptr;
    err = cudaStreamEndCapture(stream, &captured_graph);
    if (err != cudaSuccess) {
        // EndCapture often reports only "operation failed due to a previous
        // error during capture". Pop and report the ORIGINAL sticky error so
        // the offending API is visible, then clear it so the next attempt is
        // not poisoned by it.
        const cudaError_t root = cudaGetLastError();
        LOG_WARN("CudaGraphRunner: cudaStreamEndCapture failed: " +
                 std::string(cudaGetErrorString(err)) +
                 " (root cause: " + std::string(cudaGetErrorString(root)) + ")");
        fallback_count_++;
        return false;
    }

    if (!captured_graph) {
        LOG_WARN("CudaGraphRunner: captured graph is null (no work captured)");
        fallback_count_++;
        return false;
    }

    // Step 4: Destroy old graph if any
    destroy_graph();
    graph_ = captured_graph;

    // Step 5: Instantiate (CUDA 12+ API: 3 args — pGraphExec, graph, flags)
    err = cudaGraphInstantiate(&graph_exec_, graph_, 0);
    if (err != cudaSuccess) {
        LOG_WARN("CudaGraphRunner: cudaGraphInstantiate failed: " +
                 std::string(cudaGetErrorString(err)));
        destroy_graph();
        fallback_count_++;
        return false;
    }

    // Step 5b: launch immediately. Capture recorded the kernels without
    // executing them; this launch produces the actual outputs and KV writes
    // for the current step (the caller reads last_output() on success).
    err = cudaGraphLaunch(graph_exec_, stream);
    if (err != cudaSuccess) {
        LOG_WARN("CudaGraphRunner: post-capture cudaGraphLaunch failed: " +
                 std::string(cudaGetErrorString(err)));
        destroy_graph();
        fallback_count_++;
        return false;
    }

    // Step 6: Snapshot key and node state
    cached_key_ = compute_key(graph);
    cached_node_count_ = graph.num_nodes();
    snapshot_nodes(graph);
    needs_capture_ = false;

    capture_count_++;
    LOG_INFO("CudaGraphRunner: captured and instantiated graph with " +
             std::to_string(graph.num_nodes()) + " nodes (capture #" +
             std::to_string(capture_count_) + ")");

    return true;
}

}  // namespace forge

#endif  // USE_CUDA
