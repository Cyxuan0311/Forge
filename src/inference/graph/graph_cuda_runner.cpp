#include "forge/cuda_graph_runner.h"

#ifdef USE_CUDA

#include <sstream>

#include "forge/compute_graph.h"
#include "forge/cuda_stream_route.h"
#include "forge/logger.h"
#include "forge/op_enum.h"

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
    case OpType::SSM_GATED_DELTA_NET:
    case OpType::SSM_GATED_NORM:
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

bool CudaGraphRunner::try_replay_or_capture(ComputeGraph& graph,
                                            std::function<void()> execute_fn,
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
