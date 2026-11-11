#pragma once

// CudaGraphRunner: CUDA Graph capture, instantiate, update, and replay.
//
// Design (per operator_develop.md Phase 10):
//   - Decode phase uses CUDA Graph to eliminate kernel launch overhead.
//   - Prerequisites: zero cudaMalloc in graph path, stable workspace addresses,
//     stable input buffers, stable stream, trackable dst pointer/shape/stride,
//     kernel capability determined.
//   - Graph compatibility check: no sync ops, no allocation, no CPU ops in graph.
//   - Graph key: node sequence + shape signature.
//   - Node pointer/shape/stride tracking; on change, re-capture.
//   - Fallback to normal execution on incompatibility.
//   - Default off; enable explicitly or after benchmark validation.
//
// Usage flow:
//   1. Caller calls try_replay_or_capture(graph, execute_fn, stream).
//   2. If a captured graph exists and key matches: cudaGraphLaunch (fast path).
//   3. If no captured graph but compatible: first do a normal execute,
//      then cudaStreamBeginCapture -> execute_fn -> cudaStreamEndCapture -> instantiate.
//   4. If incompatible or capture fails: fall back to normal execution.
//   5. On subsequent calls, the captured graph is replayed until key changes.

#ifdef USE_CUDA

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "forge/op_enum.h"

namespace forge {

class ComputeGraph;

// Result of the CUDA Graph compatibility check. Pinpoints the first node that
// prevents capture so diagnostics can name the offending layer/op instead of
// only reporting a generic "incompatible" fallback.
struct GraphCompatResult {
    bool ok = true;
    int node_index = -1;
    // One of: "node not on CUDA" | "closure node" | "op not graph-safe".
    const char* reason = nullptr;
    OpType op = OpType::NONE;
    std::string node_name;
};

// WP4 plan-B: an ordered partition of a decode graph into capture-safe
// "islands" (replayable via CUDA Graph) and "gaps" (closure / unsafe nodes
// that run eagerly on the same stream). Segments are contiguous in index order;
// a gap's execute_range runs between island replays, so stream ordering alone
// preserves data dependencies (no host-side sync needed at island boundaries).
struct GraphSegment {
    int start = 0;
    int end = 0;
    bool is_island = false;
};

// WP4 plan-B: partition a decode graph into capture-safe islands separated by
// closure / non-graph-safe gaps. A node is island-eligible when it is on CUDA,
// has no compute_fn, and is a graph-safe op (OpType::NONE with no compute_fn is
// transparent and absorbed into the surrounding island run). Returns an ordered
// list of segments covering [0, num_nodes).
std::vector<GraphSegment> compute_capture_segments(const ComputeGraph& graph);

// Per-node tracking for CUDA Graph update detection.
struct CudaGraphNodeSnapshot {
    std::vector<void*> input_ptrs;  // Input tensor data pointers (device)
    void* output_ptr = nullptr;     // Output tensor data pointer (device)
    std::string shape_sig;          // Compact shape representation
};

// Graph key: determines whether the captured graph can be replayed.
struct CudaGraphKey {
    std::string op_sequence;      // Concatenated op types
    std::string shape_signature;  // Concatenated shape signatures

    bool operator==(const CudaGraphKey& o) const {
        return op_sequence == o.op_sequence && shape_signature == o.shape_signature;
    }
    bool operator!=(const CudaGraphKey& o) const { return !(*this == o); }
    bool empty() const { return op_sequence.empty(); }
};

class CudaGraphRunner {
public:
    CudaGraphRunner();
    ~CudaGraphRunner();

    CudaGraphRunner(const CudaGraphRunner&) = delete;
    CudaGraphRunner& operator=(const CudaGraphRunner&) = delete;

    // Check if CUDA Graph can be used with the given ComputeGraph.
    // Returns ok=true if all nodes are CUDA, no sync ops, no allocation in path;
    // otherwise ok=false with the first offending node's index/reason/op/name.
    static GraphCompatResult is_compatible(const ComputeGraph& graph);

    // Main entry point: try replay, or capture if no graph exists.
    // Returns true if CUDA Graph was used (replay or newly captured).
    // Returns false if fallback to normal execution is needed.
    //
    // execute_fn: callable that runs ComputeGraph::execute() on the stream.
    //   The runner wraps this with capture logic.
    // stream: CUDA stream to use (typically 0 for default stream).
    bool try_replay_or_capture(ComputeGraph& graph,
                               std::function<void()> execute_fn,
                               cudaStream_t stream);

    // WP4 plan-B: replay/capture a segmented decode graph. Islands are replayed
    // via CUDA Graph; gaps (closure / unsafe nodes) are dispatched eagerly via
    // execute_gap_fn on the same stream, interleaved in index order so stream
    // ordering preserves dependencies. Returns true if the segmented path was
    // used (replay or newly captured), false if the caller must fall back to a
    // full eager execute.
    //
    // execute_gap_fn(start, end): runs ComputeGraph::execute_range(start, end)
    //   on the stream for a gap segment.
    bool try_replay_or_capture_segments(ComputeGraph& graph,
                                       const std::vector<GraphSegment>& segments,
                                       cudaStream_t stream,
                                       std::function<void(int, int)> execute_gap_fn);

    // Invalidate the captured graph. Next call will re-capture.
    void invalidate();

    // Whether a captured graph is available for replay.
    bool has_graph() const { return graph_exec_ != nullptr; }

    // Whether CUDA Graph mode is enabled.
    bool enabled() const { return enabled_; }
    void set_enabled(bool v) { enabled_ = v; }

    // Stats
    int replay_count() const { return replay_count_; }
    int capture_count() const { return capture_count_; }
    int fallback_count() const { return fallback_count_; }
    int reject_count() const { return reject_count_; }
    const std::string& last_reject_reason() const { return last_reject_reason_; }

private:
    // Compute the graph key from the current ComputeGraph state.
    CudaGraphKey compute_key(const ComputeGraph& graph) const;

    // Snapshot all node input/output pointers and shapes.
    void snapshot_nodes(const ComputeGraph& graph);

    // Destroy the instantiated graph exec and captured graph.
    void destroy_graph();

    bool enabled_ = false;  // Default off
    cudaGraph_t graph_ = nullptr;
    cudaGraphExec_t graph_exec_ = nullptr;
    CudaGraphKey cached_key_;
    // Fast replay guard: node count captured at capture time. compute_key()
    // walks every node building strings (O(nodes), ~ms for 500+ node decode
    // graphs) and would sit in the per-step window where the GPU is already
    // drained — the replay check therefore uses this O(1) guard instead and
    // relies on the GraphRuntime contract: invalidate() is called on every
    // graph rebuild; per-step mutations (input tensor swap, op-param patch)
    // never change topology.
    int cached_node_count_ = -1;
    std::vector<CudaGraphNodeSnapshot> node_snapshots_;
    bool needs_capture_ = true;  // True = next call should capture

    // WP4 plan-B island state: one captured exec graph per island segment, plus
    // the segment partition (parallel to island_execs_). Replay uses the O(1)
    // node-count guard below; the whole-island path degenerates to a single
    // island (== current whole-graph capture) when there are no gaps.
    std::vector<GraphSegment> segments_;
    std::vector<cudaGraphExec_t> island_execs_;
    bool islands_valid_ = false;

    // Stats
    int replay_count_ = 0;
    int capture_count_ = 0;
    int fallback_count_ = 0;
    int reject_count_ = 0;
    std::string last_reject_reason_;
};

// WP4 plan-B diagnostic (§11 决策点 2): classify a decode graph into
// capture-safe "islands" separated by closure/sync nodes, micro-benchmark the
// per-boundary host cost (cudaGraphLaunch / cudaStreamSynchronize), and print a
// marginal-overhead cost model for per-layer degradation (plan B) vs the
// current all-or-nothing rejection. Gated by FORGE_ISLAND_PROFILE; no-op (and
// zero capture side effects) when the env var is unset.
void analyze_decode_graph_islands(const ComputeGraph& graph);

}  // namespace forge

#endif  // USE_CUDA
