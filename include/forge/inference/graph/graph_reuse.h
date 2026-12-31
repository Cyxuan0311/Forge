#pragma once

// GraphReuse: explicit, layered compute-graph reuse decision, modeled after
// llama.cpp's src/llama-graph.{h,cpp} (llm_graph_params::allow_reuse,
// llm_graph_input_i::can_reuse, llm_graph_result::can_reuse).
//
// A built ComputeGraph plus its baked op_params / device buffers is only valid
// for the exact topology and input bindings it was built for. Between two
// decode steps the token, start_pos, KV write row and attention length change,
// but they are runtime-injected (GraphRuntime::inject_runtime) and must NOT
// force a rebuild. Everything else is a reuse invariant and is snapshotted in
// GraphReuseParams at build time:
//
//   allow_reuse()  -> does the new request imply the same graph topology?
//   can_reuse()    -> do all registered input/binding checks still hold?
//   set_inputs()   -> on reuse, only refresh the input data, never rebuild.
//
// Default policy is conservative: any field not covered by an explicit check
// or any disabled check keeps the graph. LLAMA_GRAPH_INPUT_DEBUG's counterpart
// here is FORGE_GRAPH_REUSE_DEBUG (0 = silent, 1 = summary, 2 = per-check).
// FORGE_GRAPH_REUSE_DISABLE=1 forces rebuild (matches LLAMA_GRAPH_REUSE_DISABLE).

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "forge/inference/forward_request.h"
#include "forge/inference/graph/graph_key.h"
#include "forge/tensor.h"

namespace forge {

class KVCache;

// Snapshot of all parameters that determine the graph topology and input
// bindings. Mirrors llm_graph_params' persisted copy used by allow_reuse().
struct GraphReuseParams {
    GraphKey key;

    // Graph input 0 (hidden) layout. A hidden shape or dtype change invalidates
    // the baked input buffer / tensor descriptors (matches llm_graph_input_embd).
    std::vector<int64_t> input_shape;
    DataType input_dtype = DataType::FP32;
    DeviceType input_device = DeviceType::CPU;

    // KV cache identity + storage base pointer + ring window. Baked CPY_K /
    // FLASH_ATTN_GQA nodes hold raw KV store pointers and the window size; a
    // different cache object, reallocated store, or changed window forces a
    // rebuild (matches llm_graph_input_attn_kv::can_reuse / can_reuse_kq_mask).
    const KVCache* kv_cache = nullptr;
    const void* kv_store_base = nullptr;
    int64_t kv_window = 0;

    // Device-side dynamic parameter / PLE staging pointers baked into op_params
    // on the CUDA Graph capture path. A change invalidates captured nodes
    // (matches llm_graph_input_rs::can_reuse rebinding mctx).
    const void* dev_dyn = nullptr;
    const void* ple_dev_buf = nullptr;

    // SSM typed chain bakes state pointers keyed by seq_id.
    int64_t ssm_baked_seq = -1;

    // Output selection and multi-sequence configuration.
    bool return_all_logits = false;
    const InferenceBatch* batch = nullptr;
    const GraphBatchState* batch_graph = nullptr;

    // Returns true iff a graph built with `this` snapshot can be reused for
    // `other`. Sets `reason` to the first mismatching dimension on failure.
    bool allow_reuse(const GraphReuseParams& other, std::string* reason = nullptr) const;
};

// A single input / runtime-binding compatibility check, analogous to one
// llm_graph_input_i subclass. `check` must be pure (no mutation) and returns
// true iff the currently built graph's bindings are still valid for `params`.
struct GraphReuseInput {
    std::string name;
    std::function<bool(const GraphReuseParams&)> check;
};

// Holds the persisted build parameters and the registered input checks for
// one ComputeGraph slot, analogous to llm_graph_result.
class GraphReuseState {
public:
    void set_params(const GraphReuseParams& params) { params_ = params; }
    void add_input(GraphReuseInput input) { inputs_.push_back(std::move(input)); }
    void reset() {
        params_ = GraphReuseParams{};
        inputs_.clear();
        last_reason_.clear();
        has_graph_ = false;
    }

    bool has_graph() const { return has_graph_; }
    void set_has_graph(bool v) { has_graph_ = v; }

    // Top-level reuse decision: allow_reuse() first, then every input check.
    // Like llama.cpp, all input checks are evaluated even after a failure so
    // side-effectful checks (e.g. context rebinding) still run.
    bool can_reuse(const GraphReuseParams& params);

    uint64_t num_reused() const { return num_reused_; }
    uint64_t num_built() const { return num_built_; }
    const std::string& last_reason() const { return last_reason_; }

    static bool disabled();
    static int debug_level();

private:
    GraphReuseParams params_;
    std::vector<GraphReuseInput> inputs_;
    bool has_graph_ = false;
    std::string last_reason_;
    uint64_t num_reused_ = 0;
    uint64_t num_built_ = 0;
};

}  // namespace forge
