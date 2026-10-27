#include "forge/compute_graph.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <utility>
#include <vector>

#include "forge/backend.h"
#include "forge/cuda_mem_pool.h"
#include "forge/host_mem_pool.h"
#include "forge/logger.h"
#include "forge/memory_planner.h"

#ifdef USE_CUDA
#    include <cuda_runtime.h>
#endif

namespace forge {

// Helper: get backend name for logging
namespace {
const char* device_name(DeviceType dev) {
    switch (dev) {
    case DeviceType::CPU: return "CPU";
    case DeviceType::CUDA: return "CUDA";
    default: return "?";
    }
}
}  // namespace

namespace {
bool dtype_trace_env_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* e = std::getenv("FORGE_TRACE_DTYPE");
        cached = (e && std::atoi(e) != 0) ? 1 : 0;
    }
    return cached == 1;
}

// Phase 11: hot-path env probe. `execute()` runs NODES x 3 of these per token
// (632 nodes on a 42-layer model = ~1900 getenv calls), and getenv is an
// uncached linear scan of the environment block -- measured at ~25us of host
// time PER NODE, which is enough to make small models host-bound (host issue
// time 10-26ms/token vs 28ms of GPU work). Cache it like the other probes.
bool node_trace_env_enabled() {
    static const bool cached = (std::getenv("FORGE_NODE_TRACE") != nullptr);
    return cached;
}

// Phase 11-A: per-node HOST cost profiler (FORGE_NODE_HOST_TIME=1).
// A decode step is 425..632 nodes; measured host issue time is 6..21 ms per
// token, i.e. 14..21 us per node -- far above a plain kernel launch (~3 us).
// Kernel launches are async, so wall-clock around each node IS the CPU cost we
// want to attribute. Aggregated by (node name, execution path) so the hot
// nodes show up without dumping thousands of lines.
bool node_host_time_enabled() {
    static const bool cached = (std::getenv("FORGE_NODE_HOST_TIME") != nullptr);
    return cached;
}

struct NodeHostStats {
    double ms = 0.0;
    int count = 0;
};

std::unordered_map<std::string, NodeHostStats>& node_host_stats() {
    static std::unordered_map<std::string, NodeHostStats> m;
    return m;
}

int& node_host_exec_count() {
    static int n = 0;
    return n;
}

// Phase 11-B0: per-node GPU time (FORGE_NODE_GPU_TIME=1). Host timing around a
// node is meaningless here: kernel launches are async and cudaLaunchKernel
// blocks once the GPU queue fills, so the same op measures anywhere from 20us
// to 1.1ms depending on backlog. CUDA event pairs give the real GPU cost.
// Only stream 0 (eager) is instrumented: recording/syncing inside a capture
// stream would corrupt the capture.
bool node_gpu_time_enabled() {
    static const bool cached = (std::getenv("FORGE_NODE_GPU_TIME") != nullptr);
    return cached;
}

std::unordered_map<std::string, NodeHostStats>& node_gpu_stats() {
    static std::unordered_map<std::string, NodeHostStats> m;
    return m;
}

int& node_gpu_exec_count() {
    static int n = 0;
    return n;
}

void node_gpu_report(int num_nodes, const std::string& tag) {
    auto& m = node_gpu_stats();
    std::vector<std::pair<std::string, NodeHostStats>> rows(m.begin(), m.end());
    std::sort(rows.begin(), rows.end(),
              [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
    double total = 0.0;
    for (const auto& r : rows) total += r.second.ms;
    fprintf(stderr, "[node gpu] %s exec#%d nodes=%d total_gpu=%.3fms\n", tag.c_str(),
            node_gpu_exec_count(), num_nodes, total);
    for (size_t k = 0; k < rows.size() && k < 18; ++k) {
        const auto& r = rows[k];
        fprintf(stderr, "[node gpu]   %-28s n=%4d  %.3fms  %.1fus/ea  %4.1f%%\n",
                r.first.c_str(), r.second.count, r.second.ms,
                r.second.ms * 1000.0 / std::max(1, r.second.count),
                total > 0 ? 100.0 * r.second.ms / total : 0.0);
    }
    m.clear();
}

#ifdef USE_CUDA
// Lazily-created, reused event pool (creating 2 events per node per execute
// would dominate the measurement).
std::vector<cudaEvent_t>& node_gpu_ev_a() {
    static std::vector<cudaEvent_t> v;
    return v;
}
std::vector<cudaEvent_t>& node_gpu_ev_b() {
    static std::vector<cudaEvent_t> v;
    return v;
}
void node_gpu_events_ensure(int n) {
    auto& a = node_gpu_ev_a();
    auto& b = node_gpu_ev_b();
    if (static_cast<int>(a.size()) >= n) return;
    for (auto e : a) cudaEventDestroy(e);
    for (auto e : b) cudaEventDestroy(e);
    a.assign(n, nullptr);
    b.assign(n, nullptr);
    for (int i = 0; i < n; ++i) {
        cudaEventCreateWithFlags(&a[i], cudaEventDefault);
        cudaEventCreateWithFlags(&b[i], cudaEventDefault);
    }
}
#endif

void node_host_report(int num_nodes) {
    auto& m = node_host_stats();
    std::vector<std::pair<std::string, NodeHostStats>> rows(m.begin(), m.end());
    std::sort(rows.begin(), rows.end(),
              [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
    double total = 0.0;
    for (const auto& r : rows) total += r.second.ms;
    fprintf(stderr, "[node host] exec#%d nodes=%d total_host=%.3fms\n", node_host_exec_count(),
            num_nodes, total);
    for (size_t k = 0; k < rows.size() && k < 18; ++k) {
        const auto& r = rows[k];
        fprintf(stderr, "[node host]   %-28s n=%4d  %.3fms  %.2fus/ea  %4.1f%%\n",
                r.first.c_str(), r.second.count, r.second.ms,
                r.second.ms * 1000.0 / std::max(1, r.second.count),
                total > 0 ? 100.0 * r.second.ms / total : 0.0);
    }
    m.clear();
}

// Storage-preserving ops: output dtype follows the (first) input dtype.
// Attention / exotic ops would differ, but those aren't FP16-native yet (6-A-7).
DataType infer_output_dtype(OpType op, const std::vector<TensorPtr>& inputs) {
    (void)op;
    if (!inputs.empty() && inputs[0])
        return inputs[0]->dtype();
    return DataType::FP32;
}
}  // namespace

bool ComputeGraph::trace_dtype_enabled() {
    return dtype_trace_env_enabled();
}

int ComputeGraph::add_input(const TensorPtr& tensor) {
    int idx = static_cast<int>(inputs_.size());
    inputs_.push_back(tensor);
    return idx;
}

int ComputeGraph::add_node(const std::string& name, OpType op_type,
                           const std::vector<int>& input_indices, const int32_t* op_params,
                           DeviceType dev) {
    int node_idx = static_cast<int>(nodes_.size());

    GraphNode node;
    node.name = name;
    node.op_type = op_type;
    node.input_indices = input_indices;
    node.device = dev;
    if (op_params) {
        std::copy(op_params, op_params + OP_PARAMS_MAX_SIZE / sizeof(int32_t), node.op_params);
    }

    nodes_.push_back(std::move(node));
    return node_idx;
}

int ComputeGraph::add_node(const std::string& name, const std::string& op_type_str,
                           const std::vector<int>& input_indices,
                           std::function<TensorPtr(const std::vector<TensorPtr>&)> compute_fn,
                           DeviceType dev) {
    int node_idx = static_cast<int>(nodes_.size());

    GraphNode node;
    node.name = name;
    node.op_type = OpType::CUSTOM;
    node.input_indices = input_indices;
    node.compute_fn = std::move(compute_fn);
    node.device = dev;

    nodes_.push_back(std::move(node));
    return node_idx;
}

void ComputeGraph::patch_node_param_i64(int node_idx, int int32_offset, int64_t value) {
    if (node_idx < 0 || node_idx >= static_cast<int>(nodes_.size()))
        return;
    std::memcpy(nodes_[node_idx].op_params + int32_offset, &value, sizeof(int64_t));
}

TensorPtr ComputeGraph::ensure_device(const TensorPtr& tensor, DeviceType target_dev) {
    if (!tensor || tensor->device() == target_dev)
        return tensor;
    auto transferred = std::make_shared<Tensor>(tensor->dtype(), tensor->shape(), target_dev);
    transferred->copy_from(*tensor);
    return transferred;
}

std::unordered_set<int> ComputeGraph::find_consumers(int node_idx) const {
    std::unordered_set<int> consumers;
    for (int i = 0; i < static_cast<int>(nodes_.size()); ++i) {
        for (int idx : nodes_[i].input_indices) {
            if (idx < 0 && (-idx - 1) == node_idx) {
                consumers.insert(i);
            }
        }
    }
    return consumers;
}

bool ComputeGraph::allocate_graph() {
    if (graph_allocated_)
        return true;

    auto* backend = workspace_backend();
    if (!backend) {
        backend = BackendManager::instance().get_backend(DeviceType::CPU).get();
    }

    planner_ = std::make_unique<MemoryPlanner>();
    planner_->set_backend(backend);
    planner_->plan(*this, release_intermediates_);

    // Phase 3: per-backend buffer compaction.
    // MemoryPlanner produces interleaved offsets across all devices.
    // We remap offsets within each device to eliminate gaps from other-device nodes.
    int n = num_nodes();
    node_buffer_map_.clear();
    node_buffer_map_.resize(n);

    // Collect allocations per device, sorted by original offset (preserves allocation order)
    std::unordered_map<DeviceType, std::vector<std::pair<int, size_t>>> per_dev_allocs;
    for (int i = 0; i < n; ++i) {
        auto* alloc = planner_->get_allocation(i);
        if (!alloc || alloc->alloc_size == 0) continue;
        per_dev_allocs[nodes_[i].device].push_back({i, alloc->offset});
    }

    for (auto& [dev, allocs] : per_dev_allocs) {
        // Sort by original offset (stable order within this device)
        std::sort(allocs.begin(), allocs.end(),
                  [](const auto& a, const auto& b) { return a.second < b.second; });

        // Compact: reassign offsets sequentially, removing gaps
        size_t current_offset = 0;
        for (const auto& [node_idx, orig_offset] : allocs) {
            auto* alloc = planner_->get_allocation(node_idx);
            if (!alloc) continue;
            current_offset = (current_offset + 255) & ~255ULL;  // 256-byte alignment
            node_buffer_map_[node_idx] = {nullptr, current_offset};
            current_offset += alloc->alloc_size;
        }

        size_t buf_size = current_offset;
        if (buf_size == 0) continue;

        auto buf = std::make_unique<GraphBuffer>(
            BackendManager::instance().get_backend(dev), buf_size);
        if (!buf->valid()) {
            LOG_ERROR("ComputeGraph: failed to allocate " + std::to_string(buf_size) +
                      " bytes for " + device_name(dev) + " backend");
            return false;
        }

        // Fill in buffer pointers for all nodes on this device
        for (const auto& [node_idx, orig_offset] : allocs) {
            if (node_buffer_map_[node_idx].offset == SIZE_MAX) continue;
            node_buffer_map_[node_idx].buffer = buf.get();
        }

        graph_buffers_[dev] = std::move(buf);
    }

    if (!graph_buffers_.empty()) {
        LOG_INFO("ComputeGraph: per-backend buffers allocated across " +
                 std::to_string(graph_buffers_.size()) + " backends");
    }

    graph_allocated_ = true;
    return true;
}

void ComputeGraph::release_graph() {
    graph_buffers_.clear();
    node_buffer_map_.clear();
    planner_.reset();
    graph_allocated_ = false;
}

TensorPtr ComputeGraph::execute(cudaStream_t stream) {
    std::vector<int> ref_count(nodes_.size(), 0);
    for (const auto& node : nodes_) {
        for (int idx : node.input_indices) {
            if (idx < 0) {
                int node_idx = -idx - 1;
                if (node_idx >= 0 && node_idx < static_cast<int>(nodes_.size())) {
                    ref_count[node_idx]++;
                }
            }
        }
    }

    // Auto-allocate graph buffer if planner is configured
    if (!graph_allocated_) {
        allocate_graph();
    }

#ifdef USE_CUDA
    // Phase 11-B0: size the event pool once (lazily) before the node loop.
    if (node_gpu_time_enabled() && stream == 0)
        node_gpu_events_ensure(static_cast<int>(nodes_.size()));
#endif

    if (trace_dtype_enabled())
        dtype_trace_.clear();

    // Apply scheduling plan on every execute (handles reset + re-execute)
    if (schedule_ && schedule_->valid) {
        int n_plan = static_cast<int>(nodes_.size());
        for (int i = 0; i < n_plan && i < static_cast<int>(schedule_->node_to_device.size()); ++i) {
            int dev_idx = schedule_->node_to_device[i];
            if (dev_idx >= 0 && dev_idx < static_cast<int>(schedule_->devices.size())) {
                nodes_[i].device = schedule_->devices[dev_idx].type;
            }
        }
    }

    // 6-A-fix: insert_copy_nodes() appends cross-device copy nodes at the END of the
    // node list and rewires their consumers to reference them. Linear index order is
    // then no longer topological: a consumer at index i can depend on a copy node at
    // index > i, which has not executed yet when the consumer resolves its inputs
    // (null deref at resolved_inputs[0]->dtype()). Detect forward references and, if
    // present, execute in topological order instead. Nodes are NOT moved (external
    // index users like start_pos_slots_ stay valid); only the iteration order changes.
    std::vector<int> exec_order(static_cast<int>(nodes_.size()));
    {
        bool forward_ref = false;
        for (int i = 0; i < static_cast<int>(nodes_.size()) && !forward_ref; ++i) {
            for (int idx : nodes_[i].input_indices) {
                if (idx < 0 && (-idx - 1) > i) {
                    forward_ref = true;
                    break;
                }
            }
        }
        if (!forward_ref) {
            for (int i = 0; i < static_cast<int>(nodes_.size()); ++i)
                exec_order[i] = i;
        } else {
            // Kahn's algorithm; stable (index-ascending) among ready nodes.
            std::vector<int> indegree(static_cast<int>(nodes_.size()), 0);
            std::vector<std::vector<int>> consumers(static_cast<int>(nodes_.size()));
            for (int i = 0; i < static_cast<int>(nodes_.size()); ++i) {
                for (int idx : nodes_[i].input_indices) {
                    if (idx < 0) {
                        int p = -idx - 1;
                        if (p >= 0 && p < static_cast<int>(nodes_.size())) {
                            indegree[i]++;
                            consumers[p].push_back(i);
                        }
                    }
                }
            }
            std::vector<int> ready;
            for (int i = 0; i < static_cast<int>(nodes_.size()); ++i)
                if (indegree[i] == 0)
                    ready.push_back(i);
            size_t head = 0;
            int out = 0;
            while (head < ready.size()) {
                int i = ready[head++];
                exec_order[out++] = i;
                for (int c : consumers[i])
                    if (--indegree[c] == 0)
                        ready.push_back(c);
            }
            // Cycle/unreachable fallback: fill remaining nodes in index order
            // (should never happen for a DAG; defensive only).
            if (out < static_cast<int>(nodes_.size())) {
                std::vector<char> placed(static_cast<int>(nodes_.size()), 0);
                for (int k = 0; k < out; ++k)
                    placed[exec_order[k]] = 1;
                for (int i = 0; i < static_cast<int>(nodes_.size()); ++i)
                    if (!placed[i])
                        exec_order[out++] = i;
            }
        }
    }

    for (int i : exec_order) {
        auto& node = nodes_[i];
        bool use_dst = false;

        if (node.op_type == OpType::NONE && !node.compute_fn)
            continue;
        if (node.op_type == OpType::CUSTOM && !node.compute_fn)
            continue;

        const bool nht = node_host_time_enabled();
        const bool ngt = node_gpu_time_enabled() && stream == 0;
        std::chrono::steady_clock::time_point t_n0;
        if (nht) t_n0 = std::chrono::steady_clock::now();
#ifdef USE_CUDA
        if (ngt) cudaEventRecord(node_gpu_ev_a()[i], stream);
#endif

        node.resolved_inputs.clear();

        for (int idx : node.input_indices) {
            TensorPtr input_tensor;
            if (idx >= 0 && idx < static_cast<int>(inputs_.size())) {
                input_tensor = inputs_[idx];
            } else {
                int node_idx = -idx - 1;
                if (node_idx >= 0 && node_idx < static_cast<int>(nodes_.size())) {
                    input_tensor = nodes_[node_idx].output;
                }
            }

            if (auto_transfer_ && input_tensor) {
                input_tensor = ensure_device(input_tensor, node.device);
            }

            node.resolved_inputs.push_back(input_tensor);
        }

        {
            static const bool trace = (std::getenv("FORGE_NODE_TRACE") != nullptr);
            if (trace) {
                std::string ptrs;
                for (auto& t : node.resolved_inputs)
                    ptrs += " " + (t ? std::to_string(reinterpret_cast<uintptr_t>(t->data())) : std::string("NULL"));
                std::string idxs;
                for (int idx : node.input_indices)
                    idxs += " " + std::to_string(idx);
                fprintf(stderr, "[node %d] %s op=%d inputs=%zu idxs=[%s ] ptrs=[%s ]\n", i,
                        node.name.c_str(), static_cast<int>(node.op_type),
                        node.resolved_inputs.size(), idxs.c_str(), ptrs.c_str());
            }
        }

        // Execute
        if (node.compute_fn) {
            node.output = node.compute_fn(node.resolved_inputs);
            if (node_trace_env_enabled())
                fprintf(stderr, "[node %d done] fn\n", i);
        } else if (node.op_type != OpType::NONE) {
            // Phase 3: prefer dst injection when a dst kernel is registered
            bool has_dst = OpDispatch::instance().has_dst_kernel(node.op_type, node.device);
            const PlannedAllocation* alloc =
                (has_dst && planner_) ? planner_->get_allocation(i) : nullptr;

            // Phase 3: per-backend buffer lookup
            NodeBufferMapping* buf_map = nullptr;
            if (i < static_cast<int>(node_buffer_map_.size()) && node_buffer_map_[i].buffer) {
                buf_map = &node_buffer_map_[i];
            }

            // 6-A-6.3: dst injection must NOT silently materialize FP32. A few dst kernels are
            // FP32-only (ROPE); routing an FP16 chain through them would mis-cast the
            // buffer and run FP32 kernels. We only inject when the dst kernel can emit the
            // right dtype: either FP32 inputs, or an FP16-capable dst op (6-A-2..6-A-8.0:
            // RMS_NORM / SILU / ADD / MUL).
            // 6-B-1: same rule extended to BF16 -- a BF16 input must never be
            // injected into an FP32-only dst kernel (which would read it as
            // float*); the dst kernel itself throws loudly as the second line
            // of defense.
            // 6-B-2: RMS_NORM is retired from require_no_bf16 (real BF16 dst
            // branch in rms_norm_kernel_dst), so a BF16 input may be injected
            // for RMS_NORM only. Every other op keeps the 6-B-1 block.
            // 6-B-3: SILU joins the retired set (real BF16 dst branch in
            // silu_kernel_dst). GELU / GELU_TANH have no dst kernels (legacy
            // path via ops::gelu / ops::gelu_tanh), so no gate change for them.
            // 6-B-5: ADD + MUL join the retired set (real BF16 dst branches
            // above) -- the residual-add and scale nodes of BF16 graphs.
            bool inputs_fp16 = !node.resolved_inputs.empty() &&
                               node.resolved_inputs[0]->dtype() == DataType::FP16;
            bool inputs_bf16 = !node.resolved_inputs.empty() &&
                               node.resolved_inputs[0]->dtype() == DataType::BF16;
            // 6-C-2: FP8 joins -- RMS_NORM only (real FP8 dst branch in
            // rms_norm_kernel_dst); every other op keeps FP8 out of dst.
            bool inputs_fp8 = !node.resolved_inputs.empty() &&
                              node.resolved_inputs[0]->dtype() == DataType::FP8_E4M3;
            bool dst_fp16_capable =
                (node.op_type == OpType::RMS_NORM || node.op_type == OpType::SILU ||
                 node.op_type == OpType::ADD || node.op_type == OpType::MUL);
            bool dst_bf16_capable = (node.op_type == OpType::RMS_NORM ||
                                     node.op_type == OpType::SILU || node.op_type == OpType::ADD ||
                                     node.op_type == OpType::MUL);
            bool dst_fp8_capable =
                (node.op_type == OpType::RMS_NORM || node.op_type == OpType::SILU);
            use_dst = has_dst && alloc && alloc->size > 0 && buf_map &&
                      (!inputs_fp16 || dst_fp16_capable) &&
                      (!inputs_bf16 || dst_bf16_capable) &&
                      (!inputs_fp8 || dst_fp8_capable);

            // DEBUG (set FORGE_NO_DST=1): disable dst injection to test whether the
            // illegal-access crash is caused by under-sized pre-allocated dst buffers.
            // FORGE_NO_MATMUL_DST / FORGE_NO_ATTN_DST: disable just the Phase 11
            // kernels, for A/B against the legacy allocate + copy path.
            {
                static const bool no_dst = (std::getenv("FORGE_NO_DST") != nullptr);
                static const bool no_matmul_dst =
                    (std::getenv("FORGE_NO_MATMUL_DST") != nullptr);
                static const bool no_attn_dst = (std::getenv("FORGE_NO_ATTN_DST") != nullptr);
                if (no_dst)
                    use_dst = false;
                if (no_matmul_dst && node.op_type == OpType::MUL_MAT_TRANSB)
                    use_dst = false;
                if (no_attn_dst && node.op_type == OpType::FLASH_ATTN_GQA)
                    use_dst = false;
            }

            if (use_dst) {
                // Construct dst view into the pre-allocated per-backend buffer, with the
                // operator's REAL output dtype (storage-preserving: follows the input dtype,
                // never forced to FP32).
                void* planned_ptr =
                    static_cast<char*>(buf_map->buffer->data()) + buf_map->offset;
                DeviceType buf_dev = buf_map->buffer->device();
                DataType out_dtype = infer_output_dtype(node.op_type, node.resolved_inputs);
                // Phase 11: prefer the planner's propagated OUTPUT shape.
                // The old "output shape == first input shape" rule is wrong for
                // MUL_MAT_TRANSB ([M,K] -> [M,N]) and would hand every consumer
                // a mis-shaped view of the dst buffer.
                const std::vector<int64_t>* out_shape = planner_->node_output_shape(i);
                if (!out_shape)
                    out_shape = &node.resolved_inputs[0]->shape();
                auto dst = std::make_shared<Tensor>(
                    Tensor::from_buffer(planned_ptr, out_dtype, *out_shape, buf_dev, false));
                OpDispatch::instance().execute_dst(node.op_type, node.device, node.resolved_inputs,
                                                   dst, node.op_params, stream);
                node.output = dst;
            } else {
                // Legacy path: execute (allocates internally), then copy to graph buffer
                node.output = OpDispatch::instance().execute(node.op_type, node.device,
                                                             node.resolved_inputs, node.op_params,
                                                             stream);

                // Copy to pre-allocated per-backend buffer and free temp memory
                if (node.output && buf_map) {
                    const PlannedAllocation* legacy_alloc = planner_->get_allocation(i);
                    if (legacy_alloc && legacy_alloc->size > 0) {
                        void* planned_ptr =
                            static_cast<char*>(buf_map->buffer->data()) + buf_map->offset;
                        size_t copy_size = std::min(node.output->nbytes(), legacy_alloc->size);

                        if (copy_size > 0 && planned_ptr != node.output->data()) {
                            if (node.output->device() == DeviceType::CPU) {
                                std::memcpy(planned_ptr, node.output->data(), copy_size);
                            }
#ifdef USE_CUDA
                            else if (node.output->device() == DeviceType::CUDA) {
                                // 6-A-6.4: D2D copy on the execution stream so
                                // stream capture records it (was: legacy stream).
                                cudaMemcpyAsync(planned_ptr, node.output->data(), copy_size,
                                                cudaMemcpyDeviceToDevice, stream);
                            }
#endif
                            void* old_data = node.output->replace_data(planned_ptr, copy_size);
                            if (old_data) {
                                if (node.output->device() == DeviceType::CPU) {
                                    host_mem::deallocate(old_data);
                                }
#ifdef USE_CUDA
                                else {
                                    cuda_mem::deallocate(old_data);
                                }
#endif
                            }
                        }
                    }
                }
            }
            if (node_trace_env_enabled())
                fprintf(stderr, "[node %d done] dispatch\n", i);
        }

#ifdef USE_CUDA
        if (ngt) cudaEventRecord(node_gpu_ev_b()[i], stream);
#endif
        if (nht) {
            auto t_n1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t_n1 - t_n0).count();
            std::string key = node.name;
            key += node.compute_fn ? " [closure]"
                                   : (use_dst ? " [dst]" : " [legacy]");
            auto& st = node_host_stats()[key];
            st.ms += ms;
            st.count += 1;
        }

        // Track peak memory
        if (node.output) {
            peak_memory_ += node.output->nbytes();
        }

        // DEBUG (set FORGE_GRAPH_SYNCEACH=1): per-node CUDA sync + error check to
        // localize illegal-memory-access / OOB kernels in the GraphRuntime path.
        {
            static const bool dbg_sync =
                (std::getenv("FORGE_GRAPH_SYNCEACH") != nullptr);
            if (dbg_sync && node.device == DeviceType::CUDA) {
#ifdef USE_CUDA
                static bool reported = false;
                cudaError_t e = cudaStreamSynchronize(stream);
                if (e != cudaSuccess && !reported) {
                    reported = true;
                    LOG_ERROR("GraphRuntime: first CUDA error at node " + std::to_string(i) +
                              " (" + node.name + ") — prior kernel likely OOB. " +
                              cudaGetErrorString(e));
                }
#endif
            }
        }

        // Phase 6-A-6: record dtype flow (catches silent FP16 -> FP32 materialization)
        if (trace_dtype_enabled()) {
            DTypeTraceRecord rec;
            rec.name = node.name;
            rec.device = node.device;
            rec.dst_injected = use_dst;
            rec.output_dtype = node.output
                                   ? node.output->dtype()
                                   : infer_output_dtype(node.op_type, node.resolved_inputs);
            for (auto& t : node.resolved_inputs)
                rec.input_dtypes.push_back(t ? t->dtype() : DataType::FP32);
            dtype_trace_.push_back(std::move(rec));
        }

        // Release intermediates
        if (release_intermediates_) {
            for (int idx : node.input_indices) {
                if (idx < 0) {
                    int dep_idx = -idx - 1;
                    ref_count[dep_idx]--;
                    // Topological exec order guarantees the dep already ran when its
                    // last consumer finishes (no index-order assumption here).
                    if (ref_count[dep_idx] == 0) {
                        nodes_[dep_idx].output.reset();
                        nodes_[dep_idx].resolved_inputs.clear();
                    }
                }
            }
        }
        if (node_trace_env_enabled())
            fprintf(stderr, "[node %d done] release\n", i);
    }
    if (node_trace_env_enabled())
        fprintf(stderr, "[execute] loop finished, returning last_output\n");

    // Phase 11-A: dump the per-node host-cost profile for the first few
    // executions only (one decode step == one execution; printing every token
    // would flood stderr and perturb the measurement).
    if (node_host_time_enabled()) {
        int& n = node_host_exec_count();
        ++n;
        if (n <= 4)
            node_host_report(static_cast<int>(nodes_.size()));
        else
            node_host_stats().clear();
    }

    // Phase 11-B0: per-node GPU time. One sync at the very end, then all
    // elapsed times are read at once (never sync per node).
    if (node_gpu_time_enabled() && stream == 0) {
#ifdef USE_CUDA
        int& n = node_gpu_exec_count();
        ++n;
        cudaStreamSynchronize(stream);
        auto& a = node_gpu_ev_a();
        auto& b = node_gpu_ev_b();
        for (int i = 0; i < static_cast<int>(nodes_.size()); ++i) {
            const auto& node = nodes_[i];
            if (!node.compute_fn && node.op_type == OpType::NONE) continue;
            float ms = 0.f;
            if (cudaEventElapsedTime(&ms, a[i], b[i]) != cudaSuccess) continue;
            std::string key = node.name;
            key += node.compute_fn ? " [closure]" : (node.output ? " [op]" : " [op]");
            auto& st = node_gpu_stats()[key];
            st.ms += ms;
            st.count += 1;
        }
        if (n <= 4) node_gpu_report(static_cast<int>(nodes_.size()), "graph");
        else node_gpu_stats().clear();
#endif
    }

    return last_output();
}

TensorPtr ComputeGraph::execute_node(int node_idx, cudaStream_t stream) {
    if (node_idx < 0 || node_idx >= static_cast<int>(nodes_.size()))
        return nullptr;

    auto& node = nodes_[node_idx];
    node.resolved_inputs.clear();

    for (int idx : node.input_indices) {
        if (idx >= 0 && idx < static_cast<int>(inputs_.size())) {
            auto input_tensor = inputs_[idx];
            if (auto_transfer_ && input_tensor) {
                input_tensor = ensure_device(input_tensor, node.device);
            }
            node.resolved_inputs.push_back(input_tensor);
        } else {
            int dep_idx = -idx - 1;
            if (dep_idx >= 0 && dep_idx < static_cast<int>(nodes_.size())) {
                auto input_tensor = nodes_[dep_idx].output;
                if (auto_transfer_ && input_tensor) {
                    input_tensor = ensure_device(input_tensor, node.device);
                }
                node.resolved_inputs.push_back(input_tensor);
            }
        }
    }

    if (node.compute_fn) {
        node.output = node.compute_fn(node.resolved_inputs);
    } else if (node.op_type != OpType::NONE) {
        node.output = OpDispatch::instance().execute(node.op_type, node.device,
                                                     node.resolved_inputs, node.op_params, stream);
    }

    return node.output;
}

void ComputeGraph::reset() {
    for (auto& node : nodes_) {
        node.output.reset();
        node.resolved_inputs.clear();
    }
}

TensorPtr ComputeGraph::get_output(int node_idx) const {
    if (node_idx < 0 || node_idx >= static_cast<int>(nodes_.size()))
        return nullptr;
    return nodes_[node_idx].output;
}

TensorPtr ComputeGraph::last_output() const {
    if (nodes_.empty())
        return nullptr;
    for (int i = static_cast<int>(nodes_.size()) - 1; i >= 0; --i) {
        if (nodes_[i].output)
            return nodes_[i].output;
    }
    return nullptr;
}

void ComputeGraph::set_workspace_backend(std::shared_ptr<Backend> backend) {
    workspace_backend_ = std::move(backend);
}

Backend* ComputeGraph::workspace_backend() {
    return workspace_backend_ ? workspace_backend_.get() : nullptr;
}

int ComputeGraph::insert_copy_nodes() {
    int n = static_cast<int>(nodes_.size());
    if (n == 0) return 0;

    // Collect all cross-device edges: (producer_idx, consumer_idx, input_slot)
    struct CrossDevEdge {
        int producer;
        int consumer;
        int input_slot;
    };
    std::vector<CrossDevEdge> edges;

    for (int i = 0; i < n; ++i) {
        for (size_t j = 0; j < nodes_[i].input_indices.size(); ++j) {
            int ref = nodes_[i].input_indices[j];
            if (ref >= 0) continue;  // graph input
            int prod = -ref - 1;
            if (prod < 0 || prod >= n) continue;
            if (nodes_[prod].device == nodes_[i].device) continue;

            edges.push_back({prod, i, static_cast<int>(j)});
        }
    }

    if (edges.empty()) return 0;

    // Process in reverse consumer order so indices stay valid
    std::sort(edges.begin(), edges.end(),
              [](const CrossDevEdge& a, const CrossDevEdge& b) {
                  return a.consumer > b.consumer;
              });

    int inserted = 0;
    for (const auto& e : edges) {
        DeviceType dst_dev = nodes_[e.consumer].device;
        int copy_idx = add_node(
            "copy_device",
            "copy_device",
            {-(e.producer + 1)},
            [dst_dev](const std::vector<TensorPtr>& inputs) -> TensorPtr {
                auto src = inputs[0];
                auto dst = std::make_shared<Tensor>(src->dtype(), src->shape(), dst_dev);
                dst->copy_from(*src);
                return dst;
            },
            dst_dev  // COPY node runs on the destination (consumer's) device
        );

        // Reroute the consumer to read from the copy node instead
        nodes_[e.consumer].input_indices[e.input_slot] = -(copy_idx + 1);
        inserted++;
    }

    if (inserted > 0) {
        LOG_INFO("ComputeGraph: inserted " + std::to_string(inserted) +
                 " cross-device copy nodes (auto_transfer disabled)");
        auto_transfer_ = false;  // copies are now explicit graph nodes
    }

    return inserted;
}

void ComputeGraph::apply_schedule(const SchedulingPlan& plan) {
    if (!plan.valid)
        return;
    schedule_ = std::make_unique<SchedulingPlan>(plan);

    // Override each node's device based on the plan
    int n_nodes = static_cast<int>(nodes_.size());
    int n_plan = static_cast<int>(plan.node_to_device.size());
    for (int i = 0; i < n_nodes && i < n_plan; ++i) {
        int dev_idx = plan.node_to_device[i];
        if (dev_idx >= 0 && dev_idx < static_cast<int>(plan.devices.size())) {
            nodes_[i].device = plan.devices[dev_idx].type;
        }
    }
}

int ComputeGraph::optimize_fusion() {
    int fused_count = 0;
    for (int i = 0; i < static_cast<int>(nodes_.size()) - 1; ++i) {
        auto& curr = nodes_[i];
        auto& next = nodes_[i + 1];

        // Pattern: rms_norm followed by matmul_transB
        bool curr_is_norm = (curr.op_type == OpType::RMS_NORM) ||
                            (curr.op_type == OpType::CUSTOM && curr.compute_fn != nullptr);
        bool next_is_matmul = (next.op_type == OpType::MUL_MAT_TRANSB) ||
                              (next.op_type == OpType::CUSTOM && next.compute_fn != nullptr);

        // For string-based ops, check the name heuristic
        if (curr.op_type == OpType::CUSTOM && curr.compute_fn) {
            curr_is_norm = (curr.name.find("rms_norm") != std::string::npos ||
                            curr.name.find("norm") != std::string::npos);
        }
        if (next.op_type == OpType::CUSTOM && next.compute_fn) {
            next_is_matmul = (next.name.find("matmul") != std::string::npos ||
                              next.name.find("proj") != std::string::npos);
        }

        if (curr_is_norm && next_is_matmul) {
            // Check that next's only input is curr's output
            if (next.input_indices.size() >= 1 && next.input_indices[0] == (-i - 1)) {
                // Fuse: create a combined compute function
                auto norm_fn = curr.compute_fn;
                auto matmul_fn = next.compute_fn;

                if (norm_fn && matmul_fn) {
                    next.compute_fn =
                        [norm_fn, matmul_fn](const std::vector<TensorPtr>& inputs) -> TensorPtr {
                        auto normed = norm_fn(inputs);
                        return matmul_fn({normed});
                    };
                }

                // Update next's inputs to point to curr's inputs
                next.input_indices = curr.input_indices;
                next.name = curr.name + "+" + next.name;
                next.op_type = OpType::CUSTOM;

                // Mark curr as no-op
                curr.compute_fn = nullptr;
                curr.op_type = OpType::NONE;

                fused_count++;
            }
        }
    }

    if (fused_count > 0) {
        LOG_INFO("ComputeGraph: fused " + std::to_string(fused_count) + " op groups");
    }

    return fused_count;
}

GraphBuilder& GraphBuilder::input(const TensorPtr& tensor) {
    inputs_.push_back(tensor);
    return *this;
}

GraphBuilder& GraphBuilder::op(const std::string& name, const std::string& op_type_str,
                               const std::vector<int>& deps,
                               std::function<TensorPtr(const std::vector<TensorPtr>&)> fn) {
    PendingNode node;
    node.name = name;
    node.op_type_str = op_type_str;
    node.input_indices = deps;
    node.compute_fn = std::move(fn);
    pending_nodes_.push_back(std::move(node));
    return *this;
}

std::unique_ptr<ComputeGraph> GraphBuilder::build() {
    auto graph = std::make_unique<ComputeGraph>();

    for (auto& input : inputs_) {
        graph->add_input(input);
    }

    for (auto& node : pending_nodes_) {
        graph->add_node(node.name, node.op_type_str, node.input_indices,
                        std::move(node.compute_fn));
    }

    return graph;
}

}  // namespace forge
