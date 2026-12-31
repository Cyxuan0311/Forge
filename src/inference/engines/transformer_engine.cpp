#include "forge/engines/transformer_engine.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "cpu/simd.h"
#include "forge/backend.h"
#include "forge/backend_scheduler.h"
#include "forge/context.h"
#include "forge/cuda_kernels.h"
#include "forge/inference/graph/batch_graph_hooks.h"
#include "forge/inference_batch.h"
#include "forge/kernel_selector.h"
#include "forge/kv_memory.h"
#include "forge/kv_sizing.h"
#include "forge/logger.h"
#include "forge/operators.h"
#include "forge/perf_profiler.h"

#ifdef USE_CUDA
using forge::SyncScopeTimer;
#endif
#include <cstdio>

#include "forge/inference/tensor_device_utils.h"
#include "forge/quant_traits.h"

#ifdef USE_CUDA
#    include <cuda_runtime.h>
#endif

#include "cpu/common/thread_pool.h"

namespace forge {

namespace {

// Size of a file in bytes, or 0 if it cannot be determined. Used to reserve VRAM
// for a draft model before the GGUF is parsed: the file size is an upper bound on
// its weight bytes (it also covers the metadata and padding), which is the safe
// direction for a reservation.
size_t file_size_bytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f)
        return 0;
    const std::streamoff end = f.tellg();
    if (end <= 0)
        return 0;
    return static_cast<size_t>(end);
}

// Available host RAM in bytes (Linux: /proc/meminfo "MemAvailable").
// Returns 0 when it cannot be determined, so callers fall back rather than
// guess -- a wrong guess means either a needlessly short context or an OOM
// kill of the whole process.
size_t available_system_memory_bytes() {
#if defined(__linux__)
    std::ifstream in("/proc/meminfo");
    if (!in)
        return 0;
    std::string key;
    unsigned long long kb = 0;
    std::string unit;
    while (in >> key >> kb >> unit) {
        if (key == "MemAvailable:")
            return static_cast<size_t>(kb) * 1024ull;
        std::string rest;
        std::getline(in, rest);  // consume the remainder of this line
    }
    return 0;
#else
    return 0;
#endif
}

}  // namespace

TransformerEngine::TransformerEngine(Model& model, InferenceContext& ctx)
    : model_(model),
      ctx_(ctx),
      plan_(build_execution_plan(model.config().arch_type, model.config())),
      memory_(ctx.memory()),
      kv_cache_(*ctx.memory().kv()),
      kv_memory_(std::make_unique<KVMemory>(*ctx.memory().kv(), ctx.params().kv_storage_mode)) {
    LOG_INFO("Execution plan: " + plan_.plan_id());
    graph_runtime_.set_builder(plan_.graph_builder);
    graph_runtime_.set_kv_memory(kv_memory_.get());
    graph_runtime_.set_engine(this);
}

void TransformerEngine::reset() {
    kv_cache_.reset();
    if (kv_memory_) {
        kv_memory_->storage().reset();
    }
    layer_hiddens_.clear();
    set_kv_cache_initialized(false);
    // 仅使 CUDA Graph 捕获失效; CPU 计算图(含独立缓存的 decode 图)保留, 跨
    // reset_kv_cache 复用, 避免每轮首 decode token 重建图(一次性 1757ms 级别开销)。
    // 注意: 图节点只持有 KVCache& / recurrent& 引用, reset 仅清空其内容而不释放对象,
    // 因此复用是安全的。
    graph_runtime_.invalidate_cuda_graph();
}

TensorPtr TransformerEngine::take_layer_hiddens(const std::vector<int>& layers) {
    if (layer_hiddens_.empty()) {
        return nullptr;
    }
    // Gather the requested layers and concatenate them along the hidden dimension.
    //
    // On CUDA this is done on the device. It used to copy every layer to the host,
    // concatenate there, and let the drafter copy the result straight back: a round
    // trip whose only lasting effect was the two synchronous pageable copies in it.
    // A synchronous pageable cudaMemcpy drains the stream first, so the cost was not
    // the bytes (tens of KB) but the wait for every kernel already queued -- which
    // is why this showed up as ~7 ms of host time per draft round on MiniCPM5-2.6B-
    // DSpark, in a function whose own GPU work measures ~0.2 ms. Copying each layer
    // into its column block with cudaMemcpy2DAsync keeps it on the device and turns
    // the wait back into ordinary queueing.
    //
    // Layers are assumed to share a device, which they do whenever the target runs
    // on one; a mixed set falls back to the host path rather than trying a peer copy.
    //
    // Indices follow the vLLM aux-hidden-state convention: 0 is the embedding and
    // k is the output of layer k, so the vector holds num_layers + 1 entries and a
    // request for the last layer is in range.
    std::vector<TensorPtr> selected;
    selected.reserve(layers.size());
    for (int li : layers) {
        if (li < 0 || li >= static_cast<int>(layer_hiddens_.size()) || !layer_hiddens_[li]) {
            LOG_WARN("take_layer_hiddens: layer " + std::to_string(li) + " unavailable (" +
                     std::to_string(layer_hiddens_.size()) + " captured)");
            continue;
        }
        selected.push_back(layer_hiddens_[li]);
    }
    if (selected.empty()) {
        return nullptr;
    }
    const int64_t seq = selected[0]->shape()[0];
    int64_t total_hidden = 0;
    bool one_device = true;
    for (auto& t : selected) {
        total_hidden += t->shape()[1];
        if (t->device() != selected[0]->device())
            one_device = false;
    }

#ifdef USE_CUDA
    if (one_device && selected[0]->device() == DeviceType::CUDA) {
        auto out = std::make_shared<Tensor>(
            selected[0]->dtype(), std::vector<int64_t>{seq, total_hidden}, DeviceType::CUDA);
        const size_t elem = out->nbytes() / out->numel();  // bytes per element
        auto* dst = static_cast<uint8_t*>(out->data());
        int64_t col = 0;
        bool ok = true;
        for (auto& t : selected) {
            const int64_t H = t->shape()[1];
            // Column block: H elements per row into a destination whose rows are
            // total_hidden wide, so dpitch is the full row and spitch the source row.
            const cudaError_t err = cudaMemcpy2DAsync(
                dst + static_cast<size_t>(col) * elem, static_cast<size_t>(total_hidden) * elem,
                static_cast<const void*>(t->data()), static_cast<size_t>(H) * elem,
                static_cast<size_t>(H) * elem, static_cast<size_t>(seq), cudaMemcpyDeviceToDevice,
                /*stream=*/0);
            if (err != cudaSuccess) {
                LOG_WARN("take_layer_hiddens: cudaMemcpy2DAsync failed (" +
                         std::string(cudaGetErrorString(err)) + "), falling back to the host path");
                ok = false;
                break;
            }
            col += H;
        }
        if (ok)
            return out;
    }
#endif

    // Host path: normalize every layer to the CPU and concatenate there.
    std::vector<TensorPtr> on_host;
    on_host.reserve(selected.size());
    for (auto& t : selected) {
        if (t->device() == DeviceType::CPU) {
            on_host.push_back(t);
            continue;
        }
        auto cpu = std::make_shared<Tensor>(t->dtype(), t->shape(), DeviceType::CPU);
        cpu->copy_from(*t);
        on_host.push_back(std::move(cpu));
    }
    auto out = std::make_shared<Tensor>(on_host[0]->dtype(),
                                        std::vector<int64_t>{seq, total_hidden}, DeviceType::CPU);
    const size_t elem = out->nbytes() / out->numel();  // bytes per element
    uint8_t* dst = static_cast<uint8_t*>(out->data());
    int64_t col = 0;
    for (auto& t : on_host) {
        const uint8_t* src = static_cast<const uint8_t*>(t->data());
        const int64_t H = t->shape()[1];
        const size_t row_bytes = static_cast<size_t>(H) * elem;
        for (int64_t r = 0; r < seq; ++r) {
            std::memcpy(dst + (r * total_hidden + col) * elem, src + r * row_bytes, row_bytes);
        }
        col += H;
    }
    return out;
}

void TransformerEngine::set_gpu_layers(int gpu_layers) {
    if (gpu_layers < 0) {
        // 负值 (-1=auto/all) 必须走空 per_dev 分支: 双参版本的 per-GPU 分配用
        // min(per_dev[i], remaining) 计算层数, 负数会得到 0 层, 导致 layer_devices_
        // 全部落回 CPU 并把已加载到 GPU 的权重逐个搬回 (361 条 WARN 刷屏)。
        set_gpu_layers(gpu_layers, {});
    } else {
        // Default: all layers on GPU 0
        std::vector<int> per_dev = {gpu_layers};
        set_gpu_layers(gpu_layers, per_dev);
    }
}

void TransformerEngine::set_gpu_layers(int gpu_layers, const std::vector<int>& gpu_layers_per_dev) {
    graph_runtime_.invalidate();
    gpu_layers_ = gpu_layers;
    const auto& cfg = model_.config();
    int num_layers = cfg.num_layers;

    // Build per-layer DeviceTarget vector from per-GPU layer counts.
    // gpu_layers_per_dev[0] = layers on GPU 0, gpu_layers_per_dev[1] = layers on GPU 1, etc.
    // If gpu_layers_per_dev is empty, fall back to single-GPU behavior (all on GPU 0).
    int requested_total = 0;
    if (gpu_layers_per_dev.empty()) {
        requested_total = (gpu_layers_ < 0) ? num_layers : std::min(gpu_layers_, num_layers);
    } else {
        for (int n : gpu_layers_per_dev)
            requested_total += n;
        if (gpu_layers_ < 0)
            requested_total = num_layers;
    }

    layer_devices_.assign(num_layers, DeviceTarget::cpu());
    int placed = 0;
    if (gpu_layers_per_dev.empty()) {
        for (int i = 0; i < requested_total && i < num_layers; ++i) {
            layer_devices_[i] = DeviceTarget::cuda(0);
            ++placed;
        }
    } else {
        int offset = 0;
        for (size_t dev_id = 0; dev_id < gpu_layers_per_dev.size() && placed < requested_total;
             ++dev_id) {
            int n = std::min(gpu_layers_per_dev[dev_id], requested_total - placed);
            for (int i = 0; i < n && offset < num_layers; ++i, ++offset, ++placed) {
                layer_devices_[offset] = DeviceTarget::cuda(static_cast<int>(dev_id));
            }
        }
    }

    // Phase P0: expose per-(layer, expert) placement. MoE layers get an
    // [n_expert] device vector seeded from the layer device; set_expert_placement()
    // can later override individual experts. Default = inherits layer device,
    // so current behavior is unchanged.
    if (!expert_devices_.empty())
        expert_devices_.clear();
    expert_devices_.resize(num_layers);
    for (int i = 0; i < num_layers; ++i) {
        auto gate_exps = weights_.layers[i].ffn_gate_exps();
        if (gate_exps && gate_exps->shape().size() == 3) {
            const int n_expert = static_cast<int>(gate_exps->shape()[2]);
            if (n_expert > 0)
                expert_devices_[i].assign(n_expert, layer_devices_[i]);
        }
    }

    // Validation mode: weights are already placed during loading.
    DeviceType first_dev = layer_device(0);
    auto token_emb = model_.weights().get("token_embedding");
    if (token_emb && token_emb->device() != first_dev) {
        if (!ctx_.params().offload_embedding && first_dev == DeviceType::CUDA &&
            token_emb->device() == DeviceType::CPU) {
            LOG_INFO("set_gpu_layers: token_embedding kept on CPU (offload_embedding=false)");
        } else {
            LOG_WARN("set_gpu_layers: token_embedding is on " +
                     std::to_string(static_cast<int>(token_emb->device())) + " but expected " +
                     std::to_string(static_cast<int>(first_dev)) +
                     ". Moving to target device (legacy loading path).");
            token_emb->to_device(first_dev);
        }
    }

    // Validate + repair layer weights
    for (int i = 0; i < num_layers; ++i) {
        DeviceType expected_type = layer_devices_[i].type;
        auto& lw = weights_.layers[i];
        for (auto& [name, tensor] : lw.weights) {
            if (!tensor || tensor->device() == expected_type)
                continue;
            // P2: with expert paging enabled, deliberately keep the monolithic
            // 3D expert tensors on the host. Only individually paged experts are
            // uploaded (by ensure_resident), so expert VRAM tracks the routed
            // working set instead of the whole expert pool. Without this the 3D
            // tensor would occupy VRAM in full and paging could never save any.
            const bool is_expert_3d = tensor->shape().size() == 3 &&
                                      (name == "ffn_gate_exps" || name == "ffn_up_exps" ||
                                       name == "ffn_down_exps" || name == "ffn_gate_up_exps");
            if (expert_paging_enabled_ && is_expert_3d)
                continue;

            LOG_WARN("set_gpu_layers: layer " + std::to_string(i) + " weight '" + name +
                     "' is on device " + std::to_string(static_cast<int>(tensor->device())) +
                     " but expected " + std::to_string(static_cast<int>(expected_type)) +
                     ". Moving to target device (legacy loading path).");
            tensor->to_device(expected_type);
        }
    }

    DeviceType last_dev = layer_devices_[num_layers - 1].type;
    auto out_w = weights_.output_weight;
    if (out_w && out_w->device() != last_dev) {
        LOG_WARN("set_gpu_layers: output_weight is on " +
                 std::to_string(static_cast<int>(out_w->device())) + " but expected " +
                 std::to_string(static_cast<int>(last_dev)) +
                 ". Moving to target device (legacy loading path).");
    }

    weights_.move_output_weights(last_dev);

    // Optional lm_head offload for partial-offload dense models with a CUDA
    // quantized-head kernel. output_norm stays on the layer device; forward()
    // already transfers the normalized hidden to output_weight->device().
    if (ctx_.params().offload_output_head && model_.config().arch_type == "muse-glimmer") {
        auto& head = weights_.output_weight;
        const bool head_kernel_ok =
            head && (head->dtype() == DataType::Q4_0 || head->dtype() == DataType::Q4_K ||
                     head->dtype() == DataType::Q5_K || head->dtype() == DataType::Q6_K);
        if (!head_kernel_ok) {
            LOG_WARN("output head offload ignored: unsupported head dtype for muse-glimmer");
        } else if (head->device() != DeviceType::CUDA) {
            // Tied heads share token_embedding; copying keeps the embedding on CPU.
            if (head == weights_.token_embedding) {
                auto detached =
                    std::make_shared<Tensor>(head->dtype(), head->shape(), DeviceType::CPU);
                detached->copy_from(*head);
                head = detached;
            }
            head->to_device(DeviceType::CUDA);
            if (weights_.output_bias && weights_.output_bias->device() != DeviceType::CUDA)
                weights_.output_bias->to_device(DeviceType::CUDA);
            LOG_INFO("output head offloaded to CUDA");
        }
    }

    // Update KV cache per-layer devices (if already initialized)
    if (kv_cache_initialized()) {
        kv_cache_.set_layer_devices(layer_devices_);
    }

    int num_cuda = 0;
    for (auto d : layer_devices_)
        if (d.is_cuda())
            ++num_cuda;
    LOG_INFO("CPU offload configured: gpu_layers=" + std::to_string(gpu_layers) + "/" +
             std::to_string(num_layers) + ", CUDA layers=" + std::to_string(num_cuda));

    // Phase P1: size the ExpertPageCache for router statistics. MoE layers have
    // 3D expert tensors; dense layers contribute 0 experts and are skipped.
    // The authoritative expert count comes from ModelConfig (tensor expert dim
    // varies by architecture: dim 0 for PhiMoE, dim 2 for Gemma4), so infer the
    // per-layer count from cfg.n_expert rather than the tensor shape directly.
    {
        const ModelConfig& mcfg = model_.config();
        const int cfg_n_expert = mcfg.n_expert > 0 ? mcfg.n_expert : 0;
        std::vector<int> experts_per_layer(num_layers, 0);
        for (int i = 0; i < num_layers; ++i) {
            auto ge = weights_.layers[i].ffn_gate_exps();
            auto geu = weights_.layers[i].ffn_gate_up_exps();
            const bool is_moe =
                (ge && ge->shape().size() == 3) || (geu && geu->shape().size() == 3);
            if (is_moe)
                experts_per_layer[i] = cfg_n_expert;
        }
        expert_page_cache_.resize(num_layers, experts_per_layer);
    }
}

DeviceType TransformerEngine::layer_device(int layer_idx) const {
    if (!layer_devices_.empty() && layer_idx >= 0 &&
        layer_idx < static_cast<int>(layer_devices_.size()))
        return layer_devices_[layer_idx].type;
    if (gpu_layers_ < 0)
        return model_.device();
    if (layer_idx < gpu_layers_)
        return DeviceType::CUDA;
    return DeviceType::CPU;
}

DeviceTarget TransformerEngine::layer_device_target(int layer_idx) const {
    if (!layer_devices_.empty() && layer_idx >= 0 &&
        layer_idx < static_cast<int>(layer_devices_.size()))
        return layer_devices_[layer_idx];
    if (gpu_layers_ < 0)
        return DeviceTarget::cuda(0);
    if (layer_idx < gpu_layers_)
        return DeviceTarget::cuda(0);
    return DeviceTarget::cpu();
}

// ---- Expert-level placement (MoE partial activation) ----

void TransformerEngine::set_expert_placement(int layer, const std::vector<int>& gpu_experts,
                                             int n_expert) {
    set_expert_placement(layer, gpu_experts, n_expert, layer_device_target(layer));
}

void TransformerEngine::set_expert_placement(int layer, const std::vector<int>& gpu_experts,
                                             int n_expert, DeviceTarget fallback) {
    if (layer < 0 || layer >= static_cast<int>(weights_.layers.size()))
        return;
    if (expert_devices_.size() < weights_.layers.size())
        expert_devices_.resize(weights_.layers.size());
    auto& vec = expert_devices_[layer];
    vec.assign(n_expert, fallback);
    for (int e : gpu_experts) {
        if (e >= 0 && e < n_expert)
            vec[e] = DeviceTarget::cuda(0);
    }

    // Whole-layer CPU pinning: release the monolithic 3D expert weights from
    // VRAM. Partial per-expert pinning still needs ExpertPageCache to
    // materialise individual experts, so it only changes routing/residency.
    if (n_expert > 0 && fallback.type == DeviceType::CPU &&
        std::all_of(vec.begin(), vec.end(),
                    [](const DeviceTarget& d) { return d.type == DeviceType::CPU; }))
        move_expert_3d_to_device(layer, DeviceType::CPU);

    int n_gpu = static_cast<int>(std::count_if(
        vec.begin(), vec.end(), [](const DeviceTarget& d) { return d.type == DeviceType::CUDA; }));
    LOG_INFO("set_expert_placement: layer " + std::to_string(layer) + " -> " +
             std::to_string(n_gpu) + "/" + std::to_string(n_expert) + " experts on GPU");
}

void TransformerEngine::move_expert_3d_to_device(int layer, DeviceType dev, bool include_dense) {
    if (layer < 0 || layer >= static_cast<int>(weights_.layers.size()))
        return;
    auto& lw = weights_.layers[layer];
    for (auto& [name, t] : lw.weights) {
        if (!t)
            continue;
        const bool is_3d_expert =
            t->shape().size() == 3 && (name == "ffn_gate_exps" || name == "ffn_up_exps" ||
                                       name == "ffn_down_exps" || name == "ffn_gate_up_exps");
        const bool is_moe_dense = name == "ffn_gate_inp" || name == "ffn_gate_inp_shexp" ||
                                  name == "ffn_gate_shexp" || name == "ffn_up_shexp" ||
                                  name == "ffn_down_shexp";
        // Router and shared expert must follow the CPU MoE path, otherwise
        // Qwen4ExpMoe would mix a CPU token with CUDA weights.
        if (!is_3d_expert && !(include_dense && dev == DeviceType::CPU && is_moe_dense))
            continue;
        if (t->device() == dev)
            continue;
        LOG_INFO("CPU-MoE: moving " + name + " of layer " + std::to_string(layer) + " to CPU");
        t->to_device(dev);
    }
}

DeviceTarget TransformerEngine::expert_device(int layer, int expert) const {
    if (layer >= 0 && layer < static_cast<int>(expert_devices_.size())) {
        const auto& vec = expert_devices_[layer];
        if (expert >= 0 && expert < static_cast<int>(vec.size()))
            return vec[expert];
    }
    return layer_device_target(layer);  // fallback: whole-layer device
}

bool TransformerEngine::expert_source(int layer, std::vector<TensorPtr>& src3d,
                                      std::vector<ExpertSlot>& slots, int& expert_dim) const {
    if (layer < 0 || layer >= static_cast<int>(weights_.layers.size()))
        return false;
    const auto& lw = weights_.layers[layer];

    // Architectures differ: PhiMoE exposes separate ffn_gate/up/down_exps;
    // Gemma4 exposes a combined ffn_gate_up_exps plus ffn_down_exps. Collect
    // whichever 3D expert tensors exist, tagging each with its slot.
    src3d.clear();
    slots.clear();
    auto add = [&](const TensorPtr& t, ExpertSlot s) {
        if (t && t->shape().size() == 3) {
            src3d.push_back(t);
            slots.push_back(s);
        }
    };
    add(lw.ffn_gate_exps(), ExpertSlot::Gate);
    add(lw.ffn_up_exps(), ExpertSlot::Up);
    add(lw.ffn_down_exps(), ExpertSlot::Down);
    add(lw.ffn_gate_up_exps(), ExpertSlot::GateUp);
    if (src3d.empty())
        return false;

    // Which axis indexes experts? Match against the configured expert count; the
    // axis differs by architecture (PhiMoE: 0, Gemma4: 2). If it cannot be
    // determined we refuse rather than guess, and paging stays off for this
    // model (the non-paging path keeps working unchanged).
    const int n_expert = model_.config().n_expert;
    if (n_expert <= 0)
        return false;
    const auto& s = src3d[0]->shape();
    expert_dim = -1;
    for (int d = 0; d < 3; ++d) {
        if (s[d] == n_expert) {
            expert_dim = d;
            break;
        }
    }
    return expert_dim >= 0;
}

void TransformerEngine::set_expert_paging(bool on) {
    expert_paging_enabled_ = on;
}

void TransformerEngine::set_expert_budget_bytes(int64_t b) {
    expert_page_cache_.set_budget_bytes(b);
}

void TransformerEngine::set_expert_slot_bank(bool on, int64_t budget_bytes) {
    if (!on) {
        expert_slot_bank_.configure(false, 0);
        return;
    }
    // These families store experts as raw slabs / squeezed 2-D tensors and do
    // not expose a 2-D per-expert view. Moving their pools would break the
    // specialised kernels without giving the bank any consumer.
    const std::string arch = model_.config().arch_type;
    if (arch == "olala" || arch == "inkling2" || arch == "muse-glimmer" || arch == "flint") {
        LOG_WARN("expert slot bank: unsupported expert layout for arch '" + arch + "'; disabled");
        expert_slot_bank_.configure(false, 0);
        return;
    }
    int moe_layers = 0;
    for (int l = 0; l < static_cast<int>(weights_.layers.size()); ++l) {
        std::vector<TensorPtr> src;
        std::vector<ExpertSlot> sl;
        int dim = 0;
        if (!expert_source(l, src, sl, dim))
            continue;
        // Monolithic pools stay host-resident; only routed slots occupy VRAM.
        move_expert_3d_to_device(l, DeviceType::CPU, /*include_dense=*/false);
        ++moe_layers;
    }
    if (moe_layers == 0) {
        LOG_WARN("expert slot bank: model has no usable 3-D expert tensors; disabled");
        expert_slot_bank_.configure(false, 0);
        return;
    }
    expert_slot_bank_.configure(true, budget_bytes);
    LOG_INFO("expert slot bank enabled: " + std::to_string(moe_layers) +
             " MoE layers, budget=" + std::to_string(budget_bytes) + " B");
}

TensorPtr TransformerEngine::expert_weight_for_compute(int layer, int expert, ExpertSlot slot,
                                                       const TensorPtr& fallback,
                                                       DeviceTarget want) const {
    if (expert_slot_bank_.enabled() && want.is_cuda()) {
        auto w = expert_slot_weight(layer, expert, slot);
        if (!w) {
            // Prefill can route more experts than the bank has slots. Upload the
            // single expert at point of use instead of trusting the bulk sync,
            // so each GEMV sees a CUDA view and LRU evicts only after use.
            std::vector<TensorPtr> src;
            std::vector<ExpertSlot> sl;
            int dim = 0;
            if (expert_source(layer, src, sl, dim)) {
                (void)expert_slot_bank_.ensure(layer, {expert}, src, sl, dim,
                                               model_.config().n_expert, want);
                w = expert_slot_weight(layer, expert, slot);
            }
        }
        if (w && w->device() == want.type)
            return w;
    }
    if (expert_paging_enabled()) {
        auto w = expert_weight(layer, expert, slot);
        if (w && (want.type == DeviceType::CPU || w->device() == want.type))
            return w;
    }
    return fallback;
}

std::string TransformerEngine::expert_stats_report() const {
    return expert_page_cache_.format_report() + expert_slot_bank_.format_report();
}

void TransformerEngine::sync_experts_resident(int layer,
                                              const std::vector<int>& active_experts) const {
    // P2: record the routed experts and, when paging is enabled, materialise +
    // move each one onto the layer's device. Paging is off by default, in which
    // case this only accumulates router statistics and touches no weight.
    if (active_experts.empty())
        return;

    std::vector<TensorPtr> src3d;
    std::vector<ExpertSlot> slots;
    int expert_dim = 0;
    if (!expert_source(layer, src3d, slots, expert_dim))
        return;

    const int n_expert = model_.config().n_expert;
    const DeviceTarget target = layer_device_target(layer);
    if (expert_slot_bank_.enabled() && target.is_cuda())
        (void)expert_slot_bank_.ensure(layer, active_experts, src3d, slots, expert_dim, n_expert,
                                       target);

    const int64_t step = ++expert_step_;  // mutable, LRU ordering
    std::vector<DeviceTarget> targets;
    const bool use_placement = has_expert_placement();
    if (use_placement) {
        targets.reserve(active_experts.size());
        for (int e : active_experts)
            targets.push_back(expert_device(layer, e));
    }
    // The slot bank already owns the GPU working set; running the per-expert
    // page cache as well would duplicate every expert and defeat the budget.
    const bool page_cache_paging = expert_paging_enabled_ && !expert_slot_bank_.enabled();
    expert_page_cache_.record_active(layer, active_experts, step, page_cache_paging, src3d, slots,
                                     expert_dim, target, use_placement ? &targets : nullptr);
}

TensorPtr TransformerEngine::transfer_hidden(const TensorPtr& hidden, DeviceTarget target) const {
    if (hidden->device() == target.type)
        return hidden;

#ifdef USE_CUDA
    // Cross-GPU peer transfer: use cudaMemcpyPeer when both src and dst are CUDA
    // but on different GPUs
    if (hidden->device() == DeviceType::CUDA && target.is_cuda()) {
        int current_dev = -1;
        cudaGetDevice(&current_dev);
        // Get source device from hidden — since Tensor doesn't carry device_id,
        // we must infer it. For now, use the current CUDA device as source.
        // The caller should have called cudaSetDevice(src_device_id) before.
        int src_dev = current_dev;
        int dst_dev = target.device_id;

        if (src_dev != dst_dev) {
            // Enable peer access (once; no-op if already enabled)
            cudaDeviceEnablePeerAccess(dst_dev, 0);
            cudaDeviceEnablePeerAccess(src_dev, 0);

            cudaSetDevice(src_dev);
            auto transferred =
                std::make_shared<Tensor>(hidden->dtype(), hidden->shape(), DeviceType::CUDA);
            cudaMemcpyPeer(transferred->data(), dst_dev, hidden->data(), src_dev, hidden->nbytes());
            cudaSetDevice(dst_dev);
            return transferred;
        }
    }
#endif

    auto transferred = std::make_shared<Tensor>(hidden->dtype(), hidden->shape(), target.type);
    transferred->copy_from(*hidden);
    return transferred;
}

// muse-glimmer: normalize_tok_embeddings. Weightless RMSNorm applied to the
// embedding rows before the first block (no-op for every other architecture).
static TensorPtr maybe_normalize_token_embeddings(TensorPtr h, const ModelConfig& cfg) {
    if (!h || !cfg.normalize_token_embeddings)
        return h;
    return ops::rms_norm(h, nullptr, cfg.rms_norm_eps);
}

TensorPtr TransformerEngine::forward_request(const ForwardRequest& req) {
    const auto& cfg = model_.config();

    // Decode path: use fewer threads (memory-bandwidth bound)
    forge::cpu::set_num_threads(ctx_.params().n_threads);

    {
        SyncScopeTimer t("req/0_init_kv_cache");
        init_kv_cache(cfg);
    }

    DeviceTarget first_dev = layer_device_target(0);
#ifdef USE_CUDA
    if (first_dev.is_cuda())
        cudaSetDevice(first_dev.device_id);
#endif

    auto token_emb = model_.weights().get("token_embedding");
    if (!token_emb) {
        fprintf(stderr, "[FATAL] token_embedding is NULL!\n");
        fflush(stderr);
        return nullptr;
    }

    TensorPtr hidden;
    if (req.input_embeddings) {
        // Hidden-state entry (multimodal prefill): caller built the full
        // [nt, H] embedding matrix (text + vision spliced). Skip the token
        // embedding lookup entirely — req.input_ids is null on this path.
        hidden = req.input_embeddings;
        if (hidden->device() != first_dev.type)
            hidden = transfer_hidden(hidden, first_dev);
        hidden = maybe_normalize_token_embeddings(hidden, cfg);
        return forward_layers(hidden, req);
    }

    // When token_embedding is on CPU (offload_embedding=false), run embedding on CPU
    // then transfer result to the first layer's device.
    DeviceType emb_dev = token_emb->device();
    auto ids_for_embed =
        transfer_hidden(req.input_ids, (emb_dev != first_dev.type && emb_dev == DeviceType::CPU)
                                           ? DeviceTarget::cpu()
                                           : first_dev);

    {
        PERF_SCOPE("forward/embedding");
        hidden = ops::embedding(token_emb, ids_for_embed, weights_.token_embedding_fp32);
    }
    if (!hidden) {
        fprintf(stderr, "[FATAL] embedding returned NULL!\n");
        fflush(stderr);
        return nullptr;
    }

    if (emb_dev != first_dev.type) {
        hidden = transfer_hidden(hidden, first_dev);
    }
    hidden = maybe_normalize_token_embeddings(hidden, cfg);

    return forward_layers(hidden, req);
}

namespace {
// Diagnostic switch (FORGE_NO_SPARSE_LOGITS=1): fall back to the full
// [seq_len, vocab] projection. Used to A/B the sparse-logits path.
bool sparse_logits_disabled() {
    static const bool disabled = std::getenv("FORGE_NO_SPARSE_LOGITS") != nullptr;
    return disabled;
}

// Sparse-logits helper: gather the few rows that need lm_head projection.
// hidden is FP32 [N, H]; rows index into dim 0. Result lives on hidden's device.
TensorPtr gather_rows(const TensorPtr& hidden, const std::vector<int64_t>& rows) {
    const int64_t H = hidden->shape()[1];
    auto out = std::make_shared<Tensor>(DataType::FP32,
                                        std::vector<int64_t>{static_cast<int64_t>(rows.size()), H},
                                        hidden->device());
    const size_t row_bytes = static_cast<size_t>(H) * sizeof(float);
    uint8_t* dst = static_cast<uint8_t*>(out->data());
    const uint8_t* src = static_cast<const uint8_t*>(hidden->data());
#ifdef USE_CUDA
    if (hidden->device() == DeviceType::CUDA) {
        for (size_t r = 0; r < rows.size(); ++r) {
            cudaMemcpyAsync(dst + r * row_bytes, src + rows[r] * row_bytes, row_bytes,
                            cudaMemcpyDeviceToDevice);
        }
    } else
#endif
    {
        for (size_t r = 0; r < rows.size(); ++r) {
            std::memcpy(dst + r * row_bytes, src + rows[r] * row_bytes, row_bytes);
        }
    }
    return out;
}

// Contiguous row slice of an FP32 [N, H] tensor (device-aware). Used by the
// chunked-prefill path in forward_layers to feed one ubatch-sized slice at a
// time while keeping the full-sequence input alive for the remaining chunks.
TensorPtr slice_rows(const TensorPtr& hidden, int64_t row_start, int64_t row_count) {
    const int64_t H = hidden->shape()[1];
    auto out = std::make_shared<Tensor>(hidden->dtype(), std::vector<int64_t>{row_count, H},
                                        hidden->device());
    const size_t row_bytes = static_cast<size_t>(H) * sizeof(float);
    uint8_t* dst = static_cast<uint8_t*>(out->data());
    const uint8_t* src = static_cast<const uint8_t*>(hidden->data()) + row_start * row_bytes;
    const size_t bytes = static_cast<size_t>(row_count) * row_bytes;
#ifdef USE_CUDA
    if (hidden->device() == DeviceType::CUDA) {
        cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice);
    } else
#endif
    {
        std::memcpy(dst, src, bytes);
    }
    return out;
}

// Row concatenation of same-shape [len_i, H] tensors (device-aware). All parts
// are expected on the same device (the last layer's device after offload).
TensorPtr concat_rows(const std::vector<TensorPtr>& parts) {
    const int64_t H = parts.front()->shape()[1];
    int64_t total = 0;
    for (const auto& p : parts)
        total += p->shape()[0];
    auto out = std::make_shared<Tensor>(parts.front()->dtype(), std::vector<int64_t>{total, H},
                                        parts.front()->device());
    const size_t row_bytes = static_cast<size_t>(H) * sizeof(float);
    uint8_t* dst = static_cast<uint8_t*>(out->data());
    for (const auto& p : parts) {
        const size_t bytes = static_cast<size_t>(p->shape()[0]) * row_bytes;
#ifdef USE_CUDA
        if (p->device() == DeviceType::CUDA) {
            cudaMemcpy(dst, p->data(), bytes, cudaMemcpyDeviceToDevice);
        } else
#endif
        {
            std::memcpy(dst, p->data(), bytes);
        }
        dst += bytes;
    }
    return out;
}
}  // namespace

// ---- 批式 decode(paged KV)公共路径 —— 差异点默认实现 ------------------

bool TransformerEngine::batch_decode_supported(const ModelConfig&) const {
    return false;  // 未接入批式路径的引擎保持基类逐序列路径
}

bool TransformerEngine::batch_graph_extra_gates(const InferenceBatch&) const {
    return true;
}

bool TransformerEngine::batch_decode_entry_ready() {
    return true;
}

bool TransformerEngine::batch_graph_layer_has_kv(int) const {
    return true;
}

int TransformerEngine::batch_graph_kv_read_layer(int layer) const {
    return layer;
}

TensorPtr TransformerEngine::batch_graph_embed(const TensorPtr& ids_on_dev, int /*rows*/) {
    // plain lookup(行独立); gemma4 的 per-layer embedding 在其 override 内。
    auto token_emb = model_.weights().get("token_embedding");
    auto h = ops::embedding(token_emb, ids_on_dev, weights_.token_embedding_fp32);
    return maybe_normalize_token_embeddings(h, model_.config());
}

TensorPtr TransformerEngine::batch_graph_head(TensorPtr h, const ModelConfig& cfg,
                                              bool set_last_hidden) {
    // 设备对齐(同设备 transfer 直返, 对捕获区间是 no-op) + RMSNorm + lm_head。
    if (weights_.output_norm && h->device() != weights_.output_norm->device())
        h = transfer_hidden(h, DeviceTarget(weights_.output_norm->device()));
    h = ops::rms_norm(h, weights_.output_norm, cfg.rms_norm_eps);
    if (set_last_hidden)
        last_hidden_ = h;
    TensorPtr output_weight = weights_.output_weight;
    if (!output_weight && cfg.tie_embeddings)
        output_weight = weights_.token_embedding;
    if (output_weight)
        h = transfer_hidden(h, DeviceTarget(output_weight->device()));
    return ops::matmul_transB(h, output_weight);
}

bool TransformerEngine::batched_decode_gate(const InferenceBatch& batch) {
#ifdef USE_CUDA
    const auto& cfg = model_.config();
    // 真批量 decode: 每序列恰好 1 token 且 bs > 1, 仅 CUDA paged KV 且全部
    // 层在同一 CUDA 设备, 且引擎架构门控通过。
    if (!batch.is_decode() || batch.size() <= 1 || batch.all_logits)
        return false;
    if (!batch_decode_supported(cfg))
        return false;
    if (!kv_memory() || !kv_memory()->is_paged())
        return false;
    const DeviceTarget d0 = layer_device_target(0);
    if (!d0.is_cuda())
        return false;
    for (int i = 0; i < cfg.num_layers; ++i) {
        DeviceTarget t = layer_device_target(i);
        if (!t.is_cuda() || t.device_id != d0.device_id)
            return false;
    }
    return true;
#else
    (void)batch;
    return false;
#endif
}

TensorPtr TransformerEngine::forward_batch_decode(const InferenceBatch& batch) {
    const auto& cfg = model_.config();

    // batch 路径按 TransformerEngine::forward_batch 的约定用更多线程。
    forge::cpu::set_num_threads(ctx_.params().n_threads_batch);

#ifdef USE_CUDA
    cudaSetDevice(layer_device_target(0).device_id);
#endif
    init_kv_cache(cfg);
    if (!kv_memory_ || !kv_memory_->is_paged() || !batch_kv_dtype_supported(kv_memory_->storage()))
        return forward_batch_fallback(batch);
    if (!batch_decode_entry_ready())
        return forward_batch_fallback(batch);

    // CUDA Graph 批量 decode: FORGE_BATCH_GRAPH=1 开启。run 返回 nullptr
    // (环境关闭/不可用/捕获失败/重放失败)时静默落入 flat 路径。
    if (auto out = try_batch_graph(batch))
        return out;
    return forward_batch_decode_flat(batch);
}

TensorPtr TransformerEngine::try_batch_graph(const InferenceBatch& batch) {
#ifdef USE_CUDA
    // M3: short-circuit before constructing hooks/runner. Only explicit
    // opt-in values enable the graph path; "flat" (and any other value,
    // including "0") is the no-graph A/B baseline. Previously the mere
    // presence of the variable enabled it and the runner was built anyway.
    static const bool enabled = batch_graph_env_enabled(std::getenv("FORGE_BATCH_GRAPH"));
    if (!enabled)
        return nullptr;
    if (!batch_graph_hooks_)
        batch_graph_hooks_ = std::make_unique<CommonBatchGraphHooks>(*this);
    if (!batch_graph_runner_) {
        // vocab 按 tie_embeddings 解析后的 output weight 行数(与 head 的解析
        // 一致), 供 runner 分配稳定输出缓冲。
        const auto& cfg = model_.config();
        TensorPtr ow = weights_.output_weight;
        if (!ow && cfg.tie_embeddings)
            ow = weights_.token_embedding;
        const int vocab = ow ? static_cast<int>(ow->shape()[0]) : 0;
        int kv_max = 0;
        if (kv_memory_ && kv_memory_->is_paged()) {
            // max_num_seqs() is paged-specific; storage() returns the base class.
            if (auto* paged = dynamic_cast<PagedKVStorage*>(&kv_memory_->storage()))
                kv_max = paged->max_num_seqs();
        }
        const int reserve = forge::batch_graph_rows_reserve(
            batch_graph_rows_reserve_, kv_max, std::getenv("FORGE_BATCH_GRAPH_ROWS_CAP"));
        batch_graph_runner_ = std::make_unique<BatchGraphRunner>(
            batch_graph_hooks_.get(), cfg.num_layers, cfg.hidden_dim, vocab, reserve);
    }
    return batch_graph_runner_->run(batch);
#else
    (void)batch;
    return nullptr;
#endif
}

TensorPtr TransformerEngine::forward_batch_decode_flat(const InferenceBatch& batch) {
#ifdef USE_CUDA
    const auto& cfg = model_.config();
    const DeviceTarget first_dev = layer_device_target(0);
    const int bs = batch.size();

    // ---- Step 1: flat embedding(行独立; 引擎差异经 batch_graph_embed) ----
    auto flat_ids =
        std::make_shared<Tensor>(DataType::INT32, std::vector<int64_t>{bs}, DeviceType::CPU);
    int32_t* ids_ptr = static_cast<int32_t*>(flat_ids->data());
    for (const auto& item : batch.items)
        *ids_ptr++ = item.tokens[0];
    auto ids_on_dev = transfer_hidden(flat_ids, first_dev);
    TensorPtr hidden = batch_graph_embed(ids_on_dev, bs);
    if (!hidden) {
        LOG_ERROR("forward_batch_decode_flat: embedding returned NULL");
        return nullptr;
    }
    if (hidden->device() != first_dev.type)
        hidden = transfer_hidden(hidden, first_dev);

    // ---- Step 2: 逐层 flat 前向; forward_layer 检测 breq.batch 走批式分支 ----
    ForwardRequest breq =
        ForwardRequest::from_hidden(bs, batch.items[0].start_pos, batch.items[0].seq_id);
    breq.batch = &batch;

    for (int layer = 0; layer < cfg.num_layers; ++layer) {
        DeviceTarget layer_dev = layer_device_target(layer);
        if (layer_dev.is_cuda())
            cudaSetDevice(layer_dev.device_id);
        hidden = transfer_hidden(hidden, layer_dev);
        {
            PERF_SCOPE_FMT("forward_batch/layer_%d", layer);
            hidden = forward_layer(hidden, make_layer_context(layer, breq, layer_dev));
        }
        if (!hidden) {
            LOG_ERROR("forward_batch_decode_flat: layer " + std::to_string(layer) +
                      " returned NULL");
            return nullptr;
        }
    }

    // ---- Step 3: head(norm + lm_head + 引擎后处理), flat [bs, vocab] ----
    // 第 i 行 = batch.items[i] 的 logits, 与 scheduler 的 batch_rid 映射一致。
    return batch_graph_head(std::move(hidden), cfg, /*set_last_hidden=*/true);
#else
    (void)batch;
    return nullptr;
#endif
}

TensorPtr TransformerEngine::forward_batch(const InferenceBatch& batch) {
    if (batch.empty())
        return nullptr;
    if (batched_decode_gate(batch))
        return forward_batch_decode(batch);
    return forward_batch_fallback(batch);
}

// 逐序列回退(原 forward_batch 实现体): micro-batch 切分 + 融合 embedding +
// 逐序列 forward。批式图/flat 路径不可用时回到这里。
TensorPtr TransformerEngine::forward_batch_fallback(const InferenceBatch& batch) {
    if (batch.empty())
        return nullptr;

    const auto& cfg = model_.config();

    // Prefill/batch path: use more threads (compute-bound)
    forge::cpu::set_num_threads(ctx_.params().n_threads_batch);

    init_kv_cache(cfg);

    int n_ubatch = ctx_.params().n_ubatch;
    if (n_ubatch <= 0)
        n_ubatch = 256;

    // Split into micro-batches if needed
    auto micros = split_batch(batch, n_ubatch);

    // Collect per-sequence logits results
    struct SeqResult {
        int batch_idx;  // index in original batch
        int vocab_size;
        std::vector<float> logits;
    };
    std::vector<SeqResult> results;
    int vocab_size = -1;
    TensorPtr all_logits_result;  // all_logits 模式下的完整 logits

    for (const auto& ubatch : micros) {
        int total_tokens = ubatch.n_tokens();
        if (total_tokens == 0)
            continue;

        // ==== Step 1: Fused embedding for all tokens ====
        DeviceTarget first_dev = layer_device_target(0);
#ifdef USE_CUDA
        if (first_dev.is_cuda())
            cudaSetDevice(first_dev.device_id);
#endif

        auto token_emb = model_.weights().get("token_embedding");
        if (!token_emb) {
            LOG_ERROR("forward_batch: token_embedding is NULL");
            return nullptr;
        }
        const int hidden_dim = static_cast<int>(token_emb->shape().back());

        // WP1 ②-a (multimodal / vision): a sequence may carry precomputed
        // embeddings (ForwardRequest::from_embedding) instead of token ids. The
        // normal text / decode path never sets item.embeddings, so the legacy
        // flat token-embedding branch below stays byte-for-byte unchanged when no
        // sequence supplies embeddings -- the multimodal branch is opt-in only.
        bool any_emb = false;
        for (const auto& item : ubatch.items) {
            if (item.embeddings) {
                any_emb = true;
                break;
            }
        }

        TensorPtr hidden;
        if (!any_emb) {
            // Build flat [total_tokens] token ID tensor
            auto flat_ids = std::make_shared<Tensor>(
                DataType::INT32, std::vector<int64_t>{total_tokens}, DeviceType::CPU);
            int32_t* ids_ptr = static_cast<int32_t*>(flat_ids->data());
            for (const auto& item : ubatch.items) {
                std::memcpy(ids_ptr, item.tokens.data(), item.tokens.size() * sizeof(int32_t));
                ids_ptr += item.tokens.size();
            }

            auto ids_on_dev = transfer_hidden(flat_ids, first_dev);

            // When token_embedding is intentionally on CPU (offload_embedding=false),
            // run embedding on CPU then transfer result to the first layer's device.
            DeviceType emb_dev = token_emb->device();
            TensorPtr ids_for_embed = ids_on_dev;
            if (emb_dev != first_dev.type && emb_dev == DeviceType::CPU) {
                ids_for_embed = transfer_hidden(flat_ids, DeviceTarget::cpu());
            }

            {
                PERF_SCOPE("forward_batch/embedding");
                hidden = ops::embedding(token_emb, ids_for_embed, weights_.token_embedding_fp32);
            }
            if (!hidden) {
                LOG_ERROR("forward_batch: embedding returned NULL");
                return nullptr;
            }

            if (emb_dev != first_dev.type) {
                hidden = transfer_hidden(hidden, first_dev);
            }
        } else {
            // Mixed path: assemble the flat [total_tokens, hidden_dim] hidden on
            // CPU by concatenating each sequence's embedding-derived hidden, then
            // transfer to the first layer's device once. Sequences WITHOUT
            // embeddings go through the normal token lookup; sequences WITH them
            // contribute their provided rows directly. The scheduler guarantees
            // item.embeddings is [seq_len, H] (already chunk-sliced), so a
            // per-sequence memcpy keeps the per-sequence offsets used below
            // intact. This is the only path that touches vision; the common text
            // path never enters it.
            PERF_SCOPE("forward_batch/embedding_mixed");
            auto hidden_cpu = std::make_shared<Tensor>(
                DataType::FP32, std::vector<int64_t>{total_tokens, hidden_dim}, DeviceType::CPU);
            float* hd = static_cast<float*>(hidden_cpu->data());
            const auto offsets = ubatch.token_offsets();
            const size_t row_bytes = static_cast<size_t>(hidden_dim) * sizeof(float);
            for (int i = 0; i < ubatch.size(); ++i) {
                const auto& item = ubatch.items[i];
                const int seq_len = static_cast<int>(item.tokens.size());
                const int off = offsets[i];
                if (item.embeddings) {
                    TensorPtr rows = item.embeddings;
                    if (static_cast<int>(rows->shape()[0]) > seq_len)
                        rows = std::make_shared<Tensor>(rows->slice(0, 0, seq_len));  // safety
                    if (rows->device() != DeviceType::CPU) {
                        auto rows_cpu = std::make_shared<Tensor>(DataType::FP32, rows->shape(),
                                                                 DeviceType::CPU);
                        rows_cpu->copy_from(*rows);
                        rows = rows_cpu;
                    }
                    std::memcpy(hd + static_cast<size_t>(off) * hidden_dim, rows->data(),
                                static_cast<size_t>(seq_len) * row_bytes);
                } else {
                    auto ids = std::make_shared<Tensor>(
                        DataType::INT32, std::vector<int64_t>{seq_len}, DeviceType::CPU);
                    std::memcpy(ids->data(), item.tokens.data(), seq_len * sizeof(int32_t));
                    TensorPtr ids_dev = (token_emb->device() == DeviceType::CPU)
                                            ? ids
                                            : transfer_hidden(ids, first_dev);
                    TensorPtr seq_hidden =
                        ops::embedding(token_emb, ids_dev, weights_.token_embedding_fp32);
                    if (!seq_hidden) {
                        LOG_ERROR("forward_batch: embedding returned NULL");
                        return nullptr;
                    }
                    // Assemble the flat hidden on CPU: bring this sequence's
                    // embedding rows down to the host before memcpy.
                    if (seq_hidden->device() != DeviceType::CPU)
                        seq_hidden = transfer_hidden(seq_hidden, DeviceTarget::cpu());
                    std::memcpy(hd + static_cast<size_t>(off) * hidden_dim, seq_hidden->data(),
                                static_cast<size_t>(seq_len) * row_bytes);
                }
            }
            if (first_dev.type != DeviceType::CPU)
                hidden = transfer_hidden(hidden_cpu, first_dev);
            else
                hidden = hidden_cpu;
        }
        // hidden shape: [total_tokens, hidden_dim]
        hidden = maybe_normalize_token_embeddings(hidden, cfg);

        // ==== Step 2: Per-layer forward (split by sequence, forward_layer, concat) ====
        bool layer_sync = false;
        double layer_t_prev = 0.0;
#ifdef USE_CUDA
        layer_sync = std::getenv("FORGE_LAYER_SYNC") != nullptr;
#endif
        for (int layer = 0; layer < cfg.num_layers; ++layer) {
            DeviceTarget layer_dev = layer_device_target(layer);
#ifdef USE_CUDA
            if (layer_dev.is_cuda())
                cudaSetDevice(layer_dev.device_id);
#endif
            hidden = transfer_hidden(hidden, layer_dev);

            // Split hidden by sequence, forward_layer per sequence, concat back
            auto offsets = ubatch.token_offsets();
            int hidden_dim = static_cast<int>(hidden->shape().back());
            auto layer_out = std::make_shared<Tensor>(
                DataType::FP32, std::vector<int64_t>{total_tokens, hidden_dim}, layer_dev.type);
            float* dst = static_cast<float*>(layer_out->data());

            for (int i = 0; i < ubatch.size(); i++) {
                const auto& item = ubatch.items[i];
                int seq_len = static_cast<int>(item.tokens.size());
                int offset = offsets[i];

                // Extract this sequence's slice from flat hidden
                TensorPtr seq_hidden =
                    std::make_shared<Tensor>(hidden->slice(0, offset, offset + seq_len));

                // Forward through this layer for this sequence
                {
                    PERF_SCOPE_FMT("forward_batch/layer_%d", layer);
                    SET_PERF_CONTEXT(item.seq_id, "layer", layer,
                                     layer_dev.is_cuda() ? "cuda" : "cpu", seq_len);
                    auto seq_req =
                        ForwardRequest::from_hidden(seq_len, item.start_pos, item.seq_id);
                    seq_hidden =
                        forward_layer(seq_hidden, make_layer_context(layer, seq_req, layer_dev));
                }

                if (!seq_hidden) {
                    LOG_ERROR("forward_batch: layer " + std::to_string(layer) + " returned NULL");
                    return nullptr;
                }

                // Copy result back into flat output
                TensorPtr seq_cpu = seq_hidden;
                if (seq_hidden->device() == DeviceType::CUDA && layer_dev == DeviceType::CUDA) {
#ifdef USE_CUDA
                    // GPU→GPU: use cudaMemcpy instead of CPU memmove
                    size_t bytes = seq_len * hidden_dim * sizeof(float);
                    cudaMemcpyAsync(dst + offset * hidden_dim,
                                    static_cast<const float*>(seq_hidden->data()), bytes,
                                    cudaMemcpyDeviceToDevice);
#else
                    const float* src = static_cast<const float*>(seq_hidden->data());
                    size_t bytes = seq_len * hidden_dim * sizeof(float);
                    std::memcpy(dst + offset * hidden_dim, src, bytes);
#endif
                } else if (seq_hidden->device() != layer_dev.type) {
                    seq_cpu = transfer_hidden(seq_hidden, layer_dev);
                    const float* src = static_cast<const float*>(seq_cpu->data());
                    size_t bytes = seq_len * hidden_dim * sizeof(float);
                    std::memcpy(dst + offset * hidden_dim, src, bytes);
                } else {
                    const float* src = static_cast<const float*>(seq_hidden->data());
                    size_t bytes = seq_len * hidden_dim * sizeof(float);
                    std::memcpy(dst + offset * hidden_dim, src, bytes);
                }
            }

            hidden = layer_out;
        }

        // ==== Step 3: Fused output norm + projection ====
        {
            PERF_SCOPE("forward_batch/output_norm");
            auto output_norm = weights_.output_norm;
            if (output_norm && hidden->device() != output_norm->device())
                hidden = transfer_hidden(hidden, DeviceTarget(output_norm->device()));
            hidden = ops::rms_norm(hidden, output_norm, cfg.rms_norm_eps);
        }
        last_hidden_ = hidden;  // forward_batch (prefill) hidden exposure

        auto output_weight = weights_.output_weight;
        if (!output_weight && cfg.tie_embeddings) {
            output_weight = weights_.token_embedding;
        }

        // FORGE_HEAD_DUMP=1: this is the head path that actually runs for
        // prefill/decode forward_batch (project_output_decode is NOT used here).
        // Dump the lm_head weight identity and the post-RMSNorm hidden row so
        // it can be compared with llama-debug's "result_norm".
        if (std::getenv("FORGE_HEAD_DUMP")) {
            auto te = model_.weights().get("token_embedding");
            fprintf(
                stderr, "[head] ow=%p dt=%d shape=%lldx%lld te=%p dt=%d same=%d tie=%d norm=%p\n",
                output_weight ? (void*)output_weight->data() : nullptr,
                output_weight ? (int)output_weight->dtype() : -1,
                output_weight && output_weight->shape().size() > 1 ? output_weight->shape()[0] : 0,
                output_weight && output_weight->shape().size() > 1 ? output_weight->shape()[1] : 0,
                te ? (void*)te->data() : nullptr, te ? (int)te->dtype() : -1,
                (output_weight && te && output_weight->data() == te->data()) ? 1 : 0,
                (int)cfg.tie_embeddings,
                weights_.output_norm ? (void*)weights_.output_norm->data() : nullptr);
            TensorPtr hc = hidden;
            if (hc->device() == DeviceType::CUDA) {
                auto cpu = std::make_shared<Tensor>(DataType::FP32, hc->shape(), DeviceType::CPU);
                cpu->copy_from(*hc);
                hc = cpu;
            }
            const int64_t rows = hc->shape()[0];
            const int64_t cols = hc->shape().back();
            const float* hp = static_cast<const float*>(hc->data()) + (rows - 1) * cols;
            double s = 0.0;
            for (int64_t i = 0; i < cols; ++i)
                s += hp[i];
            fprintf(stderr, "[head-norm] rows=%lld cols=%lld sum=%.6f first= %.6f %.6f %.6f\n",
                    (long long)rows, (long long)cols, s, hp[0], hp[1], hp[2]);
        }

        // Sparse logits: split_batch marks only each sequence's final chunk with
        // logits=true, so normally exactly one row per sequence needs the lm_head
        // projection. Projecting the whole [total_tokens, vocab] GEMM (plus the
        // full FP32 logits buffer and its D2H copy) used to dominate prefill cost
        // on large-vocab models and spike VRAM. The full projection is kept only
        // for all_logits mode (or the degenerate all-rows case).
        auto offsets = ubatch.token_offsets();
        std::vector<int64_t> wanted_rows;  // row index within this ubatch's hidden
        std::vector<int> wanted_items;     // matching ubatch.items index
        const bool sparse_logits = !batch.all_logits && !sparse_logits_disabled();
        if (sparse_logits) {
            for (int i = 0; i < ubatch.size(); i++) {
                if (!ubatch.items[i].logits)
                    continue;
                const int seq_len = static_cast<int>(ubatch.items[i].tokens.size());
                wanted_rows.push_back(offsets[i] + seq_len - 1);
                wanted_items.push_back(i);
            }
        }

        TensorPtr logits;
        {
            PERF_SCOPE("forward_batch/output_proj");
            if (output_weight) {
                hidden = transfer_hidden(hidden, DeviceTarget(output_weight->device()));
            }
            static const bool verify_head = std::getenv("FORGE_VERIFY_HEAD") != nullptr;
            if (verify_head && output_weight) {
                // TEMP: compare native head vs a Q8_0 requant vs an exact FP32
                // scalar dot on the real post-norm hidden row.
                int64_t hrow_idx = static_cast<int64_t>(hidden->shape()[0]) - 1;
                if (!wanted_rows.empty())
                    hrow_idx = wanted_rows.back();
                auto hrow = gather_rows(hidden, {hrow_idx});
                auto f32 = is_quantized_type(output_weight->dtype())
                               ? ops::dequantize_weight(output_weight)
                               : output_weight;
                auto q8 = ops::quantize_q8_0_weight(f32);
                auto lq = ops::matmul_transB(hrow, q8);
                auto ln = ops::matmul_transB(hrow, output_weight);
                const int64_t V = static_cast<int64_t>(f32->shape()[0]);
                const int64_t K = static_cast<int64_t>(f32->shape()[1]);
                const float* wf = static_cast<const float*>(f32->data());
                const float* xr = static_cast<const float*>(hrow->data());
                const float* pq = static_cast<const float*>(lq->data());
                const float* pn = static_cast<const float*>(ln->data());
                std::vector<double> ref((size_t)V);
                for (int64_t v = 0; v < V; ++v) {
                    const float* wr = wf + v * K;
                    double s = 0.0;
                    for (int64_t k = 0; k < K; ++k)
                        s += (double)wr[k] * (double)xr[k];
                    ref[(size_t)v] = s;
                }
                auto top = [&](auto get, int n) {
                    std::vector<int> ord((size_t)V);
                    for (int64_t v = 0; v < V; ++v)
                        ord[(size_t)v] = (int)v;
                    std::partial_sort(ord.begin(), ord.begin() + n, ord.end(),
                                      [&](int a, int b) { return get(a) > get(b); });
                    std::string s;
                    for (int i = 0; i < n; ++i)
                        s += " " + std::to_string(ord[i]) + ":" +
                             std::to_string((double)get(ord[i]));
                    return s;
                };
                std::fprintf(stderr, "[verify-head] ref:%s\n",
                             top([&](int v) { return ref[(size_t)v]; }, 5).c_str());
                std::fprintf(stderr, "[verify-head] nat:%s\n",
                             top([&](int v) { return pq ? (double)pn[v] : 0.0; }, 5).c_str());
                std::fprintf(stderr, "[verify-head] q8 :%s\n",
                             top([&](int v) { return (double)pq[v]; }, 5).c_str());
            }
            if (batch.all_logits || !sparse_logits ||
                wanted_rows.size() == static_cast<size_t>(total_tokens)) {
                logits = ops::matmul_transB(hidden, output_weight);
            } else if (!wanted_rows.empty()) {
                auto selected = gather_rows(hidden, wanted_rows);      // [R, H]
                logits = ops::matmul_transB(selected, output_weight);  // [R, vocab]
            }
        }

        // ==== Step 4: Extract logits ====
        if (!logits)
            continue;

        TensorPtr logits_cpu = logits;
        if (logits->device() == DeviceType::CUDA) {
            logits_cpu = std::make_shared<Tensor>(DataType::FP32, logits->shape(), DeviceType::CPU);
            logits_cpu->copy_from(*logits);
        }

        // all_logits 模式：直接返回完整 [total_tokens, vocab] 张量
        if (batch.all_logits) {
            // 保存第一个 micro-batch 的完整 logits 用于返回
            if (!all_logits_result) {
                all_logits_result = logits_cpu;
            } else {
                // 拼接多个 micro-batch 的 logits
                int prev_rows = static_cast<int>(all_logits_result->shape()[0]);
                int cur_rows = static_cast<int>(logits_cpu->shape()[0]);
                int vs = static_cast<int>(logits_cpu->shape()[1]);
                auto merged = std::make_shared<Tensor>(
                    DataType::FP32, std::vector<int64_t>{prev_rows + cur_rows, vs},
                    DeviceType::CPU);
                std::memcpy(merged->data(), all_logits_result->data(),
                            prev_rows * vs * sizeof(float));
                std::memcpy(static_cast<float*>(merged->data()) + prev_rows * vs,
                            logits_cpu->data(), cur_rows * vs * sizeof(float));
                all_logits_result = merged;
            }
            continue;
        }

        vocab_size = static_cast<int>(logits_cpu->shape().back());
        const float* logits_data = static_cast<const float*>(logits_cpu->data());

        // TEMP diagnostic (FORGE_LOGITS_DUMP=1): print top-8 logits of row 0 so
        // run-to-run variation can be measured quantitatively (text A/B is
        // unusable when the top-2 are near-tied).
        {
            static const bool dl = std::getenv("FORGE_LOGITS_DUMP") != nullptr;
            if (dl) {
                std::vector<int> ord(vocab_size);
                for (int v = 0; v < vocab_size; ++v)
                    ord[v] = v;
                std::sort(ord.begin(), ord.end(),
                          [&](int a, int b) { return logits_data[a] > logits_data[b]; });
                std::fprintf(stderr, "[logits-dump]");
                for (int i = 0; i < 8; ++i)
                    std::fprintf(stderr, " %d:%.6f", ord[i], logits_data[ord[i]]);
                std::fprintf(stderr, "\n");
            }
        }

        // Sparse path: `logits` has exactly one row per wanted entry, same order.
        for (int k = 0; k < static_cast<int>(wanted_items.size()); k++) {
            const int i = wanted_items[k];

            // Find original batch index
            int batch_idx = -1;
            for (int j = 0; j < batch.size(); j++) {
                if (batch.items[j].seq_id == ubatch.items[i].seq_id) {
                    batch_idx = j;
                    break;
                }
            }

            SeqResult res;
            res.batch_idx = batch_idx;
            res.vocab_size = vocab_size;
            res.logits.assign(logits_data + static_cast<int64_t>(k) * vocab_size,
                              logits_data + (static_cast<int64_t>(k) + 1) * vocab_size);
            results.push_back(std::move(res));
        }
    }

    if (results.empty() || vocab_size <= 0) {
        if (batch.all_logits && all_logits_result)
            return all_logits_result;
        return nullptr;
    }

    // Assemble [n_seq, vocab_size] result in original batch order
    int n_seq = batch.size();
    auto result = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{n_seq, vocab_size},
                                           DeviceType::CPU);
    float* dst = static_cast<float*>(result->data());
    std::memset(dst, 0, n_seq * vocab_size * sizeof(float));

    for (auto& res : results) {
        if (res.batch_idx >= 0 && res.batch_idx < n_seq) {
            std::memcpy(dst + res.batch_idx * vocab_size, res.logits.data(),
                        vocab_size * sizeof(float));
        }
    }

    return result;
}

TensorPtr TransformerEngine::forward_from_hidden(const TensorPtr& hidden, int64_t start_pos,
                                                 bool return_all_logits) {
    const auto& cfg = model_.config();
    int seq_len = static_cast<int>(hidden->shape()[0]);

    init_kv_cache(cfg);

    auto req = ForwardRequest::from_hidden(seq_len, start_pos, /*seq_id=*/0);
    req.return_all_logits = return_all_logits;
    return forward_layers(hidden, req);
}

void TransformerEngine::init_kv_cache(const ModelConfig& cfg) {
    if (kv_cache_initialized())
        return;

    // A reset() only clears the cache *contents* -- it deliberately keeps the
    // device buffers allocated so the next turn does not pay the allocation
    // cost again. If those buffers are still resident, reuse them instead of
    // allocating a second set: re-allocating doubles the KV footprint and,
    // because the free-VRAM probe below then sees ~0 free, it would collapse
    // the freshly computed context length (observed: 17920 -> 256).
    if (kv_cache_.nbytes() > 0 && kv_cache_.max_seq_len() > 0) {
        LOG_INFO("KV cache reusing resident buffers: max_seq_len=" +
                 std::to_string(kv_cache_.max_seq_len()) + ", " +
                 std::to_string(kv_cache_.nbytes() / (1024 * 1024)) + " MB");
        set_kv_cache_initialized(true);
        return;
    }

    // ---- Context length decision: native-first ----
    // Historically this capped the KV cache at 4096 tokens no matter what the
    // model was trained for, so a 32K model silently ran at 1/8 of its native
    // context. Following llama.cpp: default to the model's trained context
    // length, and treat 4096 as a *lower* bound we try not to fall under when
    // VRAM is tight (a floor, not a cap).
    const int KV_MIN_SEQ_FLOOR = 4096;

    int kv_max_seq = cfg.max_seq_len;  // native trained length
    if (kv_cache_max_seq_len_ > 0) {
        // Explicit --ctx-size: honour it verbatim (llama.cpp semantics).
        // Exceeding the trained length is allowed so RoPE-scaled (YaRN)
        // extrapolation can be used, but warn since quality may degrade.
        kv_max_seq = kv_cache_max_seq_len_;
        if (kv_max_seq > cfg.max_seq_len) {
            LOG_WARN("Requested context " + std::to_string(kv_max_seq) +
                     " exceeds the model trained context " + std::to_string(cfg.max_seq_len) +
                     " -- possible training context overflow (needs RoPE scaling)");
        }
        LOG_INFO("KV cache max_seq_len set to " + std::to_string(kv_max_seq) +
                 " (user --ctx-size)");
    }

    // Reserve one extra KV layer per MTP nextn block: the draft module reuses
    // engine attention at layer index cfg.num_layers.
    // Computed up front so the VRAM fit below accounts for it (previously the
    // fit used cfg.num_layers and underestimated speculative-decoding models).
    const int kv_num_layers = cfg.num_layers + std::max(0, cfg.n_nextn_layers);
    const int kv_dim = cfg.num_kv_heads * cfg.head_dim;

    // Determine the primary KV device.
    // When offload_kqv is false, KV cache stays on CPU even if layers are on GPU.
    // This enables "weights on GPU, KV on CPU" for long-context scenarios.
    // NOTE: gpu_layers_ == -1 means "auto = ALL layers on GPU" (see set_gpu_layers,
    // which builds every layer_devices_[i] as cuda(0)); comparing -1 against
    // cfg.num_layers here used to misplace the KV storage on CPU while attention
    // still executed on CUDA (paged kernels then dereferenced null page tables).
    // layer_devices_ (filled by set_gpu_layers) is the source of truth: KV goes
    // to CUDA only when EVERY layer lives on CUDA.
    DeviceType kv_dev;
    if (ctx_.params().offload_kqv) {
        bool all_layers_cuda = !layer_devices_.empty();
        for (const auto& t : layer_devices_) {
            if (!t.is_cuda()) {
                all_layers_cuda = false;
                break;
            }
        }
        kv_dev = all_layers_cuda ? DeviceType::CUDA : DeviceType::CPU;
    } else {
        kv_dev = DeviceType::CPU;
    }

    // ---- Memory-aware fit (vLLM-style profiling) ----
    // Compute how many tokens actually fit BEFORE allocating, instead of
    // reserving the requested length and shrinking after the fact. Uses
    // kv_num_layers (which includes MTP draft layers) so speculative-decoding
    // models are no longer underestimated.
    //
    // The two paths are symmetric: CUDA probes device free memory, CPU probes
    // available host RAM. The CPU side matters just as much -- without it a
    // 256K-native model allocated its entire KV in host memory and was
    // OOM-killed (observed: 15 GB RSS in the spec-verify test).
    const size_t per_token_bytes =
        (size_t)kv_num_layers *
        kv_token_bytes(kv_cache_type_config_.type_k, kv_cache_type_config_.type_v, kv_dim);
    if (per_token_bytes > 0) {
        // Headroom: a fixed margin plus one micro-batch of prefill
        // activations (hidden states + attention output), so a long
        // prefill cannot OOM on top of the KV cache.
        const int n_ubatch = ctx_.params().n_ubatch > 0 ? ctx_.params().n_ubatch : 256;
        const size_t activation_bytes =
            (size_t)n_ubatch *
            ((size_t)cfg.hidden_dim + (size_t)cfg.num_heads * (size_t)cfg.head_dim) *
            sizeof(float) * 4;
        size_t headroom = 256ull * 1024 * 1024 + activation_bytes;

        // Reserve for the draft model before sizing the KV cache.
        //
        // Speculative decoding builds the target context -- and therefore allocates
        // the KV cache -- before the drafter is loaded, so without a reservation the
        // cache is sized as if nothing else were coming and swallows all remaining
        // VRAM. Reserving the draft's footprint (weights plus its share of the
        // TensorCore dequant workspace) keeps the card from being fully committed by
        // one structure, which is the same reason the KV cache is capped rather than
        // sized to the model's full trained length.
        //
        // Effect, measured on MiniCPM5-2.6B-DSpark over MiniCPM5-2.6B Q4_K_M on a
        // 6 GiB card: with a draft model configured and no explicit -c, the KV cache
        // drops from 73728 to 46080 tokens, holding ~1.4 GB back.
        //
        // NOTE: this did NOT recover throughput on its own. Speculative decoding is
        // still much slower with a large KV cache than a small one, and unlike the
        // reference box's clock bistability this one reproduces: 3 interleaved reps
        // give 31.4/31.6/31.5 tok/s at ctx 2048 against 17.5/15.3/17.4 at ctx 32768,
        // with non-overlapping ranges, while plain decode is unaffected by -c (37.4 at
        // both). It is therefore specific to the speculative path.
        //
        // The gap is NOT explained by any of:
        //   - the drafter's weights being stranded in host memory (checked: 2 tensors,
        //     0 MB, which is just the scalar norm-epsilons),
        //   - matmul path selection (the planner's decision line is byte-identical at
        //     both sizes: "q3k path=mmq source=vram:not_tc_eligible", and that is a
        //     Q3_K capability probe, not this model's Q4_K_M path),
        //   - the KV range attended (filled() returns logical_filled, the real write
        //     cursor, not the allocation size).
        // The slowdown lands on the drafter's GEMV-shaped ops (ffn/*, qkv_proj,
        // attn_proj: 3-13x) while elementwise ops and output_proj are unaffected,
        // and scales linearly with the configured context. That mechanism is still
        // open; this reservation stands on its own merits as a budgeting fix.
        size_t draft_reserve_bytes = 0;
        {
            const auto& spec = ctx_.params().speculative_config;
            if (spec.enabled && !spec.draft_model_path.empty()) {
                draft_reserve_bytes = file_size_bytes(spec.draft_model_path);
                // Also reserve the TensorCore dequant workspace: the planner's
                // mandatory_workspace_bytes, the same number it logs as "scratch=".
                // The drafter loads after this sizing decision, so its share of the
                // workspace has to be held back here rather than discovered later.
                size_t workspace = 0;
#ifdef USE_CUDA
                workspace = estimate_dequant_scratch_peak_bytes();
#endif
                draft_reserve_bytes += workspace;

                // A reserve larger than the KV budget itself would starve the target
                // down to the minimum-context floor, so bound it there. Half is a
                // reasonable split: the drafter is meant to be small, and if it is not,
                // speculation was the wrong choice anyway.
                const size_t kv_budget = static_cast<size_t>(kv_max_seq) * per_token_bytes;
                if (draft_reserve_bytes > kv_budget / 2)
                    draft_reserve_bytes = kv_budget / 2;
                headroom += draft_reserve_bytes;
                LOG_INFO("KV cache sizing reserves " +
                         std::to_string(draft_reserve_bytes / (1024 * 1024)) +
                         " MB of headroom for the draft model and its TensorCore workspace "
                         "(--spec-model)");
            }
        }

        size_t usable_mem = 0;
        if (kv_dev == DeviceType::CUDA) {
            auto backend = BackendManager::instance().get_cuda_backend();
            if (backend)
                usable_mem = backend->device_memory_free();
        } else {
            // Host KV competes with the OS page cache and every other process,
            // so only claim a fraction of what is actually available.
            const size_t host_ram = available_system_memory_bytes();
            if (host_ram > 0)
                usable_mem = host_ram / 2;
        }

        if (usable_mem > 0) {
            // Derive the cap from memory UNCONDITIONALLY. Skipping the fit when
            // usable_mem is below headroom is what let a 256K-native model try
            // to allocate ~36 GB of KV on a 6 GB card and OOM: once the first
            // cache was resident, free memory dropped under headroom and the
            // clamp was bypassed entirely. available may be 0, which collapses
            // the context to the 256-token minimum instead of crashing.
            const size_t available = usable_mem > headroom ? usable_mem - headroom : 0;
            const size_t max_seq_by_mem = available / per_token_bytes;
            // Paged mode never allocates this contiguous cache: its pages are
            // allocated lazily and PagedKVStorage sizes its own pool from free
            // device memory. Clamping here would size the pool from a budget we
            // never consume -- and the measurement is taken before warmup, when
            // free VRAM is transiently low (observed: 330MB here vs 2742MB after
            // warmup), which previously crippled the pool to a few hundred tokens
            // and made every real prompt exhaust it. vLLM has the same principle:
            // the KV budget is what remains after profiling what is ACTUALLY
            // allocated, not a phantom reservation.
            const bool paged_mode = kv_memory_ && kv_memory_->is_paged();
            if (!paged_mode && max_seq_by_mem < (size_t)kv_max_seq) {
                size_t reduced = (max_seq_by_mem / 256) * 256;  // 256-align
                if (reduced < 256)
                    reduced = 256;
                LOG_WARN("Memory fits " + std::to_string(max_seq_by_mem) +
                         " tokens of KV cache but " + std::to_string(kv_max_seq) +
                         " was requested (" + std::to_string(usable_mem / (1024 * 1024)) +
                         "MB usable, " + std::to_string(headroom / (1024 * 1024)) +
                         "MB reserved, dev=" + (kv_dev == DeviceType::CUDA ? "CUDA" : "CPU") +
                         ") -- reducing to " + std::to_string(reduced));
                kv_max_seq = static_cast<int>(reduced);
            }
        } else if (kv_dev != DeviceType::CUDA && kv_max_seq > KV_MIN_SEQ_FLOOR) {
            // No host-memory information available: fall back to the floor
            // rather than trusting a native length that may be enormous.
            LOG_WARN("Host RAM unknown; capping CPU KV context at " +
                     std::to_string(KV_MIN_SEQ_FLOOR) + " (model native is " +
                     std::to_string(cfg.max_seq_len) + ")");
            kv_max_seq = KV_MIN_SEQ_FLOOR;
        }

        if (kv_max_seq < KV_MIN_SEQ_FLOOR) {
            LOG_WARN("KV context " + std::to_string(kv_max_seq) + " is below the " +
                     std::to_string(KV_MIN_SEQ_FLOOR) +
                     " floor -- memory is tight; try fewer GPU layers, a lower "
                     "--kv-cache-dtype, or --paged-kv");
        }
    }

    LOG_INFO("KV cache init: layers=" + std::to_string(kv_num_layers) + ", kv_heads=" +
             std::to_string(cfg.num_kv_heads) + ", head_dim=" + std::to_string(cfg.head_dim) +
             ", max_seq_len=" + std::to_string(kv_max_seq) +
             ", dev=" + (kv_dev == DeviceType::CUDA ? "CUDA" : "CPU"));
    const size_t kv_bytes =
        (size_t)kv_num_layers * (size_t)kv_max_seq *
        kv_token_bytes(kv_cache_type_config_.type_k, kv_cache_type_config_.type_v, kv_dim);
    LOG_INFO("KV cache estimated size: " + std::to_string(kv_bytes / (1024 * 1024)) +
             " MB (native trained context=" + std::to_string(cfg.max_seq_len) + ")");

    const bool paged = kv_memory_ && kv_memory_->is_paged();

    // In paged mode the PagedKVStorage is the sole KV backend, so allocating the
    // contiguous KVCache as well would waste ~max_seq_len*layers*head_dim bytes of
    // VRAM that the paged page pool needs to size itself from free device memory.
    // Skipping it frees that budget; the engine never reads kv_cache_ on the paged
    // path (generic_engine/phimoe_engine branch on kv_memory_->is_paged()).
    if (!paged) {
        // Allocate KV cache on the primary device.
        // The per-K/V pair, not the legacy scalar: init_quantized() has had an
        // asymmetric overload all along, but this call site passed one type for
        // both, so -ctk/-ctv were silently collapsed on the contiguous path (the
        // paged path below already took the pair).
        kv_cache_.init_quantized(kv_num_layers, cfg.num_kv_heads, cfg.head_dim, kv_max_seq, kv_dev,
                                 kv_cache_type_config_);

        // Phase 6: set per-layer memory policies from arch config.
        // SlidingWindow layers use ring buffer eviction; Full layers grow linearly.
        if (cfg.n_swa > 0) {
            // The ring window can never exceed the per-layer KV allocation
            // (kv_max_seq); otherwise KVCache::update rejects the write. Clamp so
            // a small --ctx-size (below the model's n_swa) still runs instead of
            // throwing. When ctx >= n_swa this is a no-op.
            const int swa_window = std::min(cfg.n_swa, kv_max_seq);
            std::vector<KVLayerPolicy> policies(kv_num_layers, KVLayerPolicy::Full);
            bool has_swa_layers = false;
            for (int i = 0; i < cfg.num_layers; ++i) {
                if (i < (int)cfg.swa_layers.size() && cfg.swa_layers[i] == 1) {
                    policies[i] = KVLayerPolicy::SlidingWindow;
                    has_swa_layers = true;
                }
            }
            // If swa_layers is empty but n_swa > 0, treat as uniform SWA (all layers)
            if (!has_swa_layers) {
                policies.assign(cfg.num_layers, KVLayerPolicy::SlidingWindow);
            }
            kv_cache_.set_layer_policies(policies, swa_window);
        }

        // Place each layer's KV cache on the corresponding device.
        // When offload_kqv is false, skip per-layer device placement so KV stays on CPU
        // even if the layer weights are on GPU.
        if (!layer_devices_.empty() && ctx_.params().offload_kqv) {
            kv_cache_.set_layer_devices(layer_devices_);
        }
    }

    // Initialize paged storage if paged mode is enabled
    if (paged) {
        // Size for kv_num_layers (== num_layers + n_nextn) to match the
        // contiguous path: MTP's trailing attention layer writes KV at index
        // num_layers and must have a real paged pool, not an out-of-bounds slot.
        std::vector<int> kv_dims(kv_num_layers, cfg.num_kv_heads * cfg.head_dim);
        // Roadmap 1.2: both knobs come from ContextParams. page_size defaults to
        // 16; max_num_seqs == 0 lets PagedKVStorage derive the limit from the
        // free device memory instead of the historical hard-coded 32.
        const int page_size = ctx_.params().page_size > 0 ? ctx_.params().page_size : 16;
        const int max_num_seqs = ctx_.params().max_num_seqs;  // 0 => auto-size
        KVCacheTypeConfig kv_config = kv_cache_type_config_;
        // Phase 6: set layer policies before init so SWA pools are sized correctly
        if (cfg.n_swa > 0) {
            // Same clamp as the contiguous path: window can't exceed kv_max_seq.
            const int swa_window = std::min(cfg.n_swa, kv_max_seq);
            std::vector<KVLayerPolicy> policies(kv_num_layers, KVLayerPolicy::Full);
            for (int i = 0; i < cfg.num_layers; ++i) {
                if (i < (int)cfg.swa_layers.size() && cfg.swa_layers[i] == 1)
                    policies[i] = KVLayerPolicy::SlidingWindow;
            }
            kv_memory_->set_layer_policies(policies, swa_window);
        }
        // Paged storage follows the KV cache device: CUDA engine → CUDA pages,
        // CPU engine → CPU pages (Phase 3 behavior).
        if (!kv_memory_->init_storage(kv_num_layers, kv_dims, kv_max_seq, kv_dev, kv_config,
                                      page_size, max_num_seqs)) {
            LOG_ERROR("Failed to initialize paged KV storage");
        }
    }

    set_kv_cache_initialized(true);
    LOG_INFO("KV cache initialized successfully, actual size: " +
             std::to_string(kv_cache_.nbytes() / (1024 * 1024)) + " MB");

#ifdef USE_CUDA
    // Phase 2: VRAM-aware Q3_K prefill policy. Model + KV are now resident, so
    // probe CUDA free memory and decide once whether the TensorCore dequant
    // working set (per-weight cache + grow-only scratch) still fits alongside the
    // KV cache. If not, Q3_K prefill falls back to MMQ/dp4a so a memory-constrained
    // GPU (e.g. 6 GB at long context) does not thrash. Env overrides
    // (FORGE_MATMUL_PATH / FORGE_FORCE_*) win and are applied inside the resolver.
    {
        bool any_cuda = false;
        int prim_dev = 0;
        for (const auto& d : layer_devices_) {
            if (d.is_cuda()) {
                any_cuda = true;
                prim_dev = d.device_id;
                break;
            }
        }
        if (any_cuda) {
            cudaSetDevice(prim_dev);
            // Push this model's dequant footprint to the allocator before probing,
            // so dequant_required_bytes() reflects the loaded model, not a stale one.
            estimate_dequant_scratch_peak_bytes();
            // Size the FP16 dequant cache from measured free VRAM now that both
            // the weights and the KV cache are resident. Without this the budget
            // stayed at a fixed 1024 MB default and never tracked the allocated
            // context, which made prefill cost scale with -c.
            const size_t dequant_budget = cuda::resolve_dequant_cache_budget_from_vram(
                /*safety_margin_bytes=*/256ULL * 1024 * 1024);
            {
                const size_t mib = 1024 * 1024;
                const std::string msg =
                    "FP16 dequant cache: budget=" + std::to_string(dequant_budget / mib) + "MB" +
                    " working_set=" + std::to_string(cuda::dequant_total_fp16_bytes() / mib) +
                    "MB" +
                    " scratch_peak=" + std::to_string(cuda::dequant_scratch_peak_bytes() / mib) +
                    "MB source=" +
                    (cuda::dequant_cache_budget_is_explicit() ? "explicit" : "vram") +
                    (dequant_budget == 0 ? (cuda::dequant_total_fp16_bytes() > 0
                                                ? " (disabled: working set does not fit free VRAM)"
                                                : " (disabled: working set unknown)")
                                         : "");
                // A disabled cache is a deliberate VRAM trade, not an error, but it
                // changes prefill throughput so it must be visible without -v.
                if (dequant_budget == 0)
                    LOG_WARN(msg);
                else
                    LOG_INFO(msg);
            }
            resolve_quant_policy_vram_aware(DataType::Q3_K,
                                            /*safety_margin_bytes=*/256ULL * 1024 * 1024);
            // Startup prefill calibration: for every quantized dtype actually in
            // the model, measure MMQ vs TensorCore once on a representative real
            // weight at the prefill micro-batch size. The winner becomes the
            // dtype's path policy, so the crossover that depends on the VRAM
            // regime (long -c context leaves no room for the FP16 dequant, short
            // context does) is decided here instead of during a real request.
            // Silent on failure: the static M-threshold stays in effect.
            {
                // Follow the actual prefill micro-batch size (n_ubatch) so the
                // MMQ vs TensorCore crossover is measured at the M that a real
                // forward will use. Previously capped at 256, which mis-picked
                // the path when n_ubatch was raised for larger chunks.
                const int calib_m = std::max(1, ctx_.params().n_ubatch);
                struct CalibCand {
                    const void* data = nullptr;
                    int N = 0;
                    int K = 0;
                    int64_t elems = 0;
                };
                std::unordered_map<DataType, CalibCand> picks;
                // Cap the measured weight so the transient FP16 copy fits under
                // the VRAM headroom left by the KV cache; the FFN matrices
                // (dominant prefill cost) fall well inside it. Matches the
                // dispatcher's whole-dequant ceiling: heavier weights always
                // run MMQ, so calibrating them would only waste startup time.
                const size_t kMaxFp16Bytes = 256ULL * 1024 * 1024;
                auto consider = [&](const TensorPtr& t) {
                    if (!t || t->device() != DeviceType::CUDA)
                        return;
                    if (!is_quantized_type(t->dtype()))
                        return;
                    const auto& shape = t->shape();
                    if (shape.size() != 2)
                        return;
                    const int64_t n = shape[0];
                    const int64_t k = shape[1];
                    if (n <= 0 || k <= 0)
                        return;
                    if (static_cast<size_t>(n) * static_cast<size_t>(k) * sizeof(uint16_t) >
                        kMaxFp16Bytes)
                        return;
                    const int64_t elems = n * k;
                    auto it = picks.find(t->dtype());
                    if (it == picks.end() || elems > it->second.elems)
                        picks[t->dtype()] =
                            CalibCand{t->data(), static_cast<int>(n), static_cast<int>(k), elems};
                };
                consider(weights_.output_weight);
                for (const auto& layer : weights_.layers) {
                    for (const auto& kv : layer.weights)
                        consider(kv.second);
                }
                for (const auto& kv : picks) {
                    calibrate_quant_prefill(kv.first, kv.second.data, kv.second.N, kv.second.K,
                                            calib_m);
                }
            }
        }
    }
#endif
}

bool TransformerEngine::resize_paged_kv_pool() {
    if (!kv_memory_ || !kv_memory_->is_paged())
        return true;  // contiguous mode: nothing to re-size
    return kv_memory_->resize_storage();
}

size_t TransformerEngine::estimate_dequant_scratch_peak_bytes() {
#ifdef USE_CUDA
    size_t peak = 0;
    size_t total = 0;
    // Accumulate the FP16 (N*K*2) dequant footprint of every CUDA quantized
    // weight: the max is the grow-only scratch high-water mark, the sum bounds
    // the persistent per-weight cache. Only CUDA weights can drive the TC path.
    auto consider = [&](const TensorPtr& t) {
        if (!t || t->device() != DeviceType::CUDA)
            return;
        if (!is_quantized_type(t->dtype()))
            return;
        const auto& shape = t->shape();
        if (shape.size() < 2)
            return;
        const int64_t n = shape[0];
        const int64_t k = shape[1];
        if (n <= 0 || k <= 0)
            return;
        const size_t bytes = static_cast<size_t>(n) * static_cast<size_t>(k) * sizeof(uint16_t);
        // Weights above this never take the whole-weight dequant path (see
        // kMaxWholeDequantBytes in kernel_selector.cpp), so they must not size
        // the grow-only scratch: the tied vocab embedding alone would reserve
        // ~780 MB and starve prefill at long context.
        constexpr size_t kMaxWholeDequantBytes = 256ULL * 1024 * 1024;
        if (bytes > kMaxWholeDequantBytes)
            return;
        if (bytes > peak)
            peak = bytes;
        total += bytes;
    };
    consider(weights_.token_embedding);
    consider(weights_.output_weight);
    for (const auto& layer : weights_.layers) {
        for (const auto& kv : layer.weights)
            consider(kv.second);
    }
    cuda::set_dequant_scratch_peak_bytes(peak);
    cuda::set_dequant_total_fp16_bytes(total);
    return peak;
#else
    return 0;
#endif
}

LayerExecutionContext TransformerEngine::make_layer_context(int layer_idx,
                                                            const ForwardRequest& req,
                                                            DeviceTarget dev) const {
    return LayerExecutionContext{model_.config(), weights_.layers[layer_idx], req, layer_idx, dev};
}

TensorPtr TransformerEngine::forward_layers(const TensorPtr& hidden, const ForwardRequest& req) {
    const int seq_len = req.n_tokens;
    const int64_t start_pos = req.start_pos;

    // DFlash/DSPark: when capturing per-layer hiddens, drop the graph path (it
    // packs the whole forward into one kernel) and reset the cache so only this
    // forward's layers are retained.
    if (captures_layer_hiddens()) {
        layer_hiddens_.clear();
    }
    // Paged KV storage keeps K/V in per-sequence pages, so the whole-layer
    // tensors behind KVCache::get_key_filled()/get_value_filled() are null and
    // the graph's get_k/get_v ops would dereference them. Fall back to the
    // imperative path, which resolves K/V through KVMemory and handles paging.
    auto* kv_mem = kv_memory();
    const bool paged_kv = kv_mem && kv_mem->is_paged();
    // 混合 offload(部分层在 CPU)时, 要求全层同设备的引擎(见
    // graph_requires_full_offload)必须走 imperative: graph 节点的 dst 是按
    // GPU 布局预分配的, CPU 层内核会越界。
    bool all_layers_cuda = true;
    for (const auto& d : layer_devices_) {
        if (d.type != DeviceType::CUDA) {
            all_layers_cuda = false;
            break;
        }
    }
    // Prefill 走图既无 CUDA-Graph 捕获收益（device_scalars_active_ 只在 decode 为真），
    // 又在 chunked prefill 下因每块 seq_len 不同反复重建图（build 开销远大于单次执行），
    // 且历史上引发过 prefill 数值分歧。故强制 prefill 走命令式，仅 decode 走图。
    const bool use_graph = use_graph_ && !req.is_prefill && !captures_layer_hiddens() &&
                           !paged_kv && (all_layers_cuda || !graph_requires_full_offload());
    if (use_graph_ && !use_graph && graph_requires_full_offload() && !all_layers_cuda) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true)) {
            LOG_WARN(
                "CUDA graph disabled: hybrid offload (some layers on CPU) is not "
                "supported by " +
                name() + " graph decode; running imperative");
        }
    }

    // Graph 执行。builder 由 ExecutionPlan 在构造时决定, 执行期不再按架构名查表。
    // 不支持 graph 的架构直接退回 imperative, 不使用 placeholder builder。
    if (use_graph) {
        if (!graph_runtime_.has_builder()) {
            LOG_WARN("Graph execution not supported by plan " + plan_.plan_id() +
                     ", falling back to imperative mode");
        } else {
            auto key = GraphKey::from_request(req, plan_.plan_id(), gpu_layers_, hidden->device());
            return graph_runtime_.run(hidden, req, key, model_.config(), weights_, kv_cache_,
                                      layer_devices_, model_.device());
        }
    }

    // Imperative execution (original path)
    const auto& cfg = model_.config();
    auto t0 = std::chrono::steady_clock::now();
#ifdef USE_CUDA
    // Reference total for the leaf-sum residual. Must NOT nest with the leaf
    // probes: it is meant to be read as "whole forward" against their sum.
    SyncScopeTimer t_total("out/0_forward_total");
    // TEMP diagnostic (FORGE_STEP_GPU_TIME=1): GPU busy time of one imperative
    // forward on stream 0. Measurement only — forces a per-step drain.
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    static const bool step_gpu_time = (std::getenv("FORGE_STEP_GPU_TIME") != nullptr);
    if (step_gpu_time) {
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
        cudaEventRecord(ev0, 0);
    }
#endif

    auto cur_hidden = hidden;
    if (captures_layer_hiddens()) {
        // Index convention, matching vLLM's aux hidden states: index 0 is the
        // embedding, index k is the OUTPUT of layer k. See the note after the
        // layer loop for why this is the OUTPUT and not the input.
        layer_hiddens_.reserve(cfg.num_layers + 1);
        layer_hiddens_.push_back(cur_hidden);
    }

    // ---- Chunked prefill (SWA ring-buffer overflow guard) ----
    // A single forward whose seq_len exceeds the SWA window makes
    // KVCache::update() write the whole block linearly past the ring's
    // physical boundary: rows [window, seq_len) overwrite the oldest slots
    // while ring_cursor_ advances to seq_len % window, so get_key_filled()'s
    // two-segment reorder returns a window whose tail is the sequence's OLDEST
    // tokens instead of its newest -- attention reads K/V misaligned with
    // their positions and output turns to garbage from the turn whose prompt
    // first crosses the window. Splitting the imperative pass into chunks of
    // at most min(n_ubatch, window) keeps every ring update inside the window
    // and mirrors forward_batch's split_batch semantics: each chunk runs all
    // layers with causal masking against the KV written so far, and only the
    // last chunk's row is ever sampled. Skipped when capturing layer hiddens
    // (DFlash needs the whole sequence in one pass) and on the paged-KV path
    // (no ring buffers there; it bypasses KVCache::update entirely).
    int chunk_len = seq_len;
    if (seq_len > 1 && !captures_layer_hiddens() && !paged_kv) {
        bool has_ring = false;
        for (int l = 0; l < cfg.num_layers && !has_ring; ++l)
            has_ring = kv_cache_.use_ring_buffer(l);
        if (has_ring) {
            int ub = ctx_.params().n_ubatch > 0 ? ctx_.params().n_ubatch : 256;
            if (!handles_ring_prefill_chunks()) {
                // Legacy path: ring KV writes happen inside forward_layer, so the
                // chunk must stay within the ring window to avoid wrapping.
                if (kv_cache_.window_size() > 0)
                    ub = std::min(ub, kv_cache_.window_size());
            }
            // Ring-split (FORGE_RING_SPLIT_ATTN) handles window wrapping per-layer
            // inside attention, so the engine chunk can follow n_ubatch too.
            // Measured at pp1025: chunking into 512+513 is ~4-5% slower than one
            // M=1025 chunk (per-chunk activation quantize + launch overhead; the
            // 9-tile total is unchanged). Keep single-chunk by default; opt in via
            // FORGE_RING_SPLIT_CHUNK=1 for A/B.
            if (handles_ring_prefill_chunks() && !std::getenv("FORGE_RING_SPLIT_CHUNK"))
                ub = seq_len;
            chunk_len = std::min(seq_len, ub);
        }
    }
    const int n_chunks =
        chunk_len > 0 ? static_cast<int>((seq_len + chunk_len - 1) / chunk_len) : 1;
    std::vector<ForwardRequest> chunk_reqs;
    chunk_reqs.reserve(n_chunks);
    if (n_chunks > 1) {
        for (int off = 0; off < seq_len; off += chunk_len) {
            ForwardRequest creq = req;
            creq.n_tokens = std::min(chunk_len, seq_len - off);
            creq.start_pos = req.start_pos + off;
            chunk_reqs.push_back(std::move(creq));
        }
    } else {
        chunk_reqs.push_back(req);
    }

    std::vector<TensorPtr> chunk_outs;
    chunk_outs.reserve(n_chunks);
    for (int ci = 0; ci < n_chunks; ++ci) {
        const ForwardRequest& creq = chunk_reqs[ci];
        auto c_hidden =
            n_chunks > 1 ? slice_rows(hidden, static_cast<int64_t>(ci) * chunk_len, creq.n_tokens)
                         : hidden;
        bool layer_sync = false;
        double layer_t_prev = 0.0;
#ifdef USE_CUDA
        layer_sync = std::getenv("FORGE_LAYER_SYNC") != nullptr;
#endif
        for (int layer = 0; layer < cfg.num_layers; ++layer) {
            DeviceTarget layer_dev = layer_device_target(layer);
#ifdef USE_CUDA
            if (layer_dev.is_cuda())
                cudaSetDevice(layer_dev.device_id);
#endif
            c_hidden = transfer_hidden(c_hidden, layer_dev);
            {
                PERF_SCOPE_FMT("forward/layer_%d", layer);
                SET_PERF_CONTEXT(creq.seq_id, "layer", layer, layer_dev.is_cuda() ? "cuda" : "cpu",
                                 creq.n_tokens);
                // No sync-scope probe here on purpose: it would wrap the per-phase
                // probes inside DflashEngine::forward_layer, and a leaf timer that
                // contains other leaf timers double counts.
                c_hidden = forward_layer(c_hidden, make_layer_context(layer, creq, layer_dev));
            }
            // Diagnostic (FORGE_LAYER_SYNC=1): drain the stream after every layer
            // so the printed delta is that layer's real device time rather than
            // the host enqueue time (which is all the async scopes can see).
#ifdef USE_CUDA
            {
                static const bool layer_sync = std::getenv("FORGE_LAYER_SYNC") != nullptr;
                if (layer_sync) {
                    cudaDeviceSynchronize();
                    const double t = std::chrono::duration<double, std::milli>(
                                         std::chrono::steady_clock::now().time_since_epoch())
                                         .count();
                    if (layer == 0)
                        fprintf(stderr, "[layer-sync] begin\n");
                    else
                        fprintf(stderr, "[layer-sync] L%02d %.3f ms\n", layer, t - layer_t_prev);
                    layer_t_prev = t;
                }
            }
#endif
            if (!c_hidden) {
                fprintf(stderr, "[FATAL] Layer %d returned NULL!\n", layer);
                fflush(stderr);
                return nullptr;
            }
            // Nanbeige loop: apply the final RMSNorm at each loop boundary
            // except the last, matching llama.cpp's `loop_norm`.
            if (cfg.loop_shift > 0 && cfg.loop_final_norm && weights_.output_norm &&
                (layer + 1) % cfg.loop_shift == 0 && layer + 1 < cfg.num_layers) {
                PERF_SCOPE("forward/loop_norm");
                if (c_hidden->device() != weights_.output_norm->device())
                    c_hidden =
                        transfer_hidden(c_hidden, DeviceTarget(weights_.output_norm->device()));
                c_hidden = ops::rms_norm(c_hidden, weights_.output_norm, cfg.rms_norm_eps);
            }
            if (captures_layer_hiddens()) {
                // Index layer+1 is this layer's OUTPUT. That is what a DFlash/DSpark
                // `target_layers = [k, ...]` entry denotes upstream: vLLM calls
                // `_maybe_add_hidden_state` AFTER `layer(...)` returns and records
                // `hidden_states + residual` under `idx + 1`, so index k is layer k's
                // output, and concatenates the selected layers in that order.
                //
                // This used to capture the layer INPUT (the HF `hidden_states[i]`
                // reading), which makes index k the output of layer k-1 and puts
                // every encoder feature one whole layer early. Measured on
                // MiniCPM5-2B + DSpark, shifting to the output convention moved
                // position-0 acceptance 24.7% -> 21.3%, i.e. within noise, so it was
                // not the cause of the low acceptance on this pair. It is still fixed:
                // the checkpoints were trained against the output convention, and a
                // one-layer shift on the deeper entries of the list is exactly where
                // it would start to matter.
                layer_hiddens_.push_back(c_hidden);
            }
        }
        if (n_chunks > 1)
            chunk_outs.push_back(c_hidden);
        else
            cur_hidden = c_hidden;
    }
    if (n_chunks > 1)
        cur_hidden = concat_rows(chunk_outs);

    // Use unified weights for output norm and projection
    auto output_norm = weights_.output_norm;
    {
        PERF_SCOPE("forward/output_norm");
        SyncScopeTimer t_outnorm("out/1_output_norm");
        if (output_norm && cur_hidden->device() != output_norm->device())
            cur_hidden = transfer_hidden(cur_hidden, DeviceTarget(output_norm->device()));
        cur_hidden = ops::rms_norm(cur_hidden, output_norm, cfg.rms_norm_eps);
    }
    // Post-final-norm hidden (LM-head input feature), stashed for the MTP
    // draft module. One [M, H] tensor per forward is cheap.
    last_hidden_ = cur_hidden;

    auto output_weight = weights_.output_weight;
    if (!output_weight && cfg.tie_embeddings) {
        output_weight = weights_.token_embedding;
    }
    // FORGE_HEAD_DUMP=1: forward_layers is the head path actually taken by
    // forward_request (project_output_decode / forward_batch are not used for
    // single-sequence prefill). Compare with llama-debug's "result_norm".
    if (std::getenv("FORGE_HEAD_DUMP")) {
        auto te = model_.weights().get("token_embedding");
        fprintf(stderr,
                "[head] ow=%p dt=%d dev=%d shape=%lldx%lld te=%p dt=%d dev=%d same=%d tie=%d "
                "norm=%p hdev=%d\n",
                output_weight ? (void*)output_weight->data() : nullptr,
                output_weight ? (int)output_weight->dtype() : -1,
                output_weight ? (int)output_weight->device() : -1,
                output_weight && output_weight->shape().size() > 1 ? output_weight->shape()[0] : 0,
                output_weight && output_weight->shape().size() > 1 ? output_weight->shape()[1] : 0,
                te ? (void*)te->data() : nullptr, te ? (int)te->dtype() : -1,
                te ? (int)te->device() : -1,
                (output_weight && te && output_weight->data() == te->data()) ? 1 : 0,
                (int)cfg.tie_embeddings,
                weights_.output_norm ? (void*)weights_.output_norm->data() : nullptr,
                (int)cur_hidden->device());
        TensorPtr hc = cur_hidden;
        if (hc->device() == DeviceType::CUDA) {
            auto cpu = std::make_shared<Tensor>(DataType::FP32, hc->shape(), DeviceType::CPU);
            cpu->copy_from(*hc);
            hc = cpu;
        }
        const int64_t rows = hc->shape()[0];
        const int64_t cols = hc->shape().back();
        const float* hp = static_cast<const float*>(hc->data()) + (rows - 1) * cols;
        double s = 0.0;
        for (int64_t i = 0; i < cols; ++i)
            s += hp[i];
        fprintf(stderr, "[head-norm] rows=%lld cols=%lld sum=%.6f first= %.6f %.6f %.6f\n",
                (long long)rows, (long long)cols, s, hp[0], hp[1], hp[2]);
    }
    // CPU: output_weight keeps its native quantized format in ModelWeights::init()
    // (Q4_0/Q8_0/Q4_1/Q4_K/Q6_K supported), dispatched to fused GEMV kernels by matmul_transB.
    if (std::getenv("FORGE_VERIFY_HEAD") && output_weight) {
        // TEMP: compare native head vs Q8_0 requant vs exact FP32 scalar dot.
        int64_t hrow_idx = static_cast<int64_t>(cur_hidden->shape()[0]) - 1;
        auto hrow = gather_rows(cur_hidden, {hrow_idx});
        auto f32 = is_quantized_type(output_weight->dtype()) ? ops::dequantize_weight(output_weight)
                                                             : output_weight;
        auto q8 = ops::quantize_q8_0_weight(f32);
        auto lq = ops::matmul_transB(hrow, q8);
        auto ln = ops::matmul_transB(hrow, output_weight);
        const int64_t V = static_cast<int64_t>(f32->shape()[0]);
        const int64_t K = static_cast<int64_t>(f32->shape()[1]);
        const float* wf = static_cast<const float*>(f32->data());
        const float* xr = static_cast<const float*>(hrow->data());
        const float* pq = static_cast<const float*>(lq->data());
        const float* pn = static_cast<const float*>(ln->data());
        std::vector<double> ref((size_t)V);
        for (int64_t v = 0; v < V; ++v) {
            const float* wr = wf + v * K;
            double s = 0.0;
            for (int64_t k = 0; k < K; ++k)
                s += (double)wr[k] * (double)xr[k];
            ref[(size_t)v] = s;
        }
        auto top = [&](auto get, int n) {
            std::vector<int> ord((size_t)V);
            for (int64_t v = 0; v < V; ++v)
                ord[(size_t)v] = (int)v;
            std::partial_sort(ord.begin(), ord.begin() + n, ord.end(),
                              [&](int a, int b) { return get(a) > get(b); });
            std::string s;
            for (int i = 0; i < n; ++i)
                s += " " + std::to_string(ord[i]) + ":" + std::to_string((double)get(ord[i]));
            return s;
        };
        std::fprintf(stderr, "[verify-head] ref:%s\n",
                     top([&](int v) { return ref[(size_t)v]; }, 5).c_str());
        std::fprintf(stderr, "[verify-head] nat:%s\n",
                     top([&](int v) { return (double)pn[v]; }, 5).c_str());
        std::fprintf(stderr, "[verify-head] q8 :%s\n",
                     top([&](int v) { return (double)pq[v]; }, 5).c_str());
    }
    if (output_weight) {
        // output_weight->device() returns DeviceType; implicit conversion to DeviceTarget
        cur_hidden = transfer_hidden(cur_hidden, DeviceTarget(output_weight->device()));
    }
    TensorPtr logits;
    {
        PERF_SCOPE("forward/output_proj");
        SyncScopeTimer t_outproj("out/2_output_proj");
        // Optional LM head row window (set_lm_head_window). The slice is a
        // zero-copy view: a quantized row is a whole number of blocks, so the
        // row offset is byte-exact and the kernels just see a shifted weight
        // pointer with N = rows. Skips both the weight traffic and the logits
        // D2H for every vocab row outside the window.
        TensorPtr head_w = output_weight;
        if (output_weight && lm_head_rows_ > 0) {
            const int total = static_cast<int>(output_weight->shape()[0]);
            const int start = std::min(lm_head_start_, total);
            const int rows = std::min(lm_head_rows_, total - start);
            if (rows > 0 && rows < total) {
                head_w = std::make_shared<Tensor>(output_weight->slice(0, start, start + rows));
            }
        }
        // Specialized output_proj kernel for decode (M=1, large N).
        // M > 1 deliberately stays on the generic path: the split-K
        // output_proj kernel measured ~10x slower than the MMQ dp4a kernel that
        // matmul_transB picks for small M (A/B: 3.9 vs 5.3 tok/s end-to-end on
        // MiniCPM5-2B + DSpark), so it is only worth it for M == 1.
        if (head_w && head_w->device() == DeviceType::CUDA && seq_len == 1) {
            int K = static_cast<int>(head_w->shape()[1]);
            int N = static_cast<int>(head_w->shape()[0]);
            logits = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{1, N},
                                              DeviceType::CUDA);
#ifdef USE_CUDA
            auto dtype = head_w->dtype();
            if (dtype == DataType::Q4_0) {
                // Q8_1+dp4a kernel (graph path's choice) avoids the scalar
                // q4_unpack loop, cudaMemsetAsync and 152K atomicAdds.
                // FORGE_NO_DP4A_HEAD restores the scalar path for A/B.
                if (std::getenv("FORGE_NO_DP4A_HEAD") == nullptr) {
                    cuda::launch_output_proj_q4_0_q8_1(
                        static_cast<const float*>(cur_hidden->data()), head_w->data(),
                        static_cast<float*>(logits->data()), K, N);
                } else {
                    cuda::launch_output_proj_q4_0(static_cast<const float*>(cur_hidden->data()),
                                                  head_w->data(),
                                                  static_cast<float*>(logits->data()), K, N);
                }
            } else if (dtype == DataType::Q4_K) {
                // Q8_1+dp4a cooperative split-K kernel: no memset, no 248K
                // atomicAdds, all lanes busy on the (super-block, iqs) task
                // space. FORGE_NO_DP4A_Q4K_HEAD restores the scalar path for A/B.
                if (std::getenv("FORGE_NO_DP4A_Q4K_HEAD") == nullptr && K % 256 == 0) {
                    cuda::launch_output_proj_q4_k_q8_1(
                        static_cast<const float*>(cur_hidden->data()), head_w->data(),
                        static_cast<float*>(logits->data()), K, N);
                } else {
                    // Small-K decode (<= 32 Q4_K blocks per row, e.g. Maple
                    // K=2048): the split-K kernel maps one lane to one block, so
                    // only 8/32 lanes carry a row and every token pays a
                    // cudaMemsetAsync plus atomicAdd. The cooperative kernel keeps
                    // all 32 lanes busy and writes each row directly.
                    // FORGE_NO_HEAD_COOPERATIVE=1 restores the split-K path.
                    const int blocks_per_row = (K + 255) / 256;
                    static const bool no_head_coop =
                        (std::getenv("FORGE_NO_HEAD_COOPERATIVE") != nullptr);
                    if (blocks_per_row <= 32 && !no_head_coop) {
                        cuda::launch_output_proj_q4_k_cooperative(
                            static_cast<const float*>(cur_hidden->data()), head_w->data(),
                            static_cast<float*>(logits->data()), K, N);
                    } else {
                        cuda::launch_output_proj_q4_k(static_cast<const float*>(cur_hidden->data()),
                                                      head_w->data(),
                                                      static_cast<float*>(logits->data()), K, N);
                    }
                }
            } else if (dtype == DataType::Q5_K) {
                cuda::launch_output_proj_q5_k(static_cast<const float*>(cur_hidden->data()),
                                              head_w->data(), static_cast<float*>(logits->data()),
                                              K, N);
            } else if (dtype == DataType::Q6_K) {
                // Q8_1+dp4a kernel (same math as the decode graph's Q6_K GEMV,
                // bit-identical per row) replaces the scalar FP32 cooperative
                // kernel: measured ~129 -> 168 GB/s on a 152064x3584 Q6_K head.
                // FORGE_NO_DP4A_Q6K_HEAD restores the scalar path for A/B.
                if (std::getenv("FORGE_NO_DP4A_Q6K_HEAD") == nullptr) {
                    cuda::launch_output_proj_q6_k_q8_1(
                        static_cast<const float*>(cur_hidden->data()), head_w->data(),
                        static_cast<float*>(logits->data()), K, N);
                } else {
                    cuda::launch_output_proj_q6_k(static_cast<const float*>(cur_hidden->data()),
                                                  head_w->data(),
                                                  static_cast<float*>(logits->data()), K, N);
                }
            } else {
                logits = ops::matmul_transB(cur_hidden, head_w);
            }
#endif
        } else if (!req.return_all_logits && seq_len > 1 && !sparse_logits_disabled()) {
            // Sparse logits (prefill): only the final position's row is ever
            // consumed. Projecting all seq_len rows costs seq_len× the GEMM
            // FLOPs and materializes a [seq_len, vocab] FP32 buffer (≈5 GB at
            // 8k ctx / 151936 vocab) before a full D2H copy. Callers that need
            // every row (spec-decode verify, Python surface) set
            // return_all_logits explicitly.
            auto last_row = gather_rows(cur_hidden, {static_cast<int64_t>(seq_len) - 1});
            logits = ops::matmul_transB(last_row, head_w);
        } else {
            logits = ops::matmul_transB(cur_hidden, head_w);
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
#ifdef USE_CUDA
    if (step_gpu_time && ev0) {
        cudaEventRecord(ev1, 0);
        cudaEventSynchronize(ev1);
        float ms = 0.f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        static int n = 0;
        static double acc = 0;
        acc += ms;
        if (++n % 16 == 0) {
            std::fprintf(stderr, "[step-gpu] imperative avg %.3f ms over 16 steps\n", acc / 16);
            acc = 0;
        }
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
    }
#endif
#if defined(FORGE_PROFILING) && FORGE_PROFILING == 1
    LOG_INFO("Forward total: " + std::to_string((int)total_ms) + "ms (seq_len=" +
             std::to_string(seq_len) + ", start_pos=" + std::to_string(start_pos) + ")");
#endif

    // TEMP diagnostic (FORGE_LOGITS_DUMP=1): top-8 logits of the last row, so
    // run-to-run variation can be measured quantitatively (text A/B is unusable
    // when the top-2 are near-tied).
    {
        static const bool dl2 = std::getenv("FORGE_LOGITS_DUMP") != nullptr;
        if (dl2 && logits) {
            auto lc = logits;
            if (lc->device() == DeviceType::CUDA) {
                lc = std::make_shared<Tensor>(DataType::FP32, logits->shape(), DeviceType::CPU);
                lc->copy_from(*logits);
            }
            const int vs = static_cast<int>(lc->shape().back());
            const int rows = static_cast<int>(lc->shape()[0]);
            const float* ld =
                static_cast<const float*>(lc->data()) + static_cast<int64_t>(rows - 1) * vs;
            std::vector<int> ord(vs);
            for (int v = 0; v < vs; ++v)
                ord[v] = v;
            std::sort(ord.begin(), ord.end(), [&](int a, int b) { return ld[a] > ld[b]; });
            std::fprintf(stderr, "[logits-dump] seq=%d pos=%lld", seq_len,
                         static_cast<long long>(start_pos));
            for (int i = 0; i < 8; ++i)
                std::fprintf(stderr, " %d:%.6f", ord[i], ld[ord[i]]);
            std::fprintf(stderr, "\n");
        }
    }

    return logits;
}

void TransformerEngine::apply_rope_standard(const float* q_data, const float* k_data, float* q_out,
                                            float* k_out, int seq_len, int num_heads,
                                            int num_kv_heads, int head_dim, int64_t start_pos,
                                            float theta) {
    int half_dim = head_dim / 2;
    int q_stride = num_heads * head_dim;
    int k_stride = num_kv_heads * head_dim;
    for (int s = 0; s < seq_len; ++s) {
        for (int h = 0; h < num_heads; ++h) {
            for (int d = 0; d < half_dim; ++d) {
                float freq = 1.0f / std::pow(theta, 2.0f * d / head_dim);
                float angle = (start_pos + s) * freq;
                float cos_a = std::cos(angle);
                float sin_a = std::sin(angle);

                int q_idx0 = s * q_stride + h * head_dim + d;
                int q_idx1 = q_idx0 + half_dim;

                q_out[q_idx0] = q_data[q_idx0] * cos_a - q_data[q_idx1] * sin_a;
                q_out[q_idx1] = q_data[q_idx0] * sin_a + q_data[q_idx1] * cos_a;

                if (h < num_kv_heads) {
                    int k_idx0 = s * k_stride + h * head_dim + d;
                    int k_idx1 = k_idx0 + half_dim;

                    k_out[k_idx0] = k_data[k_idx0] * cos_a - k_data[k_idx1] * sin_a;
                    k_out[k_idx1] = k_data[k_idx0] * sin_a + k_data[k_idx1] * cos_a;
                }
            }
        }
    }
}

TensorPtr TransformerEngine::expand_kv_heads(const TensorPtr& kv, int seq_len, int num_heads,
                                             int num_kv_heads, int head_dim, DeviceType dev) {
    int kv_groups = num_heads / num_kv_heads;
    auto expanded = std::make_shared<Tensor>(
        DataType::FP32, std::vector<int64_t>{seq_len, num_heads * head_dim}, dev);

    if (dev == DeviceType::CUDA) {
#ifdef USE_CUDA
        cuda::launch_expand_kv(static_cast<const float*>(kv->data()),
                               static_cast<float*>(expanded->data()), seq_len, num_heads,
                               num_kv_heads, head_dim);
#endif
    } else {
        const float* kv_data = static_cast<const float*>(kv->data());
        float* out_data = static_cast<float*>(expanded->data());
        forge::cpu::expand_kv_heads_f32(kv_data, out_data, seq_len, num_heads, num_kv_heads,
                                        head_dim);
    }

    return expanded;
}

}  // namespace forge
