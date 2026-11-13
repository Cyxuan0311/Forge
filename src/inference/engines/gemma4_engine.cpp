#include "forge/engines/gemma4_engine.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>

#include "forge/cuda_kernels.h"
#include "forge/cuda_mem_pool.h"
#include "forge/inference/forward_request.h"
#include "forge/inference/graph/batch_graph_hooks.h"
#include "forge/inference/layers/gemma4_moe.h"
#include "forge/inference/tensor_device_utils.h"
#include "forge/inference_batch.h"
#include "forge/kv_cache_dtype.h"
#include "forge/kv_memory.h"
#include "forge/logger.h"
#include "forge/operators.h"
#include "forge/perf_profiler.h"
#include "cpu/common/thread_pool.h"

#ifdef USE_CUDA
#    include <cuda_runtime.h>
#    include "forge/backend.h"
#endif

namespace forge {

namespace {

// Available host RAM in bytes (Linux: /proc/meminfo "MemAvailable").
// Returns 0 when it cannot be determined, so the caller keeps the requested
// context rather than guessing: a wrong guess means either a needlessly short
// context or an OOM kill of the whole process. Mirrors the identically named
// helper in transformer_engine.cpp.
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

Gemma4Engine::Gemma4Engine(Model& model, InferenceContext& ctx)
    : TransformerEngine(model, ctx), attention_(kv_cache_) {
    if (!init_weights()) {
        throw std::runtime_error("Gemma4Engine: failed to initialize weights");
    }
}

bool Gemma4Engine::init_weights() {
    if (!weights_.init(model_.weights(), model_.config())) {
        return false;
    }
    // Load proportional RoPE frequency factors for full-attention layers.
    // The GGUF stores rope_freqs per full-attention layer (e.g., blk.4.rope_freqs.weight),
    // NOT as a global tensor. Layer 0 is SWA and has no rope_freqs, so we must search
    // for the first full-attention layer that has it.
    TensorPtr rope_freqs = model_.weights().get("rope_freqs");
    if (!rope_freqs) {
        const auto& cfg = model_.config();
        for (int i = 0; i < cfg.num_layers; ++i) {
            bool is_swa = (i < (int)cfg.swa_layers.size() && cfg.swa_layers[i] == 1);
            if (!is_swa) {
                rope_freqs = weights_.layers[i].get("rope_freqs");
                if (rope_freqs) break;
            }
        }
    }
    if (rope_freqs) {
        if (is_quantized_type(rope_freqs->dtype())) {
            rope_freqs = ops::dequantize_weight(rope_freqs);
        }
        LOG_INFO("rope_freqs loaded: shape=" + std::to_string(rope_freqs->shape()[0]));
    } else {
        LOG_WARN("rope_freqs NOT found in weights for Gemma4");
    }
    attention_.set_rope_freqs(rope_freqs);

    return true;
}

void Gemma4Engine::init_kv_cache(const ModelConfig& cfg) {
    if (kv_cache_initialized())
        return;

    // reset() clears the "initialized" flag but deliberately KEEPS the buffers
    // allocated (KVCache::reset only zeroes contents), so the next turn must
    // reuse them rather than size and allocate a second set. This matters more
    // now that sizing is VRAM-derived: re-running the fit after warmup -- when
    // activations, workspaces and kernel caches have already claimed their VRAM
    // -- measured 124 MB free against a 278 MB reservation and collapsed the
    // context to 256 tokens, discarding the 116736-token cache just built.
    // TransformerEngine::init_kv_cache has the equivalent guard; it was missing
    // here, and the old fixed 4096 cap hid the symptom (re-allocating 144 MB
    // looked like harmless noise).
    if (kv_cache_.nbytes() > 0 && kv_cache_.max_seq_len() > 0) {
        LOG_INFO("KV cache reusing resident buffers: max_seq_len=" +
                 std::to_string(kv_cache_.max_seq_len()) + ", " +
                 std::to_string(kv_cache_.nbytes() / (1024 * 1024)) + " MB");
        set_kv_cache_initialized(true);
        return;
    }

    // ---- Context length: explicit -c wins, else the model's trained length ----
    // This used to be hard-capped at 4096 regardless of both, so a 128K-native
    // model silently ran at 1/32 of its context and -c was ignored entirely.
    // The cap was there to stop an OOM on a big card, which the memory fit below
    // now handles properly instead of a fixed number.
    int kv_max_seq = cfg.max_seq_len;
    if (kv_cache_max_seq_len_ > 0) {
        kv_max_seq = kv_cache_max_seq_len_;
        if (kv_max_seq > cfg.max_seq_len) {
            LOG_WARN("Requested context " + std::to_string(kv_max_seq) +
                     " exceeds the model trained context " + std::to_string(cfg.max_seq_len) +
                     " -- possible training context overflow (needs RoPE scaling)");
        }
        LOG_INFO("KV cache max_seq_len set to " + std::to_string(kv_max_seq) +
                 " (user --ctx-size)");
    }

    // ---- KV device ----
    // Paged mode now serves attention from the fused paged kernels on BOTH the
    // prefill (attend_paged_prefill) and decode (attend_paged_decode) paths, so
    // the page pool itself can live on CUDA. That is what removes the per-layer
    // window materialization (a CUDA-backed pool has no host/device row mirror,
    // read_window_* serves host pools only) and the write-side D2H staging.
    // Kept on the host when the fused kernels cannot serve the configured KV:
    // asymmetric -ctk/-ctv (no decode counterpart) and FP8 (needs per-layer
    // scales the fused decode does not take).
    const bool paged = kv_memory_ && kv_memory_->is_paged();

    // layer_devices_ is the source of truth, not gpu_layers_: -1 means "auto =
    // all layers on GPU", and comparing that against num_layers made the KV
    // cache land on the CPU, get allocated there, and then be copied to the GPU
    // by set_layer_devices() below. Mixed placement keeps KV on the CPU, since
    // attention for CPU-resident layers would otherwise fault on device pointers.
    bool all_layers_cuda = !layer_devices_.empty();
    for (const auto& t : layer_devices_) {
        if (!t.is_cuda()) {
            all_layers_cuda = false;
            break;
        }
    }
    const KVCacheDType k_type = kv_cache_type_config_.type_k;
    const KVCacheDType v_type = kv_cache_type_config_.type_v;
    const bool fused_dtype_pair =
        k_type == v_type && (k_type == KVCacheDType::FP32 || k_type == KVCacheDType::F16 ||
                             k_type == KVCacheDType::Q8_0 || k_type == KVCacheDType::Q4_0);
    // Diagnostic A/B (FORGE_GEMMA4_PAGED_HOST_POOL=1): keep the historical
    // host-backed page pool, i.e. the materialized read path. Isolates the fused
    // paged kernels from any other variable when a paged result looks wrong.
    const bool force_host_pool = std::getenv("FORGE_GEMMA4_PAGED_HOST_POOL") != nullptr;
    DeviceType kv_dev = DeviceType::CPU;
    if (ctx_.params().offload_kqv && all_layers_cuda && (!paged || (fused_dtype_pair && !force_host_pool)))
        kv_dev = DeviceType::CUDA;
    if (paged && kv_dev == DeviceType::CPU)
        LOG_INFO("Gemma4 paged KV: keeping the page pool on the host (fused paged "
                 "kernels cannot serve this KV dtype pair, or FORGE_GEMMA4_PAGED_HOST_POOL=1)");

    // Gemma4: per-layer KV cache with different head dimensions
    // Full-attention layers use head_dim, SWA layers use head_dim_swa
    // SWA layers without own KV reuse the nearest full-attention layer's KV
    std::vector<int> kv_dims(cfg.num_layers, 0);
    for (int i = 0; i < cfg.num_layers; ++i) {
        if (i < cfg.n_layer_kv_from_start) {
            bool is_swa = (i < (int)cfg.swa_layers.size() && cfg.swa_layers[i] == 1);
            int hd = is_swa ? cfg.head_dim_swa : cfg.head_dim;
            int n_kv = cfg.kv_heads_for_layer(i, is_swa);
            kv_dims[i] = n_kv * hd;
        }
        // else: no own KV, will reuse from another layer; kv_dims[i] stays 0
    }

    // Phase 6 policy: SlidingWindow layers (swa_layers[i] == 1) use ring buffer
    // eviction; full-attention layers grow linearly. Decided BEFORE sizing so a
    // SWA layer can be allocated only window_size rows.
    // Diagnostic A/B (FORGE_NO_SWA_RING=1): keep SWA layers on the growing
    // (non-evicting) store so the ring-buffer wrap path can be isolated.
    // Quantized stores force the ring off: a quantized store has no live FP32
    // mirror, and a ring wrap overwrites physical rows below dequantize_layer's
    // incremental cursor, so attention would read stale rows after the context
    // crosses the window. With the ring off, the window is enforced at read
    // time (see Gemma4Attention).
    const bool kv_quantized = kv_cache_type_config_.type_k != KVCacheDType::FP32 ||
                              kv_cache_type_config_.type_v != KVCacheDType::FP32;
    if (kv_quantized && cfg.n_swa > 0 && !std::getenv("FORGE_NO_SWA_RING")) {
        LOG_INFO(
            "Quantized KV cache (--kv-cache-dtype): SWA ring buffer disabled, sliding "
            "window enforced at read time");
    }
    const bool swa_ring = cfg.n_swa > 0 && !kv_quantized && !std::getenv("FORGE_NO_SWA_RING");

    // ---- Memory-aware fit (the reason the old fixed cap existed) ----
    // Per-token cost is NOT uniform: a ring-buffered SWA layer holds at most
    // window_size rows no matter how long the context is, so only the
    // full-attention layers scale with -c. Sizing those by the requested context
    // and letting VRAM decide is what lets -c reach the model's real length
    // instead of stopping at the first number that did not OOM.
    // Skipped in paged mode: no contiguous cache is allocated there and the
    // page pool sizes itself from the free device budget (mirrors
    // TransformerEngine::init_kv_cache).
    size_t per_token_bytes = 0;
    for (int i = 0; i < cfg.num_layers; ++i) {
        if (kv_dims[i] <= 0)
            continue;
        // Only Full layers grow with the context; a ring layer is bounded.
        const bool is_swa = (i < (int)cfg.swa_layers.size() && cfg.swa_layers[i] == 1);
        if (swa_ring && is_swa)
            continue;
        per_token_bytes += 2ull * kv_dims[i] * sizeof(float);  // K and V
    }
    if (swa_ring) {
        // Ring layers contribute a fixed cost, independent of the context.
        const int64_t window_rows = std::min<int64_t>(kv_max_seq, cfg.n_swa);
        for (int i = 0; i < cfg.num_layers; ++i) {
            if (kv_dims[i] <= 0)
                continue;
            const bool is_swa = (i < (int)cfg.swa_layers.size() && cfg.swa_layers[i] == 1);
            if (is_swa)
                per_token_bytes += 2ull * kv_dims[i] * sizeof(float) * window_rows;
        }
    }

    if (!paged && per_token_bytes > 0) {
        // A fixed margin plus one micro-batch of prefill activations, so a long
        // prefill cannot OOM on top of the KV cache. Mirrors TransformerEngine.
        const int n_ubatch = ctx_.params().n_ubatch > 0 ? ctx_.params().n_ubatch : 256;
        const size_t activation_bytes =
            static_cast<size_t>(n_ubatch) *
            (static_cast<size_t>(cfg.hidden_dim) +
             static_cast<size_t>(cfg.num_heads) * static_cast<size_t>(cfg.head_dim)) *
            sizeof(float) * 4;
        size_t headroom = 256ull * 1024 * 1024 + activation_bytes;

        size_t usable_mem = 0;
        if (kv_dev == DeviceType::CUDA) {
#ifdef USE_CUDA
            auto backend = BackendManager::instance().get_cuda_backend();
            if (backend)
                usable_mem = backend->device_memory_free();
#endif
        } else {
            // Host KV competes with the page cache and every other process.
            const size_t host_ram = available_system_memory_bytes();
            if (host_ram > 0)
                usable_mem = host_ram / 2;
        }

        if (usable_mem > 0) {
            const size_t available = usable_mem > headroom ? usable_mem - headroom : 0;
            // Ring layers shrink as the context grows (they cap at the window),
            // so the request is re-costed per candidate rather than scaled.
            size_t fixed_bytes = 0;
            if (swa_ring) {
                const int64_t window_rows = std::min<int64_t>(kv_max_seq, cfg.n_swa);
                for (int i = 0; i < cfg.num_layers; ++i) {
                    if (kv_dims[i] <= 0)
                        continue;
                    const bool is_swa = (i < (int)cfg.swa_layers.size() && cfg.swa_layers[i] == 1);
                    if (is_swa)
                        fixed_bytes += 2ull * kv_dims[i] * sizeof(float) * window_rows;
                }
            }
            const size_t growing_bytes = per_token_bytes - fixed_bytes;

            // Largest context that fits, honouring the fixed ring cost.
            int64_t max_by_mem = kv_max_seq;
            if (growing_bytes > 0) {
                const size_t budget = available > fixed_bytes ? available - fixed_bytes : 0;
                max_by_mem = static_cast<int64_t>(budget / growing_bytes) + 1;  // + window rows
            } else {
                max_by_mem = available >= fixed_bytes ? kv_max_seq : 0;
            }

            if (max_by_mem < kv_max_seq) {
                int reduced = static_cast<int>((max_by_mem / 256) * 256);  // 256-align
                if (reduced < 256)
                    reduced = 256;
                LOG_WARN("Memory fits " + std::to_string(max_by_mem) + " tokens of KV cache but " +
                         std::to_string(kv_max_seq) + " was requested (" +
                         std::to_string(usable_mem / (1024 * 1024)) + "MB usable, " +
                         std::to_string(headroom / (1024 * 1024)) +
                         "MB reserved, dev=" + (kv_dev == DeviceType::CUDA ? "CUDA" : "CPU") +
                         ") -- reducing to " + std::to_string(reduced));
                kv_max_seq = reduced;
            }
        }
    }

    // Per-layer allocation: ring layers only ever hold their window, so they are
    // sized to that instead of the full context. Both the KV rows and the cells
    // metadata scale with this, and the metadata is not trivial -- 16 bytes per
    // cell per layer, which at 128K x 35 layers is 73 MB on its own.
    // The effective sliding window is min(window, context): a context shorter
    // than the window can never fill it, and a ring sized to the window would
    // then be larger than the whole cache allocation. This is reachable --
    // the memory fit above can reduce the context below the window on a tight
    // card, which is exactly when update() rejected the layer with "ring
    // window 512 exceeds layer 0 allocation of 256 rows".
    const int effective_window = swa_ring ? std::max(1, std::min(kv_max_seq, cfg.n_swa)) : 0;
    std::vector<int> rows_per_layer(cfg.num_layers, kv_max_seq);
    if (swa_ring) {
        for (int i = 0; i < cfg.num_layers; ++i) {
            if (i < (int)cfg.swa_layers.size() && cfg.swa_layers[i] == 1)
                rows_per_layer[i] = effective_window;
        }
    }

    if (paged) {
        LOG_INFO("KV cache init (Gemma4 paged): layers=" + std::to_string(cfg.num_layers) +
                 ", max_seq_len=" + std::to_string(kv_max_seq) +
                 ", page pool dev=" + (kv_dev == DeviceType::CUDA ? "CUDA" : "CPU") +
                 ", head_dim=" + std::to_string(cfg.head_dim) +
                 ", head_dim_swa=" + std::to_string(cfg.head_dim_swa) +
                 (kv_quantized
                      ? std::string(", K=") + kv_cache_dtype_name(kv_cache_type_config_.type_k) +
                            ", V=" + kv_cache_dtype_name(kv_cache_type_config_.type_v)
                      : std::string()));
        // Roadmap 1.2 knobs: page_size defaults to 16; max_num_seqs == 0 lets
        // PagedKVStorage auto-size from the free device budget.
        const int page_size = ctx_.params().page_size > 0 ? ctx_.params().page_size : 16;
        const int max_num_seqs = ctx_.params().max_num_seqs;
        if (!kv_memory_->init_storage(cfg.num_layers, kv_dims, kv_max_seq, kv_dev,
                                      kv_cache_type_config_, page_size, max_num_seqs)) {
            throw std::runtime_error("Gemma4Engine: failed to initialize paged KV storage");
        }
    } else {
        LOG_INFO("KV cache init (Gemma4 per-layer): layers=" + std::to_string(cfg.num_layers) +
                 ", max_seq_len=" + std::to_string(kv_max_seq) +
                 ", dev=" + (kv_dev == DeviceType::CUDA ? "CUDA" : "CPU") +
                 ", head_dim=" + std::to_string(cfg.head_dim) +
                 ", head_dim_swa=" + std::to_string(cfg.head_dim_swa) +
                 (swa_ring ? ", swa_window=" + std::to_string(effective_window) : "") +
                 (kv_quantized
                      ? std::string(", K=") + kv_cache_dtype_name(kv_cache_type_config_.type_k) +
                            ", V=" + kv_cache_dtype_name(kv_cache_type_config_.type_v)
                      : std::string()));

        kv_cache_.init_per_layer(cfg.num_layers, kv_dims, kv_max_seq, kv_dev, rows_per_layer,
                                 kv_cache_type_config_);
        if (swa_ring) {
            std::vector<KVLayerPolicy> policies(cfg.num_layers, KVLayerPolicy::Full);
            for (int i = 0; i < cfg.num_layers; ++i) {
                if (i < (int)cfg.swa_layers.size() && cfg.swa_layers[i] == 1)
                    policies[i] = KVLayerPolicy::SlidingWindow;
            }
            kv_cache_.set_layer_policies(policies, effective_window);
        } else if (cfg.n_swa > 0 && kv_quantized) {
            // Ring stays OFF for quantized KV, but the decode graph path still
            // needs the window: GraphRuntime reads window_size() to clamp
            // dev_dyn slot 2 (min(end_pos, window)) and the builder uses it to
            // size the linear tail-window gather. Publishing just the value
            // leaves use_ring_buffer_/allocations untouched, so the imperative
            // read-side slice semantics are unchanged.
            kv_cache_.set_window_hint(std::max(1, std::min(kv_max_seq, cfg.n_swa)));
        }
        // Place each layer's KV cache on the corresponding device
        if (!layer_devices_.empty()) {
            kv_cache_.set_layer_devices(layer_devices_);
        }
    }
    attention_.set_kv_memory(paged ? kv_memory_.get() : nullptr);
    set_kv_cache_initialized(true);

    LOG_INFO("KV cache initialized successfully, actual size: " +
             std::to_string((paged ? kv_memory_->nbytes() : kv_cache_.nbytes()) / (1024 * 1024)) +
             " MB");
}

TensorPtr Gemma4Engine::forward_request(const ForwardRequest& req) {
    const auto& cfg = model_.config();

    init_kv_cache(cfg);

    DeviceType first_dev = layer_device(0);

    // WP1 ②-a (multimodal / vision): caller built the full [nt, H] embedding
    // matrix (text + vision spliced). Skip Gemma4's per-layer embedding scaling
    // and use the provided hidden directly, mirroring ForwardRequest::
    // from_embedding on the other engines.
    if (req.input_embeddings) {
        TensorPtr hidden = req.input_embeddings;
        if (hidden->device() != first_dev)
            hidden = transfer_hidden(hidden, first_dev);
        TensorPtr logits = forward_layers(hidden, req);
        apply_logit_postprocess(logits, cfg);
        return logits;
    }

    auto ids_on_dev = transfer_hidden(req.input_ids, first_dev);
    auto token_emb = model_.weights().get("token_embedding");

    auto hidden = embedding_.embed(ids_on_dev, token_emb, weights_, cfg, first_dev, req.n_tokens);

    // 登记 Gemma4 per-layer embedding 的稳定设备缓冲给 GraphRuntime, 使其每步上传
    // 刷新（捕获路径使 per-layer embedding 节点可捕获）。必须在 embed() 之后（ple_dev_
    // 已就绪）且在 forward_layers → graph build 之前调用。
#ifdef USE_CUDA
    embedding_.register_with_runtime(graph_runtime_);
#endif

    TensorPtr logits = forward_layers(hidden, req);
    apply_logit_postprocess(logits, cfg);
    return logits;
}

void Gemma4Engine::apply_logit_postprocess(TensorPtr& logits, const ModelConfig& cfg) {
    if (!logits) return;

    bool has_softcap = (cfg.f_final_logit_softcapping > 0.0f);
    bool has_suppress = !cfg.suppress_tokens.empty();
    if (!has_softcap && !has_suppress) return;

    PERF_SCOPE("forward/logit_softcap");
    int vocab_size = logits->shape().back();

#ifdef USE_CUDA
    if (logits->device() == DeviceType::CUDA) {
        // GPU path: softcap (optional) + suppress in one kernel
        float cap = has_softcap ? cfg.f_final_logit_softcapping : 1.0f;
        const int* d_suppress = nullptr;
        int n_suppress = 0;
        if (has_suppress) {
            // Lazy init: cache suppress tokens on GPU (first call only)
            if (!suppress_tokens_gpu_) {
                int n_sup = static_cast<int>(cfg.suppress_tokens.size());
                auto cpu_tokens = std::make_shared<Tensor>(
                    DataType::INT32, std::vector<int64_t>{n_sup}, DeviceType::CPU);
                int* cpu_data = static_cast<int*>(cpu_tokens->data());
                for (int i = 0; i < n_sup; ++i) cpu_data[i] = cfg.suppress_tokens[i];
                suppress_tokens_gpu_ = std::make_shared<Tensor>(
                    DataType::INT32, std::vector<int64_t>{n_sup}, DeviceType::CUDA);
                suppress_tokens_gpu_->copy_from(*cpu_tokens);
            }
            n_suppress = static_cast<int>(cfg.suppress_tokens.size());
            d_suppress = static_cast<const int*>(suppress_tokens_gpu_->data());
        }
        cuda::launch_logit_softcap(static_cast<float*>(logits->data()), cap, has_softcap, d_suppress,
                                   n_suppress, vocab_size);
        return;
    }
#endif
    // CPU path: softcap is fused into the sampler (softcap + max/argmax in one
    // traversal), so only suppress tokens are handled here.
    if (!has_suppress) return;
    logits = ensure_cpu(logits);
    float* data = static_cast<float*>(logits->data());
    int num_rows = static_cast<int>(logits->numel()) / vocab_size;
    for (int tok_id : cfg.suppress_tokens) {
        if (tok_id >= 0 && tok_id < vocab_size) {
            for (int r = 0; r < num_rows; ++r) {
                data[r * vocab_size + tok_id] = -INFINITY;
            }
        }
    }
}

namespace {
}  // namespace

Gemma4Engine::~Gemma4Engine() = default;

// ============================================================================
// 批式 decode 差异点 —— 分档/稳定缓冲/捕获协议/重放骨架在
// src/inference/graph/batch_graph_runner.cpp; 门控/入口/flat/钩子骨架在
// TransformerEngine 公共路径 + CommonBatchGraphHooks。Gemma4 的差异点:
// per-layer embedding(带 ple 稳定设备缓冲)、共享 KV 布局的读层映射、
// embedding scale head(+logit 后处理)、弱化版 gate(flat 路径按层切设备)。
// ============================================================================

// 弱化版 gate: 不要求全层同设备(flat 路径逐层 cudaSetDevice + transfer;
// 图路径的 usable() 自会收紧到同设备)。仅 paged KV 启用: 连续批处理本身
// 依赖 paged 存储(scheduler 给每个请求 current_pos 从 0 起, contiguous KV
// 的物理行就是 pos, 多序列并存会互相覆盖)。
bool Gemma4Engine::batched_decode_gate(const InferenceBatch& batch) {
    return batch.is_decode() && batch.size() > 1 && !batch.all_logits &&
           kv_memory() && kv_memory()->is_paged();
}

// prefill / mixed 批: per-sequence forward()(Gemma4 定制 embedding 缩放与
// per-layer 投影在 forward_request 内, flat hidden 路径不经过它们)。
// 原实现逐字保留: 单序列失败跳过(零填充占位), vocab 取自实际输出。
TensorPtr Gemma4Engine::forward_batch_fallback(const InferenceBatch& batch) {
    const auto& cfg = model_.config();
    init_kv_cache(cfg);

    int n_seq = batch.size();
    int vocab_size = -1;

    // Process all sequences and collect logits
    struct SeqLogits { int idx; std::vector<float> data; };
    std::vector<SeqLogits> all_logits;

    for (int i = 0; i < n_seq; i++) {
        const auto& item = batch.items[i];
        int seq_len = static_cast<int>(item.tokens.size());
        auto input_ids = std::make_shared<Tensor>(DataType::INT32,
                                                   std::vector<int64_t>{seq_len}, DeviceType::CPU);
        std::memcpy(input_ids->data(), item.tokens.data(), seq_len * sizeof(int32_t));

        auto logits = forward_request(ForwardRequest::from_ids(input_ids, item.start_pos, item.seq_id));
        if (!logits)
            continue;

        TensorPtr logits_cpu = ensure_cpu(logits);

        vocab_size = static_cast<int>(logits_cpu->shape().back());
        int seq_len_out = static_cast<int>(logits_cpu->shape()[0]);
        const float* src = static_cast<const float*>(logits_cpu->data()) +
                           (seq_len_out - 1) * vocab_size;

        SeqLogits sl;
        sl.idx = i;
        sl.data.assign(src, src + vocab_size);
        all_logits.push_back(std::move(sl));
    }

    if (all_logits.empty() || vocab_size <= 0)
        return nullptr;

    auto result = std::make_shared<Tensor>(DataType::FP32,
                                            std::vector<int64_t>{n_seq, vocab_size},
                                            DeviceType::CPU);
    float* dst = static_cast<float*>(result->data());
    std::memset(dst, 0, n_seq * vocab_size * sizeof(float));

    for (auto& sl : all_logits) {
        std::memcpy(dst + sl.idx * vocab_size, sl.data.data(), vocab_size * sizeof(float));
    }

    return result;
}

TensorPtr Gemma4Engine::forward_batch_decode(const InferenceBatch& batch) {
    const auto& cfg = model_.config();

    // batch 路径按 TransformerEngine::forward_batch 的约定用更多线程。
    forge::cpu::set_num_threads(ctx_.params().n_threads_batch);
    init_kv_cache(cfg);
    if (!kv_memory_ || !kv_memory_->is_paged() ||
        !batch_kv_dtype_supported(kv_memory_->storage()))
        return forward_batch_fallback(batch);

    // CUDA Graph 批量 decode: FORGE_BATCH_GRAPH=1 开启(经 try_batch_graph;
    // =flat 直接跳过图)。run 返回 nullptr 时静默落入 flat 路径。
    if (auto out = try_batch_graph(batch))
        return out;
    return forward_batch_decode_flat(batch);
}

// 架构门控: Gemma4 全系支持(per-layer embedding / 共享 KV 由差异点承担)。
bool Gemma4Engine::batch_decode_supported(const ModelConfig&) const {
    return true;
}

// per-layer embedding + ple 稳定设备缓冲(图外; ple host 缓存每步重建, 指针
// 变化触发的上传是 pageable H2D, 捕获区内非法)。
TensorPtr Gemma4Engine::batch_graph_embed(const TensorPtr& ids_on_dev, int rows) {
    const auto& cfg = model_.config();
    auto token_emb = model_.weights().get("token_embedding");
    auto hidden = embedding_.embed(ids_on_dev, token_emb, weights_, cfg,
                                   layer_device_target(0).type, rows);
    if (!hidden)
        return nullptr;
    embedding_.ensure_ple_dev();
    return hidden;
}

// head: RMSNorm + lm_head + logit 后处理; 两路(flat/region)都回填
// last_hidden_(与解耦前一致)。
TensorPtr Gemma4Engine::batch_graph_head(TensorPtr h, const ModelConfig& cfg,
                                         bool /*set_last_hidden*/) {
    // 设备对齐(同设备 transfer 直返, 对捕获区间是 no-op), 与基类/旧 flat 一致。
    if (weights_.output_norm && h->device() != weights_.output_norm->device())
        h = transfer_hidden(h, DeviceTarget(weights_.output_norm->device()));
    h = ops::rms_norm(h, weights_.output_norm, cfg.rms_norm_eps);
    last_hidden_ = h;
    TensorPtr output_weight = weights_.output_weight;
    if (!output_weight && cfg.tie_embeddings)
        output_weight = weights_.token_embedding;
    if (output_weight)
        h = transfer_hidden(h, DeviceTarget(output_weight->device()));
    h = ops::matmul_transB(h, output_weight);
    apply_logit_postprocess(h, cfg);
    return h;
}

// 共享 KV 布局: 只有前 n_layer_kv_from_start 层有自有 KV(写账/写页表)。
bool Gemma4Engine::batch_graph_layer_has_kv(int layer) const {
    return layer < model_.config().n_layer_kv_from_start;
}

// 无自有 KV 的层读别的层: SWA 层读 from-2(SWA 窗口段语义), 其余读 from-1。
int Gemma4Engine::batch_graph_kv_read_layer(int layer) const {
    const auto& cfg = model_.config();
    if (layer < cfg.n_layer_kv_from_start)
        return layer;
    const bool is_swa =
        layer < static_cast<int>(cfg.swa_layers.size()) && cfg.swa_layers[layer] == 1;
    return is_swa ? cfg.n_layer_kv_from_start - 2 : cfg.n_layer_kv_from_start - 1;
}

TensorPtr Gemma4Engine::forward_layer(const TensorPtr& hidden,
                                      const LayerExecutionContext& lctx) {
    const auto& cfg = lctx.config;
    const auto& lw = lctx.weights;

    // ---- Attention ----
    TensorPtr normed;
    {
        PERF_SCOPE("layer/attn_norm");
        normed = ops::rms_norm(hidden, lw.attn_norm(), cfg.rms_norm_eps);
    }

    TensorPtr attn_out = graph_attention_block(normed, lctx);
    auto attn_residual = ops::add(hidden, attn_out);

    // ---- FFN ----
    TensorPtr ffn_out;
    {
        if (lw.ffn_gate_inp()) {
            ffn_out = Gemma4Moe::apply(attn_residual, lctx, this);
        } else {
        // Standard GeGLU FFN
        PERF_SCOPE("layer/ffn");
        auto ffn_normed = ops::rms_norm(attn_residual, lw.ffn_norm(), cfg.rms_norm_eps);

#ifdef USE_CUDA
        // Fused gate+up+GeGLU kernel for Q4_K weights on GPU
        const int seq_len = lctx.seq_len();
        auto w1_tensor = lw.w1();
        auto w3_tensor = lw.w3();
        if (seq_len == 1 && lctx.device == DeviceType::CUDA && w1_tensor && w3_tensor &&
            w1_tensor->device() == DeviceType::CUDA && w3_tensor->device() == DeviceType::CUDA &&
            w1_tensor->dtype() == DataType::Q4_K && w3_tensor->dtype() == DataType::Q4_K) {
            // matmul_transB convention: b shape is [N, K] = [intermediate_dim, hidden_dim]
            int K = cfg.hidden_dim;
            int N = static_cast<int>(w1_tensor->shape()[0]);
            auto gated = std::make_shared<Tensor>(DataType::FP32,
                                                  std::vector<int64_t>{seq_len, N},
                                                  DeviceType::CUDA);
            cuda::launch_ffn_up_fused_q4_k_geglu_q8_1(static_cast<const float*>(ffn_normed->data()),
                                                      w1_tensor->data(), w3_tensor->data(),
                                                      static_cast<float*>(gated->data()), K, N);
            ffn_out = ops::matmul_transB(gated, lw.w2());
        } else
#endif
        {
            auto gate = ops::matmul_transB(ffn_normed, lw.w1());
            auto up = ops::matmul_transB(ffn_normed, lw.w3());
            auto gated = ops::gelu_multiply(gate, up);
            ffn_out = ops::matmul_transB(gated, lw.w2());
        }
        }
    }

    if (lw.post_ffn_norm()) {
        PERF_SCOPE("layer/post_ffn_norm");
        ffn_out = ops::rms_norm(ffn_out, lw.post_ffn_norm(), cfg.rms_norm_eps);
    }

    auto output = ops::add(attn_residual, ffn_out);

    // ---- Per-layer embeddings ----
    output = graph_apply_per_layer(output, lctx);

    // ---- Layer output scale ----
    output = graph_layer_scale(output, lctx);

    return output;
}

TensorPtr Gemma4Engine::graph_attention_block(const TensorPtr& normed,
                                             const LayerExecutionContext& lctx) {
    const auto& cfg = lctx.config;
    const auto& lw = lctx.weights;
    TensorPtr attn_out = attention_.attend(normed, lctx);
    attn_out = ops::matmul_transB(attn_out, lw.wo());
    if (lw.attn_post_norm()) {
        attn_out = ops::rms_norm(attn_out, lw.attn_post_norm(), cfg.rms_norm_eps);
    }
    return attn_out;
}

TensorPtr Gemma4Engine::graph_apply_per_layer(const TensorPtr& output,
                                             const LayerExecutionContext& lctx) {
    return embedding_.apply_per_layer(output, lctx);
}

TensorPtr Gemma4Engine::graph_layer_scale(const TensorPtr& output,
                                         const LayerExecutionContext& lctx) {
    const auto& lw = lctx.weights;
    if (!lw.layer_out_scale()) return output;
    // layer_out_scale 常驻 CUDA; 每步同步 D2H 既慢又在批量图捕获步内非法,
    // 缓存解码后的标量(warmup 首次填充, 之后直接命中)。
    float s = 1.0f;
    auto it = layer_scale_cache_.find(lctx.layer_idx);
    if (it != layer_scale_cache_.end()) {
        s = it->second;
    } else {
        auto scale_cpu = ensure_cpu(lw.layer_out_scale());
        s = static_cast<const float*>(scale_cpu->data())[0];
        layer_scale_cache_.emplace(lctx.layer_idx, s);
    }
#ifdef USE_CUDA
    if (output->device() == DeviceType::CUDA) {
        cuda::launch_scale(static_cast<float*>(output->data()), s,
                           static_cast<int>(output->numel()));
        return output;
    }
#endif
    auto out = ensure_cpu(output);
    float* out_data = static_cast<float*>(out->data());
    int n = static_cast<int>(out->numel());
    for (int i = 0; i < n; ++i) {
        out_data[i] *= s;
    }
    return out;
}

}  // namespace forge
