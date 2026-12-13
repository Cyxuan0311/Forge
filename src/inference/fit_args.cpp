#include "forge/fit_args.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "forge/backend.h"
#include "forge/gguf_model.h"
#include "forge/kv_sizing.h"
#include "forge/logger.h"
#include "forge/model.h"
#include "forge/model_loader.h"

namespace forge {
namespace {

constexpr int64_t kMiB = 1024LL * 1024LL;
constexpr int64_t kComputeReserveFloor = 192LL * kMiB;
// Some GGUFs advertise megatoken contexts. With partial offload the KV cache is
// host-resident, so letting fit inherit the native length would allocate many
// GB of RAM. Keep fit's auto context at a practical upper bound.
constexpr int kFitMaxCtx = 32768;

std::string mib(int64_t bytes) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.1f MiB", static_cast<double>(bytes) / 1024.0 / 1024.0);
    return buf;
}

bool is_ptq1_model(const GgufModel& gguf) {
    for (const auto& t : gguf.tensors()) {
        if (t.orig_dtype == GgmlDType::PTQ1_0 || t.dtype == DataType::PTQ1_0)
            return true;
    }
    return false;
}

int layer_index(const std::string& name) {
    size_t pos = std::string::npos;
    if (name.rfind("blk.", 0) == 0) {
        pos = 4;
    } else {
        const size_t p = name.find("layers.");
        if (p != std::string::npos)
            pos = p + 7;
    }
    if (pos == std::string::npos)
        return -1;
    int layer = -1;
    if (std::sscanf(name.c_str() + pos, "%d.", &layer) == 1 && layer >= 0)
        return layer;
    return -1;
}

bool is_cpu_pinned_moe_tensor(const std::string& name) {
    return name.find("ffn_gate_inp") != std::string::npos ||
           name.find("ffn_gate_shexp") != std::string::npos ||
           name.find("ffn_up_shexp") != std::string::npos ||
           name.find("ffn_down_shexp") != std::string::npos ||
           name.find("_exps") != std::string::npos;
}

bool is_forced_cpu_tensor(const std::string& name) {
    return name.find("ple_table") != std::string::npos ||
           name.find("per_layer_token_embd") != std::string::npos;
}

ModelConfig parse_config(ModelLoader& loader) {
    const std::string arch = loader.get_metadata_str("general.architecture", "llama");
    auto& registry = ConfigParserRegistry::instance();
    if (registry.has(arch))
        return registry.parse(loader, arch);

    // Minimal fallback for unregistered architectures; only the fields fit
    // needs are read. Registered parsers provide the full config.
    ModelConfig cfg;
    cfg.arch_type = arch;
    const auto mi = [&](const char* key, int64_t def) {
        return loader.get_metadata_int(arch + "." + key, loader.get_metadata_int(key, def));
    };
    cfg.num_layers = static_cast<int>(mi("block_count", 0));
    cfg.hidden_dim = static_cast<int>(mi("embedding_dim", 0));
    cfg.num_heads = static_cast<int>(mi("attention.head_count", 1));
    cfg.num_kv_heads = static_cast<int>(mi("attention.head_count_kv", cfg.num_heads));
    cfg.head_dim = static_cast<int>(mi("attention.key_length", 0));
    if (cfg.head_dim == 0 && cfg.num_heads > 0)
        cfg.head_dim = cfg.hidden_dim / cfg.num_heads;
    cfg.max_seq_len = static_cast<int>(mi("context_length", 4096));
    return cfg;
}

int align_down(int v, int a) {
    if (a <= 0)
        return v;
    return (v / a) * a;
}

struct WeightEstimate {
    std::vector<int64_t> per_layer;
    int64_t base = 0;
};

WeightEstimate estimate_weights(const GgufModel& gguf, const ModelConfig& cfg, int cpu_layers) {
    WeightEstimate e;
    e.per_layer.assign(cfg.num_layers, 0);
    for (const auto& t : gguf.tensors()) {
        if (is_forced_cpu_tensor(t.name))
            continue;
        const int layer = layer_index(t.name);
        if (layer >= 0 && layer < cfg.num_layers) {
            if (layer < cpu_layers && is_cpu_pinned_moe_tensor(t.name))
                continue;
            e.per_layer[layer] += t.data_size;
        } else {
            e.base += t.data_size;
        }
    }
    return e;
}

int64_t kv_per_token(const ModelConfig& cfg, const CommonArgs& args) {
    const KVCacheTypeConfig types = args.kv_cache_types();
    const int head_dim = cfg.head_dim > 0 ? cfg.head_dim
                                          : (cfg.num_heads > 0 ? cfg.hidden_dim / cfg.num_heads : 0);
    int64_t total = 0;
    for (int l = 0; l < cfg.num_layers; ++l) {
        const bool is_swa = !cfg.swa_layers.empty() && l < static_cast<int>(cfg.swa_layers.size()) &&
                            cfg.swa_layers[l] != 0;
        const int heads = cfg.kv_heads_for_layer(l, is_swa);
        const int dim = (is_swa && cfg.head_dim_swa > 0) ? cfg.head_dim_swa : head_dim;
        total += static_cast<int64_t>(kv_token_bytes(types.type_k, types.type_v, heads * dim));
    }
    return total;
}

}  // namespace

bool apply_fit_args(CommonArgs& args, std::string* err) {
    const bool want_print = args.fit_print;
    if (!args.fit && !want_print)
        return true;

    const size_t free_bytes = query_free_device_bytes(DeviceType::CUDA);
    if (free_bytes == 0) {
        LOG_WARN("[fit] no CUDA device/free memory reported; parameters unchanged");
        return true;
    }

    auto loader = ModelLoaderRegistry::instance().create_loader(args.model_path);
    if (!loader || !loader->load(args.model_path)) {
        if (err)
            *err = "Error: --fit failed to read GGUF metadata from '" + args.model_path + "'";
        return false;
    }
    const ModelConfig cfg = parse_config(*loader);
    auto* gguf = dynamic_cast<GgufModel*>(loader.get());
    if (!gguf || cfg.num_layers <= 0) {
        LOG_WARN("[fit] unsupported model metadata; parameters unchanged");
        return true;
    }

    // PTQ1_0 models are tiny on disk but the generic estimator is far too
    // conservative for them. When the whole weight set fits device memory,
    // full offload is dramatically faster than any partial-offload split.
    if (is_ptq1_model(*gguf) && args.n_gpu_layers == -1) {
        int64_t total_weight_bytes = 0;
        for (const auto& t : gguf->tensors())
            total_weight_bytes += static_cast<int64_t>(t.data_size);
        auto cuda_backend = BackendManager::instance().get_cuda_backend();
        const int64_t device_total =
            cuda_backend ? static_cast<int64_t>(cuda_backend->device_memory_total()) : 0;
        if (device_total > 0 && total_weight_bytes <= device_total * 98 / 100) {
            args.n_gpu_layers = cfg.num_layers;
            if (args.ctx_size == 0) {
                args.ctx_size = std::min(cfg.max_seq_len > 0 ? cfg.max_seq_len : 4096, kFitMaxCtx);
            }
            LOG_WARN("[fit] PTQ1_0 model fits VRAM (" + mib(total_weight_bytes) + " / " +
                     mib(device_total) + "); selecting full offload n_gpu_layers=" +
                     std::to_string(args.n_gpu_layers));
            return true;
        }
        LOG_WARN("[fit] PTQ1_0 model does not fit VRAM; using conservative layer estimate");
    }

    const int cpu_layers = args.cpu_moe ? cfg.num_layers : std::max(0, args.n_cpu_moe);
    const WeightEstimate we = estimate_weights(*gguf, cfg, cpu_layers);

    // --offload-output-head keeps lm_head on CUDA even when the base is CPU.
    // With --no-offload-embedding the head is excluded from `we.base`, so add
    // its bytes back when estimating a candidate layer count.
    int64_t output_head_bytes = 0;
    bool has_untied_head = false;
    for (const auto& t : gguf->tensors()) {
        if (t.name == "output.weight") {
            output_head_bytes = static_cast<int64_t>(t.data_size);
            has_untied_head = true;
        }
    }
    if (!has_untied_head) {
        for (const auto& t : gguf->tensors()) {
            if (t.name == "token_embd.weight" || t.name == "token_embedding.weight")
                output_head_bytes = static_cast<int64_t>(t.data_size);
        }
    }
    const bool head_offload =
        args.offload_output_head && cfg.arch_type == "muse-glimmer" && output_head_bytes > 0;

    std::vector<int64_t> prefix(static_cast<size_t>(cfg.num_layers) + 1, 0);
    for (int l = 0; l < cfg.num_layers; ++l)
        prefix[static_cast<size_t>(l) + 1] = prefix[static_cast<size_t>(l)] + we.per_layer[l];

    const int64_t budget = static_cast<int64_t>(free_bytes) -
                           static_cast<int64_t>(args.fit_target_mb) * kMiB;
    if (budget <= 0) {
        LOG_WARN("[fit] --fit-target leaves no usable VRAM; parameters unchanged");
        return true;
    }

    const int native_ctx = std::min(cfg.max_seq_len > 0 ? cfg.max_seq_len : 4096, kFitMaxCtx);
    const bool ctx_auto = args.ctx_size == 0;
    const int wanted_ctx = ctx_auto ? native_ctx : args.ctx_size;
    const int min_ctx = std::min(std::max(64, args.fit_ctx_min), std::min(wanted_ctx, native_ctx));
    const int64_t kv_token = kv_per_token(cfg, args);

    auto weights_for = [&](int ngl) {
        const bool partial = ngl < cfg.num_layers;
        const bool base_on_gpu = !partial || args.offload_embedding;
        return prefix[static_cast<size_t>(std::max(0, std::min(ngl, cfg.num_layers)))] +
               (base_on_gpu ? we.base : 0) +
               (!base_on_gpu && head_offload ? output_head_bytes : 0);
    };
    auto compute_for = [&](int64_t weights) {
        return std::max<int64_t>(kComputeReserveFloor, weights * 15 / 100);
    };
    // Headroom kept free after the offloaded weights and KV. The 15% compute
    // reserve and the flat --fit-target both guard the same leftover space, so
    // take the larger of the two instead of summing them. Summing double-counts
    // and pushed models that comfortably fit into a needless partial offload:
    // a 3.3 GB model left ~1.4 GB free yet still dropped its last layer to the
    // CPU. For large models the proportional compute reserve still wins.
    const int64_t fit_target_bytes = static_cast<int64_t>(args.fit_target_mb) * kMiB;
    auto headroom_for = [&](int64_t weights) {
        return std::max(compute_for(weights), fit_target_bytes);
    };
    auto kv_for = [&](int ngl, int ctx) {
        // Forge places KV on GPU only when every layer is on CUDA.
        if (!args.offload_kqv || ngl < cfg.num_layers)
            return int64_t{0};
        return kv_token * static_cast<int64_t>(ctx);
    };
    auto margin_for = [&](int ngl, int ctx) {
        const int64_t weights = weights_for(ngl);
        return static_cast<int64_t>(free_bytes) - weights - headroom_for(weights) -
               kv_for(ngl, ctx);
    };

    int best_ngl = -1;
    int best_ctx = wanted_ctx;
    const bool ngl_auto = args.n_gpu_layers == -1;
    const int explicit_ngl = args.n_gpu_layers == -2 ? cfg.num_layers : args.n_gpu_layers;

    if (ngl_auto) {
        for (int ngl = cfg.num_layers; ngl >= 0; --ngl) {
            const int64_t weights = weights_for(ngl);
            int ctx = wanted_ctx;
            if (kv_for(ngl, 1) > 0) {
                const int64_t max_ctx =
                    (static_cast<int64_t>(free_bytes) - weights - headroom_for(weights)) /
                    kv_for(ngl, 1);
                if (max_ctx < min_ctx)
                    continue;
                if (ctx_auto)
                    ctx = std::min(wanted_ctx, align_down(static_cast<int>(max_ctx), 256));
                else if (wanted_ctx > max_ctx)
                    continue;
            }
            if (ctx < min_ctx)
                continue;
            if (margin_for(ngl, ctx) < 0)
                continue;
            best_ngl = ngl;
            best_ctx = ctx;
            break;
        }
    } else {
        const int ngl = std::max(0, std::min(explicit_ngl, cfg.num_layers));
        const int64_t weights = weights_for(ngl);
        int ctx = wanted_ctx;
        if (kv_for(ngl, 1) > 0) {
            const int64_t max_ctx =
                (static_cast<int64_t>(free_bytes) - weights - headroom_for(weights)) /
                kv_for(ngl, 1);
            if (max_ctx < min_ctx) {
                LOG_WARN("[fit] explicit -ngl/-c cannot fit; parameters unchanged");
                return true;
            }
            if (ctx_auto) {
                ctx = std::min(wanted_ctx, align_down(static_cast<int>(max_ctx), 256));
            } else if (wanted_ctx > max_ctx) {
                LOG_WARN("[fit] explicit --ctx-size exceeds fitted budget; parameters unchanged");
                return true;
            }
        }
        if (margin_for(ngl, ctx) >= 0) {
            best_ngl = ngl;
            best_ctx = ctx;
        }
    }

    if (best_ngl < 0) {
        LOG_WARN("[fit] no workable n_gpu_layers/ctx pair found even at " +
                 std::to_string(min_ctx) + " tokens; parameters unchanged");
        return true;
    }

    const int old_ngl = args.n_gpu_layers;
    const int old_ctx = args.ctx_size;
    if (ngl_auto)
        args.n_gpu_layers = best_ngl;
    if (ctx_auto)
        args.ctx_size = best_ctx;

    if (want_print || old_ngl != args.n_gpu_layers || old_ctx != args.ctx_size) {
        const int64_t weights = weights_for(best_ngl);
        LOG_WARN("[fit] free=" + mib(static_cast<int64_t>(free_bytes)) +
                 " target=" + mib(static_cast<int64_t>(args.fit_target_mb) * kMiB) +
                 " budget=" + mib(budget) + " model=" + mib(weights) +
                 " compute=" + mib(compute_for(weights)) +
                 " kv=" + mib(kv_for(best_ngl, best_ctx)) +
                 " margin=" + mib(margin_for(best_ngl, best_ctx)));
        LOG_WARN("[fit] n_gpu_layers " + std::to_string(old_ngl) + " -> " +
                 std::to_string(args.n_gpu_layers) + ", ctx " + std::to_string(old_ctx) + " -> " +
                 std::to_string(args.ctx_size));
    }
    return true;
}

}  // namespace forge
