#include "forge/model.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#ifdef USE_CUDA
#    include <cuda_runtime.h>
#endif

#include "forge/fp16_compat.h"
#include "forge/gguf_model.h"
#include "forge/logger.h"
#include "forge/ninf_model.h"
#include "forge/operator_matmul.h"
#include "forge/quant_policy.h"
#include "forge/quant_traits.h"
#include "forge/types.h"

namespace forge {

// 将 norm 类 1-D 张量提升到 FP32 (flint 等架构的 GGUF 会把 attn_norm / ffn_norm /
// attn_{q,k}_norm / output_norm 存成 Q8_0 等量化类型)。ops::rms_norm 与 per-head
// RMSNorm 只接受 FP32/FP16/BF16 权重, 量化 norm 若不提升会走 float* 直读被静默
// 错读 (require_dtype_supported 对 CUDA 直接抛错)。CPU 反量化 (dequant 内核全部
// 是 host 实现), 再拷回原设备。
static TensorPtr dequant_norm_to_f32(const TensorPtr& t);

// SenseNova-Loop: split a fused [out, A+B] quantized tensor into two FP32
// matrices along the column (feature) dimension. Uses the row-wise dequantizer
// so the split works regardless of the K-quant block layout.
static bool split_fused_cols(const TensorPtr& fused, int split, TensorPtr& a, TensorPtr& b) {
    if (!fused || fused->ndim() < 2)
        return false;
    // Tensor shape is the reversed GGUF shape: [out_total, in].
    const int64_t out_total = fused->shape()[0];
    const int64_t in = fused->shape()[1];
    if (split <= 0 || split >= out_total)
        return false;
    // Always bring the source to CPU before reading raw bytes (offload may put
    // the fused tensor on GPU, where data() is a device pointer).
    TensorPtr src = fused;
    if (src->device() != DeviceType::CPU) {
        auto cpu = std::make_shared<Tensor>(src->dtype(), src->shape(), DeviceType::CPU);
        cpu->copy_from(*src);
        src = cpu;
    }
    // Quantized fused weights (SenseNova qkv_gate / beta_alpha): each output
    // row is an independent sequence of K-blocks. When `in` is block-aligned we
    // can split by raw byte ranges and KEEP the quantized dtype — expanding
    // Q6_K [12288,4096] to FP32 cost 202MB/layer (8.5GB/token over 42 layers)
    // and forced the slow FP32 GEMV. Keeping Q4_K/Q6_K lets the fast fused
    // K-quant GEMV run on ~41MB/layer. INK_NO_QUANT_GDN_SPLIT restores the old
    // dequantize-to-FP32 behaviour for A/B comparison.
    if (is_quantized_type(src->dtype()) && !std::getenv("INK_NO_QUANT_GDN_SPLIT")) {
        const int64_t bel = dtype_block_elements(src->dtype());
        if (bel > 0 && in % bel == 0) {
            const size_t row_bytes = compute_quantized_bytes(in, src->dtype());
            a = std::make_shared<Tensor>(src->dtype(), std::vector<int64_t>{split, in},
                                         DeviceType::CPU);
            b = std::make_shared<Tensor>(src->dtype(), std::vector<int64_t>{out_total - split, in},
                                         DeviceType::CPU);
            const uint8_t* s = static_cast<const uint8_t*>(src->data());
            std::memcpy(a->data(), s, static_cast<size_t>(split) * row_bytes);
            std::memcpy(b->data(), s + static_cast<size_t>(split) * row_bytes,
                        static_cast<size_t>(out_total - split) * row_bytes);
            return true;
        }
    }
    if (src->dtype() != DataType::FP32) {
        if (src->dtype() == DataType::BF16 || src->dtype() == DataType::FP16) {
            // qwen4exp stores the fused beta/alpha projection in BF16; widen on
            // the host so the column split below produces FP32 halves.
            auto wide = std::make_shared<Tensor>(
                DataType::FP32, std::vector<int64_t>{out_total, in}, DeviceType::CPU);
            const uint16_t* h = static_cast<const uint16_t*>(src->data());
            float* w = static_cast<float*>(wide->data());
            const int64_t n = out_total * in;
            if (src->dtype() == DataType::BF16) {
                for (int64_t i = 0; i < n; ++i) {
                    uint32_t bits = static_cast<uint32_t>(h[i]) << 16;
                    std::memcpy(w + i, &bits, sizeof(float));
                }
            } else {
                for (int64_t i = 0; i < n; ++i)
                    w[i] = fp16_detail::float_from_bits(fp16_detail::half_to_float_bits(h[i]));
            }
            src = wide;
        } else {
            src = dequant_norm_to_f32(src);
        }
        if (src->dtype() != DataType::FP32)
            return false;
    }
    // Output canonical [out_part, in] for matmul_transB (row = output).
    a = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{split, in}, DeviceType::CPU);
    b = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{out_total - split, in},
                                 DeviceType::CPU);
    const float* s = static_cast<const float*>(src->data());
    float* da = static_cast<float*>(a->data());
    float* db = static_cast<float*>(b->data());
    for (int64_t o = 0; o < split; ++o)
        for (int64_t i = 0; i < in; ++i)
            da[o * in + i] = s[o * in + i];
    for (int64_t o = 0; o < out_total - split; ++o)
        for (int64_t i = 0; i < in; ++i)
            db[o * in + i] = s[(split + o) * in + i];
    return true;
}

static TensorPtr dequant_norm_to_f32(const TensorPtr& t) {
    if (!t || t->dtype() == DataType::FP32)
        return t;

    // FP16/BF16 由 rms_norm 原生支持, 无需提升。
    if (t->dtype() == DataType::FP16 || t->dtype() == DataType::BF16)
        return t;

    TensorPtr cpu_src = t;
    if (t->device() != DeviceType::CPU) {
        cpu_src = std::make_shared<Tensor>(t->dtype(), t->shape(), DeviceType::CPU);
        cpu_src->copy_from(*t);
    }

    auto out = std::make_shared<Tensor>(DataType::FP32, t->shape(), DeviceType::CPU);
    float* dst = static_cast<float*>(out->data());

    if (t->dtype() == DataType::FP8_E4M3) {
        // FP8 E4M3: rms_norm 原生支持, 透传 (理论分支, flint 不会出现)。
        return t;
    }
    if (!is_quantized_type(cpu_src->dtype())) {
        return t;  // 未知宿主类型, 原样返回 (调用方按原 dtype 继续走)
    }
    auto dequant_fn = get_dequant_row_fn(cpu_src->dtype());
    if (!dequant_fn) {
        LOG_WARN("dequant_norm_to_f32: no dequant path for dtype '" + dtype_name(cpu_src->dtype()) +
                 "', keeping source dtype");
        return t;
    }

    const int64_t numel = cpu_src->numel();
    const int64_t n_rows = cpu_src->ndim() >= 2 ? cpu_src->shape()[0] : 1;
    const int64_t row_len = n_rows > 0 ? numel / n_rows : numel;
    const uint8_t* q_data = static_cast<const uint8_t*>(cpu_src->data());
    for (int64_t r = 0; r < n_rows; ++r)
        dequant_fn(q_data, dst + r * row_len, static_cast<int>(row_len), static_cast<int>(r));

    if (t->device() != DeviceType::CPU) {
        auto dev_out = std::make_shared<Tensor>(DataType::FP32, t->shape(), t->device());
        dev_out->copy_from(*out);
        return dev_out;
    }
    return out;
}

static TensorPtr inverse_neox_permute_rows(const TensorPtr& tensor, int num_heads, int head_dim) {
    if (!tensor || tensor->ndim() != 2)
        return tensor;

    int64_t nrows = tensor->shape()[0];
    int64_t ncols = tensor->shape()[1];
    int half_dim = head_dim / 2;

    if (nrows != num_heads * head_dim)
        return tensor;

    bool was_cuda = (tensor->device() == DeviceType::CUDA);
    TensorPtr work = tensor;
    if (was_cuda) {
        work = std::make_shared<Tensor>(tensor->dtype(), tensor->shape(), DeviceType::CPU);
        work->copy_from(*tensor);
    }

    auto result = std::make_shared<Tensor>(work->dtype(), work->shape(), DeviceType::CPU);

    size_t row_bytes = work->nbytes() / nrows;
    const uint8_t* src = static_cast<const uint8_t*>(work->data());
    uint8_t* dst = static_cast<uint8_t*>(result->data());

    for (int64_t q = 0; q < nrows; ++q) {
        int head = static_cast<int>(q / head_dim);
        int dim_in_head = static_cast<int>(q % head_dim);
        int p;
        if (dim_in_head < half_dim) {
            p = head * head_dim + 2 * dim_in_head;
        } else {
            p = head * head_dim + 2 * (dim_in_head - half_dim) + 1;
        }
        std::memcpy(dst + q * row_bytes, src + p * row_bytes, row_bytes);
    }

    if (was_cuda) {
        result->to_device(DeviceType::CUDA);
    }

    return result;
}

std::string Model::detect_format(const std::string& path) {
    auto loader = ModelLoaderRegistry::instance().create_loader(path);
    if (loader)
        return loader->format_name();
    return "";
}

void Model::apply_load_post_steps() {
    // mlock the mmap region if requested (only for GGUF models with mmap support)
    if ((load_mode_ == "mlock" || load_mode_ == "mmap_mlock") && format_name_ == "gguf") {
        auto* gguf = dynamic_cast<GgufModel*>(loader_.get());
        if (gguf) {
            gguf->mlock_mmap();
        }
    }
    // Warm the kernel page cache so the first forward pass does not page-fault
    // the whole model in from (possibly slow) storage. Defaults to on; disable
    // via set_prefetch(false) or the FORGE_PREFETCH=0 environment variable.
    if (prefetch_ && format_name_ == "gguf") {
        const char* env = std::getenv("FORGE_PREFETCH");
        if (env != nullptr && std::strcmp(env, "0") == 0) {
            return;
        }
        auto* gguf = dynamic_cast<GgufModel*>(loader_.get());
        if (gguf) {
            gguf->prefetch_pages();
        }
    }
}

bool Model::load(const std::string& model_path, DeviceType device) {
    auto t_total_start = std::chrono::high_resolution_clock::now();

    loader_ = ModelLoaderRegistry::instance().create_loader(model_path);
    if (!loader_) {
        LOG_ERROR("No loader found for model: " + model_path);
        return false;
    }

    format_name_ = loader_->format_name();

    if (!loader_->load(model_path)) {
        LOG_ERROR("Failed to load model: " + model_path);
        return false;
    }

    apply_load_post_steps();

    if (format_name_ == "gguf") {
        config_ = parse_config_from_gguf(*loader_);
    } else if (format_name_ == "ninf") {
        config_ = parse_config_from_ninf(*loader_);
    }

    // Compute uniform layer_devices for backward compat
    std::vector<DeviceType> layer_devices(config_.num_layers, device);
    bool result = load_from_loader(*loader_, layer_devices);

    // Don't close the loader - keep mmap alive for zero-copy tensor references
    // loader_->close() will be called when Model is destroyed

    if (result) {
        model_path_ = model_path;
        device_ = device;
        is_loaded_ = true;
    }

    auto t_total_end = std::chrono::high_resolution_clock::now();
    double total_ms =
        std::chrono::duration<double, std::milli>(t_total_end - t_total_start).count();
    LOG_INFO("Model loaded in " + std::to_string(total_ms / 1000.0) + "s");

    return result;
}

bool Model::load(const std::string& model_path, int n_gpu_layers) {
    auto t_total_start = std::chrono::high_resolution_clock::now();

    loader_ = ModelLoaderRegistry::instance().create_loader(model_path);
    if (!loader_) {
        LOG_ERROR("No loader found for model: " + model_path);
        return false;
    }

    format_name_ = loader_->format_name();

    if (!loader_->load(model_path)) {
        LOG_ERROR("Failed to load model: " + model_path);
        return false;
    }

    apply_load_post_steps();

    if (format_name_ == "gguf") {
        config_ = parse_config_from_gguf(*loader_);
    } else if (format_name_ == "ninf") {
        config_ = parse_config_from_ninf(*loader_);
    }

    // Compute per-layer device vector from n_gpu_layers
    int num_layers = config_.num_layers;
    std::vector<DeviceType> layer_devices(num_layers);
    DeviceType primary_dev = DeviceType::CUDA;

    if (n_gpu_layers == 0) {
        std::fill(layer_devices.begin(), layer_devices.end(), DeviceType::CPU);
        primary_dev = DeviceType::CPU;
    } else if (n_gpu_layers < 0) {
        // -1 (auto/default) or -2 (all): place all layers on CUDA
        std::fill(layer_devices.begin(), layer_devices.end(), DeviceType::CUDA);
    } else {
        int gpu_count = std::min(n_gpu_layers, num_layers);
        if (gpu_count < n_gpu_layers) {
            LOG_WARN("n_gpu_layers=" + std::to_string(n_gpu_layers) + " exceeds num_layers=" +
                     std::to_string(num_layers) + ", clamping to " + std::to_string(gpu_count));
        }
        for (int i = 0; i < num_layers; ++i) {
            layer_devices[i] = (i < gpu_count) ? DeviceType::CUDA : DeviceType::CPU;
        }
        if (gpu_count == 0)
            primary_dev = DeviceType::CPU;
    }

    bool result = load_from_loader(*loader_, layer_devices);

    if (result) {
        model_path_ = model_path;
        device_ = primary_dev;
        is_loaded_ = true;
    }

    auto t_total_end = std::chrono::high_resolution_clock::now();
    double total_ms =
        std::chrono::duration<double, std::milli>(t_total_end - t_total_start).count();
    LOG_INFO("Model loaded in " + std::to_string(total_ms / 1000.0) + "s");

    return result;
}

bool Model::load(const std::string& model_path, const std::vector<DeviceType>& layer_devices) {
    auto t_total_start = std::chrono::high_resolution_clock::now();

    loader_ = ModelLoaderRegistry::instance().create_loader(model_path);
    if (!loader_) {
        LOG_ERROR("No loader found for model: " + model_path);
        return false;
    }

    format_name_ = loader_->format_name();

    if (!loader_->load(model_path)) {
        LOG_ERROR("Failed to load model: " + model_path);
        return false;
    }

    if (format_name_ == "gguf") {
        config_ = parse_config_from_gguf(*loader_);
    } else if (format_name_ == "ninf") {
        config_ = parse_config_from_ninf(*loader_);
    }

    bool result = load_from_loader(*loader_, layer_devices);

    DeviceType primary_dev = layer_devices.empty() ? DeviceType::CPU : layer_devices[0];
    if (result) {
        model_path_ = model_path;
        device_ = primary_dev;
        is_loaded_ = true;
    }

    auto t_total_end = std::chrono::high_resolution_clock::now();
    double total_ms =
        std::chrono::duration<double, std::milli>(t_total_end - t_total_start).count();
    LOG_INFO("Model loaded in " + std::to_string(total_ms / 1000.0) + "s");

    return result;
}

bool Model::load(const std::string& model_path, const std::vector<DeviceTarget>& layer_devices) {
    auto t_total_start = std::chrono::high_resolution_clock::now();

    loader_ = ModelLoaderRegistry::instance().create_loader(model_path);
    if (!loader_) {
        LOG_ERROR("No loader found for model: " + model_path);
        return false;
    }

    format_name_ = loader_->format_name();

    if (!loader_->load(model_path)) {
        LOG_ERROR("Failed to load model: " + model_path);
        return false;
    }

    // Apply mlock if requested
    apply_load_post_steps();

    if (format_name_ == "gguf") {
        config_ = parse_config_from_gguf(*loader_);
    } else if (format_name_ == "ninf") {
        config_ = parse_config_from_ninf(*loader_);
    }

    bool result = load_from_loader(*loader_, layer_devices);

    DeviceType primary_dev = layer_devices.empty() ? DeviceType::CPU : layer_devices[0].type;
    if (result) {
        model_path_ = model_path;
        device_ = primary_dev;
        is_loaded_ = true;
    }

    auto t_total_end = std::chrono::high_resolution_clock::now();
    double total_ms =
        std::chrono::duration<double, std::milli>(t_total_end - t_total_start).count();
    LOG_INFO("Model loaded in " + std::to_string(total_ms / 1000.0) + "s");

    return result;
}

bool Model::load_with_config(const std::string& model_path, const ModelConfig& config,
                             DeviceType device) {
    config_ = config;

    loader_ = ModelLoaderRegistry::instance().create_loader(model_path);
    if (!loader_) {
        LOG_ERROR("No loader found for model: " + model_path);
        return false;
    }

    format_name_ = loader_->format_name();
    if (!loader_->load(model_path)) {
        LOG_ERROR("Failed to load model: " + model_path);
        return false;
    }

    std::vector<DeviceType> layer_devices(config_.num_layers, device);
    bool result = load_from_loader(*loader_, layer_devices);
    // Don't close the loader - keep mmap alive for zero-copy tensor references

    if (result) {
        model_path_ = model_path;
        device_ = device;
        is_loaded_ = true;
    }

    return result;
}

bool Model::load_with_config(const std::string& model_path, const ModelConfig& config,
                             const std::vector<DeviceType>& layer_devices) {
    config_ = config;

    loader_ = ModelLoaderRegistry::instance().create_loader(model_path);
    if (!loader_) {
        LOG_ERROR("No loader found for model: " + model_path);
        return false;
    }

    format_name_ = loader_->format_name();
    if (!loader_->load(model_path)) {
        LOG_ERROR("Failed to load model: " + model_path);
        return false;
    }

    bool result = load_from_loader(*loader_, layer_devices);
    // Don't close the loader - keep mmap alive for zero-copy tensor references

    DeviceType primary_dev = layer_devices.empty() ? DeviceType::CPU : layer_devices[0];
    if (result) {
        model_path_ = model_path;
        device_ = primary_dev;
        is_loaded_ = true;
    }

    return result;
}

// Forward declaration for parse_common_gguf_config (defined later in this file)
static ModelConfig parse_common_gguf_config(ModelLoader& loader, const std::string& arch);

ModelConfig Model::parse_config_from_gguf(ModelLoader& loader) {
    std::string arch = loader.get_metadata_str("general.architecture", "llama");

    // Use registered config parser if available
    auto& registry = ConfigParserRegistry::instance();
    if (registry.has(arch)) {
        return registry.parse(loader, arch);
    }

    // Fallback: parse common fields for unregistered architectures
    auto cfg = parse_common_gguf_config(loader, arch);
    LOG_WARN("No registered config parser for arch '" + arch +
             "', using default parsing. Consider registering a parser via "
             "FORGE_REGISTER_CONFIG_PARSER.");
    return cfg;
}

ModelConfig Model::parse_config_from_ninf(ModelLoader& loader) {
    std::string arch =
        loader.get_metadata_str("model_type", loader.get_metadata_str("architecture", "llama"));

    ModelConfig cfg;

    auto meta_int = [&](const std::string& key, int64_t def) -> int64_t {
        int64_t v = loader.get_metadata_int(arch + "." + key, -1);
        if (v >= 0)
            return v;
        return loader.get_metadata_int(key, def);
    };

    auto meta_float = [&](const std::string& key, double def) -> double {
        std::string v = loader.get_metadata_str(arch + "." + key, "");
        if (!v.empty())
            return std::strtod(v.c_str(), nullptr);
        return loader.get_metadata_float(key, def);
    };

    auto meta_str = [&](const std::string& key, const std::string& def) -> std::string {
        std::string v = loader.get_metadata_str(arch + "." + key, "");
        if (!v.empty())
            return v;
        return loader.get_metadata_str(key, def);
    };

    cfg.vocab_size = static_cast<int>(meta_int("vocab_size", 32000));
    cfg.hidden_dim = static_cast<int>(meta_int("hidden_dim", 4096));
    cfg.intermediate_dim = static_cast<int>(meta_int("intermediate_dim", 11008));
    cfg.num_layers = static_cast<int>(meta_int("num_layers", 32));
    cfg.num_heads = static_cast<int>(meta_int("num_heads", 32));
    cfg.num_kv_heads = static_cast<int>(meta_int("num_kv_heads", cfg.num_heads));
    cfg.head_dim = static_cast<int>(meta_int("head_dim", 0));
    if (cfg.head_dim == 0)
        cfg.head_dim = cfg.hidden_dim / cfg.num_heads;
    cfg.rope_theta = static_cast<float>(meta_float("rope_theta", 10000.0));
    cfg.rms_norm_eps = static_cast<float>(meta_float("rms_norm_eps", 1e-6));
    cfg.max_seq_len = static_cast<int>(meta_int("max_seq_len", 4096));
    cfg.arch_type = arch;
    cfg.norm_type = NormType::RMSNorm;
    cfg.ffn_activation = ActivationType::SiLU_GELU;
    cfg.use_gqa = (cfg.num_kv_heads != cfg.num_heads);

    std::string tie_str = meta_str("tie_embeddings", "");
    if (tie_str == "true" || tie_str == "1") {
        cfg.tie_embeddings = true;
    }

    return cfg;
}

bool Model::load_from_loader(ModelLoader& loader, const std::vector<DeviceType>& layer_devices) {
    const auto& mapping = WeightMapper::get_mapping(config_.arch_type);

    // Determine layer device helpers
    DeviceType first_layer_dev = layer_devices.empty() ? DeviceType::CPU : layer_devices.front();
    DeviceType last_layer_dev = layer_devices.empty() ? DeviceType::CPU : layer_devices.back();

    LOG_INFO("Model::load_from_loader: arch=" + config_.arch_type +
             ", num_layers=" + std::to_string(config_.num_layers) +
             ", hidden_dim=" + std::to_string(config_.hidden_dim) + ", num_heads=" +
             std::to_string(config_.num_heads) + ", head_dim=" + std::to_string(config_.head_dim) +
             ", use_ssm=" + std::to_string(config_.use_ssm) +
             ", use_mrope=" + std::to_string(config_.use_mrope) +
             ", rope_dimension_count=" + std::to_string(config_.rope_dimension_count));

    auto load_tensor = [&](const std::string& name, DeviceType dev) -> TensorPtr {
        if (!loader.has_tensor(name))
            return nullptr;
        auto t = loader.get_tensor(name, dev);
        // Per-tensor mixed precision: requantize by tensor name pattern
        if (t && quant_policy_.enabled() && is_quantized_type(t->dtype())) {
            if (quant_policy_.requant_by_dtype) {
                // 按源 dtype 整体转换（其余张量原样保留）
                if (t->dtype() == quant_policy_.from_type &&
                    is_quantized_type(quant_policy_.to_type)) {
                    t = requant_tensor(t, quant_policy_.to_type);
                }
            } else {
                DataType preferred = select_quant_type(quant_policy_, name);
                if (t->dtype() != preferred && is_quantized_type(preferred)) {
                    t = requant_tensor(t, preferred);
                }
            }
        }
        return t;
    };

    auto resolve_weight = [&](const WeightAlias& alias, DeviceType dev,
                              const std::string& prefix = "") -> TensorPtr {
        for (const auto& name : alias.names) {
            std::string full_name = prefix.empty() ? name : (prefix + "." + name);
            auto t = load_tensor(full_name, dev);
            if (t) {
                LOG_TRACE("Loaded weight: " + full_name);
                return t;
            }
        }
        return nullptr;
    };

    if (format_name_ == "gguf") {
        // GGUF uses "blk.{i}" prefix and different weight naming convention.
        // We build a GGUF-specific mapping and use the same WeightMapper::resolve logic.
        // GGUF canonical names: token_embd.weight, output_norm.weight, output.weight
        // Layer names: blk.{i}.attn_q.weight, blk.{i}.ffn_gate.weight, etc.

        // When offload_embedding is false and layers are split across devices
        // (partial offload), keep token_embedding on CPU (aligns with llama.cpp).
        bool is_partial_offload = !layer_devices.empty();
        for (int i = 1; i < config_.num_layers && is_partial_offload; ++i) {
            if (layer_devices[i] != layer_devices[0])
                break;
            if (i == config_.num_layers - 1)
                is_partial_offload = false;
        }
        DeviceType emb_dev =
            (!offload_embedding_ && is_partial_offload) ? DeviceType::CPU : first_layer_dev;

        if (config_.arch_type == "dflash" || config_.arch_type == "dspark") {
            // DFlash / DSPark drafters share the target model's token embedding
            // and lm_head (llama.cpp ctx_other). The GGUF carries no token_embd /
            // output tensors by design; they are borrowed at runtime via
            // DflashEngine::set_target(). Skip the mandatory load so the drafter
            // can be loaded standalone and paired with a target engine.
            LOG_INFO("model load: '" + config_.arch_type +
                     "' shares target token_embd/output; local load skipped");
            // DFlash-specific encoder weights are NOT part of the generic layer
            // mapping, so load them explicitly into the weight store.
            auto fc = load_tensor("fc.weight", last_layer_dev);
            if (fc)
                weight_store_.set("fc", fc);
            else
                LOG_WARN("model load: dflash encoder weight 'fc.weight' missing");
            auto enc = load_tensor("output_norm_enc.weight", last_layer_dev);
            if (!enc)
                enc = load_tensor("enc.output_norm.weight", last_layer_dev);
            if (enc)
                weight_store_.set("output_norm_enc", enc);
            else
                LOG_WARN(
                    "model load: dflash encoder weight "
                    "'output_norm_enc.weight'/'enc.output_norm.weight' missing");

            // DFlash2 selector weights (present only for DFlash2 GGUFs). The
            // GGUF carries selector_*.weight as model-level (non-layer) tensors
            // even though llama.cpp assigns them LLM_TENSOR_LAYER_OUTPUT; load
            // them once into the model-level weight store.
            if (config_.dflash_selector_top_k > 0) {
                auto sel_prev = load_tensor("selector_predecessor.weight", last_layer_dev);
                auto sel_next = load_tensor("selector_successor.weight", last_layer_dev);
                auto sel_hidden = load_tensor("selector_hidden.weight", last_layer_dev);
                if (sel_prev && sel_next && sel_hidden) {
                    weight_store_.set("dflash_selector_prev", sel_prev);
                    weight_store_.set("dflash_selector_next", sel_next);
                    weight_store_.set("dflash_selector_hidden", sel_hidden);
                    LOG_INFO("model load: DFlash2 selector loaded (rank=" +
                             std::to_string(config_.dflash_selector_rank) +
                             ", top_k=" + std::to_string(config_.dflash_selector_top_k) + ")");
                } else {
                    LOG_WARN(
                        "model load: DFlash2 metadata present but selector "
                        "tensors missing; selector disabled");
                }
            }

            // DSPark sequential Markov head: markov_w1 (Embedding[vocab, d],
            // prev-keyed) and markov_w2 (LMHead[vocab, d], candidate-keyed),
            // stored in GGUF as markov_w1.weight / markov_w2.weight. The loader
            // reverses dims to [vocab, d] row-major and converts BF16 -> FP32, so
            // model_weights.cpp consumes them directly as markov_embed / markov_bias
            // (no transpose needed).
            auto mw1 = load_tensor("markov_w1.weight", last_layer_dev);
            auto mw2 = load_tensor("markov_w2.weight", last_layer_dev);
            if (mw1 && mw2) {
                weight_store_.set("markov_w1", mw1);
                weight_store_.set("markov_w2", mw2);
                LOG_INFO("model load: DSpark markov head loaded (" +
                         std::to_string(mw1->shape()[0]) + "x" + std::to_string(mw1->shape()[1]) +
                         ")");
            } else {
                LOG_WARN("model load: DSpark markov head (markov_w1/w2.weight) missing");
            }

            // DSpark per-position confidence head (vLLM confidence_head.proj): tensors
            // conf_proj.weight [conf_in_dim, 1] and conf_proj.bias [1]. Consumed on CPU
            // only, so load it to CPU regardless of the layer device placement.
            auto cw = load_tensor("conf_proj.weight", DeviceType::CPU);
            auto cb = load_tensor("conf_proj.bias", DeviceType::CPU);
            if (cw && cb) {
                weight_store_.set("conf_proj.weight", cw);
                weight_store_.set("conf_proj.bias", cb);
                LOG_INFO("model load: DSpark confidence head loaded (in_dim=" +
                         std::to_string(cw->shape()[0]) + ")");
            } else {
                LOG_WARN("model load: DSpark confidence head (conf_proj.weight/bias) missing");
            }

            // The drafter's own final output_norm. The generic branch below loads
            // output_norm.weight, but that is the `else` of this if, so a dflash
            // GGUF never got one -- DflashEngine::set_target() then supplied the
            // TARGET's norm in its place, and the draft hidden state was normalized
            // with the wrong vector. That hidden is the LM-head input (so the draft
            // logits came from a mis-scaled state) and it is also what the DSpark
            // confidence head consumes, which is why the head collapsed to
            // sigmoid(-4) ~ 0.02 on data it was trained on. The DSpark paper
            // shares only the embedding and the LM head; the norm is the
            // drafter's own and ships in its GGUF.
            auto dflash_on = load_tensor("output_norm.weight", last_layer_dev);
            if (dflash_on) {
                weight_store_.set("output_norm", dflash_on);
            } else {
                LOG_WARN(
                    "model load: dflash 'output_norm.weight' missing -- the draft "
                    "hidden state will not be normalized");
            }
        } else {
            auto te = load_tensor("token_embd.weight", emb_dev);
            if (!te) {
                LOG_ERROR("Failed to load token embedding");
                return false;
            }
            weight_store_.set("token_embedding", te);

            // Inkling2 has separate token-embedding norm and output-residual mix.
            if (config_.arch_type == "inkling2") {
                if (auto t = load_tensor("token_embd_norm.weight", emb_dev))
                    weight_store_.set("token_embd_norm", t);
                if (auto t = load_tensor("output_res_query.weight", last_layer_dev))
                    weight_store_.set("output_res_query", t);
                if (auto t = load_tensor("loop_res_query.weight", last_layer_dev))
                    weight_store_.set("loop_res_query", t);
                if (auto t = load_tensor("loop_kv_res_query.weight", last_layer_dev))
                    weight_store_.set("loop_kv_res_query", t);
            }

            auto on = load_tensor("output_norm.weight", last_layer_dev);
            if (!on) {
                // LFM2 stores the final norm as token_embd_norm.weight
                // (llama.cpp LLM_TENSOR_OUTPUT_NORM_LFM2).
                on = load_tensor("token_embd_norm.weight", last_layer_dev);
            }
            if (on) {
                // flint 的 output_norm 是 Q8_0 — rms_norm 只接受 FP32/16 核心。
                if (config_.arch_type == "flint")
                    on = dequant_norm_to_f32(std::move(on));
                weight_store_.set("output_norm", on);
            }

            auto ow = load_tensor("output.weight", last_layer_dev);
            if (ow) {
                weight_store_.set("output_weight", ow);
            } else if (config_.tie_embeddings) {
                weight_store_.set("output_weight", te);
            }
        }

        // phimoe model-level biases (output_norm.bias, output.bias)
        if (config_.arch_type == "phimoe") {
            auto onb = load_tensor("output_norm.bias", last_layer_dev);
            if (onb)
                weight_store_.set("output_norm_bias", onb);
            auto ob = load_tensor("output.bias", last_layer_dev);
            if (ob)
                weight_store_.set("output_bias", ob);
        }

        // Gemma4 per-layer embedding weights (model-level, not per-blk)
        if (config_.arch_type == "gemma4" || config_.arch_type == "gemma-embedding2") {
            auto ple = load_tensor("per_layer_token_embd.weight", first_layer_dev);
            if (ple)
                weight_store_.set("per_layer_tok_embd", ple);
            // per_layer_model_proj / per_layer_proj_norm are consumed only by the
            // embedding stage (Gemma4Embedding::embed), where the activation lives
            // on the embedding device. last_layer_dev is CPU under partial offload
            // (-ngl < n_layers), which fed a host pointer to the CUDA matmul
            // kernels -> sticky illegal memory access at warmup. Same reasoning as
            // per_layer_tok_embd above.
            auto plmp = load_tensor("per_layer_model_proj.weight", emb_dev);
            if (plmp)
                weight_store_.set("per_layer_model_proj", plmp);
            auto plpn = load_tensor("per_layer_proj_norm.weight", emb_dev);
            if (plpn)
                weight_store_.set("per_layer_proj_norm", plpn);
            // RoPE frequency factors for proportional RoPE (full-attention layers)
            auto rf = load_tensor("rope_freqs.weight", first_layer_dev);
            if (rf)
                weight_store_.set("rope_freqs", rf);
        }
        // LFM3: global (not per-layer) rope_freqs.weight divisor mask — the
        // converter dedupes it across the full-attention layers, the engine
        // reads it once via model_.weights().get("rope_freqs").
        if (config_.arch_type == "lfm3") {
            auto rf = load_tensor("rope_freqs.weight", first_layer_dev);
            if (rf)
                weight_store_.set("rope_freqs", rf);
        }

        // qwen4exp: 4-stream low-rank hyper-connection head. The trunk emits
        // [4*H] streams; this module collapses them back to [H] before the
        // shared lm_head (see Qwen4ExpEngine::collapse_streams).
        if (config_.arch_type == "qwen4exp") {
            auto hcn = load_tensor("output_hc_norm.weight", last_layer_dev);
            if (hcn)
                weight_store_.set("output_hc_norm", hcn);
            auto hcu = load_tensor("output_hc_up.weight", last_layer_dev);
            if (hcu)
                weight_store_.set("output_hc_up", hcu);
            auto hcd = load_tensor("output_hc_down.weight", last_layer_dev);
            if (hcd)
                weight_store_.set("output_hc_down", hcd);

            // PLE hashed n-gram table (lives in the second split file). Compact
            // Q8_0, ~21.8 GB: get_tensor returns a zero-copy view over the mmap,
            // so this must stay on CPU and is read row-by-row on demand.
            auto ple_table = load_tensor("per_layer_token_embd.weight", DeviceType::CPU);
            if (ple_table) {
                weight_store_.set("ple_table", ple_table);
                LOG_INFO("qwen4exp: PLE n-gram table loaded (zero-copy mmap), rows=" +
                         std::to_string(ple_table->shape()[0]) +
                         " dim=" + std::to_string(ple_table->shape()[1]));
            } else {
                LOG_WARN(
                    "qwen4exp: per_layer_token_embd.weight missing; PLE will be disabled "
                    "(is the ngram split shard present?)");
            }
        }

        // Build GGUF-specific layer mapping based on the arch mapping
        // GGUF uses "blk.{i}" prefix and names like attn_q.weight, ffn_gate.weight
        const bool is_sensenova = (config_.arch_type == "sensenova_loop");
        const bool is_qwen4exp = (config_.arch_type == "qwen4exp");
        for (int i = 0; i < config_.num_layers; ++i) {
            // Looped architectures (SenseNova-Loop, Nanbeige) map execution
            // visits back to the stored GGUF blocks. E.g. SenseNova layers
            // 28..51 re-enter stored blocks 4..27 (shift=24); Nanbeige's 22
            // stored blocks are visited twice (shift=22).
            int stored = i;
            if (config_.loop_shift > 0 && i >= config_.loop_start + config_.loop_shift &&
                i < config_.loop_start + config_.loop_count * config_.loop_shift)
                stored = i - config_.loop_shift;
            // Inkling2: 48 execution visits share 24 physical layers; core
            // visits [6,18) are re-entered num_loops times.
            const bool is_inkling2 = (config_.arch_type == "inkling2");
            if (is_inkling2 && config_.loop_phys_layers > 0 && i >= config_.loop_phys_layers) {
                const int n_core = config_.loop_end - config_.loop_start;
                if (n_core > 0)
                    stored = config_.loop_start + (i - config_.loop_phys_layers) % n_core;
            }
            std::string blk = "blk." + std::to_string(stored);
            std::string base = "layers." + std::to_string(i);
            DeviceType layer_dev = layer_devices[i];

            auto set_if = [&](const std::string& canonical, const std::string& gguf_name) {
                auto t = load_tensor(gguf_name, layer_dev);
                if (t)
                    weight_store_.set(canonical, t);
            };

            // Norm 类 1-D 张量加载即提升到 FP32 (量化 norm — 如 flint UD 量化的
            // Q8_0 attn_norm/ffn_norm/attn_{q,k}_norm — 会被 ops::rms_norm 的
            // float* 直读静默错读)。仅对量化/FP8 dtype 生效, FP32/F16/BF16 原样。
            auto set_norm_if = [&](const std::string& canonical, const std::string& gguf_name) {
                if (auto t = load_tensor(gguf_name, layer_dev))
                    weight_store_.set(canonical, dequant_norm_to_f32(t));
            };

            // Common weights (same for all architectures)
            set_if(base + ".attn_norm", blk + ".attn_norm.weight");
            set_if(base + ".ffn_norm", blk + ".ffn_norm.weight");
            set_if(base + ".gate_proj", blk + ".ffn_gate.weight");
            set_if(base + ".down_proj", blk + ".ffn_down.weight");
            set_if(base + ".up_proj", blk + ".ffn_up.weight");

            // Architecture-specific attention weights
            // gemma4 / mellum attention weights with QK-norm (mellum 张量名与
            // gemma4 完全兼容: attn_q/k/v/output + qk_norm + MoE 三元组, 多余
            // set_if 是 no-op)
            if (config_.arch_type == "muse-glimmer") {
                // Muse-Glimmer: llama-shaped GQA + per-head QK norm + sandwich
                // post norms + elementwise attention output gate.
                set_if(base + ".wq", blk + ".attn_q.weight");
                set_if(base + ".wk", blk + ".attn_k.weight");
                set_if(base + ".wv", blk + ".attn_v.weight");
                set_if(base + ".wo", blk + ".attn_output.weight");
                set_if(base + ".attn_q_norm", blk + ".attn_q_norm.weight");
                set_if(base + ".attn_k_norm", blk + ".attn_k_norm.weight");
                set_if(base + ".post_attention_norm", blk + ".post_attention_norm.weight");
                set_if(base + ".post_ffn_norm", blk + ".post_ffw_norm.weight");
                set_if(base + ".attn_gate", blk + ".attn_gate.weight");
            } else if (config_.arch_type == "muse-spark") {
                // Muse-Spark: llama-shaped GQA + per-head QK-norm + attention
                // output gate + norm-preserving residual scalings + latent MoE
                // (one expert, so the router is a no-op).
                set_if(base + ".wq", blk + ".attn_q.weight");
                set_if(base + ".wk", blk + ".attn_k.weight");
                set_if(base + ".wv", blk + ".attn_v.weight");
                set_if(base + ".wo", blk + ".attn_output.weight");
                set_norm_if(base + ".attn_q_norm", blk + ".attn_q_norm.weight");
                set_norm_if(base + ".attn_k_norm", blk + ".attn_k_norm.weight");
                set_if(base + ".attn_gate", blk + ".attn_gate.weight");
                set_if(base + ".attn_resid_alpha", blk + ".attn_resid_alpha.weight");
                set_if(base + ".attn_resid_beta", blk + ".attn_resid_beta.weight");
                // post-FFN norm is applied as scale-then-weightless-RMSNorm.
                set_norm_if(base + ".post_ffn_norm", blk + ".post_ffw_norm.weight");
                set_if(base + ".ffn_resid_alpha", blk + ".ffn_resid_alpha.weight");
                set_if(base + ".ffn_resid_beta", blk + ".ffn_resid_beta.weight");
                set_if(base + ".ffn_latent_down", blk + ".ffn_latent_down.weight");
                set_if(base + ".ffn_latent_up", blk + ".ffn_latent_up.weight");
                set_if(base + ".ffn_pre_exp_norm", blk + ".ffn_pre_exp_norm.weight");
                set_if(base + ".ffn_post_exp_norm", blk + ".ffn_post_exp_norm.weight");
                set_if(base + ".ffn_gate_inp", blk + ".ffn_gate_inp.weight");
                set_if(base + ".ffn_exp_probs_b", blk + ".exp_probs_b.bias");
                set_if(base + ".ffn_gate_exps", blk + ".ffn_gate_exps.weight");
                set_if(base + ".ffn_up_exps", blk + ".ffn_up_exps.weight");
                set_if(base + ".ffn_down_exps", blk + ".ffn_down_exps.weight");
            } else if (config_.arch_type == "gemma4" || config_.arch_type == "gemma-embedding2" ||
                       config_.arch_type == "mellum" || config_.arch_type == "maple") {
                // Gemma4 attention weights with QK-norm
                set_if(base + ".wq", blk + ".attn_q.weight");
                set_if(base + ".wk", blk + ".attn_k.weight");
                set_if(base + ".wv", blk + ".attn_v.weight");
                set_if(base + ".wo", blk + ".attn_output.weight");
                set_if(base + ".attn_q_norm", blk + ".attn_q_norm.weight");
                set_if(base + ".attn_k_norm", blk + ".attn_k_norm.weight");
                set_if(base + ".attn_post_norm", blk + ".post_attention_norm.weight");
                // Per-layer proportional RoPE frequency factors (full-attention layers only)
                set_if(base + ".rope_freqs", blk + ".rope_freqs.weight");
                // Post-FFN norm
                set_if(base + ".ffn_post_norm", blk + ".post_ffw_norm.weight");
                // MoE weights
                set_if(base + ".ffn_gate_inp", blk + ".ffn_gate_inp.weight");
                set_if(base + ".ffn_gate_inp_s", blk + ".ffn_gate_inp.scale");
                set_if(base + ".ffn_gate_exps", blk + ".ffn_gate_exps.weight");
                set_if(base + ".ffn_up_exps", blk + ".ffn_up_exps.weight");
                set_if(base + ".ffn_down_exps", blk + ".ffn_down_exps.weight");
                set_if(base + ".ffn_gate_up_exps", blk + ".ffn_gate_up_exps.weight");
                set_if(base + ".ffn_pre_norm_2", blk + ".ffn_pre_norm_2.weight");
                set_if(base + ".ffn_post_norm_1", blk + ".ffn_post_norm_1.weight");
                set_if(base + ".ffn_post_norm_2", blk + ".ffn_post_norm_2.weight");
                // Per-layer embeddings
                set_if(base + ".per_layer_inp_gate", blk + ".inp_gate.weight");
                set_if(base + ".per_layer_proj", blk + ".proj.weight");
                set_if(base + ".per_layer_post_norm", blk + ".post_norm.weight");
                // Layer output scale
                set_if(base + ".layer_out_scale", blk + ".layer_output_scale.weight");
            } else if (config_.arch_type == "qwen35" || config_.arch_type == "sensenova_loop" ||
                       is_qwen4exp) {
                set_if(base + ".attn_q", blk + ".attn_q.weight");
                set_if(base + ".attn_k", blk + ".attn_k.weight");
                set_if(base + ".attn_v", blk + ".attn_v.weight");
                set_if(base + ".attn_output", blk + ".attn_output.weight");
                set_if(base + ".attn_q_norm", blk + ".attn_q_norm.weight");
                set_if(base + ".attn_k_norm", blk + ".attn_k_norm.weight");
                set_if(base + ".post_attention_norm", blk + ".post_attention_norm.weight");
                // SSM weights (qwen35 stores them separately; SenseNova fuses qkv+gate
                // into attn_qkv_gate and beta+alpha into ssm_beta_alpha — loaded raw
                // here and split by SensenovaLoopEngine at init).
                set_if(base + ".attn_qkv", blk + ".attn_qkv.weight");
                set_if(base + ".attn_gate", blk + ".attn_gate.weight");
                set_if(base + ".attn_qkv_gate", blk + ".attn_qkv_gate.weight");
                set_if(base + ".ssm_norm", blk + ".ssm_norm.weight");
                set_if(base + ".ssm_a", blk + ".ssm_a");
                set_if(base + ".ssm_dt", blk + ".ssm_dt.bias");
                set_if(base + ".ssm_conv1d", blk + ".ssm_conv1d.weight");
                set_if(base + ".ssm_alpha", blk + ".ssm_alpha.weight");
                set_if(base + ".ssm_beta", blk + ".ssm_beta.weight");
                set_if(base + ".ssm_beta_alpha", blk + ".ssm_beta_alpha.weight");
                set_if(base + ".ssm_out", blk + ".ssm_out.weight");
                // SenseNova mHC routing weights (FP32, per sublayer).
                set_if(base + ".hc_attn_w", blk + ".hc_attn_fn.weight");
                set_if(base + ".hc_attn_b", blk + ".hc_attn_fn.bias");
                set_if(base + ".hc_ffn_w", blk + ".hc_ffn_fn.weight");
                set_if(base + ".hc_ffn_b", blk + ".hc_ffn_fn.bias");
                // Split the fused SSM tensors into the canonical keys Qwen35LinearAttention
                // consumes: attn_qkv_gate -> attn_qkv + attn_gate,
                // ssm_beta_alpha -> ssm_beta + ssm_alpha. FP32 views, shared weight store.
                if (is_sensenova || is_qwen4exp) {
                    const int d_state = config_.ssm_state_size;
                    const int n_group = config_.ssm_group_count;
                    const int dt_rank = config_.ssm_time_step_rank;
                    const int d_inner = config_.ssm_inner_size;
                    const int conv_dim = d_inner + 2 * n_group * d_state;
                    TensorPtr qkv, gate, beta, alpha;
                    auto fused_qkv = weight_store_.get(base + ".attn_qkv_gate");
                    if (fused_qkv && split_fused_cols(fused_qkv, conv_dim, qkv, gate)) {
                        weight_store_.set(base + ".attn_qkv", qkv);
                        weight_store_.set(base + ".attn_gate", gate);
                    }
                    auto fused_ba = weight_store_.get(base + ".ssm_beta_alpha");
                    if (fused_ba && split_fused_cols(fused_ba, dt_rank, beta, alpha)) {
                        weight_store_.set(base + ".ssm_beta", beta);
                        weight_store_.set(base + ".ssm_alpha", alpha);
                    }
                }
                // qwen4exp extras: low-rank mHC mixers, MoE FFN, indexer and the
                // single PLE layer (blk.1). Absent tensors are no-ops.
                if (is_qwen4exp) {
                    set_if(base + ".hc_attn_norm", blk + ".hc_attn_norm.weight");
                    set_if(base + ".hc_attn_up", blk + ".hc_attn_up.weight");
                    set_if(base + ".hc_attn_down_inject", blk + ".hc_attn_down_inject.weight");
                    set_if(base + ".hc_ffn_norm", blk + ".hc_ffn_norm.weight");
                    set_if(base + ".hc_ffn_up", blk + ".hc_ffn_up.weight");
                    set_if(base + ".hc_ffn_down_inject", blk + ".hc_ffn_down_inject.weight");

                    set_if(base + ".ffn_gate_inp", blk + ".ffn_gate_inp.weight");
                    set_if(base + ".ffn_gate_inp_shexp", blk + ".ffn_gate_inp_shexp.weight");
                    set_if(base + ".ffn_gate_exps", blk + ".ffn_gate_exps.weight");
                    set_if(base + ".ffn_up_exps", blk + ".ffn_up_exps.weight");
                    set_if(base + ".ffn_down_exps", blk + ".ffn_down_exps.weight");
                    set_if(base + ".ffn_gate_shexp", blk + ".ffn_gate_shexp.weight");
                    set_if(base + ".ffn_up_shexp", blk + ".ffn_up_shexp.weight");
                    set_if(base + ".ffn_down_shexp", blk + ".ffn_down_shexp.weight");

                    set_if(base + ".indexer_q_proj", blk + ".indexer.q_proj.weight");
                    set_if(base + ".indexer_k_proj", blk + ".indexer.k_proj.weight");
                    set_if(base + ".indexer_q_norm", blk + ".indexer.q_norm.weight");
                    set_if(base + ".indexer_k_norm", blk + ".indexer.k_norm.weight");

                    set_if(base + ".ple_conv1d", blk + ".ple_conv1d.weight");
                    set_if(base + ".ple_key", blk + ".ple_key.weight");
                    set_if(base + ".ple_value", blk + ".ple_value.weight");
                    set_if(base + ".ple_norm_conv", blk + ".ple_norm_conv.weight");
                    set_if(base + ".ple_norm_key", blk + ".ple_norm_key.weight");
                    set_if(base + ".ple_norm_query", blk + ".ple_norm_query.weight");
                }
            } else if (config_.arch_type == "lfm2") {
                // LFM2: hybrid shortconv operator + GQA attention layers. The
                // canonical attn_* names mirror the qwen35 branch so the
                // engine's attention path is shared; shortconv weights follow
                // llama.cpp tensor names (blk.{i}.shortconv.{conv,in_proj,out_proj}).
                set_if(base + ".attn_q", blk + ".attn_q.weight");
                set_if(base + ".attn_k", blk + ".attn_k.weight");
                set_if(base + ".attn_v", blk + ".attn_v.weight");
                set_if(base + ".attn_output", blk + ".attn_output.weight");
                set_if(base + ".attn_q_norm", blk + ".attn_q_norm.weight");
                set_if(base + ".attn_k_norm", blk + ".attn_k_norm.weight");
                set_if(base + ".shortconv_conv", blk + ".shortconv.conv.weight");
                set_if(base + ".shortconv_in_proj", blk + ".shortconv.in_proj.weight");
                set_if(base + ".shortconv_out_proj", blk + ".shortconv.out_proj.weight");
            } else if (config_.arch_type == "lfm3") {
                // LFM3: LFM2's hybrid topology + sandwich norms + per-head
                // sigmoid output gate + a global rope_freqs divisor mask for
                // the full-attention layers (loaded once above). post norms
                // use the gemma4-style GGUF names (post_attention_norm /
                // post_ffw_norm).
                set_if(base + ".attn_q", blk + ".attn_q.weight");
                set_if(base + ".attn_k", blk + ".attn_k.weight");
                set_if(base + ".attn_v", blk + ".attn_v.weight");
                set_if(base + ".attn_output", blk + ".attn_output.weight");
                set_if(base + ".attn_q_norm", blk + ".attn_q_norm.weight");
                set_if(base + ".attn_k_norm", blk + ".attn_k_norm.weight");
                set_if(base + ".attn_gate", blk + ".attn_gate.weight");
                set_if(base + ".post_attention_norm", blk + ".post_attention_norm.weight");
                set_if(base + ".post_ffn_norm", blk + ".post_ffw_norm.weight");
                set_if(base + ".shortconv_conv", blk + ".shortconv.conv.weight");
                set_if(base + ".shortconv_in_proj", blk + ".shortconv.in_proj.weight");
                set_if(base + ".shortconv_out_proj", blk + ".shortconv.out_proj.weight");
            } else if (config_.arch_type == "spark2_5") {
                // Spark-X2.5: fused attn_qkv [n_embd_q+2*n_embd_kv, n_embd] splits into
                // wq/wk/wv along dim0 (row ranges stay block-aligned for GGUF quants,
                // which quantize along dim1/K). attn_gate is the per-head sigmoid
                // output gate [n_head, n_embd]; wo ← attn_output [n_embd, n_embd_q].
                auto qkv = load_tensor(blk + ".attn_qkv.weight", layer_dev);
                if (qkv && qkv->shape().size() == 2) {
                    auto split_rows = [&](int64_t row_begin, int64_t row_end) -> TensorPtr {
                        const int64_t K = qkv->shape()[1];
                        DataType dt = qkv->dtype();
                        size_t row_bytes;
                        if (is_quantized_type(dt)) {
                            if (K % dtype_block_elements(dt) != 0) {
                                LOG_ERROR("spark2_5: attn_qkv K=" + std::to_string(K) +
                                          " not aligned to quant block");
                                return nullptr;
                            }
                            row_bytes =
                                (size_t)(K / dtype_block_elements(dt)) * dtype_block_size(dt);
                        } else {
                            row_bytes = (size_t)K * dtype_size(dt);
                        }
                        auto out = std::make_shared<Tensor>(
                            dt, std::vector<int64_t>{row_end - row_begin, K}, qkv->device());
                        const uint8_t* src = static_cast<const uint8_t*>(qkv->data()) +
                                             static_cast<size_t>(row_begin) * row_bytes;
                        uint8_t* dst = static_cast<uint8_t*>(out->data());
                        size_t bytes = static_cast<size_t>(row_end - row_begin) * row_bytes;
                        if (qkv->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
                            cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice);
#else
                            // A CUDA tensor cannot exist without CUDA compiled in, but
                            // the branch is still type-checked on PPC64LE/other hosts
                            // with no CUDA toolkit.
                            std::memcpy(dst, src, bytes);
#endif
                        } else {
                            std::memcpy(dst, src, bytes);
                        }
                        return out;
                    };
                    const int64_t n_q = static_cast<int64_t>(config_.num_heads) * config_.head_dim;
                    const int64_t n_kv =
                        static_cast<int64_t>(config_.num_kv_heads) * config_.head_dim;
                    if (qkv->shape()[0] == n_q + 2 * n_kv) {
                        weight_store_.set(base + ".wq", split_rows(0, n_q));
                        weight_store_.set(base + ".wk", split_rows(n_q, n_q + n_kv));
                        weight_store_.set(base + ".wv", split_rows(n_q + n_kv, qkv->shape()[0]));
                    } else {
                        LOG_ERROR("spark2_5: unexpected attn_qkv shape " +
                                  std::to_string(qkv->shape()[0]) + "x" +
                                  std::to_string(qkv->shape()[1]));
                    }
                }
                set_if(base + ".attn_gate", blk + ".attn_gate.weight");
                set_if(base + ".wo", blk + ".attn_output.weight");
            } else if (config_.arch_type == "qwen3vl") {
                // Qwen3-VL: standard GQA with QK-norm and MRoPE
                set_if(base + ".wq", blk + ".attn_q.weight");
                set_if(base + ".wk", blk + ".attn_k.weight");
                set_if(base + ".wv", blk + ".attn_v.weight");
                set_if(base + ".wo", blk + ".attn_output.weight");
                set_if(base + ".attn_q_norm", blk + ".attn_q_norm.weight");
                set_if(base + ".attn_k_norm", blk + ".attn_k_norm.weight");
            } else if (config_.arch_type == "xing4_0") {
                // Xing4.0: absorbed MLA (no attn_gate) + mHC hyper-connection
                // mixers + leading dense FFN / sigmoid-routed MoE.
                set_if(base + ".wq_a", blk + ".attn_q_a.weight");
                set_if(base + ".attn_q_a_norm", blk + ".attn_q_a_norm.weight");
                set_if(base + ".wq_b", blk + ".attn_q_b.weight");
                set_if(base + ".kv_a_proj", blk + ".attn_kv_a_mqa.weight");
                set_if(base + ".kv_a_norm", blk + ".attn_kv_a_norm.weight");
                set_if(base + ".attn_k_b", blk + ".attn_k_b.weight");
                set_if(base + ".attn_v_b", blk + ".attn_v_b.weight");
                set_if(base + ".wo", blk + ".attn_output.weight");

                set_if(base + ".hc_attn_fn", blk + ".hc_attn_fn.weight");
                set_if(base + ".hc_attn_base", blk + ".hc_attn_base.weight");
                set_if(base + ".hc_attn_scale", blk + ".hc_attn_scale.weight");
                set_if(base + ".hc_ffn_fn", blk + ".hc_ffn_fn.weight");
                set_if(base + ".hc_ffn_base", blk + ".hc_ffn_base.weight");
                set_if(base + ".hc_ffn_scale", blk + ".hc_ffn_scale.weight");

                // FFN: leading dense blocks use the common gate/up/down above;
                // remaining layers are MoE (sigmoid routing + shared expert).
                if (i >= config_.leading_dense_block_count) {
                    set_if(base + ".ffn_gate_inp", blk + ".ffn_gate_inp.weight");
                    set_if(base + ".ffn_exp_probs_b", blk + ".ffn_exp_probs_b.bias");
                    set_if(base + ".ffn_gate_exps", blk + ".ffn_gate_exps.weight");
                    set_if(base + ".ffn_up_exps", blk + ".ffn_up_exps.weight");
                    set_if(base + ".ffn_down_exps", blk + ".ffn_down_exps.weight");
                    set_if(base + ".ffn_gate_shexp", blk + ".ffn_gate_shexp.weight");
                    set_if(base + ".ffn_up_shexp", blk + ".ffn_up_shexp.weight");
                    set_if(base + ".ffn_down_shexp", blk + ".ffn_down_shexp.weight");
                }
            } else if (config_.arch_type == "flint") {
                // Flint: plain GQA (gemma4-style wq/wk/wv/wo canonical names)
                // + per-head QK-norm + per-head attention sinks. FFN: leading
                // dense blocks use the common gate/up/down above; remaining
                // layers are MoE (sigmoid routing, no bias) + one shared expert.
                set_if(base + ".wq", blk + ".attn_q.weight");
                set_if(base + ".wk", blk + ".attn_k.weight");
                set_if(base + ".wv", blk + ".attn_v.weight");
                set_if(base + ".wo", blk + ".attn_output.weight");
                set_norm_if(base + ".attn_q_norm", blk + ".attn_q_norm.weight");
                set_norm_if(base + ".attn_k_norm", blk + ".attn_k_norm.weight");
                set_if(base + ".attn_sinks", blk + ".attn_sinks.weight");
                // flint 的 attn_norm / ffn_norm 也是 Q8_0 — 公共路径 set_if 存的
                // 是原始量化张量, 这里用 FP32 提升版覆盖 (no-op for FP32/16 核心)。
                set_norm_if(base + ".attn_norm", blk + ".attn_norm.weight");
                set_norm_if(base + ".ffn_norm", blk + ".ffn_norm.weight");
                if (i >= config_.leading_dense_block_count) {
                    set_if(base + ".ffn_gate_inp", blk + ".ffn_gate_inp.weight");
                    set_if(base + ".ffn_gate_exps", blk + ".ffn_gate_exps.weight");
                    set_if(base + ".ffn_up_exps", blk + ".ffn_up_exps.weight");
                    set_if(base + ".ffn_down_exps", blk + ".ffn_down_exps.weight");
                    set_if(base + ".ffn_gate_shexp", blk + ".ffn_gate_shexp.weight");
                    set_if(base + ".ffn_up_shexp", blk + ".ffn_up_shexp.weight");
                    set_if(base + ".ffn_down_shexp", blk + ".ffn_down_shexp.weight");
                }
            } else if (config_.arch_type == "bienenelfe1") {
                // Bienenelfe-1: flint-shaped GQA + per-head QK-norm + sandwich
                // post norms + sigmoid top-6 MoE with routing bias (logits) and
                // one shared expert.
                set_if(base + ".wq", blk + ".attn_q.weight");
                set_if(base + ".wk", blk + ".attn_k.weight");
                set_if(base + ".wv", blk + ".attn_v.weight");
                set_if(base + ".wo", blk + ".attn_output.weight");
                set_if(base + ".attn_q_norm", blk + ".attn_q_norm.weight");
                set_if(base + ".attn_k_norm", blk + ".attn_k_norm.weight");
                set_norm_if(base + ".attn_norm", blk + ".attn_norm.weight");
                set_norm_if(base + ".ffn_norm", blk + ".ffn_norm.weight");
                set_norm_if(base + ".post_attention_norm", blk + ".post_attention_norm.weight");
                set_norm_if(base + ".post_ffn_norm", blk + ".post_ffw_norm.weight");
                if (i >= config_.leading_dense_block_count) {
                    set_if(base + ".ffn_gate_inp", blk + ".ffn_gate_inp.weight");
                    set_if(base + ".ffn_exp_probs_b", blk + ".exp_probs_b.bias");
                    set_if(base + ".ffn_gate_exps", blk + ".ffn_gate_exps.weight");
                    set_if(base + ".ffn_up_exps", blk + ".ffn_up_exps.weight");
                    set_if(base + ".ffn_down_exps", blk + ".ffn_down_exps.weight");
                    set_if(base + ".ffn_gate_shexp", blk + ".ffn_gate_shexp.weight");
                    set_if(base + ".ffn_up_shexp", blk + ".ffn_up_shexp.weight");
                    set_if(base + ".ffn_down_shexp", blk + ".ffn_down_shexp.weight");
                }
            } else if (config_.arch_type == "minicpm5_moe") {
                // MiniCPM5-MoE: plain GQA + elementwise attention output gate,
                // one dense leading FFN, then sigmoid top-k MoE with routing
                // bias and a single shared expert.
                set_norm_if(base + ".attn_norm", blk + ".attn_norm.weight");
                set_if(base + ".wq", blk + ".attn_q.weight");
                set_if(base + ".wk", blk + ".attn_k.weight");
                set_if(base + ".wv", blk + ".attn_v.weight");
                set_if(base + ".wo", blk + ".attn_output.weight");
                set_if(base + ".attn_gate", blk + ".attn_gate.weight");
                set_norm_if(base + ".ffn_norm", blk + ".ffn_norm.weight");
                if (i >= config_.leading_dense_block_count) {
                    set_if(base + ".ffn_gate_inp", blk + ".ffn_gate_inp.weight");
                    set_if(base + ".ffn_exp_probs_b", blk + ".exp_probs_b.bias");
                    set_if(base + ".ffn_gate_exps", blk + ".ffn_gate_exps.weight");
                    set_if(base + ".ffn_up_exps", blk + ".ffn_up_exps.weight");
                    set_if(base + ".ffn_down_exps", blk + ".ffn_down_exps.weight");
                    set_if(base + ".ffn_gate_shexp", blk + ".ffn_gate_shexp.weight");
                    set_if(base + ".ffn_up_shexp", blk + ".ffn_up_shexp.weight");
                    set_if(base + ".ffn_down_shexp", blk + ".ffn_down_shexp.weight");
                }
            } else if (config_.arch_type == "raon1") {
                // Raon-1 mini (KRAFTON): hybrid RDA (linear, head_count_kv[i]==0)
                // + gated NoPE MLA (head_count_kv[i]==1). Every layer carries the
                // Raon-mHC site weights (hc_attn_*/hc_ffn_*).
                bool is_recurrent =
                    (i < (int)config_.head_count_kv.size()) && config_.head_count_kv[i] == 0;
                if (is_recurrent) {
                    // RDA: 3x causal conv1d + Q/K/V projections + low-rank decay
                    // gate (ssm_f_a->ssm_f_b) + decoupled erase/write (ssm_rda)
                    // + full-rank output gate (ssm_g).
                    set_if(base + ".ssm_conv1d_q", blk + ".ssm_conv1d_q.weight");
                    set_if(base + ".ssm_conv1d_k", blk + ".ssm_conv1d_k.weight");
                    set_if(base + ".ssm_conv1d_v", blk + ".ssm_conv1d_v.weight");
                    set_if(base + ".attn_q", blk + ".attn_q.weight");
                    set_if(base + ".attn_k", blk + ".attn_k.weight");
                    set_if(base + ".attn_v", blk + ".attn_v.weight");
                    set_if(base + ".ssm_f_a", blk + ".ssm_f_a.weight");
                    set_if(base + ".ssm_f_b", blk + ".ssm_f_b.weight");
                    set_if(base + ".ssm_beta", blk + ".ssm_beta.weight");
                    set_if(base + ".ssm_rda", blk + ".ssm_rda.weight");
                    set_if(base + ".ssm_a", blk + ".ssm_a");
                    set_if(base + ".ssm_dt", blk + ".ssm_dt.bias");
                    set_if(base + ".ssm_g", blk + ".ssm_g.weight");
                    set_if(base + ".ssm_norm", blk + ".ssm_norm.weight");
                    set_if(base + ".wo", blk + ".attn_output.weight");
                } else {
                    // Gated NoPE MLA: low-rank q/kv + per-head k_b/v_b + output gate.
                    set_if(base + ".wq_a", blk + ".attn_q_a.weight");
                    set_if(base + ".attn_q_a_norm", blk + ".attn_q_a_norm.weight");
                    set_if(base + ".wq_b", blk + ".attn_q_b.weight");
                    set_if(base + ".kv_a_proj", blk + ".attn_kv_a_mqa.weight");
                    set_if(base + ".kv_a_norm", blk + ".attn_kv_a_norm.weight");
                    set_if(base + ".attn_k_b", blk + ".attn_k_b.weight");
                    set_if(base + ".attn_v_b", blk + ".attn_v_b.weight");
                    set_if(base + ".attn_gate", blk + ".attn_gate.weight");
                    set_if(base + ".wo", blk + ".attn_output.weight");
                }
                // FFN: leading dense blocks use the common gate/up/down above;
                // remaining layers are MoE (sigmoid routing + shared expert).
                // NOTE: raon1's router bias is exp_probs_b.bias (no ffn_ prefix).
                if (i >= config_.leading_dense_block_count) {
                    set_if(base + ".ffn_gate_inp", blk + ".ffn_gate_inp.weight");
                    set_if(base + ".ffn_exp_probs_b", blk + ".exp_probs_b.bias");
                    set_if(base + ".ffn_gate_exps", blk + ".ffn_gate_exps.weight");
                    set_if(base + ".ffn_up_exps", blk + ".ffn_up_exps.weight");
                    set_if(base + ".ffn_down_exps", blk + ".ffn_down_exps.weight");
                    set_if(base + ".ffn_gate_shexp", blk + ".ffn_gate_shexp.weight");
                    set_if(base + ".ffn_up_shexp", blk + ".ffn_up_shexp.weight");
                    set_if(base + ".ffn_down_shexp", blk + ".ffn_down_shexp.weight");
                }
                // Raon-mHC site weights (every layer). fn is kept F16/F32 by the
                // converter; base/scale are F32.
                set_if(base + ".hc_attn_fn", blk + ".hc_attn_fn.weight");
                set_if(base + ".hc_attn_base", blk + ".hc_attn_base.weight");
                set_if(base + ".hc_attn_scale", blk + ".hc_attn_scale.weight");
                set_if(base + ".hc_ffn_fn", blk + ".hc_ffn_fn.weight");
                set_if(base + ".hc_ffn_base", blk + ".hc_ffn_base.weight");
                set_if(base + ".hc_ffn_scale", blk + ".hc_ffn_scale.weight");
            } else if (config_.arch_type == "bailingmoe3") {
                // Ling 3.0 hybrid: head_count_kv[i]==0 => GDN recurrent branch,
                // >0 => absorbed MLA branch (per llama.cpp bailingmoe3.cpp).
                bool is_recurrent =
                    (i < (int)config_.head_count_kv.size()) && config_.head_count_kv[i] == 0;
                if (is_recurrent) {
                    // GDN: 3x conv1d + QKV projections (all d_inner) + f/beta/a/dt/g_a + norm
                    set_if(base + ".ssm_conv1d_q", blk + ".ssm_conv1d_q.weight");
                    set_if(base + ".ssm_conv1d_k", blk + ".ssm_conv1d_k.weight");
                    set_if(base + ".ssm_conv1d_v", blk + ".ssm_conv1d_v.weight");
                    set_if(base + ".attn_q", blk + ".attn_q.weight");
                    set_if(base + ".attn_k", blk + ".attn_k.weight");
                    set_if(base + ".attn_v", blk + ".attn_v.weight");
                    set_if(base + ".ssm_f_a", blk + ".ssm_f_a.weight");
                    set_if(base + ".ssm_beta", blk + ".ssm_beta.weight");
                    set_if(base + ".ssm_a", blk + ".ssm_a");
                    set_if(base + ".ssm_dt", blk + ".ssm_dt.bias");
                    set_if(base + ".ssm_g_a", blk + ".ssm_g_a.weight");
                    set_if(base + ".ssm_norm", blk + ".ssm_norm.weight");
                    set_if(base + ".wo", blk + ".attn_output.weight");
                } else {
                    // Absorbed MLA: low-rank q/kv + per-head k_b/v_b + output gate
                    set_if(base + ".wq_a", blk + ".attn_q_a.weight");
                    set_if(base + ".attn_q_a_norm", blk + ".attn_q_a_norm.weight");
                    set_if(base + ".wq_b", blk + ".attn_q_b.weight");
                    set_if(base + ".kv_a_proj", blk + ".attn_kv_a_mqa.weight");
                    set_if(base + ".kv_a_norm", blk + ".attn_kv_a_norm.weight");
                    set_if(base + ".attn_k_b", blk + ".attn_k_b.weight");
                    set_if(base + ".attn_v_b", blk + ".attn_v_b.weight");
                    set_if(base + ".attn_gate", blk + ".attn_gate.weight");
                    set_if(base + ".wo", blk + ".attn_output.weight");
                }
                // FFN: leading dense blocks use the common gate/up/down above;
                // remaining layers are MoE (sigmoid routing + shared expert).
                if (i >= config_.leading_dense_block_count) {
                    set_if(base + ".ffn_gate_inp", blk + ".ffn_gate_inp.weight");
                    set_if(base + ".ffn_exp_probs_b", blk + ".ffn_exp_probs_b.bias");
                    set_if(base + ".ffn_gate_exps", blk + ".ffn_gate_exps.weight");
                    set_if(base + ".ffn_up_exps", blk + ".ffn_up_exps.weight");
                    set_if(base + ".ffn_down_exps", blk + ".ffn_down_exps.weight");
                    set_if(base + ".ffn_gate_shexp", blk + ".ffn_gate_shexp.weight");
                    set_if(base + ".ffn_up_shexp", blk + ".ffn_up_shexp.weight");
                    set_if(base + ".ffn_down_shexp", blk + ".ffn_down_shexp.weight");
                }
            } else if (config_.arch_type == "olala") {
                // Olala 7A1B: per-layer type 'M' (Mamba3-MIMO) or 'V' (Diff-TPA-V2),
                // each followed by a latent MoE. Geodesic scalars on every block.
                const bool is_m =
                    (i < (int)config_.layer_types.size()) && config_.layer_types[i] == 'M';
                // Geodesic residual scalars (every block).
                set_if(base + ".geo_mixer_scale", blk + ".geo_mixer_scale");
                set_if(base + ".geo_mixer_bias", blk + ".geo_mixer_bias");
                set_if(base + ".geo_mlp_scale", blk + ".geo_mlp_scale");
                set_if(base + ".geo_mlp_bias", blk + ".geo_mlp_bias");
                // Shared mixer output projection (mixer_in -> n_embd).
                set_if(base + ".wo", blk + ".attn_output.weight");
                if (is_m) {
                    // Mamba3-MIMO projections / per-head params.
                    set_if(base + ".ssm_in", blk + ".ssm_in.weight");
                    set_if(base + ".ssm_in_dyn", blk + ".ssm_in_dyn.weight");
                    set_if(base + ".ssm_b_norm", blk + ".ssm_b_norm.weight");
                    set_if(base + ".ssm_c_norm", blk + ".ssm_c_norm.weight");
                    set_if(base + ".ssm_b_bias", blk + ".ssm_b_bias");
                    set_if(base + ".ssm_c_bias", blk + ".ssm_c_bias");
                    set_if(base + ".ssm_dt_bias", blk + ".ssm_dt_bias");
                    set_if(base + ".ssm_d", blk + ".ssm_d");
                    set_if(base + ".ssm_mimo_x", blk + ".ssm_mimo_x");
                    set_if(base + ".ssm_mimo_z", blk + ".ssm_mimo_z");
                    set_if(base + ".ssm_mimo_o", blk + ".ssm_mimo_o");
                    set_if(base + ".ssm_m3_bias", blk + ".ssm_m3_bias");
                    set_if(base + ".ssm_m3_mxz", blk + ".ssm_m3_mxz");
                    set_if(base + ".ssm_m3_norms", blk + ".ssm_m3_norms");
                    set_if(base + ".ssm_m3_misc", blk + ".ssm_m3_misc");
                } else {
                    // Diff-TPA-V2 attention.
                    set_if(base + ".wq", blk + ".attn_q.weight");
                    set_if(base + ".attn_wa_k", blk + ".attn_wa_k.weight");
                    set_if(base + ".attn_wa_v", blk + ".attn_wa_v.weight");
                    set_if(base + ".attn_wb_k", blk + ".attn_wb_k.weight");
                    set_if(base + ".attn_wb_v", blk + ".attn_wb_v.weight");
                    set_if(base + ".attn_shift_k", blk + ".attn_shift_k.weight");
                    set_if(base + ".attn_shift_v", blk + ".attn_shift_v.weight");
                    set_if(base + ".attn_lambda", blk + ".attn_lambda.weight");
                    set_norm_if(base + ".attn_softmax_scaler", blk + ".attn_softmax_scaler");
                    set_norm_if(base + ".attn_q_norm", blk + ".attn_q_norm.weight");
                    set_norm_if(base + ".attn_k_norm", blk + ".attn_k_norm.weight");
                    set_if(base + ".attn_gate", blk + ".attn_gate.weight");
                }
                // Latent MoE (every block).
                set_if(base + ".ffn_gate_inp", blk + ".ffn_gate_inp.weight");
                set_if(base + ".ffn_exp_probs_b", blk + ".exp_probs_b");
                set_if(base + ".ffn_latent_down", blk + ".ffn_latent_down.weight");
                set_if(base + ".ffn_latent_up", blk + ".ffn_latent_up.weight");
                set_if(base + ".ffn_up_exps", blk + ".ffn_up_exps.weight");
                set_if(base + ".ffn_down_exps", blk + ".ffn_down_exps.weight");
                set_if(base + ".ffn_up_shexp", blk + ".ffn_up_shexp.weight");
                set_if(base + ".ffn_down_shexp", blk + ".ffn_down_shexp.weight");
            } else if (config_.arch_type == "deepseek2") {
                // GigaChat3 / DeepSeek-V2 lite: absorbed MLA (full Q) + MoE, no mHC.
                set_if(base + ".wq", blk + ".attn_q.weight");
                set_if(base + ".kv_a_proj", blk + ".attn_kv_a_mqa.weight");
                set_if(base + ".kv_a_norm", blk + ".attn_kv_a_norm.weight");
                set_if(base + ".attn_k_b", blk + ".attn_k_b.weight");
                set_if(base + ".attn_v_b", blk + ".attn_v_b.weight");
                set_if(base + ".wo", blk + ".attn_output.weight");
                if (i >= (int)config_.leading_dense_block_count) {
                    set_if(base + ".ffn_gate_inp", blk + ".ffn_gate_inp.weight");
                    set_if(base + ".ffn_exp_probs_b", blk + ".exp_probs_b.bias");
                    set_if(base + ".ffn_gate_exps", blk + ".ffn_gate_exps.weight");
                    set_if(base + ".ffn_up_exps", blk + ".ffn_up_exps.weight");
                    set_if(base + ".ffn_down_exps", blk + ".ffn_down_exps.weight");
                    set_if(base + ".ffn_gate_shexp", blk + ".ffn_gate_shexp.weight");
                    set_if(base + ".ffn_up_shexp", blk + ".ffn_up_shexp.weight");
                    set_if(base + ".ffn_down_shexp", blk + ".ffn_down_shexp.weight");
                }
            } else if (config_.use_mla) {
                set_if(base + ".wq_a", blk + ".attn_q_a.weight");
                set_if(base + ".wq_b", blk + ".attn_q_b.weight");
                set_if(base + ".kv_a_proj", blk + ".attn_kv_a.weight");
                set_if(base + ".kv_b_proj", blk + ".attn_kv_b.weight");
                set_if(base + ".wo", blk + ".attn_output.weight");
            } else if (is_inkling2) {
                // Inkling-2-Mini: hybrid SWA/full attention + MoE + shortconv.
                const bool is_swa =
                    (i < (int)config_.swa_layers.size() && config_.swa_layers[i] == 1);
                // Norms: SWA layers share one attn_norm; full layers have separate q/k/v norms.
                if (is_swa) {
                    set_norm_if(base + ".attn_norm", blk + ".attn_norm.weight");
                } else {
                    set_norm_if(base + ".attn_q_norm", blk + ".attn_q_inp_norm.weight");
                    set_norm_if(base + ".attn_k_norm", blk + ".attn_k_inp_norm.weight");
                    set_norm_if(base + ".attn_v_norm", blk + ".attn_v_inp_norm.weight");
                }
                set_norm_if(base + ".ffn_norm", blk + ".ffn_norm.weight");
                // Attention projections
                set_if(base + ".wq", blk + ".attn_q.weight");
                set_if(base + ".wk", blk + ".attn_k.weight");
                set_if(base + ".wv", blk + ".attn_v.weight");
                set_if(base + ".wo", blk + ".attn_output.weight");
                set_if(base + ".attn_gate", blk + ".attn_gate.weight");
                set_if(base + ".attn_q_clip", blk + ".attn_q_clip.weight");
                set_if(base + ".attn_rel", blk + ".attn_rel.weight");
                set_if(base + ".attn_rel_bias", blk + ".attn_rel_bias.weight");
                set_if(base + ".attn_rel_clip", blk + ".attn_rel_clip.weight");
                set_if(base + ".attn_sink_proj", blk + ".attn_sink_proj.weight");
                // shortconv (causal depthwise conv)
                set_if(base + ".attn_k_conv", blk + ".attn_k_conv.weight");
                set_if(base + ".attn_v_conv", blk + ".attn_v_conv.weight");
                set_if(base + ".attn_post_conv", blk + ".attn_post_conv.weight");
                if (!is_swa) {
                    set_if(base + ".attn_k_conv_proj", blk + ".attn_k_conv_proj.weight");
                    set_if(base + ".attn_v_conv_proj", blk + ".attn_v_conv_proj.weight");
                }
                // attention-residual / ffn-residual mix queries
                if (stored > 0)
                    set_if(base + ".attn_res_query", blk + ".attn_res_query.weight");
                set_if(base + ".ffn_res_query", blk + ".ffn_res_query.weight");
                set_if(base + ".ffn_post_conv", blk + ".ffn_post_conv.weight");
                // MoE
                set_if(base + ".ffn_gate_inp", blk + ".ffn_gate_inp.weight");
                set_if(base + ".ffn_exp_probs_b", blk + ".exp_probs_b.bias");
                set_if(base + ".ffn_gate_up_exps", blk + ".ffn_gate_up_exps.weight");
                set_if(base + ".ffn_gate_up_exps_s", blk + ".ffn_gate_up_exps.scale");
                set_if(base + ".ffn_down_exps", blk + ".ffn_down_exps.weight");
                set_if(base + ".ffn_down_exps_s", blk + ".ffn_down_exps.scale");
                // loop message controllers (core layers only)
                if (stored >= config_.loop_start && stored < config_.loop_end) {
                    static const char* mods[4] = {"attn", "k", "v", "mlp"};
                    for (int m = 0; m < 4; ++m) {
                        std::string p = std::string(".loop_") + mods[m] + "_";
                        set_if(base + p + "down", blk + p + "down.weight");
                        set_if(base + p + "gain", blk + p + "gain.weight");
                        set_if(base + p + "forget", blk + p + "forget.weight");
                    }
                }
            } else if (config_.arch_type == "phimoe") {
                // phimoe: standard GQA attention weights + biases (attn_output.bias,
                // attn_norm.bias, ffn_norm.bias) + MoE expert weights.
                set_if(base + ".wq", blk + ".attn_q.weight");
                set_if(base + ".wk", blk + ".attn_k.weight");
                set_if(base + ".wv", blk + ".attn_v.weight");
                set_if(base + ".wo", blk + ".attn_output.weight");
                set_if(base + ".bo", blk + ".attn_output.bias");
                set_if(base + ".attn_norm_bias", blk + ".attn_norm.bias");
                set_if(base + ".ffn_norm_bias", blk + ".ffn_norm.bias");
                // MoE weights (expert axis is last = 3rd dim)
                set_if(base + ".ffn_gate_inp", blk + ".ffn_gate_inp.weight");
                set_if(base + ".ffn_gate_exps", blk + ".ffn_gate_exps.weight");
                set_if(base + ".ffn_up_exps", blk + ".ffn_up_exps.weight");
                set_if(base + ".ffn_down_exps", blk + ".ffn_down_exps.weight");
            } else if (config_.arch_type == "glm4") {
                // GLM-4.6V: llama-shaped GQA + q/k/v biases (loaded below) +
                // sandwich post norms. FFN up projection is fused:
                // blk.N.ffn_up.weight is [2*n_ff, n_embd] with the gate rows
                // first and the up rows second (ggml_swiglu semantics), so it is
                // split into the canonical gate_proj/up_proj pair here. The
                // common set_if above already stashed the fused tensor in
                // up_proj; both halves overwrite it.
                set_if(base + ".wq", blk + ".attn_q.weight");
                set_if(base + ".wk", blk + ".attn_k.weight");
                set_if(base + ".wv", blk + ".attn_v.weight");
                set_if(base + ".wo", blk + ".attn_output.weight");
                set_if(base + ".post_attention_norm", blk + ".post_attention_norm.weight");
                set_if(base + ".post_ffn_norm", blk + ".post_ffw_norm.weight");
                auto fused_up = weight_store_.get(base + ".up_proj");
                TensorPtr gate_proj, up_proj;
                if (fused_up && fused_up->ndim() == 2 &&
                    split_fused_cols(fused_up, static_cast<int>(fused_up->shape()[0] / 2),
                                     gate_proj, up_proj)) {
                    if (layer_dev == DeviceType::CUDA) {
                        // split_fused_cols produces host tensors; offload must
                        // follow the layer's device or the CUDA GEMV sees a
                        // host pointer.
                        gate_proj->to_device(DeviceType::CUDA);
                        up_proj->to_device(DeviceType::CUDA);
                    }
                    weight_store_.set(base + ".gate_proj", gate_proj);
                    weight_store_.set(base + ".up_proj", up_proj);
                } else {
                    LOG_ERROR("glm4: failed to split fused ffn_up at layer " +
                              std::to_string(i));
                }
            } else {
                // Standard GQA attention
                set_if(base + ".wq", blk + ".attn_q.weight");
                set_if(base + ".wk", blk + ".attn_k.weight");
                set_if(base + ".wv", blk + ".attn_v.weight");
                set_if(base + ".wo", blk + ".attn_output.weight");
                // QK-Norm 架构 (Qwen3 DFlash/DSPark 等) 的逐 head q/k norm:
                // 仅当 GGUF 存在对应 key 时加载 (set_if 幂等, 对普通 GQA 模型无副作用)。
                set_if(base + ".attn_q_norm", blk + ".attn_q_norm.weight");
                set_if(base + ".attn_k_norm", blk + ".attn_k_norm.weight");

                // DFlash2: block-causal dynamic depthwise conv. GGUF tensor
                // names: conv_base carries no ".weight" suffix while conv_proj
                // does (upstream tn(..., "weight", i) / tn(..., i)).
                if (config_.dflash_selector_top_k > 0) {
                    set_if(base + ".dflash_attn_conv_base", blk + ".attn_conv_base");
                    set_if(base + ".dflash_attn_conv_proj", blk + ".attn_conv_proj.weight");
                    set_if(base + ".dflash_ffn_conv_base", blk + ".ffn_conv_base");
                    set_if(base + ".dflash_ffn_conv_proj", blk + ".ffn_conv_proj.weight");
                }
            }

            // Biases (may not exist for all architectures)
            set_if(base + ".bq", blk + ".attn_q.bias");
            set_if(base + ".bk", blk + ".attn_k.bias");
            set_if(base + ".bv", blk + ".attn_v.bias");

            // Neox RoPE: convert interleaved weights to half-split format
            // so that both CPU and GPU RoPE use (x[d], x[d+half_dim]) indexing
            if (config_.use_neox_rope) {
                // For Gemma4, SWA and full-attention layers have different head dimensions
                bool is_swa = (i < (int)config_.swa_layers.size() && config_.swa_layers[i] == 1);
                int layer_head_dim = is_swa ? config_.head_dim_swa : config_.head_dim;
                int layer_num_heads = is_swa ? config_.num_heads_swa : config_.num_heads;

                auto wq = weight_store_.get(base + ".wq");
                if (wq) {
                    int wq_rows = static_cast<int>(wq->shape()[0]);
                    // Use actual head dim inferred from tensor shape for robustness
                    int wq_head_dim = (layer_num_heads > 0) ? wq_rows / layer_num_heads
                                                            : wq_rows / config_.num_heads;
                    int wq_num_heads = wq_rows / wq_head_dim;
                    weight_store_.set(base + ".wq",
                                      inverse_neox_permute_rows(wq, wq_num_heads, wq_head_dim));
                }

                auto wk = weight_store_.get(base + ".wk");
                if (wk) {
                    int wk_rows = static_cast<int>(wk->shape()[0]);
                    // For Gemma4, WK head_dim matches the layer's head_dim (SWA or full)
                    int wk_head_dim = layer_head_dim;
                    int wk_kv_heads = wk_rows / wk_head_dim;
                    if (wk_kv_heads > 0) {
                        weight_store_.set(base + ".wk",
                                          inverse_neox_permute_rows(wk, wk_kv_heads, wk_head_dim));
                    }
                }
            }
        }

        // DeepSeek-MTP style nextn block(s): load the trailing blk.{N}.*
        // decoder weights (standard names) plus nextn.{eh_proj,enorm,hnorm,..}
        // under "mtp.*" keys so an MTP draft module can consume them. The
        // trunk loop above deliberately skipped these layers.
        //
        // qwen4exp also ships a nextn block, but its hnorm/hc_head_* operate on
        // 4-stream hidden states and are not the qwen35 MTP layout. It is left
        // unloaded (MTP disabled) until the 4-stream draft head is implemented.
        if (config_.n_nextn_layers > 0 && config_.arch_type != "qwen4exp") {
            const int trunk = config_.num_layers;
            for (int j = 0; j < config_.n_nextn_layers; ++j) {
                const int b = trunk + j;
                const std::string blk = "blk." + std::to_string(b);
                // Canonical trunk-style keys ("layers.64.*") so the registered
                // per-layer weight init can build a LayerWeights for the MTP
                // decoder exactly like a trunk layer.
                const std::string base = "layers." + std::to_string(b);
                // `trunk` is the first nextn index and is intentionally one
                // past layer_devices.size(); use the last real trunk device.
                DeviceType dev = layer_devices.empty() ? first_layer_dev : layer_devices.back();

                auto set_if = [&](const std::string& canonical, const std::string& gguf_name) {
                    auto t = load_tensor(gguf_name, dev);
                    if (t)
                        weight_store_.set(canonical, t);
                };

                // Decoder layer (same field set as the qwen35 trunk branch).
                set_if(base + ".attn_norm", blk + ".attn_norm.weight");
                set_if(base + ".attn_q", blk + ".attn_q.weight");
                set_if(base + ".attn_k", blk + ".attn_k.weight");
                set_if(base + ".attn_v", blk + ".attn_v.weight");
                set_if(base + ".attn_output", blk + ".attn_output.weight");
                set_if(base + ".attn_gate", blk + ".attn_gate.weight");
                set_if(base + ".attn_q_norm", blk + ".attn_q_norm.weight");
                set_if(base + ".attn_k_norm", blk + ".attn_k_norm.weight");
                set_if(base + ".post_attention_norm", blk + ".post_attention_norm.weight");
                set_if(base + ".ssm_norm", blk + ".ssm_norm.weight");
                set_if(base + ".ssm_a", blk + ".ssm_a");
                set_if(base + ".ssm_dt", blk + ".ssm_dt.bias");
                set_if(base + ".ssm_conv1d", blk + ".ssm_conv1d.weight");
                set_if(base + ".ssm_alpha", blk + ".ssm_alpha.weight");
                set_if(base + ".ssm_beta", blk + ".ssm_beta.weight");
                set_if(base + ".ssm_out", blk + ".ssm_out.weight");
                set_if(base + ".gate_proj", blk + ".ffn_gate.weight");
                set_if(base + ".down_proj", blk + ".ffn_down.weight");
                set_if(base + ".up_proj", blk + ".ffn_up.weight");

                // MTP glue tensors.
                set_if("mtp.eh_proj", blk + ".nextn.eh_proj.weight");
                set_if("mtp.enorm", blk + ".nextn.enorm.weight");
                set_if("mtp.hnorm", blk + ".nextn.hnorm.weight");
                // Optional explicit copies; engines fall back to the shared
                // trunk output/embedding when absent.
                set_if("mtp.embed_tokens", blk + ".nextn.embed_tokens.weight");
                set_if("mtp.shared_head_head", blk + ".nextn.shared_head_head.weight");
                set_if("mtp.shared_head_norm", blk + ".nextn.shared_head_norm.weight");

                LOG_INFO("Loaded MTP nextn layer " + std::to_string(j) + " from " + blk);
            }
        }

        // Vision / Multimodal weights (mmproj)
        // Auto-scan all tensors with v.* or mm.* prefixes
        // Vision weights stay on CPU (loaded separately via load_vision_weights)
        {
            for (const auto& name : loader.tensor_names()) {
                if (name.size() >= 2 &&
                    (name.compare(0, 2, "v.") == 0 || name.compare(0, 3, "mm.") == 0)) {
                    auto t = load_tensor(name, DeviceType::CPU);
                    if (t)
                        weight_store_.set(name, t);
                }
            }
        }
    } else {
        auto te = resolve_weight(mapping.token_embedding, first_layer_dev);
        if (!te) {
            LOG_ERROR("Failed to load token embedding");
            return false;
        }
        weight_store_.set("token_embedding", te);

        auto on = resolve_weight(mapping.output_norm, last_layer_dev);
        if (on)
            weight_store_.set("output_norm", on);

        if (!mapping.tie_embeddings) {
            auto ow = resolve_weight(mapping.output_weight, last_layer_dev);
            if (ow)
                weight_store_.set("output_weight", ow);
        }

        for (int i = 0; i < config_.num_layers; ++i) {
            std::string prefix = WeightMapper::format_layer_prefix(mapping.layer_prefix_pattern, i);
            DeviceType layer_dev = layer_devices[i];

            auto set_if = [&](const std::string& canonical, const WeightAlias& alias) {
                auto t = resolve_weight(alias, layer_dev, prefix);
                if (t)
                    weight_store_.set(canonical, t);
            };

            std::string base = "layers." + std::to_string(i);

            // Common weights
            set_if(base + ".attn_norm", mapping.layer.attn_norm);
            set_if(base + ".ffn_norm", mapping.layer.ffn_norm);
            set_if(base + ".wo", mapping.layer.wo);
            set_if(base + ".gate_proj", mapping.layer.gate_proj);
            set_if(base + ".down_proj", mapping.layer.down_proj);
            set_if(base + ".up_proj", mapping.layer.up_proj);

            // GQA attention
            set_if(base + ".wq", mapping.layer.wq);
            set_if(base + ".wk", mapping.layer.wk);
            set_if(base + ".wv", mapping.layer.wv);

            // MLA attention
            set_if(base + ".wq_a", mapping.layer.wq_a);
            set_if(base + ".wq_b", mapping.layer.wq_b);
            set_if(base + ".kv_a_proj", mapping.layer.kv_a_proj);
            set_if(base + ".kv_b_proj", mapping.layer.kv_b_proj);

            // Qwen35 full attention
            set_if(base + ".attn_q", mapping.layer.attn_q);
            set_if(base + ".attn_k", mapping.layer.attn_k);
            set_if(base + ".attn_v", mapping.layer.attn_v);
            set_if(base + ".attn_output", mapping.layer.attn_output);
            set_if(base + ".attn_q_norm", mapping.layer.attn_q_norm);
            set_if(base + ".attn_k_norm", mapping.layer.attn_k_norm);
            set_if(base + ".post_attention_norm", mapping.layer.post_attention_norm);

            // Qwen35 SSM
            set_if(base + ".attn_qkv", mapping.layer.attn_qkv);
            set_if(base + ".attn_gate", mapping.layer.attn_gate);
            set_if(base + ".ssm_conv1d", mapping.layer.ssm_conv1d);
            set_if(base + ".ssm_dt", mapping.layer.ssm_dt);
            set_if(base + ".ssm_a", mapping.layer.ssm_a);
            set_if(base + ".ssm_alpha", mapping.layer.ssm_alpha);
            set_if(base + ".ssm_beta", mapping.layer.ssm_beta);
            set_if(base + ".ssm_norm", mapping.layer.ssm_norm);
            set_if(base + ".ssm_out", mapping.layer.ssm_out);
        }
    }

    LOG_INFO("Loaded " + std::to_string(weight_store_.size()) + " weights from " + format_name_ +
             " for arch: " + config_.arch_type);
    return true;
}

bool Model::load_from_loader(ModelLoader& loader, const std::vector<DeviceTarget>& layer_devices) {
    // Convert DeviceTarget to DeviceType, then delegate.
    // For multi-GPU: call cudaSetDevice before each layer's tensor loading
    // so CUDA allocations land on the correct GPU.
    std::vector<DeviceType> type_vec;
    type_vec.reserve(layer_devices.size());
    for (auto& dt : layer_devices)
        type_vec.push_back(dt.type);

#ifdef USE_CUDA
    // Set device before model-level weights (token_embedding, output)
    // which go to the first/last layer's device.
    DeviceType first_type = layer_devices.empty() ? DeviceType::CPU : layer_devices.front().type;
    DeviceType last_type = layer_devices.empty() ? DeviceType::CPU : layer_devices.back().type;
    if (first_type == DeviceType::CUDA && !layer_devices.empty())
        cudaSetDevice(layer_devices.front().device_id);
    if (last_type == DeviceType::CUDA && !layer_devices.empty())
        cudaSetDevice(layer_devices.back().device_id);
#endif

    // Load using the DeviceType overload (model-level + per-layer tensor loading)
    bool ok = load_from_loader(loader, type_vec);
    if (!ok)
        return false;

    // Set cudaSetDevice per layer block for CUDA allocations
    // Note: this is a best-effort approach since the actual tensor loading
    // happens inside load_from_loader(DeviceType). The per-layer loop in that
    // function calls loader.get_tensor(name, layer_dev) which creates tensors
    // on the target device type. For multi-GPU, we need to ensure the correct
    // CUDA context is active during allocation. Since load_from_loader(DeviceType)
    // iterates layers sequentially, and DeviceTarget preserves the per-layer
    // device_id, we rely on the model loading being done with contiguous GPU
    // assignments where cudaSetDevice before a block covers all layers in that block.
#ifdef USE_CUDA
    for (int i = 0; i < config_.num_layers && i < static_cast<int>(layer_devices.size()); ++i) {
        if (layer_devices[i].is_cuda()) {
            cudaSetDevice(layer_devices[i].device_id);
        }
        // Re-touch layer weights to ensure they're on the correct device
        // (if loading already happened on GPU 0, re-move them)
        // This is only needed for the legacy single-device load path;
        // for proper per-layer loading, the tensor is already on the right device.
    }
#endif

    return true;
}

void Model::set_config(const ModelConfig& config) {
    config_ = config;
}

void Model::set_device(DeviceType device) {
    device_ = device;
}

void Model::set_quant_policy(const QuantPolicy& policy) {
    quant_policy_ = policy;
}

TensorPtr Model::get_weight(const std::string& name) const {
    return weight_store_.get(name);
}

int64_t Model::metadata_int(const std::string& key, int64_t default_val) const {
    return loader_ ? loader_->get_metadata_int(key, default_val) : default_val;
}

std::string Model::metadata_str(const std::string& key, const std::string& default_val) const {
    return loader_ ? loader_->get_metadata_str(key, default_val) : default_val;
}

bool Model::load_vision_weights(const std::string& mmproj_path, DeviceType device) {
    vision_loader_ = ModelLoaderRegistry::instance().create_loader(mmproj_path);
    if (!vision_loader_) {
        LOG_ERROR("No loader found for mmproj: " + mmproj_path);
        return false;
    }

    if (!vision_loader_->load(mmproj_path)) {
        LOG_ERROR("Failed to load mmproj: " + mmproj_path);
        return false;
    }

    // Auto-scan all tensors from the mmproj file.
    // Vision tensors have prefixes: v.* (v.blk.*, v.patch_embd.*, v.position_embd.*, etc.)
    // Projector tensors have prefix: mm.*
    // Instead of hardcoding each tensor name, we load all tensors matching these prefixes.
    int loaded_count = 0;
    for (const auto& name : vision_loader_->tensor_names()) {
        if (name.size() >= 2 && (name.compare(0, 2, "v.") == 0 || name.compare(0, 3, "mm.") == 0)) {
            auto t = vision_loader_->get_tensor(name, device);
            if (t) {
                weight_store_.set(name, t);
                ++loaded_count;
            }
        }
    }

    // Don't close vision_loader_ - keep mmap alive for zero-copy tensor references

    LOG_INFO("Loaded " + std::to_string(loaded_count) + " vision/mmproj weights from " +
             mmproj_path + " (total weights: " + std::to_string(weight_store_.size()) + ")");
    return true;
}

// ConfigParserRegistry, WeightInitRegistry, ArchCapabilityRegistry implementations
// and their static auto-registrations are defined in:
//   arch_config_parser.cpp, arch_weight_init.cpp, arch_capability.cpp
// They were removed from this file to avoid ODR violations that caused
// static auto-registrations to be silently discarded by the linker.

// Keep the fallback parse_common_gguf_config for parse_config_from_gguf's fallback path.
// (arch_config_parser.cpp has its own copy used by registered parsers.)

static ModelConfig parse_common_gguf_config(ModelLoader& loader, const std::string& arch) {
    ModelConfig cfg;
    cfg.vocab_size = static_cast<int>(loader.get_metadata_int(arch + ".vocab_size", 0));
    cfg.hidden_dim = static_cast<int>(loader.get_metadata_int(arch + ".embedding_length", 4096));
    cfg.intermediate_dim =
        static_cast<int>(loader.get_metadata_int(arch + ".feed_forward_length", 11008));
    cfg.num_layers = static_cast<int>(loader.get_metadata_int(arch + ".block_count", 32));
    cfg.num_heads = static_cast<int>(loader.get_metadata_int(arch + ".attention.head_count", 32));
    cfg.num_kv_heads =
        static_cast<int>(loader.get_metadata_int(arch + ".attention.head_count_kv", cfg.num_heads));
    cfg.head_dim = static_cast<int>(loader.get_metadata_int(arch + ".attention.key_length", 0));
    if (cfg.head_dim == 0)
        cfg.head_dim = cfg.hidden_dim / cfg.num_heads;
    cfg.rope_theta =
        static_cast<float>(loader.get_metadata_float(arch + ".rope.freq_base", 10000.0));
    cfg.rms_norm_eps = static_cast<float>(
        loader.get_metadata_float(arch + ".attention.layer_norm_rms_epsilon", 1e-6));
    cfg.max_seq_len = static_cast<int>(loader.get_metadata_int(arch + ".context_length", 4096));
    cfg.arch_type = arch;
    cfg.norm_type = NormType::RMSNorm;
    cfg.ffn_activation = ActivationType::SiLU_GELU;
    cfg.use_gqa = (cfg.num_kv_heads != cfg.num_heads);

    if (cfg.vocab_size == 0) {
        auto embd_shape = loader.get_tensor_shape("token_embd.weight");
        if (!embd_shape.empty() && embd_shape.size() >= 2) {
            cfg.vocab_size = static_cast<int>(embd_shape[0]);
        } else if (loader.has_tensor("token_embd.weight")) {
            cfg.vocab_size = 32000;
        }
        if (cfg.vocab_size == 0)
            cfg.vocab_size = 32000;
    }

    // Read suppress_tokens from GGUF metadata (for archs without a registered parser)
    cfg.suppress_tokens = loader.get_metadata_int_array("tokenizer.ggml.suppress_tokens", {});

    return cfg;
}

}  // namespace forge
