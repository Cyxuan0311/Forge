#pragma once

#include <cstdint>
#include <variant>

#include "model_loader.h"

namespace forge {

enum class GgmlDType : uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ1_S   = 19,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    I8      = 24,
    I16     = 25,
    I32     = 26,
    I64     = 27,
    F64     = 28,
    IQ1_M   = 29,
    BF16    = 30,
    TQ1_0   = 34,   // GGML TQ1_0 (ternary, 28 bytes / 128 trits)
    NVFP4   = 40,   // GGML NVFP4 (4-bit, 64 elements/block)
    Q2_0    = 42,   // GGML Q2_0 (2-bit, 64 elements/block)
    PTQ1_0  = 143,  // Prism private GGUF dialect (ternary, Hadamard-folded)
};

struct GgufTensorInfo {
    std::string name;
    std::vector<int64_t> dims;
    GgmlDType dtype;
    int64_t offset;
    int64_t data_offset;
};

struct GgufLoadedTensor {
    std::string name;
    DataType dtype;
    GgmlDType orig_dtype;
    std::vector<int64_t> shape;
    int64_t file_offset;  // offset inside shard `shard`
    int64_t data_size;
    bool is_gguf_layout;
    int shard = 0;  // which split file carries this tensor (0 = primary)
};

// One mmap'd split file. Multi-part GGUFs (split.count > 1) share one metadata
// section in the first shard; every shard carries its own tensor table.
struct GgufShard {
    int fd = -1;
    void* data = nullptr;
    size_t size = 0;
    std::string path;
};

class GgufModel : public ModelLoader {
public:
    GgufModel() = default;
    ~GgufModel() override;

    bool load(const std::string& path) override;
    void close() override;

    bool has_tensor(const std::string& name) const override;
    TensorPtr get_tensor(const std::string& name,
                         DeviceType device = DeviceType::CPU) const override;

    std::string get_metadata_str(const std::string& key,
                                 const std::string& default_val = "") const override;
    int64_t get_metadata_int(const std::string& key, int64_t default_val = 0) const override;
    double get_metadata_float(const std::string& key, double default_val = 0.0) const override;
    std::vector<int32_t> get_metadata_int_array(
        const std::string& key, const std::vector<int32_t>& default_val = {}) const override;
    std::vector<float> get_metadata_float_array(
        const std::string& key, const std::vector<float>& default_val = {}) const override;
    // UINT64/INT64 arrays (e.g. qwen4exp PLE hash parameters).
    std::vector<int64_t> get_metadata_int64_array(
        const std::string& key, const std::vector<int64_t>& default_val = {}) const;

    bool supports_format(const std::string& path) const override;
    std::string format_name() const override { return "gguf"; }

    std::vector<std::string> tensor_names() const override;
    size_t num_tensors() const override { return tensors_.size(); }

    std::vector<int64_t> get_tensor_shape(const std::string& name) const override;

    const std::unordered_map<std::string, std::string>& metadata_str() const {
        return metadata_str_;
    }
    const std::unordered_map<std::string, int64_t>& metadata_int() const { return metadata_int_; }
    const std::unordered_map<std::string, double>& metadata_float() const {
        return metadata_float_;
    }
    const std::vector<GgufLoadedTensor>& tensors() const { return tensors_; }

    // Lock the mmap region in physical RAM (mlock). Returns true on success.
    // No-op if already locked or no mmap active. Only affects CPU-side weights.
    bool mlock_mmap();

    // Warm the kernel page cache for the mapped model file (hint + parallel
    // sequential read). Prevents the cold-start page-fault storm that otherwise
    // hits the first forward pass when the model lives on slow storage (USB).
    // nthreads <= 0 uses min(8, hardware_concurrency). No-op if no mmap active.
    void prefetch_pages(int nthreads = 0);

private:
    // Drop the host pages backing [ptr, ptr+len) after a tensor has been copied
    // to the GPU. No-op when FORGE_KEEP_HOST_PAGES is set or no mmap is active.
    void release_host_pages(const void* ptr, size_t len, int shard = 0) const;

    // Parse and mmap one additional split file (split.count > 1), appending its
    // tensor table to the shared index. Metadata is shared from the primary
    // shard; only the tensor table and data offset are read here.
    bool load_split_shard(const std::string& path);

    int fd_ = -1;
    void* mapped_data_ = nullptr;
    size_t mapped_size_ = 0;

    std::vector<GgufShard> shards_;

    std::unordered_map<std::string, std::string> metadata_str_;
    std::unordered_map<std::string, int64_t> metadata_int_;
    std::unordered_map<std::string, double> metadata_float_;
    std::unordered_map<std::string, std::vector<int32_t>> metadata_int_arrays_;
    std::unordered_map<std::string, std::vector<float>> metadata_float_arrays_;
    std::unordered_map<std::string, std::vector<int64_t>> metadata_int64_arrays_;

    std::vector<GgufLoadedTensor> tensors_;
    std::unordered_map<std::string, size_t> name_index_;
};

}  // namespace forge
