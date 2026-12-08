#include "forge/gguf_model.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <vector>

#include "../core/platform.h"
#include "forge/fp16_compat.h"
#include "forge/logger.h"
#include "forge/quant_traits.h"

#ifdef USE_CUDA
#    include <cuda_runtime.h>
#endif

namespace forge {

static const char* ggml_dtype_name(GgmlDType dt) {
    switch (dt) {
    case GgmlDType::F32:
        return "F32";
    case GgmlDType::F16:
        return "F16";
    case GgmlDType::Q4_0:
        return "Q4_0";
    case GgmlDType::Q4_1:
        return "Q4_1";
    case GgmlDType::Q5_0:
        return "Q5_0";
    case GgmlDType::Q5_1:
        return "Q5_1";
    case GgmlDType::Q8_0:
        return "Q8_0";
    case GgmlDType::Q8_1:
        return "Q8_1";
    case GgmlDType::Q2_K:
        return "Q2_K";
    case GgmlDType::Q3_K:
        return "Q3_K";
    case GgmlDType::Q4_K:
        return "Q4_K";
    case GgmlDType::Q5_K:
        return "Q5_K";
    case GgmlDType::Q6_K:
        return "Q6_K";
    case GgmlDType::Q8_K:
        return "Q8_K";
    case GgmlDType::IQ2_XXS:
        return "IQ2_XXS";
    case GgmlDType::IQ2_XS:
        return "IQ2_XS";
    case GgmlDType::IQ3_XXS:
        return "IQ3_XXS";
    case GgmlDType::IQ1_S:
        return "IQ1_S";
    case GgmlDType::IQ4_NL:
        return "IQ4_NL";
    case GgmlDType::IQ3_S:
        return "IQ3_S";
    case GgmlDType::IQ2_S:
        return "IQ2_S";
    case GgmlDType::IQ4_XS:
        return "IQ4_XS";
    case GgmlDType::IQ1_M:
        return "IQ1_M";
    case GgmlDType::BF16:
        return "BF16";
    case GgmlDType::TQ1_0:
        return "TQ1_0";
    case GgmlDType::NVFP4:
        return "NVFP4";
    case GgmlDType::Q2_0:
        return "Q2_0";
    case GgmlDType::PTQ1_0:
        return "PTQ1_0";
    case GgmlDType::I8:
        return "I8";
    case GgmlDType::I16:
        return "I16";
    case GgmlDType::I32:
        return "I32";
    case GgmlDType::I64:
        return "I64";
    case GgmlDType::F64:
        return "F64";
    default:
        return "UNKNOWN";
    }
}

static DataType ggml_dtype_to_dtype(GgmlDType dt) {
    switch (dt) {
    case GgmlDType::F32:
        return DataType::FP32;
    case GgmlDType::F16:
        return DataType::FP16;
    case GgmlDType::Q4_0:
        return DataType::Q4_0;
    case GgmlDType::Q4_1:
        return DataType::Q4_1;
    case GgmlDType::Q5_0:
        return DataType::Q5_0;
    case GgmlDType::Q5_1:
        return DataType::Q5_1;
    case GgmlDType::Q8_0:
        return DataType::Q8_0;
    case GgmlDType::Q8_1:
        return DataType::INT8;
    case GgmlDType::Q2_K:
        return DataType::Q2_K;
    case GgmlDType::Q3_K:
        return DataType::Q3_K;
    case GgmlDType::Q4_K:
        return DataType::Q4_K;
    case GgmlDType::Q5_K:
        return DataType::Q5_K;
    case GgmlDType::Q6_K:
        return DataType::Q6_K;
    // IQ types
    case GgmlDType::IQ2_S:
        return DataType::IQ2_S;
    case GgmlDType::IQ2_XXS:
        return DataType::IQ2_XXS;
    case GgmlDType::IQ4_NL:
        return DataType::IQ4_NL;
    case GgmlDType::IQ2_XS:
        return DataType::IQ2_XS;
    case GgmlDType::IQ3_S:
        return DataType::IQ3_S;
    case GgmlDType::IQ4_XS:
        return DataType::IQ4_XS;
    case GgmlDType::IQ3_XXS:
        return DataType::IQ3_XXS;
    case GgmlDType::IQ1_S:
        return DataType::IQ1_S;
    case GgmlDType::IQ1_M:
        return DataType::IQ1_M;
    case GgmlDType::BF16:
        return DataType::BF16;
    // Standard GGUF TQ1_0 (54B/256 trits, no Hadamard) is distinct from the
    // Prism private PTQ1_0 dialect (28B/128 trits, folded Hadamard basis).
    case GgmlDType::TQ1_0:
        return DataType::TQ1_0;
    case GgmlDType::PTQ1_0:
        return DataType::PTQ1_0;
    case GgmlDType::NVFP4:
        return DataType::NVFP4;
    case GgmlDType::Q2_0:
        return DataType::Q2_0;
    default:
        throw std::runtime_error(std::string("Unsupported GGUF tensor type '") +
                                 ggml_dtype_name(dt) +
                                 "' (GgmlDType=" + std::to_string(static_cast<uint32_t>(dt)) +
                                 "). Forge does not yet support this quantization format. "
                                 "Please use a model with a supported format (Q4_0, Q4_1, Q4_K, "
                                 "Q5_K, Q6_K, Q3_K, Q8_0, IQ2_S, F16, BF16, etc.)");
    }
}

GgufModel::~GgufModel() {
    close();
}

namespace {

// Read a GGUF string (uint64 length + bytes). Returns false on truncation.
bool gguf_read_string(const uint8_t* data, size_t size, size_t& off, std::string* out) {
    if (off + 8 > size)
        return false;
    uint64_t len;
    std::memcpy(&len, data + off, 8);
    off += 8;
    if (len > size - off)
        return false;
    if (out)
        out->assign(reinterpret_cast<const char*>(data + off), static_cast<size_t>(len));
    off += static_cast<size_t>(len);
    return true;
}

// Skip one metadata value of GGUF type `vtype`.
bool gguf_skip_value(const uint8_t* data, size_t size, size_t& off, uint32_t vtype) {
    auto need = [&](size_t n) { return off + n <= size; };
    switch (vtype) {
    case 0:
    case 1:
    case 7:
        if (!need(1))
            return false;
        off += 1;
        return true;
    case 2:
    case 3:
        if (!need(2))
            return false;
        off += 2;
        return true;
    case 4:
    case 5:
    case 6:
        if (!need(4))
            return false;
        off += 4;
        return true;
    case 8:
        return gguf_read_string(data, size, off, nullptr);
    case 9: {
        if (!need(4 + 8))
            return false;
        uint32_t et;
        std::memcpy(&et, data + off, 4);
        off += 4;
        uint64_t n;
        std::memcpy(&n, data + off, 8);
        off += 8;
        for (uint64_t i = 0; i < n; ++i) {
            if (!gguf_skip_value(data, size, off, et))
                return false;
        }
        return true;
    }
    case 10:
    case 11:
    case 12:
        if (!need(8))
            return false;
        off += 8;
        return true;
    default:
        return false;
    }
}

// Replace the shard number in "...-00002-of-00003.gguf" with `index`.
std::string gguf_shard_path(const std::string& path, int index) {
    const size_t ofpos = path.rfind("-of-");
    if (ofpos == std::string::npos)
        return path;
    size_t num_start = ofpos;
    while (num_start > 0 && path[num_start - 1] >= '0' && path[num_start - 1] <= '9')
        --num_start;
    if (num_start == ofpos)
        return path;
    const int width = static_cast<int>(ofpos - num_start);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%0*d", width, index);
    return path.substr(0, num_start) + buf + path.substr(ofpos);
}

}  // namespace

// Secondary split files carry no model metadata: parse the header only far
// enough to reach the tensor table, then append its tensors to the shared
// index. `shards_` was seeded with the primary file by load().
bool GgufModel::load_split_shard(const std::string& path) {
    int fd = forge_open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        LOG_WARN("GGUF split: cannot open '" + path + "'");
        return false;
    }
    forge_stat_t sb;
    if (forge_fstat(fd, &sb) < 0) {
        forge_close(fd);
        return false;
    }
    const size_t size = static_cast<size_t>(sb.st_size);
    void* mapped = forge_mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == FORGE_MAP_FAILED) {
        forge_close(fd);
        return false;
    }
    const uint8_t* data = static_cast<const uint8_t*>(mapped);

    uint32_t magic;
    std::memcpy(&magic, data, 4);
    if (magic != 0x46554747) {
        forge_munmap(mapped, size);
        forge_close(fd);
        return false;
    }
    uint32_t version;
    std::memcpy(&version, data + 4, 4);

    uint64_t tensor_count, metadata_kv_count;
    size_t offset = 8;
    if (version >= 3) {
        std::memcpy(&tensor_count, data + offset, 8);
        offset += 8;
        std::memcpy(&metadata_kv_count, data + offset, 8);
        offset += 8;
    } else {
        uint32_t tc, mc;
        std::memcpy(&tc, data + offset, 4);
        offset += 4;
        std::memcpy(&mc, data + offset, 4);
        offset += 4;
        tensor_count = tc;
        metadata_kv_count = mc;
    }

    // Secondary shards are usually pure tensor carriers (e.g. the qwen4exp
    // n-gram table), but they may still declare their own GGUF alignment. Read
    // that key while walking the metadata instead of blindly reusing the
    // primary shard's value; everything else is skipped.
    uint64_t alignment = 32;
    auto it_align = metadata_int_.find("general.alignment");
    if (it_align != metadata_int_.end())
        alignment = static_cast<uint64_t>(it_align->second);

    for (uint64_t i = 0; i < metadata_kv_count; ++i) {
        std::string key;
        if (!gguf_read_string(data, size, offset, &key)) {
            forge_munmap(mapped, size);
            forge_close(fd);
            return false;
        }
        uint32_t vtype;
        if (offset + 4 > size) {
            forge_munmap(mapped, size);
            forge_close(fd);
            return false;
        }
        std::memcpy(&vtype, data + offset, 4);
        offset += 4;
        if (key == "general.alignment") {
            uint64_t v = 0;
            if (vtype == 4 || vtype == 5) {
                uint32_t u;
                std::memcpy(&u, data + offset, 4);
                v = u;
            } else if (vtype == 10 || vtype == 11) {
                std::memcpy(&v, data + offset, 8);
            } else {
                v = 0;
            }
            if (v > 0)
                alignment = v;
        }
        if (!gguf_skip_value(data, size, offset, vtype)) {
            forge_munmap(mapped, size);
            forge_close(fd);
            return false;
        }
    }

    struct RawTensor {
        std::string name;
        std::vector<int64_t> dims;
        uint32_t dtype;
        uint64_t offset;
    };
    std::vector<RawTensor> raw(tensor_count);
    for (uint64_t i = 0; i < tensor_count; ++i) {
        if (!gguf_read_string(data, size, offset, &raw[i].name)) {
            forge_munmap(mapped, size);
            forge_close(fd);
            return false;
        }
        uint32_t ndim;
        std::memcpy(&ndim, data + offset, 4);
        offset += 4;
        raw[i].dims.resize(ndim);
        for (uint32_t d = 0; d < ndim; ++d) {
            uint64_t dim;
            std::memcpy(&dim, data + offset, 8);
            offset += 8;
            raw[i].dims[d] = static_cast<int64_t>(dim);
        }
        std::memcpy(&raw[i].dtype, data + offset, 4);
        offset += 4;
        std::memcpy(&raw[i].offset, data + offset, 8);
        offset += 8;
    }

    uint64_t data_offset = offset;
    if (data_offset % alignment != 0)
        data_offset += alignment - (data_offset % alignment);

    const int shard_index = static_cast<int>(shards_.size());
    for (uint64_t i = 0; i < tensor_count; ++i) {
        GgufLoadedTensor lt;
        lt.name = raw[i].name;
        lt.orig_dtype = static_cast<GgmlDType>(raw[i].dtype);
        lt.dtype = ggml_dtype_to_dtype(static_cast<GgmlDType>(raw[i].dtype));
        lt.shape = raw[i].dims;
        std::reverse(lt.shape.begin(), lt.shape.end());
        lt.file_offset = static_cast<int64_t>(data_offset + raw[i].offset);
        lt.is_gguf_layout = true;
        lt.shard = shard_index;

        int64_t nelements = 1;
        for (auto d : lt.shape)
            nelements *= d;
        if (is_quantized_type(lt.dtype)) {
            lt.data_size = static_cast<int64_t>(compute_quantized_bytes(nelements, lt.dtype));
        } else {
            lt.data_size = nelements * dtype_size(lt.dtype);
        }

        name_index_[lt.name] = tensors_.size();
        tensors_.push_back(std::move(lt));
    }

    shards_.push_back(GgufShard{fd, mapped, size, path});
    LOG_INFO("GGUF split shard " + path + ": " + std::to_string(tensor_count) + " tensors");
    return true;
}

bool GgufModel::supports_format(const std::string& path) const {
    int fd = forge_open(path.c_str(), O_RDONLY);
    if (fd < 0)
        return false;

    uint32_t magic = 0;
    ssize_t n = forge_read(fd, &magic, 4);
    forge_close(fd);

    if (n != 4)
        return false;
    return magic == 0x46554747;
}

bool GgufModel::load(const std::string& path) {
    fd_ = forge_open(path.c_str(), O_RDONLY);
    if (fd_ < 0)
        return false;

    forge_stat_t sb;
    if (forge_fstat(fd_, &sb) < 0) {
        close();
        return false;
    }
    mapped_size_ = static_cast<size_t>(sb.st_size);

    mapped_data_ = forge_mmap(nullptr, mapped_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (mapped_data_ == FORGE_MAP_FAILED) {
        close();
        return false;
    }

    const uint8_t* data = static_cast<const uint8_t*>(mapped_data_);

    uint32_t magic;
    std::memcpy(&magic, data, 4);
    if (magic != 0x46554747) {
        close();
        return false;
    }

    uint32_t version;
    std::memcpy(&version, data + 4, 4);

    uint64_t tensor_count, metadata_kv_count;
    size_t offset = 8;

    if (version >= 3) {
        std::memcpy(&tensor_count, data + offset, 8);
        offset += 8;
        std::memcpy(&metadata_kv_count, data + offset, 8);
        offset += 8;
    } else {
        uint32_t tc, mc;
        std::memcpy(&tc, data + offset, 4);
        offset += 4;
        std::memcpy(&mc, data + offset, 4);
        offset += 4;
        tensor_count = tc;
        metadata_kv_count = mc;
    }

    LOG_INFO("GGUF version=" + std::to_string(version) +
             " tensor_count=" + std::to_string(tensor_count) +
             " metadata_kv_count=" + std::to_string(metadata_kv_count));

    auto read_string = [&](size_t& off) -> std::string {
        uint64_t len;
        std::memcpy(&len, data + off, 8);
        off += 8;
        LOG_DEBUG("read_string: len=" + std::to_string(len) + " off=" + std::to_string(off));
        if (len > mapped_size_ - off) {
            LOG_ERROR("read_string: invalid len=" + std::to_string(len) +
                      " remaining=" + std::to_string(mapped_size_ - off));
            return "";
        }
        std::string s(reinterpret_cast<const char*>(data + off), len);
        off += len;
        return s;
    };

    for (uint64_t i = 0; i < metadata_kv_count; ++i) {
        std::string key = read_string(offset);

        uint32_t vtype;
        std::memcpy(&vtype, data + offset, 4);
        offset += 4;

        LOG_DEBUG("metadata[" + std::to_string(i) + "] key=" + key +
                  " vtype=" + std::to_string(vtype) + " offset=" + std::to_string(offset));

        switch (vtype) {
        case 0: {
            uint8_t val;
            std::memcpy(&val, data + offset, 1);
            offset += 1;
            metadata_int_[key] = static_cast<int64_t>(val);
            break;
        }
        case 1: {
            int8_t val;
            std::memcpy(&val, data + offset, 1);
            offset += 1;
            metadata_int_[key] = static_cast<int64_t>(val);
            break;
        }
        case 2: {
            uint16_t val;
            std::memcpy(&val, data + offset, 2);
            offset += 2;
            metadata_int_[key] = static_cast<int64_t>(val);
            break;
        }
        case 3: {
            int16_t val;
            std::memcpy(&val, data + offset, 2);
            offset += 2;
            metadata_int_[key] = static_cast<int64_t>(val);
            break;
        }
        case 4: {
            uint32_t val;
            std::memcpy(&val, data + offset, 4);
            offset += 4;
            metadata_int_[key] = static_cast<int64_t>(val);
            break;
        }
        case 5: {
            int32_t val;
            std::memcpy(&val, data + offset, 4);
            offset += 4;
            metadata_int_[key] = static_cast<int64_t>(val);
            break;
        }
        case 6: {
            float val;
            std::memcpy(&val, data + offset, 4);
            offset += 4;
            metadata_float_[key] = static_cast<double>(val);
            break;
        }
        case 7: {
            bool val;
            std::memcpy(&val, data + offset, 1);
            offset += 1;
            metadata_int_[key] = val ? 1 : 0;
            break;
        }
        case 8: {
            std::string val = read_string(offset);
            metadata_str_[key] = val;
            break;
        }
        case 9: {
            uint32_t arr_type;
            std::memcpy(&arr_type, data + offset, 4);
            offset += 4;
            uint64_t arr_len;
            std::memcpy(&arr_len, data + offset, 8);
            offset += 8;

            // Store INT32 arrays for MRoPE sections etc.
            if (arr_type == 5) {  // INT32 array
                std::vector<int32_t> arr(arr_len);
                for (uint64_t j = 0; j < arr_len; ++j) {
                    std::memcpy(&arr[j], data + offset, 4);
                    offset += 4;
                }
                metadata_int_arrays_[key] = std::move(arr);
            } else if (arr_type == 7) {  // BOOL array -> store as INT32 array
                std::vector<int32_t> arr(arr_len);
                for (uint64_t j = 0; j < arr_len; ++j) {
                    bool val;
                    std::memcpy(&val, data + offset, 1);
                    offset += 1;
                    arr[j] = val ? 1 : 0;
                }
                metadata_int_arrays_[key] = std::move(arr);
            } else if (arr_type == 10 || arr_type == 11) {  // UINT64/INT64 array
                std::vector<int64_t> arr(arr_len);
                for (uint64_t j = 0; j < arr_len; ++j) {
                    std::memcpy(&arr[j], data + offset, 8);
                    offset += 8;
                }
                metadata_int64_arrays_[key] = std::move(arr);
            } else if (arr_type == 6 || arr_type == 12) {  // FLOAT32/FLOAT64 array
                std::vector<float> arr(arr_len);
                for (uint64_t j = 0; j < arr_len; ++j) {
                    if (arr_type == 6) {
                        float v;
                        std::memcpy(&v, data + offset, 4);
                        offset += 4;
                        arr[j] = v;
                    } else {
                        double v;
                        std::memcpy(&v, data + offset, 8);
                        offset += 8;
                        arr[j] = static_cast<float>(v);
                    }
                }
                metadata_float_arrays_[key] = std::move(arr);
            } else {
                for (uint64_t j = 0; j < arr_len; ++j) {
                    switch (arr_type) {
                    case 0:
                        offset += 1;
                        break;
                    case 1:
                        offset += 1;
                        break;
                    case 2:
                        offset += 2;
                        break;
                    case 3:
                        offset += 2;
                        break;
                    case 4:
                        offset += 4;
                        break;
                    case 5:
                        offset += 4;
                        break;
                    case 6:
                        offset += 4;
                        break;
                    case 7:
                        offset += 1;
                        break;
                    case 8:
                        read_string(offset);
                        break;
                    case 10:
                        offset += 8;
                        break;
                    case 11:
                        offset += 8;
                        break;
                    case 12:
                        offset += 8;
                        break;
                    default:
                        offset += 4;
                        break;
                    }
                }
            }
            break;
        }
        case 10: {
            uint64_t val;
            std::memcpy(&val, data + offset, 8);
            offset += 8;
            metadata_int_[key] = static_cast<int64_t>(val);
            break;
        }
        case 11: {
            int64_t val;
            std::memcpy(&val, data + offset, 8);
            offset += 8;
            metadata_int_[key] = val;
            break;
        }
        case 12: {
            double val;
            std::memcpy(&val, data + offset, 8);
            offset += 8;
            metadata_float_[key] = val;
            break;
        }
        default: {
            LOG_WARN("Unknown GGUF metadata type: " + std::to_string(vtype) + " for key: " + key);
            offset += 8;
            break;
        }
        }
    }

    std::vector<GgufTensorInfo> tensor_infos(tensor_count);
    for (uint64_t i = 0; i < tensor_count; ++i) {
        tensor_infos[i].name = read_string(offset);

        uint32_t ndim;
        std::memcpy(&ndim, data + offset, 4);
        offset += 4;

        tensor_infos[i].dims.resize(ndim);
        for (uint32_t d = 0; d < ndim; ++d) {
            uint64_t dim;
            std::memcpy(&dim, data + offset, 8);
            offset += 8;
            tensor_infos[i].dims[d] = static_cast<int64_t>(dim);
        }

        uint32_t dtype_val;
        std::memcpy(&dtype_val, data + offset, 4);
        offset += 4;
        tensor_infos[i].dtype = static_cast<GgmlDType>(dtype_val);

        std::memcpy(&tensor_infos[i].offset, data + offset, 8);
        offset += 8;
    }

    uint64_t alignment = 32;
    auto it_align = metadata_int_.find("general.alignment");
    if (it_align != metadata_int_.end()) {
        alignment = static_cast<uint64_t>(it_align->second);
    }

    uint64_t data_offset = offset;
    if (data_offset % alignment != 0) {
        data_offset += alignment - (data_offset % alignment);
    }

    tensors_.resize(tensor_count);
    for (uint64_t i = 0; i < tensor_count; ++i) {
        GgufLoadedTensor& lt = tensors_[i];
        lt.name = tensor_infos[i].name;
        lt.orig_dtype = tensor_infos[i].dtype;
        lt.dtype = ggml_dtype_to_dtype(tensor_infos[i].dtype);
        lt.shape = tensor_infos[i].dims;
        std::reverse(lt.shape.begin(), lt.shape.end());
        if (lt.shape.size() == 2 && (lt.shape[0] > 1 || lt.shape[1] > 1)) {
            // tensor dimension reversal applied above
        }
        lt.file_offset = static_cast<int64_t>(data_offset + tensor_infos[i].offset);
        lt.is_gguf_layout = true;
        lt.shard = 0;

        int64_t nelements = 1;
        for (auto d : lt.shape)
            nelements *= d;
        if (is_quantized_type(lt.dtype)) {
            lt.data_size = static_cast<int64_t>(compute_quantized_bytes(nelements, lt.dtype));
        } else {
            lt.data_size = nelements * dtype_size(lt.dtype);
        }

        name_index_[lt.name] = static_cast<size_t>(i);
    }

    // Seed the shard table with the primary file, then pull in the remaining
    // split files (split.count > 1). A missing shard is logged and skipped so a
    // partially-present split (e.g. only shard 1 downloaded) still inspects.
    shards_.push_back(GgufShard{fd_, mapped_data_, mapped_size_, path});
    const int64_t split_count = get_metadata_int("split.count", 1);
    const int64_t split_no = get_metadata_int("split.no", 0);
    if (split_count > 1) {
        LOG_INFO("GGUF split: " + std::to_string(split_count) + " shards, primary shard " +
                 std::to_string(split_no));
        for (int64_t i = 0; i < split_count; ++i) {
            if (i == split_no)
                continue;
            // split.no is 0-based; split filenames are 1-based (...-00002-of-00003).
            const std::string shard_path = gguf_shard_path(path, static_cast<int>(i) + 1);
            if (shard_path == path)
                continue;
            if (!load_split_shard(shard_path)) {
                LOG_WARN("GGUF split: shard " + std::to_string(i) +
                         " unavailable; model is "
                         "incomplete (expected " +
                         std::to_string(get_metadata_int("split.tensors.count", 0)) +
                         " tensors total)");
            }
        }
    }

    LOG_INFO("GgufModel loaded: " + std::to_string(tensors_.size()) + " tensors from " + path);

    // Log total tensor data size
    size_t total_tensor_bytes = 0;
    for (const auto& t : tensors_)
        total_tensor_bytes += t.data_size;
    LOG_INFO("GgufModel total tensor data: " + std::to_string(total_tensor_bytes / (1024 * 1024)) +
             " MB, file size: " + std::to_string(mapped_size_ / (1024 * 1024)) + " MB");

    // Prism/PTQ1_0: publish the explicit Hadamard sign vectors. Dequantization
    // needs them to undo the rotation folded into the stored ternary weights.
    {
        auto sv = metadata_int_arrays_.find("prism.hadamard.sign_values");
        auto sw = metadata_int_arrays_.find("prism.hadamard.sign_widths");
        if (sv != metadata_int_arrays_.end() && sw != metadata_int_arrays_.end() &&
            !sv->second.empty() && !sw->second.empty()) {
            ops::set_ptq1_0_hadamard(sv->second.data(), static_cast<int>(sv->second.size()),
                                     sw->second.data(), static_cast<int>(sw->second.size()));
            LOG_INFO("PTQ1_0 Hadamard signs registered: " + std::to_string(sv->second.size()) +
                     " values / " + std::to_string(sw->second.size()) + " widths");
        }
    }

    return true;
}

void GgufModel::close() {
    if (!shards_.empty()) {
        for (auto& sh : shards_) {
            if (sh.data && sh.data != FORGE_MAP_FAILED)
                forge_munmap(sh.data, sh.size);
            if (sh.fd >= 0)
                forge_close(sh.fd);
        }
        shards_.clear();
    } else {
        if (mapped_data_ && mapped_data_ != FORGE_MAP_FAILED) {
            forge_munmap(mapped_data_, mapped_size_);
        }
        if (fd_ >= 0) {
            forge_close(fd_);
        }
    }
    mapped_data_ = nullptr;
    fd_ = -1;
    mapped_size_ = 0;
    tensors_.clear();
    name_index_.clear();
    metadata_str_.clear();
    metadata_int_.clear();
    metadata_float_.clear();
    metadata_int_arrays_.clear();
    metadata_float_arrays_.clear();
    metadata_int64_arrays_.clear();
}

bool GgufModel::has_tensor(const std::string& name) const {
    return name_index_.find(name) != name_index_.end();
}

void GgufModel::release_host_pages(const void* ptr, size_t len, int shard) const {
    const GgufShard* sh =
        (shard >= 0 && shard < static_cast<int>(shards_.size())) ? &shards_[shard] : nullptr;
    if (!sh || !sh->data || !ptr || len == 0)
        return;
    // Escape hatch for debugging / for filesystems where dropping the mapping
    // makes later faults very slow.
    if (std::getenv("FORGE_KEEP_HOST_PAGES") != nullptr)
        return;

    const uintptr_t base = reinterpret_cast<uintptr_t>(sh->data);
    const uintptr_t map_end = base + sh->size;
    constexpr uintptr_t kPage = 4096;
    uintptr_t begin = reinterpret_cast<uintptr_t>(ptr) & ~(kPage - 1);
    uintptr_t end = (reinterpret_cast<uintptr_t>(ptr) + len + kPage - 1) & ~(kPage - 1);
    if (begin < base)
        begin = base;
    if (end > map_end)
        end = map_end;
    if (end <= begin)
        return;

    static std::atomic<uint64_t> dropped{0};
    const uint64_t before = dropped.fetch_add(end - begin, std::memory_order_relaxed);
    forge_release_pages(reinterpret_cast<void*>(begin), end - begin, sh->fd,
                        static_cast<long long>(begin - base));
    if ((before >> 30) != ((before + (end - begin)) >> 30)) {
        LOG_INFO("released host pages of GPU-resident weights: " +
                 std::to_string((before + (end - begin)) >> 20) + " MB");
    }
}

TensorPtr GgufModel::get_tensor(const std::string& name, DeviceType device) const {
    auto it = name_index_.find(name);
    if (it == name_index_.end())
        return nullptr;

    const GgufLoadedTensor& lt = tensors_[it->second];
    const GgufShard& shard = shards_[static_cast<size_t>(lt.shard < 0 ? 0 : lt.shard)];

    const uint8_t* base = static_cast<const uint8_t*>(shard.data);
    const void* src = base + lt.file_offset;

    // Bounds check
    if (lt.file_offset < 0 || static_cast<size_t>(lt.file_offset) >= shard.size) {
        LOG_ERROR("get_tensor: " + name + " invalid file_offset=" + std::to_string(lt.file_offset));
        return nullptr;
    }
    if (static_cast<size_t>(lt.file_offset) + lt.data_size > shard.size) {
        LOG_ERROR("get_tensor: " + name + " data extends beyond file: offset=" +
                  std::to_string(lt.file_offset) + " + size=" + std::to_string(lt.data_size) +
                  " > file_size=" + std::to_string(shard.size));
        return nullptr;
    }

    // BF16 -> FP32 at load time, but only where FP32 is actually required.
    //
    // On CUDA we now keep the tensor in its native BF16 form. Expanding doubled
    // the footprint of every BF16 weight (a 236M-param DSpark drafter went from
    // 472 MB to 944 MB), and on a 6 GB card that extra ~335 MB is what pushes the
    // drafter's weights past the point where they stay resident. Measured on
    // MiniCPM5-2B + DSpark (200 tokens, same prompt, only this flag differing):
    //   target KV 2 GB (default): 5.2 -> 8.6 tok/s   (residency relief)
    //   target KV 336 MB         : 18.4 -> 20.0 tok/s (Tensor Core, memory already fine)
    // Acceptance rate was unchanged, so this is a pure performance change.
    // Native BF16 also reaches cuda_matmul_transB's Tensor Core path instead of
    // launch_cublas_sgemm (FP32 SIMT).
    //
    // The CPU path still expands: CPU kernels and the CPU-side drafter heads
    // (DSPark markov / confidence) read these tensors as float.
    //
    // FORGE_BF16_EXPAND=1 restores the old expand-on-CUDA behaviour. Escape hatch
    // only, since this branch is shared by every BF16 GGUF, not just DSpark
    // drafters: set it if a BF16 model ever regresses.
    // Phase 1: keep 2-byte weights native on CPU instead of expanding to FP32.
    //
    // Scoped deliberately. Only the tensors that feed ops::matmul_transB may stay
    // 2-byte, because those are the only ones with a widening GEMV. Everything
    // else is read through a float* by a consumer that has no 2-byte path, and
    // those reads are silent -- a native FP16 tensor reinterpreted as float just
    // yields plausible garbage, which is exactly what an unrestricted
    // FORGE_CPU_KEEP_2BYTE=1 produced (the model answered "NumbeNumbe...").
    //
    // Kept 2-byte (the ones that matter): 2D matmul weights, i.e. attn_q/k/v,
    // attn_output, ffn_gate/up/down, the expert weights, shortconv_*_proj, and
    // output.weight. These are the bulk of the model and are read in full on
    // every generated token, so this is where halving the bytes buys anything.
    //
    // Expanded (kept FP32): anything 1D, anything with "_norm" in the name, the
    // LFM2 shortconv kernel (read directly as float by conv1d_cpu), and
    // token_embd. The last one is worth being explicit about: the token
    // embedding is ONE row per token, not the whole table, so holding it in FP32
    // costs ~1 GB of RAM but essentially zero per-token traffic, while the
    // matmul weights are the part that is re-read every token.
    // Phase 1: keep 2-byte weights native on CPU instead of expanding to FP32.
    //
    // Scoped deliberately. Only tensors that feed ops::matmul_transB may stay
    // 2-byte, because those are the only ones with a widening GEMV. Every other
    // consumer reads through a float* with no 2-byte path, and that read is
    // silent: a native FP16 tensor reinterpreted as float just yields plausible
    // garbage. An unrestricted FORGE_CPU_KEEP_2BYTE=1 produced exactly that --
    // the model answered "NumbeNumbe..." because blk.0.attn_norm.weight
    // (shape [2048]) and blk.0.shortconv.conv.weight (read directly as float by
    // conv1d_cpu) had been left 2-byte.
    //
    // Kept 2-byte: 2D matmul weights -- attn_q/k/v, attn_output, ffn_gate/up/down,
    // expert weights, shortconv_{in,out}_proj, output.weight. These are the bulk
    // of the model AND are re-read in full on every generated token, so this is
    // where halving the bytes actually buys anything.
    //
    // Expanded to FP32: anything not 2D, anything with "_norm" in the name, the
    // LFM2 shortconv conv kernel, and token_embd. The token embedding is worth
    // spelling out: it is ONE row per token, not the whole table, so holding it
    // in FP32 costs ~1 GB of resident RAM but essentially zero per-token
    // traffic, unlike the matmul weights.
    // Default ON. FORGE_CPU_KEEP_2BYTE=0 restores the old expand-everything
    // behaviour, which is the escape hatch for any model whose 2D weights turn
    // out to be read as float somewhere this rule did not anticipate.
    //
    // The scope above is what makes the default safe: only 2D matmul weights stay
    // 2-byte, and that is the only shape with a widening GEMV behind it. Anything
    // outside it is still expanded, so the float* consumers (norms, the LFM2
    // shortconv kernel, the token embedding, 1D biases) are unaffected.
    const char* flag = std::getenv("FORGE_CPU_KEEP_2BYTE");
    const bool cpu_keep_2byte = (flag == nullptr) || (flag[0] != '0');
    bool keep_2byte = false;
    if (device == DeviceType::CPU && cpu_keep_2byte && lt.shape.size() == 2 &&
        lt.name.find("_norm") == std::string::npos &&
        lt.name.find("token_embd") == std::string::npos &&
        lt.name.find("shortconv.conv") == std::string::npos) {
        keep_2byte = true;
    }

    if (lt.dtype == DataType::BF16 &&
        ((device == DeviceType::CPU && !keep_2byte) ||
         (std::getenv("FORGE_BF16_EXPAND") && std::getenv("FORGE_BF16_EXPAND")[0] == '1'))) {
        int64_t numel = 1;
        for (auto d : lt.shape)
            numel *= d;
        auto tensor = std::make_shared<Tensor>(DataType::FP32, lt.shape, DeviceType::CPU);
        const uint16_t* bf16_data = static_cast<const uint16_t*>(src);
        float* fp32_data = static_cast<float*>(tensor->data());
        for (int64_t i = 0; i < numel; ++i) {
            // BF16 -> FP32: shift the 16-bit value to the upper 16 bits of a 32-bit float
            uint32_t bits = static_cast<uint32_t>(bf16_data[i]) << 16;
            std::memcpy(fp32_data + i, &bits, sizeof(float));
        }
        return tensor;
    }

    // FP16 follows the same CPU-only expansion policy as BF16 above: CPU
    // kernels and the embedding row lookups read weights as float, and a
    // zero-copy native-FP16 tensor would be silently misread there. CUDA keeps
    // the native form (embedding/matmul have FP16-aware kernels).
    if (lt.dtype == DataType::FP16 && device == DeviceType::CPU && !keep_2byte) {
        int64_t numel = 1;
        for (auto d : lt.shape)
            numel *= d;
        auto tensor = std::make_shared<Tensor>(DataType::FP32, lt.shape, DeviceType::CPU);
        const uint16_t* f16_data = static_cast<const uint16_t*>(src);
        float* fp32_data = static_cast<float*>(tensor->data());
        for (int64_t i = 0; i < numel; ++i) {
            fp32_data[i] =
                fp16_detail::float_from_bits(fp16_detail::half_to_float_bits(f16_data[i]));
        }
        return tensor;
    }

    if (device == DeviceType::CPU) {
        // Zero-copy: directly reference mmap'd memory without copying
        // The GgufModel (and its mmap) must stay alive as long as this tensor exists
        auto tensor = std::make_shared<Tensor>(Tensor::from_buffer(
            const_cast<void*>(src), lt.dtype, lt.shape, DeviceType::CPU, false));
        return tensor;
    } else {
        // CUDA: allocate GPU memory and copy directly from mmap region
        // This avoids the intermediate CPU allocation + memcpy
#ifdef USE_CUDA
        auto tensor = std::make_shared<Tensor>(lt.dtype, lt.shape, DeviceType::CUDA);
        if (tensor->data() && lt.data_size > 0) {
            size_t copy_size = std::min(static_cast<size_t>(lt.data_size), tensor->nbytes());
            cudaMemcpy(tensor->data(), src, copy_size, cudaMemcpyHostToDevice);
            // The mmap copy of this tensor is dead weight now (it lives in VRAM
            // and is never read on the host again). Release it; on a 16 GB host
            // that is the difference between keeping the CPU-resident layers
            // hot and thrashing the page cache.
            release_host_pages(src, copy_size, lt.shard);
        }
        return tensor;
#else
        // Fallback: allocate CPU tensor and copy (CUDA not available)
        auto tensor = std::make_shared<Tensor>(lt.dtype, lt.shape, DeviceType::CPU);
        if (tensor->data() && lt.data_size > 0) {
            size_t copy_size = std::min(static_cast<size_t>(lt.data_size), tensor->nbytes());
            std::memcpy(tensor->data(), src, copy_size);
        }
        return tensor;
#endif
    }
}

std::string GgufModel::get_metadata_str(const std::string& key,
                                        const std::string& default_val) const {
    auto it = metadata_str_.find(key);
    return it != metadata_str_.end() ? it->second : default_val;
}

int64_t GgufModel::get_metadata_int(const std::string& key, int64_t default_val) const {
    auto it = metadata_int_.find(key);
    return it != metadata_int_.end() ? it->second : default_val;
}

double GgufModel::get_metadata_float(const std::string& key, double default_val) const {
    auto it = metadata_float_.find(key);
    return it != metadata_float_.end() ? it->second : default_val;
}

std::vector<int32_t> GgufModel::get_metadata_int_array(
    const std::string& key, const std::vector<int32_t>& default_val) const {
    auto it = metadata_int_arrays_.find(key);
    return it != metadata_int_arrays_.end() ? it->second : default_val;
}

std::vector<float> GgufModel::get_metadata_float_array(
    const std::string& key, const std::vector<float>& default_val) const {
    auto it = metadata_float_arrays_.find(key);
    return it != metadata_float_arrays_.end() ? it->second : default_val;
}

std::vector<int64_t> GgufModel::get_metadata_int64_array(
    const std::string& key, const std::vector<int64_t>& default_val) const {
    auto it = metadata_int64_arrays_.find(key);
    return it != metadata_int64_arrays_.end() ? it->second : default_val;
}

std::vector<std::string> GgufModel::tensor_names() const {
    std::vector<std::string> names;
    names.reserve(tensors_.size());
    for (const auto& t : tensors_) {
        names.push_back(t.name);
    }
    return names;
}

std::vector<int64_t> GgufModel::get_tensor_shape(const std::string& name) const {
    auto it = name_index_.find(name);
    if (it == name_index_.end())
        return {};
    return tensors_[it->second].shape;
}

bool GgufModel::mlock_mmap() {
    if (shards_.empty()) {
        if (!mapped_data_ || mapped_size_ == 0)
            return false;
        int rc = forge_mlock(mapped_data_, mapped_size_);
        if (rc != 0) {
            LOG_WARN("mlock failed for mmap region (" + std::to_string(mapped_size_) +
                     " bytes): may need higher ulimit -l or root");
            return false;
        }
        LOG_INFO("mlock succeeded: " + std::to_string(mapped_size_) + " bytes pinned");
        return true;
    }
    bool ok = true;
    size_t pinned = 0;
    for (const auto& sh : shards_) {
        if (!sh.data || sh.size == 0)
            continue;
        if (forge_mlock(sh.data, sh.size) != 0) {
            LOG_WARN("mlock failed for '" + sh.path + "' (" + std::to_string(sh.size) +
                     " bytes): may need higher ulimit -l or root");
            ok = false;
        } else {
            pinned += sh.size;
        }
    }
    if (ok)
        LOG_INFO("mlock succeeded: " + std::to_string(pinned) + " bytes pinned across " +
                 std::to_string(shards_.size()) + " shard(s)");
    return ok;
}

void GgufModel::prefetch_pages(int nthreads) {
    if (shards_.empty()) {
        if (!mapped_data_ || mapped_size_ == 0 || fd_ < 0)
            return;
        shards_.push_back(GgufShard{fd_, mapped_data_, mapped_size_, std::string()});
        // Note: shards_ now aliases the primary mapping; close() will unmap it.
    }

    auto t0 = std::chrono::steady_clock::now();

    // Warm the mmap *fault* path by touching every page through the mapping
    // itself. On WSL2 DrvFs/9p a read()-loop (or MADV_WILLNEED) does NOT
    // populate the page cache that mmap faults consult, so a naive read-based
    // prefetch leaves the first forward pass cold; the fault path, however,
    // self-warms: one cold sequential touch (page-faults at storage speed)
    // makes subsequent faults RAM-speed.
    if (nthreads <= 0)
        nthreads = std::min(8, static_cast<int>(std::thread::hardware_concurrency()));
    if (nthreads < 1)
        nthreads = 1;

    constexpr uint64_t PAGE = 4096;
    uint64_t total_bytes = 0;

    // A shard that only carries the PLE hashed n-gram table (qwen4exp) is
    // randomly indexed and can be tens of GB. Prefetching it would evict the
    // actual model weights from page cache, so leave it cold on storage.
    auto is_cold_shard = [&](size_t idx) {
        bool any = false;
        for (const auto& lt : tensors_) {
            if (static_cast<size_t>(lt.shard) != idx)
                continue;
            any = true;
            if (lt.name.rfind("per_layer_token_embd", 0) != 0)
                return false;
        }
        return any;
    };

    for (size_t si = 0; si < shards_.size(); ++si) {
        const auto& sh = shards_[si];
        if (!sh.data || sh.size == 0)
            continue;
        if (is_cold_shard(si)) {
            LOG_INFO("GGUF prefetch: skipping cold PLE n-gram shard (" +
                     std::to_string(sh.size / (1024ULL * 1024ULL * 1024ULL)) + " GB): " + sh.path);
            continue;
        }
        total_bytes += sh.size;

        std::atomic<uint64_t> checksum{0};
        std::vector<std::thread> workers;
        workers.reserve(static_cast<size_t>(nthreads));
        for (int t = 0; t < nthreads; ++t) {
            workers.emplace_back([&sh, t, nthreads, &checksum]() {
                const uint64_t total = static_cast<uint64_t>(sh.size);
                const uint64_t begin =
                    (total * static_cast<uint64_t>(t)) / static_cast<uint64_t>(nthreads);
                const uint64_t end =
                    (total * static_cast<uint64_t>(t + 1)) / static_cast<uint64_t>(nthreads);
                const volatile uint8_t* vp = static_cast<const volatile uint8_t*>(sh.data);
                uint64_t s = 0;
                for (uint64_t off = begin; off < end; off += PAGE)
                    s += vp[off];
                checksum.fetch_add(s, std::memory_order_relaxed);
            });
        }
        for (auto& w : workers)
            w.join();
        (void)checksum.load();
    }

    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    LOG_INFO("prefetch: " + std::to_string(total_bytes / (1024 * 1024)) + " MB across " +
             std::to_string(nthreads) + " threads in " + std::to_string((int)secs) + "s");
}

}  // namespace forge
