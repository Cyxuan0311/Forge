#include "forge/inference/tensor_device_utils.h"

#include <cstring>
#include <memory>

#include "forge/fp16_compat.h"
#include "forge/quant_traits.h"

namespace forge {

TensorPtr to_fp32_cpu(const TensorPtr& t) {
    if (!t)
        return nullptr;
    if (t->device() != DeviceType::CPU) {
        auto cpu = std::make_shared<Tensor>(t->dtype(), t->shape(), DeviceType::CPU);
        cpu->copy_from(*t);
        return to_fp32_cpu(cpu);
    }
    if (t->dtype() == DataType::FP32)
        return t;

    const int64_t numel = t->numel();
    auto out = std::make_shared<Tensor>(DataType::FP32, t->shape(), DeviceType::CPU);
    float* dst = static_cast<float*>(out->data());
    if (t->dtype() == DataType::BF16 || t->dtype() == DataType::FP16) {
        const uint16_t* src = static_cast<const uint16_t*>(t->data());
        if (t->dtype() == DataType::BF16) {
            for (int64_t i = 0; i < numel; ++i) {
                uint32_t bits = static_cast<uint32_t>(src[i]) << 16;
                std::memcpy(dst + i, &bits, sizeof(float));
            }
        } else {
            for (int64_t i = 0; i < numel; ++i)
                dst[i] = fp16_detail::float_from_bits(fp16_detail::half_to_float_bits(src[i]));
        }
        return out;
    }
    auto dequant_fn = get_dequant_row_fn(t->dtype());
    if (!dequant_fn)
        return nullptr;
    const int64_t rows = t->ndim() >= 2 ? t->shape()[0] : 1;
    const int64_t row_len = rows > 0 ? numel / rows : numel;
    const uint8_t* q = static_cast<const uint8_t*>(t->data());
    for (int64_t r = 0; r < rows; ++r)
        dequant_fn(q, dst + r * row_len, static_cast<int>(row_len), static_cast<int>(r));
    return out;
}

}  // namespace forge
