#pragma once

#include <memory>
#include <utility>
#include <vector>

#include "forge/tensor.h"

namespace forge {
namespace tts {

// Non-owning FP32 TensorPtr view over a caller-owned buffer, for routing TTS
// raw-pointer math through forge::ops without an extra copy on input.
inline TensorPtr as_f32(float* p, std::vector<int64_t> shape) {
    return std::make_shared<Tensor>(
        Tensor::from_buffer(p, DataType::FP32, std::move(shape), DeviceType::CPU, false));
}

inline TensorPtr as_f32(const float* p, std::vector<int64_t> shape) {
    return as_f32(const_cast<float*>(p), std::move(shape));
}

}  // namespace tts
}  // namespace forge
