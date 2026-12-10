#pragma once

#include <cmath>

#include "tensor.h"

namespace forge {
namespace ops {

// Scalar activation helpers for hand-written CPU loops. They intentionally use
// the same std::exp formulas as the reference math paths.
inline float sigmoid_scalar(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float silu_scalar(float x) {
    return x / (1.0f + std::exp(-x));
}

TensorPtr silu(const TensorPtr& x);
TensorPtr gelu(const TensorPtr& x);
TensorPtr gelu_tanh(const TensorPtr& x);
TensorPtr sigmoid(const TensorPtr& x);

}  // namespace ops
}  // namespace forge
