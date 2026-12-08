#pragma once

#include "tensor.h"

namespace forge {
namespace ops {

// Channels-first 1D convolution over FP32 CPU tensors.
//   x: [C_in, T_in]
//   w: [C_out, C_in/groups, K]
//   b: [C_out] or nullptr
// Returns [C_out, T_out] with
//   T_out = (T_in + 2*pad - dilation*(K-1) - 1) / stride + 1.
TensorPtr conv1d(const TensorPtr& x, const TensorPtr& w, const TensorPtr& b, int stride, int pad,
                 int dilation, int groups);

// ConvTranspose1d over FP32 CPU tensors.
//   x: [C_in, T_in]
//   w: [C_in, C_out/groups, K]  (PyTorch ConvTranspose1d layout)
//   b: [C_out] or nullptr
// Returns [C_out, T_out] with
//   T_out = (T_in-1)*stride - 2*pad + dilation*(K-1) + output_pad + 1.
TensorPtr conv1d_transpose(const TensorPtr& x, const TensorPtr& w, const TensorPtr& b, int stride,
                           int pad, int output_pad, int dilation, int groups);

}  // namespace ops
}  // namespace forge
