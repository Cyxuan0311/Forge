#pragma once

// CPU fused MoE dispatch helpers.
//
// Extracted from Qwen4ExpEngine: these functions only select among the existing
// quantized matmul operators based on dtype and A/B environment switches. They
// keep no state and are shared by MoE layer executors.

#include "forge/tensor.h"
#include "forge/types.h"

namespace forge {
namespace moe_cpu_dispatch {

// 3-D expert tensor [n_expert, rows, cols] -> 2-D [rows, cols] view of expert e.
// Built with from_buffer so the downstream matmul sees a plain contiguous view
// (Tensor::slice metadata pushes some kernels onto a slow path).
TensorPtr expert_view_2d(const TensorPtr& w3d, int e);

// CPU M=1 gate+up fusion. Returns nullptr when the dtype has no fused API or
// when the per-dtype A/B opt-out is set; callers fall back to separate GEMVs.
TensorPtr fused_expert_gate_up(const TensorPtr& token, const TensorPtr& gate_w,
                               const TensorPtr& up_w);

// CPU M=1 expert down GEMV with the routed weight folded into the dot kernel.
// Returns false when no direct-add API exists or the per-dtype A/B opt-out is set.
bool add_scaled_expert_down(DataType dt, const float* x, const uint8_t* w, float* out, int K, int N,
                            float scale);

// Batched gate/up dispatcher. Returns false when no batched API exists or the
// per-dtype A/B opt-out is set; callers fall back to per-expert fusion.
bool batch_fused_gate_up(DataType dt, const float* x, int K, const uint8_t* const* gate_ws,
                         const uint8_t* const* up_ws, float* out, int E, int N);

// Batched down dispatcher. Writes partial[E,N]; the caller reduces in original
// expert order to preserve the fallback's floating-point accumulation order.
bool batch_add_scaled_expert_down(DataType dt, const float* const* xs, const uint8_t* const* ws,
                                  const float* scales, float* partial, int E, int K, int N);

}  // namespace moe_cpu_dispatch
}  // namespace forge
