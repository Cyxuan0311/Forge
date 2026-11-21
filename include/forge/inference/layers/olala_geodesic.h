#pragma once

// Olala geodesic-residual update (CPU, per token):
//   g_perp = g - (x.g / ||x||^2) * x
//   theta  = clamp(((clamp(||g_perp||/||x||, max=pi/4) * scale + bias) / (il+1)), max=pi/4)
//   out    = x*cos(theta) + (g_perp/||g_perp||) * ||x|| * sin(theta)
// Reductions over the embedding axis. Called twice per block (after mixer, after MoE).

#include "forge/tensor.h"

namespace forge {

// In-place-ish: returns a new FP32 tensor [rows, dim]. scale/bias are scalar tensors.
TensorPtr olala_geodesic(const TensorPtr& x, const TensorPtr& g,
                         const TensorPtr& scale, const TensorPtr& bias, int il);

}  // namespace forge
