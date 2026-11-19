#pragma once

#include "forge/types.h"

// SenseNova-Loop mHC (two-stream manifold-constrained hyper-connections) router.
//
// Mirrors llama.cpp's fused ggml_compute_forward_mhc_route / _merge operators
// (ggml/src/ggml-cpu/ops.cpp, "sense nova loop residual stream routers"). The
// two residual streams a and b are [seq, d] FP32 (d == 4096 in the model); the
// router produces a routed-branch input plus six per-token mixing scalars, and
// the merge folds the sublayer output x back into both streams.
//
// All pointers are raw FP32 buffers on the device selected by `dev`. Layouts:
//   route: a,b [seq,d]; w [2*d,8]; bias [8]; packed [seq,d+6]
//   merge: a,b,x [seq,d]; packed [seq,d+6]; merged [seq,2*d]
// The caller slices merged's first d columns into the new a and its last d
// columns into the new b.

namespace forge {
namespace ops {

// packed[t, 0..d-1] = pre0*a + pre1*b  (routed branch input)
// packed[t, d+0]    = post0 (gate for stream a's sublayer output)
// packed[t, d+1]    = post1 (gate for stream b's sublayer output)
// packed[t, d+2..5] = exp(2x2 Sinkhorn-normalised mixing matrix), row-major
void mhc_route(const float* a, const float* b, const float* w, const float* bias, float* packed,
               int seq, int d, DeviceType dev);

// merged[t, 0..d-1]   = m00*a + m01*b + post0*x   (new stream a)
// merged[t, d..2d-1]  = m10*a + m11*b + post1*x   (new stream b)
void mhc_merge(const float* a, const float* b, const float* x, const float* packed, float* merged,
               int seq, int d, DeviceType dev);

}  // namespace ops
}  // namespace forge
