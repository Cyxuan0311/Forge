#pragma once

// CUDA peer of the CPU mHC router (see ../cpu/mhc.h and include/forge/operator_mhc.h).
// One block per token; the launchers take the usual trailing stream so CUDA
// Graph capture routing stays intact.

#ifdef USE_CUDA
#    include <cuda_runtime.h>
#else
struct CUstream_st;
typedef CUstream_st* cudaStream_t;
#endif

namespace forge {
namespace cuda {

// a,b [seq,d]; w [2*d,8]; bias [8]; packed [seq,d+6].
void mhc_route_launch(const float* a, const float* b, const float* w, const float* bias,
                      float* packed, int seq, int d, cudaStream_t stream = 0);

// a,b,x [seq,d]; packed [seq,d+6]; merged [seq,2*d].
void mhc_merge_launch(const float* a, const float* b, const float* x, const float* packed,
                      float* merged, int seq, int d, cudaStream_t stream = 0);

}  // namespace cuda
}  // namespace forge
