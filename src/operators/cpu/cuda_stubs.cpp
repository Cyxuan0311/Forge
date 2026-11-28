#include "../cuda/cuda_gdn.h"

namespace forge {
namespace cuda {

// Host-side callers (bailingmoe3 graph build) pre-warm this scratch pool to
// keep cudaMalloc out of CUDA Graph capture. With no CUDA runtime there is
// nothing to pre-warm; the no-op keeps those callers linkable.
void mla_prewarm_scratch(int64_t) {}

}  // namespace cuda
}  // namespace forge
