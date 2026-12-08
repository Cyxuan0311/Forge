#include "forge/kernel_selector.h"

namespace forge {

// CPU-only builds have no CUDA kernels to select. Host-side MoE gate helpers
// still call select_kernel() to decide whether a fused GPU path is available;
// returning UNSUPPORTED keeps those callers on their scalar fallback.
KernelVariant select_kernel(const KernelProblem&) {
    return KernelVariant::UNSUPPORTED;
}

}  // namespace forge
