#pragma once

// Olala Mamba3-MIMO mixer (CPU). Consumes a normed residual, runs the
// Mamba3-MIMO recurrent mixer (input projections -> discretisation -> rotary ->
// rank-R state sweep) and returns the wo-projected output (no residual).
//
// State is held by OlalaMamba3Memory (per seq/layer). The math is a direct
// port of the validated NumPy reference (docs/reference/olala_mamba3_numpy.py).

#include "forge/inference/layer_execution_context.h"
#include "forge/inference/layers/olala_mamba3_memory.h"
#include "forge/model.h"

namespace forge {

class OlalaMamba3 {
public:
    explicit OlalaMamba3(OlalaMamba3Memory& memory) : memory_(memory) {}

    TensorPtr apply(const TensorPtr& normed, const LayerExecutionContext& lctx);

private:
#ifdef USE_CUDA
    TensorPtr apply_cuda(const TensorPtr& normed, const LayerExecutionContext& lctx);
#endif
    OlalaMamba3Memory& memory_;
};

}  // namespace forge
