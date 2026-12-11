#pragma once

#include <string>

#include "forge/cli_common_args.h"

namespace forge {

// Pre-load parameter fitter. Mirrors llama.cpp's --fit intent: only parameters
// still at their defaults are adjusted (n_gpu_layers == -1, ctx_size == 0).
// Returns false only on a hard error that should abort startup; when VRAM
// cannot be queried the function warns and leaves the arguments unchanged.
bool apply_fit_args(CommonArgs& args, std::string* err);

}  // namespace forge
