#pragma once

#include <vector>

namespace forge {
namespace tts {

// torch.nn.utils.weight_norm folded into a plain FP32 weight, evaluated once
// at load time. `g` has one scale per output channel and `v` is [out, rest].
std::vector<float> fold_weight_norm(const std::vector<float>& g,
                                    const std::vector<float>& v);
void fold_weight_norm(const std::vector<float>& g, const std::vector<float>& v,
                      std::vector<float>& out);

// Variant for a single-output Conv1d where weight_norm was parametrized over
// INPUT channels: v is [C, K] and each input channel has its own norm. `g` may
// contain one scale or one scale per channel.
std::vector<float> fold_weight_norm_per_input(const std::vector<float>& g,
                                              const std::vector<float>& v, int K);

}  // namespace tts
}  // namespace forge
