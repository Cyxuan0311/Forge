#pragma once

// ============================================================================
// CAM++ speaker embedding extractor for IndexTTS 2.5.
//
// Mirrors indextts/s2mel/modules/campplus/DTDNN.py (CAMPPlus, feat_dim=80,
// embedding_size=192). Weights are loaded from the GGUF `campplus.*` tensors
// and cached as FP32. The forward consumes an 80-dim kaldi-fbank sequence
// [T,80] (already mean-subtracted per official usage) and returns a 192-dim
// speaker/style vector.
// ============================================================================

#include <cstddef>
#include <memory>
#include <string>
#include <unordered_map>

#include "forge/tts/common/weight_map.h"
#include <vector>

#include "forge/gguf_model.h"

namespace forge {
namespace tts {
namespace indextts {

class IndexTtsCampplus {
public:
    // Load all campplus.* tensors; returns false with err on missing tensors.
    bool load(GgufModel& gguf, std::string* err = nullptr);

    // feat: row-major [T][80] fbank. Returns 192 floats in `out`.
    bool embed(const float* feat, int frames, float* out, std::string* err = nullptr);

private:
    // [name] -> FP32 array. 2D conv weights kept in PyTorch layout [O,I,kH,kW],
    // BN stats as 1-D arrays.
    WeightMap w_;

    const std::vector<float>& get(const std::string& name) const { return w_.at(name); }
    bool has(const std::string& name) const { return w_.count(name) != 0; }
};

}  // namespace indextts
}  // namespace tts
}  // namespace forge
