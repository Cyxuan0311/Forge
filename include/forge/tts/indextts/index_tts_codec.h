#pragma once

// ============================================================================
// IndexTTS 2.5 semantic codec decoder (§TTS).
//
// Maps GPT-emitted mel codes to semantic features S_infer [T,1024]:
//   codebook lookup -> FVQ out_project (weight-norm conv1d) -> Vocos decoder
//   (embed conv7 + 12 ConvNeXtBlocks + final LN + linear) -> nearest x2 + up conv.
// Weights come from GGUF codec.model.* (243 tensors).
// ============================================================================

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "forge/gguf_model.h"

namespace forge {
namespace tts {
namespace indextts {

class IndexTtsCodec {
public:
    bool load(GgufModel& gguf, std::string* err = nullptr);

    // codes: [T] int64 (0..8191). Output: [T*2, 1024] semantic features.
    bool decode(const int64_t* codes, int n_codes, std::vector<float>& out,
                std::string* err = nullptr);

private:
    // All weights stored as FP32 in PyTorch layout.
    std::unordered_map<std::string, std::vector<float>> w_;
};

}  // namespace indextts
}  // namespace tts
}  // namespace forge
