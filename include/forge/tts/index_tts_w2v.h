#pragma once

// ============================================================================
// Wav2Vec2-BERT semantic encoder for IndexTTS 2.5.
//
// Mirrors transformers Wav2Vec2BertModel (24 Conformer layers, hidden=1024,
// 16 heads, relative_key position embeddings left=64/right=8). Weights come
// from the GGUF `w2v.*` tensors. The forward consumes SeamlessM4T stacked
// input features [T,160] and produces the normalized semantic feature
// `(hidden_states[17] - stats_mean) / stats_std` [T,1024] used by the GPT
// speech conditioning path.
// ============================================================================

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

#include "forge/gguf_model.h"

namespace forge {
namespace tts {
namespace indextts {

class IndexTtsW2v {
public:
    bool load(GgufModel& gguf, std::string* err = nullptr);

    // features: row-major [T][160] stacked SeamlessM4T features; mask: [T] (1=valid).
    // Output: normalized semantic features [T][1024] (from hidden layer 17).
    bool encode(const float* features, const int* mask, int frames,
                std::vector<float>& out, std::string* err = nullptr);

    // Debug: dump one Conformer layer's output [frames][1024] (0=projection,
    // 1..24 = after layer 0..23). Used for golden validation only.
    bool debug_layer(const float* features, int frames, int layer,
                     std::vector<float>& out);

private:
    std::unordered_map<std::string, std::vector<float>> w_;
    std::vector<float> stats_mean_, stats_std_;

    // One Conformer layer (in-place on x [T][1024]).
    void layer_fn(float* x, int T, int layer_idx, const int* mask);
};

}  // namespace indextts
}  // namespace tts
}  // namespace forge
