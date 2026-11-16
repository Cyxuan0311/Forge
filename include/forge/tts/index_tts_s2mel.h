#pragma once

// IndexTTS 2.5 s2mel: length regulator + CFM flow matching.
// Semantic features (from codec + reference) -> mel [frames, 80].

#include <string>
#include <unordered_map>
#include <vector>

#include "forge/gguf_model.h"

namespace forge {
namespace tts {
namespace indextts {

class IndexTtsS2mel {
public:
    bool load(GgufModel& gguf, std::string* err = nullptr);

    // Length regulator: [T,1024] semantic -> [target_frames,512] conditioned.
    bool regulate(const float* sem, int T, int target_frames,
                  std::vector<float>& out, std::string* err = nullptr);

private:
    std::unordered_map<std::string, std::vector<float>> w_;
};

}  // namespace indextts
}  // namespace tts
}  // namespace forge
