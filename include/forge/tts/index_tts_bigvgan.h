#pragma once

// IndexTTS 2.5 BigVGAN v2 vocoder: mel [T,80] -> waveform [T*16384] float.

#include <string>
#include <unordered_map>
#include <vector>

#include "forge/gguf_model.h"

namespace forge {
namespace tts {
namespace indextts {

class IndexTtsBigVgan {
public:
    bool load(GgufModel& gguf, std::string* err = nullptr);
    bool synthesize(const float* mel, int frames, std::vector<float>& wav,
                    std::string* err = nullptr);

private:
    std::unordered_map<std::string, std::vector<float>> w_;
};

}  // namespace indextts
}  // namespace tts
}  // namespace forge
