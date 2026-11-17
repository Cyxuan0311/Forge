#pragma once

// IndexTTS 2.5 BigVGAN v2 vocoder: mel [T,80] -> waveform [T*256] float.

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "forge/gguf_model.h"
#include "forge/tts/index_tts_bigvgan_gpu.h"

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
    std::unordered_map<std::string, std::vector<float>> wn_w_;  // folded weights
    std::unique_ptr<IndexTtsBigVganGpu> gpu_;
};

}  // namespace indextts
}  // namespace tts
}  // namespace forge
