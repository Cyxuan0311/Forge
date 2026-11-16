#pragma once

// IndexTTS 2.5 CFM DiT estimator: one denoiser forward
// (x, prompt_x, t, style, cond) -> predicted velocity [B,80,T].

#include <string>
#include <unordered_map>
#include <vector>

#include "forge/gguf_model.h"

namespace forge {
namespace tts {
namespace indextts {

class IndexTtsDiT {
public:
    bool load(GgufModel& gguf, std::string* err = nullptr);

    // x/prompt_x: [T,80] (mel frames x channels). cond: [T,512].
    // style: [192]. t: scalar. out: [T,80].
    bool forward(const float* x, const float* prompt_x, int T,
                 float t, const float* style, const float* cond,
                 std::vector<float>& out, std::string* err = nullptr);

private:
    std::unordered_map<std::string, std::vector<float>> w_;
};

}  // namespace indextts
}  // namespace tts
}  // namespace forge
