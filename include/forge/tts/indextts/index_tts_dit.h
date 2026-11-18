#pragma once

// IndexTTS 2.5 CFM DiT estimator: one denoiser forward
// (x, prompt_x, t, style, cond) -> predicted velocity [B,80,T].

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "forge/gguf_model.h"
#include "forge/tts/indextts/index_tts_dit_gpu.h"

namespace forge {
namespace tts {
namespace indextts {

class GpuGemm;

class IndexTtsDiT {
public:
    // `backend` is optional; when null the device path is disabled and GEMMs
    // use the scalar CPU kernel. Kept default-null so standalone golden tests
    // keep their two-argument load() call.
    bool load(GgufModel& gguf, std::string* err = nullptr, GpuGemm* backend = nullptr);

    // x/prompt_x: [T,80] (mel frames x channels). cond: [T,512].
    // style: [192]. t: scalar. out: [T,80].
    bool forward(const float* x, const float* prompt_x, int T,
                 float t, const float* style, const float* cond,
                 std::vector<float>& out, std::string* err = nullptr);

private:
    std::unordered_map<std::string, std::vector<float>> w_;
    // weight_norm factors folded once at load time (previously recomputed on
    // every forward, which also produced fresh host pointers on the GPU path).
    std::unordered_map<std::string, std::vector<float>> wn_w_;
    std::unique_ptr<IndexTtsDiTGpu> gpu_;
    GpuGemm* backend_ = nullptr;  // injected, not owned
};

}  // namespace indextts
}  // namespace tts
}  // namespace forge
