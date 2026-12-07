#pragma once

// IndexTTS 2.5 s2mel: length regulator + CFM flow matching.
// Semantic features (from codec + reference) -> mel [frames, 80].

#include <cstdint>
#include <string>
#include <unordered_map>

#include "forge/tts/common/weight_map.h"
#include <vector>

#include "forge/gguf_model.h"
#include "forge/tts/common/gpu_gemm.h"
#include "forge/tts/indextts/index_tts_dit.h"

namespace forge {
namespace tts {
namespace indextts {

class IndexTtsS2mel {
public:
    bool load(GgufModel& gguf, std::string* err = nullptr);

    // Length regulator: [T,1024] semantic -> [target_frames,512] conditioned.
    bool regulate(const float* sem, int T, int target_frames,
                  std::vector<float>& out, std::string* err = nullptr);

    // CFM Euler synthesis: given the conditioned semantic sequence `mu`
    // [total_frames,512], the reference mel prompt [prompt_frames,80], and the
    // 192-dim speaker style, run `steps` denoising steps and return mel
    // [frames,80] for the generated region (prompt frames removed).
    //
    // `z0` (optional) is the initial noise in channels-first layout [80,T]
    // (official `torch.randn([1, 80, T])`). When null, an internal SplitMix64
    // Gaussian stream seeded by `seed` is used. Injecting z0 lets tests
    // reproduce the PyTorch reference bit-for-bit.
    bool flow_synthesize(const float* mu, int total_frames,
                         const float* prompt_mel, int prompt_frames,
                         const float* style, int steps, float cfg_rate,
                         uint64_t seed, std::vector<float>& mel,
                         std::string* err = nullptr,
                         const float* z0 = nullptr);

    // Load the DiT estimator weights (part of s2mel.cfm.estimator.*).
    // `backend` is injected into the DiT's device path (null => scalar CPU).
    bool load_dit(GgufModel& gguf, std::string* err = nullptr, GpuGemm* backend = nullptr) {
        return dit_.load(gguf, err, backend);
    }

private:
    WeightMap w_;
    IndexTtsDiT dit_;
};

}  // namespace indextts
}  // namespace tts
}  // namespace forge
