#pragma once

// IndexTTS 2.5 BigVGAN v2 vocoder: mel [T,80] -> waveform [T*256] float.

#include <memory>
#include <string>

#include "forge/tts/common/weight_map.h"
#include <vector>

#include "forge/gguf_model.h"
#include "forge/tts/common/gpu_gemm.h"
#include "forge/tts/indextts/index_tts_bigvgan_gpu.h"

namespace forge {
namespace tts {
namespace indextts {

class IndexTtsBigVgan {
public:
    bool load(GgufModel& gguf, std::string* err = nullptr, GpuGemm* backend = nullptr);
    bool synthesize(const float* mel, int frames, std::vector<float>& wav,
                    std::string* err = nullptr);

private:
    WeightMap w_;
    WeightMap wn_w_;  // folded weights
    std::unique_ptr<IndexTtsBigVganGpu> gpu_;
    GpuGemm* backend_ = nullptr;  // injected, not owned
};

}  // namespace indextts
}  // namespace tts
}  // namespace forge
