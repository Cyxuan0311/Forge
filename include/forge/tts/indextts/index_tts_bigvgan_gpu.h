#pragma once

// Fully device-resident BigVGAN v2 vocoder for IndexTTS 2.5.
// All convs run via im2col + cuBLAS GEMM; alias-activation FIRs and SnakeBeta
// run in dedicated kernels. Mel is staged in once, waveform staged out once.

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

#include "forge/tts/common/gpu_gemm.h"
#include "forge/tts/common/gpu_module.h"

namespace forge {
namespace tts {
namespace indextts {

class IndexTtsBigVganGpu : public GpuModule {
public:
    bool init(const std::unordered_map<std::string, std::vector<float>>& w, GpuGemm* gemm);
    // mel: [T,80] frames-first; out: [T*256] float waveform.
    bool synthesize(const float* mel, int frames, float* out);
    ~IndexTtsBigVganGpu();

private:
#ifdef USE_CUDA
    void launches(int T, float* dm, float* dout);
#endif
};

}  // namespace indextts
}  // namespace tts
}  // namespace forge
