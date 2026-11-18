#pragma once

// Fully device-resident BigVGAN v2 vocoder for IndexTTS 2.5.
// All convs run via im2col + cuBLAS GEMM; alias-activation FIRs and SnakeBeta
// run in dedicated kernels. Mel is staged in once, waveform staged out once.

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

namespace forge {
namespace tts {
namespace indextts {

class GpuGemm;

class IndexTtsBigVganGpu {
public:
    bool init(const std::unordered_map<std::string, std::vector<float>>& w, GpuGemm* gemm);
    bool supported() const { return ok_; }
    // mel: [T,80] frames-first; out: [T*256] float waveform.
    bool synthesize(const float* mel, int frames, float* out);
    ~IndexTtsBigVganGpu();

private:
    bool ok_ = false;
    GpuGemm* gemm_ = nullptr;
#ifdef USE_CUDA
    struct Buf { float* p = nullptr; size_t n = 0; };
    std::unordered_map<std::string, Buf> bufs_;
    float* buf(const std::string& name, size_t n);
    std::unordered_map<std::string, const float*> wdev_;
    void launches(int T, float* dm, float* dout);
#endif
};

}  // namespace indextts
}  // namespace tts
}  // namespace forge
