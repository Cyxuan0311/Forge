#pragma once

// ============================================================================
// Fully device-resident DiT forward for IndexTTS 2.5 CFM.
//
// All intermediates stay on the GPU; only the inputs (x/prompt_x/style/cond)
// are staged in and the velocity staged out once per call. cuBLAS handles the
// GEMMs, small CUDA kernels handle RoPE / adaLN / attention-softmax / gating /
// depthwise conv / etc. Reused scratch buffers keep addresses stable so a
// CUDA Graph can be captured for repeated diffusion steps of the same length.
// ============================================================================

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef USE_CUDA
#    include <cuda_runtime.h>
#endif

namespace forge {
namespace tts {
namespace indextts {

class GpuGemm;

class IndexTtsDiTGpu {
public:
    // `gemm` is the injected backend (must outlive this object). nullptr means
    // disable the device path.
    bool init(const std::unordered_map<std::string, std::vector<float>>& w,
              const std::unordered_map<std::string, std::vector<float>>& wn,
              GpuGemm* gemm);
    bool supported() const { return ok_; }
    ~IndexTtsDiTGpu();

    // x/prompt_x: [T,80] frames-first, cond: [T,512], style: [192].
    // out: [T,80] frames-first velocity.
    bool forward(const float* x, const float* prompt_x, int T, float t,
                 const float* style, const float* cond, float* out);

private:
    bool ok_ = false;
    GpuGemm* gemm_ = nullptr;

#ifdef USE_CUDA
    struct Buf { float* p = nullptr; size_t n = 0; };
    std::unordered_map<std::string, Buf> bufs_;
    float* buf(const std::string& name, size_t n);

    // Uploaded weight tensors, looked up by name.
    std::unordered_map<std::string, const float*> wdev_;

    // CUDA graph keyed by T (captured after a warmup pass).
    struct Graph {
        bool valid = false;
        int T = 0;
        void* graph = nullptr;
        void* exec = nullptr;
        float* dx = nullptr; float* dprompt = nullptr;
        float* dstyle = nullptr; float* dcond = nullptr;
        float* dout = nullptr;
    } graph_;
    void capture(int T);
    bool replay(int T, const float* x, const float* prompt_x,
                const float* style, const float* cond, float* out);

    // The actual launch sequence (used for warmup and graph capture).
    void launches(int T, float t, float* dx, float* dprompt, float* dstyle,
                  float* dcond, float* dout);

#endif
};

}  // namespace indextts
}  // namespace tts
}  // namespace forge
