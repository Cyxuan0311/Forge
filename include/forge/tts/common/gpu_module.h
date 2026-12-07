#pragma once

// ============================================================================
// Shared lifecycle for fully device-resident TTS sub-networks.
//
// DiT, BigVGAN and the GPT decode path all repeat the same GPU plumbing:
//   * a name -> device scratch-buffer map that grows on demand and is freed on
//     destruction;
//   * one-time upload of a module weight map into the injected GpuGemm plus a
//     name -> device-pointer lookup used by the launch code;
//   * a CPU-only mode where `supported()` is false so callers fall back to the
//     scalar/host path.
//
// This base owns exactly that plumbing. The numerical forward stays in the
// derived class; nothing here knows about model shapes or kernels.
// ============================================================================

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

#include "forge/tts/common/gpu_gemm.h"

namespace forge {
namespace tts {

class GpuModule {
public:
    // False on CPU-only builds or when the injected backend is not ready.
    bool supported() const { return ok_; }

    GpuModule() = default;
    GpuModule(const GpuModule&) = delete;
    GpuModule& operator=(const GpuModule&) = delete;

protected:
    ~GpuModule();

    // Upload `w` (and optionally `extra`) into `gemm` and resolve every name.
    // Returns false when the backend is unavailable or no weight was uploaded.
    bool upload_weights(const std::unordered_map<std::string, std::vector<float>>& w,
                        GpuGemm* gemm);
    bool upload_weights(const std::unordered_map<std::string, std::vector<float>>& w,
                        const std::unordered_map<std::string, std::vector<float>>& extra,
                        GpuGemm* gemm);

    // Device pointer of a registered weight (nullptr when missing).
    const float* weight(const std::string& name) const;

    // Scratch buffer of at least `n` floats, keyed by name. Returns nullptr on
    // allocation failure or on a CPU-only build.
    float* buf(const std::string& name, size_t n);

    // Free every scratch buffer now (also runs from the destructor).
    void release();

    bool ok_ = false;
    GpuGemm* gemm_ = nullptr;

    struct Buf {
        float* p = nullptr;
        size_t n = 0;
    };
    std::unordered_map<std::string, Buf> bufs_;
    std::unordered_map<std::string, const float*> wdev_;
};

}  // namespace tts
}  // namespace forge
