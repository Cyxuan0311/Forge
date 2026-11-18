#pragma once

// ============================================================================
// Injectable compute backend for the IndexTTS 2.5 sub-networks.
//
// Replaces the previous GpuGemm singleton + scattered FORGE_*_CPU getenv()
// calls. The engine builds one backend from IndexTtsConfig and injects it into
// DiT / BigVGAN, so device choice is explicit, per-instance (no cross-instance
// state) and testable. CPU-only builds compile the stub GpuGemm and `ready()`
// is always false, so every caller falls back to the scalar path.
// ============================================================================

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "forge/tts/indextts/index_tts_config.h"
#include "forge/tts/indextts/index_tts_gpu_gemm.h"

#ifdef USE_CUDA
#    include <cublas_v2.h>
#endif

namespace forge {
namespace tts {
namespace indextts {

class ComputeBackend {
public:
    explicit ComputeBackend(IndexTtsBackend preference = IndexTtsBackend::Auto);
    ~ComputeBackend();
    ComputeBackend(ComputeBackend&&) noexcept;
    ComputeBackend& operator=(ComputeBackend&&) noexcept;
    ComputeBackend(const ComputeBackend&) = delete;
    ComputeBackend& operator=(const ComputeBackend&) = delete;

    // True when CUDA was requested, compiled in and initialised.
    bool ready() const { return gemm_ && gemm_->ready(); }
    IndexTtsBackend preference() const { return pref_; }

    // Low-level GEMM handle for injection into submodules (not owned by them).
    GpuGemm* gemm() const { return gemm_.get(); }

    // Forward to the GEMM helper (no-op / CPU fallback when !ready()).
    void register_all(const std::unordered_map<std::string, std::vector<float>>& w);
    const float* device_weight(const std::string& name) const;
    const float* upload(const std::string& name, const std::vector<float>& host);
    void linear(const float* x, int rows, int in, const float* W, const float* b,
                int out, float* y);
#ifdef USE_CUDA
    cublasHandle_t cublas() const { return gemm_->cublas(); }
#endif

private:
    IndexTtsBackend pref_;
    std::unique_ptr<GpuGemm> gemm_;
};

}  // namespace indextts
}  // namespace tts
}  // namespace forge
