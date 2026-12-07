#pragma once

// ============================================================================
// Injectable compute backend shared by TTS sub-networks.
//
// Owns one GpuGemm context (cuBLAS handle + weight registry) and exposes a
// device preference. CPU-only builds compile the stub GpuGemm and `ready()` is
// always false, so every caller falls back to the scalar path.
// ============================================================================

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "forge/tensor.h"
#include "forge/tts/common/gpu_gemm.h"
#include "forge/tts/tts_types.h"

#ifdef USE_CUDA
#    include <cublas_v2.h>
#endif

namespace forge {
namespace tts {

class ComputeBackend {
public:
    explicit ComputeBackend(ComputeBackendPreference preference = ComputeBackendPreference::Auto);
    ~ComputeBackend();
    ComputeBackend(ComputeBackend&&) noexcept;
    ComputeBackend& operator=(ComputeBackend&&) noexcept;
    ComputeBackend(const ComputeBackend&) = delete;
    ComputeBackend& operator=(const ComputeBackend&) = delete;

    // True when CUDA was requested, compiled in and initialised.
    bool ready() const { return gemm_ && gemm_->ready(); }
    ComputeBackendPreference preference() const { return pref_; }

    // Low-level GEMM handle for injection into submodules (not owned by them).
    GpuGemm* gemm() const { return gemm_.get(); }

    // Forward to the GEMM helper (no-op / CPU fallback when !ready()).
    void register_all(const std::unordered_map<std::string, std::vector<float>>& w);
    const float* device_weight(const std::string& name) const;
    const float* upload(const std::string& name, const std::vector<float>& host);
    // Share a device copy of an already-FP32 tensor (no extra host buffer).
    const float* upload_tensor(const forge::TensorPtr& t);
    void linear(const float* x, int rows, int in, const float* W, const float* b,
                int out, float* y);
#ifdef USE_CUDA
    cublasHandle_t cublas() const { return gemm_->cublas(); }
#endif

private:
    ComputeBackendPreference pref_;
    std::unique_ptr<GpuGemm> gemm_;
};

}  // namespace tts
}  // namespace forge
