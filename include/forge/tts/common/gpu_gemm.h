#pragma once

// ============================================================================
// cuBLAS-accelerated GEMM for the IndexTTS 2.5 CPU subnetworks.
//
// DiT and BigVGAN keep their intermediate tensors on the host (their
// elementwise/conv glue is cheap); only the GEMM-shaped `linear_rows` calls
// are staged to the device. Weights are uploaded once and stay resident.
//
// On a machine without CUDA, `ready()` is false and callers fall back to the
// scalar CPU kernel, so the module is safe to compile/use unconditionally.
// ============================================================================

#include <cstddef>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef USE_CUDA
#    include <cublas_v2.h>
#    include <cuda_runtime.h>
#endif

namespace forge {
namespace tts {

class GpuGemm {
public:
    // `enabled` is false for the CPU backend (or CPU-only builds); every GEMM
    // then runs the scalar kernel and `ready()` is false.
    explicit GpuGemm(bool enabled);
    ~GpuGemm();
    GpuGemm(GpuGemm&&) noexcept;
    GpuGemm& operator=(GpuGemm&&) noexcept;
    GpuGemm(const GpuGemm&) = delete;
    GpuGemm& operator=(const GpuGemm&) = delete;

    bool ready() const;

    // Upload a named weight vector once (keyed by its host data pointer).
    // Calling again with the same pointer is a no-op.
    void register_weight(const std::string& name, const std::vector<float>& host);

    // Upload every vector in a module weight map.
    void register_all(const std::unordered_map<std::string, std::vector<float>>& w);

    // Device pointer of a registered weight (nullptr if not uploaded).
    const float* device_weight(const std::string& name) const;
    // Register an arbitrary host buffer and return its device pointer.
    const float* upload(const std::string& name, const std::vector<float>& host);

    // Register by raw host pointer without a name lookup entry; returns the
    // shared device copy (used by modules that already hold FP32 tensors).
    const float* upload_raw(const float* host, size_t count);

#ifdef USE_CUDA
    cublasHandle_t cublas() const { return handle_; }
#endif

    // y[r,o] = sum_i x[r,i] * W[o,i] + b[o]  (host FP32, PyTorch Linear layout).
    // W must have been registered; b may be null. Falls back to the CPU
    // implementation when CUDA is unavailable.
    void linear(const float* x, int rows, int in, const float* W, const float* b, int out,
                float* y);

private:
    struct DevBuf {
        void* ptr = nullptr;
        size_t bytes = 0;
    };

    // Caller must hold mu_. Copies host data into the per-pointer device slot,
    // reusing it when possible.
    const float* ensure_uploaded_locked(const float* host, size_t count);

#ifdef USE_CUDA
    cublasHandle_t handle_ = nullptr;
    std::unordered_map<const float*, DevBuf> weights_;  // host data -> device
    std::unordered_map<std::string, const float*> by_name_;
    DevBuf xbuf_, ybuf_, bbuf_, pinned_y_;
    float* tmp_b_ = nullptr;  // host scratch for bias when b is unregistered
    size_t tmp_b_bytes_ = 0;
#endif
    bool enabled_ = false;
    mutable std::mutex mu_;
};

}  // namespace tts
}  // namespace forge
