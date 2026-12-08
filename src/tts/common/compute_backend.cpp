#include "forge/tts/common/compute_backend.h"

namespace forge {
namespace tts {

ComputeBackend::ComputeBackend(ComputeBackendPreference preference)
    : pref_(preference),
      gemm_(std::make_unique<GpuGemm>(preference != ComputeBackendPreference::CPU)) {}

ComputeBackend::~ComputeBackend() = default;
ComputeBackend::ComputeBackend(ComputeBackend&&) noexcept = default;
ComputeBackend& ComputeBackend::operator=(ComputeBackend&&) noexcept = default;

void ComputeBackend::register_all(const std::unordered_map<std::string, std::vector<float>>& w) {
    gemm_->register_all(w);
}
const float* ComputeBackend::device_weight(const std::string& name) const {
    return gemm_->device_weight(name);
}
const float* ComputeBackend::upload(const std::string& name, const std::vector<float>& host) {
    return gemm_->upload(name, host);
}
const float* ComputeBackend::upload_tensor(const forge::TensorPtr& t) {
    if (!t)
        return nullptr;
    return gemm_->upload_raw(static_cast<const float*>(t->data()), t->numel());
}
void ComputeBackend::linear(const float* x, int rows, int in, const float* W, const float* b,
                            int out, float* y) {
    gemm_->linear(x, rows, in, W, b, out, y);
}

}  // namespace tts
}  // namespace forge
