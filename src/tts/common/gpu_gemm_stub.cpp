// CPU-only stub: GpuGemm is never ready, callers fall back to linear_rows().
#include "forge/tts/common/gpu_gemm.h"
#include "forge/tts/common/nn_utils.h"

namespace forge {
namespace tts {

GpuGemm::GpuGemm(bool enabled) : enabled_(enabled) {}
GpuGemm::~GpuGemm() = default;
GpuGemm::GpuGemm(GpuGemm&& o) noexcept : enabled_(o.enabled_) {
    o.enabled_ = false;
}
GpuGemm& GpuGemm::operator=(GpuGemm&& o) noexcept {
    if (this == &o)
        return *this;
    enabled_ = o.enabled_;
    o.enabled_ = false;
    return *this;
}
bool GpuGemm::ready() const {
    return false;
}
void GpuGemm::register_weight(const std::string&, const std::vector<float>&) {}
void GpuGemm::register_all(const std::unordered_map<std::string, std::vector<float>>&) {}
const float* GpuGemm::device_weight(const std::string&) const {
    return nullptr;
}
const float* GpuGemm::upload(const std::string&, const std::vector<float>&) {
    return nullptr;
}
const float* GpuGemm::upload_raw(const float*, size_t) {
    return nullptr;
}
void GpuGemm::linear(const float* x, int rows, int in, const float* W, const float* b, int out,
                     float* y) {
    ::forge::tts::linear_rows(x, rows, in, W, b, out, y);
}

}  // namespace tts
}  // namespace forge
