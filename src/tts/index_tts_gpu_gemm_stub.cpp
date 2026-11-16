// CPU-only stub: GpuGemm is never ready, callers fall back to linear_rows().
#include "forge/tts/index_tts_gpu_gemm.h"

#include "forge/tts/index_tts_nn.h"

namespace forge {
namespace tts {
namespace indextts {

GpuGemm& GpuGemm::get() {
    static GpuGemm instance;
    return instance;
}
GpuGemm::GpuGemm() = default;
GpuGemm::~GpuGemm() = default;
bool GpuGemm::ready() const { return false; }
void GpuGemm::register_weight(const std::string&, const std::vector<float>&) {}
void GpuGemm::register_all(const std::unordered_map<std::string, std::vector<float>>&) {}
void GpuGemm::linear(const float* x, int rows, int in, const float* W, const float* b,
                     int out, float* y) {
    linear_rows(x, rows, in, W, b, out, y);
}

}  // namespace indextts
}  // namespace tts
}  // namespace forge
