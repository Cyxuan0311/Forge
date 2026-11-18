// CPU-only stub for the device-resident DiT forward.
#include "forge/tts/indextts/index_tts_dit_gpu.h"

namespace forge {
namespace tts {
namespace indextts {

IndexTtsDiTGpu::~IndexTtsDiTGpu() = default;
bool IndexTtsDiTGpu::init(const std::unordered_map<std::string, std::vector<float>>&,
                          const std::unordered_map<std::string, std::vector<float>>&, GpuGemm*) {
    return false;
}
bool IndexTtsDiTGpu::forward(const float*, const float*, int, float,
                             const float*, const float*, float*) {
    return false;
}

}  // namespace indextts
}  // namespace tts
}  // namespace forge
