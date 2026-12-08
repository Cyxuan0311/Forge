// CPU-only stub for the device-resident BigVGAN vocoder.
#include "forge/tts/indextts/index_tts_bigvgan_gpu.h"

namespace forge {
namespace tts {
namespace indextts {

IndexTtsBigVganGpu::~IndexTtsBigVganGpu() = default;
bool IndexTtsBigVganGpu::init(const std::unordered_map<std::string, std::vector<float>>&,
                              GpuGemm*) {
    return false;
}
bool IndexTtsBigVganGpu::synthesize(const float*, int, float*) {
    return false;
}

}  // namespace indextts
}  // namespace tts
}  // namespace forge
