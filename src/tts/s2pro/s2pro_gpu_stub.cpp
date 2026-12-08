#include "forge/tts/s2pro/s2pro_backbone_gpu.h"
#include "forge/tts/s2pro/s2pro_codec_gpu.h"

namespace forge {
namespace tts {
namespace s2pro {

// CPU-only builds reference the GPU classes through the engine's dispatch
// ternaries. These stubs keep the binary linkable; use_gpu_ is always false
// here, so they are never called on a successful CPU path.
bool S2ProBackboneGPU::load(GgufModel&, const S2ProConfig&, std::string*) {
    return false;
}
void S2ProBackboneGPU::reset() {}
bool S2ProBackboneGPU::prefill(const int32_t*, int, std::vector<float>&, std::vector<float>&,
                               std::string*) {
    return false;
}
bool S2ProBackboneGPU::step(const int32_t*, std::vector<float>&, std::vector<float>&,
                            std::string*) {
    return false;
}
bool S2ProBackboneGPU::fast_decode(const std::vector<float>&, const int32_t*, int,
                                   std::vector<float>&, std::string*) {
    return false;
}

bool S2ProCodecGPU::load(GgufModel&, const S2ProConfig&, std::string*) {
    return false;
}
bool S2ProCodecGPU::decode(const int32_t*, int, std::vector<float>*, std::string*) {
    return false;
}

}  // namespace s2pro
}  // namespace tts
}  // namespace forge
