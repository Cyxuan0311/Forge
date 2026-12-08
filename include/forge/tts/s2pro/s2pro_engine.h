#pragma once

#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "forge/gguf_model.h"
#include "forge/tts/s2pro/s2pro_backbone.h"
#include "forge/tts/s2pro/s2pro_backbone_gpu.h"
#include "forge/tts/s2pro/s2pro_codec.h"
#include "forge/tts/s2pro/s2pro_codec_gpu.h"
#include "forge/tts/s2pro/s2pro_config.h"
#include "forge/tts/s2pro/s2pro_tokenizer.h"
#include "forge/tts/tts_engine.h"

namespace forge {
namespace tts {
namespace s2pro {

// Fish Speech S2 Pro dual-AR TTS engine.
// STATUS: WORK IN PROGRESS. The RVQ codec decoder is golden-verified, but the
// end-to-end text->audio path uses dequantized FP32 math and is not bit-exact
// with the reference ggml quantized-matmul path.
class S2ProEngine : public TtsEngine {
public:
    const char* name() const override { return "s2pro"; }
    TtsRunConfig default_config() const override;
    bool load(const TtsPaths& paths, const TtsRunConfig& cfg, std::string* err = nullptr) override;
    bool synthesize(const std::string& text, TtsResult* out, std::string* err = nullptr) override;
    bool decode_codes_file(const std::string& path, TtsResult* out,
                           std::string* err = nullptr) override;

private:
    int32_t sample(const float* logits, int n, bool greedy);
    void buildPrompt(const std::string& text, std::vector<int32_t>& flat, int& n_tokens) const;

    GgufModel gguf_;
    S2ProConfig cfg_;
    S2ProBackbone backbone_;
    S2ProBackboneGPU backbone_gpu_;
    bool use_gpu_ = false;
    bool use_gpu_codec_ = false;
    S2ProCodec codec_;
    S2ProCodecGPU codec_gpu_;
    S2ProTokenizer tokenizer_;

    float temp_ = 0.8f;
    float top_p_ = 0.8f;
    int top_k_ = 30;
    int max_frames_ = 1024;
    uint64_t seed_ = 1234;
    std::mt19937 rng_;

    bool loaded_ = false;
    bool backbone_loaded_ = false;  // lazy: codes-only decode doesn't need the AR stacks
};

}  // namespace s2pro
}  // namespace tts
}  // namespace forge
