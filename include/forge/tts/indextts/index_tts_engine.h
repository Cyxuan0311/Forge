#pragma once

// ============================================================================
// IndexTtsEngine — composition only.
//
// Owns the shared GGUF / config / backend / s2mel and the four pipeline
// stages. load() resolves paths into IndexTtsConfig and prepares the reference
// once; synthesize() just wires stage outputs into the next stage's inputs.
// All model math lives in the stages (index_tts_stages.h).
// ============================================================================

#include <memory>
#include <string>

#include "forge/gguf_model.h"
#include "forge/tts/indextts/index_tts_backend.h"
#include "forge/tts/indextts/index_tts_config.h"
#include "forge/tts/indextts/index_tts_s2mel.h"
#include "forge/tts/indextts/index_tts_stages.h"
#include "forge/tts/tts_engine.h"

namespace forge {
namespace tts {
namespace indextts {

class IndexTtsEngine : public TtsEngine {
public:
    const char* name() const override { return "indextts2.5"; }
    TtsRunConfig default_config() const override;
    bool load(const TtsPaths& paths, const TtsRunConfig& cfg,
              std::string* err = nullptr) override;
    bool synthesize(const std::string& text, TtsResult* out,
                    std::string* err = nullptr) override;

private:
    // Shared resources (injected into the stages that need them).
    GgufModel gguf_;
    IndexTtsConfig cfg_;
    ComputeBackend backend_;
    IndexTtsS2mel s2mel_;

    // Pipeline stages.
    ReferenceEncoder reference_encoder_;
    GptSampler gpt_sampler_;
    MelDecoder mel_decoder_;
    Vocoder vocoder_;

    // Reference conditioning computed once at load time.
    ReferenceConditioning reference_;

    bool loaded_ = false;
};

}  // namespace indextts
}  // namespace tts
}  // namespace forge
