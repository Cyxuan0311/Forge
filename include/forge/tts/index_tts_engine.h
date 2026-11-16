#pragma once

// ============================================================================
// IndexTTS 2.5 end-to-end engine (§TTS).
//
// Wires the golden-verified sub-networks into the TtsEngine interface:
//   ref audio -> w2v/campplus conditioning
//   text + conditioning -> GPT autoregressive mel-code generation
//   mel codes -> semantic codec -> length regulator -> CFM -> BigVGAN -> PCM
//
// Usage: pass the single GGUF as paths.model and the reference WAV through
// paths.codec (reused as the audio-prompt field to avoid widening TtsPaths
// for this family). `ref_audio` in TtsRunConfig overrides it when set.
// ============================================================================

#include <memory>
#include <string>
#include <vector>

#include "forge/gguf_model.h"
#include "forge/tts/index_tts_bigvgan.h"
#include "forge/tts/index_tts_campplus.h"
#include "forge/tts/index_tts_codec.h"
#include "forge/tts/index_tts_gpt.h"
#include "forge/tts/index_tts_s2mel.h"
#include "forge/tts/index_tts_sampler.h"
#include "forge/tts/index_tts_w2v.h"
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
    GgufModel gguf_;
    IndexTtsW2v w2v_;
    IndexTtsCampplus campplus_;
    IndexTtsGpt gpt_;
    IndexTtsGptEmbeddings emb_;
    IndexTtsCodec codec_;
    IndexTtsS2mel s2mel_;
    IndexTtsBigVgan bigvgan_;

    std::string ref_audio_;
    TtsRunConfig cfg_;
    bool loaded_ = false;
};

}  // namespace indextts
}  // namespace tts
}  // namespace forge
