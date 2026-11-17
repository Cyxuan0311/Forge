#pragma once

// ============================================================================
// IndexTTS 2.5 end-to-end engine (§TTS).
//
// Wires the golden-verified sub-networks into the TtsEngine interface:
//   ref audio -> w2v/campplus conditioning
//   text + conditioning -> GPT autoregressive mel-code generation
//   mel codes -> semantic codec -> length regulator -> CFM -> BigVGAN -> PCM
//
// The family owns IndexTtsConfig (built once from TtsPaths + TtsRunConfig):
// all knobs — reference audio, emotion, diffusion steps, backend — live there.
// A single ComputeBackend is created from the config and injected into the
// sub-networks; no engine code reads the environment or TtsPaths directly.
// ============================================================================

#include <memory>
#include <string>
#include <vector>

#include "forge/gguf_model.h"
#include "forge/tts/index_tts_bigvgan.h"
#include "forge/tts/index_tts_campplus.h"
#include "forge/tts/index_tts_backend.h"
#include "forge/tts/index_tts_codec.h"
#include "forge/tts/index_tts_config.h"
#include "forge/tts/index_tts_emo.h"
#include "forge/tts/index_tts_gpt.h"
#include "forge/tts/index_tts_s2mel.h"
#include "forge/tts/index_tts_sampler.h"
#include "forge/tts/index_tts_tokenizer.h"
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
    // Encodes the reference audio once (w2v cond + campplus style + ref mel +
    // prompt condition) so synthesize() only runs the per-utterance path.
    bool prepare_reference(std::string* err);

    GgufModel gguf_;
    ComputeBackend backend_;
    IndexTtsW2v w2v_;
    IndexTtsEmo emo_;
    IndexTtsCampplus campplus_;
    IndexTtsGpt gpt_;
    IndexTtsGptEmbeddings emb_;
    IndexTtsCodec codec_;
    IndexTtsS2mel s2mel_;
    IndexTtsBigVgan bigvgan_;
    std::unique_ptr<IndexTtsTokenizer> tokenizer_;

    std::string ref_audio_;
    IndexTtsConfig cfg_;
    bool loaded_ = false;

    // Cached reference conditioning.
    std::vector<float> spk_cond_;      // [spk_frames, 1024]
    int spk_frames_ = 0;
    std::vector<float> emo_vec_;       // [1280] = get_emovec(spk_cond_)
    std::vector<float> style_;         // [192]
    std::vector<float> ref_mel_;       // [ref_mel_frames, 80]
    int ref_mel_frames_ = 0;
    std::vector<float> prompt_cond_;   // [ref_mel_frames, 512]
};

}  // namespace indextts
}  // namespace tts
}  // namespace forge
