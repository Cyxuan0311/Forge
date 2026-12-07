#pragma once

// ============================================================================
// IndexTTS 2.5 pipeline stages.
//
// Each stage owns exactly one part of the synthesis pipeline and exposes a
// typed input/output pair. Compose them in IndexTtsEngine; no stage knows
// about the others. s2mel (length regulator + CFM) and ComputeBackend are
// shared resources injected by the engine, not owned by a stage.
// ============================================================================

#include <chrono>
#include <memory>
#include <string>
#include <vector>

#include "forge/gguf_model.h"
#include "forge/tts/common/compute_backend.h"
#include "forge/tts/indextts/index_tts_bigvgan.h"
#include "forge/tts/indextts/index_tts_campplus.h"
#include "forge/tts/indextts/index_tts_codec.h"
#include "forge/tts/indextts/index_tts_config.h"
#include "forge/tts/indextts/index_tts_emo.h"
#include "forge/tts/indextts/index_tts_gpt.h"
#include "forge/tts/indextts/index_tts_s2mel.h"
#include "forge/tts/indextts/index_tts_tokenizer.h"
#include "forge/tts/indextts/index_tts_w2v.h"

namespace forge {
namespace tts {
namespace indextts {

// Milliseconds elapsed since `t0` (shared timing helper for stages and engine).
double ms_since(const std::chrono::steady_clock::time_point& t0);

// Fixed conditioning extracted once from the reference audio.
struct ReferenceConditioning {
    std::vector<float> spk_cond;      // [spk_frames, 1024]
    int spk_frames = 0;
    std::vector<float> emo_vec;       // [1280]
    std::vector<float> style;         // [192]
    std::vector<float> ref_mel;       // [ref_mel_frames, 80]
    int ref_mel_frames = 0;
    std::vector<float> prompt_cond;   // [ref_mel_frames, 512]
};

// Output of the autoregressive GPT stage.
struct SamplerOutput {
    std::vector<int64_t> codes;
    int prefill_rows = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
};

// Stage 1: reference audio -> conditioning vectors.
class ReferenceEncoder {
public:
    bool load(GgufModel& gguf, ComputeBackend* backend, IndexTtsS2mel* s2mel,
              std::string* err = nullptr);
    bool encode(const std::string& ref_audio, ReferenceConditioning* out,
                std::string* err = nullptr);

private:
    IndexTtsW2v w2v_;
    IndexTtsEmo emo_;
    IndexTtsCampplus campplus_;
    IndexTtsS2mel* s2mel_ = nullptr;  // shared, not owned
};

// Stage 2: text + conditioning -> mel codes (autoregressive GPT).
class GptSampler {
public:
    bool load(GgufModel& gguf, const std::string& model_path,
              const std::string& tokenizer_path, ComputeBackend* backend = nullptr,
              std::string* err = nullptr);
    bool sample(const std::string& text, const IndexTtsConfig& cfg,
                const ReferenceConditioning& ref, SamplerOutput* out,
                std::string* err = nullptr);

private:
    IndexTtsGpt gpt_;
    IndexTtsGptEmbeddings emb_;
    std::unique_ptr<IndexTtsTokenizer> tokenizer_;
};

// Stage 3: mel codes -> mel spectrogram (codec + LR + CFM).
class MelDecoder {
public:
    bool load(GgufModel& gguf, ComputeBackend* backend, IndexTtsS2mel* s2mel,
              std::string* err = nullptr);
    bool decode(const SamplerOutput& codes, const ReferenceConditioning& ref,
                const IndexTtsConfig& cfg, std::vector<float>* mel,
                std::string* err = nullptr);

private:
    IndexTtsCodec codec_;
    IndexTtsS2mel* s2mel_ = nullptr;  // shared, not owned
};

// Stage 4: mel -> waveform (BigVGAN + official clamp/fade).
class Vocoder {
public:
    bool load(GgufModel& gguf, ComputeBackend* backend, std::string* err = nullptr);
    bool synthesize(const std::vector<float>& mel, std::vector<float>* wav,
                    std::string* err = nullptr);

private:
    IndexTtsBigVgan bigvgan_;
};

}  // namespace indextts
}  // namespace tts
}  // namespace forge
