#pragma once

// ============================================================================
// IndexTTS 2.5 family-owned configuration.
//
// The generic TtsPaths / TtsRunConfig stay family-agnostic; this type is the
// single place where the family's knobs live. It is built once from the shared
// config + a small generic `family_options` string map the CLI fills from the
// family-specific flags. Nothing else in the subsystem reads TtsPaths or the
// environment, so adding a knob means editing this struct + its factory.
// ============================================================================

#include <cstdint>
#include <string>
#include <vector>

#include "forge/tts/tts_types.h"

namespace forge {
namespace tts {
namespace indextts {

// Where the heavy sub-networks run. Auto picks CUDA when available and falls
// back to the scalar CPU kernels otherwise; CPU/CUDA force the choice.
using IndexTtsBackend = forge::ComputeBackendPreference;

struct IndexTtsConfig {
    // Reference audio for zero-shot cloning. Empty is invalid (unless a codes
    // offline path is supplied, which this engine does not implement).
    std::string ref_audio;
    // Emotion reference audio. Empty => use the speaker's own audio (official
    // default: emo_audio_prompt = spk_audio_prompt, alpha forced to 1.0).
    std::string emo_audio;
    float emo_alpha = 1.0f;

    // CFM / DiT denoising.
    int diffusion_steps = 25;
    float cfg_rate = 0.7f;

    // Tokenizer + decode.
    std::string tokenizer_path;   // empty => auto-discover next to the GGUF
    std::vector<int32_t> text_tokens;
    std::string language;
    int max_frames = 0;           // 0 = bounded by generated mel codes
    SamplingConfig sampling;

    IndexTtsBackend backend = IndexTtsBackend::Auto;

    // Model paths resolved by the CLI.
    std::string model_path;

    // Build from the shared config. `paths.codec` is accepted only as a
    // deprecated fallback for --snac <wav>; explicit cfg.ref_audio wins.
    static IndexTtsConfig from(const TtsPaths& paths, const TtsRunConfig& cfg);
};

}  // namespace indextts
}  // namespace tts
}  // namespace forge
