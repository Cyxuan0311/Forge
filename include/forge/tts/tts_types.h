#pragma once

// ============================================================================
// Shared value types for every TTS family in forge::tts.
//
// Nothing here knows about a specific checkpoint: the structs only describe
// "how to sample", "how to run the backbone" and "what came out". Model
// specific settings live in the engine implementations (qwen3tts_engine.h,
// orpheus_engine.h), which all consume these types.
//
// The defaults below are only a neutral, usable starting point. The source of
// truth for a family is TtsEngine::default_config(); callers are expected to
// start from it and override the fields they care about.
// ============================================================================

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace forge {

// ---- Compute device preference -------------------------------------------
// Shared across TTS families so backends/configs do not redefine the enum.
enum class ComputeBackendPreference { Auto, CPU, CUDA };

// ---- Sampling -------------------------------------------------------------
struct SamplingConfig {
    float temperature = 1.0f;
    int top_k = 0;  // 0 = off
    float top_p = 1.0f;
    float repeat_penalty = 1.0f;  // 1 = off
    int repeat_last_n = 64;       // <= 0 = penalise the whole history
    bool do_sample = true;        // false = greedy
    uint64_t seed = 0;
};

// ---- Backbone execution ---------------------------------------------------
struct BackboneConfig {
    int n_gpu_layers = 0;  // 0 = CPU, >= num_layers = all on GPU
    int threads = 0;       // CPU threads (0 = context auto)
    int kv_max_seq_len = 4096;
    bool use_cuda_graph = false;  // capture the one-token decode step
};

// ---- Where the weights live ----------------------------------------------
struct TtsPaths {
    std::string model;   // backbone GGUF (tokenizer + decoder)
    std::string mmproj;  // auxiliary GGUF, e.g. the qwen3tts codec projector
    std::string codec;   // auxiliary binary blob, e.g. snac_24khz.forge
};

// ---- Per-utterance options ------------------------------------------------
struct TtsRunConfig {
    SamplingConfig sampling;
    BackboneConfig backbone;

    std::string voice;     // orpheus voice tag ("tara", "leo", ...)
    std::string language;  // qwen3tts language hint ("chinese", ...)
    std::string speaker;   // qwen3tts speaker token ("vivian", ...)
    int max_frames = 0;    // 0 = engine default

    // ---- Voice-cloning / tokenizer overrides (indextts2.5) ----------------
    // Reference audio used for zero-shot cloning. Falls back to
    // TtsPaths::codec when empty so `--snac <wav>` also works as a generic
    // auxiliary path.
    std::string ref_audio;
    // Path to the family's tokenizer vocabulary (IndexTTS multilingual
    // .tiktoken). Optional: pre-tokenized ids may be supplied instead.
    std::string tokenizer_path;
    // Pre-tokenized text override; skips the tokenizer entirely.
    std::vector<int32_t> text_tokens;

    // Family-specific flags (key -> raw string), filled by the CLI from
    // --family-opt <key>=<value> and consumed by each family's own Config.
    // Keeps TtsRunConfig family-agnostic while letting new knobs be added
    // without editing this shared header.
    std::unordered_map<std::string, std::string> family_options;
};

// ---- Output ---------------------------------------------------------------
struct TtsResult {
    std::vector<float> samples;  // mono PCM in [-1, 1]
    int sample_rate = 24000;
    int frames = 0;        // acoustic frames emitted by the model
    int tokens = 0;        // backbone tokens sampled (0 if not meaningful)
    int prefill_rows = 0;  // prompt rows fed to the backbone

    double prefill_ms = 0.0;
    double decode_ms = 0.0;  // autoregressive loop
    double codec_ms = 0.0;   // codes -> waveform (0 when fused into decode_ms)
    double audio_sec = 0.0;
    double rtf = 0.0;  // (decode_ms + codec_ms) / audio_sec, lower is better
};

// Fills the derived fields (seconds / rtf) so every engine reports the same way.
inline void tts_finalize_result(TtsResult* r) {
    if (!r)
        return;
    r->sample_rate = r->sample_rate > 0 ? r->sample_rate : 24000;
    r->audio_sec = (double)r->samples.size() / (double)r->sample_rate;
    const double total_ms = r->decode_ms + r->codec_ms;
    r->rtf = r->audio_sec > 0.0 ? (total_ms / 1000.0) / r->audio_sec : 0.0;
}

}  // namespace forge
