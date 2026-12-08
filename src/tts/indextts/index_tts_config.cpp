#include "forge/tts/indextts/index_tts_config.h"

#include <cstdlib>

namespace forge {
namespace tts {
namespace indextts {

namespace {

std::string opt(const TtsRunConfig& cfg, const char* key, const std::string& fallback = "") {
    auto it = cfg.family_options.find(key);
    return it == cfg.family_options.end() ? fallback : it->second;
}

float opt_f(const TtsRunConfig& cfg, const char* key, float fallback) {
    auto it = cfg.family_options.find(key);
    return it == cfg.family_options.end() ? fallback
                                          : static_cast<float>(std::atof(it->second.c_str()));
}

int opt_i(const TtsRunConfig& cfg, const char* key, int fallback) {
    auto it = cfg.family_options.find(key);
    return it == cfg.family_options.end() ? fallback : std::atoi(it->second.c_str());
}

IndexTtsBackend backend_from(const std::string& s) {
    if (s == "cpu")
        return IndexTtsBackend::CPU;
    if (s == "cuda")
        return IndexTtsBackend::CUDA;
    return IndexTtsBackend::Auto;
}

}  // namespace

IndexTtsConfig IndexTtsConfig::from(const TtsPaths& paths, const TtsRunConfig& cfg) {
    IndexTtsConfig c;
    c.model_path = paths.model;
    c.ref_audio = cfg.ref_audio;
    if (c.ref_audio.empty())
        c.ref_audio = paths.codec;  // deprecated: --snac <wav> as generic aux
    c.emo_audio = opt(cfg, "emo_audio");
    c.emo_alpha = opt_f(cfg, "emo_alpha", 1.0f);
    c.diffusion_steps = opt_i(cfg, "steps", 25);
    if (c.diffusion_steps < 1)
        c.diffusion_steps = 25;
    c.cfg_rate = opt_f(cfg, "cfg_rate", 0.7f);
    c.tokenizer_path = cfg.tokenizer_path;
    c.text_tokens = cfg.text_tokens;
    c.language = cfg.language;
    c.max_frames = cfg.max_frames;
    c.sampling = cfg.sampling;
    c.backend = backend_from(opt(cfg, "backend", "auto"));

    // Debug A/B switch for the GPU/CPU equivalence test. Kept as the single
    // entry point rather than scattered getenv() calls in each submodule.
    if (std::getenv("FORGE_DIT_CPU") || std::getenv("FORGE_BV_CPU"))
        c.backend = IndexTtsBackend::CPU;
    return c;
}

}  // namespace indextts
}  // namespace tts
}  // namespace forge
