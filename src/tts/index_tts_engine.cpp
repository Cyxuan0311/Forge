#include "forge/tts/index_tts_engine.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "forge/logger.h"
#include "forge/tts/index_tts_audio.h"
#include "forge/tts/index_tts_nn.h"

namespace forge {
namespace tts {
namespace indextts {

namespace {

// Official Orpheus-style language prefix tokens (multilingual GPT2 vocab).
// IndexTTS uses <|zh|>, <|en|> etc. prepended to the text; when the tokenizer
// has the special token we let encode() parse it as-is.
constexpr int kStopMelToken = 8193;
constexpr int kStartMelToken = 8192;
constexpr int kNumMelCodes = 8194;
constexpr int kMelCodebookOffset = 0;

}  // namespace

TtsRunConfig IndexTtsEngine::default_config() const {
    TtsRunConfig c;
    c.sampling.temperature = 0.8f;
    c.sampling.top_k = 30;
    c.sampling.top_p = 0.8f;
    c.sampling.repeat_penalty = 10.0f;
    c.sampling.do_sample = true;
    c.sampling.seed = 1234;
    c.backbone.n_gpu_layers = 0;  // all subnetworks run on CPU (FP32)
    c.max_frames = 0;             // 0 = bounded by generated mel codes
    c.language = "zh";
    return c;
}

bool IndexTtsEngine::load(const TtsPaths& paths, const TtsRunConfig& cfg, std::string* err) {
    cfg_ = cfg;
    // The GGUF is passed as paths.model; the reference WAV travels in
    // paths.codec (or can be overridden via cfg.voice as a path).
    ref_audio_ = paths.codec.empty() ? cfg.voice : paths.codec;
    if (paths.model.empty()) { if (err) *err = "indextts: --model (GGUF) required"; return false; }
    if (ref_audio_.empty()) {
        if (err) *err = "indextts: reference audio required (--snac / --ref-audio)";
        return false;
    }
    if (!gguf_.load(paths.model)) {
        if (err) *err = "indextts: failed to load " + paths.model;
        return false;
    }
    auto load_all = [&](bool ok, const char* what) {
        if (!ok) { if (err) *err = std::string("indextts: failed to load ") + what; return false; }
        return true;
    };
    if (!load_all(w2v_.load(gguf_), "w2v")) return false;
    if (!load_all(campplus_.load(gguf_), "campplus")) return false;
    if (!load_all(gpt_.load(gguf_), "gpt")) return false;
    if (!load_all(emb_.load(gguf_), "embeddings")) return false;
    if (!load_all(codec_.load(gguf_), "codec")) return false;
    if (!load_all(s2mel_.load(gguf_), "s2mel")) return false;
    if (!load_all(s2mel_.load_dit(gguf_), "dit")) return false;
    if (!load_all(bigvgan_.load(gguf_), "bigvgan")) return false;
    loaded_ = true;
    return true;
}

bool IndexTtsEngine::synthesize(const std::string& text, TtsResult* out, std::string* err) {
    if (!loaded_) { if (err) *err = "indextts: not loaded"; return false; }
    (void)text;
    (void)out;
    if (err) *err = "indextts: end-to-end synthesis not yet wired";
    return false;
}

}  // namespace indextts
}  // namespace tts
}  // namespace forge
