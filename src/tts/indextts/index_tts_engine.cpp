#include "forge/tts/indextts/index_tts_engine.h"

#include <chrono>
#include <string>

namespace forge {
namespace tts {
namespace indextts {

namespace {

double ms_since(const std::chrono::steady_clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

TtsRunConfig IndexTtsEngine::default_config() const {
    TtsRunConfig c;
    c.sampling.temperature = 0.8f;
    c.sampling.top_k = 30;
    c.sampling.top_p = 0.8f;
    c.sampling.repeat_penalty = 10.0f;
    c.sampling.do_sample = true;
    c.sampling.seed = 1234;
    c.backbone.n_gpu_layers = 0;
    c.max_frames = 0;
    c.language = "zh";
    return c;
}

bool IndexTtsEngine::load(const TtsPaths& paths, const TtsRunConfig& cfg, std::string* err) {
    cfg_ = IndexTtsConfig::from(paths, cfg);
    if (cfg_.model_path.empty()) {
        if (err) *err = "indextts: --model (GGUF) required";
        return false;
    }
    if (cfg_.ref_audio.empty()) {
        if (err) *err = "indextts: reference audio required (--ref-audio)";
        return false;
    }
    if (!gguf_.load(cfg_.model_path)) {
        if (err) *err = "indextts: failed to load " + cfg_.model_path;
        return false;
    }

    // Shared resources: one backend and one s2mel, injected into the stages.
    backend_ = ComputeBackend(cfg_.backend);
    auto load_all = [&](bool ok, const char* what) {
        if (!ok && err) *err = std::string("indextts: failed to load ") + what;
        return ok;
    };
    if (!load_all(s2mel_.load(gguf_, err), "s2mel")) return false;
    if (!load_all(s2mel_.load_dit(gguf_, err, backend_.gemm()), "dit")) return false;

    if (!load_all(reference_encoder_.load(gguf_, &backend_, &s2mel_, err), "reference encoder"))
        return false;
    if (!load_all(gpt_sampler_.load(gguf_, cfg_.model_path, cfg_.tokenizer_path, err), "gpt sampler"))
        return false;
    if (!load_all(mel_decoder_.load(gguf_, &backend_, &s2mel_, err), "mel decoder")) return false;
    if (!load_all(vocoder_.load(gguf_, &backend_, err), "vocoder")) return false;

    std::string rerr;
    if (!reference_encoder_.encode(cfg_.ref_audio, &reference_, &rerr)) {
        if (err) *err = "indextts: reference encoding failed: " + rerr;
        return false;
    }
    loaded_ = true;
    return true;
}

bool IndexTtsEngine::synthesize(const std::string& text, TtsResult* out, std::string* err) {
    if (!loaded_) { if (err) *err = "indextts: not loaded"; return false; }
    if (!out) { if (err) *err = "indextts: null result"; return false; }

    // Stage 2: text + reference -> mel codes
    SamplerOutput sampled;
    if (!gpt_sampler_.sample(text, cfg_, reference_, &sampled, err)) return false;
    out->prefill_rows = sampled.prefill_rows;
    out->prefill_ms = sampled.prefill_ms;
    out->decode_ms = sampled.decode_ms;
    out->tokens = static_cast<int>(sampled.codes.size());
    out->frames = out->tokens;

    // Stages 3 + 4: codes -> mel -> PCM
    const auto t_codec = std::chrono::steady_clock::now();
    std::vector<float> mel, wav;
    if (!mel_decoder_.decode(sampled, reference_, cfg_, &mel, err)) return false;
    if (!vocoder_.synthesize(mel, &wav, err)) return false;
    out->codec_ms = ms_since(t_codec);

    out->samples = std::move(wav);
    out->sample_rate = 22050;
    tts_finalize_result(out);
    return true;
}

}  // namespace indextts
}  // namespace tts
}  // namespace forge
