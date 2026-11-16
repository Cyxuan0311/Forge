#include "forge/tts/index_tts_engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>

#include "forge/logger.h"
#include "forge/tts/index_tts_audio.h"
#include "forge/tts/index_tts_nn.h"

namespace forge {
namespace tts {
namespace indextts {

namespace {

constexpr int kStopMelToken = 8193;
constexpr int kStartMelToken = 8192;
constexpr int kNumMelCodes = 8194;

// Official inference defaults (infer_v2_5.py).
constexpr int kDiffusionSteps = 25;
constexpr float kInferenceCfgRate = 0.7f;
constexpr float kDurationFactor = 1.0f;  // target_len = int(S_frames * 1.72)
constexpr int kMaxRefSeconds = 15;
constexpr int kDefaultMaxMelTokens = 1500;
constexpr int kOutputSampleRate = 22050;
constexpr int kTailFadeMs = 20;

// LANGUAGES insertion order in indextts/utils/tokenizer.py; lang_to_token()
// falls back to "common" (row 103) for unknown codes.
int lang_row_from_code(const std::string& lang) {
    static const char* kLangs[] = {
        "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca",
        "nl", "ar", "sv", "it", "id", "hi", "fi", "vi", "he", "uk", "el", "ms",
        "cs", "ro", "da", "hu", "ta", "no", "th", "ur", "hr", "bg", "lt", "la",
        "mi", "ml", "cy", "sk", "te", "fa", "lv", "bn", "sr", "az", "sl", "kn",
        "et", "mk", "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw",
        "gl", "mr", "pa", "si", "km", "sn", "yo", "so", "af", "oc", "ka", "be",
        "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo", "ht", "ps", "tk", "nn",
        "mt", "sa", "lb", "my", "bo", "tl", "mg", "as", "tt", "haw", "ln", "ha",
        "ba", "jw", "su", "yue", "minnan", "wuyu", "dialect"};
    constexpr int kLangCount = static_cast<int>(sizeof(kLangs) / sizeof(kLangs[0]));
    for (int i = 0; i < kLangCount; ++i)
        if (lang == kLangs[i]) return i;
    return 103;  // "common"
}

double ms_since(const std::chrono::high_resolution_clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::high_resolution_clock::now() - t0)
        .count();
}

// Looks for the official multilingual vocab next to the GGUF; falls back to
// any *.tiktoken in the same directory.
std::string find_tiktoken_next_to(const std::string& model_path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path dir = fs::path(model_path).parent_path();
    if (dir.empty()) dir = ".";
    const fs::path preferred = dir / "multilingual_zh_ja_yue_char_del.tiktoken";
    if (fs::exists(preferred, ec)) return preferred.string();
    fs::path first;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        if (ec) break;
        if (e.path().extension() == ".tiktoken") {
            if (first.empty()) first = e.path();
        }
    }
    return first.string();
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
    c.backbone.n_gpu_layers = 0;  // all subnetworks run on CPU (FP32)
    c.max_frames = 0;             // 0 = bounded by generated mel codes
    c.language = "zh";
    return c;
}

bool IndexTtsEngine::load(const TtsPaths& paths, const TtsRunConfig& cfg, std::string* err) {
    cfg_ = cfg;
    // Reference audio: cfg.ref_audio wins; otherwise reuse paths.codec so the
    // existing `--snac` flag also works as a generic aux path.
    ref_audio_ = !cfg.ref_audio.empty() ? cfg.ref_audio
                 : !paths.codec.empty() ? paths.codec
                                        : cfg.voice;
    if (paths.model.empty()) {
        if (err) *err = "indextts: --model (GGUF) required";
        return false;
    }
    if (ref_audio_.empty()) {
        if (err) *err = "indextts: reference audio required (--ref-audio)";
        return false;
    }
    if (!gguf_.load(paths.model)) {
        if (err) *err = "indextts: failed to load " + paths.model;
        return false;
    }
    auto load_all = [&](bool ok, const char* what) {
        if (!ok) {
            if (err) *err = std::string("indextts: failed to load ") + what;
            return false;
        }
        return true;
    };
    if (!load_all(w2v_.load(gguf_), "w2v")) return false;
    if (!load_all(emo_.load(gguf_), "emo")) return false;
    if (!load_all(campplus_.load(gguf_), "campplus")) return false;
    if (!load_all(gpt_.load(gguf_), "gpt")) return false;
    if (!load_all(emb_.load(gguf_), "embeddings")) return false;
    if (!load_all(codec_.load(gguf_), "codec")) return false;
    if (!load_all(s2mel_.load(gguf_), "s2mel")) return false;
    if (!load_all(s2mel_.load_dit(gguf_), "dit")) return false;
    if (!load_all(bigvgan_.load(gguf_), "bigvgan")) return false;

    // ---- Text tokenizer (optional) ------------------------------------
    // Explicit --tokenizer wins; otherwise look for the official
    // *.tiktoken vocab next to the GGUF. Missing is not fatal: callers may
    // pass pre-tokenized ids instead.
    {
        std::string tk = cfg_.tokenizer_path;
        if (tk.empty()) tk = find_tiktoken_next_to(paths.model);
        if (!tk.empty()) {
            auto tok = std::make_unique<IndexTtsTokenizer>();
            std::string terr;
            if (tok->load(tk, &terr)) {
                tokenizer_ = std::move(tok);
            } else {
                LOG_WARN("indextts: tokenizer '" + tk + "' ignored: " + terr);
            }
        }
    }

    // Reference conditioning is fixed for the engine lifetime: encode once.
    std::string lerr;
    if (!prepare_reference(&lerr)) {
        if (err) *err = "indextts: reference encoding failed: " + lerr;
        return false;
    }
    loaded_ = true;
    return true;
}

bool IndexTtsEngine::prepare_reference(std::string* err) {
    std::vector<float> pcm;
    int sr = 0;
    if (!read_wav(ref_audio_, pcm, sr, err)) return false;
    if (pcm.empty() || sr <= 0) {
        if (err) *err = "empty reference audio";
        return false;
    }
    const size_t cap = static_cast<size_t>(kMaxRefSeconds) * static_cast<size_t>(sr);
    if (pcm.size() > cap) pcm.resize(cap);

    const std::vector<float> x16 = resample_linear(pcm.data(), pcm.size(), sr, 16000);
    const std::vector<float> x22 = resample_linear(pcm.data(), pcm.size(), sr, kOutputSampleRate);
    if (x16.empty() || x22.empty()) {
        if (err) *err = "reference audio too short";
        return false;
    }

    // ---- w2v-bert semantic conditioning -------------------------------
    {
        std::vector<float> f80;
        int frames = 0;
        seamless_m4t_fbank(x16.data(), x16.size(), 16000, f80, frames);
        std::vector<float> stacked;
        int sframes = 0;
        std::vector<int> mask;
        stack_w2v_features(f80.data(), frames, stacked, sframes, &mask);
        if (sframes <= 0) {
            if (err) *err = "reference too short for w2v features";
            return false;
        }
        if (!w2v_.encode(stacked.data(), mask.data(), sframes, spk_cond_, err)) return false;
        spk_frames_ = sframes;
    }

    // ---- emotion conditioning -----------------------------------------
    // Official default: emo_audio_prompt = spk_audio_prompt and alpha = 1.0,
    // so merge_emovec(spk, spk) collapses to get_emovec(spk). The resulting
    // vector is added to the speaker-conditioning row in build_prefill().
    {
        std::string eerr;
        if (!emo_.embed(spk_cond_.data(), spk_frames_, emo_vec_, &eerr)) {
            if (err) *err = "emotion conditioning failed: " + eerr;
            return false;
        }
    }

    // ---- CAM++ global style -------------------------------------------
    {
        std::vector<float> feat;
        int frames = 0;
        kaldi_fbank(x16.data(), x16.size(), 16000, 80, feat, frames);
        if (frames <= 0) {
            if (err) *err = "reference too short for campplus";
            return false;
        }
        // official: feat = feat - feat.mean(dim=0, keepdim=True)
        std::vector<double> mean(80, 0.0);
        for (int t = 0; t < frames; ++t)
            for (int c = 0; c < 80; ++c) mean[c] += feat[static_cast<size_t>(t) * 80 + c];
        for (int c = 0; c < 80; ++c) mean[c] /= frames;
        for (int t = 0; t < frames; ++t)
            for (int c = 0; c < 80; ++c)
                feat[static_cast<size_t>(t) * 80 + c] -= static_cast<float>(mean[c]);
        float style[192];
        if (!campplus_.embed(feat.data(), frames, style, err)) return false;
        style_.assign(style, style + 192);
    }

    // ---- reference mel (s2mel BigVGAN branch, 22.05 kHz) --------------
    {
        MelParams mp;  // 1024/1024/256, 80 mels, 22050 Hz
        std::vector<float> mel;  // [80][frames] channel-first
        int frames = 0;
        mel_spectrogram(x22.data(), x22.size(), mp, mel, frames);
        if (frames <= 0) {
            if (err) *err = "reference too short for mel";
            return false;
        }
        ref_mel_.resize(static_cast<size_t>(frames) * 80);
        for (int t = 0; t < frames; ++t)
            for (int c = 0; c < 80; ++c)
                ref_mel_[static_cast<size_t>(t) * 80 + c] =
                    mel[static_cast<size_t>(c) * frames + t];
        ref_mel_frames_ = frames;

        // prompt_condition = length_regulator(spk_cond_emb, ylens=ref_mel)
        if (!s2mel_.regulate(spk_cond_.data(), spk_frames_, ref_mel_frames_, prompt_cond_, err))
            return false;
    }
    return true;
}

bool IndexTtsEngine::synthesize(const std::string& text, TtsResult* out, std::string* err) {
    if (!loaded_) {
        if (err) *err = "indextts: not loaded";
        return false;
    }
    if (!out) {
        if (err) *err = "indextts: null result";
        return false;
    }
    const auto t_begin = std::chrono::high_resolution_clock::now();

    // ---- 1. text tokens ------------------------------------------------
    std::vector<int64_t> text_tokens;
    if (!cfg_.text_tokens.empty()) {
        text_tokens.assign(cfg_.text_tokens.begin(), cfg_.text_tokens.end());
    } else if (tokenizer_) {
        if (!tokenizer_->encode(text, cfg_.language, text_tokens, err)) return false;
    } else {
        if (err) {
            *err = "indextts: no tokenizer available. Place the IndexTTS "
                   "multilingual .tiktoken vocab next to the GGUF or pass "
                   "--tokenizer <file>, or pass pre-tokenized ids via --text-tokens.";
        }
        return false;
    }
    const int64_t lang_row = lang_row_from_code(cfg_.language);

    // ---- 2. GPT prefill + autoregressive mel-code sampling -------------
    gpt_.reset_cache();
    auto prefill = emb_.build_prefill(style_.data(), emo_vec_.data(), text_tokens,
                                      lang_row, gpt_.config());
    if (!prefill) {
        if (err) *err = "indextts: failed to build GPT prefill";
        return false;
    }
    const int64_t prefill_rows = prefill->shape()[0];

    const auto t_prefill = std::chrono::high_resolution_clock::now();
    auto hidden = gpt_.forward(prefill);
    if (!hidden) {
        if (err) *err = "indextts: GPT prefill failed";
        return false;
    }
    auto logits = gpt_.logits(hidden);
    if (!logits) {
        if (err) *err = "indextts: GPT logits failed";
        return false;
    }
    out->prefill_rows = static_cast<int>(prefill_rows);
    out->prefill_ms = ms_since(t_prefill);

    const auto t_decode = std::chrono::high_resolution_clock::now();
    IndexTtsSamplerParams sp;
    sp.do_sample = cfg_.sampling.do_sample;
    sp.temperature = cfg_.sampling.temperature;
    sp.top_k = cfg_.sampling.top_k;
    sp.top_p = cfg_.sampling.top_p;
    sp.repetition_penalty = cfg_.sampling.repeat_penalty;
    sp.seed = cfg_.sampling.seed;
    IndexTtsSampler sampler(sp);

    std::vector<int64_t> history(static_cast<size_t>(prefill_rows), 1);
    history.back() = kStartMelToken;

    const int max_new = cfg_.max_frames > 0 ? cfg_.max_frames : kDefaultMaxMelTokens;
    std::vector<int64_t> codes;
    codes.reserve(static_cast<size_t>(max_new));

    const int64_t vocab = logits->shape()[1];
    std::vector<float> last(static_cast<size_t>(vocab));
    {
        const float* lp = static_cast<const float*>(logits->data()) +
                          static_cast<size_t>(prefill_rows - 1) * vocab;
        std::copy(lp, lp + vocab, last.begin());
    }
    for (int step = 0; step < max_new; ++step) {
        const int64_t tok = sampler.sample(last.data(), vocab, history);
        history.push_back(tok);
        if (tok == kStopMelToken) break;
        codes.push_back(tok);
        // decode step: embedding uses mel position = len(codes) (1-based).
        auto emb_next = emb_.decode_emb(tok, static_cast<int64_t>(codes.size()));
        if (!emb_next) {
            if (err) *err = "indextts: GPT decode embedding failed";
            return false;
        }
        hidden = gpt_.forward_step(emb_next);
        if (!hidden) {
            if (err) *err = "indextts: GPT decode step failed";
            return false;
        }
        logits = gpt_.logits(hidden);
        if (!logits) {
            if (err) *err = "indextts: GPT logits failed";
            return false;
        }
        std::copy(static_cast<const float*>(logits->data()),
                  static_cast<const float*>(logits->data()) + vocab, last.begin());
    }
    out->decode_ms = ms_since(t_decode);
    out->tokens = static_cast<int>(codes.size());
    out->frames = static_cast<int>(codes.size());
    if (codes.empty()) {
        if (err) *err = "indextts: GPT produced no mel codes";
        return false;
    }

    // ---- 3. semantic codec -> S_infer ----------------------------------
    const auto t_codec = std::chrono::high_resolution_clock::now();
    std::vector<float> s_infer;  // [T*2, 1024]
    if (!codec_.decode(codes.data(), static_cast<int>(codes.size()), s_infer, err))
        return false;
    const int s_frames = static_cast<int>(s_infer.size() / 1024);

    // ---- 4. length regulator -> cond -----------------------------------
    const int target = static_cast<int>(s_frames * 1.72f * kDurationFactor);
    if (target <= 0) {
        if (err) *err = "indextts: zero target length";
        return false;
    }
    std::vector<float> cond;
    if (!s2mel_.regulate(s_infer.data(), s_frames, target, cond, err)) return false;

    // ---- 5. CFM flow matching ------------------------------------------
    std::vector<float> mu(static_cast<size_t>(ref_mel_frames_ + target) * 512);
    std::copy(prompt_cond_.begin(), prompt_cond_.end(), mu.begin());
    std::copy(cond.begin(), cond.end(),
              mu.begin() + static_cast<size_t>(ref_mel_frames_) * 512);
    std::vector<float> mel;
    if (!s2mel_.flow_synthesize(mu.data(), ref_mel_frames_ + target, ref_mel_.data(),
                                ref_mel_frames_, style_.data(), kDiffusionSteps,
                                kInferenceCfgRate, cfg_.sampling.seed, mel, err))
        return false;

    // ---- 6. BigVGAN -> PCM ---------------------------------------------
    std::vector<float> wav;
    if (!bigvgan_.synthesize(mel.data(), target, wav, err)) return false;
    out->codec_ms = ms_since(t_codec);

    // Official: clamp(PCM16_MAX * wav) then fade out the last 20 ms.
    if (!wav.empty()) {
        const double span = static_cast<double>(wav.size());
        for (size_t i = 0; i < wav.size(); ++i)
            wav[i] = std::max(-1.0f, std::min(1.0f, wav[i]));
        const size_t fade = std::min(wav.size(),
                                     static_cast<size_t>(kOutputSampleRate) * kTailFadeMs / 1000);
        for (size_t i = 0; i < fade; ++i) {
            const double gain = 1.0 - static_cast<double>(i + 1) / static_cast<double>(fade);
            wav[wav.size() - fade + i] *= static_cast<float>(gain);
        }
        (void)span;
    }

    out->samples = std::move(wav);
    out->sample_rate = kOutputSampleRate;
    out->audio_sec = static_cast<double>(out->samples.size()) / kOutputSampleRate;
    tts_finalize_result(out);
    (void)t_begin;
    return true;
}

}  // namespace indextts
}  // namespace tts
}  // namespace forge
