#include "forge/tts/indextts/index_tts_stages.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>

#include "forge/logger.h"
#include "forge/tts/common/compute_backend.h"
#include "forge/tts/indextts/index_tts_audio.h"
#include "forge/tts/indextts/index_tts_sampler.h"

namespace forge {
namespace tts {
namespace indextts {

double ms_since(const std::chrono::steady_clock::time_point& t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

namespace {

constexpr int kStartMelToken = 8192;
constexpr int kStopMelToken = 8193;
constexpr int kDefaultMaxMelTokens = 1500;
constexpr float kDurationFactor = 1.0f;
constexpr int kMaxRefSeconds = 15;
constexpr int kOutputSampleRate = 22050;
constexpr int kTailFadeMs = 20;

int lang_row_from_code(const std::string& lang) {
    static const char* kLangs[] = {
        "en", "zh", "de",  "es", "ru", "ko", "fr", "ja", "pt",  "tr",     "pl",   "ca",     "nl",
        "ar", "sv", "it",  "id", "hi", "fi", "vi", "he", "uk",  "el",     "ms",   "cs",     "ro",
        "da", "hu", "ta",  "no", "th", "ur", "hr", "bg", "lt",  "la",     "mi",   "ml",     "cy",
        "sk", "te", "fa",  "lv", "bn", "sr", "az", "sl", "kn",  "et",     "mk",   "br",     "eu",
        "is", "hy", "ne",  "mn", "bs", "kk", "sq", "sw", "gl",  "mr",     "pa",   "si",     "km",
        "sn", "yo", "so",  "af", "oc", "ka", "be", "tg", "sd",  "gu",     "am",   "yi",     "lo",
        "uz", "fo", "ht",  "ps", "tk", "nn", "mt", "sa", "lb",  "my",     "bo",   "tl",     "mg",
        "as", "tt", "haw", "ln", "ha", "ba", "jw", "su", "yue", "minnan", "wuyu", "dialect"};
    constexpr int kLangCount = static_cast<int>(sizeof(kLangs) / sizeof(kLangs[0]));
    for (int i = 0; i < kLangCount; ++i)
        if (lang == kLangs[i])
            return i;
    return 103;  // "common"
}

std::string find_tiktoken_next_to(const std::string& model_path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path dir = fs::path(model_path).parent_path();
    if (dir.empty())
        dir = ".";
    const fs::path preferred = dir / "multilingual_zh_ja_yue_char_del.tiktoken";
    if (fs::exists(preferred, ec))
        return preferred.string();
    fs::path first;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        if (ec)
            break;
        if (e.path().extension() == ".tiktoken" && first.empty())
            first = e.path();
    }
    return first.string();
}

}  // namespace

// ======================= Stage 1: ReferenceEncoder =========================
bool ReferenceEncoder::load(GgufModel& gguf, ComputeBackend* backend, IndexTtsS2mel* s2mel,
                            std::string* err) {
    s2mel_ = s2mel;
    auto ok = [&](bool v, const char* what) {
        if (!v && err)
            *err = std::string("reference encoder: failed to load ") + what;
        return v;
    };
    return ok(w2v_.load(gguf, err), "w2v") && ok(emo_.load(gguf, err), "emo") &&
           ok(campplus_.load(gguf, err), "campplus") && s2mel_ != nullptr;
}

bool ReferenceEncoder::encode(const std::string& ref_audio, ReferenceConditioning* out,
                              std::string* err) {
    std::vector<float> pcm;
    int sr = 0;
    if (!read_wav(ref_audio, pcm, sr, err))
        return false;
    if (pcm.empty() || sr <= 0) {
        if (err)
            *err = "empty reference audio";
        return false;
    }
    const size_t cap = static_cast<size_t>(kMaxRefSeconds) * static_cast<size_t>(sr);
    if (pcm.size() > cap)
        pcm.resize(cap);

    const std::vector<float> x16 = resample_linear(pcm.data(), pcm.size(), sr, 16000);
    const std::vector<float> x22 = resample_linear(pcm.data(), pcm.size(), sr, kOutputSampleRate);
    if (x16.empty() || x22.empty()) {
        if (err)
            *err = "reference audio too short";
        return false;
    }

    // w2v-bert semantic conditioning
    {
        std::vector<float> f80;
        int frames = 0;
        seamless_m4t_fbank(x16.data(), x16.size(), 16000, f80, frames);
        std::vector<float> stacked;
        int sframes = 0;
        std::vector<int> mask;
        stack_w2v_features(f80.data(), frames, stacked, sframes, &mask);
        if (sframes <= 0) {
            if (err)
                *err = "reference too short for w2v features";
            return false;
        }
        if (!w2v_.encode(stacked.data(), mask.data(), sframes, out->spk_cond, err))
            return false;
        out->spk_frames = sframes;
    }

    // Emotion vector (official default: emo audio == speaker audio).
    {
        std::string eerr;
        if (!emo_.embed(out->spk_cond.data(), out->spk_frames, out->emo_vec, &eerr)) {
            if (err)
                *err = "emotion conditioning failed: " + eerr;
            return false;
        }
    }

    // CAM++ global style
    {
        std::vector<float> feat;
        int frames = 0;
        kaldi_fbank(x16.data(), x16.size(), 16000, 80, feat, frames);
        if (frames <= 0) {
            if (err)
                *err = "reference too short for campplus";
            return false;
        }
        std::vector<double> mean(80, 0.0);
        for (int t = 0; t < frames; ++t)
            for (int c = 0; c < 80; ++c)
                mean[c] += feat[static_cast<size_t>(t) * 80 + c];
        for (int c = 0; c < 80; ++c)
            mean[c] /= frames;
        for (int t = 0; t < frames; ++t)
            for (int c = 0; c < 80; ++c)
                feat[static_cast<size_t>(t) * 80 + c] -= static_cast<float>(mean[c]);
        float style[192];
        if (!campplus_.embed(feat.data(), frames, style, err))
            return false;
        out->style.assign(style, style + 192);
    }

    // Reference mel + prompt condition
    {
        MelParams mp;
        std::vector<float> mel;
        int frames = 0;
        mel_spectrogram(x22.data(), x22.size(), mp, mel, frames);
        if (frames <= 0) {
            if (err)
                *err = "reference too short for mel";
            return false;
        }
        out->ref_mel.resize(static_cast<size_t>(frames) * 80);
        for (int t = 0; t < frames; ++t)
            for (int c = 0; c < 80; ++c)
                out->ref_mel[static_cast<size_t>(t) * 80 + c] =
                    mel[static_cast<size_t>(c) * frames + t];
        out->ref_mel_frames = frames;
        if (!s2mel_->regulate(out->spk_cond.data(), out->spk_frames, out->ref_mel_frames,
                              out->prompt_cond, err))
            return false;
    }
    return true;
}

// ======================= Stage 2: GptSampler ===============================
bool GptSampler::load(GgufModel& gguf, const std::string& model_path,
                      const std::string& tokenizer_path, ComputeBackend* backend,
                      std::string* err) {
    if (!gpt_.load(gguf, err, backend))
        return false;
    if (!emb_.load(gguf, err))
        return false;
    std::string tk = !tokenizer_path.empty() ? tokenizer_path : find_tiktoken_next_to(model_path);
    if (!tk.empty()) {
        auto tok = std::make_unique<IndexTtsTokenizer>();
        std::string terr;
        if (tok->load(tk, &terr))
            tokenizer_ = std::move(tok);
        else
            LOG_WARN("indextts: tokenizer '" + tk + "' ignored: " + terr);
    }
    return true;
}

bool GptSampler::sample(const std::string& text, const IndexTtsConfig& cfg,
                        const ReferenceConditioning& ref, SamplerOutput* out, std::string* err) {
    std::vector<int64_t> text_tokens;
    if (!cfg.text_tokens.empty()) {
        text_tokens.assign(cfg.text_tokens.begin(), cfg.text_tokens.end());
    } else if (tokenizer_) {
        if (!tokenizer_->encode(text, cfg.language, text_tokens, err))
            return false;
    } else {
        if (err)
            *err =
                "indextts: no tokenizer available. Place the multilingual "
                ".tiktoken vocab next to the GGUF or pass --tokenizer / --text-tokens.";
        return false;
    }
    const int64_t lang_row = lang_row_from_code(cfg.language);

    gpt_.reset_cache();
    auto prefill = emb_.build_prefill(ref.style.data(), ref.emo_vec.data(), text_tokens, lang_row,
                                      gpt_.config());
    if (!prefill) {
        if (err)
            *err = "indextts: failed to build GPT prefill";
        return false;
    }
    out->prefill_rows = static_cast<int>(prefill->shape()[0]);

    const auto t_prefill = std::chrono::steady_clock::now();
    auto hidden = gpt_.forward(prefill);
    if (!hidden) {
        if (err)
            *err = "indextts: GPT prefill failed";
        return false;
    }
    auto logits = gpt_.logits(hidden);
    if (!logits) {
        if (err)
            *err = "indextts: GPT logits failed";
        return false;
    }
    out->prefill_ms = ms_since(t_prefill);

    const auto t_decode = std::chrono::steady_clock::now();
    IndexTtsSamplerParams sp;
    sp.do_sample = cfg.sampling.do_sample;
    sp.temperature = cfg.sampling.temperature;
    sp.top_k = cfg.sampling.top_k;
    sp.top_p = cfg.sampling.top_p;
    sp.repetition_penalty = cfg.sampling.repeat_penalty;
    sp.seed = cfg.sampling.seed;
    IndexTtsSampler sampler(sp);

    std::vector<int64_t> history(static_cast<size_t>(out->prefill_rows), 1);
    history.back() = kStartMelToken;
    const int max_new = cfg.max_frames > 0 ? cfg.max_frames : kDefaultMaxMelTokens;
    out->codes.reserve(static_cast<size_t>(max_new));

    const int64_t vocab = logits->shape()[1];
    std::vector<float> last(static_cast<size_t>(vocab));
    {
        const float* lp = static_cast<const float*>(logits->data()) +
                          static_cast<size_t>(out->prefill_rows - 1) * vocab;
        std::copy(lp, lp + vocab, last.begin());
    }
    for (int step = 0; step < max_new; ++step) {
        const int64_t tok = sampler.sample(last.data(), vocab, history);
        history.push_back(tok);
        if (tok == kStopMelToken)
            break;
        out->codes.push_back(tok);
        auto emb_next = emb_.decode_emb(tok, static_cast<int64_t>(out->codes.size()));
        if (!emb_next) {
            if (err)
                *err = "indextts: GPT decode embedding failed";
            return false;
        }
        hidden = gpt_.forward_step(emb_next);
        if (!hidden) {
            if (err)
                *err = "indextts: GPT decode step failed";
            return false;
        }
        logits = gpt_.logits(hidden);
        if (!logits) {
            if (err)
                *err = "indextts: GPT logits failed";
            return false;
        }
        std::copy(static_cast<const float*>(logits->data()),
                  static_cast<const float*>(logits->data()) + vocab, last.begin());
    }
    out->decode_ms = ms_since(t_decode);
    if (out->codes.empty()) {
        if (err)
            *err = "indextts: GPT produced no mel codes";
        return false;
    }
    return true;
}

// ======================= Stage 3: MelDecoder ===============================
bool MelDecoder::load(GgufModel& gguf, ComputeBackend* backend, IndexTtsS2mel* s2mel,
                      std::string* err) {
    s2mel_ = s2mel;
    (void)backend;
    if (!codec_.load(gguf, err))
        return false;
    return s2mel_ != nullptr;
}

bool MelDecoder::decode(const SamplerOutput& codes, const ReferenceConditioning& ref,
                        const IndexTtsConfig& cfg, std::vector<float>* mel, std::string* err) {
    std::vector<float> s_infer;
    if (!codec_.decode(codes.codes.data(), static_cast<int>(codes.codes.size()), s_infer, err))
        return false;
    const int s_frames = static_cast<int>(s_infer.size() / 1024);
    const int target = static_cast<int>(s_frames * 1.72f * kDurationFactor);
    if (target <= 0) {
        if (err)
            *err = "indextts: zero target length";
        return false;
    }

    std::vector<float> cond;
    if (!s2mel_->regulate(s_infer.data(), s_frames, target, cond, err))
        return false;

    std::vector<float> mu(static_cast<size_t>(ref.ref_mel_frames + target) * 512);
    std::copy(ref.prompt_cond.begin(), ref.prompt_cond.end(), mu.begin());
    std::copy(cond.begin(), cond.end(), mu.begin() + static_cast<size_t>(ref.ref_mel_frames) * 512);
    if (!s2mel_->flow_synthesize(mu.data(), ref.ref_mel_frames + target, ref.ref_mel.data(),
                                 ref.ref_mel_frames, ref.style.data(), cfg.diffusion_steps,
                                 cfg.cfg_rate, cfg.sampling.seed, *mel, err))
        return false;
    return true;
}

// ======================= Stage 4: Vocoder =================================
bool Vocoder::load(GgufModel& gguf, ComputeBackend* backend, std::string* err) {
    return bigvgan_.load(gguf, err, backend ? backend->gemm() : nullptr);
}

bool Vocoder::synthesize(const std::vector<float>& mel, std::vector<float>* wav, std::string* err) {
    if (!bigvgan_.synthesize(mel.data(), static_cast<int>(mel.size() / 80), *wav, err))
        return false;
    // Official: clamp then fade out the last 20 ms.
    if (!wav->empty()) {
        for (size_t i = 0; i < wav->size(); ++i)
            (*wav)[i] = std::max(-1.0f, std::min(1.0f, (*wav)[i]));
        const size_t fade =
            std::min(wav->size(), static_cast<size_t>(kOutputSampleRate) * kTailFadeMs / 1000);
        for (size_t i = 0; i < fade; ++i) {
            const double gain = 1.0 - static_cast<double>(i + 1) / static_cast<double>(fade);
            (*wav)[wav->size() - fade + i] *= static_cast<float>(gain);
        }
    }
    return true;
}

}  // namespace indextts
}  // namespace tts
}  // namespace forge
