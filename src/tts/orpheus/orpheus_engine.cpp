// ============================================================================
// Orpheus-TTS engine implementation (see orpheus_engine.h).
//
// The backbone is a stock llama-arch checkpoint, so the AR loop is the ordinary
// token path of the shared TtsBackbone: prefill the prompt once, then one
// single-token forward per sampled token. The only Orpheus-specific glue here
// is the token <-> (lane, code) mapping, the stop rule and the SNAC decoder.
//
// Perf note: at 11.72 Hz x 7 lanes the loop samples ~82 tokens per second of
// audio, so everything hot stays on device; the backbone keeps exactly one D2H
// per step (the logits row the sampler needs) through pinned staging.
// ============================================================================

#include "forge/tts/orpheus/orpheus_engine.h"

#include <chrono>
#include <cstdio>
#include <vector>

#include "forge/logger.h"
#include "forge/sampler.h"
#include "forge/tokenizer.h"
#include "forge/tts/orpheus/snac_decoder.h"
#include "forge/tts/tts_backbone.h"

namespace forge {

namespace {

// Orpheus token layout (canopyai/Orpheus-TTS orpheus_tts/{decoder,engine_class}.py):
// the base tokenizer has 128256 rows; ids 128266 .. 128266 + 7*4096 - 1 are the
// 7 interleaved RVQ lanes at 4096 codes each.
constexpr int32_t kAudioBase = 128266;
constexpr int32_t kAudioLanes = 7;
constexpr int32_t kCodebookSize = 4096;
constexpr int32_t kAudioLimit = kAudioBase + kAudioLanes * kCodebookSize;  // 156938

constexpr int32_t kBeginOfSpeech = 128259;
// Prompt tail after "<voice>: <text>": <|eot_id|>, 128260, 128261, 128257.
constexpr int32_t kPromptTail[4] = {128009, 128260, 128261, 128257};

// LM head window. Only the audio range plus the token that ends an utterance can
// ever be sampled: <|end_of_speech|> (128258) sits immediately below the audio
// block. Keeping that single row inside the window is what lets the loop stop
// naturally -- without it generation could only end at max_frames. The window
// is 28681 of the 156940 vocab rows, so the head streams 82% less weight.
constexpr int32_t kHeadStart = 128258;
constexpr int32_t kHeadRows = kAudioLimit + 1 - kHeadStart;  // 28681
constexpr int kStopRel = kAudioBase - kHeadStart;            // 8

// Lane -> RVQ level split: 1 coarse, 2 mid, 4 fine codes per frame.
constexpr int kLevelLanes[3][4] = {{0, -1, -1, -1}, {1, 4, -1, -1}, {2, 3, 5, 6}};

constexpr int kDefaultMaxFrames = 640;  // 11.72 Hz; ~54 s of audio / 4480 tokens

}  // namespace

// ----------------------------------------------------------------------------

struct OrpheusEngine::Impl {
    TtsRunConfig cfg;
    TtsBackbone backbone;
    tts::SnacDecoder snac;

    int vocab = 0;
    bool loaded = false;
};

// ----------------------------------------------------------------------------

OrpheusEngine::OrpheusEngine() : impl_(new Impl) {}
OrpheusEngine::~OrpheusEngine() = default;

TtsRunConfig OrpheusEngine::default_config() const {
    TtsRunConfig cfg;
    // Sampling defaults follow canopyai/Orpheus-TTS engine_class.py
    // (temperature 0.6, top_p 0.8, repetition_penalty 1.3).
    cfg.sampling.temperature = 0.6f;
    cfg.sampling.top_k = 0;
    cfg.sampling.top_p = 0.8f;
    cfg.sampling.repeat_penalty = 1.3f;
    cfg.sampling.repeat_last_n = 0;  // <= 0 = full history, matching vLLM
    cfg.sampling.seed = 1234;

    cfg.backbone.n_gpu_layers = 99;
    cfg.backbone.kv_max_seq_len = 8192;
    cfg.backbone.use_cuda_graph = true;

    cfg.voice = "tara";
    cfg.max_frames = kDefaultMaxFrames;
    return cfg;
}

bool OrpheusEngine::load(const TtsPaths& paths, const TtsRunConfig& cfg, std::string* err) {
    auto fail = [&](const std::string& m) {
        if (err)
            *err = m;
        LOG_ERROR(m);
        return false;
    };

    impl_->cfg = cfg;
    if (impl_->cfg.max_frames <= 0)
        impl_->cfg.max_frames = kDefaultMaxFrames;
    if (impl_->cfg.voice.empty())
        impl_->cfg.voice = "tara";

    if (paths.model.empty())
        return fail("orpheus: --model (backbone GGUF) is required");
    if (paths.codec.empty()) {
        return fail("orpheus: --snac (SNAC decoder blob) is required");
    }

    BackboneLoadOptions opt = backbone_options_from(impl_->cfg.backbone);
    opt.lm_head_start = kHeadStart;
    opt.lm_head_rows = kHeadRows;
    if (!impl_->backbone.load(paths.model, opt, err)) {
        return false;
    }
    impl_->vocab = impl_->backbone.vocab();
    if (impl_->vocab <= kAudioLimit) {
        return fail("orpheus: vocab " + std::to_string(impl_->vocab) +
                    " does not cover the Orpheus audio range (<" + std::to_string(kAudioLimit) +
                    "); not an Orpheus checkpoint?");
    }

    std::string serr;
    if (!impl_->snac.load(paths.codec, &serr)) {
        return fail("orpheus: SNAC load failed: " + serr);
    }

    impl_->loaded = true;
    return true;
}

bool OrpheusEngine::synthesize(const std::string& text, TtsResult* out, std::string* err) {
    auto fail = [&](const std::string& m) {
        if (err)
            *err = m;
        LOG_ERROR(m);
        return false;
    };
    if (!impl_->loaded)
        return fail("orpheus: not loaded");
    if (out)
        *out = TtsResult{};

    // ---- Prompt -------------------------------------------------------------
    std::vector<int32_t> prompt;
    prompt.push_back(kBeginOfSpeech);
    {
        std::vector<int32_t> body = impl_->backbone.tokenizer().encode(
            impl_->cfg.voice + ": " + text, /*add_bos=*/false, /*add_eos=*/false,
            /*add_dummy_prefix=*/false, /*parse_special=*/true);
        if (body.empty())
            return fail("orpheus: prompt tokenized to nothing");
        prompt.insert(prompt.end(), body.begin(), body.end());
    }
    prompt.insert(prompt.end(), kPromptTail, kPromptTail + 4);
    if (getenv("FORGE_ORPHEUS_DEBUG_IDS")) {
        std::string s = "orpheus ids:";
        for (int32_t id : prompt)
            s += " " + std::to_string(id);
        fprintf(stderr, "%s\n", s.c_str());
    }

    const auto& sc = impl_->cfg.sampling;
    SamplerConfig scfg;
    scfg.temperature = sc.temperature;
    scfg.top_k = sc.top_k;
    scfg.top_p = sc.top_p;
    scfg.repeat_penalty = sc.repeat_penalty;
    scfg.repeat_last_n = sc.repeat_last_n;
    scfg.do_sample = sc.do_sample;
    scfg.seed = sc.seed;
    Sampler sampler(scfg);
    sampler.clear_history();
    // vLLM's repetition penalty covers the whole sequence, prompt included.
    // The sampler indexes the logits array with the history ids, and that array
    // now holds only the LM-head window, so history must be window-relative:
    // prompt ids below the window are text tokens that this head can never
    // sample, so leaving them out is exact rather than an approximation.
    if (sc.repeat_penalty != 1.0f) {
        for (int32_t id : prompt) {
            if (id >= kHeadStart)
                sampler.add_token_to_history(id - kHeadStart);
        }
    }

    impl_->backbone.reset();

    TtsResult res;
    std::vector<float> logits;
    auto t0 = std::chrono::high_resolution_clock::now();
    if (!impl_->backbone.forward_ids(prompt, /*start_pos=*/0, &logits, err))
        return false;
    // Logits are relative to kHeadStart (LM head window), and so is the
    // sampler history.
    int tok = sampler.sample_ptr(logits.data(), (int)logits.size());
    sampler.add_token_to_history(tok);
    auto t1 = std::chrono::high_resolution_clock::now();
    res.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.prefill_rows = (int)prompt.size();

    // ---- AR loop: 7 tokens per SNAC frame -----------------------------------
    std::vector<int> c0, c1, c2;
    c0.reserve(impl_->cfg.max_frames);
    c1.reserve(impl_->cfg.max_frames * 2);
    c2.reserve(impl_->cfg.max_frames * 4);

    const int64_t kv_limit = impl_->cfg.backbone.kv_max_seq_len;
    int64_t pos = (int64_t)prompt.size();
    int lane_fill = 0;
    int lanes[kAudioLanes] = {0};
    int stop_reason = 0;  // 1 = end token, 2 = frame cap, 3 = kv cap

    auto t2 = std::chrono::high_resolution_clock::now();
    while (true) {
        if (tok < kStopRel || tok >= kStopRel + kAudioLanes * kCodebookSize) {
            stop_reason = 1;
            break;
        }
        const int lane = lane_fill;
        const int code = tok - kStopRel - lane * kCodebookSize;
        if (code < 0 || code >= kCodebookSize) {
            stop_reason = 1;
            break;
        }
        lanes[lane] = code;
        ++lane_fill;
        ++res.tokens;
        if (lane_fill == kAudioLanes) {
            lane_fill = 0;
            c0.push_back(lanes[0]);
            for (int i = 0; i < 4; ++i) {
                const int l = kLevelLanes[1][i];
                if (l >= 0)
                    c1.push_back(lanes[l]);
            }
            for (int i = 0; i < 4; ++i) {
                const int l = kLevelLanes[2][i];
                if (l >= 0)
                    c2.push_back(lanes[l]);
            }
            ++res.frames;
            if (res.frames >= impl_->cfg.max_frames) {
                stop_reason = 2;
                break;
            }
        }
        if (pos >= kv_limit) {
            stop_reason = 3;
            break;
        }

        // Feed the token back and sample the next one. The backbone embedding
        // table is indexed by absolute vocab ids.
        std::vector<int32_t> one{kHeadStart + tok};
        if (!impl_->backbone.forward_ids(one, pos, &logits, err))
            return false;
        tok = sampler.sample_ptr(logits.data(), (int)logits.size());
        sampler.add_token_to_history(tok);
        ++pos;
    }
    auto t3 = std::chrono::high_resolution_clock::now();
    res.decode_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

    if (res.frames == 0) {
        return fail("orpheus: no audio frames generated (first token " +
                    std::to_string(kHeadStart + tok) + ", stop_reason " +
                    std::to_string(stop_reason) + ")");
    }
    if (stop_reason == 3) {
        LOG_WARN("orpheus: KV limit reached, truncating utterance");
    }

    // ---- Waveform -----------------------------------------------------------
    auto t4 = std::chrono::high_resolution_clock::now();
    if (!impl_->snac.decode(c0, c1, c2, &res.samples, err))
        return false;
    auto t5 = std::chrono::high_resolution_clock::now();
    res.codec_ms = std::chrono::duration<double, std::milli>(t5 - t4).count();

    res.sample_rate = tts::SnacDecoder::kSampleRate;
    tts_finalize_result(&res);

    if (out)
        *out = std::move(res);
    return true;
}

bool OrpheusEngine::decode_codes_file(const std::string& path, TtsResult* out, std::string* err) {
    if (!impl_->loaded) {
        if (err)
            *err = "orpheus: not loaded";
        return false;
    }
    FILE* f = fopen(path.c_str(), "r");
    if (!f) {
        if (err)
            *err = "orpheus: cannot open codes file " + path;
        return false;
    }
    int frames = 0;
    std::vector<int> c0, c1, c2;
    bool ok = fscanf(f, "%d", &frames) == 1 && frames > 0;
    if (ok) {
        c0.resize(frames);
        c1.resize(frames * 2);
        c2.resize(frames * 4);
    }
    for (int i = 0; ok && i < frames; ++i)
        ok = fscanf(f, "%d", &c0[i]) == 1;
    for (int i = 0; ok && i < frames * 2; ++i)
        ok = fscanf(f, "%d", &c1[i]) == 1;
    for (int i = 0; ok && i < frames * 4; ++i)
        ok = fscanf(f, "%d", &c2[i]) == 1;
    fclose(f);
    if (!ok) {
        if (err)
            *err = "orpheus: malformed codes file " + path;
        return false;
    }

    TtsResult res;
    auto t0 = std::chrono::high_resolution_clock::now();
    if (!impl_->snac.decode(c0, c1, c2, &res.samples, err))
        return false;
    auto t1 = std::chrono::high_resolution_clock::now();
    res.frames = frames;
    res.tokens = frames * 7;
    res.codec_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.sample_rate = tts::SnacDecoder::kSampleRate;
    tts_finalize_result(&res);
    if (out)
        *out = std::move(res);
    return true;
}

}  // namespace forge
