// ============================================================================
// Zonos3Engine — see include/forge/tts/zonos3/zonos3_engine.h.
// ============================================================================

#include "forge/tts/zonos3/zonos3_engine.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>

#include "forge/logger.h"
#include "forge/tts/common/nn_utils.h"  // load_weight_f32

namespace forge {
namespace tts {
namespace zonos3 {

namespace {

constexpr int kCB = 10;
constexpr int kVocab = 4098;  // codes 0..4095 + EOA(4096) + pad(4097)
constexpr int kEOA = 4096;
constexpr int kPad = 4097;
constexpr int kPrefill = 3;
constexpr int32_t kSilence[kCB] = {1918, 746, 3544, 234, 1267, 2914, 3944, 2849, 326, 1337};
constexpr float kSoftcap = 15.0f;
constexpr float kOutGain = 0.70794578f;
constexpr int kSamplesPerFrame = 2940;
constexpr int kMaxFrames = 2000;

std::string lower(std::string s) {
    for (auto& c : s)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

}  // namespace

TtsRunConfig Zonos3Engine::default_config() const {
    TtsRunConfig cfg;
    cfg.sampling.temperature = 0.75f;
    cfg.sampling.top_k = 80;
    cfg.sampling.top_p = 0.69f;
    cfg.sampling.repeat_penalty = 2.4f;
    cfg.sampling.repeat_last_n = 96;
    cfg.sampling.do_sample = true;
    cfg.sampling.seed = 1234;
    cfg.voice = "Imogen_en-British_F_1";
    cfg.max_frames = 0;
    return cfg;
}

bool Zonos3Engine::load(const TtsPaths& paths, const TtsRunConfig& cfg, std::string* err) {
    auto fail = [&](const std::string& m) -> bool {
        if (err)
            *err = m;
        return false;
    };
    if (paths.model.empty() || paths.mmproj.empty())
        return fail("zonos3: --model (backbone GGUF) and --mmproj (codec GGUF) are required");

    // ---- backbone ----
    if (!bb_gguf_.load(paths.model))
        return fail("zonos3: failed to load backbone GGUF");
    if (!backbone_.load(bb_gguf_, err))
        return false;
    dim_ = backbone_.config().embedding_length;

    if (!tokenizer_.load_from_gguf(paths.model))
        return fail("zonos3: failed to load tokenizer from backbone GGUF");

    auto te = bb_gguf_.get_tensor("token_embd.weight");
    tok_embd_ = load_weight_f32(te);  // [n_token, dim] PyTorch layout
    if (tok_embd_.empty() || (int)tok_embd_.size() % dim_ != 0)
        return fail("zonos3: bad token_embd.weight");

    // ---- codec (mmproj) ----
    if (!mm_gguf_.load(paths.mmproj))
        return fail("zonos3: failed to load mmproj GGUF");
    if (!codec_.load(mm_gguf_, err))
        return false;

    auto hw = mm_gguf_.get_tensor("a.gen.code.head.weight");
    auto oe = mm_gguf_.get_tensor("a.gen.code.out_embd.weight");
    head_w_ = load_weight_f32(hw);    // [kVocab*kCB, dim]
    out_embd_ = load_weight_f32(oe);  // [kVocab*kCB, dim]
    if (head_w_.empty() || out_embd_.empty())
        return fail("zonos3: missing code head / embedding tensors");

    // ---- voice: voice.<name> F32 [dim, 1] ----
    std::vector<std::string> voices;
    for (const auto& n : mm_gguf_.tensor_names())
        if (n.rfind("voice.", 0) == 0)
            voices.push_back(n.substr(6));
    std::sort(voices.begin(), voices.end());
    if (voices.empty())
        return fail("zonos3: no voice embeddings in mmproj");

    const std::string want = cfg.voice.empty() ? "Imogen_en-British_F_1" : cfg.voice;
    std::string chosen = voices[0];
    for (const auto& v : voices)
        if (lower(v) == lower(want)) {
            chosen = v;
            break;
        }
    auto vt = mm_gguf_.get_tensor("voice." + chosen);
    voice_ = load_weight_f32(vt);
    if ((int)voice_.size() < dim_)
        return fail("zonos3: bad voice embedding");
    voice_.resize(dim_);

    // ---- condition token ids ----
    cond_ids_[0] = tokenizer_.token_to_id("<|loudness_unk|>");
    cond_ids_[1] = tokenizer_.token_to_id("<|fmax_unk|>");
    cond_ids_[2] = tokenizer_.token_to_id("<|speaking_rate_unk|>");

    // ---- pad embedding: sum of the pad-code row from all 10 codebooks ----
    pad_embd_.assign(dim_, 0.0f);
    int32_t prow[kCB];
    for (int cb = 0; cb < kCB; ++cb)
        prow[cb] = kPad;
    embed_row(prow, pad_embd_.data());

    // ---- sampling settings ----
    temp_ = cfg.sampling.do_sample ? cfg.sampling.temperature : 0.0f;
    top_k_ = cfg.sampling.top_k > 0 ? cfg.sampling.top_k : 80;
    top_p_ = cfg.sampling.top_p;
    rep_pen_ = cfg.sampling.repeat_penalty;
    rep_win_ = cfg.sampling.repeat_last_n;
    seed_ = cfg.sampling.seed;
    // Reference hard-codes top_k=80/top_p=0.69/rep_pen=2.4/rep_win=96; only
    // temperature is meant to be caller-adjustable. Keep the reference values
    // unless the caller explicitly changed them from the engine defaults.
    if (top_k_ != 80)
        top_k_ = 80;
    if (std::fabs(top_p_ - 0.69f) > 1e-6f)
        top_p_ = 0.69f;
    if (std::fabs(rep_pen_ - 2.4f) > 1e-3f)
        rep_pen_ = 2.4f;
    if (rep_win_ != 96)
        rep_win_ = 96;
    max_frames_ = cfg.max_frames > 0 ? cfg.max_frames : kMaxFrames;

    loaded_ = true;
    return true;
}

void Zonos3Engine::embed_row(const int32_t* codes, float* out) const {
    std::fill(out, out + dim_, 0.0f);
    for (int cb = 0; cb < kCB; ++cb) {
        int32_t c = codes[cb];
        if (c < 0)
            c = 0;
        if (c >= kVocab)
            c = kPad;
        const float* r = out_embd_.data() + (size_t)(c + cb * kVocab) * dim_;
        for (int i = 0; i < dim_; ++i)
            out[i] += r[i];
    }
}

int32_t Zonos3Engine::sample(const float* in, int cb) {
    std::vector<float> l(in, in + kVocab);
    l[kPad] = -INFINITY;

    constexpr int kRepCodebooks = 6;
    if (rep_pen_ != 1.0f && cb < kRepCodebooks) {
        const size_t n_rows = rows_.size() / kCB - kPrefill;
        const size_t n_win = std::min(n_rows, (size_t)std::max(rep_win_, 0));
        std::vector<bool> seen(kEOA, false);
        for (size_t f = kPrefill + n_rows - n_win; f < kPrefill + n_rows; ++f) {
            const int32_t c = rows_[f * kCB + (size_t)cb];
            if (c >= 0 && c < kEOA && !seen[(size_t)c]) {
                seen[(size_t)c] = true;
                l[c] = l[c] > 0.0f ? l[c] / rep_pen_ : l[c] * rep_pen_;
            }
        }
    }

    if (temp_ <= 0.0f)
        return (int32_t)(std::max_element(l.begin(), l.end()) - l.begin());
    for (auto& v : l)
        v /= temp_;

    float kth = -INFINITY;
    if (top_k_ > 0 && top_k_ < kVocab) {
        std::vector<float> tmp(l);
        std::nth_element(tmp.begin(), tmp.begin() + (top_k_ - 1), tmp.end(), std::greater<float>());
        kth = tmp[(size_t)top_k_ - 1];
    }
    std::vector<int32_t> idx;
    for (int32_t i = 0; i < kVocab; ++i)
        if (l[i] >= kth && l[i] > -INFINITY)
            idx.push_back(i);

    float lmax = -INFINITY;
    for (int32_t i : idx)
        lmax = std::max(lmax, l[i]);
    std::vector<double> p(idx.size());
    double sum = 0.0;
    for (size_t j = 0; j < idx.size(); ++j) {
        p[j] = std::exp((double)(l[idx[j]] - lmax));
        sum += p[j];
    }
    std::vector<size_t> ord(idx.size());
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return p[a] > p[b]; });
    if (top_p_ > 0.0f && top_p_ < 1.0f) {
        double before = 0.0;
        for (size_t j : ord) {
            const double pj = p[j];
            if (before > top_p_ * sum)
                p[j] = 0.0;
            before += pj;
        }
    }
    double kept = 0.0;
    for (double v : p)
        kept += v;
    double u = std::uniform_real_distribution<double>(0.0, kept)(rng_);
    for (size_t j = 0; j < p.size(); ++j) {
        u -= p[j];
        if (u <= 0.0 && p[j] > 0.0)
            return idx[j];
    }
    return idx[ord[0]];
}

bool Zonos3Engine::synthesize(const std::string& text, TtsResult* out, std::string* err) {
    if (!loaded_ || !out) {
        if (err)
            *err = "zonos3: not loaded";
        return false;
    }

    backbone_.reset();
    rng_.seed((uint32_t)seed_);

    // ---- text tokens (BOS + text + EOS) ----
    std::vector<int32_t> ids = tokenizer_.encode(text, true, true);
    if (ids.size() < 3) {
        if (err)
            *err = "zonos3: empty prompt";
        return false;
    }

    // ---- build prompt embedding rows ----
    std::vector<float> row(dim_);
    std::vector<float> hidden(dim_);
    auto forward = [&](const float* emb) -> bool {
        return backbone_.forward_row(emb, hidden.data(), err);
    };
    if (!forward(voice_.data()))
        return false;

    // reference: [voice] [<|loudness_unk|> <|fmax_unk|> <|speaking_rate_unk|>] [BOS text... EOS]
    // [silence]
    for (int c : cond_ids_) {
        if (c < 0 || (size_t)c * dim_ + dim_ > tok_embd_.size())
            continue;
        if (!forward(tok_embd_.data() + (size_t)c * dim_))
            return false;
    }
    for (int32_t id : ids) {
        if (id < 0 || (size_t)id * dim_ + dim_ > tok_embd_.size())
            continue;
        if (!forward(tok_embd_.data() + (size_t)id * dim_))
            return false;
    }

    // ---- delayed codec silence rows ----
    rows_.clear();
    for (int k = 0; k < kPrefill; ++k) {
        int32_t srow[kCB];
        for (int cb = 0; cb < kCB; ++cb)
            srow[cb] = (cb <= k) ? kSilence[cb] : kPad;
        embed_row(srow, row.data());
        rows_.insert(rows_.end(), srow, srow + kCB);
        if (!forward(row.data()))
            return false;
    }

    // ---- generation ----
    std::vector<float> logits((size_t)kVocab * kCB);
    int step = 0, eos_row = -1, countdown = 0;
    for (;;) {
        for (int o = 0; o < (int)logits.size(); ++o) {
            float s = 0.0f;
            const float* w = head_w_.data() + (size_t)o * dim_;
            for (int i = 0; i < dim_; ++i)
                s += w[i] * hidden[i];
            logits[o] = kSoftcap * std::tanh(s / kSoftcap);
        }

        int32_t frame[kCB];
        for (int cb = 0; cb < kCB; ++cb)
            frame[cb] = sample(logits.data() + (size_t)cb * kVocab, cb);

        const int r = kPrefill + step;
        for (int cb = r + 1; cb < kCB; ++cb)
            frame[cb] = kPad;
        rows_.insert(rows_.end(), frame, frame + kCB);
        ++step;

        int max_eoa = -1;
        for (int cb = 0; cb < kCB; ++cb)
            if (frame[cb] == kEOA)
                max_eoa = cb;
        if (eos_row < 0 && max_eoa >= 0) {
            eos_row = std::max(0, r - max_eoa);
            countdown = kCB + 1;
        }
        if ((countdown > 0 && --countdown == 0) || step >= max_frames_)
            break;

        embed_row(frame, row.data());
        if (!forward(row.data()))
            return false;
    }

    // ---- extract frames (codebook j of frame f is in row f+j) ----
    size_t n_rows = rows_.size() / kCB;
    size_t n_ready = n_rows >= kCB ? n_rows - (kCB - 1) : 0;
    if (eos_row >= 0)
        n_ready = std::min(n_ready, (size_t)eos_row);

    std::vector<int32_t> codes(n_ready * kCB);
    for (size_t f = 0; f < n_ready; ++f)
        for (int cb = 0; cb < kCB; ++cb) {
            int32_t c = rows_[(f + cb) * kCB + cb];
            codes[f * kCB + cb] = std::clamp(c, 0, kEOA - 1);
        }

    // ---- decode ----
    std::vector<float> wav;
    if (!codec_.decode(codes.data(), (int)n_ready, &wav, err))
        return false;

    // drop the 3 silence frames, apply output gain + soft limiter
    const float knee = std::pow(10.0f, -1.0f / 20.0f);
    const size_t skip = (size_t)kPrefill * kSamplesPerFrame;
    out->samples.clear();
    for (size_t i = skip; i < wav.size(); ++i) {
        float x = wav[i] * kOutGain;
        float a = std::fabs(x);
        out->samples.push_back(
            a <= knee
                ? x
                : std::copysign(knee + (1.0f - knee) * std::tanh((a - knee) / (1.0f - knee)), x));
    }
    out->sample_rate = 44100;
    out->frames = (int)n_ready;
    out->tokens = (int)n_ready;
    tts_finalize_result(out);
    return true;
}

bool Zonos3Engine::decode_codes_file(const std::string& path, TtsResult* out, std::string* err) {
    if (!loaded_ || !out) {
        if (err)
            *err = "zonos3: not loaded";
        return false;
    }
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) {
        if (err)
            *err = "zonos3: cannot open codes file";
        return false;
    }
    std::vector<int32_t> codes;
    int32_t v;
    while (fread(&v, 4, 1, f) == 1)
        codes.push_back(v);
    fclose(f);
    if (codes.empty() || codes.size() % kCB != 0) {
        if (err)
            *err = "zonos3: codes file must be a multiple of 10 int32";
        return false;
    }
    std::vector<float> wav;
    if (!codec_.decode(codes.data(), (int)(codes.size() / kCB), &wav, err))
        return false;
    out->samples = std::move(wav);
    out->sample_rate = 44100;
    out->frames = (int)(codes.size() / kCB);
    tts_finalize_result(out);
    return true;
}

}  // namespace zonos3
}  // namespace tts
}  // namespace forge
