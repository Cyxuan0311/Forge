#include "forge/tts/s2pro/s2pro_engine.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>

namespace forge {
namespace tts {
namespace s2pro {

namespace {
// newline token id for Qwen3 BPE
const int32_t kNewline = 198;
}  // namespace

TtsRunConfig S2ProEngine::default_config() const {
    TtsRunConfig c;
    c.sampling.temperature = 0.8f;
    c.sampling.top_k = 30;
    c.sampling.top_p = 0.8f;
    c.sampling.do_sample = true;
    c.sampling.seed = 1234;
    c.max_frames = 0;
    return c;
}

bool S2ProEngine::load(const TtsPaths& paths, const TtsRunConfig& cfg, std::string* err) {
    if (paths.model.empty()) {
        if (err)
            *err = "s2pro: --model (GGUF) is required";
        return false;
    }
    if (cfg.tokenizer_path.empty()) {
        if (err)
            *err =
                "s2pro: --tokenizer <tokenizer.json> is required (this model has no tokenizer in "
                "its GGUF)";
        return false;
    }
    if (!gguf_.load(paths.model)) {
        if (err)
            *err = "s2pro: failed to load model GGUF";
        return false;
    }
    cfg_ = S2ProConfig::from(gguf_);

    // Codec decode (--codes) needs only the RVQ weights; defer the heavy AR
    // stack (several GB of dequantized FP32) until text synthesis is requested.
    if (!codec_.load(gguf_, cfg_, err))
        return false;

    if (!tokenizer_.load(cfg.tokenizer_path, err))
        return false;
    // align tokenizer special ids with model config
    tokenizer_.config().semantic_begin_id = cfg_.semantic_begin_id;
    tokenizer_.config().semantic_end_id = cfg_.semantic_end_id;
    tokenizer_.config().num_codebooks = cfg_.num_codebooks;
    tokenizer_.config().codebook_size = cfg_.codebook_size;
    tokenizer_.config().vocab_size = cfg_.vocab_size;

    // Choose backbone device: GPU by default when compiled with CUDA, unless
    // --family-opt s2pro.device=cpu forces the CPU reference path.
    use_gpu_ = false;
    {
        auto it = cfg.family_options.find("s2pro.device");
        bool force_cpu = (it != cfg.family_options.end() && it->second == "cpu");
#ifdef USE_CUDA
        if (!force_cpu) {
            std::string gpu_err;
            if (backbone_gpu_.load(gguf_, cfg_, &gpu_err)) {
                use_gpu_ = true;
                std::string cg_err;
                if (!codec_gpu_.load(gguf_, cfg_, &cg_err)) {
                    std::fprintf(stderr, "[s2pro] GPU codec unavailable (%s), using CPU codec\n",
                                 cg_err.c_str());
                    use_gpu_codec_ = false;
                } else {
                    use_gpu_codec_ = true;
                    std::fprintf(stderr, "[s2pro] GPU backbone + codec enabled\n");
                }
            } else {
                std::fprintf(stderr, "[s2pro] GPU backbone unavailable (%s), falling back to CPU\n",
                             gpu_err.c_str());
            }
        }
#else
        (void)force_cpu;
#endif
    }

    temp_ = cfg.sampling.do_sample ? cfg.sampling.temperature : 0.0f;
    top_k_ = cfg.sampling.top_k > 0 ? cfg.sampling.top_k : 30;
    top_p_ = cfg.sampling.top_p > 0.0f && cfg.sampling.top_p < 1.0f ? cfg.sampling.top_p : 0.8f;
    seed_ = cfg.sampling.seed;
    max_frames_ = cfg.max_frames > 0 ? cfg.max_frames : 1024;
    rng_.seed((uint32_t)seed_);
    loaded_ = true;
    return true;
}

int32_t S2ProEngine::sample(const float* logits, int n, bool greedy) {
    if (n <= 0)
        return 0;
    if (greedy || temp_ <= 0.0f) {
        int best = 0;
        for (int i = 1; i < n; ++i)
            if (logits[i] > logits[best])
                best = i;
        return best;
    }
    std::vector<std::pair<float, int>> items(n);
    for (int i = 0; i < n; ++i)
        items[i] = {logits[i], i};
    std::sort(items.begin(), items.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });
    int k = top_k_ > 0 ? std::min(top_k_, n) : n;
    float mx = items[0].first;
    std::vector<float> probs(k);
    double sum = 0.0;
    for (int i = 0; i < k; ++i) {
        probs[i] = std::exp((items[i].first - mx) / temp_);
        sum += probs[i];
    }
    // top-p
    if (top_p_ < 1.0f && sum > 0.0) {
        double cum = 0.0;
        for (int i = 0; i < k; ++i) {
            cum += probs[i] / sum;
            if (cum > top_p_) {
                probs[i] = 0.0f;
            }
        }
        sum = 0.0;
        for (float p : probs)
            sum += p;
    }
    if (sum <= 0.0)
        return items[0].second;
    for (float& p : probs)
        p = (float)(p / sum);
    std::discrete_distribution<int> dist(probs.begin(), probs.end());
    return items[dist(rng_)].second;
}

void S2ProEngine::buildPrompt(const std::string& text, std::vector<int32_t>& flat,
                              int& n_tokens) const {
    int cb_dim = cfg_.num_codebooks + 1;
    std::vector<int32_t> sys;
    auto app = [&](const std::vector<int32_t>& v) { sys.insert(sys.end(), v.begin(), v.end()); };
    auto enc = [&](const std::string& s) { return tokenizer_.encode(s); };
    int im_end = tokenizer_.config().im_end_id;
    int voice = tokenizer_.config().voice_id;

    app(enc("<|im_start|>system"));
    app({kNewline});
    app(enc("convert the provided text to speech"));
    app({im_end});
    app({kNewline});
    app(enc("<|im_start|>user"));
    app({kNewline});
    app(enc(text));
    app({im_end});
    app({kNewline});
    app(enc("<|im_start|>assistant"));
    app({kNewline});
    app({voice});

    n_tokens = (int)sys.size();
    flat.assign((size_t)cb_dim * n_tokens, 0);
    for (int i = 0; i < n_tokens; ++i)
        flat[i] = sys[i];  // row 0 = main token
}

bool S2ProEngine::synthesize(const std::string& text, TtsResult* out, std::string* err) {
    if (!loaded_ || !out) {
        if (err)
            *err = "s2pro: not loaded";
        return false;
    }
    if (!backbone_loaded_ && !use_gpu_) {
        if (!backbone_.load(gguf_, cfg_, err))
            return false;
        backbone_loaded_ = true;
    }
    auto bb_reset = [&]() {
        if (use_gpu_)
            backbone_gpu_.reset();
        else
            backbone_.reset();
    };
    auto bb_prefill = [&](const int32_t* f, int n, std::vector<float>& h, std::vector<float>& l) {
        return use_gpu_ ? backbone_gpu_.prefill(f, n, h, l, err)
                        : backbone_.prefill(f, n, h, l, err);
    };
    auto bb_step = [&](const int32_t* f, std::vector<float>& h, std::vector<float>& l) {
        return use_gpu_ ? backbone_gpu_.step(f, h, l, err) : backbone_.step(f, h, l, err);
    };
    auto bb_fast = [&](const std::vector<float>& h, const int32_t* p, int n,
                       std::vector<float>& l) {
        return use_gpu_ ? backbone_gpu_.fast_decode(h, p, n, l, err)
                        : backbone_.fast_decode(h, p, n, l, err);
    };
    bb_reset();
    rng_.seed((uint32_t)seed_);

    std::vector<int32_t> flat;
    int n_prompt = 0;
    buildPrompt(text, flat, n_prompt);

    std::vector<float> hidden, logits;
    if (!bb_prefill(flat.data(), n_prompt, hidden, logits))
        return false;

    int cb_dim = cfg_.num_codebooks + 1;
    int ncb = cfg_.num_codebooks;
    int sem_begin = cfg_.semantic_begin_id, sem_end = cfg_.semantic_end_id;
    int im_end = tokenizer_.config().im_end_id;

    std::vector<float> sem_mask(cfg_.vocab_size, -1e30f);
    for (int i = sem_begin; i <= sem_end && i < cfg_.vocab_size; ++i)
        sem_mask[i] = 0.0f;
    if (im_end >= 0 && im_end < cfg_.vocab_size)
        sem_mask[im_end] = 0.0f;
    auto mask_sample = [&](const std::vector<float>& lg, bool block_end) {
        std::vector<float> b(cfg_.vocab_size);
        for (int i = 0; i < cfg_.vocab_size; ++i)
            b[i] = lg[i] + sem_mask[i];
        if (block_end && im_end >= 0 && im_end < cfg_.vocab_size)
            b[im_end] = -1e30f;
        return sample(b.data(), cfg_.vocab_size, temp_ <= 0.0f);
    };

    int32_t main_token = mask_sample(logits, false);
    std::vector<int32_t> codes((size_t)ncb * max_frames_, 0);
    int n_frames = 0;
    int step = 0;
    std::vector<int32_t> ras_window;
    const int ras_size = 10;

    while (main_token != im_end && step < max_frames_) {
        if (!ras_window.empty() &&
            std::find(ras_window.begin(), ras_window.end(), main_token) != ras_window.end() &&
            main_token >= sem_begin && main_token <= sem_end) {
            main_token = mask_sample(logits, false);  // high-temp RAS simplified
        }
        ras_window.push_back(main_token);
        if ((int)ras_window.size() > ras_size)
            ras_window.erase(ras_window.begin());

        int sem_code = main_token - sem_begin;
        if (sem_code < 0)
            sem_code = 0;
        if (sem_code >= cfg_.codebook_size)
            sem_code = cfg_.codebook_size - 1;
        std::vector<int32_t> cb(ncb, 0);
        cb[0] = sem_code;
        for (int b = 1; b < ncb; ++b) {
            std::vector<float> fl;
            if (!bb_fast(hidden, cb.data(), b, fl))
                return false;
            cb[b] = sample(fl.data(), (int)fl.size(), temp_ <= 0.0f);
        }
        for (int b = 0; b < ncb; ++b)
            codes[(size_t)b * max_frames_ + step] = cb[b];
        ++n_frames;

        std::vector<int32_t> next(cb_dim);
        next[0] = main_token;
        for (int b = 0; b < ncb; ++b)
            next[b + 1] = cb[b];
        if (!bb_step(next.data(), hidden, logits))
            return false;
        ++step;
        main_token = mask_sample(logits, false);
    }

    // compact to [frames][ncb] codebook-major for codec
    std::vector<int32_t> compact((size_t)ncb * n_frames);
    for (int b = 0; b < ncb; ++b)
        for (int t = 0; t < n_frames; ++t)
            compact[(size_t)b * n_frames + t] = codes[(size_t)b * max_frames_ + t];

    auto codec_decode = [&](const int32_t* c, int nf, std::vector<float>* a) {
        return use_gpu_codec_ ? codec_gpu_.decode(c, nf, a, err) : codec_.decode(c, nf, a, err);
    };
    std::vector<float> audio;
    if (!codec_decode(compact.data(), n_frames, &audio))
        return false;
    out->samples = std::move(audio);
    out->sample_rate = codec_.sample_rate();
    out->frames = n_frames;
    out->tokens = n_prompt + n_frames;
    tts_finalize_result(out);
    return true;
}

bool S2ProEngine::decode_codes_file(const std::string& path, TtsResult* out, std::string* err) {
    if (!loaded_) {
        if (err)
            *err = "s2pro: not loaded";
        return false;
    }
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        if (err)
            *err = "s2pro: cannot open codes file";
        return false;
    }
    std::fseek(f, 0, SEEK_END);
    long bytes = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    int ncb = cfg_.num_codebooks;
    int nf = (int)(bytes / sizeof(int32_t) / ncb);
    std::vector<int32_t> codes((size_t)ncb * nf);
    if (std::fread(codes.data(), sizeof(int32_t), codes.size(), f) != codes.size()) {
        std::fclose(f);
        return false;
    }
    std::fclose(f);
    auto codec_decode = [&](const int32_t* c, int nf, std::vector<float>* a) {
        return use_gpu_codec_ ? codec_gpu_.decode(c, nf, a, err) : codec_.decode(c, nf, a, err);
    };
    std::vector<float> audio;
    if (!codec_decode(codes.data(), nf, &audio))
        return false;
    out->samples = std::move(audio);
    out->sample_rate = codec_.sample_rate();
    out->frames = nf;
    tts_finalize_result(out);
    return true;
}

}  // namespace s2pro
}  // namespace tts
}  // namespace forge
