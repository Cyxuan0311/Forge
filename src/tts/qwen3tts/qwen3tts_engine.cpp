// ============================================================================
// qwen3tts engine implementation (see qwen3tts_engine.h).
//
// All backbone plumbing (model/context/engine, KV + graph config, logits and
// hidden-state readback) lives in TtsBackbone; this file is the family glue:
// prompt composition, the codec-only LM head mask and the frame loop.
// ============================================================================

#include "forge/tts/qwen3tts/qwen3tts_engine.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

#include "forge/logger.h"
#include "forge/model.h"
#include "forge/model_loader.h"
#include "forge/operator_matmul.h"
#include "forge/sampler.h"
#include "forge/tensor.h"
#include "forge/tokenizer.h"
#include "forge/tts/tts_backbone.h"
#include "forge/tts/tts_codec.h"

namespace forge {

namespace {

// Absolute token ids for the qwen3-tts vocab extension (codec_base = 151936).
constexpr int32_t kTtsPad = 151671;
constexpr int32_t kTtsTextBos = 151672;
constexpr int32_t kTtsTextEod = 151673;
constexpr int32_t kCodecBase = 151936;
constexpr int32_t kCodecPad = kCodecBase + 2148;
constexpr int32_t kCodecBos = kCodecBase + 2149;
constexpr int32_t kCodecEos = kCodecBase + 2150;
constexpr int32_t kCodecThink = kCodecBase + 2154;
constexpr int32_t kCodecThinkBos = kCodecBase + 2156;
constexpr int32_t kCodecThinkEos = kCodecBase + 2157;

constexpr int kDefaultMaxFrames = 768;  // ~61 s at 12.5 Hz

}  // namespace

// ----------------------------------------------------------------------------

struct Qwen3TtsEngine::Impl {
    TtsRunConfig cfg;
    TtsBackbone backbone;
    tts::TtsCodec codec;

    TensorPtr embd_table;  // [V, H] token embedding (dequantized if needed)
    int vocab = 0;
    int hidden = 0;
    // The codec LM head covers only the last `head_rows` vocab entries, so the
    // sampled index is relative to codec_base.
    int codec_base = 0;
    std::vector<char> codec_allow;  // per-relative-id sampling mask (1 = allowed)

    bool loaded = false;

    int resolve_special(const std::string& token, int32_t fallback) {
        int32_t id = backbone.tokenizer().token_to_id(token);
        return id >= 0 ? id : fallback;
    }

    // One forward of n rows; samples a token (honouring the codec-only head
    // mask) and fills h_state with the last position's post-norm hidden state.
    bool forward_and_sample(const float* rows, int n_rows, int64_t start_pos, Sampler& sampler,
                            int* token_out, std::vector<float>* h_state_out,
                            std::vector<float>* logits_out, std::string* err) {
        std::vector<float> lg;
        if (!backbone.forward_embeddings(rows, n_rows, start_pos, &lg, h_state_out, err)) {
            return false;
        }
        if (logits_out)
            *logits_out = lg;

        // Honour the checkpoint's suppress list (everything outside the codec
        // range plus the control tokens): without it the sampler can land on a
        // non-code id and the frame loop has to bail out. Ids are vocab-absolute
        // in the metadata, relative to codec_base in this logits row.
        if (codec_allow.empty()) {
            codec_allow.assign(lg.size(), 1);
            for (int32_t id : backbone.model().config().suppress_tokens) {
                int rel = id - codec_base;
                if (rel >= 0 && rel < (int)lg.size())
                    codec_allow[rel] = 0;
            }
        }
        const int v = (int)lg.size();
        for (int i = 0; i < v; ++i) {
            if (!codec_allow[i])
                lg[i] = -INFINITY;
        }

        const int tok = sampler.sample_ptr(lg.data(), v);
        sampler.add_token_to_history(tok);
        *token_out = tok;
        return true;
    }
};

// ----------------------------------------------------------------------------

Qwen3TtsEngine::Qwen3TtsEngine() : impl_(new Impl) {}
Qwen3TtsEngine::~Qwen3TtsEngine() = default;

TtsRunConfig Qwen3TtsEngine::default_config() const {
    TtsRunConfig cfg;
    // Sampling defaults follow the checkpoint's GGUF sampling metadata
    // (temp 0.9 / top_k 50 / top_p 1.0 / rep 1.05 / last_n 64).
    cfg.sampling.temperature = 0.9f;
    cfg.sampling.top_k = 50;
    cfg.sampling.top_p = 1.0f;
    cfg.sampling.repeat_penalty = 1.05f;
    cfg.sampling.repeat_last_n = 64;
    cfg.sampling.seed = 1234;

    // The codec projector always runs on the host, and the backbone path keeps
    // its graph off: the per-step rows the codec composes are cheap relative to
    // the small backbone, so capture buys little here.
    cfg.backbone.n_gpu_layers = 0;
    cfg.backbone.kv_max_seq_len = 2048;
    cfg.backbone.use_cuda_graph = false;

    cfg.language = "chinese";
    cfg.speaker = "vivian";  // checkpoint's default custom voice
    cfg.max_frames = kDefaultMaxFrames;
    return cfg;
}

bool Qwen3TtsEngine::load(const TtsPaths& paths, const TtsRunConfig& cfg, std::string* err) {
    auto fail = [&](const std::string& m) {
        if (err)
            *err = m;
        LOG_ERROR(m);
        return false;
    };

    impl_->cfg = cfg;
    if (impl_->cfg.max_frames <= 0)
        impl_->cfg.max_frames = kDefaultMaxFrames;
    if (impl_->cfg.language.empty())
        impl_->cfg.language = "chinese";

    if (paths.model.empty())
        return fail("qwen3tts: --model (backbone GGUF) is required");
    if (paths.mmproj.empty()) {
        return fail("qwen3tts: --mmproj (codec GGUF) is required (or pass --snac for Orpheus)");
    }

    if (!impl_->backbone.load(paths.model, backbone_options_from(impl_->cfg.backbone), err)) {
        return false;
    }
    impl_->vocab = impl_->backbone.vocab();
    impl_->hidden = impl_->backbone.hidden();

    // Token embedding table (shared with the model's own tensor when not
    // quantized; dequantized lazily here when it is).
    TensorPtr emb = impl_->backbone.model().weights().get("token_embedding");
    if (!emb)
        return fail("qwen3tts: backbone has no token_embedding");
    if (emb->dtype() != DataType::FP32 && emb->dtype() != DataType::BF16 &&
        emb->dtype() != DataType::FP16) {
        emb = ops::dequantize_weight(emb);
        if (!emb)
            return fail("qwen3tts: cannot dequantize token embedding");
    }
    if (emb->shape().size() != 2)
        return fail("qwen3tts: token_embedding is not 2D");
    impl_->embd_table = emb;

    {
        // Codec-only LM head -> sampled ids are relative to the head's first row.
        TensorPtr out_w = impl_->backbone.model().weights().get("output_weight");
        const int head_rows =
            (out_w && out_w->shape().size() == 2) ? (int)out_w->shape()[0] : impl_->vocab;
        impl_->codec_base = impl_->vocab - head_rows;
        LOG_INFO("qwen3tts: vocab=" + std::to_string(impl_->vocab) + " head_rows=" +
                 std::to_string(head_rows) + " codec_base=" + std::to_string(impl_->codec_base));
    }

    // Codec from the mmproj GGUF (all weights copied to host FP32 buffers, so
    // the loader can be closed right after).
    auto loader = ModelLoaderRegistry::instance().create_loader(paths.mmproj);
    if (!loader || !loader->load(paths.mmproj)) {
        return fail("qwen3tts: failed to open mmproj " + paths.mmproj);
    }
    std::string cerr;
    if (!impl_->codec.load(*loader, &cerr)) {
        loader->close();
        return fail("qwen3tts: codec load failed: " + cerr);
    }
    loader->close();

    impl_->loaded = true;
    return true;
}

bool Qwen3TtsEngine::synthesize(const std::string& text, TtsResult* out, std::string* err) {
    auto fail = [&](const std::string& m) {
        if (err)
            *err = m;
        LOG_ERROR(m);
        return false;
    };
    if (!impl_->loaded)
        return fail("qwen3tts: not loaded");
    if (out)
        *out = TtsResult{};

    const int H = impl_->hidden;
    const auto& ccodec = impl_->codec.config();

    // ---- Resolve special ids ------------------------------------------------
    const int32_t lang_id = impl_->resolve_special(
        "<|codec_language_" + impl_->cfg.language + "|>",
        impl_->cfg.language == "english" ? kCodecBase + 2050 : kCodecBase + 2055);
    int32_t spk_id = -1;
    if (!impl_->cfg.speaker.empty()) {
        spk_id = impl_->backbone.tokenizer().token_to_id("<|spk_" + impl_->cfg.speaker + "|>");
        if (spk_id < 0) {
            return fail("qwen3tts: unknown speaker '" + impl_->cfg.speaker + "' (no <|spk_" +
                        impl_->cfg.speaker + "|> in vocab)");
        }
    }

    // ---- Tokenize -----------------------------------------------------------
    const std::string prompt =
        "<|im_start|>assistant\n" + text + "<|im_end|>\n<|im_start|>assistant\n";
    // parse_special=true so <|im_start|> etc. become single ids.
    std::vector<int32_t> ids = impl_->backbone.tokenizer().encode(
        prompt, /*add_bos=*/false, /*add_eos=*/false, /*add_dummy_prefix=*/false,
        /*parse_special=*/true);
    if (ids.size() < 9) {
        return fail("qwen3tts: prompt tokenized to too few tokens (" + std::to_string(ids.size()) +
                    ")");
    }
    // ids layout: [0..2] role, [3..n-5] body, [n-5..n) trailing template.
    if (getenv("FORGE_TTS_DEBUG_IDS")) {
        std::string s = "qwen3tts ids:";
        for (int32_t id : ids)
            s += " " + std::to_string(id);
        fprintf(stderr, "%s\n", s.c_str());
    }
    const int32_t* body = ids.data() + 3;
    const int n_body = (int)ids.size() - 3 - 5;

    // ---- Build prefill embedding rows ---------------------------------------
    std::vector<float> emb_flat;
    auto add_row = [&](int32_t a, int32_t b) {
        const size_t base = emb_flat.size();
        emb_flat.resize(base + (size_t)H);
        float* dst = emb_flat.data() + base;
        TtsBackbone::read_row(impl_->embd_table, a, H, dst);
        if (b >= 0) {
            std::vector<float> tmp(H);
            TtsBackbone::read_row(impl_->embd_table, b, H, tmp.data());
            for (int i = 0; i < H; ++i)
                dst[i] += tmp[i];
        }
    };

    for (int k = 0; k < 3; ++k)
        add_row(ids[k], -1);
    add_row(kTtsPad, kCodecThink);
    add_row(kTtsPad, kCodecThinkBos);
    add_row(kTtsPad, lang_id);
    add_row(kTtsPad, kCodecThinkEos);
    if (spk_id >= 0)
        add_row(kTtsPad, spk_id);
    add_row(kTtsTextBos, kCodecPad);
    for (int k = 0; k < n_body; ++k)
        add_row(body[k], kCodecPad);
    add_row(kTtsTextEod, kCodecPad);
    add_row(kTtsPad, kCodecBos);

    const int n_rows = (int)(emb_flat.size() / H);

    // ---- Prefill + first codec_0 sample -------------------------------------
    SamplerConfig scfg;
    scfg.temperature = impl_->cfg.sampling.temperature;
    scfg.top_k = impl_->cfg.sampling.top_k;
    scfg.top_p = impl_->cfg.sampling.top_p;
    scfg.repeat_penalty = impl_->cfg.sampling.repeat_penalty;
    scfg.repeat_last_n = impl_->cfg.sampling.repeat_last_n;
    scfg.do_sample = impl_->cfg.sampling.do_sample;
    scfg.seed = impl_->cfg.sampling.seed;
    Sampler sampler(scfg);

    impl_->backbone.reset();

    TtsResult res;
    auto t0 = std::chrono::high_resolution_clock::now();

    int c0 = -1;
    std::vector<float> h_state;
    std::vector<float> last_logits;
    if (!impl_->forward_and_sample(emb_flat.data(), n_rows, /*start_pos=*/0, sampler, &c0, &h_state,
                                   &last_logits, err)) {
        return false;
    }
    if (getenv("FORGE_TTS_DUMP_H")) {
        if (FILE* df = fopen("/tmp/forge_prompt.bin", "wb")) {
            const int32_t hdr[2] = {n_rows, H};
            fwrite(hdr, 4, 2, df);
            fwrite(emb_flat.data(), sizeof(float), emb_flat.size(), df);
            fclose(df);
        }
        if (FILE* df = fopen("/tmp/forge_h0.bin", "wb")) {
            const uint32_t ne = (uint32_t)H;
            fwrite(&ne, 4, 1, df);
            fwrite(h_state.data(), sizeof(float), H, df);
            fclose(df);
        }
    }
    if (getenv("FORGE_TTS_DUMP_LOGITS") && !last_logits.empty()) {
        if (FILE* df = fopen("/tmp/forge_logits.bin", "wb")) {
            const int32_t hdr[2] = {0, (int32_t)last_logits.size()};
            fwrite(hdr, 4, 2, df);
            fwrite(last_logits.data(), sizeof(float), last_logits.size(), df);
            fclose(df);
        }
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    res.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.prefill_rows = n_rows;

    // ---- Frame loop ---------------------------------------------------------
    std::vector<float> wav;
    std::vector<int> codes(16);
    std::vector<float> out_embd(H);
    std::vector<float> next_row(H);
    std::vector<float> pad_row(H);
    TtsBackbone::read_row(impl_->embd_table, kTtsPad, H, pad_row.data());

    int64_t pos = n_rows;
    auto t2 = t1;
    // The backbone LM head covers only the codec range (3072 rows): sampled ids
    // are ALREADY relative (0..2047 codes, 2148+ control tokens).
    const int rel_eos = kCodecEos - kCodecBase;  // 2150
    while ((int)res.frames < impl_->cfg.max_frames) {
        if ((int)res.frames < 12 || res.frames % 50 == 0) {
            LOG_DEBUG("frame " + std::to_string(res.frames) + " c0=" + std::to_string(c0));
        }
        if (c0 == rel_eos || c0 == impl_->backbone.tokenizer().eos_token_id() - kCodecBase)
            break;
        if (c0 < 0 || c0 >= ccodec.codebook_size) {
            LOG_WARN("qwen3tts: sampled control/non-code token " + std::to_string(c0) +
                     "; stopping early");
            break;
        }

        impl_->codec.gen_codes(h_state.data(), c0, codes.data(), out_embd.data());
        impl_->codec.push_frame(codes.data(), wav);

        // Feed back: text channel stays at tts_pad, codec channel is the
        // frame's sum-of-codebook-embeddings.
        for (int i = 0; i < H; ++i)
            next_row[i] = pad_row[i] + out_embd[i];

        if (!impl_->forward_and_sample(next_row.data(), 1, pos, sampler, &c0, &h_state,
                                       &last_logits, err)) {
            return false;
        }
        ++pos;
        ++res.frames;
    }
    impl_->codec.flush(wav);
    auto t3 = std::chrono::high_resolution_clock::now();

    res.decode_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    res.tokens = res.frames;  // one backbone token per frame
    res.sample_rate = ccodec.sample_rate;
    res.samples = std::move(wav);
    tts_finalize_result(&res);

    if (out)
        *out = std::move(res);
    return true;
}

bool Qwen3TtsEngine::decode_codes_file(const std::string& path, TtsResult* out, std::string* err) {
    if (!impl_->loaded) {
        if (err)
            *err = "qwen3tts: not loaded";
        return false;
    }
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) {
        if (err)
            *err = "qwen3tts: cannot open codes file " + path;
        return false;
    }
    std::vector<int32_t> all;
    int32_t tmp;
    while (fread(&tmp, 4, 1, f) == 1)
        all.push_back(tmp);
    fclose(f);
    if (all.empty() || all.size() % 16 != 0) {
        if (err)
            *err = "qwen3tts: codes file must hold 16 int32 per frame: " + path;
        return false;
    }

    const auto t0 = std::chrono::high_resolution_clock::now();
    std::vector<float> wav;
    const size_t n_frames = all.size() / 16;
    for (size_t i = 0; i < n_frames; ++i) {
        impl_->codec.push_frame(all.data() + i * 16, wav);
    }
    impl_->codec.flush(wav);
    const auto t1 = std::chrono::high_resolution_clock::now();

    TtsResult res;
    res.sample_rate = impl_->codec.config().sample_rate;
    res.samples = std::move(wav);
    res.frames = (int)n_frames;
    res.tokens = (int)n_frames;
    res.codec_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    tts_finalize_result(&res);
    if (out)
        *out = std::move(res);
    LOG_INFO("qwen3tts: codec replay of " + std::to_string(n_frames) + " frames");
    return true;
}

}  // namespace forge
