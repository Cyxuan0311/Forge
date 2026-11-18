#pragma once

// ============================================================================
// Zonos3Engine — end-to-end ZONOS3-Mini TTS (text -> 10 codebook codes -> PCM).
//
// STATUS: WORK IN PROGRESS — NOT GOLDEN-VERIFIED. The GPT-2/SuperBPE
// tokenizer and ZAC vocoder are golden-exact. The backbone now reproduces
// ggml's quantized-matmul semantics (Q8_0/Q5_K/Q6_K activation re-quantization
// and dot reduction order), fast exp, and the structural fixes, making layers
// 0-2 and the GDN state bit-exact and the prompt hidden states corr 0.9988+.
// A residual ~1e-3 drift at the global-attention/MoE layers still compounds,
// so sampled codes diverge from the golden sequence. Do not use for production
// audio; feed golden codes via decode_codes_file. See the integration plan.
//
// Composition only: the backbone numerics live in Zonos3Backbone, the vocoder
// in ZacCodec. This class owns the GPT-2/SuperBPE tokenizer, builds the prompt
// (voice row + 3 condition rows + text + delayed silence rows), runs the
// codebook-head sampler with the reference delay pattern, and decodes the
// emitted codes with ZacCodec.
// ============================================================================

#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "forge/gguf_model.h"
#include "forge/tokenizer.h"
#include "forge/tts/tts_engine.h"
#include "forge/tts/zonos3/zac_codec.h"
#include "forge/tts/zonos3/zonos3_backbone.h"

namespace forge {
namespace tts {
namespace zonos3 {

class Zonos3Engine : public TtsEngine {
public:
    const char* name() const override { return "zonos3"; }
    TtsRunConfig default_config() const override;

    bool load(const TtsPaths& paths, const TtsRunConfig& cfg,
              std::string* err = nullptr) override;
    bool synthesize(const std::string& text, TtsResult* out,
                    std::string* err = nullptr) override;

    // Decode a raw [T,10] int32 code file with the golden-verified codec.
    bool decode_codes_file(const std::string& path, TtsResult* out,
                           std::string* err = nullptr) override;

private:
    // sample one codebook from 4098 logits (exact reference sampler)
    int32_t sample(const float* logits, int cb);

    // sum of the 10 codebook embedding rows for `codes` (cb-th row = code + cb*4098)
    void embed_row(const int32_t* codes, float* out) const;

    GgufModel bb_gguf_;
    Zonos3Backbone backbone_;
    Tokenizer tokenizer_;
    std::vector<float> tok_embd_;   // [n_token, dim] FP32
    int dim_ = 1024;

    GgufModel mm_gguf_;
    ZacCodec codec_;
    std::vector<float> head_w_;     // [40980, dim] code head
    std::vector<float> out_embd_;   // [40980, dim] code embeddings
    std::vector<float> voice_;      // [dim] selected built-in voice
    std::vector<float> pad_embd_;   // [dim] sum of the 10 pad-code embeddings
    int cond_ids_[3] = {0, 0, 0};

    // sampling settings (reference defaults unless overridden)
    float temp_ = 0.75f, top_p_ = 0.69f, rep_pen_ = 2.4f;
    int top_k_ = 80, rep_win_ = 96;
    uint64_t seed_ = 1234;
    int max_frames_ = 2000;

    std::mt19937 rng_;
    std::vector<int32_t> rows_;  // generated code rows [T,10], includes 3 silence prefill rows

    bool loaded_ = false;
};

}  // namespace zonos3
}  // namespace tts
}  // namespace forge
