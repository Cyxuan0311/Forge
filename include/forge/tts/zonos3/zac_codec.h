#pragma once

// ============================================================================
// ZAC-1 codec decoder for ZONOS3-Mini (mtmd_graph_zonos3_gen::build_gen_wav).
// 10 codebook frames -> multi-resolution iSTFT spectra -> 44.1 kHz PCM.
// Self-contained FP32 implementation mirroring llama.cpp's ggml graph.
//
// STATUS: STRUCTURAL PORT, NOT NUMERICALLY VERIFIED. The spectra log-magnitude
// correlates ~0.87 with the reference but the phase rows only ~0.12, so the
// decoded waveform does NOT match the reference (audio correlation ~0). Do NOT
// use for production audio until the attention/position details are aligned
// against the reference golden. See docs/zonos3_integration_plan.md.
// ============================================================================

#include <string>
#include <unordered_map>
#include <vector>

#include "forge/gguf_model.h"

namespace forge {
namespace tts {
namespace zonos3 {

struct ZacCodecConfig {
    static constexpr int n_codebooks = 10;
    static constexpr int n_cb_vocab = 4096;
    static constexpr int n_stages = 5;
    static constexpr int stage_ctx[5] = {150, 300, 480, 480, 480};
    static constexpr int chunk = 64;  // frames per GEN_WAV call
    static constexpr int head_dim = 64;
    static constexpr float ln_eps = 1e-5f;
    static constexpr float convnext_eps = 1e-6f;
    static constexpr int hop = 184;
    static constexpr int n_fft0 = 736, n_fft1 = 2208;
    static constexpr int rs_orig = 736, rs_new = 735;
    static constexpr int samples_per_frame = 2940;
};

class ZacCodec {
public:
    bool load(GgufModel& gguf, std::string* err = nullptr);

    // codes: [T,10] int32 in [0,4096); -1 in codebooks 1..9 means missing.
    // out: [T*2940] float PCM at 44.1 kHz (before output gain).
    bool decode(const int32_t* codes, int T, std::vector<float>* out,
                std::string* err = nullptr);

    // Vector embedding for a voice/cloned speaker: [192] from a code prefix is
    // not needed when using built-in voice embeddings (handled by the engine).

private:
    std::unordered_map<std::string, std::vector<float>> w_;
    std::vector<float> mixer_;   // [fir_kernel, 2]
    std::vector<float> resample_; // [kernel_len, rs_new]
    int fir_kernel_ = 0, rs_kernel_len_ = 0;
    int n_sem_ = 0, n_head_ = 0;
    std::vector<int> stage_layers_;  // layers per stage

    const float* W(const std::string& k) const {
        auto it = w_.find(k);
        return it == w_.end() ? nullptr : it->second.data();
    }
    static void layer_norm(const float* x, float* out, const float* g, const float* b,
                           int n, float eps);
};

}  // namespace zonos3
}  // namespace tts
}  // namespace forge
