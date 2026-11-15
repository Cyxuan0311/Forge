#pragma once

// ============================================================================
// Qwen3-TTS audio codec (mmproj GGUF): code predictor + RVQ -> waveform decoder.
//
// The codec is the "multimodal projector" of qwen3tts-arch GGUF checkpoints
// (arch=clip, projector_type=qwen3tts_gen). It runs entirely on the host in
// FP32 with Forge ops (matmul_transB) for the GEMM-heavy parts:
//
//   gen_codes()  - 5-layer GQA predictor that expands one backbone-sampled
//                  codec_0 token into 16 per-frame codes (semantic + 15 RVQ).
//   push_frame() - sliding-window (72 frames) waveform decoder: RVQ quantizer
//                  -> causal pre-conv -> 8-layer SWA transformer -> ConvNeXt
//                  upsampler -> DAC decoder. Persistent left-context state
//                  across windows (mrola-style streaming decode).
//
// Extensibility note: the reference layout follows the raon llama.cpp fork
// (tools/mtmd/models/qwen3tts-gen.cpp). Other codec-projected TTS models can
// reuse the windowing + state-slot pattern by subclassing or adding siblings.
// ============================================================================

#include <cstdint>
#include <string>
#include <vector>

namespace forge {
class ModelLoader;

namespace tts {

struct TtsCodecConfig {
    // Code predictor (gen_code graph)
    int n_acoustic = 15;         // extra codes per frame (frame = code0 + 15)
    int codebook_size = 2048;    // vocab of each RVQ codebook
    int code_dim = 1024;         // predictor hidden size
    int predictor_layers = 5;
    int predictor_heads = 16;
    float predictor_eps = 1e-6f;
    float predictor_rope_theta = 1e6f;

    // Waveform transformer
    int wav_dim = 512;
    int tfm_layers = 8;
    int tfm_heads = 16;
    float tfm_eps = 1e-5f;
    float tfm_rope_theta = 1e4f;
    int window_frames = 72;      // frames per decode window (SWA size)

    // Audio
    int sample_rate = 24000;
    int frame_hop = 1920;        // waveform samples per frame (24k / 12.5Hz)
};

struct TtsCodecSampling {
    int top_k = 50;              // top-k for predictor code sampling (0 = off)
    float top_p = 1.0f;          // nucleus for predictor code sampling (1 = off)
    uint64_t seed = 1234;
};

// One frame of 16 codec tokens (codebook-relative ids).
struct TtsFrame {
    int codes[16];
};

class TtsCodec {
public:
    TtsCodec() = default;
    ~TtsCodec();  // out-of-line: owns Impl

    // Loads all tensors from the opened mmproj GGUF into FP32 host buffers.
    // Returns false with `err` filled on structural mismatch.
    bool load(ModelLoader& loader, std::string* err = nullptr);

    const TtsCodecConfig& config() const { return cfg_; }

    // Generate the 16 codes for one frame.
    //   h_state     : [code_dim] backbone hidden state (post final norm) of the
    //                 position that sampled `code0`.
    //   code0       : codec-relative first code (0..codebook_size-1).
    //   codes_out   : 16 relative codes (codes_out[0] == code0).
    //   out_embd_out: [code_dim] sum-of-codebook-embeddings to feed back into
    //                 the backbone as the next input embedding.
    void gen_codes(const float* h_state, int code0, int* codes_out, float* out_embd_out);

    // ---- Windowed waveform decode ----
    // Push one frame. Returns true and appends window_frames * frame_hop
    // samples to `wav_out` when the accumulated window is full.
    bool push_frame(const int* codes16, std::vector<float>& wav_out);
    // Flush remaining (< window_frames) frames and reset decode state.
    void flush(std::vector<float>& wav_out);

private:
    struct Impl;
    Impl* impl_ = nullptr;
    TtsCodecConfig cfg_;
    TtsCodecSampling sampling_;
};

}  // namespace tts
}  // namespace forge
