#pragma once

// ============================================================================
// Emotion-conditioning vector for IndexTTS 2.5.
//
// Mirrors UnifiedVoice.get_emo_conditioning / get_emovec from
// indextts/gpt/model_v2_5.py:
//
//   spk_cond_emb [T,1024]
//     -> ConformerEncoder(input_layer=conv2d2, rel_pos, 4 blocks, SiLU)
//     -> PerceiverResampler(dim=1024, ctx=512, depth=2, latents=1)
//     -> emovec_layer: Linear(1024,1280)
//     -> emo_layer:   Linear(1280,1280)
//     -> emo_vec [1280]
//
// The official default inference path uses the speaker audio itself as the
// emotion reference (emo_audio_prompt = spk_audio_prompt) with alpha = 1.0,
// so merge_emovec() collapses to get_emovec(spk_cond_emb). The engine adds the
// resulting vector to the speaker-conditioning row of the GPT prefill.
//
// Weights come from the GGUF `gpt.emo_conditioning_encoder.*`,
// `gpt.emo_perceiver_encoder.*`, `gpt.emovec_layer.*` and `gpt.emo_layer.*`
// tensors, cached as FP32.
// ============================================================================

#include <string>
#include <unordered_map>
#include <vector>

#include "forge/gguf_model.h"

namespace forge {
namespace tts {
namespace indextts {

class IndexTtsEmo {
public:
    // Optional intermediate captures (row-major unless noted).
    struct Debug {
        std::vector<float> embed;        // [T',512] after subsampling + xscale
        std::vector<float> pos;          // [T',512] relative positional encoding
        std::vector<float> layer[4];     // [T',512] after each conformer block
        std::vector<float> attn[4];      // [T',512] attention output per block
        std::vector<float> conv[4];      // [T',512] conv-module output per block
        std::vector<float> after_norm;   // [T',512]
        std::vector<float> proj_context; // [T',1024]
        std::vector<float> cond;         // [1,1024] after perceiver RMSNorm
        std::vector<float> emovec;       // [1280] after emovec_layer
        std::vector<float> emo_vec;      // [1280] final
    };

    // Load all emo-conditioning tensors; false with err on missing weights.
    bool load(GgufModel& gguf, std::string* err = nullptr);

    // x: row-major [frames,1024] speaker conditioning (the w2v hidden state).
    // out: 1280 floats (emo_vec). `dbg` may be null.
    bool embed(const float* x, int frames, std::vector<float>& out,
               std::string* err = nullptr, Debug* dbg = nullptr);

    static constexpr int kInputSize = 1024;    // w2v hidden size
    static constexpr int kModelDim = 512;      // conformer output / GPT cond dim
    static constexpr int kHeads = 4;
    static constexpr int kHeadDim = 128;       // 512 / 4
    static constexpr int kLinearUnits = 1024;
    static constexpr int kBlocks = 4;
    static constexpr int kConvKernel = 15;
    static constexpr int kPerceiverDim = 1024;
    static constexpr int kPerceiverCtx = 512;
    static constexpr int kPerceiverHeads = 4;
    static constexpr int kPerceiverHeadDim = 64;
    static constexpr int kPerceiverDepth = 2;
    static constexpr int kPerceiverFF = 1365;  // int(1024 * 2 * 2 / 3)
    static constexpr int kOutDim = 1280;

private:
    // [GGUF name minus "gpt."] -> FP32, PyTorch layout.
    std::unordered_map<std::string, std::vector<float>> w_;

    const float* w(const std::string& name) const { return w_.at(name).data(); }
    const std::vector<float>& v(const std::string& name) const { return w_.at(name); }
};

}  // namespace indextts
}  // namespace tts
}  // namespace forge
