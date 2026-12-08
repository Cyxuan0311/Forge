#pragma once

// SNAC 24 kHz neural vocoder (the decoder half of the hubertsiuzdak/snac_24khz
// model used by Orpheus TTS).
//
// Orpheus' backbone emits 7 audio tokens per 21.33 ms frame. Those tokens are
// three residual-VQ levels interleaved: lane 0 is the coarse level (stride 4),
// lanes 1 and 4 the mid level (stride 2), lanes 2/3/5/6 the fine level
// (stride 1). Decoding reconstructs the 768-dim latent, then runs the
// convolutional decoder stack (snake + convtranspose + dilated residual units)
// to 24 kHz PCM.
//
// Everything runs on the GPU in FP32 through Forge's GEMM path; convs are
// repacked into per-tap [OC, IC] planes at load time so each becomes a
// sum of shifted GEMMs.

#include <string>
#include <vector>

namespace forge {
namespace tts {

class SnacDecoder {
public:
    SnacDecoder();
    ~SnacDecoder();
    SnacDecoder(SnacDecoder&&) noexcept;
    SnacDecoder& operator=(SnacDecoder&&) noexcept;

    // Loads the flat tensor blob produced by tools/convert_snac.py.
    bool load(const std::string& path, std::string* err);

    bool loaded() const;

    // c0/c1/c2 hold one code per level frame; sizes must be T, 2T and 4T.
    // Output is mono PCM in [-1, 1] at 24 kHz.
    bool decode(const std::vector<int>& c0, const std::vector<int>& c1, const std::vector<int>& c2,
                std::vector<float>* pcm, std::string* err);

    // Samples produced per coarse frame (4 latent frames x 512 hop).
    static constexpr int kSamplesPerFrame = 2048;
    static constexpr int kSampleRate = 24000;

private:
    struct Impl;
    Impl* impl_;
};

}  // namespace tts
}  // namespace forge
