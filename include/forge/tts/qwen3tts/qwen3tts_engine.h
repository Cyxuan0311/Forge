#pragma once

// ============================================================================
// qwen3tts family: backbone (codec_0 sampling) + mmproj codec -> PCM.
//
// The backbone is fed pre-composed embedding rows (each row = text-channel
// embedding + codec-channel embedding); the mmproj TtsCodec expands every
// sampled codec_0 into a 16-code frame and decodes frames to waveform.
//
// Row layout (mirrors raon llama.cpp tools/mtmd/mtmd-helper-gen.cpp):
//   [<|im_start|>] [assistant] [\n]                    role rows
//   [tts_pad + codec_think] [tts_pad + codec_think_bos]
//   [tts_pad + codec_language_XX] [tts_pad + codec_think_eos]
//   [tts_pad + spk_XX]                                 (optional)
//   [tts_text_bos + codec_pad]
//   [text_tok + codec_pad] x N body tokens
//   [tts_text_eod + codec_pad] [tts_pad + codec_bos]    -> samples c0
// Frame loop: c0 -> codec.gen_codes -> push_frame -> feed [tts_pad + out_embd]
// back as the next row, until c0 == codec_eos.
// ============================================================================

#include <memory>
#include <string>

#include "forge/tts/tts_engine.h"

namespace forge {

class Qwen3TtsEngine : public TtsEngine {
public:
    Qwen3TtsEngine();
    ~Qwen3TtsEngine() override;

    const char* name() const override { return "qwen3tts"; }
    TtsRunConfig default_config() const override;

    bool load(const TtsPaths& paths, const TtsRunConfig& cfg, std::string* err = nullptr) override;
    bool synthesize(const std::string& text, TtsResult* out, std::string* err = nullptr) override;

    // Debug entry: replays a raw codes file (int32, 16 codes per frame) through
    // the codec, skipping the backbone. Used to validate the decoder.
    bool decode_codes_file(const std::string& path, TtsResult* out, std::string* err) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace forge
