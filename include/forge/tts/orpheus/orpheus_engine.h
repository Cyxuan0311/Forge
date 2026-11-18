#pragma once

// ============================================================================
// Orpheus-TTS family (canopyai/orpheus-3b-0.1-ft):
// Llama-3.2-3B AR sampling -> SNAC 24 kHz decoder -> PCM.
//
// Unlike qwen3tts this is a plain decoder LM: every generated token is one of
// 7 interleaved RVQ lanes, so one 11.72 Hz SNAC frame costs 7 tokens (no
// per-frame projection, no code predictor). The loop therefore only needs the
// token-id forward path of the shared backbone:
//
//   prompt = [<|begin_of_speech|>] + tokenize("<voice>: <text>")
//            + [<|eot_id|>, 128260, 128261, 128257]
//   loop   : sample one token, stop as soon as it falls outside the audio
//            range [128266, 128266 + 7 * 4096), map it back to
//            (lane, code) = (index % 7, token - 128266 - lane * 4096)
//   decode : lanes 0 / 1,4 / 2,3,5,6 -> SNAC levels 0 / 1 / 2
// ============================================================================

#include <memory>
#include <string>

#include "forge/tts/tts_engine.h"

namespace forge {

class OrpheusEngine : public TtsEngine {
public:
    OrpheusEngine();
    ~OrpheusEngine() override;

    const char* name() const override { return "orpheus"; }
    TtsRunConfig default_config() const override;

    bool load(const TtsPaths& paths, const TtsRunConfig& cfg, std::string* err = nullptr) override;
    bool synthesize(const std::string& text, TtsResult* out, std::string* err = nullptr) override;

    // Debug entry: decodes a codes file (first line = frame count, then one
    // line per RVQ level with T/2T/4T integers) straight through the SNAC
    // decoder, skipping the backbone.
    bool decode_codes_file(const std::string& path, TtsResult* out, std::string* err) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace forge
