#pragma once

// ============================================================================
// TTS engine abstraction + registry.
//
// A TTS family is one class implementing TtsEngine:
//
//   name()            short id used by --engine and by the registry
//   default_config()  the family's defaults (sampling, offload, utterance opts)
//   load(paths, cfg)  build the backbone / codec from the paths it needs
//   synthesize(text)  text -> PCM
//
// Everything the CLI needs lives behind this interface, so adding a model means
// writing one class + one registry line, not touching the CLI or the other
// families. Model-specific debug hooks may be exposed through the optional
// virtuals at the bottom.
// ============================================================================

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "forge/tts/tts_types.h"

namespace forge {

class TtsEngine {
public:
    virtual ~TtsEngine() = default;

    // Short stable id ("qwen3tts", "orpheus").
    virtual const char* name() const = 0;

    // Family defaults; the CLI starts from this and applies explicit overrides.
    virtual TtsRunConfig default_config() const = 0;

    // Loads whatever `paths` entries this family needs. Implementations must
    // ignore unused fields so one TtsPaths can be passed to any engine.
    virtual bool load(const TtsPaths& paths, const TtsRunConfig& cfg,
                      std::string* err = nullptr) = 0;

    // Synthesizes one utterance. Not reentrant; each call rewinds KV state.
    virtual bool synthesize(const std::string& text, TtsResult* out,
                            std::string* err = nullptr) = 0;

    // ---- Optional debug capability ---------------------------------------
    // Decode a codes file straight through the waveform decoder, skipping the
    // backbone (used to validate the decoder against a reference waveform).
    // Engines without an offline codes format keep the default.
    virtual bool decode_codes_file(const std::string& path, TtsResult* out, std::string* err) {
        if (err)
            *err = std::string(name()) + ": no offline codes decoder";
        return false;
    }
};

using TtsEngineFactory = std::unique_ptr<TtsEngine> (*)();

class TtsEngineRegistry {
public:
    static TtsEngineRegistry& instance();

    void add(const std::string& name, TtsEngineFactory factory);
    bool has(const std::string& name) const;
    std::unique_ptr<TtsEngine> create(const std::string& name) const;
    std::vector<std::string> names() const;

private:
    std::vector<std::pair<std::string, TtsEngineFactory>> entries_;
};

// Picks an engine from the supplied paths: a codes blob implies an offline
// decoder family (orpheus), an mmproj implies the qwen3tts codec projection.
// Returns nullptr with `err` set when nothing matches; callers then ask the
// user for an explicit --engine.
std::unique_ptr<TtsEngine> detect_tts_engine(const TtsPaths& paths, std::string* err);

}  // namespace forge
