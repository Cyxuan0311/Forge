// ============================================================================
// TTS engine registry + built-in families (see tts_engine.h).
//
// Adding a family is one class implementing TtsEngine plus one line in
// register_builtins(); the CLI and the other families stay untouched.
// ============================================================================

#include "forge/tts/tts_engine.h"

#include <algorithm>
#include <cctype>

#include "forge/logger.h"
#include "forge/tts/indextts/index_tts_engine.h"
#include "forge/tts/orpheus/orpheus_engine.h"
#include "forge/tts/qwen3tts/qwen3tts_engine.h"
#include "forge/tts/s2pro/s2pro_engine.h"
#include "forge/tts/zonos3/zonos3_engine.h"
namespace forge {

namespace {

std::unique_ptr<TtsEngine> make_qwen3tts() {
    return std::make_unique<Qwen3TtsEngine>();
}
std::unique_ptr<TtsEngine> make_orpheus() {
    return std::make_unique<OrpheusEngine>();
}
std::unique_ptr<TtsEngine> make_indextts() {
    return std::make_unique<tts::indextts::IndexTtsEngine>();
}
std::unique_ptr<TtsEngine> make_zonos3() {
    return std::make_unique<tts::zonos3::Zonos3Engine>();
}
std::unique_ptr<TtsEngine> make_s2pro() {
    return std::make_unique<tts::s2pro::S2ProEngine>();
}

void register_builtins() {
    auto& reg = TtsEngineRegistry::instance();
    reg.add("qwen3tts", &make_qwen3tts);
    reg.add("orpheus", &make_orpheus);
    reg.add("indextts2.5", &make_indextts);
    reg.add("zonos3", &make_zonos3);
    reg.add("s2pro", &make_s2pro);
}

// Built-in registration runs before main via static initialisation; the
// registry itself is a function-local static, so this order is safe.
struct BuiltinRegistration {
    BuiltinRegistration() { register_builtins(); }
};
const BuiltinRegistration g_builtins_registered;

std::string lower(const std::string& s) {
    std::string out = s;
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char c) { return (char)std::tolower(c); });
    return out;
}

bool contains(const std::string& haystack, const char* needle) {
    return lower(haystack).find(needle) != std::string::npos;
}

}  // namespace

// ----------------------------------------------------------------------------

TtsEngineRegistry& TtsEngineRegistry::instance() {
    static TtsEngineRegistry registry;
    return registry;
}

void TtsEngineRegistry::add(const std::string& name, TtsEngineFactory factory) {
    for (auto& e : entries_) {
        if (e.first == name) {
            e.second = factory;
            return;
        }
    }
    entries_.emplace_back(name, factory);
}

bool TtsEngineRegistry::has(const std::string& name) const {
    for (const auto& e : entries_) {
        if (e.first == name)
            return true;
    }
    return false;
}

std::unique_ptr<TtsEngine> TtsEngineRegistry::create(const std::string& name) const {
    for (const auto& e : entries_) {
        if (e.first == name && e.second)
            return e.second();
    }
    return nullptr;
}

std::vector<std::string> TtsEngineRegistry::names() const {
    std::vector<std::string> out;
    out.reserve(entries_.size());
    for (const auto& e : entries_)
        out.push_back(e.first);
    return out;
}

// ----------------------------------------------------------------------------

std::unique_ptr<TtsEngine> detect_tts_engine(const TtsPaths& paths, std::string* err) {
    auto& reg = TtsEngineRegistry::instance();

    // Explicit auxiliary file wins: each family has a distinct second artifact.
    // Check zonos3 first: its mmproj shares the --mmproj flag with qwen3tts.
    if (!paths.mmproj.empty() &&
        (contains(paths.mmproj, "zonos3") || contains(paths.model, "zonos3")))
        return reg.create("zonos3");
    if (!paths.codec.empty())
        return reg.create("orpheus");
    if (!paths.mmproj.empty())
        return reg.create("qwen3tts");

    // s2pro uses --tokenizer (no mmproj/codec); infer from the checkpoint name.
    if (contains(paths.model, "s2-pro") || contains(paths.model, "s2pro"))
        return reg.create("s2pro");

    // No auxiliary file: fall back to the checkpoint name so the engine can
    // report the flag it is missing instead of "unknown model".
    if (contains(paths.model, "zonos3"))
        return reg.create("zonos3");
    if (contains(paths.model, "orpheus"))
        return reg.create("orpheus");
    if (contains(paths.model, "qwen"))
        return reg.create("qwen3tts");
    if (contains(paths.model, "indextts") || contains(paths.model, "index-tts"))
        return reg.create("indextts2.5");

    if (err) {
        std::string avail;
        for (const auto& n : reg.names())
            avail += (avail.empty() ? "" : ", ") + n;
        *err = "cannot infer the TTS engine; pass --engine <name> (available: " + avail +
               "), or the family's auxiliary file (--mmproj for qwen3tts, --snac for orpheus)";
    }
    return nullptr;
}

}  // namespace forge
