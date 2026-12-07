#pragma once

// ============================================================================
// Shared weight container for TTS sub-networks.
//
// A WeightMap is the name -> FP32 buffer map that every sub-network used to
// declare and populate by hand. It owns the two pieces of boilerplate that were
// duplicated in each loader:
//   * load():      read every GGUF tensor under a prefix and dequantize to FP32
//                  (keys are the suffix after the prefix);
//   * fold():      evaluate torch weight_norm (weight_g/weight_v) once.
//
// It derives from std::unordered_map so base APIs (GPU register_all,
// load_prefix_weights, ...) keep working, while get()/require() provide the
// single lookup entry point for sub-networks. No polymorphism is involved;
// it is a value type only.
// ============================================================================

#include <string>
#include <unordered_map>
#include <vector>

namespace forge {

class GgufModel;

namespace tts {

class WeightMap : public std::unordered_map<std::string, std::vector<float>> {
public:
    // Load all tensors whose name starts with `prefix`. Returns false on the
    // first unreadable tensor or when nothing matched.
    bool load(GgufModel& gguf, const std::string& prefix, std::string* err = nullptr);

    // Like load(), but accepts every tensor whose name matches any of
    // `prefixes`. Keys are the tensor name with `strip` removed when present
    // (otherwise the full name). Used by loaders that gather several GGUF
    // sub-trees under one map.
    bool load_any_of(GgufModel& gguf, const std::vector<std::string>& prefixes,
                     const std::string& strip, std::string* err = nullptr);

    // If "<p>weight_g" and "<p>weight_v" exist, fold them into
    // out["<p>" + suffix]. Returns true when a fold happened.
    bool fold(const std::string& p, std::unordered_map<std::string, std::vector<float>>& out,
              const std::string& suffix = "weight__folded") const;

    // Lookup helpers: get() is a quiet find; require() additionally writes a
    // diagnostic when the key is absent.
    const std::vector<float>* get(const std::string& key) const;
    const std::vector<float>* require(const std::string& key,
                                      std::string* err = nullptr) const;
};

}  // namespace tts
}  // namespace forge
