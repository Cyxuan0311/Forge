#include "forge/tts/common/weight_map.h"

#include "forge/gguf_model.h"
#include "forge/tts/common/nn_utils.h"
#include "forge/tts/common/weight_norm.h"

namespace forge {
namespace tts {

bool WeightMap::load(GgufModel& gguf, const std::string& prefix, std::string* err) {
    return load_prefix_weights(gguf, prefix, *this, err);
}

bool WeightMap::load_any_of(GgufModel& gguf, const std::vector<std::string>& prefixes,
                            const std::string& strip, std::string* err) {
    const size_t before = size();
    for (const auto& name : gguf.tensor_names()) {
        bool match = false;
        for (const auto& prefix : prefixes) {
            if (name.size() > prefix.size() &&
                name.compare(0, prefix.size(), prefix) == 0) {
                match = true;
                break;
            }
        }
        if (!match) continue;
        auto t = gguf.get_tensor(name, DeviceType::CPU);
        if (!t) continue;  // skip unreadable tensors, like the old per-loader loop
        const bool has_strip = name.size() >= strip.size() &&
                               name.compare(0, strip.size(), strip) == 0;
        (*this)[has_strip ? name.substr(strip.size()) : name] = load_weight_f32(t);
    }
    if (size() == before) {
        if (err) *err = "no tensors matched the requested prefixes";
        return false;
    }
    return true;
}

bool WeightMap::fold(const std::string& p,
                     std::unordered_map<std::string, std::vector<float>>& out,
                     const std::string& suffix) const {
    const auto* g = get(p + "weight_g");
    const auto* v = get(p + "weight_v");
    if (!g || !v) return false;
    forge::tts::fold_weight_norm(*g, *v, out[p + suffix]);
    return true;
}

const std::vector<float>* WeightMap::get(const std::string& key) const {
    auto it = find(key);
    return it == end() ? nullptr : &it->second;
}

const std::vector<float>* WeightMap::require(const std::string& key, std::string* err) const {
    const auto* v = get(key);
    if (!v && err) *err = "missing weight: " + key;
    return v;
}

}  // namespace tts
}  // namespace forge
