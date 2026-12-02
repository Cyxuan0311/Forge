#include "forge/tts/common/weight_norm.h"

#include <cmath>

namespace forge {
namespace tts {

std::vector<float> fold_weight_norm(const std::vector<float>& g,
                                    const std::vector<float>& v) {
    std::vector<float> out;
    fold_weight_norm(g, v, out);
    return out;
}

void fold_weight_norm(const std::vector<float>& g, const std::vector<float>& v,
                      std::vector<float>& out) {
    out.resize(v.size());
    if (g.empty() || v.empty()) return;
    const size_t oc = g.size();
    const size_t per = v.size() / oc;
    for (size_t o = 0; o < oc; ++o) {
        double ss = 0.0;
        const size_t base = o * per;
        for (size_t k = 0; k < per; ++k)
            ss += static_cast<double>(v[base + k]) * v[base + k];
        const float norm = static_cast<float>(std::sqrt(ss)) + 1e-12f;
        for (size_t k = 0; k < per; ++k)
            out[base + k] = g[o] * v[base + k] / norm;
    }
}

std::vector<float> fold_weight_norm_per_input(const std::vector<float>& g,
                                              const std::vector<float>& v, int K) {
    std::vector<float> out(v.size());
    if (g.empty() || v.empty() || K <= 0) return out;
    const size_t C = v.size() / static_cast<size_t>(K);
    for (size_t c = 0; c < C; ++c) {
        double ss = 0.0;
        const size_t base = c * static_cast<size_t>(K);
        for (int k = 0; k < K; ++k)
            ss += static_cast<double>(v[base + k]) * v[base + k];
        const float norm = static_cast<float>(std::sqrt(ss)) + 1e-12f;
        const float scale = g.size() == 1 ? g[0] : g[c];
        for (int k = 0; k < K; ++k)
            out[base + k] = scale * v[base + k] / norm;
    }
    return out;
}

}  // namespace tts
}  // namespace forge
