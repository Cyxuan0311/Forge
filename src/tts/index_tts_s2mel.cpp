#include "forge/tts/index_tts_s2mel.h"

#include <algorithm>
#include <cmath>

#include "forge/tts/index_tts_nn.h"

namespace forge {
namespace tts {
namespace indextts {

bool IndexTtsS2mel::load(GgufModel& gguf, std::string* err) {
    w_.clear();
    for (const auto& name : gguf.tensor_names()) {
        if (name.find("s2mel.") != 0) continue;
        auto t = gguf.get_tensor(name, DeviceType::CPU);
        if (!t) { if (err) *err = "s2mel: failed to load " + name; return false; }
        w_[name.substr(6)] = load_weight_f32(t);  // strip "s2mel."
    }
    if (find_weight(w_, "length_regulator.content_in_proj.weight") == nullptr) {
        if (err) *err = "s2mel: incomplete tensors";
        return false;
    }
    return true;
}

bool IndexTtsS2mel::regulate(const float* sem, int T, int target_frames,
                             std::vector<float>& out, std::string* err) {
    constexpr int C = 512;
    const std::string P = "length_regulator.";
    const auto* cw = find_weight(w_, P + "content_in_proj.weight");
    const auto* cb = find_weight(w_, P + "content_in_proj.bias");
    if (!cw || !cb) { if (err) *err = "s2mel: missing content_in_proj"; return false; }
    // Linear(1024->512): [T,1024] -> [T,512]
    std::vector<float> h(static_cast<size_t>(T) * C);
    linear_rows(sem, T, 1024, cw->data(), cb->data(), C, h.data());
    // nearest interpolate to target_frames: [T,512] -> [target,512]
    std::vector<float> hi(static_cast<size_t>(target_frames) * C);
    for (int t = 0; t < target_frames; ++t) {
        int src = (T > 1) ? static_cast<int>((long long)t * T / target_frames) : 0;
        src = std::min(src, T - 1);
        std::copy(&h[static_cast<size_t>(src) * C], &h[static_cast<size_t>(src) * C] + C,
                  &hi[static_cast<size_t>(t) * C]);
    }
    // to channels-first [C, target]
    std::vector<float> c(static_cast<size_t>(C) * target_frames);
    for (int t = 0; t < target_frames; ++t)
        for (int ch = 0; ch < C; ++ch)
            c[static_cast<size_t>(ch) * target_frames + t] = hi[static_cast<size_t>(t) * C + ch];

    for (int i = 0; i < 4; ++i) {
        std::vector<float> y(static_cast<size_t>(C) * target_frames);
        int to = 0;
        const auto* kw = find_weight(w_, P + "model." + std::to_string(i * 3) + ".weight");
        const auto* kb = find_weight(w_, P + "model." + std::to_string(i * 3) + ".bias");
        conv1d(c.data(), C, target_frames, kw->data(), kb->data(), C, 3, 1, 1, 1, 1,
               y.data(), to);
        // GroupNorm(groups=1): normalize over ALL [C,T] elements (one group),
        // not per-frame. gamma/beta are per-channel.
        const auto* gw = find_weight(w_, P + "model." + std::to_string(i * 3 + 1) + ".weight");
        const auto* gb = find_weight(w_, P + "model." + std::to_string(i * 3 + 1) + ".bias");
        {
            const size_t n = y.size();
            float mean = 0.0f, var = 0.0f;
            for (size_t k = 0; k < n; ++k) mean += y[k];
            mean /= n;
            for (size_t k = 0; k < n; ++k) var += (y[k] - mean) * (y[k] - mean);
            var /= n;
            const float inv = 1.0f / std::sqrt(var + 1e-5f);
            for (size_t k = 0; k < n; ++k) {
                const int ch = static_cast<int>(k / target_frames);
                y[k] = (y[k] - mean) * inv * (*gw)[ch] + (*gb)[ch];
            }
        }
        mish_inplace(y.data(), y.size());
        c.swap(y);
    }
    // final conv1d k1 512->512
    {
        const auto* kw = find_weight(w_, P + "model.12.weight");
        const auto* kb = find_weight(w_, P + "model.12.bias");
        std::vector<float> y(static_cast<size_t>(C) * target_frames);
        int to = 0;
        conv1d(c.data(), C, target_frames, kw->data(), kb->data(), C, 1, 1, 0, 1, 1,
               y.data(), to);
        c.swap(y);
    }
    out.resize(static_cast<size_t>(target_frames) * C);
    for (int t = 0; t < target_frames; ++t)
        for (int ch = 0; ch < C; ++ch)
            out[static_cast<size_t>(t) * C + ch] = c[static_cast<size_t>(ch) * target_frames + t];
    return true;
}

}  // namespace indextts
}  // namespace tts
}  // namespace forge
