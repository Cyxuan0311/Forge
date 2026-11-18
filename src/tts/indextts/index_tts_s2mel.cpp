#include "forge/tts/indextts/index_tts_s2mel.h"

#include <algorithm>
#include <cmath>

#include "forge/tts/common/nn_utils.h"

namespace forge {
namespace tts {
namespace indextts {

namespace {

// SplitMix64 Gaussian RNG: deterministic, platform-independent. The official
// path uses torch.randn; exact noise samples are not reproducible across
// frameworks, but the flow-matching result is stable for a fixed draw.
struct GaussianRng {
    uint64_t s;
    explicit GaussianRng(uint64_t seed) : s(seed) {}
    uint32_t next_u32() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return static_cast<uint32_t>((z ^ (z >> 31)) >> 32);
    }
    float next_gauss() {
        const float u1 = std::max((next_u32() + 0.5f) / 4294967296.0f, 1e-7f);
        const float u2 = (next_u32() + 0.5f) / 4294967296.0f;
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
    }
};

}  // namespace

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
    // nearest interpolate to target_frames: [T,512] -> [target,512].
    // Match torch.nn.functional.interpolate(mode='nearest'): CPU uses a
    // float32 scale (in/out) and float32 multiply, then truncates. Integer
    // math differs at exact boundaries (e.g. 55*64/110=32 vs floor(55*0.58)=31).
    const float scale = static_cast<float>(T) / static_cast<float>(target_frames);
    std::vector<float> hi(static_cast<size_t>(target_frames) * C);
    for (int t = 0; t < target_frames; ++t) {
        int src = static_cast<int>(static_cast<float>(t) * scale);
        src = std::min(std::max(src, 0), T - 1);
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

bool IndexTtsS2mel::flow_synthesize(const float* mu, int total_frames,
                                    const float* prompt_mel, int prompt_frames,
                                    const float* style, int steps, float cfg_rate,
                                    uint64_t seed, std::vector<float>& mel,
                                    std::string* err, const float* z0) {
    constexpr int MEL = 80;
    const int T = total_frames;
    if (T <= 0) { if (err) *err = "s2mel: empty frames"; return false; }

    // z ~ N(0,1) [MEL, T] channels-first (official: [B, in_channels, T]).
    std::vector<float> z(static_cast<size_t>(MEL) * T);
    if (z0) {
        std::copy(z0, z0 + z.size(), z.begin());
    } else {
        GaussianRng rng(seed);
        for (size_t i = 0; i < z.size(); ++i) z[i] = rng.next_gauss();
    }

    // prompt_x: reference mel in first prompt_frames, zeros elsewhere;
    // x[..., :prompt_len] = 0 (official solve_euler).
    std::vector<float> prompt_x(static_cast<size_t>(MEL) * T, 0.0f);
    for (int f = 0; f < prompt_frames && f < T; ++f)
        for (int c = 0; c < MEL; ++c)
            prompt_x[static_cast<size_t>(c) * T + f] = prompt_mel[static_cast<size_t>(f) * MEL + c];
    for (int f = 0; f < prompt_frames && f < T; ++f)
        for (int c = 0; c < MEL; ++c) z[static_cast<size_t>(c) * T + f] = 0.0f;

    const float dt = 1.0f / steps;
    std::vector<float> x = z;
    for (int step = 0; step < steps; ++step) {
        const float t = step * dt;
        // DiT forward expects [T,MEL] (mel frames x channels) for x/prompt_x.
        std::vector<float> xr(static_cast<size_t>(T) * MEL), pr(static_cast<size_t>(T) * MEL);
        for (int f = 0; f < T; ++f)
            for (int c = 0; c < MEL; ++c) {
                xr[static_cast<size_t>(f) * MEL + c] = x[static_cast<size_t>(c) * T + f];
                pr[static_cast<size_t>(f) * MEL + c] = prompt_x[static_cast<size_t>(c) * T + f];
            }
        std::vector<float> vel;
        if (!dit_.forward(xr.data(), pr.data(), T, t, style, mu, vel, err)) return false;
        // CFG: velocity = (1+r)*v(cond) - r*v(null cond/style=0). The official
        // null branch also zeroes prompt_x (stacked_prompt_x = [prompt, 0]).
        if (cfg_rate > 0.0f) {
            std::vector<float> zstyle(192, 0.0f), zmu(static_cast<size_t>(T) * 512, 0.0f);
            std::vector<float> zpr(static_cast<size_t>(T) * MEL, 0.0f);
            std::vector<float> vel_null;
            if (!dit_.forward(xr.data(), zpr.data(), T, t, zstyle.data(), zmu.data(),
                              vel_null, err)) return false;
            for (size_t i = 0; i < vel.size() && i < vel_null.size(); ++i)
                vel[i] = (1.0f + cfg_rate) * vel[i] - cfg_rate * vel_null[i];
        }
        // dit_.forward returns velocity frames-first [T,MEL]; x is channels-first
        // [MEL,T]. Transpose before the Euler update.
        for (int f = 0; f < T; ++f)
            for (int c = 0; c < MEL; ++c)
                x[static_cast<size_t>(c) * T + f] +=
                    dt * vel[static_cast<size_t>(f) * MEL + c];
        // re-zero prompt region after each step
        for (int f = 0; f < prompt_frames && f < T; ++f)
            for (int c = 0; c < MEL; ++c) x[static_cast<size_t>(c) * T + f] = 0.0f;
    }
    // official: vc_target = result[..., prompt_len:] -> [T-prompt, MEL]
    const int out_frames = T - prompt_frames;
    mel.assign(static_cast<size_t>(out_frames) * MEL, 0.0f);
    for (int f = 0; f < out_frames; ++f)
        for (int c = 0; c < MEL; ++c)
            mel[static_cast<size_t>(f) * MEL + c] = x[static_cast<size_t>(c) * T + prompt_frames + f];
    return true;
}

}  // namespace indextts
}  // namespace tts
}  // namespace forge
