// TTS-internal weight_norm folding semantics shared by DiT/BigVGAN/Codec.
#include <cmath>
#include <cstdio>
#include <vector>

#include "forge/tts/common/weight_norm.h"

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const char* what) {
    if (ok)
        ++g_pass;
    else {
        ++g_fail;
        std::printf("FAIL: %s\n", what);
    }
}

bool close(float a, float b) {
    return std::fabs(a - b) < 1e-5f;
}

}  // namespace

int main() {
    {
        const std::vector<float> g = {2.f, 3.f};
        const std::vector<float> v = {1.f, 2.f, 3.f, 4.f, 0.f, -2.f};
        const auto w = forge::tts::fold_weight_norm(g, v);
        check(w.size() == v.size(), "output-dim fold size");
        const float n0 = std::sqrt(14.f) + 1e-12f;
        const float n1 = std::sqrt(20.f) + 1e-12f;
        check(close(w[0], 2.f * v[0] / n0) && close(w[2], 2.f * v[2] / n0) &&
                  close(w[3], 3.f * v[3] / n1) && close(w[5], 3.f * v[5] / n1),
              "output-dim fold values");
    }
    {
        const std::vector<float> g = {2.f};
        const std::vector<float> v = {1.f, 2.f, 2.f, 0.f, 3.f, 4.f};
        const auto w = forge::tts::fold_weight_norm_per_input(g, v, 3);
        const float n0 = std::sqrt(9.f) + 1e-12f;
        const float n1 = std::sqrt(25.f) + 1e-12f;
        check(close(w[0], 2.f * v[0] / n0) && close(w[2], 2.f * v[2] / n0) &&
                  close(w[3], 2.f * v[3] / n1) && close(w[5], 2.f * v[5] / n1),
              "per-input fold values");
    }
    std::printf("\n=== %d/%d checks passed ===\n", g_pass, g_pass + g_fail);
    return g_fail == 0 ? 0 : 1;
}
