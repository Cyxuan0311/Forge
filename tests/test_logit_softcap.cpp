// Numerical gate for the AVX2 logit scale + softcap helper.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "cpu/simd.h"

int main() {
    constexpr int n = 8192;
    constexpr float scale = 1.7f;
    constexpr float cap = 30.0f;
    std::vector<float> a(n), b(n);
    for (int i = 0; i < n; ++i) {
        float x = -40.0f + 80.0f * (float)i / (n - 1);
        a[i] = b[i] = x;
    }

#if defined(FORGE_ARCH_X86) && defined(USE_AVX2)
    forge::cpu::logit_softcap_inplace_avx2(a.data(), n, scale, cap, true);
    double max_abs = 0.0;
    for (int i = 0; i < n; ++i) {
        float ref = std::tanh(b[i] * scale / cap) * cap;
        max_abs = std::max(max_abs, static_cast<double>(std::fabs(a[i] - ref)));
    }
    std::printf("max_abs=%.9g\n", max_abs);
    if (max_abs > 2e-4) {
        std::printf("FAIL: AVX2 logit softcap exceeds tolerance\n");
        return 1;
    }
#endif
    std::printf("logit softcap OK\n");
    return 0;
}
