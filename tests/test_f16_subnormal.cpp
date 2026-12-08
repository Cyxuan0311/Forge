// Deterministic regression net for CPU scalar FP32<->FP16 conversion at the
// subnormal boundary.
//
// History: kv_cache.cpp's scalar fp32_to_fp16()/fp16_to_fp32() each had an
// off-by-one in the subnormal branch, so every |x| < 2^-14 was encoded at
// TWICE its magnitude and decoded at HALF. Targets compiled without USE_AVX2
// (notably forge_infer, which owns KVCache) take this scalar path, while the
// CUDA paged KV writer uses __float2half (correct). The mismatch only surfaced
// when a random KV value happened to land in the subnormal range, which made
// paged-kv-numerics fail by geometry: `f16 writer: device bytes == CPU bytes`
// (228/232). This test hits the boundary deterministically with
// externally-verified golden bit patterns, so a regression cannot hide behind
// a lucky RNG sequence.
//
// Golden values are the IEEE-754 binary16 encodings (verified independently
// with Python struct.pack('<e')); they do not come from Forge itself.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "forge/kv_cache.h"
#include "forge/kv_cache_dtype.h"

using namespace forge;

static int g_checks = 0, g_fail = 0;

static void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        ++g_fail;
        std::printf("FAIL  %s\n", what);
    } else {
        std::printf("ok    %s\n", what);
    }
}

struct Case {
    float f;
    uint16_t bits;  // expected fp16 encoding (independent IEEE-754 golden)
    const char* name;
};

// Independent decode of a binary16 bit pattern into float (no Forge code).
static float golden_decode(uint16_t h) {
    const int s = (h & 0x8000u) ? -1 : 1;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;
    if (e == 0)
        return static_cast<float>(s) * std::ldexp(static_cast<float>(m), -24);
    if (e == 31)
        return m ? NAN : static_cast<float>(s) * INFINITY;
    return static_cast<float>(s) *
           std::ldexp(1.0f + static_cast<float>(m) / 1024.0f, static_cast<int>(e) - 15);
}

int main() {
    std::printf("== CPU scalar FP16 conversion: subnormal boundary ==\n");

    // Exact powers of two and neighbours around 2^-14 (smallest NORMAL fp16)
    // and 2^-24 (smallest SUBNORMAL fp16), plus normals and the overflow edge.
    const Case cases[] = {
        {0.0f, 0x0000, "zero"},
        {-0.0f, 0x8000, "negative zero"},
        {1.0f, 0x3C00, "one (normal)"},
        {-1.0f, 0xBC00, "minus one (normal)"},
        {0.5f, 0x3800, "half (normal)"},
        {1.0009765625f, 0x3C01, "1+2^-10 (normal rounding)"},
        {std::ldexp(1.0f, -14), 0x0400, "2^-14 smallest normal"},
        {std::ldexp(-1.0f, -14), 0x8400, "-2^-14 smallest normal"},
        {std::ldexp(1.0f, -15), 0x0200, "2^-15 subnormal"},
        {std::ldexp(-1.0f, -15), 0x8200, "-2^-15 subnormal (the observed FAIL)"},
        {std::ldexp(1.0f, -24), 0x0001, "2^-24 smallest subnormal"},
        {std::ldexp(-1.0f, -24), 0x8001, "-2^-24 smallest subnormal"},
        {std::ldexp(1.0f, -25), 0x0000, "2^-25 -> tie to even 0"},
        {std::ldexp(-1.0f, -25), 0x8000, "-2^-25 -> tie to even -0"},
        {std::ldexp(3.0f, -25), 0x0002, "1.5*2^-24 rounds to 2 ULP"},
        {std::ldexp(-3.0f, -25), 0x8002, "-1.5*2^-24 rounds to 2 ULP"},
        {std::ldexp(1.0f, -26), 0x0000, "2^-26 underflows to zero"},
        {65504.0f, 0x7BFF, "max normal fp16"},
        {std::ldexp(1.0f, 16), 0x7C00, "2^16 overflows to +inf"},
        {std::ldexp(1.0f, -13) - std::ldexp(1.0f, -25), 0x0800,
         "2^-13 - 2^-25 tie rounds up to normal"},
    };

    // ---- Encoder: KVCache::quantize_row(F16) must produce the golden bits ----
    for (const auto& c : cases) {
        std::vector<uint8_t> q(KVCache::block_nbytes(KVCacheDType::F16, 1), 0);
        KVCache::quantize_row(KVCacheDType::F16, &c.f, q.data(), 1);
        uint16_t got = 0;
        std::memcpy(&got, q.data(), sizeof(got));
        char msg[160];
        std::snprintf(msg, sizeof(msg), "encode %-46s -> 0x%04x", c.name, c.bits);
        if (got != c.bits)
            std::printf("      [got 0x%04x, f=%.9e]\n", got, c.f);
        check(got == c.bits, msg);
    }

    // ---- Decoder: KVCache::dequantize_row(F16) vs independent golden value ----
    for (const auto& c : cases) {
        std::vector<uint8_t> q(KVCache::block_nbytes(KVCacheDType::F16, 1), 0);
        std::memcpy(q.data(), &c.bits, sizeof(c.bits));
        float got = 0.0f;
        KVCache::dequantize_row(KVCacheDType::F16, q.data(), &got, 1);
        const float expect = golden_decode(c.bits);
        bool ok;
        if (std::isinf(expect)) {
            ok = std::isinf(got);
        } else if (expect == 0.0f) {
            ok = (got == 0.0f);
        } else {
            // Subnormals are exact in fp32; require bit-identical reconstruction.
            float ebits = 0.0f;
            std::memcpy(&ebits, &expect, sizeof(ebits));
            (void)ebits;
            ok = (got == expect);
        }
        char msg[160];
        std::snprintf(msg, sizeof(msg), "decode 0x%04x %-42s -> %.9e", c.bits, c.name, got);
        if (!ok)
            std::printf("      [expected %.9e]\n", expect);
        check(ok, msg);
    }

    // ---- Round-trip across the whole subnormal ladder (all 1023 codes) ----
    // Decode every subnormal code, re-encode, require identical bits. Catches
    // any remaining off-by-one anywhere in the subnormal range, not just at the
    // single value the RNG happened to hit.
    int rt_bad = 0;
    uint16_t first_bad = 0, first_got = 0;
    for (uint16_t h = 0x0001; h <= 0x03FF; ++h) {
        std::vector<uint8_t> q(KVCache::block_nbytes(KVCacheDType::F16, 1), 0);
        std::memcpy(q.data(), &h, sizeof(h));
        float f = 0.0f;
        KVCache::dequantize_row(KVCacheDType::F16, q.data(), &f, 1);
        std::vector<uint8_t> q2(KVCache::block_nbytes(KVCacheDType::F16, 1), 0);
        KVCache::quantize_row(KVCacheDType::F16, &f, q2.data(), 1);
        uint16_t got = 0;
        std::memcpy(&got, q2.data(), sizeof(got));
        if (got != h) {
            if (rt_bad == 0) {
                first_bad = h;
                first_got = got;
            }
            ++rt_bad;
        }
    }
    std::printf("      subnormal round-trip: %d/1023 mismatches", rt_bad);
    if (rt_bad)
        std::printf(" (first 0x%04x -> 0x%04x)", first_bad, first_got);
    std::printf("\n");
    check(rt_bad == 0, "all 1023 subnormal codes round-trip bit-identically");

    // ---- Signed symmetry across the ladder ----
    int sign_bad = 0;
    for (uint16_t h = 0x0001; h <= 0x03FF; h += 7) {
        const uint16_t hn = static_cast<uint16_t>(h | 0x8000u);
        std::vector<uint8_t> qp(KVCache::block_nbytes(KVCacheDType::F16, 1), 0);
        std::vector<uint8_t> qn(KVCache::block_nbytes(KVCacheDType::F16, 1), 0);
        std::memcpy(qp.data(), &h, sizeof(h));
        std::memcpy(qn.data(), &hn, sizeof(hn));
        float fp = 0, fn = 0;
        KVCache::dequantize_row(KVCacheDType::F16, qp.data(), &fp, 1);
        KVCache::dequantize_row(KVCacheDType::F16, qn.data(), &fn, 1);
        if (fn != -fp)
            ++sign_bad;
    }
    check(sign_bad == 0, "signed subnormal decode is exactly antisymmetric");

    std::printf("\n%s (%d checks, %d failures)\n", g_fail == 0 ? "PASSED" : "FAILED", g_checks,
                g_fail);
    return g_fail == 0 ? 0 : 1;
}
