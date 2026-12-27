#include "forge/kv_cache.h"

#include <cmath>
#include <cstring>

#include "forge/cuda_kernels.h"
#include "forge/fp8_utils.h"
#include "forge/logger.h"
#include "forge/perf_profiler.h"

#ifdef USE_CUDA
#    include <cuda_runtime.h>
#endif
#ifdef USE_AVX2
#    include <immintrin.h>
#endif
#ifdef USE_NEON
#    include <arm_neon.h>
#endif
#ifdef USE_VSX
#    include <altivec.h>
#endif

namespace forge {

// ---- fp16 helpers (CPU) ----

// Round-to-nearest-even float32 -> float16.
//
// This used to truncate the mantissa (mant >> 13) with no rounding at all. That
// is a third CPU/CUDA divergence on top of the nibble encoding: CUDA's
// __float2half rounds to nearest, so for most values the two produced fp16
// scales differing by 1 ULP, and therefore whole q4_0/q8_0 blocks whose stored
// bytes differed. It is also a systematic downward bias on every KV scale, i.e.
// every block was quantized slightly more coarsely than it needed to be.
static inline uint16_t fp32_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(uint32_t));
    const uint32_t sign = (x >> 31) & 1u;
    const uint32_t exp = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x7FFFFFu;

    if (exp == 0xFF) {  // inf / nan
        return static_cast<uint16_t>((sign << 15) | 0x7C00u | (mant ? (mant >> 13) | 1u : 0u));
    }

    int e = static_cast<int>(exp) - 127;
    if (e >= 16) {  // overflow -> inf
        return static_cast<uint16_t>((sign << 15) | 0x7C00u);
    }
    if (e >= -14) {  // normal
        uint32_t m = mant >> 13;
        const uint32_t rem = mant & 0x1FFFu;
        // Round half to even.
        if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
            ++m;
            if (m == 0x400u) {  // mantissa overflow bumped the exponent
                m = 0;
                ++e;
                if (e >= 16)
                    return static_cast<uint16_t>((sign << 15) | 0x7C00u);
            }
        }
        return static_cast<uint16_t>((sign << 15) | (static_cast<uint32_t>(e + 15) << 10) | m);
    }
    // Subnormal fp16 has a fixed quantum of 2^-24. With the 24-bit
    // significand mant24 = 0x800000|mant representing x = mant24 * 2^(e-23),
    // the code is m = x / 2^-24 = mant24 * 2^(e+1) = mant24 >> (-e-1).
    // The previous shift (28 + e) was one too small, so every subnormal was
    // encoded at TWICE its magnitude (0x8400 instead of 0x8200 for -2^-15)
    // and diverged from CUDA's __float2half -- which made the paged f16 KV
    // writer's bytes differ from the CPU writer's for tiny KV values.
    // e == -25 (half of the smallest subnormal) is included so RNE can round
    // up to 1 or, on the exact tie, back to even (zero).
    if (e >= -25) {  // subnormal (or just below it)
        mant |= 0x800000u;
        const int shift = -e - 1;  // 14 .. 24
        uint32_t m = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (m & 1u)))
            ++m;
        // m == 0x400 is exactly the encoding of 2^-14 (smallest NORMAL fp16),
        // so a rounding carry across the subnormal/normal boundary is correct.
        return static_cast<uint16_t>((sign << 15) | m);
    }
    return static_cast<uint16_t>(sign << 15);  // underflow -> zero
}

static inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (h >> 15) & 1;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t x;

    if (exp == 0) {
        if (mant == 0) {
            x = sign << 31;
        } else {
            // fp16 subnormal: value = mant * 2^-24. Normalize the 10-bit
            // mantissa into 1.f by shifting until bit 10 is set; after `shift`
            // left shifts the fp32 exponent is -14-shift (biased 113-shift).
            // The old (127 + e - 14) with e starting at -1 was one too small,
            // so every subnormal decoded at HALF its magnitude -- the mirror
            // image of the encoder bug, which masked itself in CPU-only tests.
            int shift = 0;
            while (!(mant & 0x400)) {
                mant <<= 1;
                ++shift;
            }
            x = (sign << 31) | (static_cast<uint32_t>(113 - shift) << 23) | ((mant & 0x3FF) << 13);
        }
    } else if (exp == 0x1F) {
        x = (sign << 31) | (0xFF << 23) | (mant << 13);
    } else {
        x = (sign << 31) | ((exp + 112) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &x, sizeof(float));
    return f;
}

// =========================================================================
// Per-type CPU quantize/dequantize
// =========================================================================

// ---- F16 ----

#ifdef USE_AVX2
static void fp16_to_fp32_batch_simd(const uint16_t* src, float* dst, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i f16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        __m256 f32 = _mm256_cvtph_ps(f16);
        _mm256_storeu_ps(dst + i, f32);
    }
    for (; i < n; ++i) {
        dst[i] = fp16_to_fp32(src[i]);
    }
}

static void fp32_to_fp16_batch_simd(const float* src, uint16_t* dst, int n) {
    int i = 0;
    constexpr int round_mode = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
    for (; i + 8 <= n; i += 8) {
        __m256 f32 = _mm256_loadu_ps(src + i);
        __m128i f16 = _mm256_cvtps_ph(f32, round_mode);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), f16);
    }
    for (; i < n; ++i) {
        dst[i] = fp32_to_fp16(src[i]);
    }
}
#endif

#ifdef USE_NEON
// NEON software fp16 batch conversion: processes 4 elements at a time using
// 128-bit integer bit manipulation. ARMv8.0 has no hardware F16C; subnormal
// fp16 inputs are treated as zero (acceptable for neural network KV cache).
static void fp16_to_fp32_batch_simd(const uint16_t* src, float* dst, int n) {
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        uint16x4_t h_vec = vld1_u16(src + i);
        uint32x4_t h = vmovl_u16(h_vec);

        uint32x4_t sign = vshlq_n_u32(vandq_u32(h, vdupq_n_u32(0x8000U)), 16);
        uint32x4_t mant = vandq_u32(h, vdupq_n_u32(0x03FFU));
        uint32x4_t exp = vshrq_n_u32(vandq_u32(h, vdupq_n_u32(0x7C00U)), 10);

        // Normal/zero: biased_exp = exp + 127 - 15 = exp + 112
        uint32x4_t biased_exp = vaddq_u32(exp, vdupq_n_u32(112U));
        uint32x4_t is_inf_nan = vceqq_u32(exp, vdupq_n_u32(0x1FU));

        uint32x4_t norm_f32 =
            vorrq_u32(sign, vorrq_u32(vshlq_n_u32(biased_exp, 23), vshlq_n_u32(mant, 13)));
        uint32x4_t inf_f32 =
            vorrq_u32(sign, vorrq_u32(vshlq_n_u32(vdupq_n_u32(0xFFU), 23), vshlq_n_u32(mant, 13)));

        uint32x4_t f32 = vbslq_u32(is_inf_nan, inf_f32, norm_f32);
        vst1q_f32(dst + i, vreinterpretq_f32_u32(f32));
    }
    for (; i < n; ++i) {
        dst[i] = fp16_to_fp32(src[i]);
    }
}

static void fp32_to_fp16_batch_simd(const float* src, uint16_t* dst, int n) {
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t f = vld1q_f32(src + i);
        uint32x4_t bits = vreinterpretq_u32_f32(f);

        uint32x4_t sign = vshrq_n_u32(vandq_u32(bits, vdupq_n_u32(0x80000000U)), 16);
        uint32x4_t exp = vshrq_n_u32(vandq_u32(bits, vdupq_n_u32(0x7F800000U)), 23);
        uint32x4_t mant = vandq_u32(bits, vdupq_n_u32(0x007FE000U));

        uint32x4_t is_ge_113 = vcgeq_u32(exp, vdupq_n_u32(113U));
        uint32x4_t is_ge_143 = vcgeq_u32(exp, vdupq_n_u32(143U));
        uint32x4_t is_ff = vceqq_u32(exp, vdupq_n_u32(0xFFU));

        uint32x4_t norm_exp = vsubq_u32(exp, vdupq_n_u32(112U));
        uint32x4_t norm_mant = vshrq_n_u32(mant, 13);
        uint32x4_t norm = vorrq_u32(sign, vorrq_u32(vshlq_n_u32(norm_exp, 10), norm_mant));

        uint32x4_t inf = vorrq_u32(sign, vorrq_u32(vdupq_n_u32(0x7C00U), vshrq_n_u32(mant, 13)));

        uint32x4_t zero = sign;

        uint32x4_t result =
            vbslq_u32(is_ff, inf, vbslq_u32(is_ge_143, inf, vbslq_u32(is_ge_113, norm, zero)));

        uint16x4_t h = vmovn_u32(result);
        vst1_u16(dst + i, h);
    }
    for (; i < n; ++i) {
        dst[i] = fp32_to_fp16(src[i]);
    }
}
#endif  // USE_NEON

#ifdef USE_VSX
// VSX software fp16 batch conversion: processes 8 elements at a time using
// 128-bit vector integer bit manipulation. POWER8+ has no hardware F16C;
// subnormal fp16 inputs are treated as zero (acceptable for NN KV cache).
static __vector unsigned int vsx_half_to_float4(__vector unsigned int h) {
    __vector unsigned int shift16 = vec_splats(16U);
    __vector unsigned int shift10 = vec_splats(10U);
    __vector unsigned int shift23 = vec_splats(23U);
    __vector unsigned int shift13 = vec_splats(13U);

    __vector unsigned int sign = vec_sl(vec_and(h, vec_splats(0x8000U)), shift16);
    __vector unsigned int mant = vec_and(h, vec_splats(0x03FFU));
    __vector unsigned int exp = vec_sr(vec_and(h, vec_splats(0x7C00U)), shift10);

    __vector unsigned int biased_exp = vec_add(exp, vec_splats(112U));
    __vector unsigned int is_inf_nan = (__vector unsigned int)vec_cmpeq(exp, vec_splats(0x1FU));

    __vector unsigned int norm_f32 =
        vec_or(sign, vec_or(vec_sl(biased_exp, shift23), vec_sl(mant, shift13)));
    __vector unsigned int inf_f32 =
        vec_or(sign, vec_or(vec_sl(vec_splats(0xFFU), shift23), vec_sl(mant, shift13)));

    return vec_sel(norm_f32, inf_f32, is_inf_nan);
}

static void fp16_to_fp32_batch_simd(const uint16_t* src, float* dst, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __vector unsigned short hv = vec_xl(0, (const unsigned short*)(src + i));
        __vector unsigned int h_lo = vec_and(
            (__vector unsigned int)vec_unpackl((__vector signed short)hv), vec_splats(0x0000FFFFU));
        __vector unsigned int h_hi = vec_and(
            (__vector unsigned int)vec_unpackh((__vector signed short)hv), vec_splats(0x0000FFFFU));
        vec_xst((__vector float)vsx_half_to_float4(h_hi), 0, dst + i);
        vec_xst((__vector float)vsx_half_to_float4(h_lo), 0, dst + i + 4);
    }
    for (; i < n; ++i) {
        dst[i] = fp16_to_fp32(src[i]);
    }
}

static void fp32_to_fp16_batch_simd(const float* src, uint16_t* dst, int n) {
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        __vector float fv = vec_xl(0, src + i);
        __vector unsigned int bits = (__vector unsigned int)fv;

        __vector unsigned int shift16 = vec_splats(16U);
        __vector unsigned int shift23 = vec_splats(23U);
        __vector unsigned int shift10 = vec_splats(10U);
        __vector unsigned int shift13 = vec_splats(13U);

        __vector unsigned int sign = vec_sr(vec_and(bits, vec_splats(0x80000000U)), shift16);
        __vector unsigned int exp = vec_sr(vec_and(bits, vec_splats(0x7F800000U)), shift23);
        __vector unsigned int mant = vec_and(bits, vec_splats(0x007FE000U));

        __vector unsigned int is_ge_113 = (__vector unsigned int)vec_cmpge(exp, vec_splats(113U));
        __vector unsigned int is_ge_143 = (__vector unsigned int)vec_cmpge(exp, vec_splats(143U));
        __vector unsigned int is_ff = (__vector unsigned int)vec_cmpeq(exp, vec_splats(0xFFU));

        __vector unsigned int norm_exp = vec_sub(exp, vec_splats(112U));
        __vector unsigned int norm_mant = vec_sr(mant, shift13);
        __vector unsigned int norm = vec_or(sign, vec_or(vec_sl(norm_exp, shift10), norm_mant));

        __vector unsigned int inf =
            vec_or(sign, vec_or(vec_splats(0x7C00U), vec_sr(mant, shift13)));

        __vector unsigned int zero = sign;

        // vec_sel(a, b, c): bit from a where c=0, from b where c=1
        __vector unsigned int result = vec_sel(zero, norm, vec_or(is_ge_113, is_ff));
        result = vec_sel(result, inf, vec_or(is_ge_143, is_ff));

        __vector unsigned short h = vec_pack(result, result);
        vec_xst(h, 0, (unsigned short*)(dst + i));
    }
    for (; i < n; ++i) {
        dst[i] = fp32_to_fp16(src[i]);
    }
}
#endif  // USE_VSX

static void quantize_f16_cpu(const float* data, uint8_t* q_data, int n) {
    auto* qs = reinterpret_cast<uint16_t*>(q_data);
#if defined(USE_AVX2) || defined(USE_NEON) || defined(USE_VSX)
    fp32_to_fp16_batch_simd(data, qs, n);
#else
    for (int i = 0; i < n; ++i) {
        qs[i] = fp32_to_fp16(data[i]);
    }
#endif
}

static void dequantize_f16_cpu(const uint8_t* q_data, float* out, int n) {
    auto* qs = reinterpret_cast<const uint16_t*>(q_data);
#if defined(USE_AVX2) || defined(USE_NEON) || defined(USE_VSX)
    fp16_to_fp32_batch_simd(qs, out, n);
#else
    for (int i = 0; i < n; ++i) {
        out[i] = fp16_to_fp32(qs[i]);
    }
#endif
}

// ---- Q8_0 (fp16 d + int8 qs[32] = 34 bytes/block) ----

static void quantize_q8_0_cpu(const float* data, uint8_t* q_data, int n) {
    constexpr int BLOCK = 32;
    int num_blocks = (n + BLOCK - 1) / BLOCK;

    for (int b = 0; b < num_blocks; ++b) {
        int start = b * BLOCK;
        int end = std::min(start + BLOCK, n);

        float amax = 0.0f;
        for (int i = start; i < end; ++i)
            amax = std::max(amax, std::fabs(data[i]));

        float d = amax / 127.0f;
        if (d == 0.0f)
            d = 1.0f;
        float id = 1.0f / d;

        uint16_t d_fp16 = fp32_to_fp16(d);
        std::memcpy(q_data + b * 34, &d_fp16, 2);

        auto* qs = reinterpret_cast<int8_t*>(q_data + b * 34 + 2);
        for (int i = 0; i < BLOCK; ++i) {
            int idx = start + i;
            if (idx < end) {
                float v = data[idx] * id;
                qs[i] = static_cast<int8_t>(std::round(std::max(-128.0f, std::min(127.0f, v))));
            } else {
                qs[i] = 0;
            }
        }
    }
}

static void dequantize_q8_0_cpu(const uint8_t* q_data, float* out, int n) {
    constexpr int BLOCK = 32;
    int num_blocks = (n + BLOCK - 1) / BLOCK;

    for (int b = 0; b < num_blocks; ++b) {
        uint16_t d_bits;
        std::memcpy(&d_bits, q_data + b * 34, 2);
        float d = fp16_to_fp32(d_bits);

        auto* qs = reinterpret_cast<const int8_t*>(q_data + b * 34 + 2);
        int start = b * BLOCK;
        for (int i = 0; i < BLOCK; ++i) {
            int idx = start + i;
            if (idx < n)
                out[idx] = static_cast<float>(qs[i]) * d;
        }
    }
}

// ---- Q4_0 (fp16 d + 16 packed bytes = 18 bytes/block, standard format) ----

static void quantize_q4_0_cpu(const float* data, uint8_t* q_data, int n) {
    constexpr int BLOCK = 32;
    int num_blocks = (n + BLOCK - 1) / BLOCK;

    for (int b = 0; b < num_blocks; ++b) {
        int start = b * BLOCK;
        int end = std::min(start + BLOCK, n);

        float amax = 0.0f;
        for (int i = start; i < end; ++i)
            amax = std::max(amax, std::fabs(data[i]));

        float d = amax / -8.0f;
        if (d == 0.0f)
            d = 1.0f;
        float id = 1.0f / d;

        uint16_t d_fp16 = fp32_to_fp16(d);
        std::memcpy(q_data + b * 18, &d_fp16, 2);

        uint8_t* qs = q_data + b * 18 + 2;
        // Nibble is UNSIGNED and OFFSET BY 8: value = (nibble - 8) * d.
        //
        // This used to store a sign-extended int4 instead, i.e. the raw two's
        // complement nibble. Both encode the same 16 levels and the same
        // negative scale, so the quantizer is identical -- but the bytes differ
        // by exactly 8 on every element, and therefore so does the decode. The
        // CUDA writers (launch_quantize_q4_0_matrix, quantize_row_q4_0) have
        // always used the +8 form and every CUDA reader assumed it, so a row
        // written by this function and read on the GPU came back shifted by 8.
        // Both forms are now byte-identical, so which writer produced a row no
        // longer matters.
        //
        // The (int)(x + 8.5f) truncation is deliberate and matches the CUDA
        // writers exactly. Using std::round here instead would disagree at exact
        // half-integers and break byte-identity again.
        for (int i = 0; i < 16; ++i) {
            int idx0 = start + i;
            int idx1 = start + i + 16;
            // No out-of-range short circuit: an element past the end of a partial
            // tail block is encoded as 0.0, which maps to nibble 8 and decodes to
            // exactly 0. Short-circuiting to nibble 0 would decode to -8*d, and
            // would also make the tail bytes differ from the CUDA writer's.
            float x0 = (idx0 < end) ? data[idx0] * id : 0.0f;
            float x1 = (idx1 < end) ? data[idx1] * id : 0.0f;
            uint8_t v0 =
                static_cast<uint8_t>(std::min(15, std::max(0, static_cast<int>(x0 + 8.5f))));
            uint8_t v1 =
                static_cast<uint8_t>(std::min(15, std::max(0, static_cast<int>(x1 + 8.5f))));
            qs[i] = (v0 & 0x0F) | ((v1 & 0x0F) << 4);
        }
    }
}

static void dequantize_q4_0_cpu(const uint8_t* q_data, float* out, int n) {
    constexpr int BLOCK = 32;
    int num_blocks = (n + BLOCK - 1) / BLOCK;

    for (int b = 0; b < num_blocks; ++b) {
        uint16_t d_bits;
        std::memcpy(&d_bits, q_data + b * 18, 2);
        float d = fp16_to_fp32(d_bits);

        const uint8_t* qs = q_data + b * 18 + 2;
        int start = b * BLOCK;
        for (int i = 0; i < 16; ++i) {
            uint8_t packed = qs[i];
            // (nibble - 8), NOT sign extension: see the writer for why. These
            // two differ by 8 on every element.
            int v0 = static_cast<int>(packed & 0x0F) - 8;
            int v1 = static_cast<int>((packed >> 4) & 0x0F) - 8;
            int idx0 = start + i;
            int idx1 = start + i + 16;
            if (idx0 < n)
                out[idx0] = static_cast<float>(v0) * d;
            if (idx1 < n)
                out[idx1] = static_cast<float>(v1) * d;
        }
    }
}

// ---- Q4_K (144 bytes/block of 256 elements) ----

static void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// Standard GGUF block_q4_K encoder (CPU mirror of quantize_q4_k_matrix_kernel
// in cuda_quant.cu). All decoders -- dequantize_q4_k_row (GGUF weights),
// dequantize_q4_k_cpu (KV cache), dequant_q4_k_matrix (CUDA KV), and the fused
// Q4_K attention kernel -- read y = (d*sc_j)*q - (dmin*m_j) with a 64-element
// qs grouping. We use one scale for the whole 256-element super block
// (sc_j = m_j = 1), so d = (max + offset)/15, dmin = offset = max(0,-min),
// q = clamp(round((x+offset)/d),0,15), and d*q - offset == x up to 4-bit
// rounding. The earlier "+8.5 zero point" encoder did not match ANY decoder
// and silently injected a large DC offset into the KV cache.
static void quantize_q4_k_cpu(const float* data, uint8_t* q_data, int n) {
    constexpr int BLOCK = 256;
    const int num_blocks = (n + BLOCK - 1) / BLOCK;

    for (int b = 0; b < num_blocks; ++b) {
        const int start = b * BLOCK;
        const int end = std::min(start + BLOCK, n);
        uint8_t* block = q_data + b * 144;

        float lo = 0.0f, hi = 0.0f;
        for (int i = start; i < end; ++i) {
            lo = std::min(lo, data[i]);
            hi = std::max(hi, data[i]);
        }
        const float offset = std::max(0.0f, -lo);
        float d = (hi + offset) / 15.0f;
        if (d <= 0.0f)
            d = 1.0f;

        const uint16_t d_fp16 = fp32_to_fp16(d);
        const uint16_t dmin_fp16 = fp32_to_fp16(offset);
        std::memcpy(block, &d_fp16, 2);
        std::memcpy(block + 2, &dmin_fp16, 2);

        // sc_j = m_j = 1 for all 8 sub-blocks (standard 6-bit packing).
        for (int j = 0; j < 4; ++j) {
            block[4 + j] = 1;
            block[8 + j] = 1;
        }
        for (int j = 4; j < 8; ++j)
            block[4 + j + 4] = 0x11;

        // Quantize with the fp16-rounded values the decoder will actually use.
        float d_r = fp16_to_fp32(d_fp16);
        if (!(d_r > 0.0f))
            d_r = 1.0f;  // fp16 underflow guard, mirror the CUDA encoder
        const float off_r = fp16_to_fp32(dmin_fp16);
        uint8_t L[BLOCK];
        for (int i = 0; i < BLOCK; ++i) {
            const int idx = start + i;
            const float v = (idx < end) ? data[idx] : 0.0f;
            int q = static_cast<int>((v + off_r) / d_r + 0.5f);
            q = std::max(0, std::min(15, q));
            L[i] = static_cast<uint8_t>(q);
        }

        uint8_t* qs = block + 16;
        for (int g = 0; g < 4; ++g) {
            for (int l = 0; l < 32; ++l)
                qs[g * 32 + l] = static_cast<uint8_t>(L[g * 64 + l] | (L[g * 64 + 32 + l] << 4));
        }
    }
}

static void dequantize_q4_k_cpu(const uint8_t* q_data, float* out, int n, int row) {
    constexpr int QK_K = 256;
    constexpr int Q4_K_BLOCK_SIZE = 144;
    int blocks_per_row = (n + QK_K - 1) / QK_K;
    const uint8_t* row_ptr = q_data + row * blocks_per_row * Q4_K_BLOCK_SIZE;

    for (int bi = 0; bi < blocks_per_row; ++bi) {
        const uint8_t* block_ptr = row_ptr + bi * Q4_K_BLOCK_SIZE;
        uint16_t d_bits, dmin_bits;
        std::memcpy(&d_bits, block_ptr, 2);
        std::memcpy(&dmin_bits, block_ptr + 2, 2);
        float d = fp16_to_fp32(d_bits);
        float dmin = fp16_to_fp32(dmin_bits);
        const uint8_t* scales = block_ptr + 4;
        const uint8_t* qs = block_ptr + 16;

        int is = 0;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is, scales, &sc1, &m1);
            get_scale_min_k4(is + 1, scales, &sc2, &m2);
            float d1 = d * sc1;
            float m1_val = dmin * m1;
            float d2 = d * sc2;
            float m2_val = dmin * m2;
            int base = bi * QK_K + j;
            for (int l = 0; l < 32; ++l) {
                if (base + l < n)
                    out[base + l] = d1 * static_cast<float>(qs[l] & 0xF) - m1_val;
            }
            for (int l = 0; l < 32; ++l) {
                if (base + 32 + l < n)
                    out[base + 32 + l] = d2 * static_cast<float>(qs[l] >> 4) - m2_val;
            }
            qs += 32;
            is += 2;
        }
    }
}

// =========================================================================
// Per-type CPU quantize/dequantize dispatch
// =========================================================================

static void quantize_cpu(KVCacheDType dtype, const float* data, uint8_t* q_data, int n) {
    switch (dtype) {
    case KVCacheDType::F16:
        quantize_f16_cpu(data, q_data, n);
        break;
    case KVCacheDType::Q8_0:
        quantize_q8_0_cpu(data, q_data, n);
        break;
    case KVCacheDType::Q4_0:
        quantize_q4_0_cpu(data, q_data, n);
        break;
    case KVCacheDType::Q4_K:
        quantize_q4_k_cpu(data, q_data, n);
        break;
    default:
        break;
    }
}

static void dequantize_cpu(KVCacheDType dtype, const uint8_t* q_data, float* out, int n, int row) {
    switch (dtype) {
    case KVCacheDType::F16:
        dequantize_f16_cpu(q_data, out, n);
        break;
    case KVCacheDType::Q8_0:
        dequantize_q8_0_cpu(q_data, out, n);
        break;
    case KVCacheDType::Q4_0:
        dequantize_q4_0_cpu(q_data, out, n);
        break;
    case KVCacheDType::Q4_K:
        dequantize_q4_k_cpu(q_data, out, n, row);
        break;
    default:
        break;
    }
}

// =========================================================================
// Block size calculation
// =========================================================================

size_t KVCache::q4_0_block_nbytes(int n) {
    int num_blocks = (n + 31) / 32;
    return num_blocks * 18;
}

size_t KVCache::block_nbytes(KVCacheDType dtype, int n) {
    switch (dtype) {
    case KVCacheDType::FP32:
        return n * sizeof(float);
    case KVCacheDType::F16:
        return n * sizeof(uint16_t);
    case KVCacheDType::Q8_0: {
        int num_blocks = (n + 31) / 32;
        return num_blocks * 34;
    }
    case KVCacheDType::Q4_0:
        return q4_0_block_nbytes(n);
    case KVCacheDType::Q4_K: {
        int num_blocks = (n + 255) / 256;
        return num_blocks * 144;
    }
    case KVCacheDType::FP8_E4M3:
    case KVCacheDType::FP8_E5M2:
        return n;  // 1 byte per element, no block structure
    default:
        return n * sizeof(float);
    }
}

// Public wrappers for PagedKVStorage reuse
void KVCache::quantize_row(KVCacheDType dtype, const float* src, uint8_t* dst, int n) {
    switch (dtype) {
    case KVCacheDType::FP32:
        std::memcpy(dst, src, n * sizeof(float));
        break;
    case KVCacheDType::FP8_E4M3:
        for (int i = 0; i < n; ++i)
            dst[i] = fp32_to_fp8_e4m3(src[i]);
        break;
    case KVCacheDType::FP8_E5M2:
        for (int i = 0; i < n; ++i)
            dst[i] = fp32_to_fp8_e5m2(src[i]);
        break;
    default:
        quantize_cpu(dtype, src, dst, n);
        break;
    }
}

void KVCache::dequantize_row(KVCacheDType dtype, const uint8_t* src, float* dst, int n) {
    switch (dtype) {
    case KVCacheDType::FP32:
        std::memcpy(dst, src, n * sizeof(float));
        break;
    case KVCacheDType::FP8_E4M3:
        for (int i = 0; i < n; ++i)
            dst[i] = fp8_e4m3_to_fp32(src[i]);
        break;
    case KVCacheDType::FP8_E5M2:
        for (int i = 0; i < n; ++i)
            dst[i] = fp8_e5m2_to_fp32(src[i]);
        break;
    default:
        // row=0 is safe for all dtypes except Q4_K which uses row for block index.
        // PagedKVStorage calls this per-row with the correct row offset.
        dequantize_cpu(dtype, src, dst, n, 0);
        break;
    }
}

// =========================================================================
// KVCacheStorage implementation
KVCacheStorage::~KVCacheStorage() {
#ifdef USE_CUDA
    if (d_data) {
        // Slab-adopted pages (owns_buffer_ == false) point into a caller-owned
        // slab and are freed by PagedKVStorage::free_layer_slabs_(). Freeing
        // that interior pointer here returns cudaErrorInvalidValue and leaves a
        // sticky error that poisons later CUDA calls. Match free(): release
        // only what this storage allocated itself.
        if (owns_buffer_)
            cudaFree(d_data);
        d_data = nullptr;
    }
#endif
}

KVCacheStorage::KVCacheStorage(KVCacheStorage&& o) noexcept
    : dtype(o.dtype),
      device(o.device),
      tensor(std::move(o.tensor)),
      h_data(std::move(o.h_data)),
      d_data(o.d_data),
      d_bytes(o.d_bytes),
      max_rows(o.max_rows),
      row_bytes(o.row_bytes),
      owns_buffer_(o.owns_buffer_) {
    o.d_data = nullptr;
    o.d_bytes = 0;
}

KVCacheStorage& KVCacheStorage::operator=(KVCacheStorage&& o) noexcept {
    if (this != &o) {
#ifdef USE_CUDA
        // Same owns_buffer_ rule as free()/~KVCacheStorage: a slab-adopted page
        // does not own its interior pointer and must not cudaFree it here.
        if (d_data && owns_buffer_)
            cudaFree(d_data);
#endif
        dtype = o.dtype;
        device = o.device;
        tensor = std::move(o.tensor);
        h_data = std::move(o.h_data);
        d_data = o.d_data;
        d_bytes = o.d_bytes;
        max_rows = o.max_rows;
        row_bytes = o.row_bytes;
        owns_buffer_ = o.owns_buffer_;
        o.d_data = nullptr;
        o.d_bytes = 0;
    }
    return *this;
}

void KVCacheStorage::alloc(KVCacheDType dt, DeviceType dev, int rows, size_t rbytes) {
    dtype = dt;
    device = dev;
    max_rows = rows;
    row_bytes = rbytes;

    size_t total = static_cast<size_t>(max_rows) * row_bytes;

    if (dtype == KVCacheDType::FP32) {
        // FP32: allocate as Tensor
        int dim = static_cast<int>(row_bytes / sizeof(float));
        auto shape = std::vector<int64_t>{max_rows, dim};
        tensor = std::make_shared<Tensor>(DataType::FP32, shape, device);
        tensor->zero_();
    } else {
        // Quantized: allocate h_data or d_data depending on device
        if (device == DeviceType::CPU) {
            h_data.resize(total, 0);
        } else {
#ifdef USE_CUDA
            if (d_data && owns_buffer_)
                cudaFree(d_data);
            d_bytes = total;
            cudaMalloc(&d_data, total);
            // alloc() owns this fresh cudaMalloc buffer (even if the page
            // previously pointed into a caller-owned slab). Without this,
            // restore/bring_back would leak each re-allocated page.
            owns_buffer_ = true;
            cudaMemset(d_data, 0, total);
#endif
        }
    }
}

void KVCacheStorage::adopt_device_buffer(KVCacheDType dt, void* base, size_t total_bytes,
                                         size_t row_bytes_in) {
    free();  // drop anything previously held
    dtype = dt;
    d_data = base;
    d_bytes = total_bytes;
    row_bytes = row_bytes_in;
    max_rows = row_bytes_in ? static_cast<int>(total_bytes / row_bytes_in) : 0;
    device = DeviceType::CUDA;
    owns_buffer_ = false;
}

void KVCacheStorage::free() {
    if (device == DeviceType::CUDA) {
#ifdef USE_CUDA
        if (d_data) {
            // Only free what we allocated. adopt_device_buffer() points into a
            // caller-owned slab; freeing it there would corrupt every other page
            // in the layer and double-free the slab at the end.
            if (owns_buffer_)
                cudaFree(d_data);
            d_data = nullptr;
        }
#endif
    } else {
        h_data.clear();
    }
    tensor.reset();
    d_bytes = 0;
    max_rows = 0;
    row_bytes = 0;
    dtype = KVCacheDType::FP32;
    device = DeviceType::CPU;
    owns_buffer_ = true;
}

void KVCacheStorage::zero_fill() {
    if (dtype == KVCacheDType::FP32) {
        if (tensor)
            tensor->zero_();
    } else {
        if (device == DeviceType::CPU) {
            std::fill(h_data.begin(), h_data.end(), 0);
        } else {
#ifdef USE_CUDA
            if (d_data && d_bytes > 0)
                cudaMemset(d_data, 0, d_bytes);
#endif
        }
    }
}

size_t KVCacheStorage::capacity_bytes() const {
    if (dtype == KVCacheDType::FP32) {
        return tensor ? tensor->nbytes() : 0;
    }
    if (device == DeviceType::CPU) {
        return h_data.size();
    }
    return d_bytes;
}

float* KVCacheStorage::fp32_data() {
    return (dtype == KVCacheDType::FP32 && tensor) ? static_cast<float*>(tensor->data()) : nullptr;
}

const float* KVCacheStorage::fp32_data() const {
    return (dtype == KVCacheDType::FP32 && tensor) ? static_cast<const float*>(tensor->data())
                                                   : nullptr;
}

uint8_t* KVCacheStorage::q_data() {
    return (device == DeviceType::CPU && dtype != KVCacheDType::FP32) ? h_data.data() : nullptr;
}

const uint8_t* KVCacheStorage::q_data() const {
    return (device == DeviceType::CPU && dtype != KVCacheDType::FP32) ? h_data.data() : nullptr;
}

void* KVCacheStorage::d_q_data() {
    return (device == DeviceType::CUDA && dtype != KVCacheDType::FP32) ? d_data : nullptr;
}

const void* KVCacheStorage::d_q_data() const {
    return (device == DeviceType::CUDA && dtype != KVCacheDType::FP32) ? d_data : nullptr;
}

uint8_t* KVCacheStorage::q_row(int row) {
    return h_data.data() + static_cast<size_t>(row) * row_bytes;
}

const uint8_t* KVCacheStorage::q_row(int row) const {
    return h_data.data() + static_cast<size_t>(row) * row_bytes;
}

float* KVCacheStorage::fp32_row(int row) {
    return fp32_data() + static_cast<size_t>(row) * (row_bytes / sizeof(float));
}

const float* KVCacheStorage::fp32_row(int row) const {
    return fp32_data() + static_cast<size_t>(row) * (row_bytes / sizeof(float));
}

// =========================================================================
// KVCache destructor
// =========================================================================

KVCache::~KVCache() {
#ifdef USE_CUDA
    for (void* p : fp8_scale_k_) {
        if (p)
            cudaFree(p);
    }
    for (void* p : fp8_scale_v_) {
        if (p)
            cudaFree(p);
    }
#endif
}

// =========================================================================
// Initialization
// =========================================================================

void KVCache::init_cells(int layer) {
    // Sized to this layer's row count, not the global context length: a SWA ring
    // layer is indexed modulo its window, so cells beyond that are unreachable.
    layers_[layer].cells.assign(layer_rows(layer), KVCellMeta{});
}

bool KVCache::init(int num_layers, int num_kv_heads, int head_dim, int max_seq_len,
                   DeviceType device) {
    return init_quantized(num_layers, num_kv_heads, head_dim, max_seq_len, device,
                          KVCacheDType::FP32);
}

bool KVCache::init_quantized(int num_layers, int num_kv_heads, int head_dim, int max_seq_len,
                             DeviceType device, KVCacheDType kv_dtype) {
    KVCacheTypeConfig config;
    config.type_k = kv_dtype;
    config.type_v = kv_dtype;
    return init_quantized(num_layers, num_kv_heads, head_dim, max_seq_len, device, config);
}

static const char* kv_dtype_name(KVCacheDType dt) {
    switch (dt) {
    case KVCacheDType::FP32:
        return "FP32";
    case KVCacheDType::F16:
        return "F16";
    case KVCacheDType::Q8_0:
        return "Q8_0";
    case KVCacheDType::Q4_0:
        return "Q4_0";
    case KVCacheDType::Q4_K:
        return "Q4_K";
    default:
        return "unknown";
    }
}

bool KVCache::init_quantized(int num_layers, int num_kv_heads, int head_dim, int max_seq_len,
                             DeviceType device, const KVCacheTypeConfig& kv_config) {
    num_kv_heads_ = num_kv_heads;
    head_dim_ = head_dim;
    max_seq_len_ = max_seq_len;
    device_ = device;
    kv_config_ = kv_config;
    kv_dtype_ = static_cast<KVCacheDType>(
        std::max(static_cast<int>(kv_config.type_k), static_cast<int>(kv_config.type_v)));

    layers_.resize(num_layers);

    int kv_dim = num_kv_heads * head_dim;

    for (int i = 0; i < num_layers; ++i) {
        DeviceType layer_dev = layer_device(i);

        // Recurrent (SSM) layers keep state in a fixed recurrent buffer, not the KV cache.
        if (i < static_cast<int>(layer_policies_.size()) &&
            layer_policies_[i] == KVLayerPolicy::Recurrent) {
            layers_[i].recurrent = true;
            layers_[i].filled = 0;
            init_cells(i);
            continue;
        }

        // Allocate key storage in native dtype — no FP32 shadow for quantized modes
        size_t k_row_bytes = block_nbytes(kv_config.type_k, kv_dim);
        size_t v_row_bytes = block_nbytes(kv_config.type_v, kv_dim);
        layers_[i].key_store.alloc(kv_config.type_k, layer_dev, max_seq_len, k_row_bytes);
        layers_[i].value_store.alloc(kv_config.type_v, layer_dev, max_seq_len, v_row_bytes);
        layers_[i].filled = 0;

        init_cells(i);
    }

    // Allocate per-(row, kv_head) FP8 scale buffers for scaled FP8 KV
    // (contiguous CUDA path). Only needed when a layer is FP8 and on CUDA.
    fp8_scale_k_.assign(num_layers, nullptr);
    fp8_scale_v_.assign(num_layers, nullptr);
    bool need_scale =
        (kv_config.type_k == KVCacheDType::FP8_E4M3 || kv_config.type_k == KVCacheDType::FP8_E5M2 ||
         kv_config.type_v == KVCacheDType::FP8_E4M3 || kv_config.type_v == KVCacheDType::FP8_E5M2);
    if (need_scale) {
        for (int i = 0; i < num_layers; ++i) {
#ifdef USE_CUDA
            DeviceType layer_dev = layer_device(i);
            if (layer_dev == DeviceType::CUDA) {
                size_t n = static_cast<size_t>(max_seq_len) * num_kv_heads * sizeof(float);
                if (kv_config.type_k == KVCacheDType::FP8_E4M3 ||
                    kv_config.type_k == KVCacheDType::FP8_E5M2) {
                    cudaMalloc(&fp8_scale_k_[i], n);
                    cudaMemset(fp8_scale_k_[i], 0, n);
                }
                if (kv_config.type_v == KVCacheDType::FP8_E4M3 ||
                    kv_config.type_v == KVCacheDType::FP8_E5M2) {
                    cudaMalloc(&fp8_scale_v_[i], n);
                    cudaMemset(fp8_scale_v_[i], 0, n);
                }
            }
#endif
        }
    }

    LOG_INFO("KVCache initialized: " + std::to_string(num_layers) + " layers, " +
             std::to_string(num_kv_heads) + " kv_heads, " + std::to_string(head_dim) +
             " head_dim, " + std::to_string(max_seq_len) + " max_seq_len, " +
             (device == DeviceType::CUDA ? "CUDA" : "CPU") +
             ", K=" + kv_dtype_name(kv_config.type_k) + ", V=" + kv_dtype_name(kv_config.type_v));

    return true;
}

// =========================================================================
// Per-layer init (Gemma4 mixed-attention)
// =========================================================================

bool KVCache::init_per_layer(int num_layers, const std::vector<int>& kv_dims, int max_seq_len,
                             DeviceType device, const std::vector<int>& rows_per_layer,
                             const KVCacheTypeConfig& kv_config) {
    kv_dim_per_layer_ = kv_dims;
    num_kv_heads_ = 0;
    head_dim_ = 0;
    max_seq_len_ = max_seq_len;
    device_ = device;
    kv_config_ = kv_config;
    kv_dtype_ = static_cast<KVCacheDType>(
        std::max(static_cast<int>(kv_config.type_k), static_cast<int>(kv_config.type_v)));

    // Per-layer row counts. Default (empty) = every layer spans the full context.
    // A caller that passes a shorter count for SlidingWindow layers gets a
    // proportionally smaller allocation AND a smaller cells array, which is
    // where the bulk of the metadata lives (16 bytes x rows x layers).
    rows_per_layer_.clear();
    if (!rows_per_layer.empty()) {
        rows_per_layer_.resize(num_layers, max_seq_len);
        for (int i = 0; i < num_layers && i < (int)rows_per_layer.size(); ++i) {
            // Never exceed the global length, and never allocate zero rows: a
            // zero-row store would make fp32_row()/q_row() return a null-ish
            // pointer that the write paths dereference without checking.
            rows_per_layer_[i] = std::clamp(rows_per_layer[i], 1, max_seq_len);
        }
    }

    layers_.resize(num_layers);

    int64_t total_rows = 0;
    for (int i = 0; i < num_layers; ++i) {
        int dim = (i < (int)kv_dims.size()) ? kv_dims[i] : kv_dims.back();
        DeviceType layer_dev = layer_device(i);
        if (i < static_cast<int>(layer_policies_.size()) &&
            layer_policies_[i] == KVLayerPolicy::Recurrent) {
            layers_[i].recurrent = true;
            layers_[i].filled = 0;
            init_cells(i);
            continue;
        }
        const int rows = layer_rows(i);
        if (dim > 0) {
            // Native-dtype rows: quantized per-layer stores hold block rows and
            // are read via dequantize_layer(), same as init_quantized.
            size_t k_row_bytes = block_nbytes(kv_config.type_k, dim);
            size_t v_row_bytes = block_nbytes(kv_config.type_v, dim);
            layers_[i].key_store.alloc(kv_config.type_k, layer_dev, rows, k_row_bytes);
            layers_[i].value_store.alloc(kv_config.type_v, layer_dev, rows, v_row_bytes);
            total_rows += rows;
        }
        layers_[i].filled = 0;
        init_cells(i);
    }

    LOG_INFO("KVCache init_per_layer: " + std::to_string(num_layers) + " layers, max_seq_len=" +
             std::to_string(max_seq_len) + ", " + (device == DeviceType::CUDA ? "CUDA" : "CPU") +
             ", K=" + kv_dtype_name(kv_config.type_k) + ", V=" + kv_dtype_name(kv_config.type_v) +
             (rows_per_layer_.empty() ? ""
                                      : ", allocated rows=" + std::to_string(total_rows) +
                                            " (SWA layers sized to window)"));
    return true;
}

// =========================================================================
// Reset
// =========================================================================

void KVCache::reset() {
    ++write_epoch_;
    for (auto& layer : layers_) {
        layer.filled = 0;
        layer.logical_filled = 0;
        layer.dequantized_filled = 0;
        for (auto& cell : layer.cells) {
            cell.pos = -1;
            cell.seq_id_mask = 0;
        }
        layer.key_store.zero_fill();
        layer.value_store.zero_fill();
    }
    for (auto& c : ring_cursor_)
        c = 0;
}

void KVCache::rollback(int64_t to_pos) {
    ++write_epoch_;
    for (auto& layer : layers_) {
        if (layer.logical_filled > to_pos) {
            // Only sweep the range that was actually written (up to the
            // physical high-water mark). Cells above `filled` were never
            // stamped, and every consumer either caps reads at filled()
            // (attention masks) or re-stamps on write (update()), so
            // scanning the full max_seq_len tail was pure waste. This makes
            // speculative-decoding rollbacks O(rejected tokens) instead of
            // O(max_seq_len) per layer. Keep the pos>=to_pos guard so ring
            // buffers never clobber live wrapped cells.
            const int64_t hi =
                std::min<int64_t>(layer.filled, static_cast<int64_t>(layer.cells.size()));
            for (int64_t p = std::max<int64_t>(to_pos, 0); p < hi; ++p) {
                if (layer.cells[p].pos >= to_pos) {
                    layer.cells[p].pos = -1;
                    layer.cells[p].seq_id_mask = 0;
                }
            }
            layer.filled = static_cast<int>(to_pos);
            layer.logical_filled = static_cast<int>(to_pos);
            layer.dequantized_filled = std::min(layer.dequantized_filled, static_cast<int>(to_pos));
        }
    }
}

// =========================================================================
// Ring buffer mode
// =========================================================================

void KVCache::set_ring_buffer(int window_size, int layer) {
    if (window_size <= 0) {
        window_size_ = 0;
        use_ring_buffer_.assign(layers_.size(), false);
        ring_cursor_.assign(layers_.size(), 0);
        return;
    }
    window_size_ = window_size;
    if (use_ring_buffer_.size() != layers_.size()) {
        use_ring_buffer_.assign(layers_.size(), false);
        ring_cursor_.assign(layers_.size(), 0);
    }
    if (layer < 0) {
        use_ring_buffer_.assign(layers_.size(), true);
    } else if (layer < static_cast<int>(layers_.size())) {
        use_ring_buffer_[layer] = true;
    }
    int num_ring = 0;
    for (auto b : use_ring_buffer_)
        if (b)
            ++num_ring;
    LOG_INFO("KVCache ring buffer: window_size=" + std::to_string(window_size) +
             ", ring_layers=" + std::to_string(num_ring) + "/" + std::to_string(layers_.size()));
}

bool KVCache::use_ring_buffer(int layer) const {
    if (layer < 0 || layer >= static_cast<int>(use_ring_buffer_.size()))
        return false;
    return use_ring_buffer_[layer];
}

// =========================================================================
// Phase 6: per-layer memory policy
// =========================================================================

void KVCache::set_layer_policies(const std::vector<KVLayerPolicy>& policies, int swa_window) {
    layer_policies_ = policies;
    if (static_cast<int>(layer_policies_.size()) < static_cast<int>(layers_.size())) {
        layer_policies_.resize(layers_.size(), KVLayerPolicy::Full);
    }
    if (swa_window > 0) {
        window_size_ = swa_window;
        if (use_ring_buffer_.size() != layers_.size()) {
            use_ring_buffer_.assign(layers_.size(), false);
            ring_cursor_.assign(layers_.size(), 0);
        }
        for (int i = 0; i < static_cast<int>(layer_policies_.size()); ++i) {
            if (layer_policies_[i] == KVLayerPolicy::SlidingWindow) {
                use_ring_buffer_[i] = true;
            } else if (layer_policies_[i] == KVLayerPolicy::Recurrent) {
                // Recurrent (Gated DeltaNet / SSM) layers keep their state in a fixed-size
                // recurrent buffer (Qwen35RecurrentMemory), not in the growing KV cache.
                // Free any KV storage that may have been allocated and mark the layer so
                // update()/attention() treat it as a no-op.
                layers_[i].recurrent = true;
                layers_[i].key_store.free();
                layers_[i].value_store.free();
            }
        }
        int num_swa = 0;
        for (auto b : use_ring_buffer_)
            if (b)
                ++num_swa;
        LOG_INFO("KVCache layer policies: swa_window=" + std::to_string(swa_window) +
                 ", swa_layers=" + std::to_string(num_swa) + "/" + std::to_string(layers_.size()));
    }
}

KVLayerPolicy KVCache::layer_policy(int layer) const {
    if (layer < 0 || layer >= static_cast<int>(layer_policies_.size()))
        return KVLayerPolicy::None;
    return layer_policies_[layer];
}

// =========================================================================
// Per-layer device management
// =========================================================================

void KVCache::set_layer_devices(const std::vector<DeviceType>& layer_devices) {
    if (layer_devices.empty()) {
        layer_devices_.clear();
        return;
    }
    layer_devices_ = layer_devices;
    if (static_cast<int>(layer_devices_.size()) < static_cast<int>(layers_.size())) {
        layer_devices_.resize(layers_.size(), device_);
    }

    // Re-allocate each layer's KV storage on its target device
    for (int i = 0; i < static_cast<int>(layers_.size()); ++i) {
        DeviceType target = layer_devices_[i];
        auto& kv = layers_[i];

        // For FP32 mode: move tensors via copy
        if (kv.key_store.dtype == KVCacheDType::FP32 && kv.key_store.tensor &&
            kv.key_store.tensor->device() != target) {
            auto new_key = std::make_shared<Tensor>(kv.key_store.tensor->dtype(),
                                                    kv.key_store.tensor->shape(), target);
            new_key->copy_from(*kv.key_store.tensor);
            kv.key_store.tensor = new_key;
            kv.key_store.device = target;
        }
        if (kv.value_store.dtype == KVCacheDType::FP32 && kv.value_store.tensor &&
            kv.value_store.tensor->device() != target) {
            auto new_val = std::make_shared<Tensor>(kv.value_store.tensor->dtype(),
                                                    kv.value_store.tensor->shape(), target);
            new_val->copy_from(*kv.value_store.tensor);
            kv.value_store.tensor = new_val;
            kv.value_store.device = target;
        }

        // For quantized mode: if the device changed, migrate or warn.
        // Re-allocating would silently lose all quantized KV data.
        if (kv.key_store.dtype != KVCacheDType::FP32 && kv.key_store.device != target) {
            bool has_data = (kv.filled > 0 || kv.logical_filled > 0);
            if (has_data) {
                LOG_WARN("KVCache::set_layer_devices: layer " + std::to_string(i) +
                         " has quantized data (filled=" + std::to_string(kv.logical_filled) +
                         "). Re-allocating on new device will clear data.");
            }

            size_t k_row_bytes = kv.key_store.row_bytes;
            size_t v_row_bytes = kv.value_store.row_bytes;
            int rows = kv.key_store.max_rows;

            // Try to migrate: read existing data to host, re-allocate on target device,
            // then copy data back.
            std::vector<uint8_t> old_k_data, old_v_data;
            bool migration_possible = false;

            if (kv.key_store.device == DeviceType::CPU) {
                // CPU -> CUDA: read from host, write to device
                old_k_data.assign(kv.key_store.q_data(),
                                  kv.key_store.q_data() + rows * k_row_bytes);
                old_v_data.assign(kv.value_store.q_data(),
                                  kv.value_store.q_data() + rows * v_row_bytes);
                migration_possible = true;
            }
#ifdef USE_CUDA
            else if (kv.key_store.device == DeviceType::CUDA && kv.key_store.d_q_data()) {
                // CUDA -> CPU or CUDA -> CUDA: read back from device
                old_k_data.resize(rows * k_row_bytes);
                old_v_data.resize(rows * v_row_bytes);
                cudaMemcpy(old_k_data.data(), kv.key_store.d_q_data(), rows * k_row_bytes,
                           cudaMemcpyDeviceToHost);
                cudaMemcpy(old_v_data.data(), kv.value_store.d_q_data(), rows * v_row_bytes,
                           cudaMemcpyDeviceToHost);
                migration_possible = true;
            }
#endif

            // Re-allocate on target device
            kv.key_store = KVCacheStorage();
            kv.value_store = KVCacheStorage();
            kv.key_store.alloc(kv_config_.type_k, target, rows, k_row_bytes);
            kv.value_store.alloc(kv_config_.type_v, target, rows, v_row_bytes);

            // Restore data if migration was possible
            if (migration_possible && has_data) {
                if (target == DeviceType::CPU) {
                    std::memcpy(kv.key_store.q_data(), old_k_data.data(), rows * k_row_bytes);
                    std::memcpy(kv.value_store.q_data(), old_v_data.data(), rows * v_row_bytes);
                } else {
#ifdef USE_CUDA
                    cudaMemcpy(kv.key_store.d_q_data(), old_k_data.data(), rows * k_row_bytes,
                               cudaMemcpyHostToDevice);
                    cudaMemcpy(kv.value_store.d_q_data(), old_v_data.data(), rows * v_row_bytes,
                               cudaMemcpyHostToDevice);
#endif
                }
            }

            // Dequantized FP32 cache is invalidated by device change
            kv.dequantized_filled = 0;
        }
    }

    int num_cuda = 0;
    for (auto d : layer_devices_)
        if (d == DeviceType::CUDA)
            ++num_cuda;
    LOG_INFO("KVCache per-layer device: " + std::to_string(num_cuda) + "/" +
             std::to_string(layers_.size()) + " layers on CUDA");
}

void KVCache::set_layer_devices(const std::vector<DeviceTarget>& layer_devices) {
    // Convert DeviceTarget → DeviceType for the internal layer_devices_ vector
    std::vector<DeviceType> type_vec;
    type_vec.reserve(layer_devices.size());
    for (auto& dt : layer_devices)
        type_vec.push_back(dt.type);
    set_layer_devices(type_vec);

    // For multi-GPU: cudaSetDevice before each layer's allocation
#ifdef USE_CUDA
    for (int i = 0;
         i < static_cast<int>(layers_.size()) && i < static_cast<int>(layer_devices.size()); ++i) {
        if (layer_devices[i].is_cuda()) {
            cudaSetDevice(layer_devices[i].device_id);
        }
        auto& kv = layers_[i];
        DeviceType target = layer_devices[i].type;

        // Re-allocate quantized storage on the correct GPU
        if (kv.key_store.device != target) {
            size_t k_row_bytes = kv.key_store.row_bytes;
            size_t v_row_bytes = kv.value_store.row_bytes;
            int rows = kv.key_store.max_rows;
            kv.key_store = KVCacheStorage();
            kv.value_store = KVCacheStorage();
            kv.key_store.alloc(kv_config_.type_k, target, rows, k_row_bytes);
            kv.value_store.alloc(kv_config_.type_v, target, rows, v_row_bytes);
            kv.dequantized_filled = 0;
        }
    }
#endif
}

DeviceType KVCache::layer_device(int layer) const {
    if (layer_devices_.empty() || layer < 0 || layer >= static_cast<int>(layer_devices_.size()))
        return device_;
    return layer_devices_[layer];
}

// =========================================================================
// CUDA stream management
// =========================================================================

void KVCache::set_cuda_stream(void* stream) {
    cuda_stream_ = stream;
}

void* KVCache::cuda_stream() const {
    return cuda_stream_;
}

// =========================================================================
// Update (legacy single-seq)
// =========================================================================

int KVCache::update(int layer, const TensorPtr& new_key, const TensorPtr& new_value, int seq_len) {
    if (layer < 0 || layer >= static_cast<int>(layers_.size())) {
        LOG_ERROR("KVCache::update: invalid layer " + std::to_string(layer));
        return -1;
    }
    if (layers_[layer].recurrent) {
        // Recurrent (SSM) layer: state is maintained by the recurrent memory, not the KV cache.
        return static_cast<int>(layers_[layer].filled + seq_len);
    }
    // Ring layers cap `filled` at the window, so once the ring has wrapped
    // `filled` stops tracking the logical position. pos must be the LOGICAL
    // position or logical_filled stalls at window+1 and cell ownership metadata
    // records stale positions.
    int64_t start_pos = use_ring_buffer(layer) ? static_cast<int64_t>(layers_[layer].logical_filled)
                                               : static_cast<int64_t>(layers_[layer].filled);
    return update(layer, 0, start_pos, new_key, new_value, seq_len);
}

// Device-aware contiguous row slice of an FP32 [N, D] tensor. Used by
// KVCache::update to split a ring write that crosses the window boundary.
static TensorPtr slice_kv_rows(const TensorPtr& t, int64_t row0, int64_t rows) {
    const int64_t d = t->shape()[1];
    auto out = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{rows, d}, t->device());
    const size_t row_bytes = static_cast<size_t>(d) * sizeof(float);
    uint8_t* dst = static_cast<uint8_t*>(out->data());
    const uint8_t* src = static_cast<const uint8_t*>(t->data()) + row0 * row_bytes;
    const size_t bytes = static_cast<size_t>(rows) * row_bytes;
#ifdef USE_CUDA
    if (t->device() == DeviceType::CUDA) {
        cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice);
    } else
#endif
    {
        std::memcpy(dst, src, bytes);
    }
    return out;
}

// =========================================================================
// Update (sequence-aware)
// =========================================================================

int KVCache::update(int layer, int seq_id, int64_t pos, const TensorPtr& new_key,
                    const TensorPtr& new_value, int seq_len) {
    if (layer < 0 || layer >= static_cast<int>(layers_.size())) {
        LOG_ERROR("KVCache::update: invalid layer " + std::to_string(layer));
        return -1;
    }
    if (seq_id < 0 || seq_id >= max_seqs_) {
        LOG_ERROR("KVCache::update: invalid seq_id " + std::to_string(seq_id) +
                  ", max=" + std::to_string(max_seqs_));
        return -1;
    }

    // Recurrent (SSM) layers do not use the growing KV cache; their state is
    // maintained by the recurrent memory (e.g. Qwen35RecurrentMemory).
    if (layers_[layer].recurrent) {
        return static_cast<int>(pos + seq_len);
    }

    bool layer_uses_ring = use_ring_buffer(layer);
    int64_t write_pos = pos;
    auto& kv = layers_[layer];
    // Rewinding write (e.g. CUDA warmup rows overwritten by the real prefill
    // starting at pos 0): bump the write generation so incremental device
    // mirrors of a CPU-backed cache re-upload the overwritten rows instead of
    // trusting their stale watermark.
    if (pos < kv.logical_filled) {
        ++write_epoch_;
    }

    if (layer_uses_ring && window_size_ > 0) {
        // Position-addressed ring: the physical row is derived from the LOGICAL
        // position, never from a separately maintained cursor.
        //
        // The old code used `write_pos = ring_cursor_[layer]`, which silently
        // desynchronized from `pos` whenever the two disagreed. The CLI's CUDA
        // warmup issues its own forwards (writing a few rows and advancing the
        // cursor), then the real prefill calls update() with pos=0: rows landed
        // at cursor..cursor+seq_len while get_key_filled() -- which sizes by
        // logical_filled -- handed attention rows 0..pos+seq_len. That mixed
        // stale warmup rows into the window and dropped the newest tokens,
        // producing ~1% logit garbage that varied run to run (LFM3's 5 SWA ring
        // layers were non-deterministic; LFM2.5, which has no ring, was not).
        //
        // Deriving the row from pos makes writes idempotent and order-independent,
        // which is also what lets a captured CUDA graph compute `pos % window`
        // on the device (see the graph ring-write path).
        write_pos = static_cast<int64_t>(pos % window_size_);

        // Ring buffer: clear old cell owners before overwriting.
        // Without this, sequences that owned the overwritten cells would
        // retain stale seq_id_mask entries, incorrectly claiming ownership.
        for (int s = 0; s < seq_len; ++s) {
            int slot = static_cast<int>((write_pos + s) % window_size_);
            auto& cell = kv.cells[slot];
            cell.pos = -1;
            cell.seq_id_mask = 0;
        }
    }

    // Bounds must be checked against THIS layer's allocated rows, not the global
    // context length: a SlidingWindow layer is sized to its window, so
    // write_pos + seq_len routinely exceeds max_seq_len_ there while every slot
    // it touches ((write_pos + s) % window_size_) is still in range.
    const int layer_rows_cap = layer_rows(layer);
    if (layer_uses_ring) {
        // A ring layer needs at least window_size_ slots to wrap into. Anything
        // less would index cells past its allocation.
        if (window_size_ > layer_rows_cap) {
            LOG_ERROR("KVCache::update: ring window " + std::to_string(window_size_) +
                      " exceeds layer " + std::to_string(layer) + " allocation of " +
                      std::to_string(layer_rows_cap) + " rows");
            return -1;
        }
    } else if (write_pos + seq_len > layer_rows_cap) {
        LOG_ERROR("KVCache::update: cache overflow, write_pos=" + std::to_string(write_pos) +
                  " seq_len=" + std::to_string(seq_len) + " max=" + std::to_string(layer_rows_cap));
        return -1;
    }

    // Write the block. A ring write that crosses the window's physical
    // boundary is split into wrapping segments so every row lands inside
    // [0, window): rows [write_pos, window) take the block's head, rows
    // [0, ...) take its tail -- exactly the layout get_key_filled()'s
    // two-segment reorder expects. A single linear write would land the tail
    // past the window where the reorder never reads it, silently misaligning
    // K/V with their positions (garbled output from that point on).
    auto write_block = [&](int64_t dst_pos, int64_t src_off, int len) -> int {
        if (len <= 0)
            return 0;
        // Common linear path (decode / non-wrapping prefill): the source tensor
        // already starts at row 0 and holds exactly `len` rows. Passing it
        // straight through avoids slice_kv_rows' per-layer Tensor allocations
        // and synchronous D2D memcpy (which drained the stream every step).
        const bool full_key = src_off == 0 && static_cast<int>(new_key->shape()[0]) == len;
        const bool full_val = src_off == 0 && static_cast<int>(new_value->shape()[0]) == len;
        auto k_part = full_key ? new_key : slice_kv_rows(new_key, src_off, len);
        auto v_part = full_val ? new_value : slice_kv_rows(new_value, src_off, len);
        if (kv_config_.type_k == KVCacheDType::FP32 && kv_config_.type_v == KVCacheDType::FP32)
            return update_fp32(layer, dst_pos, k_part, v_part, len);
        return update_quantized(layer, dst_pos, k_part, v_part, len);
    };

    int result;
    if (layer_uses_ring && write_pos + seq_len > window_size_) {
        int64_t dst = write_pos;
        int64_t src_off = 0;
        int remain = seq_len;
        result = 0;
        while (remain > 0 && result >= 0) {
            int len = static_cast<int>(std::min<int64_t>(remain, window_size_ - dst));
            result = write_block(dst, src_off, len);
            dst = (dst + len) % window_size_;
            src_off += len;
            remain -= len;
        }
    } else {
        result = write_block(write_pos, 0, seq_len);
    }
    if (result < 0)
        return result;

    // Update cell metadata (ring slots wrap at the window boundary)
    for (int s = 0; s < seq_len; ++s) {
        int slot = layer_uses_ring ? static_cast<int>((write_pos + s) % window_size_)
                                   : static_cast<int>(write_pos + s);
        kv.cells[slot].pos = pos + s;
        kv.cells[slot].add_seq(seq_id);
    }

    // Track logical position (monotonic, used for rollback / seq management)
    int new_logical_end = static_cast<int>(pos + seq_len);
    if (new_logical_end > kv.logical_filled) {
        kv.logical_filled = new_logical_end;
    }

    // New KV data invalidates dequantized FP32 cache from `pos` onward.
    // Next dequantize_layer() call will re-process these rows.
    if (pos < kv.dequantized_filled) {
        kv.dequantized_filled = static_cast<int>(pos);
    }

    // Physical write cursor: for non-ring, same as logical; for ring, wraps.
    // After a wrapping ring write every row in [0, window) is live, so the
    // physical high-water mark caps at the window.
    int new_end = static_cast<int>(write_pos + seq_len);
    if (layer_uses_ring && new_end > window_size_)
        new_end = window_size_;
    if (new_end > kv.filled) {
        kv.filled = new_end;
    }

    if (layer_uses_ring && window_size_ > 0) {
        // Keep the cursor in sync with the logical position (get_key_filled's
        // two-segment reorder reads it). It is now derived, not authoritative.
        ring_cursor_[layer] = static_cast<int>((pos + seq_len) % window_size_);
    }

    // Keep the FP32 mirror in step with the rows just written. Quantized KV
    // (F16/BF16/Q8_0/...) is stored quantized; attention -- and, critically, a
    // decode graph that baked the mirror pointer at build time -- reads the
    // mirror, not the store. Without this write-through the mirror is only
    // materialized once (build time, when it is still null), so a re-prefill
    // that rewrites rows through update() leaves a cached graph reading the
    // previous sequence's rows (observed: warmup decode graph -> real prefill
    // -> first decode reads stale rows 0..2 and a zeroed row 3).
    // Only refresh a mirror that already exists: fused-decode attention reads
    // the quantized store directly and never needs the FP32 mirror, so eagerly
    // allocating it (multi-MB per layer) plus running dequant kernels every
    // token is pure decode overhead. Consumers that need the mirror
    // (graph build, non-fused attention) call dequantize_layer() themselves.
    // FP8 values dequantize differently when driven row-at-a-time (see
    // test_kv_quant_segment), and the graph mirror path is half-precision only,
    // so leave those stores alone.
    const bool has_mirror = kv.key_store.tensor != nullptr && kv.value_store.tensor != nullptr;
    if (has_mirror &&
        ((kv_config_.type_k != KVCacheDType::FP32 && kv_config_.type_k != KVCacheDType::FP8_E4M3 &&
          kv_config_.type_k != KVCacheDType::FP8_E5M2) ||
         (kv_config_.type_v != KVCacheDType::FP32 && kv_config_.type_v != KVCacheDType::FP8_E4M3 &&
          kv_config_.type_v != KVCacheDType::FP8_E5M2))) {
        dequantize_layer(layer);
    }

    if (layer_uses_ring) {
        return std::min(kv.logical_filled, window_size_);
    }
    return kv.logical_filled;
}

// =========================================================================
// Graph-captured KV write accounting (typed CPY_K bypassed update())
// =========================================================================

void KVCache::note_graph_write(int layer, int seq_id, int64_t pos, int seq_len) {
    if (layer < 0 || layer >= static_cast<int>(layers_.size())) {
        LOG_ERROR("KVCache::note_graph_write: invalid layer " + std::to_string(layer));
        return;
    }
    if (seq_id < 0 || seq_id >= max_seqs_) {
        LOG_ERROR("KVCache::note_graph_write: invalid seq_id " + std::to_string(seq_id) +
                  ", max=" + std::to_string(max_seqs_));
        return;
    }

    auto& kv = layers_[layer];
    if (kv.recurrent)
        return;

    bool layer_uses_ring = use_ring_buffer(layer);
    int64_t write_pos = pos;
    if (layer_uses_ring)
        write_pos = static_cast<int64_t>(ring_cursor_[layer]);

    const int layer_rows_cap = layer_rows(layer);
    if (layer_uses_ring) {
        if (window_size_ > layer_rows_cap) {
            LOG_ERROR("KVCache::note_graph_write: ring window " + std::to_string(window_size_) +
                      " exceeds layer " + std::to_string(layer) + " allocation of " +
                      std::to_string(layer_rows_cap) + " rows");
            return;
        }
    } else if (write_pos + seq_len > layer_rows_cap) {
        LOG_ERROR(
            "KVCache::note_graph_write: cache overflow, write_pos=" + std::to_string(write_pos) +
            " seq_len=" + std::to_string(seq_len) + " max=" + std::to_string(layer_rows_cap));
        return;
    }

    // Clear old owners before overwriting ring cells (same as update()).
    if (layer_uses_ring) {
        for (int s = 0; s < seq_len; ++s) {
            int slot = static_cast<int>((write_pos + s) % window_size_);
            kv.cells[slot].pos = -1;
            kv.cells[slot].seq_id_mask = 0;
        }
    }

    // Cell metadata (ring slots wrap at the window boundary).
    for (int s = 0; s < seq_len; ++s) {
        int slot = layer_uses_ring ? static_cast<int>((write_pos + s) % window_size_)
                                   : static_cast<int>(write_pos + s);
        kv.cells[slot].pos = pos + s;
        kv.cells[slot].add_seq(seq_id);
    }

    // Logical position (monotonic; rollback / seq management).
    int new_logical_end = static_cast<int>(pos + seq_len);
    if (new_logical_end > kv.logical_filled) {
        kv.logical_filled = new_logical_end;
    }

    // New KV data invalidates the dequantized FP32 cache from `pos` onward.
    if (pos < kv.dequantized_filled) {
        kv.dequantized_filled = static_cast<int>(pos);
    }

    // Physical high-water mark; ring caps at the window.
    int new_end = static_cast<int>(write_pos + seq_len);
    if (layer_uses_ring) {
        if (new_end > window_size_)
            new_end = window_size_;
        ring_cursor_[layer] = (ring_cursor_[layer] + seq_len) % window_size_;
    }
    if (new_end > kv.filled) {
        kv.filled = new_end;
    }
}

// =========================================================================
// FP32 update
// =========================================================================

int KVCache::update_fp32(int layer, int64_t start_pos, const TensorPtr& new_key,
                         const TensorPtr& new_value, int seq_len) {
    auto& kv = layers_[layer];
    int kv_dim = this->kv_dim(layer);  // per-layer aware; falls back to the uniform product
    int filled = static_cast<int>(start_pos);
    DeviceType layer_dev = kv.key_store.device;

#ifdef USE_CUDA
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream());
#endif

    if (layer_dev == DeviceType::CUDA) {
#ifdef USE_CUDA
        float* k_dst = kv.key_store.fp32_row(filled);
        float* v_dst = kv.value_store.fp32_row(filled);
        const float* k_src = static_cast<const float*>(new_key->data());
        const float* v_src = static_cast<const float*>(new_value->data());
        size_t copy_bytes = seq_len * kv_dim * sizeof(float);
        if (new_key->device() == DeviceType::CUDA) {
            cudaMemcpyAsync(k_dst, k_src, copy_bytes, cudaMemcpyDeviceToDevice, stream);
            cudaMemcpyAsync(v_dst, v_src, copy_bytes, cudaMemcpyDeviceToDevice, stream);
        } else {
            cudaMemcpyAsync(k_dst, k_src, copy_bytes, cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(v_dst, v_src, copy_bytes, cudaMemcpyHostToDevice, stream);
        }
#endif
    } else {
        float* k_dst = kv.key_store.fp32_row(filled);
        float* v_dst = kv.value_store.fp32_row(filled);

        if (new_key->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
            std::vector<float> h_key(seq_len * kv_dim), h_value(seq_len * kv_dim);
            cudaMemcpy(h_key.data(), new_key->data(), seq_len * kv_dim * sizeof(float),
                       cudaMemcpyDeviceToHost);
            cudaMemcpy(h_value.data(), new_value->data(), seq_len * kv_dim * sizeof(float),
                       cudaMemcpyDeviceToHost);
            std::memcpy(k_dst, h_key.data(), seq_len * kv_dim * sizeof(float));
            std::memcpy(v_dst, h_value.data(), seq_len * kv_dim * sizeof(float));
#endif
        } else {
            const float* k_src = static_cast<const float*>(new_key->data());
            const float* v_src = static_cast<const float*>(new_value->data());
            std::memcpy(k_dst, k_src, seq_len * kv_dim * sizeof(float));
            std::memcpy(v_dst, v_src, seq_len * kv_dim * sizeof(float));
        }
    }

    return static_cast<int>(start_pos + seq_len);
}

// =========================================================================
// Quantized update (dispatches per type_k / type_v)
// =========================================================================

int KVCache::update_quantized(int layer, int64_t start_pos, const TensorPtr& new_key,
                              const TensorPtr& new_value, int seq_len) {
    DeviceType layer_dev = this->layer_device(layer);
    if (layer_dev == DeviceType::CUDA) {
        int result = update_quantized_cuda(layer, start_pos, new_key, new_value, seq_len);
        if (result >= 0)
            return result;
    }

    if (layer < 0 || layer >= static_cast<int>(layers_.size()))
        return -1;

    auto& kv = layers_[layer];
    int filled = static_cast<int>(start_pos);
    if (filled + seq_len > layer_rows(layer))
        return -1;

    // Per-layer width. num_kv_heads_/head_dim_ are 0 after init_per_layer(), so
    // the old num_kv_heads_ * head_dim_ product silently yielded a zero-width
    // row and corrupted every quantized write on mixed-attention models.
    int kv_dim = this->kv_dim(layer);

    std::vector<float> h_key(seq_len * kv_dim), h_value(seq_len * kv_dim);

    if (new_key->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
        cudaMemcpy(h_key.data(), new_key->data(), seq_len * kv_dim * sizeof(float),
                   cudaMemcpyDeviceToHost);
        cudaMemcpy(h_value.data(), new_value->data(), seq_len * kv_dim * sizeof(float),
                   cudaMemcpyDeviceToHost);
#endif
    } else {
        std::memcpy(h_key.data(), new_key->data(), seq_len * kv_dim * sizeof(float));
        std::memcpy(h_value.data(), new_value->data(), seq_len * kv_dim * sizeof(float));
    }

    for (int s = 0; s < seq_len; ++s) {
        if (kv_config_.type_k != KVCacheDType::FP32) {
            uint8_t* qk_dst = kv.key_store.q_row(filled + s);
            quantize_cpu(kv_config_.type_k, h_key.data() + s * kv_dim, qk_dst, kv_dim);
        }
        if (kv_config_.type_v != KVCacheDType::FP32) {
            uint8_t* qv_dst = kv.value_store.q_row(filled + s);
            quantize_cpu(kv_config_.type_v, h_value.data() + s * kv_dim, qv_dst, kv_dim);
        }
    }

    return static_cast<int>(start_pos + seq_len);
}

// =========================================================================
// Dequantize layer (on-demand, for non-fused attention paths)
// =========================================================================

// Materialize the FP32 dequantized mirror tensors without copying any data.
//
// A quantized CUDA store has no Tensor of its own; the FP32 mirror is normally
// created lazily by dequantize_layer(), which happens at the first write. The
// CUDA Graph decode path needs the mirror's (constant) pointer baked into the
// graph BEFORE any decode row exists, so it calls this at build time and then
// fills rows through the typed CPY_K kernel. Returns false when the layer has
// no CUDA quantized store or the mirror cannot be allocated.
bool KVCache::ensure_dequant_mirror(int layer) {
#ifndef USE_CUDA
    (void)layer;
    return false;  // CUDA Graph capture is CUDA-only; no mirror needed otherwise
#else
    if (layer < 0 || layer >= static_cast<int>(layers_.size()))
        return false;
    auto& kv = layers_[layer];
    if (kv.recurrent)
        return false;
    if (!kv.key_store.d_q_data() || !kv.value_store.d_q_data())
        return false;

    const int kvd = kv_dim(layer);
    if (kvd <= 0)
        return false;
    const int64_t rows = layer_rows(layer);

    auto ensure = [&](KVCacheStorage& store) -> bool {
        if (store.tensor) {
            return store.tensor->device() == DeviceType::CUDA &&
                   store.tensor->dtype() == DataType::FP32;
        }
        store.tensor = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{rows, kvd},
                                                DeviceType::CUDA);
        return store.tensor != nullptr;
    };
    return ensure(kv.key_store) && ensure(kv.value_store);
#endif
}

void KVCache::dequantize_layer(int layer) {
    if (layer < 0 || layer >= static_cast<int>(layers_.size()))
        return;

    bool need_k = kv_config_.type_k != KVCacheDType::FP32;
    bool need_v = kv_config_.type_v != KVCacheDType::FP32;
    if (!need_k && !need_v)
        return;

    // Use CUDA path if this layer's device is CUDA and CUDA quantized cache exists
    if (this->layer_device(layer) == DeviceType::CUDA && layers_[layer].key_store.d_q_data()) {
        dequantize_layer_cuda(layer);
        return;
    }

    auto& kv = layers_[layer];
    int filled = kv.filled;
    int start = kv.dequantized_filled;

    // Nothing new to dequantize
    if (start >= filled || filled <= 0)
        return;

    int kv_dim = this->kv_dim(layer);  // per-layer: num_kv_heads_/head_dim_ are 0 in per-layer mode
    int new_rows = filled - start;

    // Ensure FP32 tensors exist
    const int64_t rows = layer_rows(layer);
    if (need_k && !kv.key_store.tensor) {
        auto shape = std::vector<int64_t>{rows, kv_dim};
        kv.key_store.tensor = std::make_shared<Tensor>(DataType::FP32, shape, kv.key_store.device);
    }
    if (need_v && !kv.value_store.tensor) {
        auto shape = std::vector<int64_t>{rows, kv_dim};
        kv.value_store.tensor =
            std::make_shared<Tensor>(DataType::FP32, shape, kv.value_store.device);
    }

    if (need_k) {
        std::vector<float> h_out(new_rows * kv_dim);
        for (int s = start; s < filled; ++s) {
            const uint8_t* qk_src = kv.key_store.q_row(s);
            dequantize_cpu(kv_config_.type_k, qk_src, h_out.data() + (s - start) * kv_dim, kv_dim,
                           s);
        }
        if (kv.key_store.device == DeviceType::CUDA) {
#ifdef USE_CUDA
            cudaMemcpy(static_cast<float*>(kv.key_store.tensor->data()) + start * kv_dim,
                       h_out.data(), new_rows * kv_dim * sizeof(float), cudaMemcpyHostToDevice);
#endif
        } else {
            std::memcpy(static_cast<float*>(kv.key_store.tensor->data()) + start * kv_dim,
                        h_out.data(), new_rows * kv_dim * sizeof(float));
        }
    }

    if (need_v) {
        std::vector<float> h_out(new_rows * kv_dim);
        for (int s = start; s < filled; ++s) {
            const uint8_t* qv_src = kv.value_store.q_row(s);
            dequantize_cpu(kv_config_.type_v, qv_src, h_out.data() + (s - start) * kv_dim, kv_dim,
                           s);
        }
        if (kv.value_store.device == DeviceType::CUDA) {
#ifdef USE_CUDA
            cudaMemcpy(static_cast<float*>(kv.value_store.tensor->data()) + start * kv_dim,
                       h_out.data(), new_rows * kv_dim * sizeof(float), cudaMemcpyHostToDevice);
#endif
        } else {
            std::memcpy(static_cast<float*>(kv.value_store.tensor->data()) + start * kv_dim,
                        h_out.data(), new_rows * kv_dim * sizeof(float));
        }
    }

    kv.dequantized_filled = filled;
}

// =========================================================================
// Accessors
// =========================================================================

TensorPtr KVCache::get_key(int layer) const {
    if (layer < 0 || layer >= static_cast<int>(layers_.size()))
        return nullptr;
    const auto& store = layers_[layer].key_store;

    // FP32 mode: return the tensor directly
    if (store.dtype == KVCacheDType::FP32 && store.tensor)
        return store.tensor;

    // Quantized mode: return the dequantized FP32 tensor if available
    // (populated by dequantize_layer)
    if (store.tensor)
        return store.tensor;

    return nullptr;
}

TensorPtr KVCache::get_value(int layer) const {
    if (layer < 0 || layer >= static_cast<int>(layers_.size()))
        return nullptr;
    const auto& store = layers_[layer].value_store;

    if (store.dtype == KVCacheDType::FP32 && store.tensor)
        return store.tensor;

    if (store.tensor)
        return store.tensor;

    return nullptr;
}

TensorPtr KVCache::get_key_filled(int layer) const {
    if (layer < 0 || layer >= static_cast<int>(layers_.size()))
        return nullptr;
    const auto& kv = layers_[layer];
    const auto& store = kv.key_store;

    // Need FP32 tensor for attention (either native FP32 or dequantized)
    if (!store.tensor)
        return nullptr;

    bool ring = use_ring_buffer(layer);
    int logical = kv.logical_filled;

    // Ring buffer reorder: when logical_filled exceeds window_size_,
    // the ring has wrapped and data is in physical (not logical) order.
    // Reorder into a contiguous logical-order tensor for attention.
    if (ring && logical > window_size_) {
        int cursor = ring_cursor_[layer];
        int kvd = this->kv_dim(layer);
        auto out = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{window_size_, kvd},
                                            store.device);
        float* dst = static_cast<float*>(out->data());
        const float* src = static_cast<const float*>(store.tensor->data());
        int seg1_len = window_size_ - cursor;
#ifdef USE_CUDA
        if (store.device == DeviceType::CUDA) {
            // D2D reorder — plain memcpy would fault on device pointers.
            if (seg1_len > 0)
                cudaMemcpy(dst, src + cursor * kvd, seg1_len * kvd * sizeof(float),
                           cudaMemcpyDeviceToDevice);
            if (cursor > 0)
                cudaMemcpy(dst + seg1_len * kvd, src, cursor * kvd * sizeof(float),
                           cudaMemcpyDeviceToDevice);
            return out;
        }
#endif
        if (seg1_len > 0)
            std::memcpy(dst, src + cursor * kvd, seg1_len * kvd * sizeof(float));
        if (cursor > 0)
            std::memcpy(dst + seg1_len * kvd, src, cursor * kvd * sizeof(float));
        return out;
    }

    int eff = ring ? std::min(logical, window_size_) : logical;
    // Compare against THIS layer's allocation. For a SWA ring layer the store is
    // shorter than the global context length, so `eff == max_seq_len_` never held
    // and the whole buffer was handed to attention even once fully populated.
    if (eff == layer_rows(layer))
        return store.tensor;
    return std::make_shared<Tensor>(store.tensor->slice(0, 0, eff));
}

TensorPtr KVCache::get_value_filled(int layer) const {
    if (layer < 0 || layer >= static_cast<int>(layers_.size()))
        return nullptr;
    const auto& kv = layers_[layer];
    const auto& store = kv.value_store;

    if (!store.tensor)
        return nullptr;

    bool ring = use_ring_buffer(layer);
    int logical = kv.logical_filled;

    if (ring && logical > window_size_) {
        int cursor = ring_cursor_[layer];
        int kvd = this->kv_dim(layer);
        auto out = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{window_size_, kvd},
                                            store.device);
        float* dst = static_cast<float*>(out->data());
        const float* src = static_cast<const float*>(store.tensor->data());
        int seg1_len = window_size_ - cursor;
#ifdef USE_CUDA
        if (store.device == DeviceType::CUDA) {
            // D2D reorder — plain memcpy would fault on device pointers.
            if (seg1_len > 0)
                cudaMemcpy(dst, src + cursor * kvd, seg1_len * kvd * sizeof(float),
                           cudaMemcpyDeviceToDevice);
            if (cursor > 0)
                cudaMemcpy(dst + seg1_len * kvd, src, cursor * kvd * sizeof(float),
                           cudaMemcpyDeviceToDevice);
            return out;
        }
#endif
        if (seg1_len > 0)
            std::memcpy(dst, src + cursor * kvd, seg1_len * kvd * sizeof(float));
        if (cursor > 0)
            std::memcpy(dst + seg1_len * kvd, src, cursor * kvd * sizeof(float));
        return out;
    }

    int eff = ring ? std::min(logical, window_size_) : logical;
    // Compare against THIS layer's allocation. For a SWA ring layer the store is
    // shorter than the global context length, so `eff == max_seq_len_` never held
    // and the whole buffer was handed to attention even once fully populated.
    if (eff == layer_rows(layer))
        return store.tensor;
    return std::make_shared<Tensor>(store.tensor->slice(0, 0, eff));
}

int KVCache::filled(int layer) const {
    if (layer < 0 || layer >= static_cast<int>(layers_.size()))
        return 0;
    const auto& kv = layers_[layer];
    if (use_ring_buffer(layer))
        return std::min(kv.logical_filled, window_size_);
    return kv.logical_filled;
}

size_t KVCache::nbytes() const {
    if (!kv_dim_per_layer_.empty()) {
        // Per-layer rows, not max_seq_len_ for every layer: a SWA layer sized to
        // its window must not be reported at full-context cost, or the startup
        // figure overstates the real footprint (and TransformerEngine's
        // buffer-reuse check reads this to decide whether a cache is resident).
        size_t total = 0;
        for (int i = 0; i < (int)layers_.size(); ++i) {
            int dim = kv_dim(i);
            if (dim > 0) {
                total += static_cast<size_t>(layer_rows(i)) * dim * sizeof(float) * 2;
            }
        }
        return total;
    }
    // Uniform-KV path (no per-layer dims): kv_dim(layer) falls back to the
    // num_kv_heads_ * head_dim_ product, which is the intended value here.
    int kv_dim = this->kv_dim(0);
    size_t per_layer = 0;
    per_layer += max_seq_len_ * block_nbytes(kv_config_.type_k, kv_dim);
    per_layer += max_seq_len_ * block_nbytes(kv_config_.type_v, kv_dim);
    return per_layer * layers_.size();
}

size_t KVCache::active_bytes() const {
    size_t total = 0;
    for (int i = 0; i < static_cast<int>(layers_.size()); ++i) {
        const auto& layer = layers_[i];
        int f = use_ring_buffer(i) ? std::min(layer.logical_filled, window_size_)
                                   : layer.logical_filled;
        total += static_cast<size_t>(f) * layer.key_store.row_bytes;
        total += static_cast<size_t>(f) * layer.value_store.row_bytes;
    }
    return total;
}

int KVCache::num_free_slots() const {
    int total = 0;
    for (const auto& layer : layers_) {
        for (const auto& cell : layer.cells) {
            if (cell.is_free())
                ++total;
        }
    }
    return total;
}

void* KVCache::d_q_key_cache(int layer) const {
    if (layer < 0 || layer >= static_cast<int>(layers_.size()))
        return nullptr;
    return const_cast<void*>(layers_[layer].key_store.d_q_data());
}

void* KVCache::d_q_value_cache(int layer) const {
    if (layer < 0 || layer >= static_cast<int>(layers_.size()))
        return nullptr;
    return const_cast<void*>(layers_[layer].value_store.d_q_data());
}

void* KVCache::d_q_key_scale(int layer) const {
    if (layer < 0 || layer >= static_cast<int>(fp8_scale_k_.size()))
        return nullptr;
    return fp8_scale_k_[layer];
}

void* KVCache::d_q_value_scale(int layer) const {
    if (layer < 0 || layer >= static_cast<int>(fp8_scale_v_.size()))
        return nullptr;
    return fp8_scale_v_[layer];
}

size_t KVCache::key_row_bytes(int layer) const {
    if (layer < 0 || layer >= static_cast<int>(layers_.size()))
        return 0;
    return layers_[layer].key_store.row_bytes;
}

size_t KVCache::value_row_bytes(int layer) const {
    if (layer < 0 || layer >= static_cast<int>(layers_.size()))
        return 0;
    return layers_[layer].value_store.row_bytes;
}

// =========================================================================
// CUDA quantized update
// =========================================================================

int KVCache::update_quantized_cuda(int layer, int64_t start_pos, const TensorPtr& new_key,
                                   const TensorPtr& new_value, int seq_len) {
#ifdef USE_CUDA
    if (layer < 0 || layer >= static_cast<int>(layers_.size()))
        return -1;

    auto& kv = layers_[layer];
    int filled = static_cast<int>(start_pos);
    if (filled + seq_len > layer_rows(layer))
        return -1;

    int kv_dim = this->kv_dim(layer);  // per-layer: num_kv_heads_/head_dim_ are 0 in per-layer mode
    size_t k_row_size = kv.key_store.row_bytes;
    size_t v_row_size = kv.value_store.row_bytes;

    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream());

    // Ensure CUDA quantized buffers exist and are large enough
    size_t total_k_bytes = static_cast<size_t>(layer_rows(layer)) * k_row_size;
    size_t total_v_bytes = static_cast<size_t>(layer_rows(layer)) * v_row_size;

    if (!kv.key_store.d_q_data() || kv.key_store.d_bytes < total_k_bytes) {
        // Need to allocate/reallocate
        if (kv.key_store.d_data)
            cudaFree(kv.key_store.d_data);
        kv.key_store.d_bytes = total_k_bytes;
        cudaMalloc(&kv.key_store.d_data, total_k_bytes);
        cudaMemsetAsync(kv.key_store.d_data, 0, total_k_bytes, stream);
        kv.key_store.device = DeviceType::CUDA;
    }
    if (!kv.value_store.d_q_data() || kv.value_store.d_bytes < total_v_bytes) {
        if (kv.value_store.d_data)
            cudaFree(kv.value_store.d_data);
        kv.value_store.d_bytes = total_v_bytes;
        cudaMalloc(&kv.value_store.d_data, total_v_bytes);
        cudaMemsetAsync(kv.value_store.d_data, 0, total_v_bytes, stream);
        kv.value_store.device = DeviceType::CUDA;
    }

    const float* k_src = static_cast<const float*>(new_key->data());
    const float* v_src = static_cast<const float*>(new_value->data());

    std::vector<float> h_key, h_value;
    const float* d_k = k_src;
    const float* d_v = v_src;
    float* d_temp = nullptr;

    if (new_key->device() == DeviceType::CPU) {
        h_key.resize(seq_len * kv_dim);
        h_value.resize(seq_len * kv_dim);
        std::memcpy(h_key.data(), k_src, seq_len * kv_dim * sizeof(float));
        std::memcpy(h_value.data(), v_src, seq_len * kv_dim * sizeof(float));
        cudaMalloc(&d_temp, seq_len * kv_dim * sizeof(float) * 2);
        cudaMemcpyAsync(d_temp, h_key.data(), seq_len * kv_dim * sizeof(float),
                        cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_temp + seq_len * kv_dim, h_value.data(), seq_len * kv_dim * sizeof(float),
                        cudaMemcpyHostToDevice, stream);
        d_k = d_temp;
        d_v = d_temp + seq_len * kv_dim;
    }

    // Fast path: both K and V are F16 -> one fused kernel launch for the pair.
    if (kv_config_.type_k == KVCacheDType::F16 && kv_config_.type_v == KVCacheDType::F16) {
        uint8_t* qk_dst = static_cast<uint8_t*>(kv.key_store.d_data) + filled * k_row_size;
        uint8_t* qv_dst = static_cast<uint8_t*>(kv.value_store.d_data) + filled * v_row_size;
        cuda::launch_quantize_f16_kv_pair(d_k, d_v, qk_dst, qv_dst, seq_len, kv_dim, stream);
        if (d_temp)
            cudaFree(d_temp);
        return static_cast<int>(start_pos + seq_len);
    }

    // Quantize K
    if (kv_config_.type_k != KVCacheDType::FP32) {
        uint8_t* q_dst = static_cast<uint8_t*>(kv.key_store.d_data) + filled * k_row_size;
        switch (kv_config_.type_k) {
        case KVCacheDType::F16:
            cuda::launch_quantize_f16_matrix(d_k, q_dst, seq_len, kv_dim, stream);
            break;
        case KVCacheDType::Q8_0:
            cuda::launch_quantize_q8_0_matrix(d_k, q_dst, seq_len, kv_dim, stream);
            break;
        case KVCacheDType::Q4_0:
            cuda::launch_quantize_q4_0_matrix(d_k, q_dst, seq_len, kv_dim, stream);
            break;
        case KVCacheDType::Q4_K:
            cuda::launch_quantize_q4_k_matrix(d_k, q_dst, seq_len, kv_dim, stream);
            break;
        case KVCacheDType::FP8_E4M3:
            if (fp8_scale_k_[layer]) {
                cuda::launch_quantize_fp8_e4m3_scaled(
                    d_k, q_dst,
                    static_cast<float*>(fp8_scale_k_[layer]) + (size_t)filled * num_kv_heads_,
                    seq_len, num_kv_heads_, head_dim_, stream);
            } else {
                cuda::launch_quantize_fp8_e4m3_matrix(d_k, q_dst, seq_len, kv_dim, stream);
            }
            break;
        case KVCacheDType::FP8_E5M2:
            if (fp8_scale_k_[layer]) {
                cuda::launch_quantize_fp8_e5m2_scaled(
                    d_k, q_dst,
                    static_cast<float*>(fp8_scale_k_[layer]) + (size_t)filled * num_kv_heads_,
                    seq_len, num_kv_heads_, head_dim_, stream);
            } else {
                cuda::launch_quantize_fp8_e5m2_matrix(d_k, q_dst, seq_len, kv_dim, stream);
            }
            break;
        default:
            break;
        }
    }

    // Quantize V
    if (kv_config_.type_v != KVCacheDType::FP32) {
        uint8_t* q_dst = static_cast<uint8_t*>(kv.value_store.d_data) + filled * v_row_size;
        switch (kv_config_.type_v) {
        case KVCacheDType::F16:
            cuda::launch_quantize_f16_matrix(d_v, q_dst, seq_len, kv_dim, stream);
            break;
        case KVCacheDType::Q8_0:
            cuda::launch_quantize_q8_0_matrix(d_v, q_dst, seq_len, kv_dim, stream);
            break;
        case KVCacheDType::Q4_0:
            cuda::launch_quantize_q4_0_matrix(d_v, q_dst, seq_len, kv_dim, stream);
            break;
        case KVCacheDType::Q4_K:
            cuda::launch_quantize_q4_k_matrix(d_v, q_dst, seq_len, kv_dim, stream);
            break;
        case KVCacheDType::FP8_E4M3:
            if (fp8_scale_v_[layer]) {
                cuda::launch_quantize_fp8_e4m3_scaled(
                    d_v, q_dst,
                    static_cast<float*>(fp8_scale_v_[layer]) + (size_t)filled * num_kv_heads_,
                    seq_len, num_kv_heads_, head_dim_, stream);
            } else {
                cuda::launch_quantize_fp8_e4m3_matrix(d_v, q_dst, seq_len, kv_dim, stream);
            }
            break;
        case KVCacheDType::FP8_E5M2:
            if (fp8_scale_v_[layer]) {
                cuda::launch_quantize_fp8_e5m2_scaled(
                    d_v, q_dst,
                    static_cast<float*>(fp8_scale_v_[layer]) + (size_t)filled * num_kv_heads_,
                    seq_len, num_kv_heads_, head_dim_, stream);
            } else {
                cuda::launch_quantize_fp8_e5m2_matrix(d_v, q_dst, seq_len, kv_dim, stream);
            }
            break;
        default:
            break;
        }
    }

    if (d_temp)
        cudaFree(d_temp);
    return static_cast<int>(start_pos + seq_len);
#else
    return -1;
#endif
}

void KVCache::dequantize_layer_cuda(int layer) {
#ifdef USE_CUDA
    if (layer < 0 || layer >= static_cast<int>(layers_.size()))
        return;

    auto& kv = layers_[layer];
    int filled = kv.filled;
    int start = kv.dequantized_filled;

    if (!kv.key_store.d_q_data() || start >= filled || filled <= 0)
        return;

    int kv_dim = this->kv_dim(layer);  // per-layer: num_kv_heads_/head_dim_ are 0 in per-layer mode
    int new_rows = filled - start;

    // Ensure FP32 tensors exist for output
    const int64_t rows = layer_rows(layer);
    if (!kv.key_store.tensor) {
        auto shape = std::vector<int64_t>{rows, kv_dim};
        kv.key_store.tensor = std::make_shared<Tensor>(DataType::FP32, shape, DeviceType::CUDA);
    }
    if (!kv.value_store.tensor) {
        auto shape = std::vector<int64_t>{rows, kv_dim};
        kv.value_store.tensor = std::make_shared<Tensor>(DataType::FP32, shape, DeviceType::CUDA);
    }

    // Incremental: offset output pointer and quantized source pointer,
    // only dequantize rows [start, filled).
    float* k_out = static_cast<float*>(kv.key_store.tensor->data()) + start * kv_dim;
    float* v_out = static_cast<float*>(kv.value_store.tensor->data()) + start * kv_dim;
    size_t k_row_size = kv.key_store.row_bytes;
    size_t v_row_size = kv.value_store.row_bytes;
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream());

    // Dequantize K
    if (kv_config_.type_k != KVCacheDType::FP32) {
        const uint8_t* q_src = static_cast<const uint8_t*>(kv.key_store.d_q_data()) +
                               static_cast<size_t>(start) * k_row_size;
        switch (kv_config_.type_k) {
        case KVCacheDType::F16:
            cuda::launch_dequant_f16_matrix(q_src, k_out, new_rows, kv_dim, stream);
            break;
        case KVCacheDType::Q8_0:
            cuda::launch_dequant_q8_0_matrix(q_src, k_out, new_rows, kv_dim, stream);
            break;
        case KVCacheDType::Q4_0:
            cuda::launch_dequant_q4_0_matrix(q_src, k_out, new_rows, kv_dim, stream);
            break;
        case KVCacheDType::Q4_K:
            cuda::launch_dequant_q4_k_matrix(q_src, k_out, new_rows, kv_dim, stream);
            break;
        case KVCacheDType::FP8_E4M3:
            if (fp8_scale_k_[layer]) {
                cuda::launch_dequant_fp8_e4m3_scaled(
                    q_src,
                    static_cast<const float*>(fp8_scale_k_[layer]) + (size_t)start * num_kv_heads_,
                    k_out, new_rows, num_kv_heads_, head_dim_, stream);
            } else {
                cuda::launch_dequant_fp8_e4m3_matrix(q_src, k_out, new_rows, kv_dim, stream);
            }
            break;
        case KVCacheDType::FP8_E5M2:
            if (fp8_scale_k_[layer]) {
                cuda::launch_dequant_fp8_e5m2_scaled(
                    q_src,
                    static_cast<const float*>(fp8_scale_k_[layer]) + (size_t)start * num_kv_heads_,
                    k_out, new_rows, num_kv_heads_, head_dim_, stream);
            } else {
                cuda::launch_dequant_fp8_e5m2_matrix(q_src, k_out, new_rows, kv_dim, stream);
            }
            break;
        default:
            break;
        }
    }

    // Dequantize V
    if (kv_config_.type_v != KVCacheDType::FP32) {
        const uint8_t* q_src = static_cast<const uint8_t*>(kv.value_store.d_q_data()) +
                               static_cast<size_t>(start) * v_row_size;
        switch (kv_config_.type_v) {
        case KVCacheDType::F16:
            cuda::launch_dequant_f16_matrix(q_src, v_out, new_rows, kv_dim, stream);
            break;
        case KVCacheDType::Q8_0:
            cuda::launch_dequant_q8_0_matrix(q_src, v_out, new_rows, kv_dim, stream);
            break;
        case KVCacheDType::Q4_0:
            cuda::launch_dequant_q4_0_matrix(q_src, v_out, new_rows, kv_dim, stream);
            break;
        case KVCacheDType::Q4_K:
            cuda::launch_dequant_q4_k_matrix(q_src, v_out, new_rows, kv_dim, stream);
            break;
        case KVCacheDType::FP8_E4M3:
            if (fp8_scale_v_[layer]) {
                cuda::launch_dequant_fp8_e4m3_scaled(
                    q_src,
                    static_cast<const float*>(fp8_scale_v_[layer]) + (size_t)start * num_kv_heads_,
                    v_out, new_rows, num_kv_heads_, head_dim_, stream);
            } else {
                cuda::launch_dequant_fp8_e4m3_matrix(q_src, v_out, new_rows, kv_dim, stream);
            }
            break;
        case KVCacheDType::FP8_E5M2:
            if (fp8_scale_v_[layer]) {
                cuda::launch_dequant_fp8_e5m2_scaled(
                    q_src,
                    static_cast<const float*>(fp8_scale_v_[layer]) + (size_t)start * num_kv_heads_,
                    v_out, new_rows, num_kv_heads_, head_dim_, stream);
            } else {
                cuda::launch_dequant_fp8_e5m2_matrix(q_src, v_out, new_rows, kv_dim, stream);
            }
            break;
        default:
            break;
        }
    }

    kv.dequantized_filled = filled;
#endif
}

// =========================================================================
// Sequence operations
// =========================================================================

void KVCache::seq_rm(int seq_id, int64_t p0, int64_t p1) {
    if (seq_id < 0 || seq_id >= max_seqs_) {
        LOG_ERROR("KVCache::seq_rm: invalid seq_id " + std::to_string(seq_id));
        return;
    }
    uint32_t bit = 1u << seq_id;

    for (int i = 0; i < static_cast<int>(layers_.size()); ++i) {
        auto& layer = layers_[i];

        for (int j = 0; j < static_cast<int>(layer.cells.size()); ++j) {
            auto& cell = layer.cells[j];
            if (cell.is_free())
                continue;
            if (cell.pos < p0 || cell.pos >= p1)
                continue;
            if (!(cell.seq_id_mask & bit))
                continue;

            cell.seq_id_mask &= ~bit;

            if (cell.no_seqs()) {
                cell.pos = -1;
            }
        }

        int max_pos = -1;
        for (const auto& cell : layer.cells) {
            if (!cell.is_free() && cell.pos > max_pos) {
                max_pos = static_cast<int>(cell.pos);
            }
        }
        int new_filled = (max_pos >= 0) ? max_pos + 1 : 0;

        if (use_ring_buffer(i)) {
            // Ring layers: don't touch physical cursor; only cap logical_filled
            layer.logical_filled = std::min(layer.logical_filled, new_filled);
            layer.dequantized_filled = std::min(layer.dequantized_filled, new_filled);
        } else {
            layer.filled = new_filled;
            layer.logical_filled = new_filled;
            layer.dequantized_filled = std::min(layer.dequantized_filled, new_filled);
        }
    }
}

void KVCache::seq_cp(int src_seq, int dst_seq, int64_t p0, int64_t p1) {
    if (src_seq < 0 || src_seq >= max_seqs_ || dst_seq < 0 || dst_seq >= max_seqs_) {
        LOG_ERROR("KVCache::seq_cp: invalid seq_id src=" + std::to_string(src_seq) +
                  " dst=" + std::to_string(dst_seq));
        return;
    }
    uint32_t src_bit = 1u << src_seq;
    uint32_t dst_bit = 1u << dst_seq;

    for (auto& layer : layers_) {
        for (auto& cell : layer.cells) {
            if (cell.is_free())
                continue;
            if (cell.pos < p0 || cell.pos >= p1)
                continue;
            if (!(cell.seq_id_mask & src_bit))
                continue;

            cell.seq_id_mask |= dst_bit;
        }
    }
}

void KVCache::seq_keep(int seq_id) {
    if (seq_id < 0 || seq_id >= max_seqs_) {
        LOG_ERROR("KVCache::seq_keep: invalid seq_id " + std::to_string(seq_id));
        return;
    }
    uint32_t keep_bit = 1u << seq_id;

    for (int i = 0; i < static_cast<int>(layers_.size()); ++i) {
        auto& layer = layers_[i];

        for (auto& cell : layer.cells) {
            if (cell.is_free())
                continue;

            if (cell.seq_id_mask & keep_bit) {
                cell.seq_id_mask = keep_bit;
            } else {
                cell.pos = -1;
                cell.seq_id_mask = 0;
            }
        }

        int max_pos = -1;
        for (const auto& cell : layer.cells) {
            if (!cell.is_free() && cell.pos > max_pos) {
                max_pos = static_cast<int>(cell.pos);
            }
        }
        int new_filled = (max_pos >= 0) ? max_pos + 1 : 0;

        if (use_ring_buffer(i)) {
            layer.logical_filled = std::min(layer.logical_filled, new_filled);
            layer.dequantized_filled = std::min(layer.dequantized_filled, new_filled);
        } else {
            layer.filled = new_filled;
            layer.logical_filled = new_filled;
            layer.dequantized_filled = std::min(layer.dequantized_filled, new_filled);
        }
    }
}

int KVCache::find_slot(int layer) const {
    if (layer < 0 || layer >= static_cast<int>(layers_.size()))
        return -1;

    const auto& cells = layers_[layer].cells;
    for (int i = 0; i < static_cast<int>(cells.size()); ++i) {
        if (cells[i].is_free())
            return i;
    }
    return -1;
}

// =========================================================================
// Roadmap 2.2: defragmentation
// =========================================================================

void KVCache::move_kv_row(int layer, int from, int to) {
    auto move_store = [&](KVCacheStorage& store, void* fp8_scale) {
        size_t rb = store.row_bytes;
        if (rb == 0)
            return;

        if (store.device == DeviceType::CUDA) {
#ifdef USE_CUDA
            if (store.dtype == KVCacheDType::FP32) {
                cudaMemcpy(store.fp32_row(to), store.fp32_row(from), rb, cudaMemcpyDeviceToDevice);
            } else {
                cudaMemcpy(store.q_row(to), store.q_row(from), rb, cudaMemcpyDeviceToDevice);
            }
            if (store.tensor) {
                int kvd = kv_dim(layer);
                cudaMemcpy(static_cast<float*>(store.tensor->data()) + (size_t)to * kvd,
                           static_cast<float*>(store.tensor->data()) + (size_t)from * kvd,
                           (size_t)kvd * sizeof(float), cudaMemcpyDeviceToDevice);
            }
#endif
        } else {
            if (store.dtype == KVCacheDType::FP32) {
                std::memcpy(store.fp32_row(to), store.fp32_row(from), rb);
            } else {
                std::memcpy(store.q_row(to), store.q_row(from), rb);
            }
            if (store.tensor) {
                int kvd = kv_dim(layer);
                float* d = static_cast<float*>(store.tensor->data());
                std::memcpy(d + (size_t)to * kvd, d + (size_t)from * kvd,
                            (size_t)kvd * sizeof(float));
            }
        }

        // FP8 per-(row, kv_head) scales (contiguous CUDA path only; nullptr on CPU).
        if (fp8_scale) {
            int heads = num_kv_heads_ > 0 ? num_kv_heads_ : 1;
            size_t sz = (size_t)heads * sizeof(float);
#ifdef USE_CUDA
            if (store.device == DeviceType::CUDA) {
                cudaMemcpy(static_cast<float*>(fp8_scale) + (size_t)to * heads,
                           static_cast<float*>(fp8_scale) + (size_t)from * heads, sz,
                           cudaMemcpyDeviceToDevice);
            } else
#endif
            {
                std::memcpy(static_cast<float*>(fp8_scale) + (size_t)to * heads,
                            static_cast<float*>(fp8_scale) + (size_t)from * heads, sz);
            }
        }
    };

    move_store(layers_[layer].key_store, fp8_scale_k_.empty() ? nullptr : fp8_scale_k_[layer]);
    move_store(layers_[layer].value_store, fp8_scale_v_.empty() ? nullptr : fp8_scale_v_[layer]);
}

void KVCache::defrag() {
    for (int i = 0; i < num_layers(); ++i) {
        if (use_ring_buffer(i))
            continue;  // ring layers recycle in place; no fragmentation

        auto& kv = layers_[i];
        int n = static_cast<int>(kv.cells.size());
        int write = 0;
        for (int read = 0; read < n; ++read) {
            KVCellMeta c = kv.cells[read];
            if (c.is_free())
                continue;

            if (read == write) {
                c.pos = write;
                kv.cells[write] = c;
                ++write;
                continue;
            }

            // Move K/V row data first (read > write, so source and destination
            // rows are distinct and the source is still intact).
            move_kv_row(i, read, write);
            c.pos = write;
            kv.cells[write] = c;
            // Vacate the old slot.
            kv.cells[read].pos = -1;
            kv.cells[read].seq_id_mask = 0;
            ++write;
        }
        // Remaining slots are free and contiguous at the tail.
        for (int j = write; j < n; ++j) {
            kv.cells[j].pos = -1;
            kv.cells[j].seq_id_mask = 0;
        }

        kv.filled = write;
        kv.logical_filled = write;
        if (kv.dequantized_filled > write)
            kv.dequantized_filled = write;
    }
}

void KVCache::defrag_if_needed() {
    if (!defrag_enabled_)
        return;

    for (int i = 0; i < num_layers(); ++i) {
        if (use_ring_buffer(i))
            continue;
        const auto& cells = layers_[i].cells;
        bool seen_free = false;
        for (const auto& cell : cells) {
            if (cell.is_free()) {
                seen_free = true;
            } else if (seen_free) {
                defrag();  // fragmented: a hole precedes an alive cell
                return;
            }
        }
    }
}

int KVCache::seq_filled(int layer, int seq_id) const {
    if (layer < 0 || layer >= static_cast<int>(layers_.size()))
        return 0;
    if (seq_id < 0 || seq_id >= max_seqs_)
        return 0;

    uint32_t bit = 1u << seq_id;
    int count = 0;
    for (const auto& cell : layers_[layer].cells) {
        if (!cell.is_free() && (cell.seq_id_mask & bit)) {
            ++count;
        }
    }
    return count;
}

}  // namespace forge
