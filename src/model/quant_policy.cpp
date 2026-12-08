#include "forge/quant_policy.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

#include "forge/logger.h"
#include "forge/tensor.h"

namespace forge {

// ---- FP16 helpers ----

static inline uint16_t fp32_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(uint32_t));
    uint32_t sign = (x >> 31) & 1;
    uint32_t exp = (x >> 23) & 0xFF;
    uint32_t mant = x & 0x7FFFFF;
    uint16_t h;
    if (exp == 0xFF) {
        h = (sign << 15) | 0x7C00 | (mant ? 1 : 0);
    } else if (exp >= 143) {
        h = (sign << 15) | 0x7C00;
    } else if (exp >= 113) {
        h = (sign << 15) | ((exp - 112) << 10) | (mant >> 13);
    } else if (exp >= 103) {
        uint32_t sub_exp = 126 - exp;
        uint32_t sub_mant = (mant | 0x800000) >> (sub_exp + 13);
        h = (sign << 15) | sub_mant;
    } else {
        h = static_cast<uint16_t>(sign << 15);
    }
    return h;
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
            int e = -1;
            while (!(mant & 0x400)) {
                mant <<= 1;
                --e;
            }
            mant &= 0x3FF;
            x = (sign << 31) | ((127 + e - 14) << 23) | (mant << 13);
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

// ---- K-type scale encoding ----
// 12 bytes encode 8 pairs of (sc, m) as 6-bit unsigned values.
// Inverse of get_scale_min_k4 used in dequantize.

static void encode_scales_k4(const uint8_t sc[8], const uint8_t m[8], uint8_t* s) {
    std::memset(s, 0, 12);
    for (int j = 0; j < 4; ++j) {
        s[j] = sc[j] & 63;
        s[j + 4] = m[j] & 63;
    }
    for (int j = 4; j < 8; ++j) {
        s[j - 4] |= (sc[j] >> 4) << 6;
        s[j] |= (m[j] >> 4) << 6;
        s[j + 4] = (sc[j] & 0xF) | ((m[j] & 0xF) << 4);
    }
}

// ---- Quantize functions (CPU, flat array) ----

static void quantize_f16_cpu(const float* data, uint8_t* q_data, int n) {
    auto* qs = reinterpret_cast<uint16_t*>(q_data);
    for (int i = 0; i < n; ++i)
        qs[i] = fp32_to_fp16(data[i]);
}

static void quantize_q8_0_cpu(const float* data, uint8_t* q_data, int n) {
    constexpr int BLOCK = 32;
    int nb = (n + BLOCK - 1) / BLOCK;
    for (int b = 0; b < nb; ++b) {
        int s = b * BLOCK, e = std::min(s + BLOCK, n);
        float amax = 0;
        for (int i = s; i < e; ++i)
            amax = std::max(amax, std::fabs(data[i]));
        float d = amax / 127.0f;
        if (d == 0)
            d = 1.0f;
        float id = 1.0f / d;
        uint16_t df = fp32_to_fp16(d);
        std::memcpy(q_data + b * 34, &df, 2);
        auto* qs = reinterpret_cast<int8_t*>(q_data + b * 34 + 2);
        for (int i = 0; i < BLOCK; ++i) {
            int idx = s + i;
            qs[i] = (idx < e) ? static_cast<int8_t>(
                                    std::round(std::max(-128.0f, std::min(127.0f, data[idx] * id))))
                              : 0;
        }
    }
}

static void quantize_q4_0_cpu(const float* data, uint8_t* q_data, int n) {
    constexpr int BLOCK = 32;
    int nb = (n + BLOCK - 1) / BLOCK;
    for (int b = 0; b < nb; ++b) {
        int s = b * BLOCK, e = std::min(s + BLOCK, n);
        float amax = 0;
        for (int i = s; i < e; ++i)
            amax = std::max(amax, std::fabs(data[i]));
        float d = amax / -8.0f;
        if (d == 0)
            d = 1.0f;
        float id = 1.0f / d;
        uint16_t df = fp32_to_fp16(d);
        std::memcpy(q_data + b * 18, &df, 2);
        uint8_t* qs = q_data + b * 18 + 2;
        // Nibble is UNSIGNED and OFFSET BY 8, matching every CUDA q4_0 writer and
        // reader (launch_quantize_q4_0_matrix, quantize_row_q4_0,
        // dequant_q4_0_kernel) as well as the KV path in kv_cache.cpp. This used
        // to store a sign-extended int4, which is the same 16 levels but shifted
        // by 8 in the byte, so anything that dequantized these weights on the GPU
        // read every value 8 too large. The (int)(x + 8.5f) truncation matches the
        // CUDA writers bit for bit; std::round would differ at half-integers.
        for (int i = 0; i < 16; ++i) {
            int i0 = s + i, i1 = s + i + 16;
            // Out-of-range tail elements encode 0.0 -> nibble 8 -> decodes to 0,
            // matching the CUDA writers; short-circuiting to 0 would decode to -8*d.
            float x0 = (i0 < e) ? data[i0] * id : 0.0f;
            float x1 = (i1 < e) ? data[i1] * id : 0.0f;
            uint8_t v0 =
                static_cast<uint8_t>(std::min(15, std::max(0, static_cast<int>(x0 + 8.5f))));
            uint8_t v1 =
                static_cast<uint8_t>(std::min(15, std::max(0, static_cast<int>(x1 + 8.5f))));
            qs[i] = (v0 & 0x0F) | ((v1 & 0x0F) << 4);
        }
    }
}

// Q4_K: 144 bytes / 256 elements.
//
// Per-sub-block scale fitting against the Forge byte contract. Every decoder
// (dequantize_q4_k_row, CUDA GEMV/MMQ dot_block, fused attn, KV materialize)
// computes y = (d * sc) * q - (dmin * m) where sc/m are 6-bit UNSIGNED integer
// multipliers of the super-block d/dmin -- NOT llama.cpp's (s-32)/16. A single
// super-block scale (sc=m=1 for every 32-element sub-block) forces all sub-blocks
// to share the global range and coarsens the small ones. To let the 6-bit
// integer multiplier express FRACTIONAL-of-global sub-block scales we shrink
// d/dmin by SCALE_DIV (63) so each sub-block picks
//     sc = round(local_scale   / d_ref)     in [0,63]
//     m  = round(local_offset / dmin_ref)   in [0,63]
// and the decoder's (d * sc) then reproduces ~local_scale per sub-block. Byte
// layout is unchanged: only the super-block scale magnitude and the per-sub-block
// multiplier bytes differ, so every existing decoder reads it identically. This
// is strictly better than the all-ones scheme and needs no decoder change.
static void quantize_q4_k_cpu(const float* data, uint8_t* q_data, int n) {
    constexpr int QK = 256;
    constexpr int NMAX = 15;
    constexpr int NB_SUB = 8;
    constexpr int SUB = QK / NB_SUB;  // 32 elements per sub-block
    constexpr int SCALE_DIV = 63;     // 6-bit unsigned multiplier range
    const int nb = (n + QK - 1) / QK;
    for (int b = 0; b < nb; ++b) {
        const int bs = b * QK;
        uint8_t* block = q_data + static_cast<size_t>(b) * 144;

        // Global range over the whole 256-element super-block -> reference unit.
        float lo = 0.0f, hi = 0.0f;
        for (int i = 0; i < QK; ++i) {
            const int idx = bs + i;
            const float v = (idx < n) ? data[idx] : 0.0f;
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
        const float offset = std::max(0.0f, -lo);
        float d = (hi + offset) / float(NMAX);  // global super-block scale
        if (!(d > 0.0f))
            d = 1.0f;
        // Per-sub-block fitting needs a reference unit d/SCALE_DIV so the 6-bit
        // integer multiplier can express fractional-of-global sub-block scales.
        // If d/SCALE_DIV is too small it lands in fp16 subnormal territory and
        // fp32_to_fp16 coarsely rounds it to something >> d/SCALE_DIV, which would
        // make (d_ref_r * SCALE_DIV) overshoot d and saturate every sub-block to
        // q=0. Detect that distortion and fall back to the single super-block
        // scale (sc=m=1, which is exactly the previous behaviour) for safety.
        const float d_ref = d / float(SCALE_DIV);
        const uint16_t df_cand = fp32_to_fp16(d_ref);
        const float d_ref_r = fp16_to_fp32(df_cand);
        const float d_ref_scaled = d_ref_r * float(SCALE_DIV);
        const bool subblock =
            (d_ref_r > 0.0f) && (0.5f * d <= d_ref_scaled) && (d_ref_scaled <= 2.0f * d);
        const float scale_unit = subblock ? d_ref_r : d;
        const float off_unit = subblock ? (offset / float(SCALE_DIV)) : offset;
        const uint16_t df = subblock ? df_cand : fp32_to_fp16(d);
        const uint16_t dminf = fp32_to_fp16(off_unit);
        std::memcpy(block, &df, 2);
        std::memcpy(block + 2, &dminf, 2);

        const float off_unit_r = fp16_to_fp32(dminf);

        uint8_t sc[NB_SUB], m[NB_SUB];
        uint8_t L[QK];
        for (int j = 0; j < NB_SUB; ++j) {
            float slo = 0.0f, shi = 0.0f;
            for (int l = 0; l < SUB; ++l) {
                const int idx = bs + j * SUB + l;
                const float v = (idx < n) ? data[idx] : 0.0f;
                slo = std::min(slo, v);
                shi = std::max(shi, v);
            }
            const float soffset = std::max(0.0f, -slo);
            if (!subblock) {
                sc[j] = 1;
                m[j] = 1;
            } else {
                const float sd = (shi + soffset) / float(NMAX);  // optimal sub-block scale
                int s = static_cast<int>(std::round(sd / scale_unit));
                int mm =
                    (off_unit_r > 0.0f) ? static_cast<int>(std::round(soffset / off_unit_r)) : 0;
                s = std::max(0, std::min(SCALE_DIV, s));
                mm = std::max(0, std::min(SCALE_DIV, mm));
                sc[j] = static_cast<uint8_t>(s);
                m[j] = static_cast<uint8_t>(mm);
            }
            // Quantize with the EXACT scale the decoder will apply (scale_unit * s),
            // so the encoded bytes decode to exactly what we quantized.
            const float scale_j = scale_unit * static_cast<float>(sc[j]);
            const float off_j = off_unit_r * static_cast<float>(m[j]);
            for (int l = 0; l < SUB; ++l) {
                const int idx = bs + j * SUB + l;
                const float v = (idx < n) ? data[idx] : 0.0f;
                int q = (scale_j > 0.0f) ? static_cast<int>(std::round((v + off_j) / scale_j)) : 0;
                L[j * SUB + l] = static_cast<uint8_t>(std::max(0, std::min(NMAX, q)));
            }
        }

        encode_scales_k4(sc, m, block + 4);

        uint8_t* qs = block + 16;
        for (int g = 0; g < 4; ++g)
            for (int l = 0; l < 32; ++l)
                qs[g * 32 + l] = static_cast<uint8_t>(L[g * 64 + l] | (L[g * 64 + 32 + l] << 4));
    }
}

// Q5_K: 176 bytes / 256 elements. Same per-sub-block contract as Q4_K (5-bit
// quants: low 4 bits in ql, 5th bit in qh; decoder y = (d*sc)*q - (dmin*m),
// q = ql_nibble + 16*qh_bit in [0,31]). Only the super-block scale magnitude
// and the per-sub-block multiplier bytes change; layout is identical.
static void quantize_q5_k_cpu(const float* data, uint8_t* q_data, int n) {
    constexpr int QK = 256;
    constexpr int NMAX = 31;
    constexpr int NB_SUB = 8;
    constexpr int SUB = QK / NB_SUB;  // 32 elements per sub-block
    constexpr int SCALE_DIV = 63;     // 6-bit unsigned multiplier range
    const int nb = (n + QK - 1) / QK;
    for (int b = 0; b < nb; ++b) {
        const int bs = b * QK;
        uint8_t* block = q_data + static_cast<size_t>(b) * 176;

        float lo = 0.0f, hi = 0.0f;
        for (int i = 0; i < QK; ++i) {
            const int idx = bs + i;
            const float v = (idx < n) ? data[idx] : 0.0f;
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
        const float offset = std::max(0.0f, -lo);
        float d = (hi + offset) / float(NMAX);
        if (!(d > 0.0f))
            d = 1.0f;
        const float d_ref = d / float(SCALE_DIV);
        const uint16_t df_cand = fp32_to_fp16(d_ref);
        const float d_ref_r = fp16_to_fp32(df_cand);
        const float d_ref_scaled = d_ref_r * float(SCALE_DIV);
        const bool subblock =
            (d_ref_r > 0.0f) && (0.5f * d <= d_ref_scaled) && (d_ref_scaled <= 2.0f * d);
        const float scale_unit = subblock ? d_ref_r : d;
        const float off_unit = subblock ? (offset / float(SCALE_DIV)) : offset;
        const uint16_t df = subblock ? df_cand : fp32_to_fp16(d);
        const uint16_t dminf = fp32_to_fp16(off_unit);
        std::memcpy(block, &df, 2);
        std::memcpy(block + 2, &dminf, 2);

        const float off_unit_r = fp16_to_fp32(dminf);

        uint8_t sc[NB_SUB], m[NB_SUB];
        uint8_t L[QK];
        for (int j = 0; j < NB_SUB; ++j) {
            float slo = 0.0f, shi = 0.0f;
            for (int l = 0; l < SUB; ++l) {
                const int idx = bs + j * SUB + l;
                const float v = (idx < n) ? data[idx] : 0.0f;
                slo = std::min(slo, v);
                shi = std::max(shi, v);
            }
            const float soffset = std::max(0.0f, -slo);
            if (!subblock) {
                sc[j] = 1;
                m[j] = 1;
            } else {
                const float sd = (shi + soffset) / float(NMAX);
                int s = static_cast<int>(std::round(sd / scale_unit));
                int mm =
                    (off_unit_r > 0.0f) ? static_cast<int>(std::round(soffset / off_unit_r)) : 0;
                s = std::max(0, std::min(SCALE_DIV, s));
                mm = std::max(0, std::min(SCALE_DIV, mm));
                sc[j] = static_cast<uint8_t>(s);
                m[j] = static_cast<uint8_t>(mm);
            }
            const float scale_j = scale_unit * static_cast<float>(sc[j]);
            const float off_j = off_unit_r * static_cast<float>(m[j]);
            for (int l = 0; l < SUB; ++l) {
                const int idx = bs + j * SUB + l;
                const float v = (idx < n) ? data[idx] : 0.0f;
                int q = (scale_j > 0.0f) ? static_cast<int>(std::round((v + off_j) / scale_j)) : 0;
                L[j * SUB + l] = static_cast<uint8_t>(std::max(0, std::min(NMAX, q)));
            }
        }

        encode_scales_k4(sc, m, block + 4);

        uint8_t* qh = block + 16;
        uint8_t* ql = block + 48;
        std::memset(qh, 0, 32);
        // 4 groups of 64 elements; qh[l] bit (2*g) / (2*g+1) is the 5th bit
        // of element g*64+l / g*64+32+l (matches dequantize_q5_k_row).
        for (int g = 0; g < 4; ++g) {
            for (int l = 0; l < 32; ++l) {
                const uint8_t a = L[g * 64 + l];
                const uint8_t c = L[g * 64 + 32 + l];
                ql[g * 32 + l] = static_cast<uint8_t>((a & 0xF) | ((c & 0xF) << 4));
                if (a & 0x10)
                    qh[l] |= static_cast<uint8_t>(1u << (2 * g));
                if (c & 0x10)
                    qh[l] |= static_cast<uint8_t>(1u << (2 * g + 1));
            }
        }
    }
}

// Q6_K: 210 bytes / 256 elements. Layout ql[128] + qh[64] + sc[16] + d[2].
// Symmetric (no offset): every decoder computes y = (d * sb) * q with q in
// [-32,31] and sb a signed 8-bit multiplier (only 0..127 used) of the
// super-block d. Same per-sub-block fitting as Q4_K/Q5_K: shrink d by
// SCALE_DIV (127) and let each 16-element sub-block pick
//     sb = round(local_scale / d_ref)   in [0,127]
// so the decoder's (d * sb) reproduces the sub-block's own scale. Layout and
// ql/qh packing are unchanged.
static void quantize_q6_k_cpu(const float* data, uint8_t* q_data, int n) {
    constexpr int QK = 256;
    constexpr int NMAX = 31;
    constexpr int NB_SUB = 16;
    constexpr int SUB = QK / NB_SUB;  // 16 elements per sub-block
    constexpr int SCALE_DIV = 127;    // int8 positive multiplier range
    const int nb = (n + QK - 1) / QK;
    for (int b = 0; b < nb; ++b) {
        const int bs = b * QK;
        uint8_t* block = q_data + static_cast<size_t>(b) * 210;
        uint8_t* ql = block;
        uint8_t* qh = ql + 128;
        int8_t* sc = reinterpret_cast<int8_t*>(qh + 64);

        float max_abs = 0.0f;
        for (int i = 0; i < QK; ++i) {
            const int idx = bs + i;
            if (idx < n)
                max_abs = std::max(max_abs, std::fabs(data[idx]));
        }
        float d = max_abs / float(NMAX);  // global super-block scale
        if (!(d > 0.0f))
            d = 1.0f;
        // Per-sub-block fitting needs d/SCALE_DIV as reference unit. If that is
        // too small for fp16 (it would come back grossly distorted, overshooting
        // d), fall back to the single super-block scale (sb=1) for safety.
        const float d_ref = d / float(SCALE_DIV);
        const uint16_t df_cand = fp32_to_fp16(d_ref);
        const float d_ref_r = fp16_to_fp32(df_cand);
        const float d_ref_scaled = d_ref_r * float(SCALE_DIV);
        const bool subblock =
            (d_ref_r > 0.0f) && (0.5f * d <= d_ref_scaled) && (d_ref_scaled <= 2.0f * d);
        const float scale_unit = subblock ? d_ref_r : d;
        const uint16_t df = subblock ? df_cand : fp32_to_fp16(d);

        uint8_t L[QK];
        for (int j = 0; j < NB_SUB; ++j) {
            float smax = 0.0f;
            for (int l = 0; l < SUB; ++l) {
                const int idx = bs + j * SUB + l;
                if (idx < n)
                    smax = std::max(smax, std::fabs(data[idx]));
            }
            const float sd = smax / float(NMAX);  // optimal sub-block scale
            int s = subblock ? static_cast<int>(std::round(sd / scale_unit)) : 1;
            s = std::max(0, std::min(SCALE_DIV, s));
            sc[j] = static_cast<int8_t>(s);
            const float scale_j = scale_unit * static_cast<float>(s);
            // Decoder extracts a 6-bit value and subtracts 32, so store the
            // symmetric zero at q=32.
            for (int l = 0; l < SUB; ++l) {
                const int idx = bs + j * SUB + l;
                const float v = (idx < n) ? data[idx] : 0.0f;
                int q = (scale_j > 0.0f) ? static_cast<int>(std::round(v / scale_j)) + 32 : 32;
                L[j * SUB + l] = static_cast<uint8_t>(std::max(0, std::min(63, q)));
            }
        }
        // 2 groups of 128 elements; ql low/high nibble and qh 2-bit high parts
        // exactly mirror dequantize_q6_k_row's q1/q2/q3/q4 extraction.
        for (int g = 0; g < 2; ++g) {
            uint8_t* ql_g = ql + g * 64;
            uint8_t* qh_g = qh + g * 32;
            for (int l = 0; l < 32; ++l) {
                const uint8_t a = L[g * 128 + 0 + l];
                const uint8_t c = L[g * 128 + 32 + l];
                const uint8_t e = L[g * 128 + 64 + l];
                const uint8_t f = L[g * 128 + 96 + l];
                ql_g[l] = static_cast<uint8_t>((a & 0xF) | ((e & 0xF) << 4));
                ql_g[l + 32] = static_cast<uint8_t>((c & 0xF) | ((f & 0xF) << 4));
                qh_g[l] = static_cast<uint8_t>(((a >> 4) & 3) | (((c >> 4) & 3) << 2) |
                                               (((e >> 4) & 3) << 4) | (((f >> 4) & 3) << 6));
            }
        }
        std::memcpy(sc + 16, &df, 2);
    }
}

// ---- Q2_K / Q3_K CPU quantizers (load-side requant targets) ----
// 端口自 llama.cpp quantize_row_q{N}_K_ref，与 dequantize_q{N}_k_row 互逆。
// 仅用于 requant_tensor 的加载侧格式转换（零 CUDA）。

static inline int nearest_int(float fval) {
    float val = fval + 12582912.f;
    int i;
    std::memcpy(&i, &val, sizeof(int));
    return (i & 0x007fffff) - 0x00400000;
}

// 子块标量化（Q2_K 用）：返回步长 scale，并通过 the_min 输出偏移 (-min)。
static float make_qkx2_quants(int n, int nmax, const float* x, const float* weights, uint8_t* L,
                              float* the_min, uint8_t* Laux, float rmin, float rdelta, int nstep,
                              bool use_mad) {
    float min = x[0];
    float max = x[0];
    float sum_w = weights[0];
    float sum_x = sum_w * x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] < min)
            min = x[i];
        if (x[i] > max)
            max = x[i];
        float w = weights[i];
        sum_w += w;
        sum_x += w * x[i];
    }
    if (min > 0)
        min = 0;
    if (max == min) {
        for (int i = 0; i < n; ++i)
            L[i] = 0;
        *the_min = -min;
        return 0.f;
    }
    float iscale = nmax / (max - min);
    float scale = 1 / iscale;
    float best_error = 0;
    for (int i = 0; i < n; ++i) {
        int l = nearest_int(iscale * (x[i] - min));
        L[i] = static_cast<uint8_t>(std::max(0, std::min(nmax, l)));
        float diff = scale * L[i] + min - x[i];
        diff = use_mad ? std::fabs(diff) : diff * diff;
        best_error += weights[i] * diff;
    }
    if (nstep < 1) {
        *the_min = -min;
        return scale;
    }
    for (int is = 0; is <= nstep; ++is) {
        iscale = (rmin + rdelta * is + nmax) / (max - min);
        float sum_l = 0, sum_l2 = 0, sum_xl = 0;
        for (int i = 0; i < n; ++i) {
            int l = nearest_int(iscale * (x[i] - min));
            l = std::max(0, std::min(nmax, l));
            Laux[i] = static_cast<uint8_t>(l);
            float w = weights[i];
            sum_l += w * l;
            sum_l2 += w * l * l;
            sum_xl += w * l * x[i];
        }
        float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 0) {
            float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D;
            float this_min = (sum_l2 * sum_x - sum_l * sum_xl) / D;
            if (this_min > 0) {
                this_min = 0;
                this_scale = sum_xl / sum_l2;
            }
            float cur_error = 0;
            for (int i = 0; i < n; ++i) {
                float diff = this_scale * Laux[i] + this_min - x[i];
                diff = use_mad ? std::fabs(diff) : diff * diff;
                cur_error += weights[i] * diff;
            }
            if (cur_error < best_error) {
                for (int i = 0; i < n; ++i)
                    L[i] = Laux[i];
                best_error = cur_error;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    *the_min = -min;
    return scale;
}

// 子块标量化（Q3_K 用）：do_rmse=true 路径。
static float make_q3_quants(int n, int nmax, const float* x, int8_t* L, bool do_rmse) {
    float max = 0;
    float amax = 0;
    for (int i = 0; i < n; ++i) {
        float ax = std::fabs(x[i]);
        if (ax > amax) {
            amax = ax;
            max = x[i];
        }
    }
    if (amax < 1e-15f) {
        for (int i = 0; i < n; ++i)
            L[i] = 0;
        return 0.f;
    }
    float iscale = -nmax / max;
    if (do_rmse) {
        float sumlx = 0, suml2 = 0;
        for (int i = 0; i < n; ++i) {
            int l = nearest_int(iscale * x[i]);
            l = std::max(-nmax, std::min(nmax - 1, l));
            L[i] = static_cast<int8_t>(l);
            float w = x[i] * x[i];
            sumlx += w * x[i] * l;
            suml2 += w * l * l;
        }
        for (int itry = 0; itry < 5; ++itry) {
            int n_changed = 0;
            for (int i = 0; i < n; ++i) {
                float w = x[i] * x[i];
                float slx = sumlx - w * x[i] * L[i];
                if (slx > 0) {
                    float sl2 = suml2 - w * L[i] * L[i];
                    int new_l = nearest_int(x[i] * sl2 / slx);
                    new_l = std::max(-nmax, std::min(nmax - 1, new_l));
                    if (new_l != L[i]) {
                        slx += w * x[i] * new_l;
                        sl2 += w * new_l * new_l;
                        if (sl2 > 0 && slx * slx * suml2 > sumlx * sumlx * sl2) {
                            L[i] = static_cast<int8_t>(new_l);
                            sumlx = slx;
                            suml2 = sl2;
                            ++n_changed;
                        }
                    }
                }
            }
            if (!n_changed)
                break;
        }
        for (int i = 0; i < n; ++i)
            L[i] = static_cast<int8_t>(L[i] + nmax);
        return suml2 > 0.0f ? sumlx / suml2 : 0.0f;
    }
    for (int i = 0; i < n; ++i) {
        int l = nearest_int(iscale * x[i]);
        l = std::max(-nmax, std::min(nmax - 1, l));
        L[i] = static_cast<int8_t>(l + nmax);
    }
    return 1 / iscale;
}

static void quantize_q2_k_cpu(const float* data, uint8_t* q_data, int n) {
    constexpr int QK_K = 256;
    constexpr int BLK = 84;
    int nb = (n + QK_K - 1) / QK_K;
    for (int b = 0; b < nb; ++b) {
        int bs = b * QK_K;
        uint8_t* block = q_data + b * BLK;
        float xbuf[QK_K];
        int count = std::min(QK_K, n - bs);
        for (int i = 0; i < QK_K; ++i)
            xbuf[i] = (i < count) ? data[bs + i] : 0.0f;
        const float* x = xbuf;

        uint8_t L[QK_K];
        std::memset(L, 0, sizeof(L));
        uint8_t Laux[16];
        float weights[16], mins[QK_K / 16], scales[QK_K / 16];
        const float q4scale = 15.f;

        float max_scale = 0, max_min = 0;
        for (int j = 0; j < QK_K / 16; ++j) {
            for (int l = 0; l < 16; ++l)
                weights[l] = std::fabs(x[16 * j + l]);
            scales[j] = make_qkx2_quants(16, 3, x + 16 * j, weights, L + 16 * j, &mins[j], Laux,
                                         -0.5f, 0.1f, 15, true);
            if (scales[j] > max_scale)
                max_scale = scales[j];
            if (mins[j] > max_min)
                max_min = mins[j];
        }

        uint8_t sb[16];
        std::memset(sb, 0, 16);
        if (max_scale > 0) {
            float iscale = q4scale / max_scale;
            for (int j = 0; j < 16; ++j)
                sb[j] = static_cast<uint8_t>(
                    std::max(0, std::min(15, nearest_int(iscale * scales[j]))));
            uint16_t df = fp32_to_fp16(max_scale / q4scale);
            std::memcpy(block + 80, &df, 2);
        } else {
            uint16_t df = fp32_to_fp16(0.f);
            std::memcpy(block + 80, &df, 2);
        }
        if (max_min > 0) {
            float iscale = q4scale / max_min;
            for (int j = 0; j < 16; ++j)
                sb[j] |= static_cast<uint8_t>(
                    std::max(0, std::min(15, nearest_int(iscale * mins[j]))) << 4);
            uint16_t dmf = fp32_to_fp16(max_min / q4scale);
            std::memcpy(block + 82, &dmf, 2);
        } else {
            uint16_t dmf = fp32_to_fp16(0.f);
            std::memcpy(block + 82, &dmf, 2);
        }

        for (int j = 0; j < 16; ++j) {
            float d = fp16_to_fp32(*reinterpret_cast<uint16_t*>(block + 80)) * (sb[j] & 0xF);
            if (d == 0)
                continue;
            float dm = fp16_to_fp32(*reinterpret_cast<uint16_t*>(block + 82)) * (sb[j] >> 4);
            for (int ii = 0; ii < 16; ++ii) {
                int l = nearest_int((x[16 * j + ii] + dm) / d);
                l = std::max(0, std::min(3, l));
                L[16 * j + ii] = static_cast<uint8_t>(l);
            }
        }

        uint8_t qs[64];
        std::memset(qs, 0, 64);
        for (int j = 0; j < QK_K; j += 128) {
            for (int l = 0; l < 32; ++l)
                qs[j / 4 + l] = static_cast<uint8_t>(L[j + l] | (L[j + l + 32] << 2) |
                                                     (L[j + l + 64] << 4) | (L[j + l + 96] << 6));
        }
        std::memcpy(block, sb, 16);
        std::memcpy(block + 16, qs, 64);
    }
}

static void quantize_q3_k_cpu(const float* data, uint8_t* q_data, int n) {
    constexpr int QK_K = 256;
    constexpr int BLK = 110;
    int nb = (n + QK_K - 1) / QK_K;
    for (int b = 0; b < nb; ++b) {
        int bs = b * QK_K;
        uint8_t* block = q_data + b * BLK;
        float xbuf[QK_K];
        int count = std::min(QK_K, n - bs);
        for (int i = 0; i < QK_K; ++i)
            xbuf[i] = (i < count) ? data[bs + i] : 0.0f;
        const float* x = xbuf;

        int8_t L[QK_K];
        std::memset(L, 0, sizeof(L));
        float scales[QK_K / 16];

        float max_scale = 0, amax = 0;
        for (int j = 0; j < QK_K / 16; ++j) {
            scales[j] = make_q3_quants(16, 4, x + 16 * j, L + 16 * j, true);
            float scale = std::fabs(scales[j]);
            if (scale > amax) {
                amax = scale;
                max_scale = scales[j];
            }
        }

        uint8_t sb[12];
        std::memset(sb, 0, 12);
        if (max_scale) {
            float iscale = -32.f / max_scale;
            for (int j = 0; j < QK_K / 16; ++j) {
                int8_t l = static_cast<int8_t>(nearest_int(iscale * scales[j]));
                l = static_cast<int8_t>(std::max(-32, std::min(31, (int)l)) + 32);
                if (j < 8)
                    sb[j] = l & 0xF;
                else
                    sb[j - 8] |= ((l & 0xF) << 4);
                l >>= 4;
                sb[j % 4 + 8] |= (l << (2 * (j / 4)));
            }
            uint16_t df = fp32_to_fp16(1 / iscale);
            std::memcpy(block + 108, &df, 2);
        } else {
            uint16_t df = fp32_to_fp16(0.f);
            std::memcpy(block + 108, &df, 2);
        }

        for (int j = 0; j < QK_K / 16; ++j) {
            int8_t sc =
                j < 8 ? static_cast<int8_t>(sb[j] & 0xF) : static_cast<int8_t>(sb[j - 8] >> 4);
            sc = static_cast<int8_t>((sc | (((sb[8 + j % 4] >> (2 * (j / 4))) & 3) << 4)) - 32);
            float d = fp16_to_fp32(*reinterpret_cast<uint16_t*>(block + 108)) * sc;
            if (!d)
                continue;
            for (int ii = 0; ii < 16; ++ii) {
                int l = nearest_int(x[16 * j + ii] / d);
                l = std::max(-4, std::min(3, l));
                L[16 * j + ii] = static_cast<int8_t>(l + 4);
            }
        }

        uint8_t hmask[32];
        std::memset(hmask, 0, 32);
        int m = 0;
        uint8_t hm = 1;
        for (int j = 0; j < QK_K; ++j) {
            if (L[j] > 3) {
                hmask[m] |= hm;
                L[j] -= 4;
            }
            if (++m == QK_K / 8) {
                m = 0;
                hm <<= 1;
            }
        }
        uint8_t qs[64];
        std::memset(qs, 0, 64);
        for (int j = 0; j < QK_K; j += 128) {
            for (int l = 0; l < 32; ++l)
                qs[j / 4 + l] = static_cast<uint8_t>(L[j + l] | (L[j + l + 32] << 2) |
                                                     (L[j + l + 64] << 4) | (L[j + l + 96] << 6));
        }
        std::memcpy(block, hmask, 32);
        std::memcpy(block + 32, qs, 64);
        std::memcpy(block + 96, sb, 12);
    }
}

// ---- Dispatch ----

static bool quantize_dispatch(const float* fp32_data, uint8_t* q_data, int64_t numel, DataType dt) {
    int n = static_cast<int>(numel);
    switch (dt) {
    case DataType::FP16:
        quantize_f16_cpu(fp32_data, q_data, n);
        return true;
    case DataType::Q4_0:
        quantize_q4_0_cpu(fp32_data, q_data, n);
        return true;
    case DataType::Q8_0:
        quantize_q8_0_cpu(fp32_data, q_data, n);
        return true;
    case DataType::Q4_K:
        quantize_q4_k_cpu(fp32_data, q_data, n);
        return true;
    case DataType::Q5_K:
        quantize_q5_k_cpu(fp32_data, q_data, n);
        return true;
    case DataType::Q6_K:
        quantize_q6_k_cpu(fp32_data, q_data, n);
        return true;
    case DataType::Q2_K:
        quantize_q2_k_cpu(fp32_data, q_data, n);
        return true;
    case DataType::Q3_K:
        quantize_q3_k_cpu(fp32_data, q_data, n);
        return true;
    default:
        return false;
    }
}

// ---- select_quant_type: 按 GGUF tensor 名称模式匹配 ----

DataType select_quant_type(const QuantPolicy& policy, const std::string& name) {
    // 每类槽位仅在“显式区别于 default_type”时覆盖，否则回落默认，避免未设置的
    // 槽位被误判为覆盖（与 QuantPolicy::enabled 的语义对称）。
    // 注意：MoE 专家权重的名字（ffn_*_exps）包含 ffn_gate/up/down 子串，必须在
    // 通用 ffn_* 分支之前匹配；attn_q_norm 等 norm 不应被 attn_q 命中，故用带点的
    // 子串精确匹配投影权重。
    auto cat = [&](DataType t) { return t != policy.default_type ? t : policy.default_type; };
    if (name.find(".ffn_gate_exps.") != std::string::npos ||
        name.find(".ffn_up_exps.") != std::string::npos ||
        name.find(".ffn_down_exps.") != std::string::npos)
        return cat(policy.moe_expert_type);
    // latent-MoE 瓶颈投影（muse-spark: ffn_latent_down / ffn_latent_up）。
    if (name.find(".ffn_latent_down.") != std::string::npos ||
        name.find(".ffn_latent_up.") != std::string::npos)
        return cat(policy.ffn_latent_type);
    if (name == "output.weight")
        return cat(policy.output_type);
    if (name.find("token_embd.") != std::string::npos)
        return cat(policy.emb_type);
    // attention 输出门（muse-spark: attn_gate，源文件为 Q8_0）。
    if (name.find(".attn_gate.") != std::string::npos)
        return cat(policy.attn_gate_type);
    if (name.find(".attn_v.") != std::string::npos)
        return cat(policy.attn_wv_type);
    if (name.find(".attn_q.") != std::string::npos || name.find(".attn_k.") != std::string::npos)
        return cat(policy.attn_qk_type);
    if (name.find(".ffn_gate.") != std::string::npos)
        return cat(policy.ffn_gate_type);
    if (name.find(".ffn_up.") != std::string::npos)
        return cat(policy.ffn_up_type);
    if (name.find(".ffn_down.") != std::string::npos)
        return cat(policy.ffn_down_type);
    return policy.default_type;
}

// ---- requant_tensor: dequant → FP32 → re-quant ----

// Row-parallel helper for requantization. Every row is an independent run of
// 256-element blocks, so splitting on rows produces bit-identical results to
// the serial loop. Requantizing a whole model serially cost ~1.8 s of startup
// (e.g. --quant-policy q8_to_q4); this brings it down to a few hundred ms.
template <typename Fn>
static void parallel_rows(int64_t n, Fn fn) {
    if (n <= 0)
        return;
    unsigned hw = std::thread::hardware_concurrency();
    int64_t nth = std::max<int64_t>(1, static_cast<int64_t>(hw ? hw : 1));
    nth = std::min(nth, n);
    if (nth <= 1) {
        fn(int64_t{0}, n);
        return;
    }
    const int64_t chunk = (n + nth - 1) / nth;
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(nth - 1));
    for (int64_t t = 1; t < nth; ++t) {
        const int64_t b = std::min(n, t * chunk);
        const int64_t e = std::min(n, b + chunk);
        if (b >= e)
            break;
        workers.emplace_back([&fn, b, e] { fn(b, e); });
    }
    fn(int64_t{0}, std::min(n, chunk));
    for (auto& w : workers)
        w.join();
}

TensorPtr requant_tensor(const TensorPtr& src, DataType target_type) {
    if (!src || src->dtype() == target_type)
        return src;

    // 确保源数据在 CPU
    TensorPtr cpu_src = src;
    if (src->device() == DeviceType::CUDA) {
        cpu_src = std::make_shared<Tensor>(src->dtype(), src->shape(), DeviceType::CPU);
        cpu_src->copy_from(*src);
    }

    int64_t numel = src->numel();
    int64_t n_rows = src->shape().size() >= 2 ? src->shape()[0] : 1;
    int64_t K = numel / n_rows;

    // Step 1: Dequantize 到 FP32
    auto fp32 = std::make_shared<Tensor>(DataType::FP32, src->shape(), DeviceType::CPU);
    float* fp32_data = static_cast<float*>(fp32->data());

    if (cpu_src->dtype() == DataType::FP32) {
        std::memcpy(fp32_data, cpu_src->data(), numel * sizeof(float));
    } else if (cpu_src->dtype() == DataType::FP16) {
        auto* src16 = static_cast<const uint16_t*>(cpu_src->data());
        parallel_rows(n_rows, [&](int64_t b, int64_t e) {
            for (int64_t i = b * K; i < e * K; ++i)
                fp32_data[i] = fp16_to_fp32(src16[i]);
        });
    } else if (is_quantized_type(cpu_src->dtype())) {
        auto dequant_fn = get_dequant_row_fn(cpu_src->dtype());
        if (!dequant_fn) {
            LOG_WARN("requant_tensor: no dequant for " + dtype_name(cpu_src->dtype()));
            return src;
        }
        auto* q_data = static_cast<const uint8_t*>(cpu_src->data());
        // NOTE: dequant_fn writes each row to dst[0..K) (uses `row` only for the
        // *source* offset), so the destination must be advanced per row.
        parallel_rows(n_rows, [&](int64_t b, int64_t e) {
            for (int64_t r = b; r < e; ++r)
                dequant_fn(q_data, fp32_data + r * K, static_cast<int>(K), static_cast<int>(r));
        });
    } else {
        LOG_WARN("requant_tensor: unsupported source type " + dtype_name(cpu_src->dtype()));
        return src;
    }

    // Step 2: Quantize 到目标类型（按行并行，与整张量调用等价）
    auto result = std::make_shared<Tensor>(target_type, src->shape(), DeviceType::CPU);
    auto* out = static_cast<uint8_t*>(result->data());
    const int64_t block_el = dtype_block_elements(target_type);
    const int64_t block_sz = dtype_block_size(target_type);
    const bool per_row = block_el > 0 && block_sz > 0 && K % block_el == 0;
    if (per_row) {
        const int64_t row_bytes = (K / block_el) * block_sz;
        std::atomic<bool> ok{true};
        parallel_rows(n_rows, [&](int64_t b, int64_t e) {
            for (int64_t r = b; r < e; ++r) {
                if (!quantize_dispatch(fp32_data + r * K, out + r * row_bytes, K, target_type)) {
                    ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
        });
        if (!ok.load()) {
            LOG_WARN("requant_tensor: no quantize for target " + dtype_name(target_type));
            return src;
        }
    } else if (!quantize_dispatch(fp32_data, out, numel, target_type)) {
        LOG_WARN("requant_tensor: no quantize for target " + dtype_name(target_type));
        return src;
    }

    LOG_INFO("requant: " + dtype_name(src->dtype()) + " -> " + dtype_name(target_type) + " (" +
             std::to_string(numel) + " elements)");
    return result;
}

}  // namespace forge
