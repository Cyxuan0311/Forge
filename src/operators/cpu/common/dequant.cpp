// Scalar dequant row functions (architecture-independent).
// Split out of matmul.cpp during the arch-split refactor (see cpu_arch_split_plan.md).
// Referenced by forge::data_type_traits[].dequant_row via quant_traits.cpp.
#include "dequant.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#include "quant_helpers.h"
#include "quant_tables.h"
#include "quant_tables_iq13.h"
#include "scalar.h"

namespace forge {
namespace ops {

static constexpr int QK_K = 256;

static inline float fp16_to_fp32(uint16_t bits) {
    uint32_t sign = (bits >> 15) & 1;
    uint32_t exponent = (bits >> 10) & 0x1F;
    uint32_t mantissa = bits & 0x3FF;
    if (exponent == 0) {
        if (mantissa == 0)
            return 0.0f;
        float v = std::ldexp(static_cast<float>(mantissa) / 1024.0f, -14);
        return sign ? -v : v;
    }
    float v = std::ldexp((1.0f + static_cast<float>(mantissa) / 1024.0f),
                         static_cast<int>(exponent) - 15);
    return sign ? -v : v;
}

// E2M1 FP4 values (doubled), shared by MXFP4/NVFP4: kvalues = 2 * E2M1_float.
static const float kvalues_fp4[16] = {0.0f, 1.0f,  2.0f,  3.0f,  4.0f,  6.0f,  8.0f,  12.0f,
                                      0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f};

// Unsigned E4M3 scale (bias 7, 3 mantissa bits); returns value * 0.5 to match
// the doubled kvalues_fp4 convention (product = real_scale * real_E2M1_value).
static inline float ue4m3_to_fp32(uint8_t x) {
    if (x == 0 || x == 0x7F)
        return 0.0f;
    int exp = (x >> 3) & 0xF, man = x & 0x7;
    float raw =
        (exp == 0) ? std::ldexp((float)man, -9) : std::ldexp(1.0f + (float)man / 8.0f, exp - 7);
    return raw * 0.5f;
}

// GGML NVFP4: 64 elements per 36-byte block: 4 UE4M3 scales (one per 16-element
// sub-block) + 32 bytes of E2M1 nibbles (low nibble first, two per byte).
void dequantize_nvfp4_row(const uint8_t* q_data, float* out, int K, int row) {
    const int BLOCK = 36;
    int blocks_per_row = (K + 63) / 64;
    const uint8_t* row_ptr = q_data + (size_t)row * blocks_per_row * BLOCK;
    for (int bi = 0; bi < blocks_per_row; ++bi) {
        const uint8_t* b = row_ptr + bi * BLOCK;
        int base = bi * 64;
        for (int s = 0; s < 4; ++s) {
            float d = ue4m3_to_fp32(b[s]);
            for (int j = 0; j < 8; ++j) {
                uint8_t qv = b[4 + s * 8 + j];
                int lo = base + s * 16 + j, hi = lo + 8;
                if (lo < K)
                    out[lo] = d * kvalues_fp4[qv & 0xF];
                if (hi < K)
                    out[hi] = d * kvalues_fp4[qv >> 4];
            }
        }
    }
}

// GGML TQ1_0: 256 trits per 54-byte block (48 qs + 4 qh + fp16 scale).
// Three level-major runs: qs[0..32] stride 32 (160 trits), qs[32..48] stride
// 16 (80 trits), qh[0..4] stride 4 (16 trits). Base-3 codes use the reference
// fixed-point decode with u8 wraparound; no Hadamard transform is involved.
void dequantize_tq1_0_row(const uint8_t* q_data, float* out, int K, int row) {
    constexpr int BLK = 256;
    constexpr int B_BYTES = 54;
    static const int kPow3[6] = {1, 3, 9, 27, 81, 243};
    const int blocks_per_row = (K + BLK - 1) / BLK;
    const uint8_t* row_ptr = q_data + static_cast<size_t>(row) * blocks_per_row * B_BYTES;

    auto trit = [](uint8_t b, int level) -> int {
        const uint8_t q = static_cast<uint8_t>(static_cast<int>(b) * kPow3[level]);
        return static_cast<int>((static_cast<uint16_t>(q) * 3u) >> 8) - 1;
    };
    for (int bi = 0; bi < blocks_per_row; ++bi) {
        const uint8_t* b = row_ptr + bi * B_BYTES;
        uint16_t d_bits;
        std::memcpy(&d_bits, b + 52, sizeof(d_bits));
        const float d = fp16_to_fp32(d_bits);
        const int base = bi * BLK;
        for (int n = 0; n < 5; ++n)
            for (int m = 0; m < 32 && base + n * 32 + m < K; ++m)
                out[base + n * 32 + m] = d * static_cast<float>(trit(b[m], n));
        for (int n = 0; n < 5; ++n)
            for (int m = 0; m < 16 && base + 160 + n * 16 + m < K; ++m)
                out[base + 160 + n * 16 + m] = d * static_cast<float>(trit(b[32 + m], n));
        for (int n = 0; n < 4; ++n)
            for (int j = 0; j < 4 && base + 240 + n * 4 + j < K; ++j)
                out[base + 240 + n * 4 + j] = d * static_cast<float>(trit(b[48 + j], n));
    }
}

// GGML Q2_0: 64 elements per 18-byte block (fp16 scale d + 16 bytes of 2-bit values).
// Packed 4 values per byte, low bits first; 2-bit code {0,1,2,3} maps to {-1,0,1,2}.
void dequantize_q2_0_row(const uint8_t* q_data, float* out, int K, int row) {
    const int Q2_0_BLOCK_SIZE = 18;
    int blocks_per_row = (K + 63) / 64;
    const uint8_t* row_ptr = q_data + (size_t)row * blocks_per_row * Q2_0_BLOCK_SIZE;
    for (int bi = 0; bi < blocks_per_row; ++bi) {
        const uint8_t* block_ptr = row_ptr + bi * Q2_0_BLOCK_SIZE;
        float scale = fp16_to_fp32(*reinterpret_cast<const uint16_t*>(block_ptr));
        const uint8_t* qs = block_ptr + 2;
        int base = bi * 64;
        for (int j = 0; j < 64 && base + j < K; ++j) {
            int code = (qs[j >> 2] >> ((j & 3) * 2)) & 3;
            out[base + j] = static_cast<float>(code - 1) * scale;
        }
    }
}

void dequantize_q4_0_row(const uint8_t* q_data, float* out, int K, int row) {
    const int Q4_0_BLOCK_SIZE = 18;
    int blocks_per_row = (K + 31) / 32;
    const uint8_t* row_ptr = q_data + row * blocks_per_row * Q4_0_BLOCK_SIZE;
    for (int bi = 0; bi < blocks_per_row; ++bi) {
        const uint8_t* block_ptr = row_ptr + bi * Q4_0_BLOCK_SIZE;
        float scale = fp16_to_fp32(*reinterpret_cast<const uint16_t*>(block_ptr));
        const uint8_t* qs = block_ptr + 2;
        int base = bi * 32;
        for (int j = 0; j < 16 && base + j < K; ++j)
            out[base + j] = static_cast<float>((qs[j] & 0x0F) - 8) * scale;
        for (int j = 0; j < 16 && base + 16 + j < K; ++j)
            out[base + 16 + j] = static_cast<float>(((qs[j] >> 4) & 0x0F) - 8) * scale;
    }
}

void dequantize_q4_1_row(const uint8_t* q_data, float* out, int K, int row) {
    const int Q4_1_BLOCK_SIZE = 20;
    int blocks_per_row = (K + 31) / 32;
    const uint8_t* row_ptr = q_data + row * blocks_per_row * Q4_1_BLOCK_SIZE;
    for (int bi = 0; bi < blocks_per_row; ++bi) {
        const uint8_t* block_ptr = row_ptr + bi * Q4_1_BLOCK_SIZE;
        float d_val = fp16_to_fp32(*reinterpret_cast<const uint16_t*>(block_ptr));
        float m_val = fp16_to_fp32(*reinterpret_cast<const uint16_t*>(block_ptr + 2));
        const uint8_t* qs = block_ptr + 4;
        int base = bi * 32;
        for (int j = 0; j < 16 && base + j < K; ++j)
            out[base + j] = static_cast<float>(qs[j] & 0x0F) * d_val + m_val;
        for (int j = 0; j < 16 && base + 16 + j < K; ++j)
            out[base + 16 + j] = static_cast<float>((qs[j] >> 4) & 0x0F) * d_val + m_val;
    }
}

void dequantize_q8_0_row(const uint8_t* q_data, float* out, int K, int row) {
    const int Q8_0_BLOCK_SIZE = 34;
    int blocks_per_row = (K + 31) / 32;
    const uint8_t* row_ptr = q_data + row * blocks_per_row * Q8_0_BLOCK_SIZE;
    for (int bi = 0; bi < blocks_per_row; ++bi) {
        const uint8_t* block_ptr = row_ptr + bi * Q8_0_BLOCK_SIZE;
        float scale = fp16_to_fp32(*reinterpret_cast<const uint16_t*>(block_ptr));
        const int8_t* qs = reinterpret_cast<const int8_t*>(block_ptr + 2);
        int base = bi * 32;
        for (int j = 0; j < 32 && base + j < K; ++j)
            out[base + j] = static_cast<float>(qs[j]) * scale;
    }
}

// Q5_0 dequantize: 22 bytes per block of 32 elements
// Block layout: d[2] + qh[4] + qs[16]
// Ported from llama.cpp dequantize_row_q5_0
void dequantize_q5_0_row(const uint8_t* q_data, float* out, int K, int row) {
    const int Q5_0_BLOCK_SIZE = 22;
    int blocks_per_row = (K + 31) / 32;
    const uint8_t* row_ptr = q_data + row * blocks_per_row * Q5_0_BLOCK_SIZE;

    for (int bi = 0; bi < blocks_per_row; ++bi) {
        const uint8_t* block_ptr = row_ptr + bi * Q5_0_BLOCK_SIZE;
        float d = fp16_to_fp32(*reinterpret_cast<const uint16_t*>(block_ptr));
        uint32_t qh;
        memcpy(&qh, block_ptr + 2, 4);
        const uint8_t* qs = block_ptr + 6;

        int base = bi * 32;
        for (int j = 0; j < 16; ++j) {
            uint8_t xh_0 = ((qh >> (j + 0)) << 4) & 0x10;
            uint8_t xh_1 = ((qh >> (j + 12))) & 0x10;

            int32_t x0 = ((qs[j] & 0x0F) | xh_0) - 16;
            int32_t x1 = ((qs[j] >> 4) | xh_1) - 16;

            if (base + j < K)
                out[base + j] = static_cast<float>(x0) * d;
            if (base + 16 + j < K)
                out[base + 16 + j] = static_cast<float>(x1) * d;
        }
    }
}

// Q5_1 dequantize: 24 bytes per block of 32 elements
// Block layout: d[2] + m[2] + qh[4] + qs[16]
// Ported from llama.cpp dequantize_row_q5_1
void dequantize_q5_1_row(const uint8_t* q_data, float* out, int K, int row) {
    const int Q5_1_BLOCK_SIZE = 24;
    int blocks_per_row = (K + 31) / 32;
    const uint8_t* row_ptr = q_data + row * blocks_per_row * Q5_1_BLOCK_SIZE;

    for (int bi = 0; bi < blocks_per_row; ++bi) {
        const uint8_t* block_ptr = row_ptr + bi * Q5_1_BLOCK_SIZE;
        float d = fp16_to_fp32(*reinterpret_cast<const uint16_t*>(block_ptr));
        float m = fp16_to_fp32(*reinterpret_cast<const uint16_t*>(block_ptr + 2));
        uint32_t qh;
        memcpy(&qh, block_ptr + 4, 4);
        const uint8_t* qs = block_ptr + 8;

        int base = bi * 32;
        for (int j = 0; j < 16; ++j) {
            uint8_t xh_0 = ((qh >> (j + 0)) << 4) & 0x10;
            uint8_t xh_1 = ((qh >> (j + 12))) & 0x10;

            int x0 = (qs[j] & 0x0F) | xh_0;
            int x1 = (qs[j] >> 4) | xh_1;

            if (base + j < K)
                out[base + j] = static_cast<float>(x0) * d + m;
            if (base + 16 + j < K)
                out[base + 16 + j] = static_cast<float>(x1) * d + m;
        }
    }
}

// Q2_K dequantize: 84 bytes per block of 256 elements
// Block layout: scales[16] + qs[64] + d[2] + dmin[2]
// 16 sub-blocks of 16 elements each, scales are 4-bit packed (lo=scale, hi=min)
// qs are 2-bit values (4 per byte)
// Ported from llama.cpp dequantize_row_q2_K
void dequantize_q2_k_row(const uint8_t* q_data, float* out, int K, int row) {
    const int Q2_K_BLOCK_SIZE = 84;
    int blocks_per_row = (K + QK_K - 1) / QK_K;
    const uint8_t* row_ptr = q_data + row * blocks_per_row * Q2_K_BLOCK_SIZE;

    for (int bi = 0; bi < blocks_per_row; ++bi) {
        const uint8_t* block_ptr = row_ptr + bi * Q2_K_BLOCK_SIZE;
        const uint8_t* scales = block_ptr;  // bytes 0..15
        const uint8_t* q = block_ptr + 16;  // bytes 16..79
        uint16_t d_bits, dmin_bits;
        memcpy(&d_bits, block_ptr + 80, 2);     // bytes 80..81
        memcpy(&dmin_bits, block_ptr + 82, 2);  // bytes 82..83
        float d = fp16_to_fp32(d_bits);
        float min = fp16_to_fp32(dmin_bits);

        float* y = out + bi * QK_K;
        int is = 0;
        for (int n = 0; n < QK_K; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc = scales[is++];
                float dl = d * (sc & 0xF);
                float ml = min * (sc >> 4);
                for (int l = 0; l < 16; ++l) {
                    y[l] = dl * static_cast<float>(static_cast<int8_t>((q[l] >> shift) & 3)) - ml;
                }

                sc = scales[is++];
                dl = d * (sc & 0xF);
                ml = min * (sc >> 4);
                for (int l = 0; l < 16; ++l) {
                    y[16 + l] =
                        dl * static_cast<float>(static_cast<int8_t>((q[l + 16] >> shift) & 3)) - ml;
                }

                shift += 2;
                y += 32;
            }
            q += 32;
        }
    }
}

static void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

void dequantize_q6_k_row(const uint8_t* q_data, float* out, int K, int row) {
    const int Q6_K_BLOCK_SIZE = 210;
    int blocks_per_row = (K + QK_K - 1) / QK_K;
    const uint8_t* row_ptr = q_data + row * blocks_per_row * Q6_K_BLOCK_SIZE;

    for (int bi = 0; bi < blocks_per_row; ++bi) {
        const uint8_t* block_ptr = row_ptr + bi * Q6_K_BLOCK_SIZE;
        const uint8_t* ql = block_ptr;
        const uint8_t* qh = ql + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(qh + 64);
        uint16_t d_bits;
        memcpy(&d_bits, sc + 16, 2);
        float d = fp16_to_fp32(d_bits);

        float* y = out + bi * QK_K;
        const uint8_t* ql_cur = ql;
        const uint8_t* qh_cur = qh;
        const int8_t* sc_cur = sc;

        for (int n = 0; n < QK_K; n += 128) {
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int8_t q1 = (int8_t)((ql_cur[l + 0] & 0xF) | (((qh_cur[l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = (int8_t)((ql_cur[l + 32] & 0xF) | (((qh_cur[l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = (int8_t)((ql_cur[l + 0] >> 4) | (((qh_cur[l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = (int8_t)((ql_cur[l + 32] >> 4) | (((qh_cur[l] >> 6) & 3) << 4)) - 32;
                y[l + 0] = d * static_cast<float>(sc_cur[is + 0]) * static_cast<float>(q1);
                y[l + 32] = d * static_cast<float>(sc_cur[is + 2]) * static_cast<float>(q2);
                y[l + 64] = d * static_cast<float>(sc_cur[is + 4]) * static_cast<float>(q3);
                y[l + 96] = d * static_cast<float>(sc_cur[is + 6]) * static_cast<float>(q4);
            }
            y += 128;
            ql_cur += 64;
            qh_cur += 32;
            sc_cur += 8;
        }
    }
}

// Q3_K dequantize: 110 bytes per block of 256 elements
// Block layout: hmask[32] + qs[64] + scales[12] + d[2]
// Ported from llama.cpp dequantize_row_q3_K (pointer-increment style)
void dequantize_q3_k_row(const uint8_t* q_data, float* out, int K, int row) {
    const int Q3_K_BLOCK_SIZE = 110;
    int blocks_per_row = (K + QK_K - 1) / QK_K;
    const uint8_t* row_ptr = q_data + row * blocks_per_row * Q3_K_BLOCK_SIZE;

    const uint32_t kmask1 = 0x03030303;
    const uint32_t kmask2 = 0x0f0f0f0f;

    for (int bi = 0; bi < blocks_per_row; ++bi) {
        const uint8_t* block_ptr = row_ptr + bi * Q3_K_BLOCK_SIZE;
        const uint8_t* hm = block_ptr;               // hmask: bytes 0..31
        const uint8_t* q = block_ptr + 32;           // qs: bytes 32..95
        const uint8_t* scales_raw = block_ptr + 96;  // scales: bytes 96..107
        uint16_t d_bits;
        memcpy(&d_bits, block_ptr + 108, 2);  // d: bytes 108..109
        float d_all = fp16_to_fp32(d_bits);

        // Unpack 12 bytes of scales into 16 signed 6-bit scale values
        uint32_t aux[4];
        const int8_t* scales = reinterpret_cast<const int8_t*>(aux);
        memcpy(aux, scales_raw, 12);
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);

        float* y = out + bi * QK_K;
        int is = 0;
        uint8_t m = 1;

        for (int n = 0; n < QK_K; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                float dl = d_all * static_cast<float>(scales[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    *y++ = dl * static_cast<float>(static_cast<int8_t>((q[l] >> shift) & 3) -
                                                   ((hm[l] & m) ? 0 : 4));
                }

                dl = d_all * static_cast<float>(scales[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    *y++ = dl * static_cast<float>(static_cast<int8_t>((q[l + 16] >> shift) & 3) -
                                                   ((hm[l + 16] & m) ? 0 : 4));
                }

                shift += 2;
                m <<= 1;
            }
            q += 32;
        }
    }
}

void dequantize_q4_k_row(const uint8_t* q_data, float* out, int K, int row) {
    const int Q4_K_BLOCK_SIZE = 144;
    int blocks_per_row = (K + QK_K - 1) / QK_K;
    const uint8_t* row_ptr = q_data + row * blocks_per_row * Q4_K_BLOCK_SIZE;

    for (int bi = 0; bi < blocks_per_row; ++bi) {
        const uint8_t* block_ptr = row_ptr + bi * Q4_K_BLOCK_SIZE;
        uint16_t d_bits, dmin_bits;
        memcpy(&d_bits, block_ptr, 2);
        memcpy(&dmin_bits, block_ptr + 2, 2);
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
                if (base + l < K)
                    out[base + l] = d1 * static_cast<float>(qs[l] & 0xF) - m1_val;
            }
            for (int l = 0; l < 32; ++l) {
                if (base + 32 + l < K)
                    out[base + 32 + l] = d2 * static_cast<float>(qs[l] >> 4) - m2_val;
            }
            qs += 32;
            is += 2;
        }
    }
}

// Q5_K dequantize: 176 bytes per block of 256 elements
// Block layout: d[2] + dmin[2] + scales[12] + qh[32] + qs[128]
// Ported from llama.cpp dequantize_row_q5_K (pointer-increment style)
void dequantize_q5_k_row(const uint8_t* q_data, float* out, int K, int row) {
    const int Q5_K_BLOCK_SIZE = 176;
    int blocks_per_row = (K + QK_K - 1) / QK_K;
    const uint8_t* row_ptr = q_data + row * blocks_per_row * Q5_K_BLOCK_SIZE;

    for (int bi = 0; bi < blocks_per_row; ++bi) {
        const uint8_t* block_ptr = row_ptr + bi * Q5_K_BLOCK_SIZE;
        uint16_t d_bits, dmin_bits;
        memcpy(&d_bits, block_ptr, 2);
        memcpy(&dmin_bits, block_ptr + 2, 2);
        float d = fp16_to_fp32(d_bits);
        float min = fp16_to_fp32(dmin_bits);
        const uint8_t* scales = block_ptr + 4;
        const uint8_t* qh = block_ptr + 16;
        const uint8_t* ql = block_ptr + 48;

        float* y = out + bi * QK_K;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, scales, &sc, &m);
            float d1 = d * sc;
            float m1 = min * m;
            get_scale_min_k4(is + 1, scales, &sc, &m);
            float d2 = d * sc;
            float m2 = min * m;
            for (int l = 0; l < 32; ++l) {
                *y++ = d1 * static_cast<float>((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
            }
            for (int l = 0; l < 32; ++l) {
                *y++ = d2 * static_cast<float>((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
            }
            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

// IQ2_S dequantize: 82 bytes per block of 256 elements
// Block layout: d[2] + qs[64] + qh[8] + scales[8]
// qs[0..31] = quantized values (8 groups of 4 bytes), qs[32..63] = sign bits
// Ported from llama.cpp dequantize_row_iq2_s (pointer-increment style)
void dequantize_iq2_s_row(const uint8_t* q_data, float* out, int K, int row) {
    const int IQ2_S_BLOCK_SIZE = 82;
    int blocks_per_row = (K + QK_K - 1) / QK_K;
    const uint8_t* row_ptr = q_data + row * blocks_per_row * IQ2_S_BLOCK_SIZE;

    for (int bi = 0; bi < blocks_per_row; ++bi) {
        const uint8_t* block_ptr = row_ptr + bi * IQ2_S_BLOCK_SIZE;
        float d = fp16_to_fp32(*reinterpret_cast<const uint16_t*>(block_ptr));
        const uint8_t* qs = block_ptr + 2;       // bytes 2..65: qs[0..31]=values, qs[32..63]=signs
        const uint8_t* qh = block_ptr + 2 + 64;  // bytes 66..73: high bits
        const uint8_t* sc = block_ptr + 2 + 72;  // bytes 74..81: scales

        float* y = out + bi * QK_K;
        // signs points to the second half of qs array (after the 32 value bytes)
        const uint8_t* signs = qs + QK_K / 8;  // = qs + 32

        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            float db[2];
            db[0] = d * (0.5f + (sc[ib32] & 0xf)) * 0.25f;
            db[1] = d * (0.5f + (sc[ib32] >> 4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                float dl = db[l / 2];
                int grid_idx = qs[l] | ((qh[ib32] << (8 - 2 * l)) & 0x300);
                const uint8_t* grid = reinterpret_cast<const uint8_t*>(&iq2s_grid[grid_idx]);
                for (int j = 0; j < 8; ++j) {
                    y[j] =
                        dl * static_cast<float>(grid[j]) * (signs[l] & kmask_iq2xs[j] ? -1.f : 1.f);
                }
                y += 8;
            }
            qs += 4;
            signs += 4;
        }
    }
}

// ============================================================================
// Fused IQ2_S × Q8_K GEMV kernel (AVX2)
// Combines IQ2_S grid-lookup dequantization with int8×uint8 multiply-add,
// avoiding the FP32 intermediate buffer used by the dequant+gemv fallback.
// Strategy matches dot_q4_K_q8_K_avx2: quantize activation to Q8_K once,
// then for each weight row compute the dot product in the integer domain.
// ============================================================================

// --- IQ2_XXS / IQ4_NL dequant (kept after AVX2 IQ kernels section) ---

void dequantize_iq2_xxs_row(const uint8_t* q_data, float* out, int K, int row) {
    const int IQ2_XXS_BLOCK_SIZE = 66;
    int blocks_per_row = (K + QK_K - 1) / QK_K;
    const uint8_t* row_ptr = q_data + row * blocks_per_row * IQ2_XXS_BLOCK_SIZE;

    for (int bi = 0; bi < blocks_per_row; ++bi) {
        const uint8_t* block_ptr = row_ptr + bi * IQ2_XXS_BLOCK_SIZE;
        float d = fp16_to_fp32(*reinterpret_cast<const uint16_t*>(block_ptr));
        const uint16_t* qs = reinterpret_cast<const uint16_t*>(block_ptr + 2);  // 32 uint16_t

        float* y = out + bi * QK_K;

        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            // Each ib32 group uses 4 uint16_t from qs
            const uint16_t* q2 = qs + 4 * ib32;
            uint32_t aux32[2];
            memcpy(aux32, q2, 2 * sizeof(uint32_t));
            const uint8_t* aux8 = reinterpret_cast<const uint8_t*>(aux32);
            const float db = d * (0.5f + (aux32[1] >> 28)) * 0.25f;

            for (int l = 0; l < 4; ++l) {
                const uint8_t* grid = reinterpret_cast<const uint8_t*>(&iq2xxs_grid[aux8[l]]);
                const uint8_t signs = ksigns_iq2xs[(aux32[1] >> 7 * l) & 127];
                for (int j = 0; j < 8; ++j) {
                    y[j] = db * static_cast<float>(grid[j]) * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
                y += 8;
            }
        }
    }
}

void dequantize_iq4_nl_row(const uint8_t* q_data, float* out, int K, int row) {
    const int IQ4_NL_BLOCK_SIZE = 18;
    int blocks_per_row = (K + 31) / 32;
    const uint8_t* row_ptr = q_data + row * blocks_per_row * IQ4_NL_BLOCK_SIZE;

    for (int bi = 0; bi < blocks_per_row; ++bi) {
        const uint8_t* block_ptr = row_ptr + bi * IQ4_NL_BLOCK_SIZE;
        float d = fp16_to_fp32(*reinterpret_cast<const uint16_t*>(block_ptr));
        const uint8_t* qs = block_ptr + 2;

        float* y = out + bi * 32;
        for (int i = 0; i < 16; ++i) {
            y[i] = d * static_cast<float>(kvalues_iq4nl[qs[i] & 0x0F]);
            y[i + 16] = d * static_cast<float>(kvalues_iq4nl[(qs[i] >> 4) & 0x0F]);
        }
    }
}

void dequantize_iq4_xs_row(const uint8_t* q_data, float* out, int K, int row) {
    const int IQ4_XS_BLOCK_SIZE = 136;
    int blocks_per_row = (K + QK_K - 1) / QK_K;
    const uint8_t* row_ptr = q_data + row * blocks_per_row * IQ4_XS_BLOCK_SIZE;

    for (int bi = 0; bi < blocks_per_row; ++bi) {
        const uint8_t* block_ptr = row_ptr + bi * IQ4_XS_BLOCK_SIZE;
        float d = fp16_to_fp32(*reinterpret_cast<const uint16_t*>(block_ptr));
        uint16_t h = *reinterpret_cast<const uint16_t*>(block_ptr + 2);
        const uint8_t* scales_l = block_ptr + 4;
        const uint8_t* qs = block_ptr + 8;

        float* y = out + bi * QK_K;
        for (int ib = 0; ib < QK_K / 32; ib += 2) {
            const uint8_t ls1 = static_cast<uint8_t>(scales_l[ib / 2] & 0xf) |
                                static_cast<uint8_t>((h << 4) & 0x30);
            const uint8_t ls2 =
                static_cast<uint8_t>(scales_l[ib / 2] >> 4) | static_cast<uint8_t>((h << 2) & 0x30);
            h >>= 4;
            const float d1 = d * static_cast<float>(ls1 - 32);
            const float d2 = d * static_cast<float>(ls2 - 32);

            for (int j = 0; j < 16; ++j) {
                y[j] = d1 * static_cast<float>(kvalues_iq4nl[qs[j] & 0x0F]);
                y[j + 16] = d1 * static_cast<float>(kvalues_iq4nl[qs[j] >> 4]);
            }
            qs += 16;
            y += 32;
            for (int j = 0; j < 16; ++j) {
                y[j] = d2 * static_cast<float>(kvalues_iq4nl[qs[j] & 0x0F]);
                y[j + 16] = d2 * static_cast<float>(kvalues_iq4nl[qs[j] >> 4]);
            }
            qs += 16;
            y += 32;
        }
    }
}

// --- IQ2_XS / IQ3_S dequant ---

void dequantize_iq2_xs_row(const uint8_t* q_data, float* out, int K, int row) {
    const int IQ2_XS_BLOCK_SIZE = 74;
    int blocks_per_row = (K + QK_K - 1) / QK_K;
    const uint8_t* row_ptr = q_data + row * blocks_per_row * IQ2_XS_BLOCK_SIZE;

    for (int bi = 0; bi < blocks_per_row; ++bi) {
        const uint8_t* block_ptr = row_ptr + bi * IQ2_XS_BLOCK_SIZE;
        float d = fp16_to_fp32(*reinterpret_cast<const uint16_t*>(block_ptr));
        const uint16_t* qs = reinterpret_cast<const uint16_t*>(block_ptr + 2);  // 32 uint16_t
        const uint8_t* scales = block_ptr + 2 + 64;                             // 8 bytes

        float* y = out + bi * QK_K;
        float db[2];
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            db[0] = d * (0.5f + (scales[ib32] & 0xf)) * 0.25f;
            db[1] = d * (0.5f + (scales[ib32] >> 4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t* grid =
                    reinterpret_cast<const uint8_t*>(&iq2xs_grid[qs[4 * ib32 + l] & 511]);
                const uint8_t signs = ksigns_iq2xs[qs[4 * ib32 + l] >> 9];
                for (int j = 0; j < 8; ++j) {
                    y[j] = db[l / 2] * static_cast<float>(grid[j]) *
                           (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
                y += 8;
            }
        }
    }
}

// ============================================================================
// IQ3_S dequantize: 110 bytes per block of 256 elements
// Block layout: d[2] + qs[64B] + qh[8B] + signs[32B] + scales[4B]
// Ported from llama.cpp dequantize_row_iq3_s (pointer-increment style)
// ============================================================================
void dequantize_iq3_s_row(const uint8_t* q_data, float* out, int K, int row) {
    const int IQ3_S_BLOCK_SIZE = 110;
    int blocks_per_row = (K + QK_K - 1) / QK_K;
    const uint8_t* row_ptr = q_data + row * blocks_per_row * IQ3_S_BLOCK_SIZE;

    for (int bi = 0; bi < blocks_per_row; ++bi) {
        const uint8_t* block_ptr = row_ptr + bi * IQ3_S_BLOCK_SIZE;
        float d = fp16_to_fp32(*reinterpret_cast<const uint16_t*>(block_ptr));
        const uint8_t* qs = block_ptr + 2;                    // 64 bytes
        const uint8_t* qh = block_ptr + 2 + 64;               // 8 bytes
        const uint8_t* signs = block_ptr + 2 + 64 + 8;        // 32 bytes
        const uint8_t* scales = block_ptr + 2 + 64 + 8 + 32;  // 4 bytes

        float* y = out + bi * QK_K;
        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            const float db1 = d * (1 + 2 * (scales[ib32 / 2] & 0xf));
            const float db2 = d * (1 + 2 * (scales[ib32 / 2] >> 4));
            for (int l = 0; l < 4; ++l) {
                const uint8_t* grid1 = reinterpret_cast<const uint8_t*>(
                    &iq3s_grid[qs[2 * l + 0] | ((qh[0] << (8 - 2 * l)) & 256)]);
                const uint8_t* grid2 = reinterpret_cast<const uint8_t*>(
                    &iq3s_grid[qs[2 * l + 1] | ((qh[0] << (7 - 2 * l)) & 256)]);
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] = db1 * static_cast<float>(grid1[j]) *
                               (signs[l] & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                    y[j + 4] = db1 * static_cast<float>(grid2[j]) *
                               (signs[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
                }
                y += 8;
            }
            qs += 8;
            signs += 4;
            for (int l = 0; l < 4; ++l) {
                const uint8_t* grid1 = reinterpret_cast<const uint8_t*>(
                    &iq3s_grid[qs[2 * l + 0] | ((qh[1] << (8 - 2 * l)) & 256)]);
                const uint8_t* grid2 = reinterpret_cast<const uint8_t*>(
                    &iq3s_grid[qs[2 * l + 1] | ((qh[1] << (7 - 2 * l)) & 256)]);
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] = db2 * static_cast<float>(grid1[j]) *
                               (signs[l] & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                    y[j + 4] = db2 * static_cast<float>(grid2[j]) *
                               (signs[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
                }
                y += 8;
            }
            qh += 2;
            qs += 8;
            signs += 4;
        }
    }
}

}  // namespace ops
}  // namespace forge

// ---------------------------------------------------------------------------
// IQ1_S / IQ3_XXS / IQ1_M dequantization (ported from llama.cpp ggml-quants.c)
// Block layouts:
//   block_iq1_s   : ggml_half d; uint8_t qs[QK_K/8=32]; uint8_t qh[QK_K/16=16]
//   block_iq3_xxs : ggml_half d; uint8_t qs[3*QK_K/8=96]
//   block_iq1_m   : uint8_t qs[QK_K/8=32]; uint8_t qh[QK_K/16=16]; uint8_t scales[QK_K/32=8]
// ---------------------------------------------------------------------------

namespace forge {
namespace ops {

void dequantize_iq1_s_row(const uint8_t* q_data, float* out, int K, int row) {
    const int IQ1_S_BLOCK_SIZE = 50;
    const int blocks_per_row = (K + QK_K - 1) / QK_K;
    const uint8_t* row_ptr = q_data + row * blocks_per_row * IQ1_S_BLOCK_SIZE;
    for (int bi = 0; bi < blocks_per_row; ++bi) {
        const uint8_t* block_ptr = row_ptr + bi * IQ1_S_BLOCK_SIZE;
        const float d = fp16_to_fp32(*reinterpret_cast<const uint16_t*>(block_ptr));
        const uint8_t* qs = block_ptr + 2;                                           // 32 bytes
        const uint16_t* qh = reinterpret_cast<const uint16_t*>(block_ptr + 2 + 32);  // 8 x uint16
        float* y = out + bi * QK_K;
        for (int sib = 0; sib < 8; ++sib) {
            const float dl = d * (2 * ((qh[sib] >> 12) & 7) + 1);
            const float delta = (qh[sib] & 0x8000) ? -IQ1S_DELTA : IQ1S_DELTA;
            for (int l = 0; l < 4; ++l) {
                const int grid = qs[4 * sib + l] | (((qh[sib] >> (3 * l)) & 7) << 8);
                const int8_t* g = reinterpret_cast<const int8_t*>(iq1s_grid + grid);
                for (int j = 0; j < 8; ++j)
                    y[j] = dl * (g[j] + delta);
                y += 8;
            }
        }
    }
}

void dequantize_iq3_xxs_row(const uint8_t* q_data, float* out, int K, int row) {
    const int IQ3_XXS_BLOCK_SIZE = 98;
    const int blocks_per_row = (K + QK_K - 1) / QK_K;
    const uint8_t* row_ptr = q_data + row * blocks_per_row * IQ3_XXS_BLOCK_SIZE;
    for (int bi = 0; bi < blocks_per_row; ++bi) {
        const uint8_t* block_ptr = row_ptr + bi * IQ3_XXS_BLOCK_SIZE;
        const float d = fp16_to_fp32(*reinterpret_cast<const uint16_t*>(block_ptr));
        const uint8_t* qs = block_ptr + 2;                // 96 bytes
        const uint8_t* scales_and_signs = qs + QK_K / 4;  // bytes 64..96 (32 bytes)
        float* y = out + bi * QK_K;
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            const uint32_t aux32 = *reinterpret_cast<const uint32_t*>(scales_and_signs + 4 * ib32);
            const float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
            const uint8_t* qp = qs + 8 * ib32;
            for (int l = 0; l < 4; ++l) {
                const uint8_t* grid1 =
                    reinterpret_cast<const uint8_t*>(iq3xxs_grid + qp[2 * l + 0]);
                const uint8_t* grid2 =
                    reinterpret_cast<const uint8_t*>(iq3xxs_grid + qp[2 * l + 1]);
                const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] = db * static_cast<float>(grid1[j]) *
                               (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                    y[j + 4] = db * static_cast<float>(grid2[j]) *
                               (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
                }
                y += 8;
            }
        }
    }
}

void dequantize_iq1_m_row(const uint8_t* q_data, float* out, int K, int row) {
    const int IQ1_M_BLOCK_SIZE = 56;
    const int blocks_per_row = (K + QK_K - 1) / QK_K;
    const uint8_t* row_ptr = q_data + row * blocks_per_row * IQ1_M_BLOCK_SIZE;
    for (int bi = 0; bi < blocks_per_row; ++bi) {
        const uint8_t* block_ptr = row_ptr + bi * IQ1_M_BLOCK_SIZE;
        const uint8_t* qs = block_ptr + 0;            // 32 bytes
        const uint8_t* qh = block_ptr + 32;           // 16 bytes
        const uint8_t* scales = block_ptr + 32 + 16;  // 8 bytes
        float* y = out + bi * QK_K;
        const uint16_t* sc = reinterpret_cast<const uint16_t*>(scales);
        uint16_t scale_u16 = static_cast<uint16_t>((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) |
                                                   ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
        const float d = fp16_to_fp32(scale_u16);
        for (int sib = 0; sib < 8; ++sib) {
            const float dl1 = d * (2 * ((sc[sib / 2] >> (6 * (sib % 2) + 0)) & 0x7) + 1);
            const float dl2 = d * (2 * ((sc[sib / 2] >> (6 * (sib % 2) + 3)) & 0x7) + 1);
            const uint8_t b1 = qh[0];
            const uint8_t b2 = qh[1];
            int idx[4];
            idx[0] = qs[0] | ((b1 << 8) & 0x700);
            idx[1] = qs[1] | ((b1 << 4) & 0x700);
            idx[2] = qs[2] | ((b2 << 8) & 0x700);
            idx[3] = qs[3] | ((b2 << 4) & 0x700);
            float delta[4];
            delta[0] = (b1 & 0x08) ? -IQ1S_DELTA : IQ1S_DELTA;
            delta[1] = (b1 & 0x80) ? -IQ1S_DELTA : IQ1S_DELTA;
            delta[2] = (b2 & 0x08) ? -IQ1S_DELTA : IQ1S_DELTA;
            delta[3] = (b2 & 0x80) ? -IQ1S_DELTA : IQ1S_DELTA;
            for (int l = 0; l < 4; ++l) {
                const float dl = (l < 2) ? dl1 : dl2;
                const int8_t* g = reinterpret_cast<const int8_t*>(iq1s_grid + idx[l]);
                for (int j = 0; j < 8; ++j)
                    y[j] = dl * (g[j] + delta[l]);
                y += 8;
            }
            qs += 4;
            qh += 2;
        }
    }
}

// ---- PTQ1_0: Prism private ternary GGUF format (type 143) ----
// Block (28 bytes / 128 trits): qs[0..23], qh[24..25], fp16 d[26..27].
// Trits are base-3 packed, 5 per byte, in three level-major runs.
namespace {
std::vector<int32_t> g_ptq1_sign_values;
std::vector<std::pair<int, int>> g_ptq1_sign_ranges;  // (width, offset)

const int32_t* ptq1_signs_for_width(int K) {
    for (const auto& r : g_ptq1_sign_ranges)
        if (r.first == K)
            return g_ptq1_sign_values.data() + r.second;
    return nullptr;
}
}  // namespace

void set_ptq1_0_hadamard(const int32_t* sign_values, int n_values, const int32_t* sign_widths,
                         int n_widths) {
    g_ptq1_sign_values.assign(sign_values, sign_values + n_values);
    g_ptq1_sign_ranges.clear();
    int off = 0;
    for (int i = 0; i < n_widths; ++i) {
        g_ptq1_sign_ranges.emplace_back(sign_widths[i], off);
        off += sign_widths[i];
    }
}

const int32_t* ptq1_0_hadamard_signs(int K) {
    return ptq1_signs_for_width(K);
}

const int32_t* ptq1_0_hadamard_all(int* count) {
    if (count)
        *count = static_cast<int>(g_ptq1_sign_values.size());
    return g_ptq1_sign_values.empty() ? nullptr : g_ptq1_sign_values.data();
}

int ptq1_0_hadamard_offset(int K) {
    for (const auto& r : g_ptq1_sign_ranges)
        if (r.first == K)
            return r.second;
    return -1;
}

void dequantize_ptq1_0_row(const uint8_t* q_data, float* out, int K, int row) {
    constexpr int BLK = 128;
    constexpr int B_BYTES = 28;
    constexpr int H = 1024;
    static const int kPow3[5] = {1, 3, 9, 27, 81};
    const int blocks_per_row = (K + BLK - 1) / BLK;
    const uint8_t* row_ptr = q_data + static_cast<size_t>(row) * blocks_per_row * B_BYTES;

    for (int bi = 0; bi < blocks_per_row; ++bi) {
        const uint8_t* b = row_ptr + bi * B_BYTES;
        uint16_t d_bits;
        std::memcpy(&d_bits, b + 26, sizeof(d_bits));
        const float d = fp16_to_fp32(d_bits);
        const int base = bi * BLK;
        for (int e = 0; e < BLK && base + e < K; ++e) {
            int byte, level;
            if (e < 80) {
                byte = e % 16;
                level = e / 16;
            } else if (e < 120) {
                const int r = e - 80;
                byte = 16 + r % 8;
                level = r / 8;
            } else {
                const int r = e - 120;
                byte = 24 + r % 2;
                level = r / 2;
            }
            // Prism scales the 5-digit base-3 code into [0,256):
            //   q = (code*256 + 242)/243
            // Recover trit n with the reference trick (ggml-quants.c
            // dequantize_row_ptq1_0): xi = ((uint8_t)(q * 3^n) * 3) >> 8.
            // A plain (q / 3^n) % 3 decodes a different packing: values still
            // land in {-d,0,d} and the distribution looks sane, but every
            // individual trit is wrong (that was the residual garbling).
            const uint8_t q = static_cast<uint8_t>(b[byte] * kPow3[level]);
            const int trit = ((static_cast<uint16_t>(q) * 3) >> 8) - 1;
            out[base + e] = d * static_cast<float>(trit);
        }
    }

    // Undo the rotation Prism folded into the stored weights.
    // rot = H/sqrt(H), H[i][j] = (-1)^popcount(i&j) (symmetric, orthogonal).
    // Runtime forward: x' = H D x / sqrt(H), hence y = W_s x' = (W_s H D / sqrt(H)) x.
    // For a row vector w_s: w_s H D / sqrt(H) = (WHT(w_s) * sign) / 32.
    // The identical expression restores the primal basis for token_embd rows
    // (h = D (H z) / sqrt(H)), so all PTQ1_0 tensors share this path and no
    // engine / matmul / graph change is needed.
    // A/B: skip the undone Hadamard rotation entirely (raw ternary weights).
    // FORGE_PTQ1_NO_HADAMARD=1 isolates whether the residual garbling comes
    // from the rotation layer or from the engine/matmul path.
    if (std::getenv("FORGE_PTQ1_NO_HADAMARD")) {
        if (std::getenv("FORGE_PTQ1_DEBUG")) {
            static int no_h_dbg = 0;
            if (no_h_dbg++ < 2)
                std::fprintf(stderr, "[ptq1] Hadamard DISABLED (K=%d row=%d)\n", K, row);
        }
        return;
    }

    const int32_t* signs = ptq1_signs_for_width(K);
    constexpr float kInvSqrt = 1.0f / 32.0f;
    for (int off = 0; off + H <= K; off += H) {
        float* v = out + off;
        for (int h = 1; h < H; h <<= 1) {
            for (int i = 0; i < H; i += 2 * h) {
                for (int j = 0; j < h; ++j) {
                    const float a = v[i + j], c = v[i + j + h];
                    v[i + j] = a + c;
                    v[i + j + h] = a - c;
                }
            }
        }
        for (int j = 0; j < H; ++j) {
            const float s = signs ? static_cast<float>(signs[off + j]) : 1.0f;
            v[j] *= s * kInvSqrt;
        }
    }

    // GDN v-grouped (prism.hadamard.gdn_v_grouped=1): only the ssm_out
    // projection (K=6144) reads its value heads in tiled order. The reference
    // runtime permutes the activation [hd, nk, rep] -> [hd, rep, nk] before
    // the rotation; undoing that on the weight row is the inverse permutation
    // applied after WHT+sign. FORGE_PTQ1_NO_GDN_PERM=1 disables it for A/B.
    if (K == 6144 && !std::getenv("FORGE_PTQ1_NO_GDN_PERM")) {
        constexpr int HD = 128, NK = 16, REP = 3;  // 6144 = HD*NK*REP
        float tmp[6144];
        for (int i2 = 0; i2 < REP; ++i2)
            for (int i1 = 0; i1 < NK; ++i1)
                for (int i0 = 0; i0 < HD; ++i0) {
                    const int q = i0 + i1 * HD + i2 * HD * NK;
                    const int p = i0 + i2 * HD + i1 * HD * REP;
                    tmp[q] = out[p];
                }
        std::memcpy(out, tmp, K * sizeof(float));
    }

    if (std::getenv("FORGE_PTQ1_DEBUG")) {
        static int printed = 0;
        if (printed < 4) {
            ++printed;
            std::fprintf(stderr, "[ptq1] K=%d row=%d signs=%d ranges=%zu out=%.5f %.5f %.5f %.5f\n",
                         K, row, signs ? 1 : 0, g_ptq1_sign_ranges.size(), out[0], out[1], out[2],
                         out[3]);
        }
    }
}

// ---- Fused PTQ1_0 GEMV (activation-side WHT) ----
// The ordinary dequant path runs the Walsh-Hadamard transform once PER ROW
// (N rows x K.logK ops), which dominates CPU decode. Because WHT is symmetric
// and orthogonal, y = W_real.x with W_real = (WHT(T)*sign/32) equals
// y = T.(WHT(sign*xp)/32) where xp = x with the GDN permutation undone. So we
// transform the activation ONCE (O(K.logK)) and share it across all N rows;
// each row is then just a ternary dot product with rx. No FP32 weight
// materialization, no per-row WHT.
void ptq1_0_prepare_activation(const float* x, float* rx, int K) {
    constexpr int H = 1024;
    constexpr float kInvSqrt = 1.0f / 32.0f;

    // GDN v-grouped perm inverse (only ssm_out, K=6144). xp[p] = x[q(p)].
    if (K == 6144 && !std::getenv("FORGE_PTQ1_NO_GDN_PERM")) {
        constexpr int HD = 128, NK = 16, REP = 3;  // 6144 = HD*NK*REP
        for (int i2 = 0; i2 < REP; ++i2)
            for (int i1 = 0; i1 < NK; ++i1)
                for (int i0 = 0; i0 < HD; ++i0) {
                    const int p_idx = i0 + i2 * HD + i1 * HD * REP;
                    const int q_idx = i0 + i1 * HD + i2 * HD * NK;
                    rx[p_idx] = x[q_idx];
                }
    } else {
        for (int k = 0; k < K; ++k)
            rx[k] = x[k];
    }

    const int32_t* signs = ptq1_signs_for_width(K);

    if (std::getenv("FORGE_PTQ1_NO_HADAMARD")) {
        return;  // raw ternary path: rx = x (or permuted x)
    }

    for (int off = 0; off + H <= K; off += H) {
        for (int j = 0; j < H; ++j)
            rx[off + j] *= signs ? static_cast<float>(signs[off + j]) : 1.0f;
    }
    for (int off = 0; off + H <= K; off += H) {
        float* v = rx + off;
        for (int h = 1; h < H; h <<= 1)
            for (int i = 0; i < H; i += 2 * h)
                for (int j = 0; j < h; ++j) {
                    const float a = v[i + j], c = v[i + j + h];
                    v[i + j] = a + c;
                    v[i + j + h] = a - c;
                }
    }
    for (int k = 0; k < K; ++k)
        rx[k] *= kInvSqrt;
}

// Ternary dot product of one PTQ1_0 weight row against the transformed
// activation rx. Returns the d-scaled sum (no WHT/sign/perm: those live in rx).
float ptq1_0_row_dot(const uint8_t* q_row, const float* rx, int K) {
    constexpr int BLK = 128;
    constexpr int B_BYTES = 28;
    static const int kPow3[5] = {1, 3, 9, 27, 81};
    const int blocks = (K + BLK - 1) / BLK;
    float acc = 0.0f;
    for (int bi = 0; bi < blocks; ++bi) {
        const uint8_t* b = q_row + bi * B_BYTES;
        uint16_t d_bits;
        std::memcpy(&d_bits, b + 26, sizeof(d_bits));
        const float d = fp16_to_fp32(d_bits);
        const int base = bi * BLK;
        for (int e = 0; e < BLK && base + e < K; ++e) {
            int byte, level;
            if (e < 80) {
                byte = e % 16;
                level = e / 16;
            } else if (e < 120) {
                const int r = e - 80;
                byte = 16 + r % 8;
                level = r / 8;
            } else {
                const int r = e - 120;
                byte = 24 + r % 2;
                level = r / 2;
            }
            const uint8_t q = static_cast<uint8_t>(b[byte] * kPow3[level]);
            const int trit = ((static_cast<uint16_t>(q) * 3) >> 8) - 1;
            acc += d * static_cast<float>(trit) * rx[base + e];
        }
    }
    return acc;
}

}  // namespace ops
}  // namespace forge
