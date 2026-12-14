#pragma once
// x86 AVX2 quantized kernel implementations (FORGE_ARCH_X86).
// Moved from matmul.cpp during the arch-split refactor (see cpu_arch_split_plan.md).
// IQ2_S / IQ2_XS / IQ3_S / IQ4_NL fused dot-product and GEMV kernels.

#ifdef USE_AVX2

#    include <immintrin.h>

#    include <cmath>
#    include <cstdlib>
#    include <vector>

#    include "../../common/quant_helpers.h"
#    include "../../common/quant_tables.h"
#    include "../../common/quant_tables_iq13.h"
#    include "cpu/common/thread_pool.h"
#    include "elementwise_kernels.h"
#    include "forge/types.h"
#    include "scales.h"
#    include "vec.h"

namespace forge {
namespace ops {

// Helper for llama.cpp-compatible scale broadcast (used by IQ2_XS/IQ2_S).
static inline __m256i make_m128i_si256(__m128i lo, __m128i hi) {
    return _mm256_insertf128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

// Expand 4 sign bytes (32 sign bits) into a 32-byte sign vector for
// _mm256_sign_epi8: byte j = 0x01 if bit (j%8) of sign byte (j/8) is clear,
// 0xFF if set.  Used by the vectorized IQ2_S / IQ3_S dot kernels.
static inline __m256i expand_iq_signs_32(const uint8_t* sign_bytes) {
    static const int8_t ctl_lo[16] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
    static const int8_t ctl_hi[16] = {2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3};
    static const uint8_t bit_sel[32] = {
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04,
        0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20,
        0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    };

    uint32_t sb;
    memcpy(&sb, sign_bytes, 4);
    const __m128i s4 = _mm_cvtsi32_si128((int)sb);
    const __m128i r_lo = _mm_shuffle_epi8(s4, _mm_loadu_si128((const __m128i*)ctl_lo));
    const __m128i r_hi = _mm_shuffle_epi8(s4, _mm_loadu_si128((const __m128i*)ctl_hi));
    const __m256i sdup = make_m128i_si256(r_lo, r_hi);

    const __m256i sel = _mm256_loadu_si256((const __m256i*)bit_sel);
    const __m256i m = _mm256_and_si256(sdup, sel);
    const __m256i s = _mm256_cmpeq_epi8(m, sel);     // 0xFF/0x00
    return _mm256_or_si256(s, _mm256_set1_epi8(1));  // 0xFF/0x01 for sign_epi8
}

// ============================================================================
// IQ2_S x Q8_K fused dot product (AVX2)
// IQ2_S block: 82 bytes = d[2] + qs[32B] + signs[32B] + qh[8B] + sc[8B]
// ============================================================================

static inline float dot_iq2_s_q8_K_avx2(const uint8_t* iq2s_row, const cpu::block_q8_K* q8,
                                        int nb) {
    constexpr int QK_K = 256;
    constexpr int IQ2_S_BLOCK_SIZE = 82;

    __m256 accumf = _mm256_setzero_ps();

    for (int bi = 0; bi < nb; ++bi) {
        const uint8_t* block_ptr = iq2s_row + (size_t)bi * IQ2_S_BLOCK_SIZE;
        const float d =
            cpu::fp16_to_float_scalar(*reinterpret_cast<const uint16_t*>(block_ptr)) * q8[bi].d;
        const uint8_t* qs = block_ptr + 2;      // 32 value bytes (4 per ib32)
        const uint8_t* signs = block_ptr + 34;  // 32 sign bytes  (4 per ib32)
        const uint8_t* qh = block_ptr + 66;     // 8 high-bit bytes (1 per ib32)
        const uint8_t* sc = block_ptr + 74;     // 8 scale bytes   (1 per ib32)
        const int8_t* q8d = q8[bi].qs;

        __m256i sumi = _mm256_setzero_si256();

        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            const uint8_t qhb = qh[ib32];
            const int idx0 = qs[0] | ((qhb << 8) & 0x300);
            const int idx1 = qs[1] | ((qhb << 6) & 0x300);
            const int idx2 = qs[2] | ((qhb << 4) & 0x300);
            const int idx3 = qs[3] | ((qhb << 2) & 0x300);
            qs += 4;

            const __m256i g = _mm256_set_epi64x(iq2s_grid[idx3], iq2s_grid[idx2], iq2s_grid[idx1],
                                                iq2s_grid[idx0]);
            const __m256i sm = expand_iq_signs_32(signs);
            signs += 4;

            const __m256i q8v = _mm256_loadu_si256((const __m256i*)(q8d + ib32 * 32));
            const __m256i q8s = _mm256_sign_epi8(q8v, sm);

            const __m256i dot16 = _mm256_maddubs_epi16(g, q8s);

            // Scales: (0.5+n)*0.25 == (2*n+1)*0.125; fold the (2*n+1) part into
            // the integer dot and apply 0.125*d at block end.
            const int s0 = 2 * (sc[ib32] & 0xf) + 1;
            const int s1 = 2 * (sc[ib32] >> 4) + 1;
            const __m256i scv =
                _mm256_set_m128i(_mm_set1_epi16((short)s1), _mm_set1_epi16((short)s0));
            sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(dot16, scv));
        }

        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d * 0.125f), _mm256_cvtepi32_ps(sumi), accumf);
    }

    return cpu::hsum_avx2(accumf);
}

static void gemv_iq2_s_q8k_transB_avx2(const float* a, const uint8_t* w, float* out, int M, int K,
                                       int N) {
    constexpr int QK_K = 256;
    constexpr int IQ2_S_BLOCK_SIZE = 82;
    const int nb = (K + QK_K - 1) / QK_K;

    if (M == 1) {
        cpu::scratch_vec<cpu::block_q8_K> q8_buf(nb);
        cpu::quantize_row_q8_K(a, q8_buf.data(), K);

        cpu::parallel_for_chunks(N, 1, [&](int n0, int n1) {
            for (int n = n0; n < n1; ++n) {
                const uint8_t* row = w + (size_t)n * nb * IQ2_S_BLOCK_SIZE;
                out[n] = dot_iq2_s_q8_K_avx2(row, q8_buf.data(), nb);
            }
        });
    } else {
        cpu::scratch_vec<cpu::block_q8_K> q8_all((size_t)M * nb);
        for (int m = 0; m < M; ++m)
            cpu::quantize_row_q8_K(a + m * K, q8_all.data() + (size_t)m * nb, K);

        cpu::parallel_for_chunks(N, 1, [&](int n0, int n1) {
            for (int n = n0; n < n1; ++n) {
                const uint8_t* row = w + (size_t)n * nb * IQ2_S_BLOCK_SIZE;
                for (int m = 0; m < M; ++m)
                    out[m * N + n] = dot_iq2_s_q8_K_avx2(row, q8_all.data() + (size_t)m * nb, nb);
            }
        });
    }
}

// ============================================================================
// IQ2_XS x Q8_K fused dot product (AVX2)
// IQ2_XS block: 74 bytes = d[2] + qs[32 uint16_t = 64B] + scales[8B]
// ============================================================================

static inline float dot_iq2_xs_q8_K_avx2(const uint8_t* iq2xs_row, const cpu::block_q8_K* q8,
                                         int nb) {
    constexpr int QK_K = 256;

    // Sign expansion masks (ported from llama.cpp ggml-cpu/arch/x86/quants.c)
    static const char block_sign_shuffle_mask_1[32] = {
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x02, 0x02,
        0x02, 0x02, 0x02, 0x02, 0x02, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04,
        0x04, 0x04, 0x06, 0x06, 0x06, 0x06, 0x06, 0x06, 0x06, 0x06,
    };
    static const char block_sign_shuffle_mask_2[32] = {
        0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0a, 0x0a, 0x0a,
        0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0c, 0x0c, 0x0c, 0x0c, 0x0c, 0x0c,
        0x0c, 0x0c, 0x0e, 0x0e, 0x0e, 0x0e, 0x0e, 0x0e, 0x0e, 0x0e,
    };
    static const uint8_t bit_selector_mask_bytes[32] = {
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04,
        0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20,
        0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    };
    static const uint8_t k_bit_helper[32] = {
        0x00, 0x80, 0x80, 0x00, 0x80, 0x00, 0x00, 0x80, 0x80, 0x00, 0x00,
        0x80, 0x00, 0x80, 0x80, 0x00, 0x00, 0x80, 0x80, 0x00, 0x80, 0x00,
        0x00, 0x80, 0x80, 0x00, 0x00, 0x80, 0x00, 0x80, 0x80, 0x00,
    };

    const __m256i mone = _mm256_set1_epi8(1);
    const __m256i bit_selector_mask = _mm256_loadu_si256((const __m256i*)bit_selector_mask_bytes);
    const __m256i block_sign_shuffle_1 =
        _mm256_loadu_si256((const __m256i*)block_sign_shuffle_mask_1);
    const __m256i block_sign_shuffle_2 =
        _mm256_loadu_si256((const __m256i*)block_sign_shuffle_mask_2);
    const __m256i bit_helper = _mm256_loadu_si256((const __m256i*)k_bit_helper);
    const __m256i m511 = _mm256_set1_epi16(511);
    const __m128i m4 = _mm_set1_epi8(0xf);
    const __m128i m1 = _mm_set1_epi8(1);

    __m256 accumf = _mm256_setzero_ps();

    for (int bi = 0; bi < nb; ++bi) {
        const uint8_t* block_ptr = iq2xs_row + (size_t)bi * 74;
        const float d =
            cpu::fp16_to_float_scalar(*reinterpret_cast<const uint16_t*>(block_ptr)) * q8[bi].d;
        const uint16_t* q2 = reinterpret_cast<const uint16_t*>(block_ptr + 2);
        const int8_t* q8d = q8[bi].qs;

        // Decode 8 scales -> 16 int8 scales (2*scale+1), matching llama.cpp
        uint64_t aux64;
        memcpy(&aux64, block_ptr + 66, 8);
        __m128i stmp = _mm_set1_epi64x(aux64);
        stmp =
            _mm_unpacklo_epi8(_mm_and_si128(stmp, m4), _mm_and_si128(_mm_srli_epi16(stmp, 4), m4));
        const __m128i scales = _mm_add_epi8(_mm_slli_epi16(stmp, 1), m1);

        __m256i sumi1 = _mm256_setzero_si256();
        __m256i sumi2 = _mm256_setzero_si256();

        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 4) {
            const __m256i q2_data = _mm256_loadu_si256((const __m256i*)q2);
            q2 += 16;

            // 16 grid indices (uint16, values 0..511) packed in 32-bit lanes.
            // Widen to int32 (the gather uses full 32-bit indices), then gather
            // the 8-byte grid entries directly with 4 x _mm256_i32gather_epi64
            // instead of spilling to the stack and doing 16 scalar loads.
            const __m256i g16 = _mm256_and_si256(q2_data, m511);
            const __m256i lo32 = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(g16));  // indices 0-7
            const __m256i hi32 = _mm256_cvtepu16_epi32(_mm256_extractf128_si256(g16, 1));  // 8-15
            const __m256i q2_1 = _mm256_i32gather_epi64((const long long*)iq2xs_grid,
                                                        _mm256_castsi256_si128(lo32), 8);
            const __m256i q2_2 = _mm256_i32gather_epi64((const long long*)iq2xs_grid,
                                                        _mm256_extractf128_si256(lo32, 1), 8);
            const __m256i q2_3 = _mm256_i32gather_epi64((const long long*)iq2xs_grid,
                                                        _mm256_castsi256_si128(hi32), 8);
            const __m256i q2_4 = _mm256_i32gather_epi64((const long long*)iq2xs_grid,
                                                        _mm256_extractf128_si256(hi32, 1), 8);

            // Sign bits: low 3 bits select ksigns_iq2xs entry, high bit via xors
            const __m256i partial_sign_bits = _mm256_srli_epi16(q2_data, 9);
            const __m256i partial_sign_bits_upper = _mm256_srli_epi16(q2_data, 13);
            const __m256i partial_sign_bits_for_counting =
                _mm256_xor_si256(partial_sign_bits, partial_sign_bits_upper);
            const __m256i odd_bits =
                _mm256_shuffle_epi8(bit_helper, partial_sign_bits_for_counting);
            const __m256i full_sign_bits = _mm256_or_si256(partial_sign_bits, odd_bits);

            const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)q8d);
            q8d += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i*)q8d);
            q8d += 32;
            const __m256i q8_3 = _mm256_loadu_si256((const __m256i*)q8d);
            q8d += 32;
            const __m256i q8_4 = _mm256_loadu_si256((const __m256i*)q8d);
            q8d += 32;

            const __m128i full_signs_l = _mm256_castsi256_si128(full_sign_bits);
            const __m128i full_signs_h = _mm256_extractf128_si256(full_sign_bits, 1);
            const __m256i full_signs_1 = make_m128i_si256(full_signs_l, full_signs_l);
            const __m256i full_signs_2 = make_m128i_si256(full_signs_h, full_signs_h);

            __m256i signs;
            signs = _mm256_shuffle_epi8(full_signs_1, block_sign_shuffle_1);
            signs =
                _mm256_cmpeq_epi8(_mm256_and_si256(signs, bit_selector_mask), bit_selector_mask);
            const __m256i q8s_1 = _mm256_sign_epi8(q8_1, _mm256_or_si256(signs, mone));

            signs = _mm256_shuffle_epi8(full_signs_1, block_sign_shuffle_2);
            signs =
                _mm256_cmpeq_epi8(_mm256_and_si256(signs, bit_selector_mask), bit_selector_mask);
            const __m256i q8s_2 = _mm256_sign_epi8(q8_2, _mm256_or_si256(signs, mone));

            signs = _mm256_shuffle_epi8(full_signs_2, block_sign_shuffle_1);
            signs =
                _mm256_cmpeq_epi8(_mm256_and_si256(signs, bit_selector_mask), bit_selector_mask);
            const __m256i q8s_3 = _mm256_sign_epi8(q8_3, _mm256_or_si256(signs, mone));

            signs = _mm256_shuffle_epi8(full_signs_2, block_sign_shuffle_2);
            signs =
                _mm256_cmpeq_epi8(_mm256_and_si256(signs, bit_selector_mask), bit_selector_mask);
            const __m256i q8s_4 = _mm256_sign_epi8(q8_4, _mm256_or_si256(signs, mone));

            const __m256i dot1 = _mm256_maddubs_epi16(q2_1, q8s_1);
            const __m256i dot2 = _mm256_maddubs_epi16(q2_2, q8s_2);
            const __m256i dot3 = _mm256_maddubs_epi16(q2_3, q8s_3);
            const __m256i dot4 = _mm256_maddubs_epi16(q2_4, q8s_4);

            const __m256i sc1 =
                _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, cpu::get_scale_shuffle(ib32 + 0)));
            const __m256i sc2 =
                _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, cpu::get_scale_shuffle(ib32 + 1)));
            const __m256i sc3 =
                _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, cpu::get_scale_shuffle(ib32 + 2)));
            const __m256i sc4 =
                _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, cpu::get_scale_shuffle(ib32 + 3)));

            sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(dot1, sc1));
            sumi2 = _mm256_add_epi32(sumi2, _mm256_madd_epi16(dot2, sc2));
            sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(dot3, sc3));
            sumi2 = _mm256_add_epi32(sumi2, _mm256_madd_epi16(dot4, sc4));
        }

        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d),
                                 _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);
    }

    return 0.125f * cpu::hsum_avx2(accumf);
}

static void gemv_iq2_xs_q8k_transB_avx2(const float* a, const uint8_t* w, float* out, int M, int K,
                                        int N) {
    constexpr int QK_K = 256;
    constexpr int IQ2_XS_BLOCK_SIZE = 74;
    const int nb = (K + QK_K - 1) / QK_K;

    if (M == 1) {
        cpu::scratch_vec<cpu::block_q8_K> q8_buf(nb);
        cpu::quantize_row_q8_K(a, q8_buf.data(), K);

        auto body = [&](int n0, int n1) {
            for (int n = n0; n < n1; ++n) {
                const uint8_t* row = w + (size_t)n * nb * IQ2_XS_BLOCK_SIZE;
                out[n] = dot_iq2_xs_q8_K_avx2(row, q8_buf.data(), nb);
            }
        };
        static const bool use_dynamic = std::getenv("FORGE_IQ2XS_GEMV_STATIC") == nullptr;
        if (use_dynamic)
            cpu::parallel_for_chunks_dynamic(N, 32, body);
        else
            cpu::parallel_for_chunks(N, 1, body);
    } else {
        cpu::scratch_vec<cpu::block_q8_K> q8_all((size_t)M * nb);
        for (int m = 0; m < M; ++m)
            cpu::quantize_row_q8_K(a + m * K, q8_all.data() + (size_t)m * nb, K);

        cpu::parallel_for_chunks(N, 1, [&](int n0, int n1) {
            for (int n = n0; n < n1; ++n) {
                const uint8_t* row = w + (size_t)n * nb * IQ2_XS_BLOCK_SIZE;
                for (int m = 0; m < M; ++m)
                    out[m * N + n] = dot_iq2_xs_q8_K_avx2(row, q8_all.data() + (size_t)m * nb, nb);
            }
        });
    }
}

// ============================================================================
// IQ3_S x Q8_K fused dot product (AVX2)
// IQ3_S block: 110 bytes = d[2] + qs[64B] + qh[8B] + signs[32B] + scales[4B]
// ============================================================================

// Build the 4 grid rows (each 8 bytes = [g1(4), g2(4)]) for one 32-element
// IQ3_S sub-block, using 8 qs bytes + one qh byte (9-bit indices).
static inline __m256i iq3s_grid_vec(const uint8_t* qs8, uint8_t qhb) {
    const uint64_t row0 = ((uint64_t)iq3s_grid[qs8[1] | ((qhb << 7) & 256)] << 32) |
                          (uint64_t)iq3s_grid[qs8[0] | ((qhb << 8) & 256)];
    const uint64_t row1 = ((uint64_t)iq3s_grid[qs8[3] | ((qhb << 5) & 256)] << 32) |
                          (uint64_t)iq3s_grid[qs8[2] | ((qhb << 6) & 256)];
    const uint64_t row2 = ((uint64_t)iq3s_grid[qs8[5] | ((qhb << 3) & 256)] << 32) |
                          (uint64_t)iq3s_grid[qs8[4] | ((qhb << 4) & 256)];
    const uint64_t row3 = ((uint64_t)iq3s_grid[qs8[7] | ((qhb << 1) & 256)] << 32) |
                          (uint64_t)iq3s_grid[qs8[6] | ((qhb << 2) & 256)];
    return _mm256_set_epi64x(row3, row2, row1, row0);
}

static inline float dot_iq3_s_q8_K_avx2(const uint8_t* iq3s_row, const cpu::block_q8_K* q8,
                                        int nb) {
    constexpr int QK_K = 256;
    constexpr int IQ3_S_BLOCK_SIZE = 110;

    __m256 accumf = _mm256_setzero_ps();

    for (int bi = 0; bi < nb; ++bi) {
        const uint8_t* block_ptr = iq3s_row + (size_t)bi * IQ3_S_BLOCK_SIZE;
        const float d =
            cpu::fp16_to_float_scalar(*reinterpret_cast<const uint16_t*>(block_ptr)) * q8[bi].d;
        const uint8_t* qs = block_ptr + 2;
        const uint8_t* qh = block_ptr + 2 + 64;
        const uint8_t* signs = block_ptr + 2 + 64 + 8;
        const uint8_t* sc = block_ptr + 2 + 64 + 8 + 32;
        const int8_t* q8d = q8[bi].qs;

        __m256i sumi = _mm256_setzero_si256();

        for (int k = 0; k < QK_K / 64; ++k) {
            const int sA = 2 * (sc[k] & 0xf) + 1;
            const int sB = 2 * (sc[k] >> 4) + 1;

            const __m256i gA = iq3s_grid_vec(qs + 16 * k, qh[2 * k]);
            const __m256i smA = expand_iq_signs_32(signs + 8 * k);
            const __m256i q8a = _mm256_loadu_si256((const __m256i*)(q8d + 64 * k));
            const __m256i q8sa = _mm256_sign_epi8(q8a, smA);
            const __m256i dotA = _mm256_maddubs_epi16(gA, q8sa);
            sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(dotA, _mm256_set1_epi16((short)sA)));

            const __m256i gB = iq3s_grid_vec(qs + 16 * k + 8, qh[2 * k + 1]);
            const __m256i smB = expand_iq_signs_32(signs + 8 * k + 4);
            const __m256i q8b = _mm256_loadu_si256((const __m256i*)(q8d + 64 * k + 32));
            const __m256i q8sb = _mm256_sign_epi8(q8b, smB);
            const __m256i dotB = _mm256_maddubs_epi16(gB, q8sb);
            sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(dotB, _mm256_set1_epi16((short)sB)));
        }

        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), accumf);
    }

    return cpu::hsum_avx2(accumf);
}

static void gemv_iq3_s_q8k_transB_avx2(const float* a, const uint8_t* w, float* out, int M, int K,
                                       int N) {
    constexpr int QK_K = 256;
    constexpr int IQ3_S_BLOCK_SIZE = 110;
    const int nb = (K + QK_K - 1) / QK_K;

    // Attention output projection is a decode hotspot on hybrid CPU layers.
    // Keep the original static partition as an A/B reference.
    static const bool use_dynamic = std::getenv("FORGE_IQ3S_ATTN_STATIC") == nullptr;
    constexpr int kIq3SAttnChunk = 32;

    if (M == 1) {
        cpu::scratch_vec<cpu::block_q8_K> q8_buf(nb);
        cpu::quantize_row_q8_K(a, q8_buf.data(), K);

        auto body = [&](int n0, int n1) {
            for (int n = n0; n < n1; ++n) {
                const uint8_t* row = w + (size_t)n * nb * IQ3_S_BLOCK_SIZE;
                out[n] = dot_iq3_s_q8_K_avx2(row, q8_buf.data(), nb);
            }
        };
        if (use_dynamic)
            cpu::parallel_for_chunks_dynamic(N, kIq3SAttnChunk, body);
        else
            cpu::parallel_for_chunks(N, 1, body);
    } else {
        cpu::scratch_vec<cpu::block_q8_K> q8_all((size_t)M * nb);
        for (int m = 0; m < M; ++m)
            cpu::quantize_row_q8_K(a + m * K, q8_all.data() + (size_t)m * nb, K);

        auto body = [&](int n0, int n1) {
            for (int n = n0; n < n1; ++n) {
                const uint8_t* row = w + (size_t)n * nb * IQ3_S_BLOCK_SIZE;
                for (int m = 0; m < M; ++m)
                    out[m * N + n] = dot_iq3_s_q8_K_avx2(row, q8_all.data() + (size_t)m * nb, nb);
            }
        };
        if (use_dynamic)
            cpu::parallel_for_chunks_dynamic(N, kIq3SAttnChunk, body);
        else
            cpu::parallel_for_chunks(N, 1, body);
    }
}

// ============================================================================
// IQ2_XXS x Q8_K fused dot product (AVX2)
// Ported from llama.cpp ggml_vec_dot_iq2_xxs_q8_K (ggml-cpu/arch/x86/quants.c).
// IQ2_XXS block: 66 bytes = d[2] + qs uint16[32] (64B), 256 elements.
// ============================================================================
static inline float dot_iq2_xxs_q8_K_avx2(const uint8_t* iq2xxs_row, const cpu::block_q8_K* q8,
                                          int nb) {
    constexpr int QK_K = 256;
    constexpr int IQ2_XXS_BLOCK_SIZE = 66;

    // keven_signs_q2xs[j]: 8 int8 sign bytes expanded from ksigns_iq2xs[j] bits
    // (bit k set -> -1). Derived at load so no 1KB table is hand-copied.
    static const int8_t* signs_bytes = [] {
        static int8_t table[1024];
        for (int j = 0; j < 128; ++j)
            for (int k = 0; k < 8; ++k)
                table[j * 8 + k] = ((ksigns_iq2xs[j] >> k) & 1) ? -1 : 1;
        return table;
    }();
    const uint64_t* signs64 = reinterpret_cast<const uint64_t*>(signs_bytes);

    uint32_t aux32[4];
    uint8_t* aux8 = reinterpret_cast<uint8_t*>(aux32);

    __m256 accumf = _mm256_setzero_ps();

    for (int bi = 0; bi < nb; ++bi) {
        const uint8_t* block_ptr = iq2xxs_row + (size_t)bi * IQ2_XXS_BLOCK_SIZE;
        const float d =
            cpu::fp16_to_float_scalar(*reinterpret_cast<const uint16_t*>(block_ptr)) * q8[bi].d;
        const uint16_t* q2 = reinterpret_cast<const uint16_t*>(block_ptr + 2);
        const int8_t* q8d = q8[bi].qs;

        __m256i sumi1 = _mm256_setzero_si256();
        __m256i sumi2 = _mm256_setzero_si256();

        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)q8d);
            q8d += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i*)q8d);
            q8d += 32;
            memcpy(aux32, q2, 4 * sizeof(uint32_t));
            q2 += 8;
            const __m256i q2_1 = _mm256_set_epi64x(iq2xxs_grid[aux8[3]], iq2xxs_grid[aux8[2]],
                                                   iq2xxs_grid[aux8[1]], iq2xxs_grid[aux8[0]]);
            const __m256i q2_2 = _mm256_set_epi64x(iq2xxs_grid[aux8[11]], iq2xxs_grid[aux8[10]],
                                                   iq2xxs_grid[aux8[9]], iq2xxs_grid[aux8[8]]);
            const __m256i s2_1 =
                _mm256_set_epi64x(signs64[(aux32[1] >> 21) & 127], signs64[(aux32[1] >> 14) & 127],
                                  signs64[(aux32[1] >> 7) & 127], signs64[aux32[1] & 127]);
            const __m256i s2_2 =
                _mm256_set_epi64x(signs64[(aux32[3] >> 21) & 127], signs64[(aux32[3] >> 14) & 127],
                                  signs64[(aux32[3] >> 7) & 127], signs64[aux32[3] & 127]);
            const __m256i q8s_1 = _mm256_sign_epi8(q8_1, s2_1);
            const __m256i q8s_2 = _mm256_sign_epi8(q8_2, s2_2);
            const __m256i dot1 = _mm256_maddubs_epi16(q2_1, q8s_1);
            const __m256i dot2 = _mm256_maddubs_epi16(q2_2, q8s_2);
            const uint16_t ls1 = aux32[1] >> 28;
            const uint16_t ls2 = aux32[3] >> 28;
            const __m256i p1 = _mm256_madd_epi16(dot1, _mm256_set1_epi16(2 * ls1 + 1));
            const __m256i p2 = _mm256_madd_epi16(dot2, _mm256_set1_epi16(2 * ls2 + 1));
            sumi1 = _mm256_add_epi32(sumi1, p1);
            sumi2 = _mm256_add_epi32(sumi2, p2);
        }

        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d),
                                 _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);
    }

    return 0.125f * cpu::hsum_avx2(accumf);
}

static void gemv_iq2_xxs_q8k_transB_avx2(const float* a, const uint8_t* w, float* out, int M, int K,
                                         int N) {
    constexpr int QK_K = 256;
    constexpr int IQ2_XXS_BLOCK_SIZE = 66;
    const int nb = (K + QK_K - 1) / QK_K;
    const size_t row_bytes = (size_t)nb * IQ2_XXS_BLOCK_SIZE;

    if (M == 1) {
        cpu::scratch_vec<cpu::block_q8_K> q8_buf(nb);
        cpu::quantize_row_q8_K(a, q8_buf.data(), K);

        cpu::parallel_for_chunks(N, 1, [&](int n0, int n1) {
            for (int n = n0; n < n1; ++n) {
                const uint8_t* row = w + (size_t)n * row_bytes;
                out[n] = dot_iq2_xxs_q8_K_avx2(row, q8_buf.data(), nb);
            }
        });
    } else {
        cpu::scratch_vec<cpu::block_q8_K> q8_all((size_t)M * nb);
        for (int m = 0; m < M; ++m)
            cpu::quantize_row_q8_K(a + (size_t)m * K, q8_all.data() + (size_t)m * nb, K);

        cpu::parallel_for_chunks(N, 1, [&](int n0, int n1) {
            for (int n = n0; n < n1; ++n) {
                const uint8_t* row = w + (size_t)n * row_bytes;
                for (int m = 0; m < M; ++m)
                    out[(size_t)m * N + n] =
                        dot_iq2_xxs_q8_K_avx2(row, q8_all.data() + (size_t)m * nb, nb);
            }
        });
    }
}

// ============================================================================
// IQ3_XXS x Q8_K fused dot product (AVX2)
// Ported from llama.cpp ggml_vec_dot_iq3_xxs_q8_K (ggml-cpu/arch/x86/quants.c).
// IQ3_XXS block: 98 bytes = d[2] + qs[64B] (4-bit grid idx per elem) + scales[32B].
// ============================================================================
static inline float dot_iq3_xxs_q8_K_avx2(const uint8_t* iq3xxs_row, const cpu::block_q8_K* q8,
                                          int nb) {
    constexpr int QK_K = 256;
    constexpr int IQ3_XXS_BLOCK_SIZE = 98;

    static const int8_t* signs_bytes = [] {
        static int8_t table[1024];
        for (int j = 0; j < 128; ++j)
            for (int k = 0; k < 8; ++k)
                table[j * 8 + k] = ((ksigns_iq2xs[j] >> k) & 1) ? -1 : 1;
        return table;
    }();
    const uint64_t* signs64 = reinterpret_cast<const uint64_t*>(signs_bytes);

    uint32_t aux32[2];

    __m256 accumf = _mm256_setzero_ps();

    for (int bi = 0; bi < nb; ++bi) {
        const uint8_t* block_ptr = iq3xxs_row + (size_t)bi * IQ3_XXS_BLOCK_SIZE;
        const float d =
            cpu::fp16_to_float_scalar(*reinterpret_cast<const uint16_t*>(block_ptr)) * q8[bi].d;
        const uint8_t* q3 = block_ptr + 2;
        const uint8_t* gas = q3 + QK_K / 4;
        const int8_t* q8d = q8[bi].qs;

        __m256i sumi1 = _mm256_setzero_si256();
        __m256i sumi2 = _mm256_setzero_si256();

        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)q8d);
            q8d += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i*)q8d);
            q8d += 32;
            const __m256i q2_1 = _mm256_set_epi32(
                iq3xxs_grid[q3[7]], iq3xxs_grid[q3[6]], iq3xxs_grid[q3[5]], iq3xxs_grid[q3[4]],
                iq3xxs_grid[q3[3]], iq3xxs_grid[q3[2]], iq3xxs_grid[q3[1]], iq3xxs_grid[q3[0]]);
            q3 += 8;
            const __m256i q2_2 = _mm256_set_epi32(
                iq3xxs_grid[q3[7]], iq3xxs_grid[q3[6]], iq3xxs_grid[q3[5]], iq3xxs_grid[q3[4]],
                iq3xxs_grid[q3[3]], iq3xxs_grid[q3[2]], iq3xxs_grid[q3[1]], iq3xxs_grid[q3[0]]);
            q3 += 8;
            memcpy(aux32, gas, 8);
            gas += 8;
            const __m256i s2_1 =
                _mm256_set_epi64x(signs64[(aux32[0] >> 21) & 127], signs64[(aux32[0] >> 14) & 127],
                                  signs64[(aux32[0] >> 7) & 127], signs64[aux32[0] & 127]);
            const __m256i s2_2 =
                _mm256_set_epi64x(signs64[(aux32[1] >> 21) & 127], signs64[(aux32[1] >> 14) & 127],
                                  signs64[(aux32[1] >> 7) & 127], signs64[aux32[1] & 127]);
            const __m256i q8s_1 = _mm256_sign_epi8(q8_1, s2_1);
            const __m256i q8s_2 = _mm256_sign_epi8(q8_2, s2_2);
            const __m256i dot1 = _mm256_maddubs_epi16(q2_1, q8s_1);
            const __m256i dot2 = _mm256_maddubs_epi16(q2_2, q8s_2);
            const uint16_t ls1 = aux32[0] >> 28;
            const uint16_t ls2 = aux32[1] >> 28;
            const __m256i p1 = _mm256_madd_epi16(dot1, _mm256_set1_epi16(2 * ls1 + 1));
            const __m256i p2 = _mm256_madd_epi16(dot2, _mm256_set1_epi16(2 * ls2 + 1));
            sumi1 = _mm256_add_epi32(sumi1, p1);
            sumi2 = _mm256_add_epi32(sumi2, p2);
        }

        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d),
                                 _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);
    }

    return 0.25f * cpu::hsum_avx2(accumf);
}

static void gemv_iq3_xxs_q8k_transB_avx2(const float* a, const uint8_t* w, float* out, int M, int K,
                                         int N) {
    constexpr int QK_K = 256;
    constexpr int IQ3_XXS_BLOCK_SIZE = 98;
    const int nb = (K + QK_K - 1) / QK_K;
    const size_t row_bytes = (size_t)nb * IQ3_XXS_BLOCK_SIZE;

    if (M == 1) {
        cpu::scratch_vec<cpu::block_q8_K> q8_buf(nb);
        cpu::quantize_row_q8_K(a, q8_buf.data(), K);

        // Same P/E hybrid-core rebalancing as the other decode GEMVs. Keep
        // the original static partition as an A/B reference.
        static const bool use_dynamic = std::getenv("FORGE_IQ3XXS_DOWN_STATIC") == nullptr;
        if (use_dynamic) {
            constexpr int kIq3XxsChunk = 32;
            cpu::parallel_for_chunks_dynamic(N, kIq3XxsChunk, [&](int n0, int n1) {
                for (int n = n0; n < n1; ++n) {
                    const uint8_t* row = w + (size_t)n * row_bytes;
                    out[n] = dot_iq3_xxs_q8_K_avx2(row, q8_buf.data(), nb);
                }
            });
        } else {
            cpu::parallel_for_chunks(N, 1, [&](int n0, int n1) {
                for (int n = n0; n < n1; ++n) {
                    const uint8_t* row = w + (size_t)n * row_bytes;
                    out[n] = dot_iq3_xxs_q8_K_avx2(row, q8_buf.data(), nb);
                }
            });
        }
    } else {
        cpu::scratch_vec<cpu::block_q8_K> q8_all((size_t)M * nb);
        for (int m = 0; m < M; ++m)
            cpu::quantize_row_q8_K(a + (size_t)m * K, q8_all.data() + (size_t)m * nb, K);

        cpu::parallel_for_chunks(N, 1, [&](int n0, int n1) {
            for (int n = n0; n < n1; ++n) {
                const uint8_t* row = w + (size_t)n * row_bytes;
                for (int m = 0; m < M; ++m)
                    out[(size_t)m * N + n] =
                        dot_iq3_xxs_q8_K_avx2(row, q8_all.data() + (size_t)m * nb, nb);
            }
        });
    }
}

// ============================================================================
// IQ1_M x Q8_K fused dot product (AVX2)
// Ported from llama.cpp ggml_vec_dot_iq1_m_q8_K (ggml-cpu/arch/x86/quants.c,
// non-BMI2 branch). IQ1_M block: 56 bytes = qs[32B] + qh[16B] + scales uint16[4]
// (block super-scale is packed into the top nibbles of scales).
// ============================================================================
#    define FORGE_IQ1M_DELTA 0.125f

// x·y for int8 vectors where x comes from an int8 grid table (may be negative):
// |x| * (y * sign(x)) via maddubs == exact x·y per 16-bit pair.
static inline __m256i mul_add_epi8_avx2(const __m256i x, const __m256i y) {
    const __m256i ax = _mm256_sign_epi8(x, x);
    const __m256i sy = _mm256_sign_epi8(y, x);
    return _mm256_maddubs_epi16(ax, sy);
}

static inline float dot_iq1_m_q8_K_avx2(const uint8_t* iq1m_row, const cpu::block_q8_K* q8,
                                        int nb) {
    constexpr int QK_K = 256;
    constexpr int IQ1_M_BLOCK_SIZE = 56;

    const __m256i mask = _mm256_set1_epi16(0x7);
    const __m256i mone = _mm256_set1_epi16(1);
    const __m256i mone8 = _mm256_set1_epi8(1);
    const __m256i mtwo8 = _mm256_set1_epi8(2);
    // VPSHUFB cannot cross 128-bit lanes so odd shifts go to upper half.
    const __m256i scales_shift = _mm256_set_epi64x(9, 3, 6, 0);

    __m256 accum1 = _mm256_setzero_ps();
    __m256 accum2 = _mm256_setzero_ps();

    for (int bi = 0; bi < nb; ++bi) {
        const uint8_t* block_ptr = iq1m_row + (size_t)bi * IQ1_M_BLOCK_SIZE;
        const int8_t* q8d = q8[bi].qs;
        const float q8_d = q8[bi].d;

        const uint8_t* qs = block_ptr;
        const uint8_t* qh = block_ptr + 32;
        const uint16_t* sc = reinterpret_cast<const uint16_t*>(block_ptr + 48);

        const uint16_t scale_bits = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) |
                                               ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
        const float d = q8_d * cpu::fp16_to_float_scalar(scale_bits);

        // Extract 3-bit scales (16 values -> 2*s+1 packed as 16-bit lanes).
        uint64_t sc64;
        memcpy(&sc64, sc, 8);
        __m256i scales = _mm256_set1_epi64x((long long)sc64);
        scales = _mm256_srlv_epi64(scales, scales_shift);
        scales = _mm256_add_epi16(_mm256_slli_epi16(_mm256_and_si256(scales, mask), 1), mone);

        // Indices to repeat each scale 8 times.
        __m256i scales_idx1 = _mm256_set1_epi16(0x0100);
        __m256i scales_idx2 = _mm256_add_epi8(scales_idx1, _mm256_set1_epi8(8));

        __m256i sumi1 = _mm256_setzero_si256();
        __m256i sumi2 = _mm256_setzero_si256();

        for (int ib = 0; ib < QK_K / 32; ib += 2) {
            const __m256i q1b_1 =
                _mm256_set_epi64x(iq1s_grid[qs[3] | (((uint16_t)qh[1] << 4) & 0x700)],
                                  iq1s_grid[qs[2] | (((uint16_t)qh[1] << 8) & 0x700)],
                                  iq1s_grid[qs[1] | (((uint16_t)qh[0] << 4) & 0x700)],
                                  iq1s_grid[qs[0] | (((uint16_t)qh[0] << 8) & 0x700)]);
            const __m256i q1b_2 =
                _mm256_set_epi64x(iq1s_grid[qs[7] | (((uint16_t)qh[3] << 4) & 0x700)],
                                  iq1s_grid[qs[6] | (((uint16_t)qh[3] << 8) & 0x700)],
                                  iq1s_grid[qs[5] | (((uint16_t)qh[2] << 4) & 0x700)],
                                  iq1s_grid[qs[4] | (((uint16_t)qh[2] << 8) & 0x700)]);

            const __m256i q8b_1 = _mm256_loadu_si256((const __m256i*)q8d);
            q8d += 32;
            const __m256i q8b_2 = _mm256_loadu_si256((const __m256i*)q8d);
            q8d += 32;

            const __m256i dot1 = mul_add_epi8_avx2(q1b_1, q8b_1);
            const __m256i dot2 = mul_add_epi8_avx2(q1b_2, q8b_2);

            // Delta terms: qh bit3/bit7 pick -1 or +1 per 8-element group.
            const __m256i delta1 = _mm256_set_epi64x(
                qh[1] & 0x80 ? (long long)0xffffffffffffffffULL : 0x0101010101010101LL,
                qh[1] & 0x08 ? (long long)0xffffffffffffffffULL : 0x0101010101010101LL,
                qh[0] & 0x80 ? (long long)0xffffffffffffffffULL : 0x0101010101010101LL,
                qh[0] & 0x08 ? (long long)0xffffffffffffffffULL : 0x0101010101010101LL);
            const __m256i delta2 = _mm256_set_epi64x(
                qh[3] & 0x80 ? (long long)0xffffffffffffffffULL : 0x0101010101010101LL,
                qh[3] & 0x08 ? (long long)0xffffffffffffffffULL : 0x0101010101010101LL,
                qh[2] & 0x80 ? (long long)0xffffffffffffffffULL : 0x0101010101010101LL,
                qh[2] & 0x08 ? (long long)0xffffffffffffffffULL : 0x0101010101010101LL);

            const __m256i dot3 = _mm256_maddubs_epi16(mone8, _mm256_sign_epi8(q8b_1, delta1));
            const __m256i dot4 = _mm256_maddubs_epi16(mone8, _mm256_sign_epi8(q8b_2, delta2));

            const __m256i scale1 = _mm256_shuffle_epi8(scales, scales_idx1);
            const __m256i scale2 = _mm256_shuffle_epi8(scales, scales_idx2);

            scales_idx1 = _mm256_add_epi8(scales_idx1, mtwo8);
            scales_idx2 = _mm256_add_epi8(scales_idx2, mtwo8);

            const __m256i p1 = _mm256_madd_epi16(dot1, scale1);
            const __m256i p2 = _mm256_madd_epi16(dot2, scale2);
            const __m256i p3 = _mm256_madd_epi16(dot3, scale1);
            const __m256i p4 = _mm256_madd_epi16(dot4, scale2);

            sumi1 = _mm256_add_epi32(sumi1, _mm256_add_epi32(p1, p2));
            sumi2 = _mm256_add_epi32(sumi2, _mm256_add_epi32(p3, p4));

            qs += 8;
            qh += 4;
        }

        const __m256 dv = _mm256_set1_ps(d);
        accum1 = _mm256_fmadd_ps(dv, _mm256_cvtepi32_ps(sumi1), accum1);
        accum2 = _mm256_fmadd_ps(dv, _mm256_cvtepi32_ps(sumi2), accum2);
    }

    return cpu::hsum_avx2(accum1) + FORGE_IQ1M_DELTA * cpu::hsum_avx2(accum2);
}

static void gemv_iq1_m_q8k_transB_avx2(const float* a, const uint8_t* w, float* out, int M, int K,
                                       int N) {
    constexpr int QK_K = 256;
    constexpr int IQ1_M_BLOCK_SIZE = 56;
    const int nb = (K + QK_K - 1) / QK_K;
    const size_t row_bytes = (size_t)nb * IQ1_M_BLOCK_SIZE;

    if (M == 1) {
        cpu::scratch_vec<cpu::block_q8_K> q8_buf(nb);
        cpu::quantize_row_q8_K(a, q8_buf.data(), K);

        cpu::parallel_for_chunks(N, 1, [&](int n0, int n1) {
            for (int n = n0; n < n1; ++n) {
                const uint8_t* row = w + (size_t)n * row_bytes;
                out[n] = dot_iq1_m_q8_K_avx2(row, q8_buf.data(), nb);
            }
        });
    } else {
        cpu::scratch_vec<cpu::block_q8_K> q8_all((size_t)M * nb);
        for (int m = 0; m < M; ++m)
            cpu::quantize_row_q8_K(a + (size_t)m * K, q8_all.data() + (size_t)m * nb, K);

        cpu::parallel_for_chunks(N, 1, [&](int n0, int n1) {
            for (int n = n0; n < n1; ++n) {
                const uint8_t* row = w + (size_t)n * row_bytes;
                for (int m = 0; m < M; ++m)
                    out[(size_t)m * N + n] =
                        dot_iq1_m_q8_K_avx2(row, q8_all.data() + (size_t)m * nb, nb);
            }
        });
    }
}

// ============================================================================
// IQ4_NL x Q8_K fused dot product (AVX2)
// IQ4_NL block: 18 bytes = d[2] + qs[16B] per 32 elements
// ============================================================================

static inline float dot_iq4_nl_q8_K_tail_avx2(const uint8_t* iq4nl_row,
                                              const cpu::block_q8_K* q8, int nb, int nsub_total) {
    constexpr int QK_K = 256;
    constexpr int IQ4_NL_BLOCK_SIZE = 18;
    constexpr int IQ4_NL_BLOCK_EL = 32;

    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m128i kvalues = _mm_loadu_si128((const __m128i*)kvalues_iq4nl);

    float acc = 0.0f;

    for (int bi = 0; bi < nb; ++bi) {
        const cpu::block_q8_K* y = q8 + bi;
        const float d_q8 = y->d;
        const int8_t* q8d = y->qs;

        const uint8_t* block_ptr =
            iq4nl_row + (size_t)bi * (QK_K / IQ4_NL_BLOCK_EL) * IQ4_NL_BLOCK_SIZE;
        float block_acc = 0.0f;
        // K not a multiple of QK_K (e.g. n_ff_exp=192): the weight row ends
        // early, so only touch the sub-blocks that carry real data. The q8_K
        // tail is zeroed, but a NaN/inf fp16 scale in the bytes *past* the row
        // would still poison the accumulator via 0 * NaN.
        const int nsub = std::min(QK_K / IQ4_NL_BLOCK_EL, nsub_total - bi * (QK_K / IQ4_NL_BLOCK_EL));

        for (int sb = 0; sb < nsub; ++sb) {
            float d = cpu::fp16_to_float_scalar(*reinterpret_cast<const uint16_t*>(block_ptr));
            const uint8_t* qs = block_ptr + 2;

            __m128i qs_vec = _mm_loadu_si128((const __m128i*)qs);
            __m128i low_nibbles = _mm_and_si128(qs_vec, m4);
            __m128i high_nibbles = _mm_and_si128(_mm_srli_epi16(qs_vec, 4), m4);

            __m128i vals_low = _mm_shuffle_epi8(kvalues, low_nibbles);
            __m128i vals_high = _mm_shuffle_epi8(kvalues, high_nibbles);

            __m128i q8_low = _mm_loadu_si128((const __m128i*)(q8d + sb * 32));
            __m128i q8_high = _mm_loadu_si128((const __m128i*)(q8d + sb * 32 + 16));

            __m256i vals_lo16 = _mm256_cvtepi8_epi16(vals_low);
            __m256i q8_lo16 = _mm256_cvtepi8_epi16(q8_low);
            __m256i p_lo = _mm256_madd_epi16(vals_lo16, q8_lo16);

            __m256i vals_hi16 = _mm256_cvtepi8_epi16(vals_high);
            __m256i q8_hi16 = _mm256_cvtepi8_epi16(q8_high);
            __m256i p_hi = _mm256_madd_epi16(vals_hi16, q8_hi16);

            __m256i p32 = _mm256_add_epi32(p_lo, p_hi);
            __m128i lo128 = _mm256_extracti128_si256(p32, 0);
            __m128i hi128 = _mm256_extracti128_si256(p32, 1);
            __m128i h = _mm_hadd_epi32(lo128, hi128);
            h = _mm_hadd_epi32(h, h);
            h = _mm_hadd_epi32(h, h);
            const int sum = _mm_cvtsi128_si32(h);

            block_acc += d * (float)sum;
            block_ptr += IQ4_NL_BLOCK_SIZE;
        }

        acc += d_q8 * block_acc;
    }

    return acc;
}

// Full-block wrapper (K a multiple of QK_K): used where a 3-arg dot function
// pointer is required (get_dot_q8k_fn / batched MoE matmul).
static inline float dot_iq4_nl_q8_K_avx2(const uint8_t* iq4nl_row, const cpu::block_q8_K* q8,
                                         int nb) {
    constexpr int QK_K = 256;
    constexpr int IQ4_NL_BLOCK_EL = 32;
    return dot_iq4_nl_q8_K_tail_avx2(iq4nl_row, q8, nb,
                                     nb * (QK_K / IQ4_NL_BLOCK_EL));
}

// IQ4_XS x Q8_K dot: 256-element block (136 bytes), 8 sub-blocks of 32.
// Sub-block scale (6-bit): ls = (scales_l[g] nibble) | (scales_h 2 bits), dl = d*(ls-32).
// Matches llama.cpp ggml_vec_dot_iq4_xs_q8_K_generic bit layout.
// Returns the 8 int32 lane sums for one 32-element IQ4_XS sub-block.
// Lane j holds the sum of 4 (dequantized weight * activation) products:
// lanes 0..3 cover the low nibbles (elements 0..15), lanes 4..7 the high
// nibbles (elements 16..31).  Keeping the lanes separate lets the caller apply
// the two sub-block scales with one vector FMADD instead of three horizontal
// additions and two scalar multiplies per sub-block.
static inline __m256i dot32x8_iq4xs_avx2(const uint8_t* qs, const int8_t* q8d,
                                         const __m128i& kvalues, const __m128i& m4) {
    __m128i qs_vec = _mm_loadu_si128((const __m128i*)qs);
    __m128i low_nibbles = _mm_and_si128(qs_vec, m4);
    __m128i high_nibbles = _mm_and_si128(_mm_srli_epi16(qs_vec, 4), m4);

    __m128i vals_low = _mm_shuffle_epi8(kvalues, low_nibbles);
    __m128i vals_high = _mm_shuffle_epi8(kvalues, high_nibbles);

    __m128i q8_low = _mm_loadu_si128((const __m128i*)q8d);
    __m128i q8_high = _mm_loadu_si128((const __m128i*)(q8d + 16));

    return _mm256_add_epi32(
        _mm256_madd_epi16(_mm256_cvtepi8_epi16(vals_low), _mm256_cvtepi8_epi16(q8_low)),
        _mm256_madd_epi16(_mm256_cvtepi8_epi16(vals_high), _mm256_cvtepi8_epi16(q8_high)));
}

// All 8 int32 lanes of a sub-block are converted to FP32 and multiplied by
// that sub-block's scale in a single FMADD: one horizontal sum per 256-element
// block instead of one per 32-element sub-block.
static inline float dot_iq4_xs_q8_K_avx2(const uint8_t* iq4xs_row, const cpu::block_q8_K* q8,
                                         int nb) {
    constexpr int QK_K = 256;
    constexpr int IQ4_XS_BLOCK_SIZE = 136;

    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m128i kvalues = _mm_loadu_si128((const __m128i*)kvalues_iq4nl);

    float acc = 0.0f;

    for (int bi = 0; bi < nb; ++bi) {
        const uint8_t* block_ptr = iq4xs_row + (size_t)bi * IQ4_XS_BLOCK_SIZE;
        const cpu::block_q8_K* y = q8 + bi;
        const float d = cpu::fp16_to_float_scalar(*reinterpret_cast<const uint16_t*>(block_ptr));
        const float d_q8 = y->d;
        uint16_t h = *reinterpret_cast<const uint16_t*>(block_ptr + 2);
        const uint8_t* scales_l = block_ptr + 4;
        const uint8_t* qs = block_ptr + 8;
        const int8_t* q8d = y->qs;

        __m256 block_sum = _mm256_setzero_ps();
        for (int g = 0; g < QK_K / 64; ++g) {
            const uint8_t ls1 =
                static_cast<uint8_t>(scales_l[g] & 0xf) | static_cast<uint8_t>((h << 4) & 0x30);
            const uint8_t ls2 =
                static_cast<uint8_t>(scales_l[g] >> 4) | static_cast<uint8_t>((h << 2) & 0x30);
            h >>= 4;
            const float d1 = d * static_cast<float>(ls1 - 32);
            const float d2 = d * static_cast<float>(ls2 - 32);

            __m256i p1 = dot32x8_iq4xs_avx2(qs + g * 32, q8d + g * 64, kvalues, m4);
            __m256i p2 = dot32x8_iq4xs_avx2(qs + g * 32 + 16, q8d + g * 64 + 32, kvalues, m4);
            block_sum = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(p1), block_sum);
            block_sum = _mm256_fmadd_ps(_mm256_set1_ps(d2), _mm256_cvtepi32_ps(p2), block_sum);
        }

        acc += d_q8 * cpu::hsum_avx2(block_sum);
    }

    return acc;
}

static void gemv_iq4_xs_q8k_transB_avx2(const float* a, const uint8_t* w, float* out, int M, int K,
                                        int N) {
    constexpr int QK_K = 256;
    constexpr int IQ4_XS_BLOCK_SIZE = 136;
    const int nb = (K + QK_K - 1) / QK_K;
    const size_t row_bytes = (size_t)nb * IQ4_XS_BLOCK_SIZE;

    if (M == 1) {
        cpu::scratch_vec<cpu::block_q8_K> q8_buf(nb);
        cpu::quantize_row_q8_K(a, q8_buf.data(), K);

        // 动态划分: P/E 混合核上静态均分会被 E 核拖尾, 让快核多领行.
        // 32 行/块: 原子争用仍可忽略, 同时保持足够的重平衡粒度.
        constexpr int kIq4XsChunk = 32;
        cpu::parallel_for_chunks_dynamic(N, kIq4XsChunk, [&](int n0, int n1) {
            for (int n = n0; n < n1; ++n) {
                const uint8_t* row = w + (size_t)n * row_bytes;
                out[n] = dot_iq4_xs_q8_K_avx2(row, q8_buf.data(), nb);
            }
        });
    } else {
        cpu::scratch_vec<cpu::block_q8_K> q8_all((size_t)M * nb);
        for (int m = 0; m < M; ++m)
            cpu::quantize_row_q8_K(a + m * K, q8_all.data() + (size_t)m * nb, K);

        cpu::parallel_for_chunks(N, 1, [&](int n0, int n1) {
            for (int n = n0; n < n1; ++n) {
                const uint8_t* row = w + (size_t)n * row_bytes;
                for (int m = 0; m < M; ++m)
                    out[m * N + n] = dot_iq4_xs_q8_K_avx2(row, q8_all.data() + (size_t)m * nb, nb);
            }
        });
    }
}

}  // namespace ops
}  // namespace forge

namespace forge {
namespace cpu {

// Defined in cpu_gemv.h. Declared here so standalone users of quants.h can
// compile the mixed IQ4_XS/Q5_K KV kernel without pulling in the heavier GEMV
// header (which in turn needs vec.h / gemm_microkernel.h).
static inline float dot_q5_K_q8_K_avx2(const uint8_t* q5_row, const block_q8_K* q8, int nb);

static void gemv_iq4_xs_ffn_down_residual_avx2(const float* a, const uint8_t* w,
                                               const float* residual, float* out, int K, int N) {
    constexpr int QK_K = 256;
    constexpr int IQ4_XS_BLOCK_SIZE = 136;
    const int nb = (K + QK_K - 1) / QK_K;

    scratch_vec<block_q8_K> q8_buf(nb);
    quantize_row_q8_K(a, q8_buf.data(), K);

    parallel_for_chunks(N, 1, [&](int n0, int n1) {
        for (int n = n0; n < n1; ++n) {
            const uint8_t* row = w + (size_t)n * nb * IQ4_XS_BLOCK_SIZE;
            out[n] = ops::dot_iq4_xs_q8_K_avx2(row, q8_buf.data(), nb) + residual[n];
        }
    });
}

static void gemv_iq4_xs_fused_ffn_up_avx2(const float* a, const uint8_t* w_gate,
                                          const uint8_t* w_up, float* out, int K, int N) {
    constexpr int QK_K = 256;
    constexpr int IQ4_XS_BLOCK_SIZE = 136;
    const int nb = (K + QK_K - 1) / QK_K;

    scratch_vec<block_q8_K> q8_buf(nb);
    quantize_row_q8_K(a, q8_buf.data(), K);

    // Match the single-GEMV IQ4_XS path: P/E hybrid cores need dynamic chunks.
    // Keep the old static/scalar path as an A/B reference via env opt-out.
    static const bool use_dynamic = std::getenv("FORGE_IQ4XS_FUSED_STATIC") == nullptr;
    if (use_dynamic) {
        constexpr int kIq4XsChunk = 32;
        scratch_vec<float> gate_buf(N), up_buf(N);
        parallel_for_chunks_dynamic(N, kIq4XsChunk, [&](int n0, int n1) {
            for (int n = n0; n < n1; ++n) {
                const uint8_t* gate_row = w_gate + (size_t)n * nb * IQ4_XS_BLOCK_SIZE;
                const uint8_t* up_row = w_up + (size_t)n * nb * IQ4_XS_BLOCK_SIZE;
                gate_buf[n] = ops::dot_iq4_xs_q8_K_avx2(gate_row, q8_buf.data(), nb);
                up_buf[n] = ops::dot_iq4_xs_q8_K_avx2(up_row, q8_buf.data(), nb);
            }
        });
        cpu::silu_mul_f32_vec(gate_buf.data(), up_buf.data(), out, N);
    } else {
        auto silu = [](float x) -> float { return x / (1.0f + std::exp(-x)); };
        parallel_for_chunks(N, 1, [&](int n0, int n1) {
            for (int n = n0; n < n1; ++n) {
                const uint8_t* gate_row = w_gate + (size_t)n * nb * IQ4_XS_BLOCK_SIZE;
                const uint8_t* up_row = w_up + (size_t)n * nb * IQ4_XS_BLOCK_SIZE;

                float gate_val = silu(ops::dot_iq4_xs_q8_K_avx2(gate_row, q8_buf.data(), nb));
                float up_val = ops::dot_iq4_xs_q8_K_avx2(up_row, q8_buf.data(), nb);
                out[n] = gate_val * up_val;
            }
        });
    }
}

// IQ3_S SiLUGated FFN gate+up in one parallel region: one activation
// quantization, one barrier, and the gated row lives in L1 between the two
// dot products.  Numerically identical to gate/up matmul + silu_multiply.
static void gemv_iq3_s_fused_ffn_up_avx2(const float* a, const uint8_t* w_gate, const uint8_t* w_up,
                                         float* out, int K, int N) {
    constexpr int QK_K = 256;
    constexpr int IQ3_S_BLOCK_SIZE = 110;
    const int nb = (K + QK_K - 1) / QK_K;

    scratch_vec<block_q8_K> q8_buf(nb);
    quantize_row_q8_K(a, q8_buf.data(), K);

    // ops::silu_multiply uses silu_mul_f32_vec; match it bit-for-bit. Keep the
    // old scalar path available via FORGE_IQ3S_FUSED_SCALAR for A/B.
    static const bool use_vectorized = std::getenv("FORGE_IQ3S_FUSED_SCALAR") == nullptr;
    if (use_vectorized) {
        scratch_vec<float> gate_buf(N), up_buf(N);
        parallel_for_chunks(N, 1, [&](int n0, int n1) {
            for (int n = n0; n < n1; ++n) {
                const uint8_t* gate_row = w_gate + (size_t)n * nb * IQ3_S_BLOCK_SIZE;
                const uint8_t* up_row = w_up + (size_t)n * nb * IQ3_S_BLOCK_SIZE;
                gate_buf[n] = ops::dot_iq3_s_q8_K_avx2(gate_row, q8_buf.data(), nb);
                up_buf[n] = ops::dot_iq3_s_q8_K_avx2(up_row, q8_buf.data(), nb);
            }
        });
        cpu::silu_mul_f32_vec(gate_buf.data(), up_buf.data(), out, N);
        return;
    }

    auto silu = [](float x) -> float { return x / (1.0f + std::exp(-x)); };
    parallel_for_chunks(N, 1, [&](int n0, int n1) {
        for (int n = n0; n < n1; ++n) {
            const uint8_t* gate_row = w_gate + (size_t)n * nb * IQ3_S_BLOCK_SIZE;
            const uint8_t* up_row = w_up + (size_t)n * nb * IQ3_S_BLOCK_SIZE;

            float gate_val = silu(ops::dot_iq3_s_q8_K_avx2(gate_row, q8_buf.data(), nb));
            float up_val = ops::dot_iq3_s_q8_K_avx2(up_row, q8_buf.data(), nb);
            out[n] = gate_val * up_val;
        }
    });
}

// IQ2_S SiLUGated FFN gate+up in one parallel region: one activation
// quantization, one barrier, and SiLU(gate)*up fused into the output.
static void gemv_iq2_s_fused_ffn_up_avx2(const float* a, const uint8_t* w_gate, const uint8_t* w_up,
                                         float* out, int K, int N) {
    constexpr int QK_K = 256;
    constexpr int IQ2_S_BLOCK_SIZE = 82;
    const int nb = (K + QK_K - 1) / QK_K;

    scratch_vec<block_q8_K> q8_buf(nb);
    quantize_row_q8_K(a, q8_buf.data(), K);

    // Match the other fused FFN kernels: P/E hybrid cores need dynamic chunks,
    // and a vectorized SiLU avoids one scalar libm exp per output row. Keep the
    // old static/scalar path as an A/B reference via env opt-out.
    static const bool use_dynamic = std::getenv("FORGE_IQ2S_FUSED_STATIC") == nullptr;
    static const bool inline_silu =
        std::getenv("FORGE_IQ2S_FUSED_NO_INLINE_SILU") == nullptr;
    if (use_dynamic && inline_silu) {
        // Compute SiLU(gate)*up inside each dynamic chunk. This keeps the same
        // vectorized exp approximation and the same per-element order, but
        // removes two N-length scratch buffers and the second full-row pass.
        constexpr int kIq2SChunk = 32;
        parallel_for_chunks_dynamic(N, kIq2SChunk, [&](int n0, int n1) {
            float gate_chunk[kIq2SChunk], up_chunk[kIq2SChunk];
            const int len = n1 - n0;
            for (int n = n0; n < n1; ++n) {
                const uint8_t* gate_row = w_gate + (size_t)n * nb * IQ2_S_BLOCK_SIZE;
                const uint8_t* up_row = w_up + (size_t)n * nb * IQ2_S_BLOCK_SIZE;
                gate_chunk[n - n0] = ops::dot_iq2_s_q8_K_avx2(gate_row, q8_buf.data(), nb);
                up_chunk[n - n0] = ops::dot_iq2_s_q8_K_avx2(up_row, q8_buf.data(), nb);
            }
            cpu::silu_mul_f32_vec(gate_chunk, up_chunk, out + n0, len);
        });
    } else if (use_dynamic) {
        constexpr int kIq2SChunk = 32;
        scratch_vec<float> gate_buf(N), up_buf(N);
        parallel_for_chunks_dynamic(N, kIq2SChunk, [&](int n0, int n1) {
            for (int n = n0; n < n1; ++n) {
                const uint8_t* gate_row = w_gate + (size_t)n * nb * IQ2_S_BLOCK_SIZE;
                const uint8_t* up_row = w_up + (size_t)n * nb * IQ2_S_BLOCK_SIZE;
                gate_buf[n] = ops::dot_iq2_s_q8_K_avx2(gate_row, q8_buf.data(), nb);
                up_buf[n] = ops::dot_iq2_s_q8_K_avx2(up_row, q8_buf.data(), nb);
            }
        });
        cpu::silu_mul_f32_vec(gate_buf.data(), up_buf.data(), out, N);
    } else {
        auto silu = [](float x) -> float { return x / (1.0f + std::exp(-x)); };
        parallel_for_chunks(N, 1, [&](int n0, int n1) {
            for (int n = n0; n < n1; ++n) {
                const uint8_t* gate_row = w_gate + (size_t)n * nb * IQ2_S_BLOCK_SIZE;
                const uint8_t* up_row = w_up + (size_t)n * nb * IQ2_S_BLOCK_SIZE;

                float gate_val = silu(ops::dot_iq2_s_q8_K_avx2(gate_row, q8_buf.data(), nb));
                float up_val = ops::dot_iq2_s_q8_K_avx2(up_row, q8_buf.data(), nb);
                out[n] = gate_val * up_val;
            }
        });
    }
}

// IQ2_XS SiLUGated FFN gate+up. IQ2_XS benefits from dynamic chunks on this
// machine, so mirror the standalone GEMV policy while keeping one quantization
// and one parallel region. FORGE_IQ2XS_FUSED_STATIC restores chunk=1.
static void gemv_iq2_xs_fused_ffn_up_avx2(const float* a, const uint8_t* w_gate,
                                          const uint8_t* w_up, float* out, int K, int N) {
    constexpr int QK_K = 256;
    constexpr int IQ2_XS_BLOCK_SIZE = 74;
    const int nb = (K + QK_K - 1) / QK_K;

    scratch_vec<block_q8_K> q8_buf(nb);
    quantize_row_q8_K(a, q8_buf.data(), K);

    static const bool use_dynamic = std::getenv("FORGE_IQ2XS_FUSED_STATIC") == nullptr;
    if (use_dynamic) {
        scratch_vec<float> gate_buf(N), up_buf(N);
        parallel_for_chunks_dynamic(N, 32, [&](int n0, int n1) {
            for (int n = n0; n < n1; ++n) {
                const uint8_t* gate_row = w_gate + (size_t)n * nb * IQ2_XS_BLOCK_SIZE;
                const uint8_t* up_row = w_up + (size_t)n * nb * IQ2_XS_BLOCK_SIZE;
                gate_buf[n] = ops::dot_iq2_xs_q8_K_avx2(gate_row, q8_buf.data(), nb);
                up_buf[n] = ops::dot_iq2_xs_q8_K_avx2(up_row, q8_buf.data(), nb);
            }
        });
        cpu::silu_mul_f32_vec(gate_buf.data(), up_buf.data(), out, N);
    } else {
        auto silu = [](float x) -> float { return x / (1.0f + std::exp(-x)); };
        parallel_for_chunks(N, 1, [&](int n0, int n1) {
            for (int n = n0; n < n1; ++n) {
                const uint8_t* gate_row = w_gate + (size_t)n * nb * IQ2_XS_BLOCK_SIZE;
                const uint8_t* up_row = w_up + (size_t)n * nb * IQ2_XS_BLOCK_SIZE;
                float gate_val = silu(ops::dot_iq2_xs_q8_K_avx2(gate_row, q8_buf.data(), nb));
                float up_val = ops::dot_iq2_xs_q8_K_avx2(up_row, q8_buf.data(), nb);
                out[n] = gate_val * up_val;
            }
        });
    }
}

// IQ2_XXS SiLUGated FFN gate+up. Standalone IQ2_XXS GEMVs regress with dynamic
// chunks on P/E cores, so keep the static partition here. FORGE_IQ2XXS_FUSED_DYNAMIC
// is available as an A/B experiment.
static void gemv_iq2_xxs_fused_ffn_up_avx2(const float* a, const uint8_t* w_gate,
                                           const uint8_t* w_up, float* out, int K, int N) {
    constexpr int QK_K = 256;
    constexpr int IQ2_XXS_BLOCK_SIZE = 66;
    const int nb = (K + QK_K - 1) / QK_K;
    const size_t row_bytes = (size_t)nb * IQ2_XXS_BLOCK_SIZE;

    scratch_vec<block_q8_K> q8_buf(nb);
    quantize_row_q8_K(a, q8_buf.data(), K);

    scratch_vec<float> gate_buf(N), up_buf(N);
    auto body = [&](int n0, int n1) {
        for (int n = n0; n < n1; ++n) {
            const uint8_t* gate_row = w_gate + (size_t)n * row_bytes;
            const uint8_t* up_row = w_up + (size_t)n * row_bytes;
            gate_buf[n] = ops::dot_iq2_xxs_q8_K_avx2(gate_row, q8_buf.data(), nb);
            up_buf[n] = ops::dot_iq2_xxs_q8_K_avx2(up_row, q8_buf.data(), nb);
        }
    };
    static const bool use_dynamic = std::getenv("FORGE_IQ2XXS_FUSED_DYNAMIC") != nullptr;
    if (use_dynamic)
        parallel_for_chunks_dynamic(N, 32, body);
    else
        parallel_for_chunks(N, 1, body);
    cpu::silu_mul_f32_vec(gate_buf.data(), up_buf.data(), out, N);
}

// Expert down GEMV with direct weighted accumulation into the caller's output
// row. Avoids allocating a temporary [1,N] Tensor and copying it back for every
// routed expert. The dot arithmetic and accumulation order are unchanged.
#    define DEFINE_IQ_GEMV_ADD_SCALED(NAME, DOT, BLOCK_SIZE, DYNAMIC_CHUNKS)         \
        static void NAME(const float* a, const uint8_t* w, float* out, int K, int N, \
                         float scale) {                                              \
            constexpr int QK_K = 256;                                                \
            constexpr int BLOCK = BLOCK_SIZE;                                        \
            const int nb = (K + QK_K - 1) / QK_K;                                    \
            scratch_vec<block_q8_K> q8_buf(nb);                                      \
            quantize_row_q8_K(a, q8_buf.data(), K);                                  \
            auto body = [&](int n0, int n1) {                                        \
                for (int n = n0; n < n1; ++n) {                                      \
                    const uint8_t* row = w + (size_t)n * nb * BLOCK;                 \
                    out[n] += scale * DOT(row, q8_buf.data(), nb);                   \
                }                                                                    \
            };                                                                       \
            if (DYNAMIC_CHUNKS)                                                      \
                parallel_for_chunks_dynamic(N, 32, body);                            \
            else                                                                     \
                parallel_for_chunks(N, 1, body);                                     \
        }

DEFINE_IQ_GEMV_ADD_SCALED(gemv_iq2_s_add_scaled_avx2, ops::dot_iq2_s_q8_K_avx2, 82, false)
DEFINE_IQ_GEMV_ADD_SCALED(gemv_iq2_xs_add_scaled_avx2, ops::dot_iq2_xs_q8_K_avx2, 74, true)
DEFINE_IQ_GEMV_ADD_SCALED(gemv_iq2_xxs_add_scaled_avx2, ops::dot_iq2_xxs_q8_K_avx2, 66, false)
DEFINE_IQ_GEMV_ADD_SCALED(gemv_iq3_s_add_scaled_avx2, ops::dot_iq3_s_q8_K_avx2, 110, false)

#    undef DEFINE_IQ_GEMV_ADD_SCALED

// Batched MoE down: quantize each expert's gated row into one scratch block,
// then compute all routed experts in one parallel region. The kernel writes
// partial[E,N] = scale[e] * dot(...); the caller reduces in original expert
// order so floating-point addition order is unchanged.
#    define DEFINE_IQ_ADD_SCALED_BATCH(NAME, DOT, BLOCK_SIZE, DYNAMIC_CHUNKS)                   \
        static void NAME(const float* const* xs, const uint8_t* const* ws, const float* scales, \
                         float* partial, int E, int K, int N) {                                 \
            constexpr int QK_K = 256;                                                           \
            constexpr int BLOCK = BLOCK_SIZE;                                                   \
            const int nb = (K + QK_K - 1) / QK_K;                                               \
            scratch_vec<block_q8_K> q8_all(static_cast<size_t>(E) * nb);                        \
            for (int e = 0; e < E; ++e)                                                         \
                quantize_row_q8_K(xs[e], q8_all.data() + static_cast<size_t>(e) * nb, K);       \
            const size_t total = static_cast<size_t>(E) * static_cast<size_t>(N);               \
            auto body = [&](size_t i0, size_t i1) {                                             \
                for (size_t i = i0; i < i1; ++i) {                                              \
                    const int e = static_cast<int>(i / static_cast<size_t>(N));                 \
                    const int n = static_cast<int>(i % static_cast<size_t>(N));                 \
                    const uint8_t* row = ws[e] + (size_t)n * nb * BLOCK;                        \
                    partial[i] = scales[e] * DOT(row, q8_all.data() + (size_t)e * nb, nb);      \
                }                                                                               \
            };                                                                                  \
            if (DYNAMIC_CHUNKS)                                                                 \
                parallel_for_chunks_dynamic(static_cast<int>(total), 32, [&](int i0, int i1) {  \
                    body(static_cast<size_t>(i0), static_cast<size_t>(i1));                     \
                });                                                                             \
            else                                                                                \
                parallel_for_chunks(static_cast<int>(total), 1, [&](int i0, int i1) {           \
                    body(static_cast<size_t>(i0), static_cast<size_t>(i1));                     \
                });                                                                             \
        }

DEFINE_IQ_ADD_SCALED_BATCH(gemv_iq2_s_add_scaled_batch_avx2, ops::dot_iq2_s_q8_K_avx2, 82, false)
DEFINE_IQ_ADD_SCALED_BATCH(gemv_iq2_xs_add_scaled_batch_avx2, ops::dot_iq2_xs_q8_K_avx2, 74, true)
DEFINE_IQ_ADD_SCALED_BATCH(gemv_iq2_xxs_add_scaled_batch_avx2, ops::dot_iq2_xxs_q8_K_avx2, 66,
                           false)
DEFINE_IQ_ADD_SCALED_BATCH(gemv_iq3_s_add_scaled_batch_avx2, ops::dot_iq3_s_q8_K_avx2, 110, false)

#    undef DEFINE_IQ_ADD_SCALED_BATCH

// Batched MoE gate+up: quantize the shared token ONCE, then compute all routed
// experts in one parallel region. Outputs are [E,N]; the per-expert SiLU gate
// uses the same silu_mul_f32_vec approximation as the non-batched path.
#    define DEFINE_IQ_BATCH_GATE_UP(NAME, DOT, BLOCK_SIZE, DYNAMIC_CHUNKS)                         \
        static void NAME(const float* a, const uint8_t* const* gate_w, const uint8_t* const* up_w, \
                         float* out, int E, int K, int N) {                                        \
            constexpr int QK_K = 256;                                                              \
            constexpr int BLOCK = BLOCK_SIZE;                                                      \
            const int nb = (K + QK_K - 1) / QK_K;                                                  \
            scratch_vec<block_q8_K> q8_buf(nb);                                                    \
            quantize_row_q8_K(a, q8_buf.data(), K);                                                \
            const size_t total = static_cast<size_t>(E) * static_cast<size_t>(N);                  \
            scratch_vec<float> gate_buf(total), up_buf(total);                                     \
            auto body = [&](size_t i0, size_t i1) {                                                \
                for (size_t i = i0; i < i1; ++i) {                                                 \
                    const int e = static_cast<int>(i / static_cast<size_t>(N));                    \
                    const int n = static_cast<int>(i % static_cast<size_t>(N));                    \
                    const uint8_t* grow = gate_w[e] + (size_t)n * nb * BLOCK;                      \
                    const uint8_t* urow = up_w[e] + (size_t)n * nb * BLOCK;                        \
                    gate_buf[i] = DOT(grow, q8_buf.data(), nb);                                    \
                    up_buf[i] = DOT(urow, q8_buf.data(), nb);                                      \
                }                                                                                  \
            };                                                                                     \
            if (DYNAMIC_CHUNKS)                                                                    \
                parallel_for_chunks_dynamic(static_cast<int>(total), 32, [&](int i0, int i1) {     \
                    body(static_cast<size_t>(i0), static_cast<size_t>(i1));                        \
                });                                                                                \
            else                                                                                   \
                parallel_for_chunks(static_cast<int>(total), 1, [&](int i0, int i1) {              \
                    body(static_cast<size_t>(i0), static_cast<size_t>(i1));                        \
                });                                                                                \
            for (int e = 0; e < E; ++e) {                                                          \
                const size_t off = static_cast<size_t>(e) * static_cast<size_t>(N);                \
                cpu::silu_mul_f32_vec(gate_buf.data() + off, up_buf.data() + off, out + off, N);   \
            }                                                                                      \
        }

DEFINE_IQ_BATCH_GATE_UP(gemv_iq2_s_batch_gate_up_avx2, ops::dot_iq2_s_q8_K_avx2, 82, false)
DEFINE_IQ_BATCH_GATE_UP(gemv_iq2_xs_batch_gate_up_avx2, ops::dot_iq2_xs_q8_K_avx2, 74, true)
DEFINE_IQ_BATCH_GATE_UP(gemv_iq2_xxs_batch_gate_up_avx2, ops::dot_iq2_xxs_q8_K_avx2, 66, false)
DEFINE_IQ_BATCH_GATE_UP(gemv_iq3_s_batch_gate_up_avx2, ops::dot_iq3_s_q8_K_avx2, 110, false)
DEFINE_IQ_BATCH_GATE_UP(gemv_iq3_xxs_batch_gate_up_avx2, ops::dot_iq3_xxs_q8_K_avx2, 98, false)

#    undef DEFINE_IQ_BATCH_GATE_UP

// IQ2_XXS attention Q + output-gate projections in one parallel region: the
// Q8_K activation is quantized once and both weight stacks share the same
// thread partition. Output layout is [q(Nq), gate(Ng)] per row.
static void gemv_iq2_xxs_fused_q_gate_avx2(const float* a, const uint8_t* w_q,
                                           const uint8_t* w_gate, float* out, int M, int K, int Nq,
                                           int Ng) {
    constexpr int QK_K = 256;
    constexpr int IQ2_XXS_BLOCK_SIZE = 66;
    const int nb = (K + QK_K - 1) / QK_K;
    const size_t row_bytes = (size_t)nb * IQ2_XXS_BLOCK_SIZE;
    const int total = Nq + Ng;
    const size_t out_stride = (size_t)total;

    // Decode and prefill share this kernel; P/E hybrid cores need dynamic
    // chunks. Keep the old static partition as an A/B reference.
    static const bool use_dynamic = std::getenv("FORGE_IQ2XXS_QGATE_STATIC") == nullptr;
    constexpr int kIq2XxsQGateChunk = 32;

    if (M == 1) {
        scratch_vec<block_q8_K> q8_buf(nb);
        quantize_row_q8_K(a, q8_buf.data(), K);
        auto body = [&](int n0, int n1) {
            for (int n = n0; n < n1; ++n) {
                const uint8_t* row =
                    (n < Nq) ? w_q + (size_t)n * row_bytes : w_gate + (size_t)(n - Nq) * row_bytes;
                out[n] = ops::dot_iq2_xxs_q8_K_avx2(row, q8_buf.data(), nb);
            }
        };
        if (use_dynamic)
            parallel_for_chunks_dynamic(total, kIq2XxsQGateChunk, body);
        else
            parallel_for_chunks(total, 1, body);
    } else {
        scratch_vec<block_q8_K> q8_all((size_t)M * nb);
        for (int m = 0; m < M; ++m)
            quantize_row_q8_K(a + (size_t)m * K, q8_all.data() + (size_t)m * nb, K);
        auto body = [&](int n0, int n1) {
            for (int n = n0; n < n1; ++n) {
                const uint8_t* row =
                    (n < Nq) ? w_q + (size_t)n * row_bytes : w_gate + (size_t)(n - Nq) * row_bytes;
                for (int m = 0; m < M; ++m) {
                    out[(size_t)m * out_stride + n] =
                        ops::dot_iq2_xxs_q8_K_avx2(row, q8_all.data() + (size_t)m * nb, nb);
                }
            }
        };
        if (use_dynamic)
            parallel_for_chunks_dynamic(total, kIq2XxsQGateChunk, body);
        else
            parallel_for_chunks(total, 1, body);
    }
}

// IQ4_XS K + Q5_K V projections in one parallel region. The two formats use
// different dot kernels, but share the same Q8_K activation quantization.
static void gemv_kv_iq4_xs_q5_k_avx2(const float* a, const uint8_t* w_k, const uint8_t* w_v,
                                     float* out_k, float* out_v, int M, int K, int Nk, int Nv) {
    constexpr int QK_K = 256;
    constexpr int IQ4_XS_BLOCK_SIZE = 136;
    constexpr int Q5_K_BLOCK_SIZE = 176;
    const int nb = (K + QK_K - 1) / QK_K;
    const size_t k_row_bytes = (size_t)nb * IQ4_XS_BLOCK_SIZE;
    const size_t v_row_bytes = (size_t)nb * Q5_K_BLOCK_SIZE;
    const int total = Nk + Nv;

    if (M == 1) {
        scratch_vec<block_q8_K> q8_buf(nb);
        quantize_row_q8_K(a, q8_buf.data(), K);
        parallel_for_chunks(total, 1, [&](int n0, int n1) {
            for (int n = n0; n < n1; ++n) {
                if (n < Nk) {
                    out_k[n] =
                        ops::dot_iq4_xs_q8_K_avx2(w_k + (size_t)n * k_row_bytes, q8_buf.data(), nb);
                } else {
                    out_v[n - Nk] =
                        dot_q5_K_q8_K_avx2(w_v + (size_t)(n - Nk) * v_row_bytes, q8_buf.data(), nb);
                }
            }
        });
    } else {
        scratch_vec<block_q8_K> q8_all((size_t)M * nb);
        for (int m = 0; m < M; ++m)
            quantize_row_q8_K(a + (size_t)m * K, q8_all.data() + (size_t)m * nb, K);
        parallel_for_chunks(total, 1, [&](int n0, int n1) {
            for (int n = n0; n < n1; ++n) {
                if (n < Nk) {
                    const uint8_t* row = w_k + (size_t)n * k_row_bytes;
                    for (int m = 0; m < M; ++m) {
                        out_k[(size_t)m * Nk + n] =
                            ops::dot_iq4_xs_q8_K_avx2(row, q8_all.data() + (size_t)m * nb, nb);
                    }
                } else {
                    const uint8_t* row = w_v + (size_t)(n - Nk) * v_row_bytes;
                    for (int m = 0; m < M; ++m) {
                        out_v[(size_t)m * Nv + (n - Nk)] =
                            dot_q5_K_q8_K_avx2(row, q8_all.data() + (size_t)m * nb, nb);
                    }
                }
            }
        });
    }
}

}  // namespace cpu
}  // namespace forge

namespace forge {
namespace ops {

static void gemv_iq4_nl_q8k_transB_avx2(const float* a, const uint8_t* w, float* out, int M, int K,
                                        int N) {
    constexpr int QK_K = 256;
    constexpr int IQ4_NL_BLOCK_SIZE = 18;
    constexpr int IQ4_NL_BLOCK_EL = 32;
    const int nb = (K + QK_K - 1) / QK_K;
    const int nsub_total = (K + IQ4_NL_BLOCK_EL - 1) / IQ4_NL_BLOCK_EL;
    const size_t row_bytes =
        (size_t)(K + IQ4_NL_BLOCK_EL - 1) / IQ4_NL_BLOCK_EL * IQ4_NL_BLOCK_SIZE;

    if (M == 1) {
        cpu::scratch_vec<cpu::block_q8_K> q8_buf(nb);
        cpu::quantize_row_q8_K(a, q8_buf.data(), K);

        cpu::parallel_for_chunks(N, 1, [&](int n0, int n1) {
            for (int n = n0; n < n1; ++n) {
                const uint8_t* row = w + (size_t)n * row_bytes;
                out[n] = dot_iq4_nl_q8_K_tail_avx2(row, q8_buf.data(), nb, nsub_total);
            }
        });
    } else {
        cpu::scratch_vec<cpu::block_q8_K> q8_all((size_t)M * nb);
        for (int m = 0; m < M; ++m)
            cpu::quantize_row_q8_K(a + m * K, q8_all.data() + (size_t)m * nb, K);

        cpu::parallel_for_chunks(N, 1, [&](int n0, int n1) {
            for (int n = n0; n < n1; ++n) {
                const uint8_t* row = w + (size_t)n * row_bytes;
                for (int m = 0; m < M; ++m)
                    out[m * N + n] = dot_iq4_nl_q8_K_tail_avx2(row, q8_all.data() + (size_t)m * nb,
                                                              nb, nsub_total);
            }
        });
    }
}

// ============================================================================
// DotQ8KFn dispatcher for batched MoE matmul
// ============================================================================

using DotQ8KFn = float (*)(const uint8_t*, const cpu::block_q8_K*, int);

static inline DotQ8KFn get_dot_q8k_fn(DataType dt) {
    switch (dt) {
    case DataType::IQ2_XS:
        return dot_iq2_xs_q8_K_avx2;
    case DataType::IQ3_S:
        return dot_iq3_s_q8_K_avx2;
    case DataType::IQ4_NL:
        return dot_iq4_nl_q8_K_avx2;
    case DataType::IQ4_XS:
        return dot_iq4_xs_q8_K_avx2;
    case DataType::IQ2_S:
        return dot_iq2_s_q8_K_avx2;
    case DataType::IQ2_XXS:
        return dot_iq2_xxs_q8_K_avx2;
    case DataType::IQ3_XXS:
        return dot_iq3_xxs_q8_K_avx2;
    case DataType::IQ1_M:
        return dot_iq1_m_q8_K_avx2;
    default:
        return nullptr;
    }
}

// ============================================================================
// Q4_K x Q8_K fused dot product (AVX2) — used by mixed-precision QKV fusion
// ============================================================================

static inline float dot_q4_K_q8_K_row_avx2(const uint8_t* q4_row, const cpu::block_q8_K* q8,
                                           int nb) {
    constexpr int QK_K = 256;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    __m256 acc = _mm256_setzero_ps();
    __m128 acc_m = _mm_setzero_ps();

    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    for (int i = 0; i < nb; ++i) {
        const cpu::block_q4_K* x = reinterpret_cast<const cpu::block_q4_K*>(q4_row) + i;
        const cpu::block_q8_K* y = q8 + i;

        _mm_prefetch((const char*)((const cpu::block_q4_K*)q4_row + i + 1), _MM_HINT_T0);
        _mm_prefetch((const char*)(q8 + i + 1), _MM_HINT_T0);

        const float d = y->d * cpu::fp16_to_float_scalar(x->d);
        const float dmin = -y->d * cpu::fp16_to_float_scalar(x->dmin);

        uint32_t utmp[4];
        memcpy(utmp, x->scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(
            _mm_set_epi32((int)utmp[3], (int)utmp[2], (int)utmp[1], (int)utmp[0]));

        const __m256i q8sums = _mm256_loadu_si256((const __m256i*)y->bsums);
        const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0),
                                           _mm256_extracti128_si256(q8sums, 1));
        const __m128i mins128 = _mm256_extracti128_si256(mins_and_scales, 1);
        const __m128i prod = _mm_madd_epi16(mins128, q8s);
        acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m);

        const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = _mm256_set_m128i(sc128, sc128);

        const uint8_t* q4 = x->qs;
        const int8_t* q8d = y->qs;
        __m256i sumi = _mm256_setzero_si256();

        for (int j = 0; j < QK_K / 64; ++j) {
            const __m256i scale_l =
                _mm256_shuffle_epi8(scales, cpu::get_scale_shuffle_k4(2 * j + 0));
            const __m256i scale_h =
                _mm256_shuffle_epi8(scales, cpu::get_scale_shuffle_k4(2 * j + 1));

            const __m256i q4bits = _mm256_loadu_si256((const __m256i*)q4);
            q4 += 32;
            const __m256i q4l = _mm256_and_si256(q4bits, m4);
            const __m256i q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);

            const __m256i q8l = _mm256_loadu_si256((const __m256i*)q8d);
            q8d += 32;
            __m256i p16l = _mm256_maddubs_epi16(q4l, q8l);
            p16l = _mm256_madd_epi16(scale_l, p16l);

            const __m256i q8h = _mm256_loadu_si256((const __m256i*)q8d);
            q8d += 32;
            __m256i p16h = _mm256_maddubs_epi16(q4h, q8h);
            p16h = _mm256_madd_epi16(scale_h, p16h);

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16l, p16h));
        }

        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }

    acc_m = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
    acc_m = _mm_add_ss(acc_m, _mm_movehdup_ps(acc_m));

    return cpu::hsum_avx2(acc) + _mm_cvtss_f32(acc_m);
}

static void gemv_q3_k_q4_k_fused_qkv_avx2(const float* a, const uint8_t* wq, const uint8_t* wk,
                                          const uint8_t* wv, float* out_q, float* out_k,
                                          float* out_v, int K, int N_q, int N_k, int N_v) {
    constexpr int QK_K = 256;
    constexpr int Q3_K_BLOCK_BYTES = 110;
    constexpr int Q4_K_BLOCK_BYTES = 144;
    const int nb = (K + QK_K - 1) / QK_K;

    cpu::scratch_vec<cpu::block_q8_K> q8_buf(nb);
    cpu::quantize_row_q8_K(a, q8_buf.data(), K);

    // Q and K use Q3_K Q8_K dot product
    auto dot_q3_rows = [&](const uint8_t* w, float* out, int N) {
        cpu::parallel_for_chunks(N, 1, [&](int n0, int n1) {
            for (int n = n0; n < n1; ++n) {
                const uint8_t* q3_row = w + (size_t)n * nb * Q3_K_BLOCK_BYTES;
                __m256 acc = _mm256_setzero_ps();
                for (int i = 0; i < nb; ++i) {
                    _mm_prefetch((const char*)(q3_row + (i + 1) * Q3_K_BLOCK_BYTES), _MM_HINT_T0);
                    _mm_prefetch((const char*)(q8_buf.data() + i + 1), _MM_HINT_T0);
                    acc = _mm256_add_ps(
                        acc,
                        cpu::q3_k_sb_dot_avx2(q3_row + (size_t)i * Q3_K_BLOCK_BYTES, &q8_buf[i]));
                }
                out[n] = cpu::hsum_avx2(acc);
            }
        });
    };

    dot_q3_rows(wq, out_q, N_q);
    dot_q3_rows(wk, out_k, N_k);

    // V uses Q4_K Q8_K dot product (inline, shares same q8_buf)
    cpu::parallel_for_chunks(N_v, 1, [&](int n0, int n1) {
        for (int n = n0; n < n1; ++n) {
            const uint8_t* q4_row = wv + (size_t)n * nb * Q4_K_BLOCK_BYTES;
            out_v[n] = dot_q4_K_q8_K_row_avx2(q4_row, q8_buf.data(), nb);
        }
    });
}

// ============================================================================
// Q5_K x Q8_K fused dot product (AVX2)
// ============================================================================

static inline float dot_q5_K_q8_K_row_avx2(const uint8_t* q5_row, const cpu::block_q8_K* q8,
                                           int nb) {
    constexpr int QK_K = 256;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    const __m128i mzero = _mm_setzero_si128();
    const __m256i mone = _mm256_set1_epi8(1);

    __m256 acc = _mm256_setzero_ps();
    float summs = 0.f;

    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    uint32_t utmp[4];

    for (int i = 0; i < nb; ++i) {
        const cpu::block_q5_K* x = reinterpret_cast<const cpu::block_q5_K*>(q5_row) + i;
        const cpu::block_q8_K* y = q8 + i;

        _mm_prefetch((const char*)((const cpu::block_q5_K*)q5_row + i + 1), _MM_HINT_T0);
        _mm_prefetch((const char*)(q8 + i + 1), _MM_HINT_T0);

        const uint8_t* q5 = x->ql;
        const int8_t* q8d = y->qs;

        const float d = y->d * cpu::fp16_to_float_scalar(x->d);
        const float dmin = -y->d * cpu::fp16_to_float_scalar(x->dmin);

        memcpy(utmp, x->scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(
            _mm_set_epi32((int)utmp[3], (int)utmp[2], (int)utmp[1], (int)utmp[0]));

        const __m256i q8sums = _mm256_loadu_si256((const __m256i*)y->bsums);
        const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0),
                                           _mm256_extracti128_si256(q8sums, 1));
        const __m128i mins128 = _mm256_extracti128_si256(mins_and_scales, 1);
        const __m128i prod = _mm_madd_epi16(mins128, q8s);
        const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
        summs += dmin * (float)_mm_extract_epi32(hsum, 0);

        const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = _mm256_set_m128i(sc128, sc128);

        const __m256i hbits = _mm256_loadu_si256((const __m256i*)x->qh);
        __m256i hmask = mone;

        __m256i sumi = _mm256_setzero_si256();
        int bit = 0;

        for (int j = 0; j < QK_K / 64; ++j) {
            const __m256i scale_0 =
                _mm256_shuffle_epi8(scales, cpu::get_scale_shuffle_k4(2 * j + 0));
            const __m256i scale_1 =
                _mm256_shuffle_epi8(scales, cpu::get_scale_shuffle_k4(2 * j + 1));

            const __m256i q5bits = _mm256_loadu_si256((const __m256i*)q5);
            q5 += 32;

            const __m256i q5l_0 = _mm256_and_si256(q5bits, m4);
            const __m256i q5h_0 =
                _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
            const __m256i q5_0 = _mm256_add_epi8(q5l_0, q5h_0);
            hmask = _mm256_slli_epi16(hmask, 1);

            const __m256i q5l_1 = _mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4);
            const __m256i q5h_1 =
                _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
            const __m256i q5_1 = _mm256_add_epi8(q5l_1, q5h_1);
            hmask = _mm256_slli_epi16(hmask, 1);

            const __m256i q8_0 = _mm256_loadu_si256((const __m256i*)q8d);
            q8d += 32;
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)q8d);
            q8d += 32;

            __m256i p16_0 = _mm256_maddubs_epi16(q5_0, q8_0);
            __m256i p16_1 = _mm256_maddubs_epi16(q5_1, q8_1);
            p16_0 = _mm256_madd_epi16(scale_0, p16_0);
            p16_1 = _mm256_madd_epi16(scale_1, p16_1);

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_1));
        }

        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }

    return cpu::hsum_avx2(acc) + summs;
}

static void gemv_q5_k_transB_avx2(const float* a, const uint8_t* w, float* out, int M, int K,
                                  int N) {
    constexpr int QK_K = 256;
    constexpr int Q5_K_BLOCK_BYTES = 176;
    constexpr int nrc = 2;
    const int nb = (K + QK_K - 1) / QK_K;

    if (M == 1) {
        cpu::scratch_vec<cpu::block_q8_K> q8_buf(nb);
        cpu::quantize_row_q8_K(a, q8_buf.data(), K);

        cpu::parallel_for_chunks(N, 1, [&](int n0, int n1) {
            for (int n = n0; n < n1; ++n) {
                _mm_prefetch((const char*)(w + (size_t)(n + 4) * nb * Q5_K_BLOCK_BYTES),
                             _MM_HINT_T1);
                const uint8_t* q5_row = w + (size_t)n * nb * Q5_K_BLOCK_BYTES;
                out[n] = dot_q5_K_q8_K_row_avx2(q5_row, q8_buf.data(), nb);
            }
        });
    } else {
        for (int m_start = 0; m_start < M; m_start += nrc) {
            int m_cur = (m_start + nrc <= M) ? nrc : (M - m_start);
            cpu::scratch_vec<cpu::block_q8_K> q8_tile(m_cur * nb);
            for (int m = 0; m < m_cur; ++m)
                cpu::quantize_row_q8_K(a + (m_start + m) * K, q8_tile.data() + m * nb, K);

            cpu::parallel_for_chunks(N, 1, [&](int n0, int n1) {
                for (int n = n0; n < n1; ++n) {
                    const uint8_t* q5_row = w + (size_t)n * nb * Q5_K_BLOCK_BYTES;
                    for (int m = 0; m < m_cur; ++m)
                        out[(m_start + m) * N + n] =
                            dot_q5_K_q8_K_row_avx2(q5_row, q8_tile.data() + m * nb, nb);
                }
            });
        }
    }
}

static void gemv_q5_k_fused_ffn_up_avx2(const float* a, const uint8_t* w_gate, const uint8_t* w_up,
                                        float* out, int K, int N) {
    constexpr int QK_K = 256;
    constexpr int Q5_K_BLOCK_BYTES = 176;
    const int nb = (K + QK_K - 1) / QK_K;

    cpu::scratch_vec<cpu::block_q8_K> q8_buf(nb);
    cpu::quantize_row_q8_K(a, q8_buf.data(), K);

    auto silu = [](float x) -> float { return x / (1.0f + std::exp(-x)); };

    cpu::parallel_for_chunks(N, 64, [&](int n0, int n1) {
        for (int n = n0; n < n1; ++n) {
            const uint8_t* gate_row = w_gate + (size_t)n * nb * Q5_K_BLOCK_BYTES;
            const uint8_t* up_row = w_up + (size_t)n * nb * Q5_K_BLOCK_BYTES;

            float gate_val = silu(dot_q5_K_q8_K_row_avx2(gate_row, q8_buf.data(), nb));
            float up_val = dot_q5_K_q8_K_row_avx2(up_row, q8_buf.data(), nb);
            out[n] = gate_val * up_val;
        }
    });
}

static void gemv_q2_k_fused_ffn_up_avx2(const float* a, const uint8_t* w_gate, const uint8_t* w_up,
                                        float* out, int K, int N) {
    constexpr int QK_K = 256;
    constexpr int Q2_K_BLOCK_BYTES = 84;
    const int nb = (K + QK_K - 1) / QK_K;

    cpu::scratch_vec<cpu::block_q8_K> q8_buf(nb);
    cpu::quantize_row_q8_K(a, q8_buf.data(), K);

    auto silu = [](float x) -> float { return x / (1.0f + std::exp(-x)); };

    cpu::parallel_for_chunks(N, 64, [&](int n0, int n1) {
        for (int n = n0; n < n1; ++n) {
            const uint8_t* gate_row = w_gate + (size_t)n * nb * Q2_K_BLOCK_BYTES;
            const uint8_t* up_row = w_up + (size_t)n * nb * Q2_K_BLOCK_BYTES;

            float gate_val = silu(cpu::dot_q2_K_q8_K_avx2(gate_row, q8_buf.data(), nb, nullptr));
            float up_val = cpu::dot_q2_K_q8_K_avx2(up_row, q8_buf.data(), nb, nullptr);
            out[n] = gate_val * up_val;
        }
    });
}

}  // namespace ops
}  // namespace forge

#endif  // USE_AVX2