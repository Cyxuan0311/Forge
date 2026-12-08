#pragma once
// x86 AVX2 RMS norm kernel (FORGE_ARCH_X86 + USE_AVX2).
// Processes one row: rms = 1/sqrt(mean(x^2) + eps), then out = x * rms * weight.

#ifdef USE_AVX2
#    include <immintrin.h>
#endif

namespace forge {
namespace cpu {

#ifdef USE_AVX2
// rms_norm_row_f32: Normalize one row of x with optional weight.
// x_row, w_row, o_row are all length cols floats.
// If w_row is nullptr, weight is treated as 1.0.
// Compute the RMS reciprocal for one row. Four independent accumulators avoid
// the serial FMADD dependency chain of the old single-accumulator loop.
static inline float rms_norm_row_scale_f32(const float* x_row, int cols, float eps) {
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps();
    __m256 s3 = _mm256_setzero_ps();
    int c = 0;
    for (; c + 32 <= cols; c += 32) {
        __m256 v0 = _mm256_loadu_ps(x_row + c);
        __m256 v1 = _mm256_loadu_ps(x_row + c + 8);
        __m256 v2 = _mm256_loadu_ps(x_row + c + 16);
        __m256 v3 = _mm256_loadu_ps(x_row + c + 24);
        s0 = _mm256_fmadd_ps(v0, v0, s0);
        s1 = _mm256_fmadd_ps(v1, v1, s1);
        s2 = _mm256_fmadd_ps(v2, v2, s2);
        s3 = _mm256_fmadd_ps(v3, v3, s3);
    }
    __m256 sum_sq_v = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    __m128 hi128 = _mm256_extractf128_ps(sum_sq_v, 1);
    __m128 lo128 = _mm256_castps256_ps128(sum_sq_v);
    __m128 sum128 = _mm_add_ps(lo128, hi128);
    sum128 = _mm_hadd_ps(sum128, sum128);
    sum128 = _mm_hadd_ps(sum128, sum128);
    float sum_sq = _mm_cvtss_f32(sum128);
    for (; c < cols; ++c) {
        float v = x_row[c];
        sum_sq += v * v;
    }
    return 1.0f / std::sqrt(sum_sq / cols + eps);
}

// Fused scale + optional weight + residual add. This is the second pass used
// by fused down/postnorm wrappers: one read of x/w/r and one write of o.
static inline void rms_norm_row_add_f32(const float* x_row, const float* w_row, const float* r_row,
                                        float* o_row, int cols, float rms) {
    __m256 rms_v = _mm256_set1_ps(rms);
    int c = 0;
    if (w_row) {
        for (; c + 8 <= cols; c += 8) {
            __m256 xv = _mm256_loadu_ps(x_row + c);
            __m256 wv = _mm256_loadu_ps(w_row + c);
            __m256 rv = _mm256_loadu_ps(r_row + c);
            __m256 ov = _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(xv, rms_v), wv), rv);
            _mm256_storeu_ps(o_row + c, ov);
        }
        for (; c < cols; ++c)
            o_row[c] = x_row[c] * rms * w_row[c] + r_row[c];
    } else {
        for (; c + 8 <= cols; c += 8) {
            __m256 xv = _mm256_loadu_ps(x_row + c);
            __m256 rv = _mm256_loadu_ps(r_row + c);
            __m256 ov = _mm256_add_ps(_mm256_mul_ps(xv, rms_v), rv);
            _mm256_storeu_ps(o_row + c, ov);
        }
        for (; c < cols; ++c)
            o_row[c] = x_row[c] * rms + r_row[c];
    }
}

static inline void rms_norm_row_f32(const float* x_row, const float* w_row, float* o_row, int cols,
                                    float eps) {
    float rms = rms_norm_row_scale_f32(x_row, cols, eps);
    __m256 rms_v = _mm256_set1_ps(rms);
    int c = 0;
    if (w_row) {
        for (; c + 8 <= cols; c += 8) {
            __m256 xv = _mm256_loadu_ps(x_row + c);
            __m256 wv = _mm256_loadu_ps(w_row + c);
            _mm256_storeu_ps(o_row + c, _mm256_mul_ps(_mm256_mul_ps(xv, rms_v), wv));
        }
        for (; c < cols; ++c)
            o_row[c] = x_row[c] * rms * w_row[c];
    } else {
        for (; c + 8 <= cols; c += 8) {
            __m256 xv = _mm256_loadu_ps(x_row + c);
            _mm256_storeu_ps(o_row + c, _mm256_mul_ps(xv, rms_v));
        }
        for (; c < cols; ++c)
            o_row[c] = x_row[c] * rms;
    }
}
#endif  // USE_AVX2

}  // namespace cpu
}  // namespace forge