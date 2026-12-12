#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "forge/logger.h"
#include "forge/operator_elementwise.h"
#include "forge/operator_matmul.h"
#include "forge/operator_norm.h"
#include "forge/perf_profiler.h"
#include "simd.h"

#ifdef USE_CUDA
#    include <cuda_runtime.h>

#    include "../cuda/matmul_cuda.h"
#endif

#if FORGE_USE_OPENBLAS
#    include <cblas.h>
#endif

#include "common/dequant.h"
#include "common/quant_helpers.h"
#include "common/quant_tables.h"

namespace forge {
namespace ops {

namespace {
// A/B switch: FORGE_NO_TQ1_FUSED=1 keeps the generic per-row dequant + dot
// path so the fused TQ1_0 GEMV can be measured against it on the same build.
bool tq1_0_fused_disabled() {
    static const bool disabled = (std::getenv("FORGE_NO_TQ1_FUSED") != nullptr);
    return disabled;
}

// 2-bit repack path switch. FORGE_NO_TQ1_REPACK=1 forces v1 (exact FP32
// numerics, no extra memory); the engine may also turn it off at load when the
// repack copy (~66 bytes per 256 weights) would not fit in available memory.
std::atomic<bool>& tq1_0_repack_state() {
    static std::atomic<bool> enabled{std::getenv("FORGE_NO_TQ1_REPACK") == nullptr};
    return enabled;
}

bool tq1_0_repack_disabled() {
    return !tq1_0_repack_state().load(std::memory_order_relaxed);
}
}  // namespace

bool tq1_0_repack_enabled() {
    return !tq1_0_repack_disabled();
}

void set_tq1_0_repack_enabled(bool enabled) {
    tq1_0_repack_state().store(enabled, std::memory_order_relaxed);
}

// Re-quantize Q8_0 weight to Q4_0 (dequantize → requantize, ~1-2s for 7B output weight)
TensorPtr requantize_q8_0_to_q4_0(const TensorPtr& q8_weight) {
    if (!q8_weight || q8_weight->dtype() != DataType::Q8_0)
        return nullptr;
    auto fp32 = dequantize_weight(q8_weight);
    return quantize_q4_0_weight(fp32);
}

TensorPtr dequantize_weight(const TensorPtr& weight) {
    if (!weight || !is_quantized_type(weight->dtype()))
        return weight;
    auto dequant_fn = get_dequant_row_fn(weight->dtype());
    if (!dequant_fn)
        return weight;

    int N = static_cast<int>(weight->shape()[0]);
    int K = static_cast<int>(weight->shape()[1]);
    auto fp32_weight = std::make_shared<Tensor>(DataType::FP32, weight->shape(), weight->device());
    const uint8_t* q_data = static_cast<const uint8_t*>(weight->data());
    float* out = static_cast<float*>(fp32_weight->data());

    cpu::parallel_for_chunks_dynamic(N, 64, [&](int n0, int n1) {
        std::vector<float> row_buf(K);
        for (int n = n0; n < n1; ++n) {
            dequant_fn(q_data, row_buf.data(), K, n);
            std::memcpy(out + n * K, row_buf.data(), K * sizeof(float));
        }
    });
    return fp32_weight;
}

// Scalar fp32 → fp16 conversion (truncation; matches pre-arch-split reference)
static inline uint16_t fp32_to_fp16_bits(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000U;
    int32_t exponent = static_cast<int32_t>((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mantissa = (x >> 13) & 0x3FFU;

    if (exponent <= 0) {
        // Zero or subnormal — round to zero for simplicity
        return static_cast<uint16_t>(sign);
    } else if (exponent >= 0x1F) {
        // Overflow to infinity
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exponent) << 10) | mantissa);
}

// Type-specific dequantize: Q4_0 weight tensor → FP32
TensorPtr dequantize_q4_0_weight(const TensorPtr& q_weight) {
    if (!q_weight || q_weight->dtype() != DataType::Q4_0)
        return nullptr;
    int N = static_cast<int>(q_weight->shape()[0]);
    int K = static_cast<int>(q_weight->shape()[1]);
    auto fp32 = std::make_shared<Tensor>(DataType::FP32, q_weight->shape(), q_weight->device());
    const uint8_t* q_data = static_cast<const uint8_t*>(q_weight->data());
    float* out = static_cast<float*>(fp32->data());
    cpu::parallel_for_chunks_dynamic(N, 64, [&](int n0, int n1) {
        std::vector<float> row_buf(K);
        for (int n = n0; n < n1; ++n) {
            dequantize_q4_0_row(q_data, row_buf.data(), K, n);
            std::memcpy(out + n * K, row_buf.data(), K * sizeof(float));
        }
    });
    return fp32;
}

// Type-specific dequantize: Q4_1 weight tensor → FP32
TensorPtr dequantize_q4_1_weight(const TensorPtr& q_weight) {
    if (!q_weight || q_weight->dtype() != DataType::Q4_1)
        return nullptr;
    int N = static_cast<int>(q_weight->shape()[0]);
    int K = static_cast<int>(q_weight->shape()[1]);
    auto fp32 = std::make_shared<Tensor>(DataType::FP32, q_weight->shape(), q_weight->device());
    const uint8_t* q_data = static_cast<const uint8_t*>(q_weight->data());
    float* out = static_cast<float*>(fp32->data());
    cpu::parallel_for_chunks_dynamic(N, 64, [&](int n0, int n1) {
        std::vector<float> row_buf(K);
        for (int n = n0; n < n1; ++n) {
            dequantize_q4_1_row(q_data, row_buf.data(), K, n);
            std::memcpy(out + n * K, row_buf.data(), K * sizeof(float));
        }
    });
    return fp32;
}

// Quantize FP32 weight to Q8_0 format (34 bytes per 32 elements)
TensorPtr quantize_q8_0_weight(const TensorPtr& fp32_weight) {
    if (!fp32_weight)
        return nullptr;

    const auto& shape = fp32_weight->shape();
    int N = static_cast<int>(shape[0]);
    int K = static_cast<int>(shape[1]);

    constexpr int BLOCK_EL = 32;
    constexpr int BLOCK_BYTES = 34;
    int blocks_per_row = (K + BLOCK_EL - 1) / BLOCK_EL;
    size_t row_bytes = static_cast<size_t>(blocks_per_row) * BLOCK_BYTES;

    auto q_weight = std::make_shared<Tensor>(DataType::Q8_0, shape, fp32_weight->device());
    const float* src = static_cast<const float*>(fp32_weight->data());
    uint8_t* dst = static_cast<uint8_t*>(q_weight->data());

    cpu::parallel_for_chunks(N, 1, [&](int n0, int n1) {
        for (int n = n0; n < n1; ++n) {
            const float* row = src + n * K;
            uint8_t* q_row = dst + static_cast<size_t>(n) * row_bytes;

            for (int bi = 0; bi < blocks_per_row; ++bi) {
                int base = bi * BLOCK_EL;
                int remaining = K - base;
                int nel = remaining < BLOCK_EL ? remaining : BLOCK_EL;

                // Find max absolute value in this block
                float amax = 0.0f;
                for (int j = 0; j < nel; ++j) {
                    float av = std::fabs(row[base + j]);
                    if (av > amax)
                        amax = av;
                }

                // Compute scale: amax / 127
                float scale = amax / 127.0f;
                float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;

                // Encode scale as fp16
                uint16_t scale_fp16 = fp32_to_fp16_bits(scale);
                memcpy(q_row + bi * BLOCK_BYTES, &scale_fp16, 2);

                // Quantize values to int8
                int8_t* qs = reinterpret_cast<int8_t*>(q_row + bi * BLOCK_BYTES + 2);
                for (int j = 0; j < nel; ++j) {
                    float v = row[base + j] * inv_scale;
                    int qv = static_cast<int>(std::roundf(v));
                    qs[j] = static_cast<int8_t>(std::max(-128, std::min(127, qv)));
                }
                // Zero-fill remaining bytes in partial block
                for (int j = nel; j < BLOCK_EL; ++j) {
                    qs[j] = 0;
                }
            }
        }
    });
    return q_weight;
}

// Quantize FP32 weight to Q4_0 format (18 bytes per 32 elements)
TensorPtr quantize_q4_0_weight(const TensorPtr& fp32_weight) {
    if (!fp32_weight || fp32_weight->dtype() != DataType::FP32)
        return nullptr;
    int N = static_cast<int>(fp32_weight->shape()[0]);
    int K = static_cast<int>(fp32_weight->shape()[1]);
    constexpr int QK = 32;
    constexpr int BLOCK_BYTES = 18;  // 2 bytes fp16 scale + 16 bytes nibbles
    int blocks_per_row = (K + QK - 1) / QK;
    int64_t row_bytes = blocks_per_row * BLOCK_BYTES;
    auto q4 = std::make_shared<Tensor>(DataType::Q4_0, fp32_weight->shape(), fp32_weight->device());
    const float* src = static_cast<const float*>(fp32_weight->data());
    uint8_t* dst = static_cast<uint8_t*>(q4->data());
    cpu::parallel_for_chunks_dynamic(N, 64, [&](int n0, int n1) {
        for (int n = n0; n < n1; ++n) {
            const float* row = src + n * K;
            uint8_t* row_dst = dst + n * row_bytes;
            for (int bi = 0; bi < blocks_per_row; ++bi) {
                int base = bi * QK;
                int n_el = (base + QK <= K) ? QK : (K - base);
                float amax = 0.0f;
                for (int j = 0; j < n_el; ++j) {
                    float v = std::abs(row[base + j]);
                    if (v > amax)
                        amax = v;
                }
                float d = amax / 7.0f;  // Q4_0 range is [-8, 7]: max representable = 7*d
                float id = d > 0.0f ? 1.0f / d : 0.0f;
                uint16_t d_bits = fp32_to_fp16_bits(d);
                std::memcpy(row_dst + bi * BLOCK_BYTES, &d_bits, 2);
                uint8_t* qs = row_dst + bi * BLOCK_BYTES + 2;
                for (int j = 0; j < 16; ++j) {
                    uint8_t lo = 0, hi = 0;
                    if (j < n_el) {
                        int q = (int)(row[base + j] * id + (row[base + j] >= 0 ? 0.5f : -0.5f)) + 8;
                        if (q < 0)
                            q = 0;
                        if (q > 15)
                            q = 15;
                        lo = (uint8_t)q;
                    }
                    if (j + 16 < n_el) {
                        int q = (int)(row[base + 16 + j] * id +
                                      (row[base + 16 + j] >= 0 ? 0.5f : -0.5f)) +
                                8;
                        if (q < 0)
                            q = 0;
                        if (q > 15)
                            q = 15;
                        hi = (uint8_t)q;
                    }
                    qs[j] = lo | (hi << 4);
                }
            }
        }
    });
    return q4;
}

static void apply_bias(TensorPtr& out, const TensorPtr& bias, int M, int N) {
    if (!bias)
        return;

    if (out->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
        cuda_apply_bias(out, bias, M, N);
#endif
        return;
    }

    const float* bias_data = static_cast<const float*>(bias->data());
    float* o_data = static_cast<float*>(out->data());

    if (bias->ndim() == 1) {
        int bias_size = static_cast<int>(bias->shape()[0]);
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < bias_size && n < N; ++n) {
                o_data[m * N + n] += bias_data[n];
            }
        }
    } else {
        int total = static_cast<int>(out->numel());
        for (int i = 0; i < total; ++i) {
            o_data[i] += bias_data[i];
        }
    }
}

void prewarm_tq1_0_repack(const TensorPtr& weight) {
#ifdef USE_AVX2
    if (!weight || weight->dtype() != DataType::TQ1_0 || weight->device() != DeviceType::CPU)
        return;
    const auto& shape = weight->shape();
    if (shape.size() == 2) {
        const int64_t N = shape[0], K = shape[1];
        if (K % 256 == 0)
            get_repacked_tq1_0_serial(weight->data(), K, N);
    } else if (shape.size() == 3) {
        const int64_t E = shape[0], N = shape[1], K = shape[2];
        if (K % 256 != 0 || E > INT32_MAX)
            return;
        const size_t expert_bytes = static_cast<size_t>(N) * (K / 256) * 54;
        const uint8_t* base = static_cast<const uint8_t*>(weight->data());
        // Experts are independent: parallelize here and keep each build serial
        // so the pool is not oversubscribed by nested regions.
        cpu::parallel_for_chunks_dynamic(static_cast<int>(E), 4, [&](int e0, int e1) {
            for (int e = e0; e < e1; ++e)
                get_repacked_tq1_0_serial(base + static_cast<size_t>(e) * expert_bytes, K, N);
        });
    }
#else
    (void)weight;
#endif
}

TensorPtr matmul(const TensorPtr& a, const TensorPtr& b, const TensorPtr& bias) {
    if (a->ndim() != 2 || b->ndim() != 2)
        throw std::runtime_error("matmul expects 2D tensors");

    TensorPtr b_fp32 = b;
    if (is_quantized_type(b->dtype())) {
        int N = static_cast<int>(b->shape()[0]);
        int K = static_cast<int>(b->shape()[1]);
        if (a->device() == DeviceType::CUDA) {
            // Phase 4: dequantize on device — no D2H/H2D staging.
#ifdef USE_CUDA
            b_fp32 = cuda_dequantize_matrix(b, N, K);
#else
            throw std::runtime_error("matmul: CUDA tensor without CUDA support");
#endif
        } else {
            auto dequant_fn = get_dequant_row_fn(b->dtype());
            if (!dequant_fn)
                throw std::runtime_error("Unsupported quantized type in matmul");
            if (b->device() != DeviceType::CPU)
                throw std::runtime_error(
                    "matmul: CPU path requires a host-resident quantized weight "
                    "(cross-device staging is disabled)");
            b_fp32 = std::make_shared<Tensor>(DataType::FP32, b->shape(), DeviceType::CPU);
            const uint8_t* q_data = static_cast<const uint8_t*>(b->data());
            float* out = static_cast<float*>(b_fp32->data());
            std::vector<float> row_buf(K);
            for (int n = 0; n < N; ++n) {
                dequant_fn(q_data, row_buf.data(), K, n);
                std::memcpy(out + n * K, row_buf.data(), K * sizeof(float));
            }
        }
    }

    int M = static_cast<int>(a->shape()[0]);
    int K = static_cast<int>(a->shape()[1]);
    int K2 = static_cast<int>(b_fp32->shape()[0]);
    int N = static_cast<int>(b_fp32->shape()[1]);
    if (K != K2)
        throw std::runtime_error("matmul dimension mismatch");

    auto out = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N}, a->device());

    if (a->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
        cuda_matmul(a, b_fp32, out, M, K, N);
#endif
    } else {
        const float* a_data = static_cast<const float*>(a->data());
        const float* b_data = static_cast<const float*>(b_fp32->data());
        float* o_data = static_cast<float*>(out->data());
#if FORGE_USE_OPENBLAS
        PERF_SCOPE("matmul/fp32_gemm_openblas");
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K, 1.0f, a_data, K, b_data, N,
                    0.0f, o_data, N);
#elif defined(USE_AVX2)
        PERF_SCOPE("matmul/fp32_gemm_avx2");
        cpu::gemm_fp32_avx2(a_data, b_data, o_data, M, K, N);
#elif defined(USE_NEON)
        PERF_SCOPE("matmul/fp32_gemm_scalar");
        std::memset(o_data, 0, M * N * sizeof(float));
        auto gemm_row = [&](int m) {
            const float* a_row = a_data + m * K;
            float* o_row = o_data + m * N;
            for (int k = 0; k < K; ++k) {
                float a_val = a_row[k];
                const float* b_row = b_data + k * N;
                for (int n = 0; n < N; ++n) {
                    o_row[n] += a_val * b_row[n];
                }
            }
        };
        if (M * N > 64) {
            cpu::parallel_for_chunks_dynamic(M, 1, [&](int m0, int m1) {
                for (int m = m0; m < m1; ++m)
                    gemm_row(m);
            });
        } else {
            for (int m = 0; m < M; ++m)
                gemm_row(m);
        }
#else
        PERF_SCOPE("matmul/fp32_gemm_scalar");
        std::memset(o_data, 0, M * N * sizeof(float));
        auto gemm_row = [&](int m) {
            const float* a_row = a_data + m * K;
            float* o_row = o_data + m * N;
            for (int k = 0; k < K; ++k) {
                float a_val = a_row[k];
                const float* b_row = b_data + k * N;
                for (int n = 0; n < N; ++n) {
                    o_row[n] += a_val * b_row[n];
                }
            }
        };
        if (M * N > 64) {
            cpu::parallel_for_chunks_dynamic(M, 1, [&](int m0, int m1) {
                for (int m = m0; m < m1; ++m)
                    gemm_row(m);
            });
        } else {
            for (int m = 0; m < M; ++m)
                gemm_row(m);
        }
#endif
    }

    apply_bias(out, bias, M, N);
    return out;
}

// ============================================================================
// Batched MoE matmul: shared input (gate/up) and batched pairs (down)
// Reduces OpenMP fork/join overhead and redundant Q8_K quantization.
// ============================================================================

TensorPtr matmul_transB_shared_input(const TensorPtr& input,
                                     const std::vector<TensorPtr>& weights) {
    if (weights.empty())
        return nullptr;

    int M = static_cast<int>(input->shape()[0]);
    int K = static_cast<int>(input->shape()[1]);
    int N = static_cast<int>(weights[0]->shape()[0]);
    int n_w = static_cast<int>(weights.size());
    DataType dt = weights[0]->dtype();

    auto out = std::make_shared<Tensor>(
        DataType::FP32, std::vector<int64_t>{(int64_t)n_w, (int64_t)N}, DeviceType::CPU);
    float* o_data = static_cast<float*>(out->data());

#ifdef USE_AVX2
    auto dot_fn = get_dot_q8k_fn(dt);
    // Batched fast path requires uniform dtype + shape across all weights.
    // Mixed-precision experts (per-expert dtypes differ) must fall back.
    for (int w = 1; w < n_w && dot_fn; ++w) {
        if (weights[w]->dtype() != dt || static_cast<int>(weights[w]->shape()[0]) != N ||
            static_cast<int>(weights[w]->shape()[1]) != K) {
            dot_fn = nullptr;
        }
    }

    if (M == 1 && dot_fn) {
        PERF_SCOPE("matmul_transB/shared_input_multi_gemv");

        constexpr int QK_K = 256;
        const int nb = (K + QK_K - 1) / QK_K;

        // Quantize input ONCE — reused across all weight matrices
        std::vector<cpu::block_q8_K> q8_buf(nb);
        cpu::quantize_row_q8_K(static_cast<const float*>(input->data()), q8_buf.data(), K);

        // Collect weight pointers
        std::vector<const uint8_t*> w_ptrs(n_w);
        for (int w = 0; w < n_w; ++w)
            w_ptrs[w] = static_cast<const uint8_t*>(weights[w]->data());

        // Row stride for this dtype
        int block_el = dtype_block_elements(dt);
        int block_bytes = dtype_block_size(dt);
        size_t row_stride = (size_t)((K + block_el - 1) / block_el) * block_bytes;

        // Single thread-pool region: all weight matrices' rows
        int total_N = n_w * N;
        cpu::parallel_for_chunks(total_N, 1, [&](int i0, int i1) {
            for (int idx = i0; idx < i1; ++idx) {
                int w = idx / N;
                int n = idx % N;
                const uint8_t* row = w_ptrs[w] + (size_t)n * row_stride;
                o_data[w * N + n] = dot_fn(row, q8_buf.data(), nb);
            }
        });
        return out;
    }
#elif defined(USE_NEON) || defined(USE_VSX)
    {
        auto dot_fn = cpu::get_dot_q8k_fn(dt);
        for (int w = 1; w < n_w && dot_fn; ++w) {
            if (weights[w]->dtype() != dt || static_cast<int>(weights[w]->shape()[0]) != N ||
                static_cast<int>(weights[w]->shape()[1]) != K) {
                dot_fn = nullptr;
            }
        }

        if (M == 1 && dot_fn) {
            PERF_SCOPE("matmul_transB/shared_input_multi_gemv_neon");

            constexpr int QK_K = 256;
            const int nb = (K + QK_K - 1) / QK_K;

            std::vector<cpu::block_q8_K> q8_buf(nb);
            cpu::quantize_row_q8_K(static_cast<const float*>(input->data()), q8_buf.data(), K);

            std::vector<const uint8_t*> w_ptrs(n_w);
            for (int w = 0; w < n_w; ++w)
                w_ptrs[w] = static_cast<const uint8_t*>(weights[w]->data());

            int block_el = dtype_block_elements(dt);
            int block_bytes = dtype_block_size(dt);
            size_t row_stride = (size_t)((K + block_el - 1) / block_el) * block_bytes;

            int total_N = n_w * N;
            cpu::parallel_for_chunks(total_N, 1, [&](int i0, int i1) {
                for (int idx = i0; idx < i1; ++idx) {
                    int w = idx / N;
                    int n = idx % N;
                    const uint8_t* row = w_ptrs[w] + (size_t)n * row_stride;
                    o_data[w * N + n] = dot_fn(row, q8_buf.data(), nb);
                }
            });
            return out;
        }
    }
#endif

    // Fallback: sequential matmul_transB per weight
    for (int w = 0; w < n_w; ++w) {
        auto sub = ops::matmul_transB(input, weights[w]);
        memcpy(o_data + (size_t)w * N, sub->data(), N * sizeof(float));
    }
    return out;
}

TensorPtr matmul_transB_batched_pairs(const TensorPtr& inputs,
                                      const std::vector<TensorPtr>& weights) {
    if (weights.empty())
        return nullptr;

    int n_pairs = static_cast<int>(weights.size());
    int K = static_cast<int>(inputs->shape()[1]);
    int N = static_cast<int>(weights[0]->shape()[0]);
    DataType dt = weights[0]->dtype();

    auto out = std::make_shared<Tensor>(
        DataType::FP32, std::vector<int64_t>{(int64_t)n_pairs, (int64_t)N}, DeviceType::CPU);
    float* o_data = static_cast<float*>(out->data());

#ifdef USE_AVX2
    auto dot_fn = get_dot_q8k_fn(dt);
    // Batched fast path requires uniform dtype + shape across all weights.
    // Mixed-precision experts (per-expert dtypes differ) must fall back.
    for (int p = 1; p < n_pairs && dot_fn; ++p) {
        if (weights[p]->dtype() != dt || static_cast<int>(weights[p]->shape()[0]) != N ||
            static_cast<int>(weights[p]->shape()[1]) != K) {
            dot_fn = nullptr;
        }
    }

    if (dot_fn) {
        PERF_SCOPE("matmul_transB/batched_pairs_multi_gemv");

        constexpr int QK_K = 256;
        const int nb = (K + QK_K - 1) / QK_K;

        // Quantize each input row to Q8_K (parallelized)
        std::vector<std::vector<cpu::block_q8_K>> q8_bufs(n_pairs,
                                                          std::vector<cpu::block_q8_K>(nb));
        const float* in_data = static_cast<const float*>(inputs->data());
        cpu::parallel_for_chunks(n_pairs, 1, [&](int p0, int p1) {
            for (int p = p0; p < p1; ++p)
                cpu::quantize_row_q8_K(in_data + (size_t)p * K, q8_bufs[p].data(), K);
        });

        // Collect weight pointers
        std::vector<const uint8_t*> w_ptrs(n_pairs);
        for (int p = 0; p < n_pairs; ++p)
            w_ptrs[p] = static_cast<const uint8_t*>(weights[p]->data());

        int block_el = dtype_block_elements(dt);
        int block_bytes = dtype_block_size(dt);
        size_t row_stride = (size_t)((K + block_el - 1) / block_el) * block_bytes;

        // Single thread-pool region: all pairs' rows
        int total_N = n_pairs * N;
        cpu::parallel_for_chunks(total_N, 1, [&](int i0, int i1) {
            for (int idx = i0; idx < i1; ++idx) {
                int p = idx / N;
                int n = idx % N;
                const uint8_t* row = w_ptrs[p] + (size_t)n * row_stride;
                o_data[p * N + n] = dot_fn(row, q8_bufs[p].data(), nb);
            }
        });
        return out;
    }
#elif defined(USE_NEON) || defined(USE_VSX)
    {
        auto dot_fn = cpu::get_dot_q8k_fn(dt);
        for (int p = 1; p < n_pairs && dot_fn; ++p) {
            if (weights[p]->dtype() != dt || static_cast<int>(weights[p]->shape()[0]) != N ||
                static_cast<int>(weights[p]->shape()[1]) != K) {
                dot_fn = nullptr;
            }
        }

        if (dot_fn) {
            PERF_SCOPE("matmul_transB/batched_pairs_multi_gemv_neon");

            constexpr int QK_K = 256;
            const int nb = (K + QK_K - 1) / QK_K;

            std::vector<std::vector<cpu::block_q8_K>> q8_bufs(n_pairs,
                                                              std::vector<cpu::block_q8_K>(nb));
            const float* in_data = static_cast<const float*>(inputs->data());
            cpu::parallel_for_chunks(n_pairs, 1, [&](int p0, int p1) {
                for (int p = p0; p < p1; ++p)
                    cpu::quantize_row_q8_K(in_data + (size_t)p * K, q8_bufs[p].data(), K);
            });

            std::vector<const uint8_t*> w_ptrs(n_pairs);
            for (int p = 0; p < n_pairs; ++p)
                w_ptrs[p] = static_cast<const uint8_t*>(weights[p]->data());

            int block_el = dtype_block_elements(dt);
            int block_bytes = dtype_block_size(dt);
            size_t row_stride = (size_t)((K + block_el - 1) / block_el) * block_bytes;

            int total_N = n_pairs * N;
            cpu::parallel_for_chunks(total_N, 1, [&](int i0, int i1) {
                for (int idx = i0; idx < i1; ++idx) {
                    int p = idx / N;
                    int n = idx % N;
                    const uint8_t* row = w_ptrs[p] + (size_t)n * row_stride;
                    o_data[p * N + n] = dot_fn(row, q8_bufs[p].data(), nb);
                }
            });
            return out;
        }
    }
#endif

    // Fallback: sequential
    for (int p = 0; p < n_pairs; ++p) {
        auto in_row =
            std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{1, K}, DeviceType::CPU);
        memcpy(in_row->data(), static_cast<const float*>(inputs->data()) + (size_t)p * K,
               K * sizeof(float));
        auto sub = ops::matmul_transB(in_row, weights[p]);
        memcpy(o_data + (size_t)p * N, sub->data(), N * sizeof(float));
    }
    return out;
}

TensorPtr matmul_transB(const TensorPtr& a, const TensorPtr& b, const TensorPtr& bias,
                        cudaStream_t stream) {
    if (a->ndim() != 2 || b->ndim() != 2) {
        auto ss = [](const TensorPtr& t) {
            std::string s = std::to_string(t->ndim()) + "D[";
            for (size_t i = 0; i < t->shape().size(); ++i)
                s += std::to_string(t->shape()[i]) + (i + 1 < t->shape().size() ? "," : "");
            return s + "]";
        };
        throw std::runtime_error("matmul_transB expects 2D tensors (a=" + ss(a) + " b=" + ss(b) +
                                 ") dev=" + (a->device() == DeviceType::CUDA ? "cuda" : "cpu"));
    }

    int M = static_cast<int>(a->shape()[0]);
    int K = static_cast<int>(a->shape()[1]);
    int N = static_cast<int>(b->shape()[0]);
    int K2 = static_cast<int>(b->shape()[1]);
    if (K != K2)
        throw std::runtime_error("matmul_transB dimension mismatch: K=" + std::to_string(K) +
                                 " K2=" + std::to_string(K2) + " b_shape=[" +
                                 std::to_string(b->shape()[0]) + "," +
                                 std::to_string(b->shape()[1]) + "]");

    // Phase 6-A-5: native FP16 matmul. A and B both FP16 -> native cuBLAS
    // FP16 x FP16 -> FP16 GEMM (FP32 accumulate); output dtype follows the inputs
    // so the chain stays FP16 end-to-end.
    // Phase 6-B-4: native BF16 matmul. A and B both BF16 -> native cuBLAS
    // BF16 x BF16 -> BF16 GEMM (FP32 accumulate); MUL_MAT_TRANSB is retired
    // from require_no_bf16. Mixed BF16 pairings fail loudly below.
    if (a->device() == DeviceType::CUDA && a->dtype() == DataType::FP16 &&
        b->dtype() == DataType::FP16) {
        if (bias) {
            throw std::runtime_error(
                "matmul_transB (CUDA FP16): bias is not supported in the "
                "native FP16 path yet (6-A-5 scope: FP16 weight + FP16 "
                "activation).");
        }
        auto out =
            std::make_shared<Tensor>(DataType::FP16, std::vector<int64_t>{M, N}, DeviceType::CUDA);
#ifdef USE_CUDA
        cuda_matmul_transB(a, b, out, M, K, N, stream);
#endif
        return out;
    }
    if (a->device() == DeviceType::CUDA &&
        (a->dtype() == DataType::BF16 || b->dtype() == DataType::BF16)) {
        // A natively-BF16 weight (the GGUF loader no longer expands it) meeting
        // the FP32 activation chain. Checked before the all-BF16 gate below, which
        // would reject the mixed pairing: narrow the activation, Tensor Core GEMM,
        // FP32 accumulate and FP32 out. This is the whole reason a BF16 model does
        // not land on launch_cublas_sgemm (FP32 SIMT, no Tensor Cores).
        if (b->dtype() == DataType::BF16 && a->dtype() == DataType::FP32) {
            if (bias) {
                throw std::runtime_error(
                    "matmul_transB (CUDA BF16 + FP32): bias is not "
                    "supported in the native BF16 path yet.");
            }
            auto out = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N},
                                                DeviceType::CUDA);
#ifdef USE_CUDA
            cuda_matmul_transB(a, b, out, M, K, N, stream);
#endif
            return out;
        }
        if (a->dtype() != DataType::BF16 || b->dtype() != DataType::BF16) {
            throw std::runtime_error(
                std::string("matmul_transB (CUDA BF16): BF16 matmul needs all-BF16 A/B, got '") +
                dtype_name(a->dtype()) + "' / '" + dtype_name(b->dtype()) +
                "' (mixed dtypes fail loudly).");
        }
        if (bias) {
            throw std::runtime_error(
                "matmul_transB (CUDA BF16): bias is not supported in the "
                "native BF16 path yet (6-B-4 scope: BF16 weight + BF16 "
                "activation).");
        }
        auto out =
            std::make_shared<Tensor>(DataType::BF16, std::vector<int64_t>{M, N}, DeviceType::CUDA);
#ifdef USE_CUDA
        cuda_matmul_transB(a, b, out, M, K, N, stream);
#endif
        return out;
    }

    auto out = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N}, a->device());

    if (a->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
        cuda_matmul_transB(a, b, out, M, K, N);
#endif
    } else {
        const float* a_data = static_cast<const float*>(a->data());
        float* o_data = static_cast<float*>(out->data());

        if (is_quantized_type(b->dtype())) {
            if (b->dtype() == DataType::PTQ1_0) {
                PERF_SCOPE("matmul_transB/ptq1_0_fused_gemv");
                const uint8_t* q_data = static_cast<const uint8_t*>(b->data());
                constexpr int block_el = 128, block_bytes = 28;
                int blocks_per_row = (K + block_el - 1) / block_el;
                size_t row_bytes = (size_t)blocks_per_row * block_bytes;
                std::vector<float> rx(K);
                for (int m = 0; m < M; ++m) {
                    const float* a_row = a_data + m * K;
                    ops::ptq1_0_prepare_activation(a_row, rx.data(), K);
                    cpu::parallel_for_chunks_dynamic(N, 64, [&](int n0, int n1) {
                        for (int n = n0; n < n1; ++n)
                            o_data[m * N + n] =
                                ops::ptq1_0_row_dot(q_data + n * row_bytes, rx.data(), K);
                    });
                }
                return out;
            }
#ifdef USE_AVX2
            if (b->dtype() == DataType::Q4_0) {
                if (M == 1) {
#    ifdef USE_AVX512_VNNI
                    if (forge::cpu::cached_has_avx512_vnni()) {
                        PERF_SCOPE("matmul_transB/q4_0_gemm_decode_vnni");
                        cpu::gemm_q4_0_decode_vnni(a_data, static_cast<const uint8_t*>(b->data()),
                                                   o_data, K, N);
                    } else
#    endif
                    {
                        // Prefer llama-style 8x8 LUT layout, then RM=4 repacked
                        const uint8_t* repacked_8x8 = get_repacked_q4_0_8x8(b->data(), K, N);
                        if (repacked_8x8) {
                            PERF_SCOPE("matmul_transB/q4_0_gemm_decode_8x8");
                            cpu::gemv_q4_0_8x8_q8_0_avx2(a_data, repacked_8x8, o_data, K, N);
                        } else {
                            // Try repacked weights for better cache locality
                            const uint8_t* repacked = get_repacked_q4_0(b->data(), K, N);
                            if (repacked) {
                                PERF_SCOPE("matmul_transB/q4_0_gemm_decode_repacked");
                                cpu::gemm_q4_0_decode_repacked_f16c_avx2(a_data, repacked, o_data,
                                                                         K, N);
                            } else {
                                PERF_SCOPE("matmul_transB/q4_0_gemm_decode");
                                cpu::gemm_q4_0_decode_f16c_avx2(
                                    a_data, static_cast<const uint8_t*>(b->data()), o_data, K, N);
                            }
                        }
                    }
                } else {
#    ifdef USE_AVX512_VNNI
                    if (forge::cpu::cached_has_avx512_vnni()) {
                        PERF_SCOPE("matmul_transB/q4_0_gemm_batch_vnni");
                        cpu::gemm_q4_0_batch_vnni(a_data, static_cast<const uint8_t*>(b->data()),
                                                  o_data, M, K, N);
                    } else
#    endif
                    {
                        // Prefer llama-style 8x8 LUT layout for large batches:
                        // each weight block is decoded once and reused across all
                        // M rows. Small batches stay on the 4x4 tile kernel, which
                        // keeps accumulators in registers (measured faster for M<64).
                        if (M >= 64) {
                            const uint8_t* repacked_8x8 = get_repacked_q4_0_8x8(b->data(), K, N);
                            if (repacked_8x8) {
                                PERF_SCOPE("matmul_transB/q4_0_gemm_batch_8x8");
                                cpu::gemm_q4_0_8x8_batch_avx2(a_data, repacked_8x8, o_data, M, K,
                                                              N);
                            } else {
                                PERF_SCOPE("matmul_transB/q4_0_gemm_batch");
                                cpu::gemm_q4_0_batch_avx2(a_data,
                                                          static_cast<const uint8_t*>(b->data()),
                                                          o_data, M, K, N);
                            }
                        } else {
                            PERF_SCOPE("matmul_transB/q4_0_gemm_batch");
                            cpu::gemm_q4_0_batch_avx2(
                                a_data, static_cast<const uint8_t*>(b->data()), o_data, M, K, N);
                        }
                    }
                }
            } else if (b->dtype() == DataType::Q8_0) {
                PERF_SCOPE("matmul_transB/q8_0_maddubs_gemv");
                cpu::gemv_q8_0_maddubs_transB_avx2(a_data, static_cast<const uint8_t*>(b->data()),
                                                   o_data, M, K, N);
            } else if (b->dtype() == DataType::Q4_1) {
                PERF_SCOPE("matmul_transB/q4_1_maddubs_gemv");
                cpu::gemv_q4_1_maddubs_transB_avx2(a_data, static_cast<const uint8_t*>(b->data()),
                                                   o_data, M, K, N);
            } else if (b->dtype() == DataType::Q5_0) {
                PERF_SCOPE("matmul_transB/q5_0_maddubs_gemv");
                cpu::gemv_q5_0_maddubs_transB_avx2(a_data, static_cast<const uint8_t*>(b->data()),
                                                   o_data, M, K, N);
            } else if (b->dtype() == DataType::Q5_1) {
                PERF_SCOPE("matmul_transB/q5_1_maddubs_gemv");
                cpu::gemv_q5_1_maddubs_transB_avx2(a_data, static_cast<const uint8_t*>(b->data()),
                                                   o_data, M, K, N);
            } else if (b->dtype() == DataType::Q4_K) {
                if (M == 1) {
                    // Decode: llama-style 8-row-interleaved repacked layout +
                    // Q8_K GEMV (same path Q6_K already takes). Much faster than
                    // the generic per-row GEMM for M==1.
                    const uint8_t* repacked = get_repacked_q4_K(b->data(), K, N);
                    if (repacked) {
                        PERF_SCOPE("matmul_transB/q4_k_gemm_8x8_repacked");
                        cpu::gemv_q4_K_8x8_q8_K_avx2(a_data, repacked, o_data, K, N);
                    } else {
                        PERF_SCOPE("matmul_transB/q4_k_gemm");
                        cpu::gemm_q4_K_avx2(a_data, static_cast<const uint8_t*>(b->data()), o_data,
                                            M, K, N);
                    }
                } else {
                    PERF_SCOPE("matmul_transB/q4_k_gemm");
                    cpu::gemm_q4_K_avx2(a_data, static_cast<const uint8_t*>(b->data()), o_data, M,
                                        K, N);
                }
            } else if (b->dtype() == DataType::Q6_K) {
                if (M == 1) {
                    // Try repacked weights for better cache locality.
                    const uint8_t* repacked = get_repacked_q6_K(b->data(), K, N);
                    if (repacked) {
                        PERF_SCOPE("matmul_transB/q6_k_gemm_8x8_repacked");
                        cpu::gemv_q6_K_8x8_q8_K_avx2(a_data, repacked, o_data, K, N);
                    } else {
                        PERF_SCOPE("matmul_transB/q6_k_gemm");
                        cpu::gemm_q6_K_avx2(a_data, static_cast<const uint8_t*>(b->data()), o_data,
                                            M, K, N);
                    }
                } else {
                    PERF_SCOPE("matmul_transB/q6_k_gemm");
                    cpu::gemm_q6_K_avx2(a_data, static_cast<const uint8_t*>(b->data()), o_data, M,
                                        K, N);
                }
            } else if (b->dtype() == DataType::Q2_K) {
                PERF_SCOPE("matmul_transB/q2_k_gemm");
                cpu::gemm_q2_K_avx2(a_data, static_cast<const uint8_t*>(b->data()), o_data, M, K,
                                    N);
            } else if (b->dtype() == DataType::Q3_K) {
                PERF_SCOPE("matmul_transB/q3_k_gemm");
                cpu::gemm_q3_K_avx2(a_data, static_cast<const uint8_t*>(b->data()), o_data, M, K,
                                    N);
            } else if (b->dtype() == DataType::Q5_K) {
                PERF_SCOPE("matmul_transB/q5_k_gemm");
                cpu::gemm_q5_K_avx2(a_data, static_cast<const uint8_t*>(b->data()), o_data, M, K,
                                    N);
            } else if (b->dtype() == DataType::IQ2_S) {
                PERF_SCOPE("matmul_transB/iq2_s_q8k_fused_gemv");
                gemv_iq2_s_q8k_transB_avx2(a_data, static_cast<const uint8_t*>(b->data()), o_data,
                                           M, K, N);
            } else if (b->dtype() == DataType::IQ2_XXS) {
                PERF_SCOPE("matmul_transB/iq2_xxs_q8k_fused_gemv");
                gemv_iq2_xxs_q8k_transB_avx2(a_data, static_cast<const uint8_t*>(b->data()), o_data,
                                             M, K, N);
            } else if (b->dtype() == DataType::IQ3_XXS) {
                PERF_SCOPE("matmul_transB/iq3_xxs_q8k_fused_gemv");
                gemv_iq3_xxs_q8k_transB_avx2(a_data, static_cast<const uint8_t*>(b->data()), o_data,
                                             M, K, N);
            } else if (b->dtype() == DataType::IQ1_M) {
                PERF_SCOPE("matmul_transB/iq1_m_q8k_fused_gemv");
                gemv_iq1_m_q8k_transB_avx2(a_data, static_cast<const uint8_t*>(b->data()), o_data,
                                           M, K, N);
            } else if (b->dtype() == DataType::IQ2_XS) {
                PERF_SCOPE("matmul_transB/iq2_xs_q8k_fused_gemv");
                gemv_iq2_xs_q8k_transB_avx2(a_data, static_cast<const uint8_t*>(b->data()), o_data,
                                            M, K, N);
            } else if (b->dtype() == DataType::IQ3_S) {
                PERF_SCOPE("matmul_transB/iq3_s_q8k_fused_gemv");
                gemv_iq3_s_q8k_transB_avx2(a_data, static_cast<const uint8_t*>(b->data()), o_data,
                                           M, K, N);
            } else if (b->dtype() == DataType::IQ4_NL) {
                PERF_SCOPE("matmul_transB/iq4_nl_q8k_fused_gemv");
                gemv_iq4_nl_q8k_transB_avx2(a_data, static_cast<const uint8_t*>(b->data()), o_data,
                                            M, K, N);
            } else if (b->dtype() == DataType::IQ4_XS) {
                PERF_SCOPE("matmul_transB/iq4_xs_q8k_fused_gemv");
                gemv_iq4_xs_q8k_transB_avx2(a_data, static_cast<const uint8_t*>(b->data()), o_data,
                                            M, K, N);
            } else if (b->dtype() == DataType::TQ1_0 && !tq1_0_fused_disabled()) {
                // Maple MoE + attention projections: decode trits in registers
                // instead of materializing an FP32 row per weight row.
                const uint8_t* q_data = static_cast<const uint8_t*>(b->data());
                const uint8_t* repacked =
                    tq1_0_repack_disabled() ? nullptr : get_repacked_tq1_0(q_data, K, N);
                if (repacked) {
                    PERF_SCOPE("matmul_transB/tq1_0_2bit_gemv");
                    cpu::gemv_tq1_0_2bit_transB_avx2(a_data, repacked, o_data, M, K, N);
                } else {
                    PERF_SCOPE("matmul_transB/tq1_0_fused_gemv");
                    cpu::gemv_tq1_0_transB_avx2(a_data, q_data, o_data, M, K, N);
                }
            } else
#elif defined(USE_NEON)
            if (b->dtype() == DataType::Q4_0) {
                if (M == 1) {
                    PERF_SCOPE("matmul_transB/q4_0_gemv_neon");
                    forge::cpu::gemv_q4_0_transB_neon(
                        a_data, static_cast<const uint8_t*>(b->data()), o_data, M, K, N);
                } else {
                    PERF_SCOPE("matmul_transB/dequant+gemv");
                    auto dequant_fn = get_dequant_row_fn(b->dtype());
                    if (!dequant_fn)
                        throw std::runtime_error("Unsupported quantized type in matmul_transB: " +
                                                 dtype_name(b->dtype()));
                    const uint8_t* q_data = static_cast<const uint8_t*>(b->data());
                    int block_el = dtype_block_elements(b->dtype());
                    int block_bytes = dtype_block_size(b->dtype());
                    int blocks_per_row = (K + block_el - 1) / block_el;
                    size_t row_bytes = (size_t)blocks_per_row * block_bytes;
                    size_t expected_total = (size_t)N * row_bytes;
                    if (expected_total > b->nbytes()) {
                        fprintf(stderr,
                                "[ERROR] matmul_transB: expected_total(%zu) > b->nbytes(%zu)! "
                                "Buffer overflow risk!\n",
                                expected_total, b->nbytes());
                        fflush(stderr);
                    }
                    cpu::parallel_for_chunks_dynamic(N, 64, [&](int n0, int n1) {
                        std::vector<float> row_buf(K);
                        for (int n = n0; n < n1; ++n) {
                            dequant_fn(q_data, row_buf.data(), K, n);
                            for (int m = 0; m < M; ++m) {
                                const float* a_row = a_data + m * K;
                                float sum = 0.0f;
                                for (int k = 0; k < K; ++k) {
                                    sum += a_row[k] * row_buf[k];
                                }
                                o_data[m * N + n] = sum;
                            }
                        }
                    });
                }
            } else if (b->dtype() == DataType::Q8_0) {
                PERF_SCOPE("matmul_transB/q8_0_gemv_neon");
                forge::cpu::gemv_q8_0_transB_neon(a_data, static_cast<const uint8_t*>(b->data()),
                                                  o_data, M, K, N);
            } else if (b->dtype() == DataType::Q4_1) {
                PERF_SCOPE("matmul_transB/q4_1_gemv_neon");
                forge::cpu::gemv_q4_1_transB_neon(a_data, static_cast<const uint8_t*>(b->data()),
                                                  o_data, M, K, N);
            } else if (b->dtype() == DataType::Q5_0) {
                PERF_SCOPE("matmul_transB/q5_0_gemv_neon");
                forge::cpu::gemv_q5_0_transB_neon(a_data, static_cast<const uint8_t*>(b->data()),
                                                  o_data, M, K, N);
            } else if (b->dtype() == DataType::Q5_1) {
                PERF_SCOPE("matmul_transB/q5_1_gemv_neon");
                forge::cpu::gemv_q5_1_transB_neon(a_data, static_cast<const uint8_t*>(b->data()),
                                                  o_data, M, K, N);
            } else if (b->dtype() == DataType::Q4_K) {
                PERF_SCOPE("matmul_transB/q4_k_gemm_neon");
                cpu::gemm_q4_K_neon(a_data, static_cast<const uint8_t*>(b->data()), o_data, M, K,
                                    N);
            } else if (b->dtype() == DataType::Q6_K) {
                PERF_SCOPE("matmul_transB/q6_k_gemm_neon");
                cpu::gemm_q6_K_neon(a_data, static_cast<const uint8_t*>(b->data()), o_data, M, K,
                                    N);
            } else if (b->dtype() == DataType::Q2_K) {
                PERF_SCOPE("matmul_transB/q2_k_gemm_neon");
                cpu::gemm_q2_K_neon(a_data, static_cast<const uint8_t*>(b->data()), o_data, M, K,
                                    N);
            } else if (b->dtype() == DataType::Q3_K) {
                PERF_SCOPE("matmul_transB/q3_k_gemm_neon");
                cpu::gemm_q3_K_neon(a_data, static_cast<const uint8_t*>(b->data()), o_data, M, K,
                                    N);
            } else if (b->dtype() == DataType::Q5_K) {
                PERF_SCOPE("matmul_transB/q5_k_gemm_neon");
                cpu::gemm_q5_K_neon(a_data, static_cast<const uint8_t*>(b->data()), o_data, M, K,
                                    N);
            } else if (b->dtype() == DataType::IQ2_S) {
                PERF_SCOPE("matmul_transB/iq2_s_q8k_fused_gemv_neon");
                forge::cpu::gemv_iq2_s_q8k_transB_neon(
                    a_data, static_cast<const uint8_t*>(b->data()), o_data, M, K, N);
            } else if (b->dtype() == DataType::IQ2_XS) {
                PERF_SCOPE("matmul_transB/iq2_xs_q8k_fused_gemv_neon");
                forge::cpu::gemv_iq2_xs_q8k_transB_neon(
                    a_data, static_cast<const uint8_t*>(b->data()), o_data, M, K, N);
            } else if (b->dtype() == DataType::IQ3_S) {
                PERF_SCOPE("matmul_transB/iq3_s_q8k_fused_gemv_neon");
                forge::cpu::gemv_iq3_s_q8k_transB_neon(
                    a_data, static_cast<const uint8_t*>(b->data()), o_data, M, K, N);
            } else if (b->dtype() == DataType::IQ4_NL) {
                PERF_SCOPE("matmul_transB/iq4_nl_q8k_fused_gemv_neon");
                forge::cpu::gemv_iq4_nl_q8k_transB_neon(
                    a_data, static_cast<const uint8_t*>(b->data()), o_data, M, K, N);
            } else
#elif defined(USE_VSX)
            if (b->dtype() == DataType::Q4_0) {
                PERF_SCOPE("matmul_transB/q4_0_gemv_vsx");
                cpu::gemv_q4_0_transB_vsx(a_data, static_cast<const uint8_t*>(b->data()), o_data, M,
                                          K, N);
            } else if (b->dtype() == DataType::Q8_0) {
                PERF_SCOPE("matmul_transB/q8_0_gemv_vsx");
                cpu::gemv_q8_0_transB_vsx(a_data, static_cast<const uint8_t*>(b->data()), o_data, M,
                                          K, N);
            } else if (b->dtype() == DataType::Q4_1) {
                PERF_SCOPE("matmul_transB/q4_1_gemv_vsx");
                cpu::gemv_q4_1_transB_vsx(a_data, static_cast<const uint8_t*>(b->data()), o_data, M,
                                          K, N);
            } else if (b->dtype() == DataType::Q5_0) {
                PERF_SCOPE("matmul_transB/q5_0_gemv_vsx");
                cpu::gemv_q5_0_transB_vsx(a_data, static_cast<const uint8_t*>(b->data()), o_data, M,
                                          K, N);
            } else if (b->dtype() == DataType::Q5_1) {
                PERF_SCOPE("matmul_transB/q5_1_gemv_vsx");
                cpu::gemv_q5_1_transB_vsx(a_data, static_cast<const uint8_t*>(b->data()), o_data, M,
                                          K, N);
            } else if (b->dtype() == DataType::IQ2_S) {
                PERF_SCOPE("matmul_transB/iq2_s_q8k_fused_gemv_vsx");
                cpu::gemv_iq2_s_q8k_transB_vsx(a_data, static_cast<const uint8_t*>(b->data()),
                                               o_data, M, K, N);
            } else if (b->dtype() == DataType::IQ2_XS) {
                PERF_SCOPE("matmul_transB/iq2_xs_q8k_fused_gemv_vsx");
                cpu::gemv_iq2_xs_q8k_transB_vsx(a_data, static_cast<const uint8_t*>(b->data()),
                                                o_data, M, K, N);
            } else if (b->dtype() == DataType::IQ3_S) {
                PERF_SCOPE("matmul_transB/iq3_s_q8k_fused_gemv_vsx");
                cpu::gemv_iq3_s_q8k_transB_vsx(a_data, static_cast<const uint8_t*>(b->data()),
                                               o_data, M, K, N);
            } else if (b->dtype() == DataType::IQ4_NL) {
                PERF_SCOPE("matmul_transB/iq4_nl_q8k_fused_gemv_vsx");
                cpu::gemv_iq4_nl_q8k_transB_vsx(a_data, static_cast<const uint8_t*>(b->data()),
                                                o_data, M, K, N);
            } else if (b->dtype() == DataType::Q4_K) {
                PERF_SCOPE("matmul_transB/q4_k_gemm_vsx");
                cpu::gemm_q4_K_vsx(a_data, static_cast<const uint8_t*>(b->data()), o_data, M, K, N);
            } else if (b->dtype() == DataType::Q6_K) {
                PERF_SCOPE("matmul_transB/q6_k_gemm_vsx");
                cpu::gemm_q6_K_vsx(a_data, static_cast<const uint8_t*>(b->data()), o_data, M, K, N);
            } else if (b->dtype() == DataType::Q2_K) {
                PERF_SCOPE("matmul_transB/q2_k_gemm_vsx");
                cpu::gemm_q2_K_vsx(a_data, static_cast<const uint8_t*>(b->data()), o_data, M, K, N);
            } else if (b->dtype() == DataType::Q3_K) {
                PERF_SCOPE("matmul_transB/q3_k_gemm_vsx");
                cpu::gemm_q3_K_vsx(a_data, static_cast<const uint8_t*>(b->data()), o_data, M, K, N);
            } else if (b->dtype() == DataType::Q5_K) {
                PERF_SCOPE("matmul_transB/q5_k_gemm_vsx");
                cpu::gemm_q5_K_vsx(a_data, static_cast<const uint8_t*>(b->data()), o_data, M, K, N);
            } else
#endif
            {
                PERF_SCOPE("matmul_transB/dequant+gemv");
                auto dequant_fn = get_dequant_row_fn(b->dtype());
                if (!dequant_fn)
                    throw std::runtime_error("Unsupported quantized type in matmul_transB: " +
                                             dtype_name(b->dtype()));
                const uint8_t* q_data = static_cast<const uint8_t*>(b->data());
                int block_el = dtype_block_elements(b->dtype());
                int block_bytes = dtype_block_size(b->dtype());
                int blocks_per_row = (K + block_el - 1) / block_el;
                size_t row_bytes = (size_t)blocks_per_row * block_bytes;
                size_t expected_total = (size_t)N * row_bytes;
                if (expected_total > b->nbytes()) {
                    fprintf(stderr,
                            "[ERROR] matmul_transB: expected_total(%zu) > b->nbytes(%zu)! Buffer "
                            "overflow risk!\n",
                            expected_total, b->nbytes());
                    fflush(stderr);
                }
#ifdef USE_AVX2
                // For Q4_K/Q6_K: dequantize scalar + AVX2 dot product
                cpu::parallel_for_chunks_dynamic(N, 64, [&](int n0, int n1) {
                    std::vector<float> row_buf(K);
                    for (int n = n0; n < n1; ++n) {
                        dequant_fn(q_data, row_buf.data(), K, n);
                        for (int m = 0; m < M; ++m) {
                            o_data[m * N + n] =
                                cpu::dot_product_avx2(a_data + m * K, row_buf.data(), K);
                        }
                    }
                });
#elif defined(USE_NEON)
#    if FORGE_USE_OPENBLAS
                PERF_SCOPE("matmul_transB/dequant+gemm_openblas");
                {
                    std::vector<float> b_fp32(N * K);
                    for (int n = 0; n < N; ++n) {
                        dequant_fn(q_data, &b_fp32[n * K], K, n);
                    }
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, N, K, 1.0f, a_data, K,
                                b_fp32.data(), K, 0.0f, o_data, N);
                }
#    else
                cpu::parallel_for_chunks_dynamic(N, 64, [&](int n0, int n1) {
                    std::vector<float> row_buf(K);
                    for (int n = n0; n < n1; ++n) {
                        dequant_fn(q_data, row_buf.data(), K, n);
                        for (int m = 0; m < M; ++m) {
                            const float* a_row = a_data + m * K;
                            float sum = 0.0f;
                            for (int k = 0; k < K; ++k) {
                                sum += a_row[k] * row_buf[k];
                            }
                            o_data[m * N + n] = sum;
                        }
                    }
                });
#    endif
#else
#    if FORGE_USE_OPENBLAS
                PERF_SCOPE("matmul_transB/dequant+gemm_openblas");
                {
                    std::vector<float> b_fp32(N * K);
                    for (int n = 0; n < N; ++n) {
                        dequant_fn(q_data, &b_fp32[n * K], K, n);
                    }
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, N, K, 1.0f, a_data, K,
                                b_fp32.data(), K, 0.0f, o_data, N);
                }
#    else
                cpu::parallel_for_chunks_dynamic(N, 64, [&](int n0, int n1) {
                    std::vector<float> row_buf(K);
                    for (int n = n0; n < n1; ++n) {
                        dequant_fn(q_data, row_buf.data(), K, n);
                        for (int m = 0; m < M; ++m) {
                            const float* a_row = a_data + m * K;
                            float sum = 0.0f;
                            for (int k = 0; k < K; ++k) {
                                sum += a_row[k] * row_buf[k];
                            }
                            o_data[m * N + n] = sum;
                        }
                    }
                });
#    endif
#endif
            }
        } else if (b->dtype() == DataType::FP16 || b->dtype() == DataType::BF16) {
            // Native 2-byte weights: widen in registers instead of carrying an
            // FP32 copy of the whole tensor in RAM. The old behaviour (expand at
            // load) doubled per-token memory traffic -- 5.4 GB of F16 weights read
            // as 10.8 GB per token -- and on a 15 GB host that expansion was
            // close to fatal. See gemv_f16like_transB_avx2_impl for the maths;
            // forge-f16-gemv-test pins it against a scalar reference.
            //
            // The activation stays FP32 and accumulation stays FP32, so this is
            // the same arithmetic the FP32 path performed, over the same weight
            // values -- only the resident width changed.
#if FORGE_USE_OPENBLAS
            // No BLAS path for 2-byte weights; the AVX2 kernel is the whole point
            // and OpenBLAS would only reintroduce an FP32 temporary.
            PERF_SCOPE("matmul_transB/f16_gemv_avx2");
            if (b->dtype() == DataType::FP16)
                cpu::gemv_fp16_transB_avx2(a_data, static_cast<const uint16_t*>(b->data()), o_data,
                                           M, K, N);
            else
                cpu::gemv_bf16_transB_avx2(a_data, static_cast<const uint16_t*>(b->data()), o_data,
                                           M, K, N);
#elif defined(USE_AVX2)
            PERF_SCOPE("matmul_transB/f16_gemv_avx2");
            if (b->dtype() == DataType::FP16)
                cpu::gemv_fp16_transB_avx2(a_data, static_cast<const uint16_t*>(b->data()), o_data,
                                           M, K, N);
            else
                cpu::gemv_bf16_transB_avx2(a_data, static_cast<const uint16_t*>(b->data()), o_data,
                                           M, K, N);
#else
            // Scalar reference, same widening, so the path still works without AVX2.
            PERF_SCOPE("matmul_transB/f16_gemv_scalar");
            cpu::parallel_for(M, [&](int m) {
                const float* a_row = a_data + static_cast<size_t>(m) * K;
                float* o_row = o_data + static_cast<size_t>(m) * N;
                for (int n = 0; n < N; ++n) {
                    const uint16_t* b_row =
                        static_cast<const uint16_t*>(b->data()) + static_cast<size_t>(n) * K;
                    double acc = 0;
                    for (int k = 0; k < K; ++k) {
                        // Same widening the vector path uses, so the two agree.
                        const float wv = (b->dtype() == DataType::FP16)
                                             ? cpu::wgt_f16_scalar(b_row[k])
                                             : cpu::wgt_bf16_scalar(b_row[k]);
                        acc += static_cast<double>(a_row[k]) * wv;
                    }
                    o_row[n] = static_cast<float>(acc);
                }
            });
#endif
        } else {
#if FORGE_USE_OPENBLAS
            PERF_SCOPE("matmul_transB/fp32_gemm_openblas");
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, N, K, 1.0f, a_data, K,
                        static_cast<const float*>(b->data()), K, 0.0f, o_data, N);
#elif defined(USE_AVX2)
            PERF_SCOPE("matmul_transB/fp32_gemv_avx2");
            cpu::gemv_fp32_transB_avx2(a_data, static_cast<const float*>(b->data()), o_data, M, K,
                                       N);
#elif defined(USE_NEON)
            PERF_SCOPE("matmul_transB/fp32_gemv_neon");
            forge::cpu::gemv_fp32_transB_neon(a_data, static_cast<const float*>(b->data()), o_data,
                                              M, K, N);
#elif defined(USE_VSX)
            PERF_SCOPE("matmul_transB/fp32_gemv_vsx");
            cpu::gemv_fp32_transB_vsx(a_data, static_cast<const float*>(b->data()), o_data, M, K,
                                      N);
#else
            PERF_SCOPE("matmul_transB/fp32_gemv_scalar");
            const float* b_data = static_cast<const float*>(b->data());
            auto gemv_row = [&](int m) {
                const float* a_row = a_data + m * K;
                float* o_row = o_data + m * N;
                for (int n = 0; n < N; ++n) {
                    const float* b_row = b_data + n * K;
                    float sum = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        sum += a_row[k] * b_row[k];
                    }
                    o_row[n] = sum;
                }
            };
            if (M * N > 64) {
                cpu::parallel_for_chunks_dynamic(M, 1, [&](int m0, int m1) {
                    for (int m = m0; m < m1; ++m)
                        gemv_row(m);
                });
            } else {
                for (int m = 0; m < M; ++m)
                    gemv_row(m);
            }
#endif
        }
    }

    apply_bias(out, bias, M, N);
    return out;
}

TensorPtr matmul_transB_dual(const TensorPtr& a, const TensorPtr& b1, const TensorPtr& b2) {
    if (a->ndim() != 2 || b1->ndim() != 2 || b2->ndim() != 2)
        throw std::runtime_error("matmul_transB_dual expects 2D tensors");

    int M = static_cast<int>(a->shape()[0]);
    int K = static_cast<int>(a->shape()[1]);
    int N1 = static_cast<int>(b1->shape()[0]);
    int N2 = static_cast<int>(b2->shape()[0]);
    int N = N1 + N2;

    auto out = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N}, a->device());

    if (a->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
        cuda_matmul_transB_dual(a, b1, b2, out, M, K, N1, N2);
#endif
    } else {
        const float* a_data = static_cast<const float*>(a->data());
        float* o_data = static_cast<float*>(out->data());

        auto compute_part = [&](const TensorPtr& b, int offset, int n_cols) {
            if (is_quantized_type(b->dtype())) {
                auto dequant_fn = get_dequant_row_fn(b->dtype());
                const uint8_t* q_data = static_cast<const uint8_t*>(b->data());
                std::vector<float> row_buf(K);
                for (int n = 0; n < n_cols; ++n) {
                    dequant_fn(q_data, row_buf.data(), K, n);
                    for (int m = 0; m < M; ++m) {
                        float sum = 0.0f;
                        for (int k = 0; k < K; ++k) {
                            sum += a_data[m * K + k] * row_buf[k];
                        }
                        o_data[m * N + offset + n] = sum;
                    }
                }
            } else {
                const float* b_data = static_cast<const float*>(b->data());
                for (int n = 0; n < n_cols; ++n) {
                    for (int m = 0; m < M; ++m) {
                        float sum = 0.0f;
                        for (int k = 0; k < K; ++k) {
                            sum += a_data[m * K + k] * b_data[n * K + k];
                        }
                        o_data[m * N + offset + n] = sum;
                    }
                }
            }
        };

        compute_part(b1, 0, N1);
        compute_part(b2, N1, N2);
    }

    return out;
}

TensorPtr ffn_up_fused(const TensorPtr& input, const TensorPtr& w1, const TensorPtr& w3,
                       int intermediate_dim) {
    int M = static_cast<int>(input->shape()[0]);
    int K = static_cast<int>(input->shape()[1]);

    auto out = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, intermediate_dim},
                                        input->device());

    if (input->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
        out = cuda_ffn_up_fused(input, w1, w3, out, M, K, intermediate_dim);
#endif
    } else {
#ifdef USE_AVX2
        if (M == 1 && w1 && w3 && w1->dtype() == DataType::IQ4_XS &&
            w3->dtype() == DataType::IQ4_XS && !std::getenv("FORGE_NO_IQ4XS_FUSED_FFN_UP")) {
            auto fused = ops::matmul_transB_fused_ffn_up_iq4_xs(input, w1, w3);
            if (fused)
                return fused;
        }
#endif
        auto gate = ops::matmul_transB(input, w1);
        auto up = ops::matmul_transB(input, w3);
        out = ops::silu_multiply(gate, up);
    }

    return out;
}

TensorPtr matmul_transB_fused_qkv_q8_0(const TensorPtr& input, const TensorPtr& wq,
                                       const TensorPtr& wk, const TensorPtr& wv) {
    if (input->ndim() != 2 || wq->ndim() != 2 || wk->ndim() != 2 || wv->ndim() != 2)
        throw std::runtime_error("matmul_transB_fused_qkv_q8_0 expects 2D tensors");
    if (wq->dtype() != DataType::Q8_0 || wk->dtype() != DataType::Q8_0 ||
        wv->dtype() != DataType::Q8_0)
        throw std::runtime_error("matmul_transB_fused_qkv_q8_0 requires Q8_0 weights");
    if (input->device() != DeviceType::CPU)
        throw std::runtime_error("matmul_transB_fused_qkv_q8_0 is CPU-only");

    int M = (int)input->shape()[0];
    int K = (int)input->shape()[1];
    int Nq = (int)wq->shape()[0], Nk = (int)wk->shape()[0], Nv = (int)wv->shape()[0];
    auto out = std::make_shared<Tensor>(
        DataType::FP32, std::vector<int64_t>{(int64_t)M, Nq + Nk + Nv}, DeviceType::CPU);
#ifdef USE_AVX2
    float* od = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m) {
        PERF_SCOPE("matmul_transB/fused_qkv_q8_0");
        cpu::gemv_q8_0_fused_qkv_avx2(
            static_cast<const float*>(input->data()) + (size_t)m * K,
            static_cast<const uint8_t*>(wq->data()), static_cast<const uint8_t*>(wk->data()),
            static_cast<const uint8_t*>(wv->data()), od + (size_t)m * (Nq + Nk + Nv),
            od + (size_t)m * (Nq + Nk + Nv) + Nq, od + (size_t)m * (Nq + Nk + Nv) + Nq + Nk, Nq, Nk,
            Nv, K);
    }
#else
    throw std::runtime_error("matmul_transB_fused_qkv_q8_0 requires AVX2");
#endif
    return out;
}

TensorPtr matmul_transB_fused_q_gate_iq2_xxs(const TensorPtr& input, const TensorPtr& w_q,
                                             const TensorPtr& w_gate) {
    if (input->ndim() != 2 || w_q->ndim() != 2 || w_gate->ndim() != 2)
        throw std::runtime_error("matmul_transB_fused_q_gate_iq2_xxs expects 2D tensors");
    if (w_q->dtype() != DataType::IQ2_XXS || w_gate->dtype() != DataType::IQ2_XXS)
        throw std::runtime_error("matmul_transB_fused_q_gate_iq2_xxs requires IQ2_XXS weights");
    if (input->device() != DeviceType::CPU)
        throw std::runtime_error("matmul_transB_fused_q_gate_iq2_xxs is CPU-only");

    const int M = static_cast<int>(input->shape()[0]);
    const int K = static_cast<int>(input->shape()[1]);
    const int Nq = static_cast<int>(w_q->shape()[0]);
    const int Ng = static_cast<int>(w_gate->shape()[0]);
    if (w_q->shape()[1] != K || w_gate->shape()[1] != K)
        throw std::runtime_error("matmul_transB_fused_q_gate_iq2_xxs: K mismatch");

    auto out = std::make_shared<Tensor>(
        DataType::FP32, std::vector<int64_t>{M, static_cast<int64_t>(Nq + Ng)}, DeviceType::CPU);
#ifdef USE_AVX2
    PERF_SCOPE("matmul_transB/fused_q_gate_iq2_xxs");
    cpu::gemv_iq2_xxs_fused_q_gate_avx2(static_cast<const float*>(input->data()),
                                        static_cast<const uint8_t*>(w_q->data()),
                                        static_cast<const uint8_t*>(w_gate->data()),
                                        static_cast<float*>(out->data()), M, K, Nq, Ng);
#else
    auto q = ops::matmul_transB(input, w_q);
    auto g = ops::matmul_transB(input, w_gate);
    float* od = static_cast<float*>(out->data());
    std::memcpy(od, q->data(), static_cast<size_t>(M) * Nq * sizeof(float));
    std::memcpy(od + static_cast<size_t>(M) * Nq, g->data(),
                static_cast<size_t>(M) * Ng * sizeof(float));
#endif
    return out;
}

TensorPtr matmul_transB_fused_kv_iq4_xs_q5_k(const TensorPtr& input, const TensorPtr& w_k,
                                             const TensorPtr& w_v) {
    if (input->ndim() != 2 || w_k->ndim() != 2 || w_v->ndim() != 2)
        throw std::runtime_error("matmul_transB_fused_kv_iq4_xs_q5_k expects 2D tensors");
    if (w_k->dtype() != DataType::IQ4_XS || w_v->dtype() != DataType::Q5_K)
        throw std::runtime_error(
            "matmul_transB_fused_kv_iq4_xs_q5_k requires IQ4_XS K and Q5_K V weights");
    if (input->device() != DeviceType::CPU)
        throw std::runtime_error("matmul_transB_fused_kv_iq4_xs_q5_k is CPU-only");

    const int M = static_cast<int>(input->shape()[0]);
    const int K = static_cast<int>(input->shape()[1]);
    const int Nk = static_cast<int>(w_k->shape()[0]);
    const int Nv = static_cast<int>(w_v->shape()[0]);
    if (w_k->shape()[1] != K || w_v->shape()[1] != K)
        throw std::runtime_error("matmul_transB_fused_kv_iq4_xs_q5_k: K mismatch");

    auto out = std::make_shared<Tensor>(
        DataType::FP32, std::vector<int64_t>{M, static_cast<int64_t>(Nk + Nv)}, DeviceType::CPU);
#ifdef USE_AVX2
    PERF_SCOPE("matmul_transB/fused_kv_iq4_xs_q5_k");
    float* od = static_cast<float*>(out->data());
    cpu::gemv_kv_iq4_xs_q5_k_avx2(static_cast<const float*>(input->data()),
                                  static_cast<const uint8_t*>(w_k->data()),
                                  static_cast<const uint8_t*>(w_v->data()), od,
                                  od + static_cast<size_t>(M) * Nk, M, K, Nk, Nv);
#else
    auto k = ops::matmul_transB(input, w_k);
    auto v = ops::matmul_transB(input, w_v);
    float* od = static_cast<float*>(out->data());
    std::memcpy(od, k->data(), static_cast<size_t>(M) * Nk * sizeof(float));
    std::memcpy(od + static_cast<size_t>(M) * Nk, v->data(),
                static_cast<size_t>(M) * Nv * sizeof(float));
#endif
    return out;
}

TensorPtr matmul_transB_fused_qkv_q4_0(const TensorPtr& input, const TensorPtr& wq,
                                       const TensorPtr& wk, const TensorPtr& wv) {
    // All three weights must be Q4_0, same K dimension
    if (input->ndim() != 2 || wq->ndim() != 2 || wk->ndim() != 2 || wv->ndim() != 2)
        throw std::runtime_error("matmul_transB_fused_qkv_q4_0 expects 2D tensors");
    if (wq->dtype() != DataType::Q4_0 || wk->dtype() != DataType::Q4_0 ||
        wv->dtype() != DataType::Q4_0)
        throw std::runtime_error("matmul_transB_fused_qkv_q4_0 requires Q4_0 weights");
    if (input->device() != DeviceType::CPU)
        throw std::runtime_error("matmul_transB_fused_qkv_q4_0 is CPU-only");

    int M = static_cast<int>(input->shape()[0]);
    int K = static_cast<int>(input->shape()[1]);
    int N_q = static_cast<int>(wq->shape()[0]);
    int N_k = static_cast<int>(wk->shape()[0]);
    int N_v = static_cast<int>(wv->shape()[0]);

    auto q_out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N_q}, DeviceType::CPU);
    auto k_out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N_k}, DeviceType::CPU);
    auto v_out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N_v}, DeviceType::CPU);

#ifdef USE_AVX2
    PERF_SCOPE("matmul_transB/fused_qkv_q4_0");
    const float* a_data = static_cast<const float*>(input->data());
    const uint8_t* repacked_q = get_repacked_q4_0(wq->data(), K, N_q);
    const uint8_t* repacked_k = get_repacked_q4_0(wk->data(), K, N_k);
    const uint8_t* repacked_v = get_repacked_q4_0(wv->data(), K, N_v);

    // Decode prefers the llama-style 8x8 LUT layout (M==1 only).
    const uint8_t* q8 = (M == 1) ? get_repacked_q4_0_8x8(wq->data(), K, N_q) : nullptr;
    const uint8_t* k8 = (M == 1) ? get_repacked_q4_0_8x8(wk->data(), K, N_k) : nullptr;
    const uint8_t* v8 = (M == 1) ? get_repacked_q4_0_8x8(wv->data(), K, N_v) : nullptr;

    if (q8 && k8 && v8) {
        for (int m = 0; m < M; ++m) {
            cpu::gemv_q4_0_fused_qkv_8x8_avx2(
                a_data + m * K, q8, k8, v8, static_cast<float*>(q_out->data()) + m * N_q,
                static_cast<float*>(k_out->data()) + m * N_k,
                static_cast<float*>(v_out->data()) + m * N_v, K, N_q, N_k, N_v);
        }
    } else if (repacked_q && repacked_k && repacked_v) {
        for (int m = 0; m < M; ++m) {
            cpu::gemv_q4_0_fused_qkv_repacked_avx2(
                a_data + m * K, repacked_q, repacked_k, repacked_v,
                static_cast<float*>(q_out->data()) + m * N_q,
                static_cast<float*>(k_out->data()) + m * N_k,
                static_cast<float*>(v_out->data()) + m * N_v, K, N_q, N_k, N_v);
        }
    } else {
        for (int m = 0; m < M; ++m) {
            cpu::gemv_q4_0_fused_qkv_avx2(
                a_data + m * K, static_cast<const uint8_t*>(wq->data()),
                static_cast<const uint8_t*>(wk->data()), static_cast<const uint8_t*>(wv->data()),
                static_cast<float*>(q_out->data()) + m * N_q,
                static_cast<float*>(k_out->data()) + m * N_k,
                static_cast<float*>(v_out->data()) + m * N_v, K, N_q, N_k, N_v);
        }
    }
#elif defined(USE_NEON)
    PERF_SCOPE("matmul_transB/fused_qkv_q4_0");
    const float* a_data = static_cast<const float*>(input->data());
    for (int m = 0; m < M; ++m) {
        cpu::gemv_q4_0_transB_neon(a_data + m * K, static_cast<const uint8_t*>(wq->data()),
                                   static_cast<float*>(q_out->data()) + m * N_q, 1, K, N_q);
        cpu::gemv_q4_0_transB_neon(a_data + m * K, static_cast<const uint8_t*>(wk->data()),
                                   static_cast<float*>(k_out->data()) + m * N_k, 1, K, N_k);
        cpu::gemv_q4_0_transB_neon(a_data + m * K, static_cast<const uint8_t*>(wv->data()),
                                   static_cast<float*>(v_out->data()) + m * N_v, 1, K, N_v);
    }
#elif defined(USE_VSX)
    PERF_SCOPE("matmul_transB/fused_qkv_q4_0_vsx");
    const float* a_data = static_cast<const float*>(input->data());
    for (int m = 0; m < M; ++m) {
        cpu::gemv_q4_0_transB_vsx(a_data + m * K, static_cast<const uint8_t*>(wq->data()),
                                  static_cast<float*>(q_out->data()) + m * N_q, 1, K, N_q);
        cpu::gemv_q4_0_transB_vsx(a_data + m * K, static_cast<const uint8_t*>(wk->data()),
                                  static_cast<float*>(k_out->data()) + m * N_k, 1, K, N_k);
        cpu::gemv_q4_0_transB_vsx(a_data + m * K, static_cast<const uint8_t*>(wv->data()),
                                  static_cast<float*>(v_out->data()) + m * N_v, 1, K, N_v);
    }
#else
    // Fallback: separate matmul_transB calls
    q_out = ops::matmul_transB(input, wq);
    k_out = ops::matmul_transB(input, wk);
    v_out = ops::matmul_transB(input, wv);
#endif

    // Return Q, K, V as separate tensors packaged in a concatenated format
    // The caller (llama_engine) will extract them
    // For simplicity, we use a vector-like structure:
    // Return Q in a custom way - actually let's return them separately.
    // Since TensorPtr can only return one tensor, we pack Q, K, V consecutively.
    int total_N = N_q + N_k + N_v;
    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, total_N}, DeviceType::CPU);
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m) {
        std::memcpy(o_data + m * total_N, static_cast<float*>(q_out->data()) + m * N_q,
                    N_q * sizeof(float));
        std::memcpy(o_data + m * total_N + N_q, static_cast<float*>(k_out->data()) + m * N_k,
                    N_k * sizeof(float));
        std::memcpy(o_data + m * total_N + N_q + N_k, static_cast<float*>(v_out->data()) + m * N_v,
                    N_v * sizeof(float));
    }

    // Store individual outputs as metadata for easy extraction
    // We'll use a convention: the returned tensor has shape [M, N_q + N_k + N_v]
    // The caller splits it using slice operations.
    return out;
}

TensorPtr matmul_transB_fused_ffn_down_residual_q4_0(const TensorPtr& input,
                                                     const TensorPtr& weight,
                                                     const TensorPtr& residual) {
    if (input->ndim() != 2 || weight->ndim() != 2 || residual->ndim() != 2)
        throw std::runtime_error("matmul_transB_fused_ffn_down_residual_q4_0 expects 2D tensors");
    if (weight->dtype() != DataType::Q4_0)
        throw std::runtime_error(
            "matmul_transB_fused_ffn_down_residual_q4_0 requires Q4_0 weights");
    if (input->device() != DeviceType::CPU)
        throw std::runtime_error("matmul_transB_fused_ffn_down_residual_q4_0 is CPU-only");

    int M = static_cast<int>(input->shape()[0]);
    int K = static_cast<int>(input->shape()[1]);
    int N = static_cast<int>(weight->shape()[0]);

    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N}, DeviceType::CPU);

#ifdef USE_AVX2
    PERF_SCOPE("matmul_transB/ffn_down_residual_q4_0");
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());

    // Decode prefers the llama-style 8x8 LUT layout (M==1 only).
    const uint8_t* w8 = (M == 1) ? get_repacked_q4_0_8x8(weight->data(), K, N) : nullptr;
    if (w8) {
        for (int m = 0; m < M; ++m) {
            cpu::gemv_q4_0_8x8_residual_avx2(a_data + m * K, w8, r_data + m * N, o_data + m * N, K,
                                             N);
        }
    } else {
        for (int m = 0; m < M; ++m) {
            cpu::gemv_q4_0_ffn_down_residual_avx2(a_data + m * K,
                                                  static_cast<const uint8_t*>(weight->data()),
                                                  r_data + m * N, o_data + m * N, K, N);
        }
    }
#elif defined(USE_NEON)
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m) {
        cpu::gemv_q4_0_transB_neon(a_data + m * K, static_cast<const uint8_t*>(weight->data()),
                                   o_data + m * N, 1, K, N);
        for (int n = 0; n < N; ++n)
            o_data[m * N + n] += r_data[m * N + n];
    }
#elif defined(USE_VSX)
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m) {
        cpu::gemv_q4_0_transB_vsx(a_data + m * K, static_cast<const uint8_t*>(weight->data()),
                                  o_data + m * N, 1, K, N);
        for (int n = 0; n < N; ++n)
            o_data[m * N + n] += r_data[m * N + n];
    }
#else
    // Fallback: separate matmul + add
    out = ops::matmul_transB(input, weight);
    out = ops::add(residual, out);
#endif

    return out;
}

TensorPtr matmul_transB_fused_ffn_down_residual_q4_1(const TensorPtr& input,
                                                     const TensorPtr& weight,
                                                     const TensorPtr& residual) {
    if (input->ndim() != 2 || weight->ndim() != 2 || residual->ndim() != 2)
        throw std::runtime_error("matmul_transB_fused_ffn_down_residual_q4_1 expects 2D tensors");
    if (weight->dtype() != DataType::Q4_1)
        throw std::runtime_error(
            "matmul_transB_fused_ffn_down_residual_q4_1 requires Q4_1 weights");
    if (input->device() != DeviceType::CPU)
        throw std::runtime_error("matmul_transB_fused_ffn_down_residual_q4_1 is CPU-only");

    int M = static_cast<int>(input->shape()[0]);
    int K = static_cast<int>(input->shape()[1]);
    int N = static_cast<int>(weight->shape()[0]);

    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N}, DeviceType::CPU);

#ifdef USE_AVX2
    PERF_SCOPE("matmul_transB/ffn_down_residual_q4_1");
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());

    for (int m = 0; m < M; ++m) {
        cpu::gemv_q4_1_ffn_down_residual_avx2(a_data + m * K,
                                              static_cast<const uint8_t*>(weight->data()),
                                              r_data + m * N, o_data + m * N, K, N);
    }
#elif defined(USE_NEON)
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m) {
        cpu::gemv_q4_1_transB_neon(a_data + m * K, static_cast<const uint8_t*>(weight->data()),
                                   o_data + m * N, 1, K, N);
        for (int n = 0; n < N; ++n)
            o_data[m * N + n] += r_data[m * N + n];
    }
#elif defined(USE_VSX)
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m) {
        cpu::gemv_q4_1_transB_vsx(a_data + m * K, static_cast<const uint8_t*>(weight->data()),
                                  o_data + m * N, 1, K, N);
        for (int n = 0; n < N; ++n)
            o_data[m * N + n] += r_data[m * N + n];
    }
#else
    out = ops::matmul_transB(input, weight);
    out = ops::add(residual, out);
#endif

    return out;
}

// Fused attention output projection + residual for Q4_0 decode.
// Computes: out = attn_out @ wo + hidden_residual  (single pass)
TensorPtr matmul_transB_fused_attn_proj_residual_q4_0(const TensorPtr& input,
                                                      const TensorPtr& weight,
                                                      const TensorPtr& residual) {
    if (input->ndim() != 2 || weight->ndim() != 2 || residual->ndim() != 2)
        throw std::runtime_error("matmul_transB_fused_attn_proj_residual_q4_0 expects 2D tensors");
    if (weight->dtype() != DataType::Q4_0)
        throw std::runtime_error(
            "matmul_transB_fused_attn_proj_residual_q4_0 requires Q4_0 weights");
    if (input->device() != DeviceType::CPU)
        throw std::runtime_error("matmul_transB_fused_attn_proj_residual_q4_0 is CPU-only");

    int M = static_cast<int>(input->shape()[0]);
    int K = static_cast<int>(input->shape()[1]);
    int N = static_cast<int>(weight->shape()[0]);

    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N}, DeviceType::CPU);

#ifdef USE_AVX2
    PERF_SCOPE("matmul_transB/attn_proj_residual_q4_0");
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());

    // Decode prefers the llama-style 8x8 LUT layout (M==1 only).
    const uint8_t* w8 = (M == 1) ? get_repacked_q4_0_8x8(weight->data(), K, N) : nullptr;
    if (w8) {
        for (int m = 0; m < M; ++m) {
            cpu::gemv_q4_0_8x8_residual_avx2(a_data + m * K, w8, r_data + m * N, o_data + m * N, K,
                                             N);
        }
    } else {
        for (int m = 0; m < M; ++m) {
            cpu::gemv_q4_0_attn_proj_residual_avx2(a_data + m * K,
                                                   static_cast<const uint8_t*>(weight->data()),
                                                   r_data + m * N, o_data + m * N, K, N);
        }
    }
#elif defined(USE_NEON)
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m) {
        cpu::gemv_q4_0_transB_neon(a_data + m * K, static_cast<const uint8_t*>(weight->data()),
                                   o_data + m * N, 1, K, N);
        for (int n = 0; n < N; ++n)
            o_data[m * N + n] += r_data[m * N + n];
    }
#elif defined(USE_VSX)
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m) {
        cpu::gemv_q4_0_transB_vsx(a_data + m * K, static_cast<const uint8_t*>(weight->data()),
                                  o_data + m * N, 1, K, N);
        for (int n = 0; n < N; ++n)
            o_data[m * N + n] += r_data[m * N + n];
    }
#else
    out = ops::matmul_transB(input, weight);
    out = ops::add(residual, out);
#endif

    return out;
}

TensorPtr matmul_transB_fused_attn_proj_residual_q4_k(const TensorPtr& input,
                                                      const TensorPtr& weight,
                                                      const TensorPtr& residual) {
    if (input->ndim() != 2 || weight->ndim() != 2 || residual->ndim() != 2)
        throw std::runtime_error("matmul_transB_fused_attn_proj_residual_q4_k expects 2D tensors");
    if (weight->dtype() != DataType::Q4_K)
        throw std::runtime_error(
            "matmul_transB_fused_attn_proj_residual_q4_k requires Q4_K weights");
    if (input->device() != DeviceType::CPU)
        throw std::runtime_error("matmul_transB_fused_attn_proj_residual_q4_k is CPU-only");

    int M = static_cast<int>(input->shape()[0]);
    int K = static_cast<int>(input->shape()[1]);
    int N = static_cast<int>(weight->shape()[0]);

    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N}, DeviceType::CPU);

#ifdef USE_AVX2
    PERF_SCOPE("matmul_transB/attn_proj_residual_q4_k");
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());

    for (int m = 0; m < M; ++m) {
        cpu::gemv_q4_k_attn_proj_residual_avx2(a_data + m * K,
                                               static_cast<const uint8_t*>(weight->data()),
                                               r_data + m * N, o_data + m * N, K, N);
    }
#elif defined(USE_NEON)
    PERF_SCOPE("matmul_transB/attn_proj_residual_q4_k");
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m)
        cpu::gemv_q4_K_ffn_down_residual_neon(a_data + m * K,
                                              static_cast<const uint8_t*>(weight->data()),
                                              r_data + m * N, o_data + m * N, K, N);
#elif defined(USE_VSX)
    PERF_SCOPE("matmul_transB/attn_proj_residual_q4_k_vsx");
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m)
        cpu::gemv_q4_K_attn_proj_residual_vsx(a_data + m * K,
                                              static_cast<const uint8_t*>(weight->data()),
                                              r_data + m * N, o_data + m * N, K, N);
#else
    out = ops::matmul_transB(input, weight);
    out = ops::add(residual, out);
#endif

    return out;
}

TensorPtr matmul_transB_fused_attn_proj_residual_q5_k(const TensorPtr& input,
                                                      const TensorPtr& weight,
                                                      const TensorPtr& residual) {
    if (input->ndim() != 2 || weight->ndim() != 2 || residual->ndim() != 2)
        throw std::runtime_error("matmul_transB_fused_attn_proj_residual_q5_k expects 2D tensors");
    if (weight->dtype() != DataType::Q5_K)
        throw std::runtime_error(
            "matmul_transB_fused_attn_proj_residual_q5_k requires Q5_K weights");
    if (input->device() != DeviceType::CPU)
        throw std::runtime_error("matmul_transB_fused_attn_proj_residual_q5_k is CPU-only");
    int M = static_cast<int>(input->shape()[0]);
    int K = static_cast<int>(input->shape()[1]);
    int N = static_cast<int>(weight->shape()[0]);
    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N}, DeviceType::CPU);

#ifdef USE_AVX2
    PERF_SCOPE("matmul_transB/attn_proj_residual_q5_k");
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());

    for (int m = 0; m < M; ++m) {
        cpu::gemv_q5_k_attn_proj_residual_avx2(a_data + m * K,
                                               static_cast<const uint8_t*>(weight->data()),
                                               r_data + m * N, o_data + m * N, K, N);
    }
#elif defined(USE_NEON)
    PERF_SCOPE("matmul_transB/attn_proj_residual_q5_k");
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m)
        cpu::gemv_q5_K_attn_proj_residual_neon(a_data + m * K,
                                               static_cast<const uint8_t*>(weight->data()),
                                               r_data + m * N, o_data + m * N, K, N);
#elif defined(USE_VSX)
    PERF_SCOPE("matmul_transB/attn_proj_residual_q5_k_vsx");
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m)
        cpu::gemv_q5_K_attn_proj_residual_vsx(a_data + m * K,
                                              static_cast<const uint8_t*>(weight->data()),
                                              r_data + m * N, o_data + m * N, K, N);
#else
    out = ops::matmul_transB(input, weight);
    out = ops::add(residual, out);
#endif

    return out;
}

TensorPtr matmul_transB_fused_attn_proj_residual_q6_k(const TensorPtr& input,
                                                      const TensorPtr& weight,
                                                      const TensorPtr& residual) {
    if (input->ndim() != 2 || weight->ndim() != 2 || residual->ndim() != 2)
        throw std::runtime_error("matmul_transB_fused_attn_proj_residual_q6_k expects 2D tensors");
    if (weight->dtype() != DataType::Q6_K)
        throw std::runtime_error(
            "matmul_transB_fused_attn_proj_residual_q6_k requires Q6_K weights");
    if (input->device() != DeviceType::CPU)
        throw std::runtime_error("matmul_transB_fused_attn_proj_residual_q6_k is CPU-only");

    int M = static_cast<int>(input->shape()[0]);
    int K = static_cast<int>(input->shape()[1]);
    int N = static_cast<int>(weight->shape()[0]);

    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N}, DeviceType::CPU);

#ifdef USE_AVX2
    PERF_SCOPE("matmul_transB/attn_proj_residual_q6_k");
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());

    for (int m = 0; m < M; ++m) {
        cpu::gemv_q6_k_attn_proj_residual_avx2(a_data + m * K,
                                               static_cast<const uint8_t*>(weight->data()),
                                               r_data + m * N, o_data + m * N, K, N);
    }
#elif defined(USE_NEON)
    PERF_SCOPE("matmul_transB/attn_proj_residual_q6_k");
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m)
        cpu::gemv_q6_K_attn_proj_residual_neon(a_data + m * K,
                                               static_cast<const uint8_t*>(weight->data()),
                                               r_data + m * N, o_data + m * N, K, N);
#elif defined(USE_VSX)
    PERF_SCOPE("matmul_transB/attn_proj_residual_q6_k_vsx");
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m)
        cpu::gemv_q6_K_attn_proj_residual_vsx(a_data + m * K,
                                              static_cast<const uint8_t*>(weight->data()),
                                              r_data + m * N, o_data + m * N, K, N);
#else
    out = ops::matmul_transB(input, weight);
    out = ops::add(residual, out);
#endif

    return out;
}

TensorPtr matmul_transB_fused_attn_proj_residual_q2_k(const TensorPtr& input,
                                                      const TensorPtr& weight,
                                                      const TensorPtr& residual) {
    if (input->ndim() != 2 || weight->ndim() != 2 || residual->ndim() != 2)
        throw std::runtime_error("matmul_transB_fused_attn_proj_residual_q2_k expects 2D tensors");
    if (weight->dtype() != DataType::Q2_K)
        throw std::runtime_error(
            "matmul_transB_fused_attn_proj_residual_q2_k requires Q2_K weights");
    if (input->device() != DeviceType::CPU)
        throw std::runtime_error("matmul_transB_fused_attn_proj_residual_q2_k is CPU-only");

    int M = static_cast<int>(input->shape()[0]);
    int K = static_cast<int>(input->shape()[1]);
    int N = static_cast<int>(weight->shape()[0]);

    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N}, DeviceType::CPU);

#ifdef USE_AVX2
    PERF_SCOPE("matmul_transB/attn_proj_residual_q2_k");
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());

    for (int m = 0; m < M; ++m) {
        cpu::gemv_q2_k_attn_proj_residual_avx2(a_data + m * K,
                                               static_cast<const uint8_t*>(weight->data()),
                                               r_data + m * N, o_data + m * N, K, N);
    }
#elif defined(USE_NEON)
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m)
        cpu::gemv_q2_K_attn_proj_residual_neon(a_data + m * K,
                                               static_cast<const uint8_t*>(weight->data()),
                                               r_data + m * N, o_data + m * N, K, N);
#elif defined(USE_VSX)
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m)
        cpu::gemv_q2_K_attn_proj_residual_vsx(a_data + m * K,
                                              static_cast<const uint8_t*>(weight->data()),
                                              r_data + m * N, o_data + m * N, K, N);
#else
    out = ops::matmul_transB(input, weight);
    out = ops::add(residual, out);
#endif

    return out;
}

TensorPtr matmul_transB_fused_attn_proj_residual_q3_k(const TensorPtr& input,
                                                      const TensorPtr& weight,
                                                      const TensorPtr& residual) {
    if (input->ndim() != 2 || weight->ndim() != 2 || residual->ndim() != 2)
        throw std::runtime_error("matmul_transB_fused_attn_proj_residual_q3_k expects 2D tensors");
    if (weight->dtype() != DataType::Q3_K)
        throw std::runtime_error(
            "matmul_transB_fused_attn_proj_residual_q3_k requires Q3_K weights");
    if (input->device() != DeviceType::CPU)
        throw std::runtime_error("matmul_transB_fused_attn_proj_residual_q3_k is CPU-only");

    int M = static_cast<int>(input->shape()[0]);
    int K = static_cast<int>(input->shape()[1]);
    int N = static_cast<int>(weight->shape()[0]);

    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N}, DeviceType::CPU);

#ifdef USE_AVX2
    PERF_SCOPE("matmul_transB/attn_proj_residual_q3_k");
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());

    for (int m = 0; m < M; ++m) {
        cpu::gemv_q3_k_attn_proj_residual_avx2(a_data + m * K,
                                               static_cast<const uint8_t*>(weight->data()),
                                               r_data + m * N, o_data + m * N, K, N);
    }
#elif defined(USE_NEON)
    PERF_SCOPE("matmul_transB/attn_proj_residual_q3_k");
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m)
        cpu::gemv_q3_K_attn_proj_residual_neon(a_data + m * K,
                                               static_cast<const uint8_t*>(weight->data()),
                                               r_data + m * N, o_data + m * N, K, N);
#elif defined(USE_VSX)
    PERF_SCOPE("matmul_transB/attn_proj_residual_q3_k_vsx");
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m)
        cpu::gemv_q3_K_attn_proj_residual_vsx(a_data + m * K,
                                              static_cast<const uint8_t*>(weight->data()),
                                              r_data + m * N, o_data + m * N, K, N);
#else
    out = ops::matmul_transB(input, weight);
    out = ops::add(residual, out);
#endif

    return out;
}

TensorPtr matmul_transB_fused_attn_proj_postnorm_residual_iq3_s(const TensorPtr& input,
                                                                const TensorPtr& weight,
                                                                const TensorPtr& residual,
                                                                const TensorPtr& norm_weight,
                                                                float eps) {
    if (input->ndim() != 2 || weight->ndim() != 2 || residual->ndim() != 2)
        throw std::runtime_error(
            "matmul_transB_fused_attn_proj_postnorm_residual_iq3_s expects 2D tensors");
    if (weight->dtype() != DataType::IQ3_S)
        throw std::runtime_error(
            "matmul_transB_fused_attn_proj_postnorm_residual_iq3_s requires IQ3_S weights");
    if (input->device() != DeviceType::CPU)
        throw std::runtime_error(
            "matmul_transB_fused_attn_proj_postnorm_residual_iq3_s is CPU-only");
    if (norm_weight &&
        (norm_weight->dtype() != DataType::FP32 || norm_weight->device() != DeviceType::CPU))
        throw std::runtime_error(
            "matmul_transB_fused_attn_proj_postnorm_residual_iq3_s expects CPU FP32 norm weight");

    const int M = static_cast<int>(input->shape()[0]);
    const int K = static_cast<int>(input->shape()[1]);
    const int N = static_cast<int>(weight->shape()[0]);
    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N}, DeviceType::CPU);

#ifdef USE_AVX2
    PERF_SCOPE("matmul_transB/attn_proj_postnorm_residual_iq3_s");
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());
    gemv_iq3_s_q8k_transB_avx2(a_data, static_cast<const uint8_t*>(weight->data()), o_data, M, K,
                               N);
    const float* nw = norm_weight ? static_cast<const float*>(norm_weight->data()) : nullptr;
    if (std::getenv("FORGE_FUSED_NORM_SCALAR") || M != 1) {
        cpu::parallel_for_chunks(M, 1, [&](int m0, int m1) {
            for (int m = m0; m < m1; ++m) {
                float* row = o_data + static_cast<size_t>(m) * N;
                cpu::rms_norm_row_f32(row, nw, row, N, eps);
                const float* rrow = r_data + static_cast<size_t>(m) * N;
                for (int n = 0; n < N; ++n)
                    row[n] += rrow[n];
            }
        });
    } else {
        float* row = o_data;
        const float rms = cpu::rms_norm_row_scale_f32(row, N, eps);
        cpu::rms_norm_row_add_f32(row, nw, r_data, row, N, rms);
    }
#else
    out = ops::matmul_transB(input, weight);
    out = ops::rms_norm(out, norm_weight, eps);
    out = ops::add(residual, out);
#endif
    return out;
}

TensorPtr matmul_transB_fused_qkv_q4_k(const TensorPtr& input, const TensorPtr& wq,
                                       const TensorPtr& wk, const TensorPtr& wv) {
    if (input->ndim() != 2 || wq->ndim() != 2 || wk->ndim() != 2 || wv->ndim() != 2)
        throw std::runtime_error("matmul_transB_fused_qkv_q4_k expects 2D tensors");
    if (wq->dtype() != DataType::Q4_K || wk->dtype() != DataType::Q4_K ||
        wv->dtype() != DataType::Q4_K)
        throw std::runtime_error("matmul_transB_fused_qkv_q4_k requires Q4_K weights");
    if (input->device() != DeviceType::CPU)
        throw std::runtime_error("matmul_transB_fused_qkv_q4_k is CPU-only");

    int M = static_cast<int>(input->shape()[0]);
    int K = static_cast<int>(input->shape()[1]);
    int N_q = static_cast<int>(wq->shape()[0]);
    int N_k = static_cast<int>(wk->shape()[0]);
    int N_v = static_cast<int>(wv->shape()[0]);

    auto q_out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N_q}, DeviceType::CPU);
    auto k_out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N_k}, DeviceType::CPU);
    auto v_out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N_v}, DeviceType::CPU);

#ifdef USE_AVX2
    const float* a_data = static_cast<const float*>(input->data());
    if (M == 1) {
        // Decode: the fused per-row dot kernel has no 8x8 repack and is ~100x
        // slower than the repacked Q8_K GEMV used by plain Q4_K matmul. Run
        // q/k/v through that path; activation re-quantization is negligible.
        const uint8_t* rq = get_repacked_q4_K(wq->data(), K, N_q);
        const uint8_t* rk = get_repacked_q4_K(wk->data(), K, N_k);
        const uint8_t* rv = get_repacked_q4_K(wv->data(), K, N_v);
        if (rq && rk && rv) {
            PERF_SCOPE("matmul_transB/fused_qkv_q4_k_repacked");
            cpu::gemv_q4_K_8x8_q8_K_avx2(a_data, rq, static_cast<float*>(q_out->data()), K, N_q);
            cpu::gemv_q4_K_8x8_q8_K_avx2(a_data, rk, static_cast<float*>(k_out->data()), K, N_k);
            cpu::gemv_q4_K_8x8_q8_K_avx2(a_data, rv, static_cast<float*>(v_out->data()), K, N_v);
        } else {
            PERF_SCOPE("matmul_transB/fused_qkv_q4_k");
            cpu::gemv_q4_K_fused_qkv_avx2(
                a_data, static_cast<const uint8_t*>(wq->data()),
                static_cast<const uint8_t*>(wk->data()), static_cast<const uint8_t*>(wv->data()),
                static_cast<float*>(q_out->data()), static_cast<float*>(k_out->data()),
                static_cast<float*>(v_out->data()), K, N_q, N_k, N_v);
        }
    } else {
        PERF_SCOPE("matmul_transB/fused_qkv_q4_k");
        for (int m = 0; m < M; ++m) {
            cpu::gemv_q4_K_fused_qkv_avx2(
                a_data + m * K, static_cast<const uint8_t*>(wq->data()),
                static_cast<const uint8_t*>(wk->data()), static_cast<const uint8_t*>(wv->data()),
                static_cast<float*>(q_out->data()) + m * N_q,
                static_cast<float*>(k_out->data()) + m * N_k,
                static_cast<float*>(v_out->data()) + m * N_v, K, N_q, N_k, N_v);
        }
    }
#elif defined(USE_NEON)
    PERF_SCOPE("matmul_transB/fused_qkv_q4_k");
    const float* a_data = static_cast<const float*>(input->data());
    for (int m = 0; m < M; ++m) {
        cpu::gemv_q4_K_fused_qkv_neon(
            a_data + m * K, static_cast<const uint8_t*>(wq->data()),
            static_cast<const uint8_t*>(wk->data()), static_cast<const uint8_t*>(wv->data()),
            static_cast<float*>(q_out->data()) + m * N_q,
            static_cast<float*>(k_out->data()) + m * N_k,
            static_cast<float*>(v_out->data()) + m * N_v, K, N_q, N_k, N_v);
    }
#elif defined(USE_VSX)
    PERF_SCOPE("matmul_transB/fused_qkv_q4_k_vsx");
    const float* a_data = static_cast<const float*>(input->data());
    for (int m = 0; m < M; ++m) {
        cpu::gemv_q4_K_fused_qkv_vsx(
            a_data + m * K, static_cast<const uint8_t*>(wq->data()),
            static_cast<const uint8_t*>(wk->data()), static_cast<const uint8_t*>(wv->data()),
            static_cast<float*>(q_out->data()) + m * N_q,
            static_cast<float*>(k_out->data()) + m * N_k,
            static_cast<float*>(v_out->data()) + m * N_v, K, N_q, N_k, N_v);
    }
#else
    q_out = ops::matmul_transB(input, wq);
    k_out = ops::matmul_transB(input, wk);
    v_out = ops::matmul_transB(input, wv);
#endif

    int total_N = N_q + N_k + N_v;
    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, total_N}, DeviceType::CPU);
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m) {
        std::memcpy(o_data + m * total_N, static_cast<float*>(q_out->data()) + m * N_q,
                    N_q * sizeof(float));
        std::memcpy(o_data + m * total_N + N_q, static_cast<float*>(k_out->data()) + m * N_k,
                    N_k * sizeof(float));
        std::memcpy(o_data + m * total_N + N_q + N_k, static_cast<float*>(v_out->data()) + m * N_v,
                    N_v * sizeof(float));
    }
    return out;
}

// FP32 4-way shared-input GEMV: compute a @ W_i^T for 4 FP32 weight matrices
// in ONE thread-pool region (vs 4 separate parallel_for calls). Inkling/SenseNova
// GDN projections (qkv/gate/alpha/beta) are FP32 in GGUF; each was a separate
// ~1ms GEMV burst with wake/barrier overhead. Shared input `a` is loaded once
// per k-block and reused across all 4 weight rows.
FusedQkvZAlphaBeta matmul_transB_fused_qkv_z_ab_fp32(const TensorPtr& input, const TensorPtr& wqkv,
                                                     const TensorPtr& wz, const TensorPtr& walpha,
                                                     const TensorPtr& wbeta) {
    if (input->device() != DeviceType::CPU)
        throw std::runtime_error("fp32 fused qkv_z_ab is CPU-only");
    int M = (int)input->shape()[0], K = (int)input->shape()[1];
    int Nq = (int)wqkv->shape()[0], Nz = (int)wz->shape()[0], Na = (int)walpha->shape()[0],
        Nb = (int)wbeta->shape()[0];
    FusedQkvZAlphaBeta r;
    r.qkv = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, Nq}, DeviceType::CPU);
    r.z = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, Nz}, DeviceType::CPU);
    r.alpha =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, Na}, DeviceType::CPU);
    r.beta = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, Nb}, DeviceType::CPU);
    PERF_SCOPE("matmul_transB/fused_qkv_z_ab_fp32");
    const float* a = static_cast<const float*>(input->data());
    const float* ws[4] = {
        static_cast<const float*>(wqkv->data()), static_cast<const float*>(wz->data()),
        static_cast<const float*>(walpha->data()), static_cast<const float*>(wbeta->data())};
    int Ns[4] = {Nq, Nz, Na, Nb};
    float* outs[4] = {static_cast<float*>(r.qkv->data()), static_cast<float*>(r.z->data()),
                      static_cast<float*>(r.alpha->data()), static_cast<float*>(r.beta->data())};
    int total = Nq + Nz + Na + Nb;
    // One thread-pool region over all output rows, 4-row AVX2 unroll (same
    // pattern as gemv_fp32_transB_avx2): load `a` once, 4 accumulators.
#ifdef USE_AVX2
    cpu::parallel_for_chunks(total, 4, [&](int i0, int i1) {
        for (int idx = i0; idx < i1; idx += 4) {
            int rows = (idx + 4 <= total) ? 4 : (total - idx);
            const float* br[4];
            float* ou[4];
            for (int j = 0; j < 4; ++j) {
                int g = idx + j, w = 0, rem = g;
                while (w < 4 && rem >= Ns[w]) {
                    rem -= Ns[w];
                    ++w;
                }
                br[j] = (w < 4) ? ws[w] + (size_t)rem * K : nullptr;
                ou[j] = (w < 4) ? outs[w] + rem : nullptr;
            }
            __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps(),
                   acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
            for (int k = 0; k + 8 <= K; k += 8) {
                __m256 av = _mm256_loadu_ps(a + k);
                acc0 = _mm256_fmadd_ps(av, _mm256_loadu_ps(br[0] + k), acc0);
                if (rows > 1)
                    acc1 = _mm256_fmadd_ps(av, _mm256_loadu_ps(br[1] + k), acc1);
                if (rows > 2)
                    acc2 = _mm256_fmadd_ps(av, _mm256_loadu_ps(br[2] + k), acc2);
                if (rows > 3)
                    acc3 = _mm256_fmadd_ps(av, _mm256_loadu_ps(br[3] + k), acc3);
            }
            for (int j = 0; j < rows; ++j) {
                __m256 acc = j == 0 ? acc0 : (j == 1 ? acc1 : (j == 2 ? acc2 : acc3));
                float s = cpu::hsum_avx2(acc);
                for (int k = (K / 8) * 8; k < K; ++k)
                    s += a[k] * br[j][k];
                ou[j][0] = s;
            }
        }
    });
#else
    cpu::parallel_for_chunks(total, 4, [&](int i0, int i1) {
        for (int idx = i0; idx < i1; ++idx) {
            int w = 0;
            int rem = idx;
            while (w < 4 && rem >= Ns[w]) {
                rem -= Ns[w];
                ++w;
            }
            if (w >= 4)
                break;
            const float* brow = ws[w] + (size_t)rem * K;
            float sum = 0.f;
            for (int k = 0; k < K; ++k)
                sum += a[k] * brow[k];
            outs[w][rem] = sum;
        }
    });
#endif
    return r;
}

FusedQkvZAlphaBeta matmul_transB_fused_qkv_z_ab(const TensorPtr& input, const TensorPtr& wqkv,
                                                const TensorPtr& wz, const TensorPtr& walpha,
                                                const TensorPtr& wbeta) {
    if (input->ndim() != 2 || wqkv->ndim() != 2 || wz->ndim() != 2 || walpha->ndim() != 2 ||
        wbeta->ndim() != 2)
        throw std::runtime_error("matmul_transB_fused_qkv_z_ab expects 2D tensors");
    if (input->device() != DeviceType::CPU)
        throw std::runtime_error("matmul_transB_fused_qkv_z_ab is CPU-only");

    auto is_k_quant = [](DataType dt) {
        return dt == DataType::Q4_K || dt == DataType::Q5_K || dt == DataType::Q6_K;
    };
    auto is_bundle_dt = [](DataType dt) {
        return dt == DataType::Q4_K || dt == DataType::Q5_K || dt == DataType::Q6_K ||
               dt == DataType::Q8_0;
    };
    // qkv/z must be K-quants; alpha/beta may additionally be Q8_0.
    if (!is_k_quant(wqkv->dtype()) || !is_k_quant(wz->dtype()) || !is_bundle_dt(walpha->dtype()) ||
        !is_bundle_dt(wbeta->dtype()))
        throw std::runtime_error(
            "matmul_transB_fused_qkv_z_ab requires K-quant qkv/z and K-quant/Q8_0 alpha/beta");

    int M = static_cast<int>(input->shape()[0]);
    int K = static_cast<int>(input->shape()[1]);
    int N_qkv = static_cast<int>(wqkv->shape()[0]);
    int N_z = static_cast<int>(wz->shape()[0]);
    int N_alpha = static_cast<int>(walpha->shape()[0]);
    int N_beta = static_cast<int>(wbeta->shape()[0]);

    FusedQkvZAlphaBeta r;
    r.qkv =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N_qkv}, DeviceType::CPU);
    r.z = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N_z}, DeviceType::CPU);
    r.alpha =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N_alpha}, DeviceType::CPU);
    r.beta =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N_beta}, DeviceType::CPU);

#if defined(USE_AVX2)
    PERF_SCOPE("matmul_transB/fused_qkv_z_ab");
    const float* a_data = static_cast<const float*>(input->data());
    for (int m = 0; m < M; ++m) {
        cpu::gemv_fused_qkv_z_ab_avx2(
            a_data + m * K, static_cast<const uint8_t*>(wqkv->data()), wqkv->dtype(),
            static_cast<const uint8_t*>(wz->data()), wz->dtype(),
            static_cast<const uint8_t*>(walpha->data()), walpha->dtype(),
            static_cast<const uint8_t*>(wbeta->data()), wbeta->dtype(),
            static_cast<float*>(r.qkv->data()) + m * N_qkv,
            static_cast<float*>(r.z->data()) + m * N_z,
            static_cast<float*>(r.alpha->data()) + m * N_alpha,
            static_cast<float*>(r.beta->data()) + m * N_beta, K, N_qkv, N_z, N_alpha, N_beta);
    }
#else
    r.qkv = ops::matmul_transB(input, wqkv);
    r.z = ops::matmul_transB(input, wz);
    r.alpha = ops::matmul_transB(input, walpha);
    r.beta = ops::matmul_transB(input, wbeta);
#endif

    return r;
}

// Repacked-8x8 dual GEMV for Q4_K FFN gate+up. The old fused kernel used a
// per-row Q4_K dot (no 8x8 repack) and was disabled for being ~100x slower
// than two plain matmul_transB calls. This variant uses the repacked 8x8
// layout: one Q8_K activation quantization + one thread region for both
// weight matrices, then SiLU(gate)*up.
TensorPtr matmul_transB_fused_ffn_up_q4_k_repacked(const TensorPtr& input, const TensorPtr& w_gate,
                                                   const TensorPtr& w_up) {
#ifdef USE_AVX2
    if (input->device() != DeviceType::CPU || w_gate->dtype() != DataType::Q4_K ||
        w_up->dtype() != DataType::Q4_K)
        return nullptr;
    const int M = (int)input->shape()[0], K = (int)input->shape()[1];
    const int N = (int)w_gate->shape()[0];
    const uint8_t* rg = get_repacked_q4_K(w_gate->data(), K, N);
    const uint8_t* ru = get_repacked_q4_K(w_up->data(), K, N);
    if (!rg || !ru)
        return nullptr;
    if (M != 1 || N % 16 != 0 || K % 256 != 0)
        return nullptr;

    auto gate =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N}, DeviceType::CPU);
    auto up = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N}, DeviceType::CPU);
    PERF_SCOPE("matmul_transB/fused_ffn_up_q4_k_repacked");
    cpu::gemv_q4_K_8x8_q8_K_avx2_dual(static_cast<const float*>(input->data()), rg, ru,
                                      static_cast<float*>(gate->data()),
                                      static_cast<float*>(up->data()), K, N);
    return ops::silu_multiply(gate, up);
#else
    // The repacked 8x8 kernel is x86 AVX2-only. Other archs fall back to the
    // plain gate/up matmuls in FfnExecutor.
    (void)input;
    (void)w_gate;
    (void)w_up;
    return nullptr;
#endif
}

TensorPtr matmul_transB_prepacked_q4_k(const TensorPtr& input, const uint8_t* w_repacked, int K,
                                       int N) {
#ifdef USE_AVX2
    if (!w_repacked || input->shape()[0] != 1)
        return nullptr;
    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{1, N}, DeviceType::CPU);
    PERF_SCOPE("matmul_transB/q4_k_gemm_8x8_repacked");
    cpu::gemv_q4_K_8x8_q8_K_avx2(static_cast<const float*>(input->data()), w_repacked,
                                 static_cast<float*>(out->data()), K, N);
    return out;
#else
    (void)input;
    (void)w_repacked;
    (void)K;
    (void)N;
    return nullptr;
#endif
}

TensorPtr matmul_transB_prepacked_q6_k(const TensorPtr& input, const uint8_t* w_repacked, int K,
                                       int N) {
#ifdef USE_AVX2
    if (!w_repacked || input->shape()[0] != 1)
        return nullptr;
    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{1, N}, DeviceType::CPU);
    PERF_SCOPE("matmul_transB/q6_k_gemm_8x8_repacked");
    cpu::gemv_q6_K_8x8_q8_K_avx2(static_cast<const float*>(input->data()), w_repacked,
                                 static_cast<float*>(out->data()), K, N);
    return out;
#else
    (void)input;
    (void)w_repacked;
    (void)K;
    (void)N;
    return nullptr;
#endif
}

TensorPtr matmul_transB_fused_ffn_up_q4_k(const TensorPtr& input, const TensorPtr& w_gate,
                                          const TensorPtr& w_up) {
    if (input->ndim() != 2 || w_gate->ndim() != 2 || w_up->ndim() != 2)
        throw std::runtime_error("matmul_transB_fused_ffn_up_q4_k expects 2D tensors");
    if (w_gate->dtype() != DataType::Q4_K || w_up->dtype() != DataType::Q4_K)
        throw std::runtime_error("matmul_transB_fused_ffn_up_q4_k requires Q4_K weights");
    if (input->device() != DeviceType::CPU)
        throw std::runtime_error("matmul_transB_fused_ffn_up_q4_k is CPU-only");

    int M = static_cast<int>(input->shape()[0]);
    int K = static_cast<int>(input->shape()[1]);
    int N = static_cast<int>(w_gate->shape()[0]);

    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N}, DeviceType::CPU);

#ifdef USE_AVX2
    PERF_SCOPE("matmul_transB/fused_ffn_up_q4_k");
    const float* a_data = static_cast<const float*>(input->data());
    float* o_data = static_cast<float*>(out->data());

    for (int m = 0; m < M; ++m) {
        cpu::gemv_q4_K_fused_ffn_up_avx2(
            a_data + m * K, static_cast<const uint8_t*>(w_gate->data()),
            static_cast<const uint8_t*>(w_up->data()), o_data + m * N, K, N);
    }
#elif defined(USE_NEON)
    PERF_SCOPE("matmul_transB/fused_ffn_up_q4_k");
    const float* a_data = static_cast<const float*>(input->data());
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m) {
        cpu::gemv_q4_K_fused_ffn_up_neon(
            a_data + m * K, static_cast<const uint8_t*>(w_gate->data()),
            static_cast<const uint8_t*>(w_up->data()), o_data + m * N, K, N);
    }
#elif defined(USE_VSX)
    PERF_SCOPE("matmul_transB/fused_ffn_up_q4_k_vsx");
    const float* a_data = static_cast<const float*>(input->data());
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m)
        cpu::gemv_q4_K_fused_ffn_up_vsx(a_data + m * K, static_cast<const uint8_t*>(w_gate->data()),
                                        static_cast<const uint8_t*>(w_up->data()), o_data + m * N,
                                        K, N);
#else
    auto gate = ops::matmul_transB(input, w_gate);
    auto up = ops::matmul_transB(input, w_up);
    out = ops::silu_multiply(gate, up);
#endif

    return out;
}

TensorPtr matmul_transB_fused_ffn_up_iq2_s(const TensorPtr& input, const TensorPtr& w_gate,
                                           const TensorPtr& w_up) {
    if (input->ndim() != 2 || w_gate->ndim() != 2 || w_up->ndim() != 2)
        throw std::runtime_error("matmul_transB_fused_ffn_up_iq2_s expects 2D tensors");
    if (w_gate->dtype() != DataType::IQ2_S || w_up->dtype() != DataType::IQ2_S)
        throw std::runtime_error("matmul_transB_fused_ffn_up_iq2_s requires IQ2_S weights");
    if (input->device() != DeviceType::CPU)
        throw std::runtime_error("matmul_transB_fused_ffn_up_iq2_s is CPU-only");

    int M = static_cast<int>(input->shape()[0]);
    int K = static_cast<int>(input->shape()[1]);
    int N = static_cast<int>(w_gate->shape()[0]);

    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N}, DeviceType::CPU);

#ifdef USE_AVX2
    PERF_SCOPE("matmul_transB/fused_ffn_up_iq2_s");
    const float* a_data = static_cast<const float*>(input->data());
    float* o_data = static_cast<float*>(out->data());

    for (int m = 0; m < M; ++m) {
        cpu::gemv_iq2_s_fused_ffn_up_avx2(
            a_data + m * K, static_cast<const uint8_t*>(w_gate->data()),
            static_cast<const uint8_t*>(w_up->data()), o_data + m * N, K, N);
    }
#else
    auto gate = ops::matmul_transB(input, w_gate);
    auto up = ops::matmul_transB(input, w_up);
    out = ops::silu_multiply(gate, up);
#endif

    return out;
}

TensorPtr matmul_transB_fused_ffn_up_iq2_xs(const TensorPtr& input, const TensorPtr& w_gate,
                                            const TensorPtr& w_up) {
    if (input->ndim() != 2 || w_gate->ndim() != 2 || w_up->ndim() != 2)
        throw std::runtime_error("matmul_transB_fused_ffn_up_iq2_xs expects 2D tensors");
    if (w_gate->dtype() != DataType::IQ2_XS || w_up->dtype() != DataType::IQ2_XS)
        throw std::runtime_error("matmul_transB_fused_ffn_up_iq2_xs requires IQ2_XS weights");
    if (input->device() != DeviceType::CPU)
        throw std::runtime_error("matmul_transB_fused_ffn_up_iq2_xs is CPU-only");

    int M = static_cast<int>(input->shape()[0]);
    int K = static_cast<int>(input->shape()[1]);
    int N = static_cast<int>(w_gate->shape()[0]);
    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N}, DeviceType::CPU);

#ifdef USE_AVX2
    PERF_SCOPE("matmul_transB/fused_ffn_up_iq2_xs");
    const float* a_data = static_cast<const float*>(input->data());
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m) {
        cpu::gemv_iq2_xs_fused_ffn_up_avx2(
            a_data + m * K, static_cast<const uint8_t*>(w_gate->data()),
            static_cast<const uint8_t*>(w_up->data()), o_data + m * N, K, N);
    }
#else
    auto gate = ops::matmul_transB(input, w_gate);
    auto up = ops::matmul_transB(input, w_up);
    out = ops::silu_multiply(gate, up);
#endif
    return out;
}

TensorPtr matmul_transB_fused_ffn_up_iq2_xxs(const TensorPtr& input, const TensorPtr& w_gate,
                                             const TensorPtr& w_up) {
    if (input->ndim() != 2 || w_gate->ndim() != 2 || w_up->ndim() != 2)
        throw std::runtime_error("matmul_transB_fused_ffn_up_iq2_xxs expects 2D tensors");
    if (w_gate->dtype() != DataType::IQ2_XXS || w_up->dtype() != DataType::IQ2_XXS)
        throw std::runtime_error("matmul_transB_fused_ffn_up_iq2_xxs requires IQ2_XXS weights");
    if (input->device() != DeviceType::CPU)
        throw std::runtime_error("matmul_transB_fused_ffn_up_iq2_xxs is CPU-only");

    int M = static_cast<int>(input->shape()[0]);
    int K = static_cast<int>(input->shape()[1]);
    int N = static_cast<int>(w_gate->shape()[0]);
    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N}, DeviceType::CPU);

#ifdef USE_AVX2
    PERF_SCOPE("matmul_transB/fused_ffn_up_iq2_xxs");
    const float* a_data = static_cast<const float*>(input->data());
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m) {
        cpu::gemv_iq2_xxs_fused_ffn_up_avx2(
            a_data + m * K, static_cast<const uint8_t*>(w_gate->data()),
            static_cast<const uint8_t*>(w_up->data()), o_data + m * N, K, N);
    }
#else
    auto gate = ops::matmul_transB(input, w_gate);
    auto up = ops::matmul_transB(input, w_up);
    out = ops::silu_multiply(gate, up);
#endif
    return out;
}

#ifdef USE_AVX2
#    define DEFINE_ADD_SCALED_GEMV(API, KERNEL)                                             \
        bool API(const float* x, const uint8_t* w, float* out, int K, int N, float scale) { \
            PERF_SCOPE("matmul_transB/add_scaled_iq");                                      \
            cpu::KERNEL(x, w, out, K, N, scale);                                            \
            return true;                                                                    \
        }
#else
#    define DEFINE_ADD_SCALED_GEMV(API, KERNEL)                                             \
        bool API(const float* x, const uint8_t* w, float* out, int K, int N, float scale) { \
            (void)x;                                                                        \
            (void)w;                                                                        \
            (void)out;                                                                      \
            (void)K;                                                                        \
            (void)N;                                                                        \
            (void)scale;                                                                    \
            return false;                                                                   \
        }
#endif

DEFINE_ADD_SCALED_GEMV(matmul_transB_add_scaled_iq2_s, gemv_iq2_s_add_scaled_avx2)
DEFINE_ADD_SCALED_GEMV(matmul_transB_add_scaled_iq2_xs, gemv_iq2_xs_add_scaled_avx2)
DEFINE_ADD_SCALED_GEMV(matmul_transB_add_scaled_iq2_xxs, gemv_iq2_xxs_add_scaled_avx2)
DEFINE_ADD_SCALED_GEMV(matmul_transB_add_scaled_iq3_s, gemv_iq3_s_add_scaled_avx2)

#undef DEFINE_ADD_SCALED_GEMV

#ifdef USE_AVX2
#    define DEFINE_BATCH_GATE_UP(API, KERNEL)                             \
        bool API(const float* x, int K, const uint8_t* const* gate_ws,    \
                 const uint8_t* const* up_ws, float* out, int E, int N) { \
            PERF_SCOPE("matmul_transB/fused_ffn_up_batch_iq");            \
            cpu::KERNEL(x, gate_ws, up_ws, out, E, K, N);                 \
            return true;                                                  \
        }
#else
#    define DEFINE_BATCH_GATE_UP(API, KERNEL)                             \
        bool API(const float* x, int K, const uint8_t* const* gate_ws,    \
                 const uint8_t* const* up_ws, float* out, int E, int N) { \
            (void)x;                                                      \
            (void)K;                                                      \
            (void)gate_ws;                                                \
            (void)up_ws;                                                  \
            (void)out;                                                    \
            (void)E;                                                      \
            (void)N;                                                      \
            return false;                                                 \
        }
#endif

DEFINE_BATCH_GATE_UP(matmul_transB_fused_ffn_up_batch_iq2_s, gemv_iq2_s_batch_gate_up_avx2)
DEFINE_BATCH_GATE_UP(matmul_transB_fused_ffn_up_batch_iq2_xs, gemv_iq2_xs_batch_gate_up_avx2)
DEFINE_BATCH_GATE_UP(matmul_transB_fused_ffn_up_batch_iq2_xxs, gemv_iq2_xxs_batch_gate_up_avx2)
DEFINE_BATCH_GATE_UP(matmul_transB_fused_ffn_up_batch_iq3_s, gemv_iq3_s_batch_gate_up_avx2)
DEFINE_BATCH_GATE_UP(matmul_transB_fused_ffn_up_batch_iq3_xxs, gemv_iq3_xxs_batch_gate_up_avx2)

#undef DEFINE_BATCH_GATE_UP

#ifdef USE_AVX2
#    define DEFINE_ADD_SCALED_BATCH(API, KERNEL)                                        \
        bool API(const float* const* xs, const uint8_t* const* ws, const float* scales, \
                 float* partial, int E, int K, int N) {                                 \
            PERF_SCOPE("matmul_transB/add_scaled_batch_iq");                            \
            cpu::KERNEL(xs, ws, scales, partial, E, K, N);                              \
            return true;                                                                \
        }
#else
#    define DEFINE_ADD_SCALED_BATCH(API, KERNEL)                                        \
        bool API(const float* const* xs, const uint8_t* const* ws, const float* scales, \
                 float* partial, int E, int K, int N) {                                 \
            (void)xs;                                                                   \
            (void)ws;                                                                   \
            (void)scales;                                                               \
            (void)partial;                                                              \
            (void)E;                                                                    \
            (void)K;                                                                    \
            (void)N;                                                                    \
            return false;                                                               \
        }
#endif

DEFINE_ADD_SCALED_BATCH(matmul_transB_add_scaled_batch_iq2_s, gemv_iq2_s_add_scaled_batch_avx2)
DEFINE_ADD_SCALED_BATCH(matmul_transB_add_scaled_batch_iq2_xs, gemv_iq2_xs_add_scaled_batch_avx2)
DEFINE_ADD_SCALED_BATCH(matmul_transB_add_scaled_batch_iq2_xxs, gemv_iq2_xxs_add_scaled_batch_avx2)
DEFINE_ADD_SCALED_BATCH(matmul_transB_add_scaled_batch_iq3_s, gemv_iq3_s_add_scaled_batch_avx2)

#undef DEFINE_ADD_SCALED_BATCH

TensorPtr matmul_transB_fused_ffn_up_iq4_xs(const TensorPtr& input, const TensorPtr& w_gate,
                                            const TensorPtr& w_up) {
    if (input->ndim() != 2 || w_gate->ndim() != 2 || w_up->ndim() != 2)
        throw std::runtime_error("matmul_transB_fused_ffn_up_iq4_xs expects 2D tensors");
    if (w_gate->dtype() != DataType::IQ4_XS || w_up->dtype() != DataType::IQ4_XS)
        throw std::runtime_error("matmul_transB_fused_ffn_up_iq4_xs requires IQ4_XS weights");
    if (input->device() != DeviceType::CPU)
        throw std::runtime_error("matmul_transB_fused_ffn_up_iq4_xs is CPU-only");

    int M = static_cast<int>(input->shape()[0]);
    int K = static_cast<int>(input->shape()[1]);
    int N = static_cast<int>(w_gate->shape()[0]);

    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N}, DeviceType::CPU);

#ifdef USE_AVX2
    PERF_SCOPE("matmul_transB/fused_ffn_up_iq4_xs");
    const float* a_data = static_cast<const float*>(input->data());
    float* o_data = static_cast<float*>(out->data());

    for (int m = 0; m < M; ++m) {
        cpu::gemv_iq4_xs_fused_ffn_up_avx2(
            a_data + m * K, static_cast<const uint8_t*>(w_gate->data()),
            static_cast<const uint8_t*>(w_up->data()), o_data + m * N, K, N);
    }
#else
    auto gate = ops::matmul_transB(input, w_gate);
    auto up = ops::matmul_transB(input, w_up);
    out = ops::silu_multiply(gate, up);
#endif

    return out;
}

TensorPtr matmul_transB_fused_ffn_up_q3_k(const TensorPtr& input, const TensorPtr& w_gate,
                                          const TensorPtr& w_up) {
    if (input->ndim() != 2 || w_gate->ndim() != 2 || w_up->ndim() != 2)
        throw std::runtime_error("matmul_transB_fused_ffn_up_q3_k expects 2D tensors");
    if (w_gate->dtype() != DataType::Q3_K || w_up->dtype() != DataType::Q3_K)
        throw std::runtime_error("matmul_transB_fused_ffn_up_q3_k requires Q3_K weights");
    if (input->device() != DeviceType::CPU)
        throw std::runtime_error("matmul_transB_fused_ffn_up_q3_k is CPU-only");

    int M = static_cast<int>(input->shape()[0]);
    int K = static_cast<int>(input->shape()[1]);
    int N = static_cast<int>(w_gate->shape()[0]);

    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N}, DeviceType::CPU);

#ifdef USE_AVX2
    PERF_SCOPE("matmul_transB/fused_ffn_up_q3_k");
    const float* a_data = static_cast<const float*>(input->data());
    float* o_data = static_cast<float*>(out->data());

    for (int m = 0; m < M; ++m) {
        cpu::gemv_q3_k_fused_ffn_up_avx2(
            a_data + m * K, static_cast<const uint8_t*>(w_gate->data()),
            static_cast<const uint8_t*>(w_up->data()), o_data + m * N, K, N);
    }
#elif defined(USE_NEON)
    PERF_SCOPE("matmul_transB/fused_ffn_up_q3_k");
    const float* a_data = static_cast<const float*>(input->data());
    float* o_data = static_cast<float*>(out->data());

    for (int m = 0; m < M; ++m) {
        cpu::gemv_q3_k_fused_ffn_up_neon(
            a_data + m * K, static_cast<const uint8_t*>(w_gate->data()),
            static_cast<const uint8_t*>(w_up->data()), o_data + m * N, K, N);
    }
#elif defined(USE_VSX)
    PERF_SCOPE("matmul_transB/fused_ffn_up_q3_k_vsx");
    const float* a_data = static_cast<const float*>(input->data());
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m)
        cpu::gemv_q3_K_fused_ffn_up_vsx(a_data + m * K, static_cast<const uint8_t*>(w_gate->data()),
                                        static_cast<const uint8_t*>(w_up->data()), o_data + m * N,
                                        K, N);
#else
    auto gate = ops::matmul_transB(input, w_gate);
    auto up = ops::matmul_transB(input, w_up);
    out = ops::silu_multiply(gate, up);
#endif

    return out;
}

TensorPtr matmul_transB_fused_qk_q3_k(const TensorPtr& input, const TensorPtr& wq,
                                      const TensorPtr& wk) {
    if (input->ndim() != 2 || wq->ndim() != 2 || wk->ndim() != 2)
        throw std::runtime_error("matmul_transB_fused_qk_q3_k expects 2D tensors");
    if (wq->dtype() != DataType::Q3_K || wk->dtype() != DataType::Q3_K)
        throw std::runtime_error("matmul_transB_fused_qk_q3_k requires Q3_K weights");
    if (input->device() != DeviceType::CPU)
        throw std::runtime_error("matmul_transB_fused_qk_q3_k is CPU-only");

    int M = static_cast<int>(input->shape()[0]);
    int K = static_cast<int>(input->shape()[1]);
    int N_q = static_cast<int>(wq->shape()[0]);
    int N_k = static_cast<int>(wk->shape()[0]);

    auto q_out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N_q}, DeviceType::CPU);
    auto k_out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N_k}, DeviceType::CPU);

#ifdef USE_AVX2
    PERF_SCOPE("matmul_transB/fused_qk_q3_k");
    const float* a_data = static_cast<const float*>(input->data());
    for (int m = 0; m < M; ++m) {
        cpu::gemv_q3_k_fused_qk_avx2(a_data + m * K, static_cast<const uint8_t*>(wq->data()),
                                     static_cast<const uint8_t*>(wk->data()),
                                     static_cast<float*>(q_out->data()) + m * N_q,
                                     static_cast<float*>(k_out->data()) + m * N_k, K, N_q, N_k);
    }
#elif defined(USE_NEON)
    q_out = ops::matmul_transB(input, wq);
    k_out = ops::matmul_transB(input, wk);
#else
    q_out = ops::matmul_transB(input, wq);
    k_out = ops::matmul_transB(input, wk);
#endif

    int total_N = N_q + N_k;
    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, total_N}, DeviceType::CPU);
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m) {
        std::memcpy(o_data + m * total_N, static_cast<float*>(q_out->data()) + m * N_q,
                    N_q * sizeof(float));
        std::memcpy(o_data + m * total_N + N_q, static_cast<float*>(k_out->data()) + m * N_k,
                    N_k * sizeof(float));
    }
    return out;
}

TensorPtr matmul_transB_fused_qkv_q3_k(const TensorPtr& input, const TensorPtr& wq,
                                       const TensorPtr& wk, const TensorPtr& wv) {
    if (input->ndim() != 2 || wq->ndim() != 2 || wk->ndim() != 2 || wv->ndim() != 2)
        throw std::runtime_error("matmul_transB_fused_qkv_q3_k expects 2D tensors");
    if (wq->dtype() != DataType::Q3_K || wk->dtype() != DataType::Q3_K ||
        wv->dtype() != DataType::Q3_K)
        throw std::runtime_error("matmul_transB_fused_qkv_q3_k requires Q3_K weights");
    if (input->device() != DeviceType::CPU)
        throw std::runtime_error("matmul_transB_fused_qkv_q3_k is CPU-only");

    int M = static_cast<int>(input->shape()[0]);
    int K = static_cast<int>(input->shape()[1]);
    int N_q = static_cast<int>(wq->shape()[0]);
    int N_k = static_cast<int>(wk->shape()[0]);
    int N_v = static_cast<int>(wv->shape()[0]);

    auto q_out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N_q}, DeviceType::CPU);
    auto k_out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N_k}, DeviceType::CPU);
    auto v_out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N_v}, DeviceType::CPU);

#ifdef USE_AVX2
    PERF_SCOPE("matmul_transB/fused_qkv_q3_k");
    const float* a_data = static_cast<const float*>(input->data());
    for (int m = 0; m < M; ++m) {
        cpu::gemv_q3_k_fused_qkv_avx2(
            a_data + m * K, static_cast<const uint8_t*>(wq->data()),
            static_cast<const uint8_t*>(wk->data()), static_cast<const uint8_t*>(wv->data()),
            static_cast<float*>(q_out->data()) + m * N_q,
            static_cast<float*>(k_out->data()) + m * N_k,
            static_cast<float*>(v_out->data()) + m * N_v, K, N_q, N_k, N_v);
    }
#elif defined(USE_NEON)
    PERF_SCOPE("matmul_transB/fused_qkv_q3_k");
    const float* a_data = static_cast<const float*>(input->data());
    for (int m = 0; m < M; ++m) {
        cpu::gemv_q3_K_fused_qkv_neon(
            a_data + m * K, static_cast<const uint8_t*>(wq->data()),
            static_cast<const uint8_t*>(wk->data()), static_cast<const uint8_t*>(wv->data()),
            static_cast<float*>(q_out->data()) + m * N_q,
            static_cast<float*>(k_out->data()) + m * N_k,
            static_cast<float*>(v_out->data()) + m * N_v, K, N_q, N_k, N_v);
    }
#elif defined(USE_VSX)
    PERF_SCOPE("matmul_transB/fused_qkv_q3_k_vsx");
    const float* a_data = static_cast<const float*>(input->data());
    for (int m = 0; m < M; ++m)
        cpu::gemv_q3_K_fused_qkv_vsx(
            a_data + m * K, static_cast<const uint8_t*>(wq->data()),
            static_cast<const uint8_t*>(wk->data()), static_cast<const uint8_t*>(wv->data()),
            static_cast<float*>(q_out->data()) + m * N_q,
            static_cast<float*>(k_out->data()) + m * N_k,
            static_cast<float*>(v_out->data()) + m * N_v, K, N_q, N_k, N_v);
#else
    q_out = ops::matmul_transB(input, wq);
    k_out = ops::matmul_transB(input, wk);
    v_out = ops::matmul_transB(input, wv);
#endif

    int total_N = N_q + N_k + N_v;
    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, total_N}, DeviceType::CPU);
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m) {
        std::memcpy(o_data + m * total_N, static_cast<float*>(q_out->data()) + m * N_q,
                    N_q * sizeof(float));
        std::memcpy(o_data + m * total_N + N_q, static_cast<float*>(k_out->data()) + m * N_k,
                    N_k * sizeof(float));
        std::memcpy(o_data + m * total_N + N_q + N_k, static_cast<float*>(v_out->data()) + m * N_v,
                    N_v * sizeof(float));
    }
    return out;
}

TensorPtr matmul_transB_fused_qkv_q3_k_q4_k(const TensorPtr& input, const TensorPtr& wq,
                                            const TensorPtr& wk, const TensorPtr& wv) {
    if (input->ndim() != 2 || wq->ndim() != 2 || wk->ndim() != 2 || wv->ndim() != 2)
        throw std::runtime_error("matmul_transB_fused_qkv_q3_k_q4_k expects 2D tensors");
    if (wq->dtype() != DataType::Q3_K || wk->dtype() != DataType::Q3_K ||
        wv->dtype() != DataType::Q4_K)
        throw std::runtime_error(
            "matmul_transB_fused_qkv_q3_k_q4_k requires Q3_K (Q,K) + Q4_K (V)");
    if (input->device() != DeviceType::CPU)
        throw std::runtime_error("matmul_transB_fused_qkv_q3_k_q4_k is CPU-only");

    int M = static_cast<int>(input->shape()[0]);
    int K = static_cast<int>(input->shape()[1]);
    int N_q = static_cast<int>(wq->shape()[0]);
    int N_k = static_cast<int>(wk->shape()[0]);
    int N_v = static_cast<int>(wv->shape()[0]);

    auto q_out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N_q}, DeviceType::CPU);
    auto k_out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N_k}, DeviceType::CPU);
    auto v_out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N_v}, DeviceType::CPU);

#ifdef USE_AVX2
    PERF_SCOPE("matmul_transB/fused_qkv_q3_k_q4_k");
    const float* a_data = static_cast<const float*>(input->data());
    for (int m = 0; m < M; ++m) {
        gemv_q3_k_q4_k_fused_qkv_avx2(
            a_data + m * K, static_cast<const uint8_t*>(wq->data()),
            static_cast<const uint8_t*>(wk->data()), static_cast<const uint8_t*>(wv->data()),
            static_cast<float*>(q_out->data()) + m * N_q,
            static_cast<float*>(k_out->data()) + m * N_k,
            static_cast<float*>(v_out->data()) + m * N_v, K, N_q, N_k, N_v);
    }
#elif defined(USE_NEON)
    PERF_SCOPE("matmul_transB/fused_qkv_q3_k_q4_k");
    const float* a_data = static_cast<const float*>(input->data());
    for (int m = 0; m < M; ++m) {
        cpu::gemv_q3_k_q4_k_fused_qkv_neon(
            a_data + m * K, static_cast<const uint8_t*>(wq->data()),
            static_cast<const uint8_t*>(wk->data()), static_cast<const uint8_t*>(wv->data()),
            static_cast<float*>(q_out->data()) + m * N_q,
            static_cast<float*>(k_out->data()) + m * N_k,
            static_cast<float*>(v_out->data()) + m * N_v, K, N_q, N_k, N_v);
    }
#else
    q_out = ops::matmul_transB(input, wq);
    k_out = ops::matmul_transB(input, wk);
    v_out = ops::matmul_transB(input, wv);
#endif

    int total_N = N_q + N_k + N_v;
    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, total_N}, DeviceType::CPU);
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m) {
        std::memcpy(o_data + m * total_N, static_cast<float*>(q_out->data()) + m * N_q,
                    N_q * sizeof(float));
        std::memcpy(o_data + m * total_N + N_q, static_cast<float*>(k_out->data()) + m * N_k,
                    N_k * sizeof(float));
        std::memcpy(o_data + m * total_N + N_q + N_k, static_cast<float*>(v_out->data()) + m * N_v,
                    N_v * sizeof(float));
    }
    return out;
}

TensorPtr matmul_transB_fused_ffn_down_residual_q6_k(const TensorPtr& input,
                                                     const TensorPtr& weight,
                                                     const TensorPtr& residual) {
    if (input->ndim() != 2 || weight->ndim() != 2 || residual->ndim() != 2)
        throw std::runtime_error("matmul_transB_fused_ffn_down_residual_q6_k expects 2D tensors");
    if (weight->dtype() != DataType::Q6_K)
        throw std::runtime_error(
            "matmul_transB_fused_ffn_down_residual_q6_k requires Q6_K weights");
    if (input->device() != DeviceType::CPU)
        throw std::runtime_error("matmul_transB_fused_ffn_down_residual_q6_k is CPU-only");

    int M = static_cast<int>(input->shape()[0]);
    int K = static_cast<int>(input->shape()[1]);
    int N = static_cast<int>(weight->shape()[0]);
    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N}, DeviceType::CPU);

#ifdef USE_AVX2
    PERF_SCOPE("matmul_transB/ffn_down_residual_q6_k");
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m)
        cpu::gemv_q6_k_ffn_down_residual_avx2(a_data + m * K,
                                              static_cast<const uint8_t*>(weight->data()),
                                              r_data + m * N, o_data + m * N, K, N);
#elif defined(USE_NEON)
    PERF_SCOPE("matmul_transB/ffn_down_residual_q6_k");
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m)
        cpu::gemv_q6_K_ffn_down_residual_neon(a_data + m * K,
                                              static_cast<const uint8_t*>(weight->data()),
                                              r_data + m * N, o_data + m * N, K, N);
#elif defined(USE_VSX)
    PERF_SCOPE("matmul_transB/ffn_down_residual_q6_k_vsx");
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m)
        cpu::gemv_q6_K_ffn_down_residual_vsx(a_data + m * K,
                                             static_cast<const uint8_t*>(weight->data()),
                                             r_data + m * N, o_data + m * N, K, N);
#else
    out = ops::matmul_transB(input, weight);
    out = ops::add(residual, out);
#endif
    return out;
}

TensorPtr matmul_transB_fused_ffn_down_residual_q4_k(const TensorPtr& input,
                                                     const TensorPtr& weight,
                                                     const TensorPtr& residual) {
    if (input->ndim() != 2 || weight->ndim() != 2 || residual->ndim() != 2)
        throw std::runtime_error("matmul_transB_fused_ffn_down_residual_q4_k expects 2D tensors");
    if (weight->dtype() != DataType::Q4_K)
        throw std::runtime_error(
            "matmul_transB_fused_ffn_down_residual_q4_k requires Q4_K weights");
    if (input->device() != DeviceType::CPU)
        throw std::runtime_error("matmul_transB_fused_ffn_down_residual_q4_k is CPU-only");

    int M = static_cast<int>(input->shape()[0]);
    int K = static_cast<int>(input->shape()[1]);
    int N = static_cast<int>(weight->shape()[0]);

    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N}, DeviceType::CPU);

#ifdef USE_AVX2
    PERF_SCOPE("matmul_transB/ffn_down_residual_q4_k");
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());

    for (int m = 0; m < M; ++m) {
        cpu::gemv_q4_k_ffn_down_residual_avx2(a_data + m * K,
                                              static_cast<const uint8_t*>(weight->data()),
                                              r_data + m * N, o_data + m * N, K, N);
    }
#elif defined(USE_NEON)
    PERF_SCOPE("matmul_transB/ffn_down_residual_q4_k");
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m)
        cpu::gemv_q4_K_ffn_down_residual_neon(a_data + m * K,
                                              static_cast<const uint8_t*>(weight->data()),
                                              r_data + m * N, o_data + m * N, K, N);
#elif defined(USE_VSX)
    PERF_SCOPE("matmul_transB/ffn_down_residual_q4_k_vsx");
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m)
        cpu::gemv_q4_K_ffn_down_residual_vsx(a_data + m * K,
                                             static_cast<const uint8_t*>(weight->data()),
                                             r_data + m * N, o_data + m * N, K, N);
#else
    out = ops::matmul_transB(input, weight);
    out = ops::add(residual, out);
#endif

    return out;
}

TensorPtr matmul_transB_fused_ffn_down_residual_iq4_xs(const TensorPtr& input,
                                                       const TensorPtr& weight,
                                                       const TensorPtr& residual) {
    if (input->ndim() != 2 || weight->ndim() != 2 || residual->ndim() != 2)
        throw std::runtime_error("matmul_transB_fused_ffn_down_residual_iq4_xs expects 2D tensors");
    if (weight->dtype() != DataType::IQ4_XS)
        throw std::runtime_error(
            "matmul_transB_fused_ffn_down_residual_iq4_xs requires IQ4_XS weights");
    if (input->device() != DeviceType::CPU)
        throw std::runtime_error("matmul_transB_fused_ffn_down_residual_iq4_xs is CPU-only");

    int M = static_cast<int>(input->shape()[0]);
    int K = static_cast<int>(input->shape()[1]);
    int N = static_cast<int>(weight->shape()[0]);

    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N}, DeviceType::CPU);

#ifdef USE_AVX2
    PERF_SCOPE("matmul_transB/ffn_down_residual_iq4_xs");
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());

    for (int m = 0; m < M; ++m) {
        cpu::gemv_iq4_xs_ffn_down_residual_avx2(a_data + m * K,
                                                static_cast<const uint8_t*>(weight->data()),
                                                r_data + m * N, o_data + m * N, K, N);
    }
#else
    out = ops::matmul_transB(input, weight);
    out = ops::add(residual, out);
#endif

    return out;
}

TensorPtr matmul_transB_fused_ffn_down_residual_q5_k(const TensorPtr& input,
                                                     const TensorPtr& weight,
                                                     const TensorPtr& residual) {
    if (input->ndim() != 2 || weight->ndim() != 2 || residual->ndim() != 2)
        throw std::runtime_error("matmul_transB_fused_ffn_down_residual_q5_k expects 2D tensors");
    if (weight->dtype() != DataType::Q5_K)
        throw std::runtime_error(
            "matmul_transB_fused_ffn_down_residual_q5_k requires Q5_K weights");
    if (input->device() != DeviceType::CPU)
        throw std::runtime_error("matmul_transB_fused_ffn_down_residual_q5_k is CPU-only");

    int M = static_cast<int>(input->shape()[0]);
    int K = static_cast<int>(input->shape()[1]);
    int N = static_cast<int>(weight->shape()[0]);

    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N}, DeviceType::CPU);

#ifdef USE_AVX2
    PERF_SCOPE("matmul_transB/ffn_down_residual_q5_k");
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());

    for (int m = 0; m < M; ++m) {
        cpu::gemv_q5_k_ffn_down_residual_avx2(a_data + m * K,
                                              static_cast<const uint8_t*>(weight->data()),
                                              r_data + m * N, o_data + m * N, K, N);
    }
#elif defined(USE_NEON)
    PERF_SCOPE("matmul_transB/ffn_down_residual_q5_k");
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m)
        cpu::gemv_q5_K_ffn_down_residual_neon(a_data + m * K,
                                              static_cast<const uint8_t*>(weight->data()),
                                              r_data + m * N, o_data + m * N, K, N);
#elif defined(USE_VSX)
    PERF_SCOPE("matmul_transB/ffn_down_residual_q5_k_vsx");
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m)
        cpu::gemv_q5_K_ffn_down_residual_vsx(a_data + m * K,
                                             static_cast<const uint8_t*>(weight->data()),
                                             r_data + m * N, o_data + m * N, K, N);
#else
    out = ops::matmul_transB(input, weight);
    out = ops::add(residual, out);
#endif

    return out;
}

TensorPtr matmul_transB_fused_ffn_down_residual_q2_k(const TensorPtr& input,
                                                     const TensorPtr& weight,
                                                     const TensorPtr& residual) {
    if (input->ndim() != 2 || weight->ndim() != 2 || residual->ndim() != 2)
        throw std::runtime_error("matmul_transB_fused_ffn_down_residual_q2_k expects 2D tensors");
    if (weight->dtype() != DataType::Q2_K)
        throw std::runtime_error(
            "matmul_transB_fused_ffn_down_residual_q2_k requires Q2_K weights");
    if (input->device() != DeviceType::CPU)
        throw std::runtime_error("matmul_transB_fused_ffn_down_residual_q2_k is CPU-only");

    int M = static_cast<int>(input->shape()[0]);
    int K = static_cast<int>(input->shape()[1]);
    int N = static_cast<int>(weight->shape()[0]);

    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N}, DeviceType::CPU);

#ifdef USE_AVX2
    PERF_SCOPE("matmul_transB/ffn_down_residual_q2_k");
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());

    for (int m = 0; m < M; ++m) {
        cpu::gemv_q2_k_ffn_down_residual_avx2(a_data + m * K,
                                              static_cast<const uint8_t*>(weight->data()),
                                              r_data + m * N, o_data + m * N, K, N);
    }
#elif defined(USE_NEON)
    PERF_SCOPE("matmul_transB/ffn_down_residual_q2_k");
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m)
        cpu::gemv_q2_K_ffn_down_residual_neon(a_data + m * K,
                                              static_cast<const uint8_t*>(weight->data()),
                                              r_data + m * N, o_data + m * N, K, N);
#elif defined(USE_VSX)
    PERF_SCOPE("matmul_transB/ffn_down_residual_q2_k_vsx");
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m)
        cpu::gemv_q2_K_ffn_down_residual_vsx(a_data + m * K,
                                             static_cast<const uint8_t*>(weight->data()),
                                             r_data + m * N, o_data + m * N, K, N);
#else
    out = ops::matmul_transB(input, weight);
    out = ops::add(residual, out);
#endif

    return out;
}

TensorPtr matmul_transB_fused_ffn_down_residual_q3_k(const TensorPtr& input,
                                                     const TensorPtr& weight,
                                                     const TensorPtr& residual) {
    if (input->ndim() != 2 || weight->ndim() != 2 || residual->ndim() != 2)
        throw std::runtime_error("matmul_transB_fused_ffn_down_residual_q3_k expects 2D tensors");
    if (weight->dtype() != DataType::Q3_K)
        throw std::runtime_error(
            "matmul_transB_fused_ffn_down_residual_q3_k requires Q3_K weights");
    if (input->device() != DeviceType::CPU)
        throw std::runtime_error("matmul_transB_fused_ffn_down_residual_q3_k is CPU-only");

    int M = static_cast<int>(input->shape()[0]);
    int K = static_cast<int>(input->shape()[1]);
    int N = static_cast<int>(weight->shape()[0]);

    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N}, DeviceType::CPU);

#ifdef USE_AVX2
    PERF_SCOPE("matmul_transB/ffn_down_residual_q3_k");
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());

    for (int m = 0; m < M; ++m) {
        cpu::gemv_q3_k_ffn_down_residual_avx2(a_data + m * K,
                                              static_cast<const uint8_t*>(weight->data()),
                                              r_data + m * N, o_data + m * N, K, N);
    }
#elif defined(USE_NEON)
    PERF_SCOPE("matmul_transB/ffn_down_residual_q3_k");
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m)
        cpu::gemv_q3_K_ffn_down_residual_neon(a_data + m * K,
                                              static_cast<const uint8_t*>(weight->data()),
                                              r_data + m * N, o_data + m * N, K, N);
#elif defined(USE_VSX)
    PERF_SCOPE("matmul_transB/ffn_down_residual_q3_k_vsx");
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m)
        cpu::gemv_q3_K_ffn_down_residual_vsx(a_data + m * K,
                                             static_cast<const uint8_t*>(weight->data()),
                                             r_data + m * N, o_data + m * N, K, N);
#else
    out = ops::matmul_transB(input, weight);
    out = ops::add(residual, out);
#endif

    return out;
}

TensorPtr matmul_transB_fused_ffn_down_residual_iq3_xxs(const TensorPtr& input,
                                                        const TensorPtr& weight,
                                                        const TensorPtr& residual) {
    if (input->ndim() != 2 || weight->ndim() != 2 || residual->ndim() != 2)
        throw std::runtime_error(
            "matmul_transB_fused_ffn_down_residual_iq3_xxs expects 2D tensors");
    if (weight->dtype() != DataType::IQ3_XXS)
        throw std::runtime_error(
            "matmul_transB_fused_ffn_down_residual_iq3_xxs requires IQ3_XXS weights");
    if (input->device() != DeviceType::CPU)
        throw std::runtime_error("matmul_transB_fused_ffn_down_residual_iq3_xxs is CPU-only");

    const int M = static_cast<int>(input->shape()[0]);
    const int K = static_cast<int>(input->shape()[1]);
    const int N = static_cast<int>(weight->shape()[0]);
    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N}, DeviceType::CPU);

#ifdef USE_AVX2
    PERF_SCOPE("matmul_transB/ffn_down_residual_iq3_xxs");
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());
    gemv_iq3_xxs_q8k_transB_avx2(a_data, static_cast<const uint8_t*>(weight->data()), o_data, M, K,
                                 N);
    for (size_t i = 0; i < static_cast<size_t>(M) * N; ++i)
        o_data[i] += r_data[i];
#else
    out = ops::matmul_transB(input, weight);
    out = ops::add(residual, out);
#endif
    return out;
}

TensorPtr matmul_transB_fused_ffn_down_postnorm_residual_iq3_xxs(const TensorPtr& input,
                                                                 const TensorPtr& weight,
                                                                 const TensorPtr& residual,
                                                                 const TensorPtr& norm_weight,
                                                                 float eps) {
    if (input->ndim() != 2 || weight->ndim() != 2 || residual->ndim() != 2)
        throw std::runtime_error(
            "matmul_transB_fused_ffn_down_postnorm_residual_iq3_xxs expects 2D tensors");
    if (weight->dtype() != DataType::IQ3_XXS)
        throw std::runtime_error(
            "matmul_transB_fused_ffn_down_postnorm_residual_iq3_xxs requires IQ3_XXS weights");
    if (input->device() != DeviceType::CPU)
        throw std::runtime_error(
            "matmul_transB_fused_ffn_down_postnorm_residual_iq3_xxs is CPU-only");
    if (norm_weight &&
        (norm_weight->dtype() != DataType::FP32 || norm_weight->device() != DeviceType::CPU))
        throw std::runtime_error(
            "matmul_transB_fused_ffn_down_postnorm_residual_iq3_xxs expects CPU FP32 norm weight");

    const int M = static_cast<int>(input->shape()[0]);
    const int K = static_cast<int>(input->shape()[1]);
    const int N = static_cast<int>(weight->shape()[0]);
    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N}, DeviceType::CPU);

#ifdef USE_AVX2
    PERF_SCOPE("matmul_transB/ffn_down_postnorm_residual_iq3_xxs");
    const float* a_data = static_cast<const float*>(input->data());
    const float* r_data = static_cast<const float*>(residual->data());
    float* o_data = static_cast<float*>(out->data());
    gemv_iq3_xxs_q8k_transB_avx2(a_data, static_cast<const uint8_t*>(weight->data()), o_data, M, K,
                                 N);
    const float* nw = norm_weight ? static_cast<const float*>(norm_weight->data()) : nullptr;
    // Sandwich-norm order: rms_norm(raw_down) + residual, not down + residual.
    if (std::getenv("FORGE_FUSED_NORM_SCALAR") || M != 1) {
        cpu::parallel_for_chunks(M, 1, [&](int m0, int m1) {
            for (int m = m0; m < m1; ++m) {
                float* row = o_data + static_cast<size_t>(m) * N;
                cpu::rms_norm_row_f32(row, nw, row, N, eps);
                const float* rrow = r_data + static_cast<size_t>(m) * N;
                for (int n = 0; n < N; ++n)
                    row[n] += rrow[n];
            }
        });
    } else {
        float* row = o_data;
        const float rms = cpu::rms_norm_row_scale_f32(row, N, eps);
        cpu::rms_norm_row_add_f32(row, nw, r_data, row, N, rms);
    }
#else
    out = ops::matmul_transB(input, weight);
    out = ops::rms_norm(out, norm_weight, eps);
    out = ops::add(residual, out);
#endif
    return out;
}

TensorPtr matmul_transB_fused_ffn_up_q4_0(const TensorPtr& input, const TensorPtr& w_gate,
                                          const TensorPtr& w_up) {
    if (input->ndim() != 2 || w_gate->ndim() != 2 || w_up->ndim() != 2)
        throw std::runtime_error("matmul_transB_fused_ffn_up_q4_0 expects 2D tensors");
    if (w_gate->dtype() != DataType::Q4_0 || w_up->dtype() != DataType::Q4_0)
        throw std::runtime_error("matmul_transB_fused_ffn_up_q4_0 requires Q4_0 weights");
    if (input->device() != DeviceType::CPU)
        throw std::runtime_error("matmul_transB_fused_ffn_up_q4_0 is CPU-only");

    int M = static_cast<int>(input->shape()[0]);
    int K = static_cast<int>(input->shape()[1]);
    int N = static_cast<int>(w_gate->shape()[0]);

    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N}, DeviceType::CPU);

#ifdef USE_AVX2
    PERF_SCOPE("matmul_transB/fused_ffn_up_q4_0");
    const float* a_data = static_cast<const float*>(input->data());
    float* o_data = static_cast<float*>(out->data());

    // Prefer repacked weights for cache-friendly 4-row tile groups (same layout
    // the decode path uses); fall back to the original layout when unavailable.
    const uint8_t* repacked_gate = get_repacked_q4_0(w_gate->data(), K, N);
    const uint8_t* repacked_up = get_repacked_q4_0(w_up->data(), K, N);

    // For decode (M==1) prefer the llama-style 8x8 LUT layout: two matrices
    // are read in lockstep so the gate+up weights stay co-prefetched.
    const uint8_t* gate_8x8 = (M == 1) ? get_repacked_q4_0_8x8(w_gate->data(), K, N) : nullptr;
    const uint8_t* up_8x8 = (M == 1) ? get_repacked_q4_0_8x8(w_up->data(), K, N) : nullptr;

    if (gate_8x8 && up_8x8) {
        for (int m = 0; m < M; ++m) {
            cpu::gemv_q4_0_fused_ffn_up_8x8_avx2(a_data + m * K, gate_8x8, up_8x8, o_data + m * N,
                                                 K, N);
        }
    } else if (repacked_gate && repacked_up) {
        for (int m = 0; m < M; ++m) {
            cpu::gemv_q4_0_fused_ffn_up_repacked_avx2(a_data + m * K, repacked_gate, repacked_up,
                                                      o_data + m * N, K, N);
        }
    } else {
        for (int m = 0; m < M; ++m) {
            cpu::gemv_q4_0_fused_ffn_up_avx2(
                a_data + m * K, static_cast<const uint8_t*>(w_gate->data()),
                static_cast<const uint8_t*>(w_up->data()), o_data + m * N, K, N);
        }
    }
#elif defined(USE_NEON)
    PERF_SCOPE("matmul_transB/fused_ffn_up_q4_0");
    const float* a_data = static_cast<const float*>(input->data());
    float* o_data = static_cast<float*>(out->data());

    for (int m = 0; m < M; ++m) {
        cpu::gemv_q4_0_fused_ffn_up_neon(
            a_data + m * K, static_cast<const uint8_t*>(w_gate->data()),
            static_cast<const uint8_t*>(w_up->data()), o_data + m * N, K, N);
    }
#else
    auto gate = ops::matmul_transB(input, w_gate);
    auto up = ops::matmul_transB(input, w_up);
    out = ops::silu_multiply(gate, up);
#endif

    return out;
}

TensorPtr matmul_transB_fused_ffn_up_iq3_s(const TensorPtr& input, const TensorPtr& w_gate,
                                           const TensorPtr& w_up) {
    if (input->ndim() != 2 || w_gate->ndim() != 2 || w_up->ndim() != 2)
        throw std::runtime_error("matmul_transB_fused_ffn_up_iq3_s expects 2D tensors");
    if (w_gate->dtype() != DataType::IQ3_S || w_up->dtype() != DataType::IQ3_S)
        throw std::runtime_error("matmul_transB_fused_ffn_up_iq3_s requires IQ3_S weights");
    if (input->device() != DeviceType::CPU)
        throw std::runtime_error("matmul_transB_fused_ffn_up_iq3_s is CPU-only");

    int M = static_cast<int>(input->shape()[0]);
    int K = static_cast<int>(input->shape()[1]);
    int N = static_cast<int>(w_gate->shape()[0]);

    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N}, DeviceType::CPU);

#ifdef USE_AVX2
    PERF_SCOPE("matmul_transB/fused_ffn_up_iq3_s");
    const float* a_data = static_cast<const float*>(input->data());
    float* o_data = static_cast<float*>(out->data());

    for (int m = 0; m < M; ++m) {
        cpu::gemv_iq3_s_fused_ffn_up_avx2(
            a_data + m * K, static_cast<const uint8_t*>(w_gate->data()),
            static_cast<const uint8_t*>(w_up->data()), o_data + m * N, K, N);
    }
#else
    auto gate = ops::matmul_transB(input, w_gate);
    auto up = ops::matmul_transB(input, w_up);
    out = ops::silu_multiply(gate, up);
#endif

    return out;
}

TensorPtr matmul_transB_fused_ffn_up_q5_k(const TensorPtr& input, const TensorPtr& w_gate,
                                          const TensorPtr& w_up) {
    if (input->ndim() != 2 || w_gate->ndim() != 2 || w_up->ndim() != 2)
        throw std::runtime_error("matmul_transB_fused_ffn_up_q5_k expects 2D tensors");
    if (w_gate->dtype() != DataType::Q5_K || w_up->dtype() != DataType::Q5_K)
        throw std::runtime_error("matmul_transB_fused_ffn_up_q5_k requires Q5_K weights");
    if (input->device() != DeviceType::CPU)
        throw std::runtime_error("matmul_transB_fused_ffn_up_q5_k is CPU-only");

    int M = static_cast<int>(input->shape()[0]);
    int K = static_cast<int>(input->shape()[1]);
    int N = static_cast<int>(w_gate->shape()[0]);

    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N}, DeviceType::CPU);

#ifdef USE_AVX2
    PERF_SCOPE("matmul_transB/fused_ffn_up_q5_k");
    const float* a_data = static_cast<const float*>(input->data());
    float* o_data = static_cast<float*>(out->data());

    for (int m = 0; m < M; ++m) {
        gemv_q5_k_fused_ffn_up_avx2(a_data + m * K, static_cast<const uint8_t*>(w_gate->data()),
                                    static_cast<const uint8_t*>(w_up->data()), o_data + m * N, K,
                                    N);
    }
#elif defined(USE_NEON)
    PERF_SCOPE("matmul_transB/fused_ffn_up_q5_k");
    const float* a_data = static_cast<const float*>(input->data());
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m)
        cpu::gemv_q5_K_fused_ffn_up_neon(
            a_data + m * K, static_cast<const uint8_t*>(w_gate->data()),
            static_cast<const uint8_t*>(w_up->data()), o_data + m * N, K, N);
#elif defined(USE_VSX)
    PERF_SCOPE("matmul_transB/fused_ffn_up_q5_k_vsx");
    const float* a_data = static_cast<const float*>(input->data());
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m)
        cpu::gemv_q5_K_fused_ffn_up_vsx(a_data + m * K, static_cast<const uint8_t*>(w_gate->data()),
                                        static_cast<const uint8_t*>(w_up->data()), o_data + m * N,
                                        K, N);
#else
    auto gate = ops::matmul_transB(input, w_gate);
    auto up = ops::matmul_transB(input, w_up);
    out = ops::silu_multiply(gate, up);
#endif

    return out;
}

TensorPtr matmul_transB_fused_ffn_up_q2_k(const TensorPtr& input, const TensorPtr& w_gate,
                                          const TensorPtr& w_up) {
    if (input->ndim() != 2 || w_gate->ndim() != 2 || w_up->ndim() != 2)
        throw std::runtime_error("matmul_transB_fused_ffn_up_q2_k expects 2D tensors");
    if (w_gate->dtype() != DataType::Q2_K || w_up->dtype() != DataType::Q2_K)
        throw std::runtime_error("matmul_transB_fused_ffn_up_q2_k requires Q2_K weights");
    if (input->device() != DeviceType::CPU)
        throw std::runtime_error("matmul_transB_fused_ffn_up_q2_k is CPU-only");

    int M = static_cast<int>(input->shape()[0]);
    int K = static_cast<int>(input->shape()[1]);
    int N = static_cast<int>(w_gate->shape()[0]);

    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N}, DeviceType::CPU);

#ifdef USE_AVX2
    PERF_SCOPE("matmul_transB/fused_ffn_up_q2_k");
    const float* a_data = static_cast<const float*>(input->data());
    float* o_data = static_cast<float*>(out->data());

    for (int m = 0; m < M; ++m) {
        gemv_q2_k_fused_ffn_up_avx2(a_data + m * K, static_cast<const uint8_t*>(w_gate->data()),
                                    static_cast<const uint8_t*>(w_up->data()), o_data + m * N, K,
                                    N);
    }
#elif defined(USE_NEON)
    PERF_SCOPE("matmul_transB/fused_ffn_up_q2_k");
    const float* a_data = static_cast<const float*>(input->data());
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m)
        cpu::gemv_q2_K_fused_ffn_up_neon(
            a_data + m * K, static_cast<const uint8_t*>(w_gate->data()),
            static_cast<const uint8_t*>(w_up->data()), o_data + m * N, K, N);
#elif defined(USE_VSX)
    PERF_SCOPE("matmul_transB/fused_ffn_up_q2_k_vsx");
    const float* a_data = static_cast<const float*>(input->data());
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m)
        cpu::gemv_q2_K_fused_ffn_up_vsx(a_data + m * K, static_cast<const uint8_t*>(w_gate->data()),
                                        static_cast<const uint8_t*>(w_up->data()), o_data + m * N,
                                        K, N);
#else
    auto gate = ops::matmul_transB(input, w_gate);
    auto up = ops::matmul_transB(input, w_up);
    out = ops::silu_multiply(gate, up);
#endif

    return out;
}

TensorPtr matmul_transB_fused_qkv_q5_k(const TensorPtr& input, const TensorPtr& wq,
                                       const TensorPtr& wk, const TensorPtr& wv) {
    if (input->ndim() != 2 || wq->ndim() != 2 || wk->ndim() != 2 || wv->ndim() != 2)
        throw std::runtime_error("matmul_transB_fused_qkv_q5_k expects 2D tensors");
    if (wq->dtype() != DataType::Q5_K || wk->dtype() != DataType::Q5_K ||
        wv->dtype() != DataType::Q5_K)
        throw std::runtime_error("matmul_transB_fused_qkv_q5_k requires Q5_K weights");
    int M = static_cast<int>(input->shape()[0]);
    int K = static_cast<int>(input->shape()[1]);
    int N_q = static_cast<int>(wq->shape()[0]);
    int N_k = static_cast<int>(wk->shape()[0]);
    int N_v = static_cast<int>(wv->shape()[0]);

    auto q_out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N_q}, DeviceType::CPU);
    auto k_out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N_k}, DeviceType::CPU);
    auto v_out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N_v}, DeviceType::CPU);

#ifdef USE_AVX2
    PERF_SCOPE("matmul_transB/fused_qkv_q5_k");
    const float* a_data = static_cast<const float*>(input->data());
    for (int m = 0; m < M; ++m) {
        cpu::gemv_q5_K_fused_qkv_avx2(
            a_data + m * K, static_cast<const uint8_t*>(wq->data()),
            static_cast<const uint8_t*>(wk->data()), static_cast<const uint8_t*>(wv->data()),
            static_cast<float*>(q_out->data()) + m * N_q,
            static_cast<float*>(k_out->data()) + m * N_k,
            static_cast<float*>(v_out->data()) + m * N_v, K, N_q, N_k, N_v);
    }
#elif defined(USE_NEON)
    PERF_SCOPE("matmul_transB/fused_qkv_q5_k");
    const float* a_data = static_cast<const float*>(input->data());
    for (int m = 0; m < M; ++m)
        cpu::gemv_q5_K_fused_qkv_neon(
            a_data + m * K, static_cast<const uint8_t*>(wq->data()),
            static_cast<const uint8_t*>(wk->data()), static_cast<const uint8_t*>(wv->data()),
            static_cast<float*>(q_out->data()) + m * N_q,
            static_cast<float*>(k_out->data()) + m * N_k,
            static_cast<float*>(v_out->data()) + m * N_v, K, N_q, N_k, N_v);
#elif defined(USE_VSX)
    PERF_SCOPE("matmul_transB/fused_qkv_q5_k_vsx");
    const float* a_data = static_cast<const float*>(input->data());
    for (int m = 0; m < M; ++m)
        cpu::gemv_q5_K_fused_qkv_vsx(
            a_data + m * K, static_cast<const uint8_t*>(wq->data()),
            static_cast<const uint8_t*>(wk->data()), static_cast<const uint8_t*>(wv->data()),
            static_cast<float*>(q_out->data()) + m * N_q,
            static_cast<float*>(k_out->data()) + m * N_k,
            static_cast<float*>(v_out->data()) + m * N_v, K, N_q, N_k, N_v);
#else
    q_out = ops::matmul_transB(input, wq);
    k_out = ops::matmul_transB(input, wk);
    v_out = ops::matmul_transB(input, wv);
#endif

    int total_N = N_q + N_k + N_v;
    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, total_N}, DeviceType::CPU);
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m) {
        std::memcpy(o_data + m * total_N, static_cast<float*>(q_out->data()) + m * N_q,
                    N_q * sizeof(float));
        std::memcpy(o_data + m * total_N + N_q, static_cast<float*>(k_out->data()) + m * N_k,
                    N_k * sizeof(float));
        std::memcpy(o_data + m * total_N + N_q + N_k, static_cast<float*>(v_out->data()) + m * N_v,
                    N_v * sizeof(float));
    }
    return out;
}

TensorPtr matmul_transB_fused_qkv_q2_k(const TensorPtr& input, const TensorPtr& wq,
                                       const TensorPtr& wk, const TensorPtr& wv) {
    if (input->ndim() != 2 || wq->ndim() != 2 || wk->ndim() != 2 || wv->ndim() != 2)
        throw std::runtime_error("matmul_transB_fused_qkv_q2_k expects 2D tensors");
    if (wq->dtype() != DataType::Q2_K || wk->dtype() != DataType::Q2_K ||
        wv->dtype() != DataType::Q2_K)
        throw std::runtime_error("matmul_transB_fused_qkv_q2_k requires Q2_K weights");
    if (input->device() != DeviceType::CPU)
        throw std::runtime_error("matmul_transB_fused_qkv_q2_k is CPU-only");

    int M = static_cast<int>(input->shape()[0]);
    int K = static_cast<int>(input->shape()[1]);
    int N_q = static_cast<int>(wq->shape()[0]);
    int N_k = static_cast<int>(wk->shape()[0]);
    int N_v = static_cast<int>(wv->shape()[0]);

    auto q_out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N_q}, DeviceType::CPU);
    auto k_out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N_k}, DeviceType::CPU);
    auto v_out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, N_v}, DeviceType::CPU);

#ifdef USE_AVX2
    PERF_SCOPE("matmul_transB/fused_qkv_q2_k");
    const float* a_data = static_cast<const float*>(input->data());
    for (int m = 0; m < M; ++m) {
        cpu::gemv_q2_K_fused_qkv_avx2(
            a_data + m * K, static_cast<const uint8_t*>(wq->data()),
            static_cast<const uint8_t*>(wk->data()), static_cast<const uint8_t*>(wv->data()),
            static_cast<float*>(q_out->data()) + m * N_q,
            static_cast<float*>(k_out->data()) + m * N_k,
            static_cast<float*>(v_out->data()) + m * N_v, K, N_q, N_k, N_v);
    }
#elif defined(USE_NEON)
    PERF_SCOPE("matmul_transB/fused_qkv_q2_k");
    const float* a_data = static_cast<const float*>(input->data());
    for (int m = 0; m < M; ++m)
        cpu::gemv_q2_K_fused_qkv_neon(
            a_data + m * K, static_cast<const uint8_t*>(wq->data()),
            static_cast<const uint8_t*>(wk->data()), static_cast<const uint8_t*>(wv->data()),
            static_cast<float*>(q_out->data()) + m * N_q,
            static_cast<float*>(k_out->data()) + m * N_k,
            static_cast<float*>(v_out->data()) + m * N_v, K, N_q, N_k, N_v);
#elif defined(USE_VSX)
    PERF_SCOPE("matmul_transB/fused_qkv_q2_k_vsx");
    const float* a_data = static_cast<const float*>(input->data());
    for (int m = 0; m < M; ++m)
        cpu::gemv_q2_K_fused_qkv_vsx(
            a_data + m * K, static_cast<const uint8_t*>(wq->data()),
            static_cast<const uint8_t*>(wk->data()), static_cast<const uint8_t*>(wv->data()),
            static_cast<float*>(q_out->data()) + m * N_q,
            static_cast<float*>(k_out->data()) + m * N_k,
            static_cast<float*>(v_out->data()) + m * N_v, K, N_q, N_k, N_v);
#else
    q_out = ops::matmul_transB(input, wq);
    k_out = ops::matmul_transB(input, wk);
    v_out = ops::matmul_transB(input, wv);
#endif

    int total_N = N_q + N_k + N_v;
    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{M, total_N}, DeviceType::CPU);
    float* o_data = static_cast<float*>(out->data());
    for (int m = 0; m < M; ++m) {
        std::memcpy(o_data + m * total_N, static_cast<float*>(q_out->data()) + m * N_q,
                    N_q * sizeof(float));
        std::memcpy(o_data + m * total_N + N_q, static_cast<float*>(k_out->data()) + m * N_k,
                    N_k * sizeof(float));
        std::memcpy(o_data + m * total_N + N_q + N_k, static_cast<float*>(v_out->data()) + m * N_v,
                    N_v * sizeof(float));
    }
    return out;
}

}  // namespace ops
}  // namespace forge
