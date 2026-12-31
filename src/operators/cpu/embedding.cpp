#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

#include "forge/cuda_kernels.h"
#include "forge/operator_embedding.h"
#include "forge/operator_matmul.h"
#include "forge/perf_profiler.h"
#ifdef USE_CUDA
#    include <cuda_runtime.h>
#endif

#ifdef USE_CUDA
namespace forge {
namespace cuda {
void launch_embedding_q8_0(const void* q_weight, const int32_t* indices, float* out,
                           int num_indices, int embed_dim, int vocab_size, bool transposed,
                           cudaStream_t stream = 0);
}
}
#endif

namespace forge {
namespace ops {

#ifdef USE_CUDA
// Cache CPU copies of GPU-resident embedding weights. The embedding weight is
// constant during inference, so its data_ptr is a stable key. Without this
// cache, every decode step re-transfers the full weight (e.g. ~38MB for
// IQ2_XS) from GPU to host just to gather a single row.
static const uint8_t* embedding_weight_cpu_ptr(const TensorPtr& weight) {
    if (weight->device() == DeviceType::CPU) {
        return static_cast<const uint8_t*>(weight->data());
    }
    static thread_local std::unordered_map<uintptr_t, std::vector<uint8_t>> cache;
    auto key = reinterpret_cast<uintptr_t>(weight->data());
    auto it = cache.find(key);
    if (it != cache.end())
        return it->second.data();
    auto& entry = cache[key];
    entry.resize(weight->nbytes());
    cudaMemcpy(entry.data(), weight->data(), weight->nbytes(), cudaMemcpyDeviceToHost);
    return entry.data();
}
#endif

static inline float fp16_to_fp32_embed(uint16_t bits) {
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

static void dequant_q4_0_rows(const uint8_t* q_data, float* out, const int32_t* indices,
                              int num_indices, int vocab_size, int embed_dim) {
    const int Q4_0_BLOCK_SIZE = 18;
    int blocks_per_row = (embed_dim + 31) / 32;
    size_t row_bytes = blocks_per_row * Q4_0_BLOCK_SIZE;

    for (int i = 0; i < num_indices; ++i) {
        int vocab_idx = indices[i];
        if (vocab_idx < 0 || vocab_idx >= vocab_size)
            continue;

        const uint8_t* row_ptr = q_data + vocab_idx * row_bytes;
        float* out_row = out + i * embed_dim;

        for (int bi = 0; bi < blocks_per_row; ++bi) {
            const uint8_t* block_ptr = row_ptr + bi * Q4_0_BLOCK_SIZE;
            float scale = fp16_to_fp32_embed(*reinterpret_cast<const uint16_t*>(block_ptr));
            const uint8_t* qs = block_ptr + 2;
            int base = bi * 32;
            for (int j = 0; j < 16 && base + j < embed_dim; ++j) {
                out_row[base + j] = static_cast<float>((qs[j] & 0x0F) - 8) * scale;
            }
            for (int j = 0; j < 16 && base + 16 + j < embed_dim; ++j) {
                out_row[base + 16 + j] = static_cast<float>(((qs[j] >> 4) & 0x0F) - 8) * scale;
            }
        }
    }
}

static void dequant_q4_1_rows(const uint8_t* q_data, float* out, const int32_t* indices,
                              int num_indices, int vocab_size, int embed_dim) {
    const int Q4_1_BLOCK_SIZE = 20;
    int blocks_per_row = (embed_dim + 31) / 32;
    size_t row_bytes = blocks_per_row * Q4_1_BLOCK_SIZE;

    for (int i = 0; i < num_indices; ++i) {
        int vocab_idx = indices[i];
        if (vocab_idx < 0 || vocab_idx >= vocab_size)
            continue;

        const uint8_t* row_ptr = q_data + vocab_idx * row_bytes;
        float* out_row = out + i * embed_dim;

        for (int bi = 0; bi < blocks_per_row; ++bi) {
            const uint8_t* block_ptr = row_ptr + bi * Q4_1_BLOCK_SIZE;
            float d_val = fp16_to_fp32_embed(*reinterpret_cast<const uint16_t*>(block_ptr));
            float m_val = fp16_to_fp32_embed(*reinterpret_cast<const uint16_t*>(block_ptr + 2));
            const uint8_t* qs = block_ptr + 4;
            int base = bi * 32;
            for (int j = 0; j < 16 && base + j < embed_dim; ++j) {
                out_row[base + j] = static_cast<float>(qs[j] & 0x0F) * d_val + m_val;
            }
            for (int j = 0; j < 16 && base + 16 + j < embed_dim; ++j) {
                out_row[base + 16 + j] = static_cast<float>((qs[j] >> 4) & 0x0F) * d_val + m_val;
            }
        }
    }
}

static void dequant_q8_0_rows(const uint8_t* q_data, float* out, const int32_t* indices,
                              int num_indices, int vocab_size, int embed_dim) {
    const int Q8_0_BLOCK_SIZE = 34;
    int blocks_per_row = (embed_dim + 31) / 32;
    size_t row_bytes = blocks_per_row * Q8_0_BLOCK_SIZE;

    for (int i = 0; i < num_indices; ++i) {
        int vocab_idx = indices[i];
        if (vocab_idx < 0 || vocab_idx >= vocab_size)
            continue;

        const uint8_t* row_ptr = q_data + vocab_idx * row_bytes;
        float* out_row = out + i * embed_dim;

        for (int bi = 0; bi < blocks_per_row; ++bi) {
            const uint8_t* block_ptr = row_ptr + bi * Q8_0_BLOCK_SIZE;
            float scale = fp16_to_fp32_embed(*reinterpret_cast<const uint16_t*>(block_ptr));
            const int8_t* qs = reinterpret_cast<const int8_t*>(block_ptr + 2);
            int base = bi * 32;
            for (int j = 0; j < 32 && base + j < embed_dim; ++j) {
                out_row[base + j] = static_cast<float>(qs[j]) * scale;
            }
        }
    }
}

static constexpr int QK_K_EMB = 256;

static void get_scale_min_k4_emb(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

static void dequant_q4_k_rows(const uint8_t* q_data, float* out, const int32_t* indices,
                              int num_indices, int vocab_size, int embed_dim) {
    const int Q4_K_BLOCK_SIZE = 144;
    int blocks_per_row = (embed_dim + QK_K_EMB - 1) / QK_K_EMB;
    size_t row_bytes = blocks_per_row * Q4_K_BLOCK_SIZE;

    for (int i = 0; i < num_indices; ++i) {
        int vocab_idx = indices[i];
        if (vocab_idx < 0 || vocab_idx >= vocab_size)
            continue;

        const uint8_t* row_ptr = q_data + vocab_idx * row_bytes;
        float* out_row = out + i * embed_dim;

        for (int bi = 0; bi < blocks_per_row; ++bi) {
            const uint8_t* block_ptr = row_ptr + bi * Q4_K_BLOCK_SIZE;
            uint16_t d_bits, dmin_bits;
            memcpy(&d_bits, block_ptr, 2);
            memcpy(&dmin_bits, block_ptr + 2, 2);
            float d = fp16_to_fp32_embed(d_bits);
            float dmin = fp16_to_fp32_embed(dmin_bits);
            const uint8_t* scales = block_ptr + 4;
            const uint8_t* qs = block_ptr + 16;

            int is = 0;
            for (int j = 0; j < QK_K_EMB; j += 64) {
                uint8_t sc1, m1, sc2, m2;
                get_scale_min_k4_emb(is, scales, &sc1, &m1);
                get_scale_min_k4_emb(is + 1, scales, &sc2, &m2);
                float d1 = d * sc1;
                float m1_val = dmin * m1;
                float d2 = d * sc2;
                float m2_val = dmin * m2;
                int base = bi * QK_K_EMB + j;
                for (int l = 0; l < 32; ++l) {
                    if (base + l < embed_dim)
                        out_row[base + l] = d1 * static_cast<float>(qs[l] & 0xF) - m1_val;
                }
                for (int l = 0; l < 32; ++l) {
                    if (base + 32 + l < embed_dim)
                        out_row[base + 32 + l] = d2 * static_cast<float>(qs[l] >> 4) - m2_val;
                }
                qs += 32;
                is += 2;
            }
        }
    }
}

static void dequant_q5_k_rows(const uint8_t* q_data, float* out, const int32_t* indices,
                              int num_indices, int vocab_size, int embed_dim) {
    constexpr int Q5_K_BLOCK_SIZE = 176;
    int blocks_per_row = (embed_dim + QK_K_EMB - 1) / QK_K_EMB;
    size_t row_bytes = blocks_per_row * Q5_K_BLOCK_SIZE;

    for (int i = 0; i < num_indices; ++i) {
        int vocab_idx = indices[i];
        if (vocab_idx < 0 || vocab_idx >= vocab_size)
            continue;

        const uint8_t* row_ptr = q_data + vocab_idx * row_bytes;
        float* out_row = out + i * embed_dim;

        for (int bi = 0; bi < blocks_per_row; ++bi) {
            const uint8_t* block_ptr = row_ptr + bi * Q5_K_BLOCK_SIZE;
            uint16_t d_bits, dmin_bits;
            memcpy(&d_bits, block_ptr, 2);
            memcpy(&dmin_bits, block_ptr + 2, 2);
            float d = fp16_to_fp32_embed(d_bits);
            float dmin = fp16_to_fp32_embed(dmin_bits);
            const uint8_t* scales = block_ptr + 4;
            const uint8_t* qh = block_ptr + 16;
            const uint8_t* ql = block_ptr + 48;

            float* y = out_row + bi * QK_K_EMB;
            int is = 0;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < QK_K_EMB; j += 64) {
                uint8_t sc, m;
                get_scale_min_k4_emb(is + 0, scales, &sc, &m);
                float d1 = d * sc;
                float m1 = dmin * m;
                get_scale_min_k4_emb(is + 1, scales, &sc, &m);
                float d2 = d * sc;
                float m2 = dmin * m;
                int base = bi * QK_K_EMB + j;
                for (int l = 0; l < 32; ++l) {
                    if (base + l < embed_dim)
                        y[j + l] =
                            d1 * static_cast<float>((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
                }
                for (int l = 0; l < 32; ++l) {
                    if (base + 32 + l < embed_dim)
                        y[j + 32 + l] =
                            d2 * static_cast<float>((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
                }
                ql += 32;
                is += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
    }
}

static void dequant_q6_k_rows(const uint8_t* q_data, float* out, const int32_t* indices,
                              int num_indices, int vocab_size, int embed_dim) {
    const int Q6_K_BLOCK_SIZE = 210;
    int blocks_per_row = (embed_dim + QK_K_EMB - 1) / QK_K_EMB;
    size_t row_bytes = blocks_per_row * Q6_K_BLOCK_SIZE;

    for (int i = 0; i < num_indices; ++i) {
        int vocab_idx = indices[i];
        if (vocab_idx < 0 || vocab_idx >= vocab_size)
            continue;

        const uint8_t* row_ptr = q_data + vocab_idx * row_bytes;
        float* out_row = out + i * embed_dim;

        for (int bi = 0; bi < blocks_per_row; ++bi) {
            const uint8_t* block_ptr = row_ptr + bi * Q6_K_BLOCK_SIZE;
            const uint8_t* ql = block_ptr;
            const uint8_t* qh = ql + 128;
            const int8_t* sc = reinterpret_cast<const int8_t*>(qh + 64);
            uint16_t d_bits;
            memcpy(&d_bits, sc + 16, 2);
            float d = fp16_to_fp32_embed(d_bits);

            float* y = out_row + bi * QK_K_EMB;
            const uint8_t* ql_cur = ql;
            const uint8_t* qh_cur = qh;
            const int8_t* sc_cur = sc;

            for (int n = 0; n < QK_K_EMB; n += 128) {
                for (int l = 0; l < 32; ++l) {
                    int is = l / 16;
                    int8_t q1 =
                        (int8_t)((ql_cur[l + 0] & 0xF) | (((qh_cur[l] >> 0) & 3) << 4)) - 32;
                    int8_t q2 =
                        (int8_t)((ql_cur[l + 32] & 0xF) | (((qh_cur[l] >> 2) & 3) << 4)) - 32;
                    int8_t q3 = (int8_t)((ql_cur[l + 0] >> 4) | (((qh_cur[l] >> 4) & 3) << 4)) - 32;
                    int8_t q4 =
                        (int8_t)((ql_cur[l + 32] >> 4) | (((qh_cur[l] >> 6) & 3) << 4)) - 32;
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
}

static void dequant_q2_k_rows(const uint8_t* q_data, float* out, const int32_t* indices,
                              int num_indices, int vocab_size, int embed_dim) {
    constexpr int Q2_K_BLOCK_SIZE = 84;
    int blocks_per_row = (embed_dim + QK_K_EMB - 1) / QK_K_EMB;
    size_t row_bytes = blocks_per_row * Q2_K_BLOCK_SIZE;

    for (int i = 0; i < num_indices; ++i) {
        int vocab_idx = indices[i];
        if (vocab_idx < 0 || vocab_idx >= vocab_size)
            continue;

        const uint8_t* row_ptr = q_data + vocab_idx * row_bytes;
        float* out_row = out + i * embed_dim;

        for (int bi = 0; bi < blocks_per_row; ++bi) {
            const uint8_t* block_ptr = row_ptr + bi * Q2_K_BLOCK_SIZE;
            const uint8_t* scales = block_ptr;
            const uint8_t* q = block_ptr + 16;
            uint16_t d_bits, dmin_bits;
            memcpy(&d_bits, block_ptr + 80, 2);
            memcpy(&dmin_bits, block_ptr + 82, 2);
            float d = fp16_to_fp32_embed(d_bits);
            float min = fp16_to_fp32_embed(dmin_bits);

            float* y = out_row + bi * QK_K_EMB;
            int is = 0;
            for (int n = 0; n < QK_K_EMB; n += 128) {
                int shift = 0;
                for (int j = 0; j < 4; ++j) {
                    uint8_t sc = scales[is++];
                    float dl = d * (sc & 0xF);
                    float ml = min * (sc >> 4);
                    for (int l = 0; l < 16; ++l) {
                        y[l] =
                            dl * static_cast<float>(static_cast<int8_t>((q[l] >> shift) & 3)) - ml;
                    }
                    sc = scales[is++];
                    dl = d * (sc & 0xF);
                    ml = min * (sc >> 4);
                    for (int l = 0; l < 16; ++l) {
                        y[16 + l] =
                            dl * static_cast<float>(static_cast<int8_t>((q[l + 16] >> shift) & 3)) -
                            ml;
                    }
                    shift += 2;
                    y += 32;
                }
                q += 32;
            }
        }
    }
}

static void dequant_q3_k_rows(const uint8_t* q_data, float* out, const int32_t* indices,
                              int num_indices, int vocab_size, int embed_dim) {
    constexpr int Q3_K_BLOCK_SIZE = 110;
    int blocks_per_row = (embed_dim + QK_K_EMB - 1) / QK_K_EMB;
    size_t row_bytes = blocks_per_row * Q3_K_BLOCK_SIZE;

    for (int i = 0; i < num_indices; ++i) {
        int vocab_idx = indices[i];
        if (vocab_idx < 0 || vocab_idx >= vocab_size)
            continue;

        const uint8_t* row_ptr = q_data + vocab_idx * row_bytes;
        float* out_row = out + i * embed_dim;

        for (int bi = 0; bi < blocks_per_row; ++bi) {
            const uint8_t* block_ptr = row_ptr + bi * Q3_K_BLOCK_SIZE;
            const uint8_t* hm = block_ptr;
            const uint8_t* q = block_ptr + 32;
            const uint8_t* scales_raw = block_ptr + 96;
            uint16_t d_bits;
            memcpy(&d_bits, block_ptr + 108, 2);
            float d_all = fp16_to_fp32_embed(d_bits);

            uint32_t aux[4];
            const int8_t* scales = reinterpret_cast<const int8_t*>(aux);
            memcpy(aux, scales_raw, 12);
            uint32_t tmp = aux[2];
            const uint32_t kmask1 = 0x03030303;
            const uint32_t kmask2 = 0x0f0f0f0f;
            aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
            aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
            aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
            aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);

            float* y = out_row + bi * QK_K_EMB;
            int is = 0;
            uint8_t m = 1;
            for (int n = 0; n < QK_K_EMB; n += 128) {
                int shift = 0;
                for (int j = 0; j < 4; ++j) {
                    float dl = d_all * static_cast<float>(scales[is++] - 32);
                    for (int l = 0; l < 16; ++l) {
                        *y++ = dl * static_cast<float>(static_cast<int8_t>((q[l] >> shift) & 3) -
                                                       ((hm[l] & m) ? 0 : 4));
                    }
                    dl = d_all * static_cast<float>(scales[is++] - 32);
                    for (int l = 0; l < 16; ++l) {
                        *y++ =
                            dl * static_cast<float>(static_cast<int8_t>((q[l + 16] >> shift) & 3) -
                                                    ((hm[l + 16] & m) ? 0 : 4));
                    }
                    shift += 2;
                    m <<= 1;
                }
                q += 32;
            }
        }
    }
}

using DequantEmbFn = void (*)(const uint8_t*, float*, const int32_t*, int, int, int);

static DequantEmbFn get_dequant_emb_fn(DataType dt) {
    switch (dt) {
    case DataType::Q4_0:
        return dequant_q4_0_rows;
    case DataType::Q4_1:
        return dequant_q4_1_rows;
    case DataType::Q8_0:
        return dequant_q8_0_rows;
    case DataType::Q4_K:
        return dequant_q4_k_rows;
    case DataType::Q5_K:
        return dequant_q5_k_rows;
    case DataType::Q6_K:
        return dequant_q6_k_rows;
    case DataType::Q2_K:
        return dequant_q2_k_rows;
    case DataType::Q3_K:
        return dequant_q3_k_rows;
    default:
        return nullptr;
    }
}

TensorPtr embedding(const TensorPtr& weight, const TensorPtr& indices,
                    const TensorPtr& fp32_cache) {
    int num_indices = static_cast<int>(indices->numel());

    int embed_dim, vocab_size;
    if (weight->shape().size() >= 2 && weight->shape()[0] < weight->shape()[1]) {
        embed_dim = static_cast<int>(weight->shape()[0]);
        vocab_size = static_cast<int>(weight->shape()[1]);
    } else {
        vocab_size = static_cast<int>(weight->shape()[0]);
        embed_dim = static_cast<int>(weight->shape()[1]);
    }

    auto out = std::make_shared<Tensor>(
        DataType::FP32, std::vector<int64_t>{num_indices, embed_dim}, weight->device());

    if (weight->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
        // Every launch_* kernel below dereferences the index array on the
        // device, so a caller that assembles indices on the host (e.g. the
        // multimodal path, which expands image placeholders itself) would hand
        // the kernel a host pointer and fault with an illegal memory access.
        // Stage the indices on the device once, up front.
        TensorPtr idx_dev;
        const int32_t* idx_ptr = static_cast<const int32_t*>(indices->data());
        if (indices->device() != DeviceType::CUDA) {
            idx_dev =
                std::make_shared<Tensor>(indices->dtype(), indices->shape(), DeviceType::CUDA);
            idx_dev->copy_from(*indices);
            idx_ptr = static_cast<const int32_t*>(idx_dev->data());
        }
        bool transposed = (weight->shape().size() >= 2 && weight->shape()[0] < weight->shape()[1]);
        if (weight->dtype() == DataType::Q4_0) {
            cuda::launch_embedding_q4_0(weight->data(), idx_ptr, static_cast<float*>(out->data()),
                                        num_indices, embed_dim, vocab_size, transposed);
        } else if (weight->dtype() == DataType::Q4_1) {
            cuda::launch_embedding_q4_1(weight->data(), idx_ptr, static_cast<float*>(out->data()),
                                        num_indices, embed_dim, vocab_size, transposed);
        } else if (weight->dtype() == DataType::Q4_K) {
            cuda::launch_embedding_q4_k(weight->data(), idx_ptr, static_cast<float*>(out->data()),
                                        num_indices, embed_dim, vocab_size, transposed);
        } else if (weight->dtype() == DataType::Q5_K) {
            cuda::launch_embedding_q5_k(weight->data(), idx_ptr, static_cast<float*>(out->data()),
                                        num_indices, embed_dim, vocab_size, transposed);
        } else if (weight->dtype() == DataType::Q6_K) {
            cuda::launch_embedding_q6_k(weight->data(), idx_ptr, static_cast<float*>(out->data()),
                                        num_indices, embed_dim, vocab_size, transposed);
        } else if (weight->dtype() == DataType::Q2_K) {
            cuda::launch_embedding_q2_k(weight->data(), idx_ptr, static_cast<float*>(out->data()),
                                        num_indices, embed_dim, vocab_size, transposed);
        } else if (weight->dtype() == DataType::Q3_K) {
            cuda::launch_embedding_q3_k(weight->data(), idx_ptr, static_cast<float*>(out->data()),
                                        num_indices, embed_dim, vocab_size, transposed);
        } else if (weight->dtype() == DataType::Q8_0 && !std::getenv("FORGE_NO_Q8_EMBED_CUDA")) {
            cuda::launch_embedding_q8_0(weight->data(), idx_ptr, static_cast<float*>(out->data()),
                                        num_indices, embed_dim, vocab_size, transposed);
        } else if (weight->dtype() == DataType::IQ3_S) {
            // Device-side row gather straight from the quantized table: keeps
            // the indices on device (the generic fallback below does a blocking
            // indices-D2H that drains the whole default-stream pipeline every
            // decode step — measured 35ms/step on RTX 4050).
            bool transposed =
                (weight->shape().size() >= 2 && weight->shape()[0] < weight->shape()[1]);
            cuda::launch_embedding_iq3_s(weight->data(), idx_ptr, static_cast<float*>(out->data()),
                                         num_indices, embed_dim, vocab_size, transposed);
        } else if (is_quantized_type(weight->dtype())) {
            auto dequant_fn = get_dequant_emb_fn(weight->dtype());
            if (dequant_fn) {
                auto out_cpu = std::make_shared<Tensor>(
                    DataType::FP32, std::vector<int64_t>{num_indices, embed_dim}, DeviceType::CPU);
                const uint8_t* q_data = embedding_weight_cpu_ptr(weight);
                const int32_t* idx_data = static_cast<const int32_t*>(indices->data());
                std::vector<int32_t> host_idx;
                if (indices->device() == DeviceType::CUDA) {
                    host_idx.resize(num_indices);
                    cudaMemcpy(host_idx.data(), idx_data, num_indices * sizeof(int32_t),
                               cudaMemcpyDeviceToHost);
                    idx_data = host_idx.data();
                }
                float* o_data = static_cast<float*>(out_cpu->data());
                dequant_fn(q_data, o_data, idx_data, num_indices, vocab_size, embed_dim);
                out->copy_from(*out_cpu);
            } else {
                // Row-wise fallback for I-quant types (IQ2_S, IQ2_XS, IQ3_S, IQ4_NL)
                auto row_fn = get_dequant_row_fn(weight->dtype());
                if (row_fn) {
                    auto out_cpu = std::make_shared<Tensor>(
                        DataType::FP32, std::vector<int64_t>{num_indices, embed_dim},
                        DeviceType::CPU);
                    const uint8_t* q_data = embedding_weight_cpu_ptr(weight);
                    const int32_t* idx_data = static_cast<const int32_t*>(indices->data());
                    std::vector<int32_t> host_idx;
                    if (indices->device() == DeviceType::CUDA) {
                        host_idx.resize(num_indices);
                        cudaMemcpy(host_idx.data(), idx_data, num_indices * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost);
                        idx_data = host_idx.data();
                    }
                    float* o_data = static_cast<float*>(out_cpu->data());
                    std::vector<float> row_buf(embed_dim);
                    for (int i = 0; i < num_indices; ++i) {
                        int vocab_idx = idx_data[i];
                        if (vocab_idx < 0 || vocab_idx >= vocab_size) {
                            std::memset(o_data + i * embed_dim, 0, embed_dim * sizeof(float));
                            continue;
                        }
                        row_fn(q_data, row_buf.data(), embed_dim, vocab_idx);
                        std::memcpy(o_data + i * embed_dim, row_buf.data(),
                                    embed_dim * sizeof(float));
                    }
                    out->copy_from(*out_cpu);
                } else {
                    out->zero_();
                }
            }
        } else if (weight->dtype() == DataType::FP16) {
            cuda::launch_embedding_fp16(weight->data(), idx_ptr, static_cast<float*>(out->data()),
                                        num_indices, embed_dim, vocab_size, transposed);
        } else if (weight->dtype() == DataType::BF16) {
            cuda::launch_embedding_bf16(weight->data(), idx_ptr, static_cast<float*>(out->data()),
                                        num_indices, embed_dim, vocab_size, transposed);
        } else {
            cuda::launch_embedding_fp32(static_cast<const float*>(weight->data()), idx_ptr,
                                        static_cast<float*>(out->data()), num_indices, embed_dim,
                                        vocab_size, transposed);
        }
#endif
    } else {
        const int32_t* idx_data = static_cast<const int32_t*>(indices->data());
        float* o_data = static_cast<float*>(out->data());

        if (is_quantized_type(weight->dtype())) {
            bool transposed =
                (weight->shape().size() >= 2 && weight->shape()[0] < weight->shape()[1]);
            if (transposed) {
                PERF_SCOPE("embedding/dequant_lookup");
                // Use pre-dequantized FP32 cache if available (avoids full dequant per call)
                TensorPtr fp32_weight = fp32_cache;
                if (!fp32_weight) {
                    if (weight->dtype() == DataType::Q4_0) {
                        fp32_weight = dequantize_q4_0_weight(weight);
                    } else if (weight->dtype() == DataType::Q4_1) {
                        fp32_weight = dequantize_q4_1_weight(weight);
                    } else {
                        // For quant types without pre-dequant cache, fall through to dequant path.
                        auto fallback_fn = get_dequant_emb_fn(weight->dtype());
                        if (fallback_fn) {
                            fallback_fn(static_cast<const uint8_t*>(weight->data()), o_data,
                                        idx_data, num_indices, vocab_size, embed_dim);
                        } else {
                            // Full dequantization fallback for I-quant types
                            // (IQ2_S, IQ2_XS, IQ3_S, IQ4_NL, etc.)
                            fp32_weight = dequantize_weight(weight);
                            if (fp32_weight) {
                                const float* w_data =
                                    static_cast<const float*>(fp32_weight->data());
                                for (int i = 0; i < num_indices; ++i) {
                                    int vocab_idx = idx_data[i];
                                    if (vocab_idx < 0 || vocab_idx >= vocab_size)
                                        continue;
                                    for (int d = 0; d < embed_dim; ++d) {
                                        o_data[i * embed_dim + d] =
                                            w_data[d * vocab_size + vocab_idx];
                                    }
                                }
                            } else {
                                std::memset(o_data, 0, num_indices * embed_dim * sizeof(float));
                            }
                        }
                        return out;
                    }
                }
                const float* w_data = static_cast<const float*>(fp32_weight->data());
                for (int i = 0; i < num_indices; ++i) {
                    int vocab_idx = idx_data[i];
                    if (vocab_idx < 0 || vocab_idx >= vocab_size)
                        continue;
                    for (int d = 0; d < embed_dim; ++d) {
                        o_data[i * embed_dim + d] = w_data[d * vocab_size + vocab_idx];
                    }
                }
            } else {
                auto dequant_fn = get_dequant_emb_fn(weight->dtype());
                if (dequant_fn) {
                    dequant_fn(static_cast<const uint8_t*>(weight->data()), o_data, idx_data,
                               num_indices, vocab_size, embed_dim);
                } else {
                    // Fall back to row-wise dequantization for types not in
                    // get_dequant_emb_fn (e.g. IQ2_S, IQ2_XS, IQ3_S, IQ4_NL).
                    auto row_fn = get_dequant_row_fn(weight->dtype());
                    if (row_fn) {
                        const uint8_t* q_data = static_cast<const uint8_t*>(weight->data());
                        std::vector<float> row_buf(embed_dim);
                        for (int i = 0; i < num_indices; ++i) {
                            int vocab_idx = idx_data[i];
                            if (vocab_idx < 0 || vocab_idx >= vocab_size) {
                                std::memset(o_data + i * embed_dim, 0, embed_dim * sizeof(float));
                                continue;
                            }
                            row_fn(q_data, row_buf.data(), embed_dim, vocab_idx);
                            std::memcpy(o_data + i * embed_dim, row_buf.data(),
                                        embed_dim * sizeof(float));
                        }
                    } else {
                        std::memset(o_data, 0, num_indices * embed_dim * sizeof(float));
                    }
                }
            }
        } else if (weight->dtype() == DataType::FP16) {
            // FP16 weights are kept natively (zero-copy, 2 bytes per element);
            // reading the buffer as float would misinterpret every element.
            const uint16_t* w_data = static_cast<const uint16_t*>(weight->data());
            for (int i = 0; i < num_indices; ++i) {
                int vocab_idx = idx_data[i];
                if (vocab_idx < 0 || vocab_idx >= vocab_size)
                    continue;
                const uint16_t* row = w_data + static_cast<size_t>(vocab_idx) * embed_dim;
                float* o = o_data + static_cast<size_t>(i) * embed_dim;
                for (int d = 0; d < embed_dim; ++d) {
                    __half h;
                    std::memcpy(&h, &row[d], sizeof(h));
                    o[d] = __half2float(h);
                }
            }
        } else {
            const float* w_data = static_cast<const float*>(weight->data());
            for (int i = 0; i < num_indices; ++i) {
                int vocab_idx = idx_data[i];
                if (vocab_idx < 0 || vocab_idx >= vocab_size)
                    continue;
                std::memcpy(o_data + i * embed_dim, w_data + vocab_idx * embed_dim,
                            embed_dim * sizeof(float));
            }
        }
    }
    return out;
}

}  // namespace ops
}  // namespace forge
