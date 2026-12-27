#include <atomic>
#include <cstdint>
#include <mutex>
#include <type_traits>
#include <unordered_map>

#include "../cpu/common/quant_tables_iq13.h"  // forge::ops::iq1s_grid (host table)      // Q8_1 block layout + vec_dot infra (dp4a)
#include "cuda_common.h"
#include "cuda_gemv_common.cuh"
#include "forge/cuda_kernels.h"
#include "forge/cuda_stream_route.h"  // CUDA Graph capture stream routing
#include "forge/fp8_utils.h"
#include "forge/quant_traits.h"

namespace forge {

// Defined in src/operators/cpu/matmul.cpp (non-static, in namespace forge::ops).
namespace ops {
extern const uint64_t iq2s_grid[1024];
extern const uint64_t iq2xs_grid[512];
extern const uint32_t iq3s_grid[512];
}  // namespace ops

namespace cuda {

// Quantize a float activation (here: the WHT-transformed PTQ1_0 activation rx)
// to the shared Q8_1 scratch layout used by every Q8_1 + dp4a GEMV kernel.
// Defined in cuda_gemv.cu.
extern block_q8_1_gemv* gemv_take_x_q8(const float* x, int K, int M, cudaStream_t stream);

// ---- Q4_0 Vector Dequantization ----

__global__ void dequant_q4_0_kernel(const uint8_t* q_data, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n)
        return;

    int block_idx = idx / 32;
    int within_block = idx % 32;

    const int Q4_0_BLOCK_SIZE = 18;
    const uint8_t* block_ptr = q_data + block_idx * Q4_0_BLOCK_SIZE;

    uint16_t scale_bits;
    memcpy(&scale_bits, block_ptr, sizeof(uint16_t));
    float scale = __half2float(reinterpret_cast<const __half&>(scale_bits));

    const uint8_t* qs = block_ptr + sizeof(uint16_t);
    int val = q4_unpack(qs, within_block);

    out[idx] = static_cast<float>(val) * scale;
}

void launch_dequant_q4_0(const void* q_data, float* out, int n, cudaStream_t stream) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    dequant_q4_0_kernel<<<blocks, threads, 0, stream>>>(static_cast<const uint8_t*>(q_data), out,
                                                        n);
}

// ---- Q4_1 Vector Dequantization ----

__global__ void dequant_q4_1_kernel(const uint8_t* q_data, float* out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n)
        return;

    int block_idx = idx / 32;
    int within_block = idx % 32;

    const int Q4_1_BLOCK_SIZE = 20;
    const uint8_t* block_ptr = q_data + block_idx * Q4_1_BLOCK_SIZE;

    uint16_t d_bits, m_bits;
    memcpy(&d_bits, block_ptr, sizeof(uint16_t));
    memcpy(&m_bits, block_ptr + 2, sizeof(uint16_t));
    float d_val = __half2float(reinterpret_cast<const __half&>(d_bits));
    float m_val = __half2float(reinterpret_cast<const __half&>(m_bits));

    const uint8_t* qs = block_ptr + 4;
    int val = q4_unpack_unsigned(qs, within_block);

    out[idx] = static_cast<float>(val) * d_val + m_val;
}

void launch_dequant_q4_1(const void* q_data, float* out, int n, cudaStream_t stream) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    dequant_q4_1_kernel<<<blocks, threads, 0, stream>>>(static_cast<const uint8_t*>(q_data), out,
                                                        n);
}

// ---- Q4_K Vector Dequantization ----

__device__ inline void get_scale_min_k4_cuda(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__global__ void dequant_q4_k_kernel(const uint8_t* __restrict__ q_data, float* __restrict__ out,
                                    int n) {
    const int QK_K = 256;
    const int Q4_K_BLOCK_SIZE = 144;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n)
        return;

    int super_block = idx / QK_K;
    int within_block = idx % QK_K;

    const uint8_t* block_ptr = q_data + super_block * Q4_K_BLOCK_SIZE;

    uint16_t d_bits, dmin_bits;
    memcpy(&d_bits, block_ptr, 2);
    memcpy(&dmin_bits, block_ptr + 2, 2);
    float d = __half2float(reinterpret_cast<const __half&>(d_bits));
    float dmin = __half2float(reinterpret_cast<const __half&>(dmin_bits));
    const uint8_t* scales = block_ptr + 4;
    const uint8_t* qs = block_ptr + 16;

    int chunk = within_block / 64;
    int within_chunk = within_block % 64;
    int is = chunk * 2;

    uint8_t sc, m;
    if (within_chunk < 32) {
        get_scale_min_k4_cuda(is, scales, &sc, &m);
        float d_val = d * sc;
        float m_val = dmin * m;
        int qs_idx = chunk * 32 + within_chunk;
        out[idx] = d_val * static_cast<float>(qs[qs_idx] & 0xF) - m_val;
    } else {
        get_scale_min_k4_cuda(is + 1, scales, &sc, &m);
        float d_val = d * sc;
        float m_val = dmin * m;
        int qs_idx = chunk * 32 + (within_chunk - 32);
        out[idx] = d_val * static_cast<float>(qs[qs_idx] >> 4) - m_val;
    }
}

void launch_dequant_q4_k(const void* q_data, float* out, int n, cudaStream_t stream) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    dequant_q4_k_kernel<<<blocks, threads, 0, stream>>>(static_cast<const uint8_t*>(q_data), out,
                                                        n);
}

// ---- Q4_0 Matrix Dequantization ----

__global__ void dequant_q4_0_matrix_kernel(const uint8_t* __restrict__ q_data,
                                           float* __restrict__ out, int N, int K) {
    const int Q4_0_BLOCK_SIZE = 18;
    const int BLOCK_ELEMS = 32;
    int num_blocks_row = (K + BLOCK_ELEMS - 1) / BLOCK_ELEMS;

    // 2D grid: row = blockIdx.y, col = blockIdx.x*blockDim.x+tid.
    // Avoids int division by K (non-power-of-two, e.g. 2304) per element.
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= K || row >= N)
        return;
    int idx = row * K + col;

    int bi = col / BLOCK_ELEMS;
    int j = col % BLOCK_ELEMS;

    const uint8_t* row_ptr = q_data + row * num_blocks_row * Q4_0_BLOCK_SIZE;
    const uint8_t* block_ptr = row_ptr + bi * Q4_0_BLOCK_SIZE;

    uint16_t scale_bits;
    memcpy(&scale_bits, block_ptr, sizeof(uint16_t));
    float scale = __half2float(reinterpret_cast<const __half&>(scale_bits));

    const uint8_t* qs = block_ptr + sizeof(uint16_t);
    int val = q4_unpack(qs, j);

    out[idx] = static_cast<float>(val) * scale;
}

void launch_dequant_q4_0_matrix(const void* q_data, float* out, int N, int K, cudaStream_t stream) {
    int threads = 256;
    dim3 blocks((K + threads - 1) / threads, N);
    dequant_q4_0_matrix_kernel<<<blocks, threads, 0, stream>>>(static_cast<const uint8_t*>(q_data),
                                                               out, N, K);
}

// ---- Q4_0 Matrix Dequantization to FP16 ----

__global__ void dequant_q4_0_matrix_fp16_kernel(const uint8_t* __restrict__ q_data,
                                                __half* __restrict__ out, int N, int K) {
    const int Q4_0_BLOCK_SIZE = 18;
    const int BLOCK_ELEMS = 32;
    int num_blocks_row = (K + BLOCK_ELEMS - 1) / BLOCK_ELEMS;

    // 2D grid: row = blockIdx.y, col = blockIdx.x*blockDim.x+tid.
    // Avoids int division by K (non-power-of-two, e.g. 2304) per element.
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= K || row >= N)
        return;
    int idx = row * K + col;

    int bi = col / BLOCK_ELEMS;
    int j = col % BLOCK_ELEMS;

    const uint8_t* row_ptr = q_data + (size_t)row * num_blocks_row * Q4_0_BLOCK_SIZE;
    const uint8_t* block_ptr = row_ptr + bi * Q4_0_BLOCK_SIZE;

    uint16_t scale_bits;
    memcpy(&scale_bits, block_ptr, sizeof(uint16_t));
    float scale = __half2float(reinterpret_cast<const __half&>(scale_bits));

    const uint8_t* qs = block_ptr + sizeof(uint16_t);
    int val = q4_unpack(qs, j);

    out[idx] = __float2half(static_cast<float>(val) * scale);
}

void launch_dequant_q4_0_matrix_fp16(const void* q_data, void* out, int N, int K,
                                     cudaStream_t stream) {
    int threads = 256;
    dim3 blocks((K + threads - 1) / threads, N);
    dequant_q4_0_matrix_fp16_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const uint8_t*>(q_data), static_cast<__half*>(out), N, K);
}

// ---- Q4_1 Matrix Dequantization ----

__global__ void dequant_q4_1_matrix_kernel(const uint8_t* __restrict__ q_data,
                                           float* __restrict__ out, int N, int K) {
    const int Q4_1_BLOCK_SIZE = 20;
    const int BLOCK_ELEMS = 32;
    int num_blocks_row = (K + BLOCK_ELEMS - 1) / BLOCK_ELEMS;

    // 2D grid: row = blockIdx.y, col = blockIdx.x*blockDim.x+tid.
    // Avoids int division by K (non-power-of-two, e.g. 2304) per element.
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= K || row >= N)
        return;
    int idx = row * K + col;

    int bi = col / BLOCK_ELEMS;
    int j = col % BLOCK_ELEMS;

    const uint8_t* row_ptr = q_data + row * num_blocks_row * Q4_1_BLOCK_SIZE;
    const uint8_t* block_ptr = row_ptr + bi * Q4_1_BLOCK_SIZE;

    uint16_t d_bits, m_bits;
    memcpy(&d_bits, block_ptr, sizeof(uint16_t));
    memcpy(&m_bits, block_ptr + 2, sizeof(uint16_t));
    float d_val = __half2float(reinterpret_cast<const __half&>(d_bits));
    float m_val = __half2float(reinterpret_cast<const __half&>(m_bits));

    const uint8_t* qs = block_ptr + 4;
    int val = q4_unpack_unsigned(qs, j);

    out[idx] = static_cast<float>(val) * d_val + m_val;
}

void launch_dequant_q4_1_matrix(const void* q_data, float* out, int N, int K, cudaStream_t stream) {
    int threads = 256;
    dim3 blocks((K + threads - 1) / threads, N);
    dequant_q4_1_matrix_kernel<<<blocks, threads, 0, stream>>>(static_cast<const uint8_t*>(q_data),
                                                               out, N, K);
}

// ---- Q4_1 Matrix Dequantization to FP16 (TensorCore path) ----
// Same arithmetic as dequant_q4_1_matrix_kernel (val = nibble*d + m), cast to
// half for cuBLAS FP16 GEMM. Q4_1 appears in a few GGUF tensors (e.g. the first
// 3 ffn_down layers of Qwen2.5-7B Q4_0), which otherwise have no TC path.
__global__ void dequant_q4_1_matrix_fp16_kernel(const uint8_t* __restrict__ q_data,
                                                __half* __restrict__ out, int N, int K) {
    const int Q4_1_BLOCK_SIZE = 20;
    const int BLOCK_ELEMS = 32;
    int num_blocks_row = (K + BLOCK_ELEMS - 1) / BLOCK_ELEMS;

    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= K || row >= N)
        return;
    int idx = row * K + col;

    int bi = col / BLOCK_ELEMS;
    int j = col % BLOCK_ELEMS;

    const uint8_t* row_ptr = q_data + (size_t)row * num_blocks_row * Q4_1_BLOCK_SIZE;
    const uint8_t* block_ptr = row_ptr + bi * Q4_1_BLOCK_SIZE;

    uint16_t d_bits, m_bits;
    memcpy(&d_bits, block_ptr, sizeof(uint16_t));
    memcpy(&m_bits, block_ptr + 2, sizeof(uint16_t));
    float d_val = __half2float(reinterpret_cast<const __half&>(d_bits));
    float m_val = __half2float(reinterpret_cast<const __half&>(m_bits));

    const uint8_t* qs = block_ptr + 4;
    int val = q4_unpack_unsigned(qs, j);

    out[idx] = __float2half(static_cast<float>(val) * d_val + m_val);
}

void launch_dequant_q4_1_matrix_fp16(const void* q_data, void* out, int N, int K,
                                     cudaStream_t stream) {
    int threads = 256;
    dim3 blocks((K + threads - 1) / threads, N);
    dequant_q4_1_matrix_fp16_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const uint8_t*>(q_data), static_cast<__half*>(out), N, K);
}

// ---- Q4_K Matrix Dequantization ----

__global__ void dequant_q4_k_matrix_kernel(const uint8_t* __restrict__ q_data,
                                           float* __restrict__ out, int N, int K) {
    const int QK_K = 256;
    const int Q4_K_BLOCK_SIZE = 144;
    int blocks_per_row = (K + QK_K - 1) / QK_K;

    // 2D grid: row = blockIdx.y, col = blockIdx.x*blockDim.x+tid.
    // Avoids int division by K (non-power-of-two, e.g. 2304) per element.
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= K || row >= N)
        return;
    int idx = row * K + col;

    int bi = col / QK_K;
    int j_in_block = col % QK_K;

    const uint8_t* row_ptr = q_data + row * blocks_per_row * Q4_K_BLOCK_SIZE;
    const uint8_t* block_ptr = row_ptr + bi * Q4_K_BLOCK_SIZE;

    uint16_t d_bits, dmin_bits;
    memcpy(&d_bits, block_ptr, 2);
    memcpy(&dmin_bits, block_ptr + 2, 2);
    float d = __half2float(reinterpret_cast<const __half&>(d_bits));
    float dmin = __half2float(reinterpret_cast<const __half&>(dmin_bits));
    const uint8_t* scales = block_ptr + 4;
    const uint8_t* qs = block_ptr + 16;

    int group = j_in_block / 64;
    int l = j_in_block % 64;
    int is = group * 2;

    uint8_t sc, m_val;
    if (l < 32) {
        get_scale_min_k4(is, scales, &sc, &m_val);
    } else {
        get_scale_min_k4(is + 1, scales, &sc, &m_val);
    }

    float d1 = d * static_cast<float>(sc);
    float m1 = dmin * static_cast<float>(m_val);

    int qs_offset = group * 32;
    if (l < 32) {
        out[idx] = d1 * static_cast<float>(qs[qs_offset + l] & 0xF) - m1;
    } else {
        out[idx] = d1 * static_cast<float>((qs[qs_offset + l - 32] >> 4) & 0xF) - m1;
    }
}

void launch_dequant_q4_k_matrix(const void* q_data, float* out, int N, int K, cudaStream_t stream) {
    int threads = 256;
    dim3 blocks((K + threads - 1) / threads, N);
    dequant_q4_k_matrix_kernel<<<blocks, threads, 0, stream>>>(static_cast<const uint8_t*>(q_data),
                                                               out, N, K);
}

// ---- Q4_K → FP16 Matrix Dequantization (for cached output_proj) ----

__global__ void dequant_q4_k_matrix_fp16_kernel(const uint8_t* __restrict__ q_data,
                                                __half* __restrict__ out, int N, int K) {
    const int QK_K = 256;
    const int Q4_K_BLOCK_SIZE = 144;
    int blocks_per_row = (K + QK_K - 1) / QK_K;

    // 2D grid: row = blockIdx.y, col = blockIdx.x*blockDim.x+tid.
    // Avoids int division by K (non-power-of-two, e.g. 2304) per element.
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= K || row >= N)
        return;
    int idx = row * K + col;

    int bi = col / QK_K;
    int j = col % QK_K;

    const uint8_t* row_ptr = q_data + (size_t)row * blocks_per_row * Q4_K_BLOCK_SIZE;
    const uint8_t* block_ptr = row_ptr + bi * Q4_K_BLOCK_SIZE;

    uint16_t d_bits, dmin_bits;
    memcpy(&d_bits, block_ptr, 2);
    memcpy(&dmin_bits, block_ptr + 2, 2);
    float d = __half2float(reinterpret_cast<const __half&>(d_bits));
    float dmin = __half2float(reinterpret_cast<const __half&>(dmin_bits));

    const uint8_t* scales = block_ptr + 4;
    const uint8_t* qs = block_ptr + 16;

    int group = j / 64;
    int l = j % 64;
    int is = group * 2;

    uint8_t sc, m_val;
    if (l < 32) {
        get_scale_min_k4(is, scales, &sc, &m_val);
    } else {
        get_scale_min_k4(is + 1, scales, &sc, &m_val);
    }

    float d1 = d * static_cast<float>(sc);
    float m1 = dmin * static_cast<float>(m_val);

    int qs_offset = group * 32;
    int q_val;
    if (l < 32) {
        q_val = qs[qs_offset + l] & 0xF;
    } else {
        q_val = (qs[qs_offset + l - 32] >> 4) & 0xF;
    }

    out[idx] = __float2half(d1 * static_cast<float>(q_val) - m1);
}

void launch_dequant_q4_k_matrix_fp16(const void* q_data, void* out, int N, int K,
                                     cudaStream_t stream) {
    int threads = 256;
    dim3 blocks((K + threads - 1) / threads, N);
    dequant_q4_k_matrix_fp16_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const uint8_t*>(q_data), static_cast<__half*>(out), N, K);
}

// ---- Q5_K Matrix Dequantization ----

__global__ void dequant_q5_k_matrix_kernel(const uint8_t* __restrict__ q_data,
                                           float* __restrict__ out, int N, int K) {
    const int QK_K = 256;
    const int Q5_K_BLOCK_SIZE = 176;
    int blocks_per_row = (K + QK_K - 1) / QK_K;

    // 2D grid: row = blockIdx.y, col = blockIdx.x*blockDim.x+tid.
    // Avoids int division by K (non-power-of-two, e.g. 2304) per element.
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= K || row >= N)
        return;
    int idx = row * K + col;

    int bi = col / QK_K;
    int j_in_block = col % QK_K;

    const uint8_t* row_ptr = q_data + row * blocks_per_row * Q5_K_BLOCK_SIZE;
    const uint8_t* block_ptr = row_ptr + bi * Q5_K_BLOCK_SIZE;

    uint16_t d_bits, dmin_bits;
    memcpy(&d_bits, block_ptr, 2);
    memcpy(&dmin_bits, block_ptr + 2, 2);
    float d = __half2float(reinterpret_cast<const __half&>(d_bits));
    float dmin = __half2float(reinterpret_cast<const __half&>(dmin_bits));
    const uint8_t* scales = block_ptr + 4;
    const uint8_t* qh = block_ptr + 16;
    const uint8_t* ql = block_ptr + 48;

    int group = j_in_block / 64;
    int l_full = j_in_block % 64;
    int l = l_full % 32;
    int is = group * 2;

    uint8_t sc, m_val;
    if (l_full < 32) {
        get_scale_min_k4(is, scales, &sc, &m_val);
    } else {
        get_scale_min_k4(is + 1, scales, &sc, &m_val);
    }

    float d1 = d * static_cast<float>(sc);
    float m1 = dmin * static_cast<float>(m_val);

    const uint8_t* ql_group = ql + group * 32;
    uint8_t u_mask = (group == 0) ? 1 : (group == 1) ? 4 : (group == 2) ? 16 : 64;

    int q_val;
    if (l_full < 32) {
        q_val = (ql_group[l] & 0xF) + ((qh[l] & u_mask) ? 16 : 0);
    } else {
        uint8_t u_mask2 = (group == 0) ? 2 : (group == 1) ? 8 : (group == 2) ? 32 : 128;
        q_val = (ql_group[l] >> 4) + ((qh[l] & u_mask2) ? 16 : 0);
    }

    out[idx] = d1 * static_cast<float>(q_val) - m1;
}

void launch_dequant_q5_k_matrix(const void* q_data, float* out, int N, int K, cudaStream_t stream) {
    int threads = 256;
    dim3 blocks((K + threads - 1) / threads, N);
    dequant_q5_k_matrix_kernel<<<blocks, threads, 0, stream>>>(static_cast<const uint8_t*>(q_data),
                                                               out, N, K);
}

// Phase 5-B: FP16 twin of the Q5_K matrix dequant (same 176 B block layout and
// math as dequant_q5_k_matrix_kernel, but emitting __half for the whole-weight
// dequant + cuBLAS FP16 TensorCore path). Mirror kept exact so the two can only
// drift apart through a shared helper.
__global__ void dequant_q5_k_matrix_fp16_kernel(const uint8_t* __restrict__ q_data,
                                                __half* __restrict__ out, int N, int K) {
    const int QK_K = 256;
    const int Q5_K_BLOCK_SIZE = 176;
    int blocks_per_row = (K + QK_K - 1) / QK_K;

    // 2D grid: row = blockIdx.y, col = blockIdx.x*blockDim.x+tid.
    // Avoids int division by K (non-power-of-two, e.g. 2304) per element.
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= K || row >= N)
        return;
    int idx = row * K + col;

    int bi = col / QK_K;
    int j_in_block = col % QK_K;

    const uint8_t* row_ptr = q_data + (size_t)row * blocks_per_row * Q5_K_BLOCK_SIZE;
    const uint8_t* block_ptr = row_ptr + bi * Q5_K_BLOCK_SIZE;

    uint16_t d_bits, dmin_bits;
    memcpy(&d_bits, block_ptr, 2);
    memcpy(&dmin_bits, block_ptr + 2, 2);
    float d = __half2float(reinterpret_cast<const __half&>(d_bits));
    float dmin = __half2float(reinterpret_cast<const __half&>(dmin_bits));
    const uint8_t* scales = block_ptr + 4;
    const uint8_t* qh = block_ptr + 16;
    const uint8_t* ql = block_ptr + 48;

    int group = j_in_block / 64;
    int l_full = j_in_block % 64;
    int l = l_full % 32;
    int is = group * 2;

    uint8_t sc, m_val;
    if (l_full < 32) {
        get_scale_min_k4(is, scales, &sc, &m_val);
    } else {
        get_scale_min_k4(is + 1, scales, &sc, &m_val);
    }

    float d1 = d * static_cast<float>(sc);
    float m1 = dmin * static_cast<float>(m_val);

    const uint8_t* ql_group = ql + group * 32;
    uint8_t u_mask = (group == 0) ? 1 : (group == 1) ? 4 : (group == 2) ? 16 : 64;

    int q_val;
    if (l_full < 32) {
        q_val = (ql_group[l] & 0xF) + ((qh[l] & u_mask) ? 16 : 0);
    } else {
        uint8_t u_mask2 = (group == 0) ? 2 : (group == 1) ? 8 : (group == 2) ? 32 : 128;
        q_val = (ql_group[l] >> 4) + ((qh[l] & u_mask2) ? 16 : 0);
    }

    out[idx] = __float2half(d1 * static_cast<float>(q_val) - m1);
}

void launch_dequant_q5_k_matrix_fp16(const void* q_data, void* out, int N, int K,
                                     cudaStream_t stream) {
    int threads = 256;
    dim3 blocks((K + threads - 1) / threads, N);
    dequant_q5_k_matrix_fp16_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const uint8_t*>(q_data), static_cast<__half*>(out), N, K);
}

// ---- Q6_K Matrix Dequantization ----

__global__ void dequant_q6_k_matrix_kernel(const uint8_t* __restrict__ q_data,
                                           float* __restrict__ out, int N, int K) {
    const int QK_K = 256;
    const int Q6_K_BLOCK_SIZE = 210;
    int blocks_per_row = (K + QK_K - 1) / QK_K;

    // 2D grid: row = blockIdx.y, col = blockIdx.x*blockDim.x+tid.
    // Avoids int division by K (non-power-of-two, e.g. 2304) per element.
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= K || row >= N)
        return;
    int idx = row * K + col;

    int bi = col / QK_K;
    int j_in_block = col % QK_K;

    const uint8_t* row_ptr = q_data + row * blocks_per_row * Q6_K_BLOCK_SIZE;
    const uint8_t* block_ptr = row_ptr + bi * Q6_K_BLOCK_SIZE;

    const uint8_t* ql = block_ptr;
    const uint8_t* qh = ql + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(qh + 64);
    uint16_t d_bits;
    memcpy(&d_bits, sc + 16, 2);
    float d = __half2float(reinterpret_cast<const __half&>(d_bits));

    int sub = j_in_block / 128;
    int l_full = j_in_block % 128;
    int l = l_full % 32;
    int is = l / 16;

    const uint8_t* ql_sub = ql + sub * 64;
    const uint8_t* qh_sub = qh + sub * 32;
    const int8_t* sc_sub = sc + sub * 8;

    int8_t q_val;
    float scale_val;

    if (l_full < 32) {
        q_val = (int8_t)((ql_sub[l + 0] & 0xF) | (((qh_sub[l] >> 0) & 3) << 4)) - 32;
        scale_val = static_cast<float>(sc_sub[is + 0]);
    } else if (l_full < 64) {
        q_val = (int8_t)((ql_sub[l + 32] & 0xF) | (((qh_sub[l] >> 2) & 3) << 4)) - 32;
        scale_val = static_cast<float>(sc_sub[is + 2]);
    } else if (l_full < 96) {
        q_val = (int8_t)((ql_sub[l + 0] >> 4) | (((qh_sub[l] >> 4) & 3) << 4)) - 32;
        scale_val = static_cast<float>(sc_sub[is + 4]);
    } else {
        q_val = (int8_t)((ql_sub[l + 32] >> 4) | (((qh_sub[l] >> 6) & 3) << 4)) - 32;
        scale_val = static_cast<float>(sc_sub[is + 6]);
    }

    out[idx] = d * scale_val * static_cast<float>(q_val);
}

void launch_dequant_q6_k_matrix(const void* q_data, float* out, int N, int K, cudaStream_t stream) {
    int threads = 256;
    dim3 blocks((K + threads - 1) / threads, N);
    dequant_q6_k_matrix_kernel<<<blocks, threads, 0, stream>>>(static_cast<const uint8_t*>(q_data),
                                                               out, N, K);
}

// ---- Q6_K → FP16 Matrix Dequantization (for cached output_proj) ----

__global__ void dequant_q6_k_matrix_fp16_kernel(const uint8_t* __restrict__ q_data,
                                                __half* __restrict__ out, int N, int K) {
    const int QK_K = 256;
    const int Q6_K_BLOCK_SIZE = 210;
    int blocks_per_row = (K + QK_K - 1) / QK_K;

    // 2D grid: row = blockIdx.y, col = blockIdx.x*blockDim.x+tid.
    // Avoids int division by K (non-power-of-two, e.g. 2304) per element.
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= K || row >= N)
        return;
    int idx = row * K + col;

    int bi = col / QK_K;
    int j_in_block = col % QK_K;

    const uint8_t* row_ptr = q_data + (size_t)row * blocks_per_row * Q6_K_BLOCK_SIZE;
    const uint8_t* block_ptr = row_ptr + bi * Q6_K_BLOCK_SIZE;

    const uint8_t* ql = block_ptr;
    const uint8_t* qh = ql + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(qh + 64);
    uint16_t d_bits;
    memcpy(&d_bits, sc + 16, 2);
    float d = __half2float(reinterpret_cast<const __half&>(d_bits));

    int sub = j_in_block / 128;
    int l_full = j_in_block % 128;
    int l = l_full % 32;
    int is = l / 16;

    const uint8_t* ql_sub = ql + sub * 64;
    const uint8_t* qh_sub = qh + sub * 32;
    const int8_t* sc_sub = sc + sub * 8;

    int8_t q_val;
    float scale_val;

    if (l_full < 32) {
        q_val = (int8_t)((ql_sub[l + 0] & 0xF) | (((qh_sub[l] >> 0) & 3) << 4)) - 32;
        scale_val = static_cast<float>(sc_sub[is + 0]);
    } else if (l_full < 64) {
        q_val = (int8_t)((ql_sub[l + 32] & 0xF) | (((qh_sub[l] >> 2) & 3) << 4)) - 32;
        scale_val = static_cast<float>(sc_sub[is + 2]);
    } else if (l_full < 96) {
        q_val = (int8_t)((ql_sub[l + 0] >> 4) | (((qh_sub[l] >> 4) & 3) << 4)) - 32;
        scale_val = static_cast<float>(sc_sub[is + 4]);
    } else {
        q_val = (int8_t)((ql_sub[l + 32] >> 4) | (((qh_sub[l] >> 6) & 3) << 4)) - 32;
        scale_val = static_cast<float>(sc_sub[is + 6]);
    }

    out[idx] = __float2half(d * scale_val * static_cast<float>(q_val));
}

void launch_dequant_q6_k_matrix_fp16(const void* q_data, void* out, int N, int K,
                                     cudaStream_t stream) {
    int threads = 256;
    dim3 blocks((K + threads - 1) / threads, N);
    dequant_q6_k_matrix_fp16_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const uint8_t*>(q_data), static_cast<__half*>(out), N, K);
}

// ---- Q2_K Matrix Dequantization ----
// Block layout: scales[16] + qs[64] + d(f16,2B) + dmin(f16,2B) = 84 bytes

__global__ void dequant_q2_k_matrix_kernel(const uint8_t* __restrict__ q_data,
                                           float* __restrict__ out, int N, int K) {
    const int QK_K = 256;
    const int Q2_K_BLOCK_SIZE = 84;
    int blocks_per_row = (K + QK_K - 1) / QK_K;

    // 2D grid: row = blockIdx.y, col = blockIdx.x*blockDim.x+tid.
    // Avoids int division by K (non-power-of-two, e.g. 2304) per element.
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= K || row >= N)
        return;
    int idx = row * K + col;

    int bi = col / QK_K;
    int j_in_block = col % QK_K;

    const uint8_t* row_ptr = q_data + (size_t)row * blocks_per_row * Q2_K_BLOCK_SIZE;
    const uint8_t* block_ptr = row_ptr + bi * Q2_K_BLOCK_SIZE;
    const uint8_t* scales = block_ptr;
    const uint8_t* q = block_ptr + 16;

    uint16_t d_bits, dmin_bits;
    memcpy(&d_bits, block_ptr + 80, 2);
    memcpy(&dmin_bits, block_ptr + 82, 2);
    float d = __half2float(reinterpret_cast<const __half&>(d_bits));
    float dmin = __half2float(reinterpret_cast<const __half&>(dmin_bits));

    int h = j_in_block / 128;
    int rem = j_in_block % 128;
    int sub = rem / 32;
    int l_sub = rem % 32;
    int shift = sub * 2;

    int is = h * 8 + sub * 2 + (l_sub / 16);
    uint8_t sc = scales[is];
    float dl = d * static_cast<float>(sc & 0xF);
    float ml = dmin * static_cast<float>(sc >> 4);

    int q_offset = h * 32 + l_sub;
    int q_val = (q[q_offset] >> shift) & 3;

    out[idx] = dl * static_cast<float>(q_val) - ml;
}

void launch_dequant_q2_k_matrix(const void* q_data, float* out, int N, int K, cudaStream_t stream) {
    int threads = 256;
    dim3 blocks((K + threads - 1) / threads, N);
    dequant_q2_k_matrix_kernel<<<blocks, threads, 0, stream>>>(static_cast<const uint8_t*>(q_data),
                                                               out, N, K);
}

// ============================================================================
// IQ1_S matrix dequantization for inkling2 MoE gate/up experts.
// 50 bytes / 64 elements: fp16 d + qs[32] + qh[8 x uint16].
// Grid table (2048 x uint64) uploaded to __constant__ memory once.
// ============================================================================
__constant__ uint64_t c_iq1s_grid[2048];
static bool iq1s_table_uploaded = false;
static void ensure_iq1s_table() {
    if (iq1s_table_uploaded)
        return;
    cudaMemcpyToSymbol(c_iq1s_grid, forge::ops::iq1s_grid, sizeof(forge::ops::iq1s_grid));
    iq1s_table_uploaded = true;
}

__global__ void dequant_iq1_s_matrix_kernel(const uint8_t* __restrict__ q_data,
                                            float* __restrict__ out, int N, int K) {
    const int QK_K = 256, BLK_BYTES = 50, DELTA_BITS = 8;
    int blocks_per_row = (K + QK_K - 1) / QK_K;
    // 2D grid: row = blockIdx.y, col = blockIdx.x*blockDim.x+tid.
    // Avoids int division by K (non-power-of-two, e.g. 2304) per element.
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= K || row >= N)
        return;
    int idx = row * K + col;
    int bi = col / QK_K, j = col % QK_K;
    const uint8_t* bp = q_data + (size_t)row * blocks_per_row * BLK_BYTES + bi * BLK_BYTES;
    uint16_t d_bits;
    memcpy(&d_bits, bp, 2);
    float d = __half2float(reinterpret_cast<const __half&>(d_bits));
    const uint8_t* qs = bp + 2;
    const uint16_t* qh = reinterpret_cast<const uint16_t*>(bp + 2 + 32);
    int sib = j >> 5;      // 0..7
    int l = (j >> 3) & 3;  // 0..3
    int sub = j & 7;       // 0..7 (8 values per grid)
    float dl = d * (2.f * (float)((qh[sib] >> 12) & 7) + 1.f);
    float delta = (qh[sib] & 0x8000) ? -0.125f : 0.125f;
    int grid = qs[4 * sib + l] | (((qh[sib] >> (3 * l)) & 7) << 8);
    uint64_t packed = c_iq1s_grid[grid];
    int8_t gv = (int8_t)((packed >> (8 * sub)) & 0xFF);
    out[idx] = dl * ((float)gv + delta);
}

void launch_dequant_iq1_s_matrix(const void* q_data, float* out, int N, int K,
                                 cudaStream_t stream) {
    ensure_iq1s_table();
    int threads = 256;
    dim3 blocks((K + threads - 1) / threads, N);
    dequant_iq1_s_matrix_kernel<<<blocks, threads, 0, stream>>>(static_cast<const uint8_t*>(q_data),
                                                                out, N, K);
}

// ============================================================================
// Q2_0 / NVFP4 matrix dequantization for inkling2 MoE down experts.
// Q2_0: 18 bytes / 64 elements = fp16 scale + 16 bytes 2-bit codes {-1,0,1,2}.
// NVFP4: 36 bytes / 64 elements = 4 UE4M3 scales + 32 bytes E2M1 nibbles.
// ============================================================================

__constant__ float c_kvalues_fp4[16] = {0.0f, 1.0f,  2.0f,  3.0f,  4.0f,  6.0f,  8.0f,  12.0f,
                                        0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f};

__device__ __forceinline__ float ue4m3_to_fp32_cuda(uint8_t x) {
    if (x == 0 || x == 0x7F)
        return 0.0f;
    int e = (x >> 3) & 0xF, m = x & 0x7;
    float raw = (e == 0) ? ldexpf((float)m, -9) : ldexpf(1.0f + (float)m / 8.0f, e - 7);
    return raw * 0.5f;
}

__global__ void dequant_q2_0_matrix_kernel(const uint8_t* __restrict__ q_data,
                                           float* __restrict__ out, int N, int K) {
    const int BLK = 64, BLK_BYTES = 18;
    int blocks_per_row = (K + BLK - 1) / BLK;
    // 2D grid: row = blockIdx.y, col = blockIdx.x*blockDim.x+tid.
    // Avoids int division by K (non-power-of-two, e.g. 2304) per element.
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= K || row >= N)
        return;
    int idx = row * K + col;
    int bi = col / BLK, j = col % BLK;
    const uint8_t* bp = q_data + (size_t)row * blocks_per_row * BLK_BYTES + bi * BLK_BYTES;
    uint16_t d_bits;
    memcpy(&d_bits, bp, 2);
    float d = __half2float(reinterpret_cast<const __half&>(d_bits));
    const uint8_t* qs = bp + 2;
    int code = (qs[j >> 2] >> ((j & 3) * 2)) & 3;
    out[idx] = (float)(code - 1) * d;
}

__global__ void dequant_nvfp4_matrix_kernel(const uint8_t* __restrict__ q_data,
                                            float* __restrict__ out, int N, int K) {
    const int BLK = 64, BLK_BYTES = 36;
    int blocks_per_row = (K + BLK - 1) / BLK;
    // 2D grid: row = blockIdx.y, col = blockIdx.x*blockDim.x+tid.
    // Avoids int division by K (non-power-of-two, e.g. 2304) per element.
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= K || row >= N)
        return;
    int idx = row * K + col;
    int bi = col / BLK, j = col % BLK;
    const uint8_t* bp = q_data + (size_t)row * blocks_per_row * BLK_BYTES + bi * BLK_BYTES;
    // 4 sub-blocks of 16 elements; sub-block s covers cols [s*16, s*16+16)
    int s = j >> 4;   // 0..3
    int jj = j & 15;  // 0..15 within sub-block
    float d = ue4m3_to_fp32_cuda(bp[s]);
    // qs packed: byte q holds elements (s*8+q) low nibble and (s*8+q+8) high nibble
    int qbyte = jj & 7;
    uint8_t qv = bp[4 + s * 8 + qbyte];
    uint8_t nib = (jj < 8) ? (qv & 0xF) : (qv >> 4);
    out[idx] = d * c_kvalues_fp4[nib];
}

__global__ void dequant_tq1_0_matrix_kernel(const uint8_t* __restrict__ q_data,
                                            float* __restrict__ out, int N, int K) {
    const int BLK = 256, BLK_BYTES = 54;
    const int kPow3[6] = {1, 3, 9, 27, 81, 243};
    const int blocks_per_row = (K + BLK - 1) / BLK;
    const int row = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= K || row >= N)
        return;
    const int bi = col / BLK, j = col % BLK;
    const uint8_t* bp = q_data + (size_t)row * blocks_per_row * BLK_BYTES + bi * BLK_BYTES;
    uint16_t d_bits;
    memcpy(&d_bits, bp + 52, sizeof(d_bits));
    const float d = __half2float(reinterpret_cast<const __half&>(d_bits));

    int byte, level;
    if (j < 160) {
        byte = j % 32;
        level = j / 32;
    } else if (j < 240) {
        const int r = j - 160;
        byte = 32 + r % 16;
        level = r / 16;
    } else {
        const int r = j - 240;
        byte = 48 + r % 4;
        level = r / 4;
    }
    const uint8_t q = static_cast<uint8_t>(static_cast<int>(bp[byte]) * kPow3[level]);
    const int trit = static_cast<int>((static_cast<uint16_t>(q) * 3u) >> 8) - 1;
    out[(size_t)row * K + col] = d * static_cast<float>(trit);
}

void launch_dequant_tq1_0_matrix(const void* q_data, float* out, int N, int K,
                                 cudaStream_t stream) {
    int threads = 256;
    dim3 blocks((K + threads - 1) / threads, N);
    dequant_tq1_0_matrix_kernel<<<blocks, threads, 0, stream>>>(static_cast<const uint8_t*>(q_data),
                                                                out, N, K);
}

void launch_dequant_q2_0_matrix(const void* q_data, float* out, int N, int K, cudaStream_t stream) {
    int threads = 256;
    dim3 blocks((K + threads - 1) / threads, N);
    dequant_q2_0_matrix_kernel<<<blocks, threads, 0, stream>>>(static_cast<const uint8_t*>(q_data),
                                                               out, N, K);
}

void launch_dequant_nvfp4_matrix(const void* q_data, float* out, int N, int K,
                                 cudaStream_t stream) {
    int threads = 256;
    dim3 blocks((K + threads - 1) / threads, N);
    dequant_nvfp4_matrix_kernel<<<blocks, threads, 0, stream>>>(static_cast<const uint8_t*>(q_data),
                                                                out, N, K);
}

// ---- Q3_K Matrix Dequantization ----
// Block layout: hmask[32] + qs[64] + scales[12] + d(f16,2B) = 110 bytes

__global__ void dequant_q3_k_matrix_kernel(const uint8_t* __restrict__ q_data,
                                           float* __restrict__ out, int N, int K) {
    const int QK_K = 256;
    const int Q3_K_BLOCK_SIZE = 110;
    int blocks_per_row = (K + QK_K - 1) / QK_K;

    // 2D grid: row = blockIdx.y, col = blockIdx.x*blockDim.x+tid.
    // Avoids int division by K (non-power-of-two, e.g. 2304) per element.
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= K || row >= N)
        return;
    int idx = row * K + col;

    int bi = col / QK_K;
    int j_in_block = col % QK_K;

    const uint8_t* row_ptr = q_data + (size_t)row * blocks_per_row * Q3_K_BLOCK_SIZE;
    const uint8_t* block_ptr = row_ptr + bi * Q3_K_BLOCK_SIZE;
    const uint8_t* hm = block_ptr;
    const uint8_t* q = block_ptr + 32;
    const uint8_t* scales_raw = block_ptr + 96;

    uint16_t d_bits;
    memcpy(&d_bits, block_ptr + 108, 2);
    float d_all = __half2float(reinterpret_cast<const __half&>(d_bits));

    int h = j_in_block / 128;
    int rem = j_in_block % 128;
    int sub = rem / 32;
    int l_sub = rem % 32;
    int shift = sub * 2;

    int bit_pos = h * 4 + sub;
    uint8_t hm_bit = (hm[l_sub] >> bit_pos) & 1;

    int q_offset = h * 32 + l_sub;
    int q_val = (q[q_offset] >> shift) & 3;
    int q_adj = q_val - (hm_bit ? 0 : 4);

    int is = h * 8 + sub * 2 + (l_sub / 16);

    int8_t unpacked[16];
    q3_k_unpack_scales(scales_raw, unpacked);
    float dl = d_all * static_cast<float>(unpacked[is] - 32);

    out[idx] = dl * static_cast<float>(q_adj);
}

void launch_dequant_q3_k_matrix(const void* q_data, float* out, int N, int K, cudaStream_t stream) {
    int threads = 256;
    dim3 blocks((K + threads - 1) / threads, N);
    dequant_q3_k_matrix_kernel<<<blocks, threads, 0, stream>>>(static_cast<const uint8_t*>(q_data),
                                                               out, N, K);
}

// ---- Q3_K → FP16 Matrix Dequantization ----
// Same block walk as dequant_q3_k_matrix_kernel, only the store differs, so
// the FP16-whole-matrix GEMM path (launch_cublas_gemm_quant_fp16) can also
// serve Q3_K weights.
//
// Not auto-selected: the resulting route measured 3.2x slower than the SIMT
// dp4a MMQ kernel on RTX 4050 (573-token prefill: 8687 ms vs 2700 ms) because
// this path re-dequantizes the whole weight matrix on every call. See
// tensorcore_eligible() in kernel_selector.cpp.

__global__ void dequant_q3_k_matrix_fp16_kernel(const uint8_t* __restrict__ q_data,
                                                __half* __restrict__ out, int N, int K) {
    const int QK_K = 256;
    const int Q3_K_BLOCK_SIZE = 110;
    int blocks_per_row = (K + QK_K - 1) / QK_K;

    // 2D grid: row = blockIdx.y, col = blockIdx.x*blockDim.x+tid.
    // Avoids int division by K (non-power-of-two, e.g. 2304) per element.
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= K || row >= N)
        return;
    int idx = row * K + col;

    int bi = col / QK_K;
    int j_in_block = col % QK_K;

    const uint8_t* row_ptr = q_data + (size_t)row * blocks_per_row * Q3_K_BLOCK_SIZE;
    const uint8_t* block_ptr = row_ptr + bi * Q3_K_BLOCK_SIZE;
    const uint8_t* hm = block_ptr;
    const uint8_t* q = block_ptr + 32;
    const uint8_t* scales_raw = block_ptr + 96;

    uint16_t d_bits;
    memcpy(&d_bits, block_ptr + 108, 2);
    float d_all = __half2float(reinterpret_cast<const __half&>(d_bits));

    int h = j_in_block / 128;
    int rem = j_in_block % 128;
    int sub = rem / 32;
    int l_sub = rem % 32;
    int shift = sub * 2;

    int bit_pos = h * 4 + sub;
    uint8_t hm_bit = (hm[l_sub] >> bit_pos) & 1;

    int q_offset = h * 32 + l_sub;
    int q_val = (q[q_offset] >> shift) & 3;
    int q_adj = q_val - (hm_bit ? 0 : 4);

    int is = h * 8 + sub * 2 + (l_sub / 16);

    int8_t unpacked[16];
    q3_k_unpack_scales(scales_raw, unpacked);
    float dl = d_all * static_cast<float>(unpacked[is] - 32);

    out[idx] = __float2half(dl * static_cast<float>(q_adj));
}

void launch_dequant_q3_k_matrix_fp16(const void* q_data, void* out, int N, int K,
                                     cudaStream_t stream) {
    int threads = 256;
    dim3 blocks((K + threads - 1) / threads, N);
    dequant_q3_k_matrix_fp16_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const uint8_t*>(q_data), static_cast<__half*>(out), N, K);
}

// ---- Q5_0 Matrix Dequantization ----
// Block layout: d[2](fp16) + qh[4](uint32) + qs[16](nibble) = 22 bytes / 32 elements

__global__ void dequant_q5_0_matrix_kernel(const uint8_t* __restrict__ q_data,
                                           float* __restrict__ out, int N, int K) {
    const int Q5_0_BLOCK_SIZE = 22;
    const int BLOCK_ELEMS = 32;
    int num_blocks_row = (K + BLOCK_ELEMS - 1) / BLOCK_ELEMS;

    // 2D grid: row = blockIdx.y, col = blockIdx.x*blockDim.x+tid.
    // Avoids int division by K (non-power-of-two, e.g. 2304) per element.
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= K || row >= N)
        return;
    int idx = row * K + col;

    int bi = col / BLOCK_ELEMS;
    int j = col % BLOCK_ELEMS;

    const uint8_t* row_ptr = q_data + (size_t)row * num_blocks_row * Q5_0_BLOCK_SIZE;
    const uint8_t* block_ptr = row_ptr + bi * Q5_0_BLOCK_SIZE;

    uint16_t d_bits;
    memcpy(&d_bits, block_ptr, sizeof(uint16_t));
    float d = __half2float(reinterpret_cast<const __half&>(d_bits));

    uint32_t qh;
    memcpy(&qh, block_ptr + 2, 4);
    const uint8_t* qs = block_ptr + 6;

    int q_val;
    if (j < 16) {
        uint8_t xh = ((qh >> j) << 4) & 0x10;
        q_val = ((qs[j] & 0x0F) | xh) - 16;
    } else {
        uint8_t xh = (qh >> (j - 16 + 12)) & 0x10;
        q_val = ((qs[j - 16] >> 4) | xh) - 16;
    }

    out[idx] = static_cast<float>(q_val) * d;
}

void launch_dequant_q5_0_matrix(const void* q_data, float* out, int N, int K, cudaStream_t stream) {
    int threads = 256;
    dim3 blocks((K + threads - 1) / threads, N);
    dequant_q5_0_matrix_kernel<<<blocks, threads, 0, stream>>>(static_cast<const uint8_t*>(q_data),
                                                               out, N, K);
}

// ---- Q5_1 Matrix Dequantization ----
// Block layout: d[2](fp16) + m[2](fp16) + qh[4](uint32) + qs[16](nibble) = 24 bytes / 32 elements

__global__ void dequant_q5_1_matrix_kernel(const uint8_t* __restrict__ q_data,
                                           float* __restrict__ out, int N, int K) {
    const int Q5_1_BLOCK_SIZE = 24;
    const int BLOCK_ELEMS = 32;
    int num_blocks_row = (K + BLOCK_ELEMS - 1) / BLOCK_ELEMS;

    // 2D grid: row = blockIdx.y, col = blockIdx.x*blockDim.x+tid.
    // Avoids int division by K (non-power-of-two, e.g. 2304) per element.
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= K || row >= N)
        return;
    int idx = row * K + col;

    int bi = col / BLOCK_ELEMS;
    int j = col % BLOCK_ELEMS;

    const uint8_t* row_ptr = q_data + (size_t)row * num_blocks_row * Q5_1_BLOCK_SIZE;
    const uint8_t* block_ptr = row_ptr + bi * Q5_1_BLOCK_SIZE;

    uint16_t d_bits, m_bits;
    memcpy(&d_bits, block_ptr, sizeof(uint16_t));
    memcpy(&m_bits, block_ptr + 2, sizeof(uint16_t));
    float d = __half2float(reinterpret_cast<const __half&>(d_bits));
    float m = __half2float(reinterpret_cast<const __half&>(m_bits));

    uint32_t qh;
    memcpy(&qh, block_ptr + 4, 4);
    const uint8_t* qs = block_ptr + 8;

    int q_val;
    if (j < 16) {
        uint8_t xh = ((qh >> j) << 4) & 0x10;
        q_val = (qs[j] & 0x0F) | xh;
    } else {
        uint8_t xh = (qh >> (j - 16 + 12)) & 0x10;
        q_val = (qs[j - 16] >> 4) | xh;
    }

    out[idx] = static_cast<float>(q_val) * d + m;
}

void launch_dequant_q5_1_matrix(const void* q_data, float* out, int N, int K, cudaStream_t stream) {
    int threads = 256;
    dim3 blocks((K + threads - 1) / threads, N);
    dequant_q5_1_matrix_kernel<<<blocks, threads, 0, stream>>>(static_cast<const uint8_t*>(q_data),
                                                               out, N, K);
}

// ---- Q4_0 Quantization ----

__global__ void quantize_q4_0_kernel(const float* data, uint8_t* q_data, int n) {
    int block_idx = blockIdx.x;
    int block_size = 32;
    int total_blocks = (n + block_size - 1) / block_size;
    if (block_idx >= total_blocks)
        return;

    int start = block_idx * block_size;
    int end = min(start + block_size, n);

    float amax = 0.0f;
    float max_val = 0.0f;
    for (int i = start; i < end; ++i) {
        if (amax < fabsf(data[i])) {
            amax = fabsf(data[i]);
            max_val = data[i];
        }
    }
    float d = max_val / -8.0f;
    if (d == 0.0f)
        d = -1.0f;
    float id = 1.0f / d;

    const int Q4_0_BLOCK_SIZE = 18;
    uint8_t* block_ptr = q_data + block_idx * Q4_0_BLOCK_SIZE;
    {
        __half scale_half = __float2half(d);
        uint16_t s;
        memcpy(&s, &scale_half, sizeof(uint16_t));
        *reinterpret_cast<uint16_t*>(block_ptr) = s;
    }
    uint8_t* qs = block_ptr + 2;

    for (int i = 0; i < 16; ++i) {
        int idx0 = start + i;
        int idx1 = start + i + 16;

        float x0 = (idx0 < end) ? data[idx0] * id : 0.0f;
        float x1 = (idx1 < end) ? data[idx1] * id : 0.0f;

        uint8_t xi0 = min(15, max(0, (int)(x0 + 8.5f)));
        uint8_t xi1 = min(15, max(0, (int)(x1 + 8.5f)));

        qs[i] = (xi0 & 0x0F) | ((xi1 & 0x0F) << 4);
    }
}

void launch_quantize_q4_0(const float* data, void* q_data, int n, cudaStream_t stream) {
    int total_blocks = (n + 31) / 32;
    quantize_q4_0_kernel<<<total_blocks, 1, 0, stream>>>(data, static_cast<uint8_t*>(q_data), n);
}

// ---- Q4_0 Matrix Quantization (row-by-row) ----

__global__ void quantize_q4_0_matrix_kernel(const float* __restrict__ data,
                                            uint8_t* __restrict__ q_data, int num_rows,
                                            int row_len) {
    const int Q4_0_BLOCK_SIZE = 18;
    const int BLOCK_ELEMS = 32;
    int num_blocks_row = (row_len + BLOCK_ELEMS - 1) / BLOCK_ELEMS;

    int row = blockIdx.x;
    if (row >= num_rows)
        return;

    const float* row_data = data + row * row_len;
    uint8_t* row_q = q_data + row * num_blocks_row * Q4_0_BLOCK_SIZE;

    for (int bi = threadIdx.x; bi < num_blocks_row; bi += blockDim.x) {
        int start = bi * BLOCK_ELEMS;
        int end = min(start + BLOCK_ELEMS, row_len);

        float amax = 0.0f;
        for (int i = start; i < end; ++i) {
            amax = fmaxf(amax, fabsf(row_data[i]));
        }
        float d = amax / -8.0f;
        if (d == 0.0f)
            d = -1.0f;
        float id = 1.0f / d;

        uint8_t* block_ptr = row_q + bi * Q4_0_BLOCK_SIZE;
        {
            __half scale_half = __float2half(d);
            uint16_t s;
            memcpy(&s, &scale_half, sizeof(uint16_t));
            *reinterpret_cast<uint16_t*>(block_ptr) = s;
        }
        uint8_t* qs = block_ptr + 2;

        for (int i = 0; i < 16; ++i) {
            int idx0 = start + i;
            int idx1 = start + i + 16;

            float x0 = (idx0 < end) ? row_data[idx0] * id : 0.0f;
            float x1 = (idx1 < end) ? row_data[idx1] * id : 0.0f;

            uint8_t xi0 = min(15, max(0, (int)(x0 + 8.5f)));
            uint8_t xi1 = min(15, max(0, (int)(x1 + 8.5f)));

            qs[i] = (xi0 & 0x0F) | ((xi1 & 0x0F) << 4);
        }
    }
}

void launch_quantize_q4_0_matrix(const float* data, void* q_data, int num_rows, int row_len,
                                 cudaStream_t stream) {
    int threads = 256;
    quantize_q4_0_matrix_kernel<<<num_rows, threads, 0, stream>>>(
        data, static_cast<uint8_t*>(q_data), num_rows, row_len);
}

// ---- Q4_0 Matrix Dequantization to strided rows ----

__global__ void dequant_q4_0_matrix_to_rows_kernel(const uint8_t* __restrict__ q_data,
                                                   float* __restrict__ out, int num_rows,
                                                   int row_len, int stride, int start_row) {
    const int Q4_0_BLOCK_SIZE = 18;
    const int BLOCK_ELEMS = 32;
    int num_blocks_row = (row_len + BLOCK_ELEMS - 1) / BLOCK_ELEMS;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_rows * row_len;
    if (idx >= total)
        return;

    int row = idx / row_len;
    int col = idx % row_len;

    int bi = col / BLOCK_ELEMS;
    int j = col % BLOCK_ELEMS;

    const uint8_t* row_ptr = q_data + row * num_blocks_row * Q4_0_BLOCK_SIZE;
    const uint8_t* block_ptr = row_ptr + bi * Q4_0_BLOCK_SIZE;

    uint16_t scale_bits;
    memcpy(&scale_bits, block_ptr, sizeof(uint16_t));
    float scale = __half2float(reinterpret_cast<const __half&>(scale_bits));

    const uint8_t* qs = block_ptr + sizeof(uint16_t);
    int val = q4_unpack(qs, j);

    out[(start_row + row) * stride + col] = static_cast<float>(val) * scale;
}

void launch_dequant_q4_0_matrix_to_rows(const void* q_data, float* out, int num_rows, int row_len,
                                        int stride, int start_row, cudaStream_t stream) {
    int total = num_rows * row_len;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    dequant_q4_0_matrix_to_rows_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const uint8_t*>(q_data), out, num_rows, row_len, stride, start_row);
}

// ---- Q4_0 KV Cache dequantization ----

__global__ void dequant_q4_0_kv_kernel(const uint8_t* q_key, const uint8_t* q_value, float* key_out,
                                       float* value_out, int seq_len, int kv_dim, int filled) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seq_len * kv_dim;
    if (idx >= total)
        return;

    int block_idx = idx / 32;
    int within_block = idx % 32;

    const int Q4_0_BLOCK_SIZE = 18;

    auto dequant_val = [&](const uint8_t* q_data) -> float {
        const uint8_t* block_ptr = q_data + block_idx * Q4_0_BLOCK_SIZE;
        uint16_t scale_bits;
        memcpy(&scale_bits, block_ptr, sizeof(uint16_t));
        float scale = __half2float(reinterpret_cast<const __half&>(scale_bits));
        const uint8_t* qs = block_ptr + sizeof(uint16_t);
        int val = q4_unpack(qs, within_block);
        return static_cast<float>(val) * scale;
    };

    key_out[filled * kv_dim + idx] = dequant_val(q_key);
    value_out[filled * kv_dim + idx] = dequant_val(q_value);
}

void launch_dequant_q4_0_kv(const void* q_key, const void* q_value, float* key_out,
                            float* value_out, int seq_len, int kv_dim, int filled,
                            cudaStream_t stream) {
    int total = seq_len * kv_dim;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    dequant_q4_0_kv_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const uint8_t*>(q_key), static_cast<const uint8_t*>(q_value), key_out,
        value_out, seq_len, kv_dim, filled);
}

// ---- Argmax ----

__global__ void argmax_reduce_kernel(const float* data, int32_t* block_out_idx, int n) {
    extern __shared__ char smem[];
    float* s_v = reinterpret_cast<float*>(smem);
    int32_t* s_i = reinterpret_cast<int32_t*>(smem + blockDim.x * sizeof(float));

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;

    s_v[tid] = -1e30f;
    s_i[tid] = 0;

    for (int i = gid; i < n; i += blockDim.x * gridDim.x) {
        if (data[i] > s_v[tid]) {
            s_v[tid] = data[i];
            s_i[tid] = i;
        }
    }
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s && s_v[tid + s] > s_v[tid]) {
            s_v[tid] = s_v[tid + s];
            s_i[tid] = s_i[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        block_out_idx[blockIdx.x] = s_i[0];
    }
}

__global__ void argmax_final_kernel(const float* data, const int32_t* block_out_idx,
                                    int32_t* final_idx, int num_blocks) {
    float best_val = -1e30f;
    int32_t best_idx = 0;
    for (int i = 0; i < num_blocks; ++i) {
        int32_t idx = block_out_idx[i];
        if (data[idx] > best_val) {
            best_val = data[idx];
            best_idx = idx;
        }
    }
    *final_idx = best_idx;
}

void launch_argmax(const float* data, int32_t* out_idx, int n, cudaStream_t stream) {
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    if (blocks > 64)
        blocks = 64;
    size_t shared_mem = threads * sizeof(float) + threads * sizeof(int32_t);
    argmax_reduce_kernel<<<blocks, threads, shared_mem, stream>>>(data, out_idx, n);
    argmax_final_kernel<<<1, 1, 0, stream>>>(data, out_idx, out_idx, blocks);
}

void launch_cublas_sgemm(const float* A, const float* B, float* C, int M, int K, int N, bool transB,
                         cudaStream_t stream) {
    stream = ::forge::cuda::route(stream);  // CUDA Graph capture routing
#if FORGE_USE_CUBLAS
    cublasHandle_t handle = get_cublas_handle(stream);

    const float alpha = 1.0f;
    const float beta = 0.0f;

    cublasOperation_t opB = transB ? CUBLAS_OP_T : CUBLAS_OP_N;

    cublasGemmEx(handle, opB, CUBLAS_OP_N, N, M, K, &alpha, B, transB ? CUDA_R_32F : CUDA_R_32F,
                 transB ? K : N, A, CUDA_R_32F, K, &beta, C, CUDA_R_32F, N, CUDA_R_32F,
                 CUBLAS_GEMM_DEFAULT_TENSOR_OP);
#else
    launch_gemm_tiled(A, B, C, M, N, K, transB, stream);
#endif
}

// ---- cuBLAS FP16 × FP16 → FP32 GEMM ----
// A: [M, K] FP32 (converted to FP16 internally), B: [N, K] FP16 (transposed),
// C: [M, N] FP32. cublasGemmEx requires Atype == Btype, so A must be converted;
// accumulation still happens in FP32 (CUBLAS_COMPUTE_32F).
void launch_cublas_gemm_fp16_fp32(const float* A, const void* B, float* C, int M, int K, int N,
                                  bool transB, cudaStream_t stream) {
    stream = ::forge::cuda::route(stream);  // CUDA Graph capture routing
#if FORGE_USE_CUBLAS
    cublasHandle_t handle = get_cublas_handle(stream);

    // Dedicated buffer for the FP16 copy of A: the shared scratch pool is used by
    // other decode kernels, so keep this one private to avoid aliasing.
    static void* a_fp16 = nullptr;
    static size_t a_fp16_capacity = 0;
    size_t a_bytes = (size_t)M * K * sizeof(__half);
    if (a_bytes > a_fp16_capacity) {
        if (a_fp16)
            cudaFree(a_fp16);
        cudaMalloc(&a_fp16, a_bytes);
        a_fp16_capacity = a_bytes;
    }
    launch_quantize_f16_matrix(A, a_fp16, M, K, stream);

    const float alpha = 1.0f;
    const float beta = 0.0f;

    cublasOperation_t opB = transB ? CUBLAS_OP_T : CUBLAS_OP_N;

    cublasGemmEx(handle, opB, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_16F, transB ? K : N, a_fp16,
                 CUDA_R_16F, K, &beta, C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F,
                 CUBLAS_GEMM_DEFAULT_TENSOR_OP);
#else
    (void)A;
    (void)B;
    (void)C;
    (void)M;
    (void)K;
    (void)N;
    (void)transB;
    (void)stream;
#endif
}

// ---- Phase 6-A-5: native FP16 × FP16 → FP16 GEMM ----
// A / B / C are all __half. Storage is FP16; accumulation runs in FP32
// (CUBLAS_COMPUTE_32F) on Tensor Cores, then the result is rounded back to FP16
// for storage. This is the "native FP16 execution" matmul the runtime needs: an
// FP16 weight that already lives as Tensor::FP16 flows straight into cuBLAS with
// no FP32 detour (unlike launch_cublas_gemm_quant_fp16, which starts from a
// quantized weight, or launch_cublas_gemm_fp16_fp32, which produces FP32 output).
void launch_cublas_gemm_fp16_acc16(const __half* A, const __half* B, __half* C, int M, int K,
                                   int N, bool transB, cudaStream_t stream) {
    stream = ::forge::cuda::route(stream);
#if FORGE_USE_CUBLAS
    cublasHandle_t handle = get_cublas_handle(stream);
    const __half alpha = 1.0f, beta = 0.0f;
    cublasOperation_t opB = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasGemmEx(handle, opB, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_16F, transB ? K : N, A,
                 CUDA_R_16F, K, &beta, C, CUDA_R_16F, N, CUBLAS_COMPUTE_16F,
                 CUBLAS_GEMM_DEFAULT_TENSOR_OP);
#else
    (void)A; (void)B; (void)C; (void)M; (void)K; (void)N; (void)transB; (void)stream;
#endif
}

void launch_cublas_gemm_fp16(const __half* A, const __half* B, __half* C, int M, int K, int N,
                             bool transB, cudaStream_t stream) {
    stream = ::forge::cuda::route(stream);  // CUDA Graph capture routing
#if FORGE_USE_CUBLAS
    cublasHandle_t handle = get_cublas_handle(stream);

    const float alpha = 1.0f;
    const float beta = 0.0f;

    cublasOperation_t opB = transB ? CUBLAS_OP_T : CUBLAS_OP_N;

    cublasGemmEx(handle, opB, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_16F, transB ? K : N, A,
                 CUDA_R_16F, K, &beta, C, CUDA_R_16F, N, CUBLAS_COMPUTE_32F,
                 CUBLAS_GEMM_DEFAULT_TENSOR_OP);
#else
    (void)A;
    (void)B;
    (void)C;
    (void)M;
    (void)K;
    (void)N;
    (void)transB;
    (void)stream;
#endif
}

// ---- BF16 x BF16 -> FP32 GEMM (Tensor Cores) ----
// The mixed-precision companion to launch_cublas_gemm_bf16 (which needs an
// all-BF16 chain). A weight stored natively as BF16 -- the GGUF loader no longer
// expands it to FP32 -- meets FP32 activations everywhere in the current compute
// path, so the activation is narrowed into a small grow-only scratch (M*K
// elements, a few KB at decode shapes) and the product accumulates in FP32.
//
// Without this, that combination falls through to launch_cublas_sgemm: an FP32
// SIMT GEMM with no Tensor Core involvement.
void launch_cublas_gemm_bf16_fp32(const float* A, const void* B, float* C, int M, int K, int N,
                                  bool transB, cudaStream_t stream) {
    stream = ::forge::cuda::route(stream);  // CUDA Graph capture routing
#if FORGE_USE_CUBLAS
    cublasHandle_t handle = get_cublas_handle(stream);

    // Private grow-only buffer for the BF16 copy of A: the shared scratch pool is
    // used by other decode kernels, so keep this one private to avoid aliasing.
    static void* a_bf16 = nullptr;
    static size_t a_bf16_capacity = 0;
    size_t a_bytes = (size_t)M * K * sizeof(uint16_t);
    if (a_bytes > a_bf16_capacity) {
        if (a_bf16)
            cudaFree(a_bf16);
        cudaMalloc(&a_bf16, a_bytes);
        a_bf16_capacity = a_bytes;
    }
    launch_cast_bf16_matrix(A, a_bf16, M, K, stream);

    const float alpha = 1.0f;
    const float beta = 0.0f;

    cublasOperation_t opB = transB ? CUBLAS_OP_T : CUBLAS_OP_N;

    cublasGemmEx(handle, opB, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_16BF, transB ? K : N, a_bf16,
                 CUDA_R_16BF, K, &beta, C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F,
                 CUBLAS_GEMM_DEFAULT_TENSOR_OP);
#else
    (void)A;
    (void)B;
    (void)C;
    (void)M;
    (void)K;
    (void)N;
    (void)transB;
    (void)stream;
#endif
}

// ---- Phase 6-B-4: native BF16 x BF16 -> BF16 GEMM ----
// A / B / C are all __nv_bfloat16. Storage is BF16; accumulation runs in FP32
// (CUBLAS_COMPUTE_32F) on Tensor Cores, then the result is rounded back to BF16
// for storage. Line-by-line mirror of launch_cublas_gemm_fp16 above -- the only
// difference is CUDA_R_16F -> CUDA_R_16BF. A BF16 weight that already lives as
// Tensor::BF16 flows straight into cuBLAS with no FP32 detour.
void launch_cublas_gemm_bf16(const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C,
                             int M, int K, int N, bool transB, cudaStream_t stream) {
    stream = ::forge::cuda::route(stream);  // CUDA Graph capture routing
#if FORGE_USE_CUBLAS
    cublasHandle_t handle = get_cublas_handle(stream);

    const float alpha = 1.0f;
    const float beta = 0.0f;

    cublasOperation_t opB = transB ? CUBLAS_OP_T : CUBLAS_OP_N;

    cublasGemmEx(handle, opB, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_16BF, transB ? K : N, A,
                 CUDA_R_16BF, K, &beta, C, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F,
                 CUBLAS_GEMM_DEFAULT_TENSOR_OP);
#else
    (void)A;
    (void)B;
    (void)C;
    (void)M;
    (void)K;
    (void)N;
    (void)transB;
    (void)stream;
#endif
}

// ---- Phase 6-C / P1: per-weight FP16 dequant cache (defined below) ----
// Keyed by the constant weight pointer; the dequantized FP16 matrix is
// computed once and reused by every later call. Capped by
// FORGE_DEQUANT_CACHE_MB (default 1024); LRU-evicted with cudaFreeAsync. If the
// working set cannot fit the budget the cache returns nullptr and the caller
// falls back to transient scratch.
void* dequant_cache_acquire(DataType dt, const void* key, int N, int K, cudaStream_t stream);
void* dequant_scratch(size_t b_bytes);

// ---- Phase 3: quantized B [N,K] → FP16 + cuBLAS TensorCore GEMM ----
// Dequantizes the whole weight matrix into FP16 and runs the FP16 × FP16 →
// FP32 GEMM on Tensor Cores. The FP16 matrix is now cached per weight pointer
// (see the cache below): constant model weights were being dequantized on
// every call — the lm_head alone (N=151936, K=2560 → 778 MB fp16) cost a 15x
// gap versus MMQ because it was re-dequantized on every decode step. The cache
// computes each weight's FP16 form once and reuses it.
bool launch_cublas_gemm_quant_fp16(DataType dt, const float* A, const void* B_q, float* C, int M,
                                   int K, int N, bool transB, cudaStream_t stream) {
    stream = ::forge::cuda::route(stream);  // CUDA Graph capture routing
#if FORGE_USE_CUBLAS
    switch (dt) {
    case DataType::Q4_0:
    case DataType::Q4_1:  // Q4_1 FP16 dequant (e.g. Qwen2.5-7B Q4_0 ffn_down)
    case DataType::Q4_K:
    case DataType::Q6_K:
    case DataType::Q8_0:
    case DataType::Q5_K:  // Phase 5-B: FP16 whole-matrix dequant added
    case DataType::Q3_K:  // Phase 5-D: FP16 whole-matrix dequant added
        break;
    default:
        return false;
    }

    // Resolve the FP16 weight buffer. While a CUDA graph is being captured we
    // must not use the cache: a captured graph owns every buffer reference, and
    // an evicted cached buffer would dangle under replay. The grow-only scratch
    // keeps the pre-cache graph behaviour. Otherwise reuse a cached dequant.
    void* b_fp16 = nullptr;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(stream, &cap) == cudaSuccess &&
                            cap == cudaStreamCaptureStatusActive);

    bool dequant_needed = false;
    if (!capturing) {
        b_fp16 = dequant_cache_acquire(dt, B_q, N, K, stream);
    }
    if (!b_fp16) {
        // Cache disabled / over budget / OOM: transient grow-only scratch.
        b_fp16 = dequant_scratch((size_t)N * K * sizeof(__half));
        if (!b_fp16)
            return false;
        dequant_needed = true;
    }

    if (dequant_needed) {
        switch (dt) {
        case DataType::Q4_0:
            launch_dequant_q4_0_matrix_fp16(B_q, b_fp16, N, K, stream);
            break;
        case DataType::Q4_1:
            launch_dequant_q4_1_matrix_fp16(B_q, b_fp16, N, K, stream);
            break;
        case DataType::Q4_K:
            launch_dequant_q4_k_matrix_fp16(B_q, b_fp16, N, K, stream);
            break;
        case DataType::Q6_K:
            launch_dequant_q6_k_matrix_fp16(B_q, b_fp16, N, K, stream);
            break;
        case DataType::Q5_K:
            launch_dequant_q5_k_matrix_fp16(B_q, b_fp16, N, K, stream);
            break;
        case DataType::Q8_0:
            launch_dequant_q8_0_matrix_fp16(B_q, b_fp16, N, K, stream);
            break;
        case DataType::Q3_K:
            launch_dequant_q3_k_matrix_fp16(B_q, b_fp16, N, K, stream);
            break;
        default:
            return false;  // unreachable (guarded above)
        }
    }
    launch_cublas_gemm_fp16_fp32(A, b_fp16, C, M, K, N, transB, stream);
    return true;
#else
    (void)dt;
    (void)A;
    (void)B_q;
    (void)C;
    (void)M;
    (void)K;
    (void)N;
    (void)transB;
    (void)stream;
    return false;
#endif
}

// ---- Merged Q4_0 FFN gate+up for prefill (M > 1) ----
// c holds [M, 2N] FP32: columns [0, N) = gate (w1), [N, 2N) = up (w3).
// out [M, N] = silu(gate) * up, matching ops::silu_multiply bitwise on the
// scalar FP32 path (same expf, same division).
__global__ void ffn_up_silu_interleaved_kernel(const float* __restrict__ c,
                                               float* __restrict__ out, int N) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (d >= N)
        return;
    const float* row = c + (size_t)m * 2 * N;
    const float g = row[d];
    const float u = row[N + d];
    out[(size_t)m * N + d] = (g / (1.0f + expf(-g))) * u;
}

__global__ void ffn_up_silu_interleaved_f16_kernel(const __half* __restrict__ c,
                                                   float* __restrict__ out, int N) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (d >= N)
        return;
    const __half* row = c + (size_t)m * 2 * N;
    const float g = __half2float(row[d]);
    const float u = __half2float(row[N + d]);
    out[(size_t)m * N + d] = (g / (1.0f + expf(-g))) * u;
}

bool launch_ffn_up_merged_q4_0(const float* A, const void* w1_q, const void* w3_q, float* out,
                               int M, int K, int N, cudaStream_t stream) {
    stream = ::forge::cuda::route(stream);
#if FORGE_USE_CUBLAS
    // FORGE_FFN_FP16_ACC: FP16 accumulate + FP16 output GEMM (Ada ~1.6x faster).
    static const char* acc_env = getenv("FORGE_FFN_FP16_ACC");
    static const bool acc16 = (acc_env && acc_env[0] && acc_env[0] != '0');
    // Grow-only private scratch (independent of dequant_scratch, which other
    // kernels reuse). B is [2N, K] FP16; C is [M, 2N] FP16 or FP32.
    static __half* b_fp16 = nullptr;
    static __half* c_fp16 = nullptr;
    static float* c_fp32 = nullptr;
    static __half* a_fp16 = nullptr;
    static size_t b_cap = 0, c_cap = 0, a_cap = 0;
    const size_t b_bytes = (size_t)2 * N * K * sizeof(__half);
    const size_t c_elems = (size_t)M * 2 * N;
    const size_t c_bytes = c_elems * (acc16 ? sizeof(__half) : sizeof(float));
    const size_t a_bytes = (size_t)M * K * sizeof(__half);
    if (b_bytes > b_cap) {
        if (b_fp16)
            cudaFree(b_fp16);
        if (cudaMalloc(&b_fp16, b_bytes) != cudaSuccess) {
            b_fp16 = nullptr;
            b_cap = 0;
            return false;
        }
        b_cap = b_bytes;
    }
    if (c_bytes > c_cap) {
        if (c_fp16)
            cudaFree(c_fp16);
        if (c_fp32)
            cudaFree(c_fp32);
        c_fp16 = nullptr;
        c_fp32 = nullptr;
        void* p = nullptr;
        if (cudaMalloc(&p, c_bytes) != cudaSuccess) {
            c_cap = 0;
            return false;
        }
        if (acc16)
            c_fp16 = static_cast<__half*>(p);
        else
            c_fp32 = static_cast<float*>(p);
        c_cap = c_bytes;
    }
    if (acc16 && a_bytes > a_cap) {
        if (a_fp16)
            cudaFree(a_fp16);
        if (cudaMalloc(&a_fp16, a_bytes) != cudaSuccess) {
            a_fp16 = nullptr;
            a_cap = 0;
            return false;
        }
        a_cap = a_bytes;
    }
    launch_dequant_q4_0_matrix_fp16(w1_q, b_fp16, N, K, stream);
    launch_dequant_q4_0_matrix_fp16(w3_q, b_fp16 + (size_t)N * K, N, K, stream);
    const int threads = 256;
    dim3 grid((N + threads - 1) / threads, M);
    if (acc16) {
        launch_quantize_f16_matrix(A, a_fp16, M, K, stream);
        launch_cublas_gemm_fp16_acc16(a_fp16, b_fp16, c_fp16, M, K, 2 * N, true, stream);
        ffn_up_silu_interleaved_f16_kernel<<<grid, threads, 0, stream>>>(c_fp16, out, N);
    } else {
        launch_cublas_gemm_fp16_fp32(A, b_fp16, c_fp32, M, K, 2 * N, true, stream);
        ffn_up_silu_interleaved_kernel<<<grid, threads, 0, stream>>>(c_fp32, out, N);
    }
    return true;
#else
    (void)A;
    (void)w1_q;
    (void)w3_q;
    (void)out;
    (void)M;
    (void)K;
    (void)N;
    (void)stream;
    return false;
#endif
}

__global__ void ffn_down_cast_f16_to_f32_kernel(const __half* __restrict__ in,
                                                float* __restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = __half2float(in[i]);
}

bool launch_ffn_down_fp16_acc16(const float* A, const void* w2_q, float* out, int M, int K, int N,
                                cudaStream_t stream) {
    stream = ::forge::cuda::route(stream);
#if FORGE_USE_CUBLAS
    static __half* a_fp16 = nullptr;
    static __half* b_fp16 = nullptr;
    static __half* c_fp16 = nullptr;
    static size_t a_cap = 0, b_cap = 0, c_cap = 0;
    const size_t a_bytes = (size_t)M * K * sizeof(__half);
    const size_t b_bytes = (size_t)N * K * sizeof(__half);
    const size_t c_bytes = (size_t)M * N * sizeof(__half);
    auto ensure = [](__half*& p, size_t need, size_t& cap) {
        if (need <= cap)
            return true;
        if (p)
            cudaFree(p);
        if (cudaMalloc(&p, need) != cudaSuccess) {
            p = nullptr;
            cap = 0;
            return false;
        }
        cap = need;
        return true;
    };
    if (!ensure(a_fp16, a_bytes, a_cap) || !ensure(b_fp16, b_bytes, b_cap) ||
        !ensure(c_fp16, c_bytes, c_cap))
        return false;
    launch_quantize_f16_matrix(A, a_fp16, M, K, stream);
    launch_dequant_q4_0_matrix_fp16(w2_q, b_fp16, N, K, stream);
    launch_cublas_gemm_fp16_acc16(a_fp16, b_fp16, c_fp16, M, K, N, true, stream);
    const size_t n = (size_t)M * N;
    const int threads = 256;
    ffn_down_cast_f16_to_f32_kernel<<<(int)((n + threads - 1) / threads), threads, 0, stream>>>(
        c_fp16, out, n);
    return true;
#else
    (void)A; (void)w2_q; (void)out; (void)M; (void)K; (void)N; (void)stream;
    return false;
#endif
}

// ---- Phase 6-C / P1: per-weight FP16 dequant cache ----
// Keyed by the constant weight pointer; the dequantized FP16 matrix is
// computed once and reused by every later call (next decode step, next forward,
// next prefill). Capped by FORGE_DEQUANT_CACHE_MB (default 1024); LRU-evicted
// with cudaFreeAsync so eviction never stalls the host. If the working set
// cannot fit the budget we return nullptr and the caller uses transient
// scratch instead of thrashing.
struct DequantCacheEntry {
    void* ptr = nullptr;
    size_t bytes = 0;
    uint64_t last_used = 0;
    int N = 0;
    int K = 0;
};

std::unordered_map<const void*, DequantCacheEntry> g_dequant_cache;
size_t g_dequant_cache_bytes = 0;
uint64_t g_dequant_cache_epoch = 0;
std::atomic<size_t> g_dequant_cache_budget{SIZE_MAX};  // resolved lazily from env/CLI
std::mutex g_dequant_cache_mu;

// CLI/env-controlled budget for the per-weight FP16 dequant cache, in MB.
// -1  = not set -> resolve from FORGE_DEQUANT_CACHE_MB env (default 1024).
//  0  = caching disabled (callers fall back to transient scratch).
//  >0 = explicit budget in MB.
static std::atomic<long> g_dequant_cache_mb_override(-1);
// Set when a user-facing surface (CLI/server option) pinned the budget, so the
// VRAM-aware resolver leaves that choice alone.
static std::atomic<bool> g_dequant_cache_budget_explicit{false};

void set_dequant_cache_budget_mb_explicit(long mb) {
    g_dequant_cache_budget_explicit.store(true, std::memory_order_relaxed);
    set_dequant_cache_budget_mb(mb);
}

bool dequant_cache_budget_is_explicit() {
    if (g_dequant_cache_budget_explicit.load(std::memory_order_relaxed))
        return true;
    const char* e = std::getenv("FORGE_DEQUANT_CACHE_MB");
    return e != nullptr;
}

void set_dequant_cache_budget_mb(long mb) {
    g_dequant_cache_mb_override.store(mb, std::memory_order_relaxed);
    // The byte budget is latched on first use, but the memory planner may
    // tighten it after that (adaptive dequant cache in the Q3_K execution
    // plan). Re-latch so the next read observes the new cap.
    g_dequant_cache_budget.store(SIZE_MAX, std::memory_order_relaxed);
}

long dequant_cache_budget_mb() {
    long o = g_dequant_cache_mb_override.load(std::memory_order_relaxed);
    if (o >= 0)
        return o;
    const char* e = std::getenv("FORGE_DEQUANT_CACHE_MB");
    return e ? std::atol(e) : 1024L;
}

size_t dequant_cache_budget_bytes() {
    size_t b = g_dequant_cache_budget.load(std::memory_order_relaxed);
    if (b == SIZE_MAX) {
        long mb = dequant_cache_budget_mb();
        b = (mb <= 0) ? 0 : static_cast<size_t>(mb) * 1024 * 1024;
        g_dequant_cache_budget.store(b, std::memory_order_relaxed);
    }
    return b;
}

// ---- VRAM-aware dispatch accounting ----
// Largest single weight's FP16 dequant footprint (grow-only scratch peak) and the
// total FP16 dequant of all CUDA quantized weights. Set once by the engine after
// loading weights; dequant_required_bytes() combines them with the cache budget.
size_t g_dequant_scratch_peak = 0;
size_t g_dequant_total_fp16 = 0;

void set_dequant_scratch_peak_bytes(size_t bytes) {
    g_dequant_scratch_peak = bytes;
}
size_t dequant_scratch_peak_bytes() {
    return g_dequant_scratch_peak;
}
void set_dequant_total_fp16_bytes(size_t bytes) {
    g_dequant_total_fp16 = bytes;
}
size_t dequant_total_fp16_bytes() {
    return g_dequant_total_fp16;
}
size_t dequant_required_bytes() {
    // The cache can hold at most the whole-model FP16 dequant; beyond that it is
    // bounded by its own budget cap. The working set is that cache contribution
    // plus the single-weight scratch peak.
    const size_t cache_part = (g_dequant_total_fp16 < dequant_cache_budget_bytes())
                                  ? g_dequant_total_fp16
                                  : dequant_cache_budget_bytes();
    return cache_part + g_dequant_scratch_peak;
}

// Resolve the dequant cache budget from *measured* free VRAM, once the weights
// and the KV cache are both resident.
//
// The cache is deliberately all-or-nothing. A partial budget is the worst of
// both worlds: it pays the full VRAM cost of caching while still evicting and
// re-dequantizing, because the working set cannot fit. Measured on an RTX 4050
// (6 GB, LFM2.5-2.6B Q8_0, ~5.2 GB FP16 working set), prefill of a 3368-token
// prompt cost 2993 ms with no cache, 3480 ms at a 256 MB budget, and 14419 ms
// at the 1024 MB default -- and because the budget never tracked the allocated
// KV cache, that cost scaled with the configured context rather than the
// filled one (4.9x slower at -c 32768 than -c 8192 for the same prompt).
//
// So: cache the whole working set when free VRAM can hold it, otherwise leave
// the cache off and let each call dequantize into transient scratch. Measured
// on the same box the per-call dequant is within noise of the cached path
// (3062 ms vs 2931 ms), so giving up the cache costs almost nothing while
// keeping the memory is worth several times more.
size_t resolve_dequant_cache_budget_from_vram(size_t safety_margin_bytes) {
    if (dequant_cache_budget_is_explicit()) {
        return dequant_cache_budget_bytes();  // user pinned it; do not second-guess
    }
    size_t free_mem = 0, total_mem = 0;
    if (cudaMemGetInfo(&free_mem, &total_mem) != cudaSuccess)
        return dequant_cache_budget_bytes();
    const size_t working_set = g_dequant_total_fp16;
    const size_t usable =
        free_mem > safety_margin_bytes ? free_mem - safety_margin_bytes : size_t(0);
    const size_t budget = (working_set > 0 && working_set <= usable) ? working_set : size_t(0);
    if (budget != dequant_cache_budget_bytes())
        set_dequant_cache_budget_mb(static_cast<long>(budget / (1024 * 1024)));
    return budget;
}

void dequant_cache_free(void* ptr, cudaStream_t stream) {
#if defined(CUDA_VERSION) && CUDA_VERSION >= 11020
    (void)cudaFreeAsync(ptr, stream);
#else
    (void)cudaFree(ptr);
#endif
}

void dequant_cache_clear() {
    std::lock_guard<std::mutex> lk(g_dequant_cache_mu);
    for (auto& kv : g_dequant_cache)
        dequant_cache_free(kv.second.ptr, 0);
    g_dequant_cache.clear();
    g_dequant_cache_bytes = 0;
}

size_t dequant_cache_current_bytes() {
    return g_dequant_cache_bytes;
}

size_t dequant_cache_trim_to(size_t budget_bytes) {
    std::lock_guard<std::mutex> lk(g_dequant_cache_mu);
    size_t freed = 0;
    while (g_dequant_cache_bytes > budget_bytes && !g_dequant_cache.empty()) {
        auto lru = g_dequant_cache.begin();
        for (auto i = g_dequant_cache.begin(); i != g_dequant_cache.end(); ++i) {
            if (i->second.last_used < lru->second.last_used)
                lru = i;
        }
        const size_t bytes = lru->second.bytes;
        dequant_cache_free(lru->second.ptr, 0);
        g_dequant_cache_bytes -= bytes;
        g_dequant_cache.erase(lru);
        freed += bytes;
    }
    return freed;
}

// Grow-only scratch used for graph capture and cache misses/overflow. Mirrors
// the pre-cache single-buffer behaviour.
void* dequant_scratch(size_t b_bytes) {
    static void* b_fp16 = nullptr;
    static size_t b_fp16_capacity = 0;
    if (b_bytes > b_fp16_capacity) {
        if (b_fp16)
            cudaFree(b_fp16);
        if (cudaMalloc(&b_fp16, b_bytes) != cudaSuccess) {
            b_fp16 = nullptr;
            b_fp16_capacity = 0;
            return nullptr;
        }
        b_fp16_capacity = b_bytes;
    }
    return b_fp16;
}

// Returns a device buffer holding the FP16 dequant of B_q, computing it if this
// weight has not been seen before. Returns nullptr when caching is disabled or
// the entry cannot fit the budget (caller falls back to scratch). On a cache
// miss the dequant is launched under the lock so a concurrent hit on the same
// key can never read an unpopulated buffer.
void* dequant_cache_acquire(DataType dt, const void* key, int N, int K, cudaStream_t stream) {
    const size_t need = static_cast<size_t>(N) * K * sizeof(__half);
    std::lock_guard<std::mutex> lk(g_dequant_cache_mu);

    auto it = g_dequant_cache.find(key);
    if (it != g_dequant_cache.end()) {
        it->second.last_used = ++g_dequant_cache_epoch;
        return it->second.ptr;
    }

    const size_t budget = dequant_cache_budget_bytes();
    if (budget == 0)
        return nullptr;  // caching disabled

    // A weight that can never fit the budget on its own must not disturb the
    // entries that can. Evicting here would empty the whole cache, fail anyway,
    // and leave every weight -- including the ones that did fit -- on the
    // per-call dequant path for the rest of the run. Measured on RTX 4050:
    // that cascade is what made prefill cost scale with the *allocated* KV
    // capacity rather than the filled sequence length.
    if (need > budget)
        return nullptr;

    while (!g_dequant_cache.empty() && g_dequant_cache_bytes + need > budget) {
        auto lru = g_dequant_cache.begin();
        for (auto i = g_dequant_cache.begin(); i != g_dequant_cache.end(); ++i) {
            if (i->second.last_used < lru->second.last_used)
                lru = i;
        }
        dequant_cache_free(lru->second.ptr, stream);
        g_dequant_cache_bytes -= lru->second.bytes;
        g_dequant_cache.erase(lru);
    }

    if (g_dequant_cache_bytes + need > budget)
        return nullptr;  // no room even after eviction: transient scratch

    void* ptr = nullptr;
    if (cudaMalloc(&ptr, need) != cudaSuccess)
        return nullptr;

    switch (dt) {
    case DataType::Q4_0:
        launch_dequant_q4_0_matrix_fp16(key, ptr, N, K, stream);
        break;
    case DataType::Q4_1:
        launch_dequant_q4_1_matrix_fp16(key, ptr, N, K, stream);
        break;
    case DataType::Q4_K:
        launch_dequant_q4_k_matrix_fp16(key, ptr, N, K, stream);
        break;
    case DataType::Q6_K:
        launch_dequant_q6_k_matrix_fp16(key, ptr, N, K, stream);
        break;
    case DataType::Q5_K:
        launch_dequant_q5_k_matrix_fp16(key, ptr, N, K, stream);
        break;
    case DataType::Q8_0:
        launch_dequant_q8_0_matrix_fp16(key, ptr, N, K, stream);
        break;
    case DataType::Q3_K:
        launch_dequant_q3_k_matrix_fp16(key, ptr, N, K, stream);
        break;
    default:
        break;
    }

    g_dequant_cache[key] = DequantCacheEntry{ptr, need, ++g_dequant_cache_epoch, N, K};
    g_dequant_cache_bytes += need;
    return ptr;
}

// =========================================================================
// KV Cache quantization kernels: F16, Q8_0, Q4_K
// =========================================================================

// ---- F16 Quantize (FP32 → F16) ----

__global__ void quantize_f16_matrix_kernel(const float* __restrict__ data,
                                           uint8_t* __restrict__ q_data, int num_rows,
                                           int row_len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_rows * row_len;
    if (idx >= total)
        return;

    __half h = __float2half(data[idx]);
    reinterpret_cast<__half*>(q_data)[idx] = h;
}

void launch_quantize_f16_matrix(const float* data, void* q_data, int num_rows, int row_len,
                                cudaStream_t stream) {
    int total = num_rows * row_len;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    quantize_f16_matrix_kernel<<<blocks, threads, 0, stream>>>(data, static_cast<uint8_t*>(q_data),
                                                               num_rows, row_len);
}

// Fused K+V F16 quantization: one launch per KV-cache update instead of two.
__global__ void quantize_f16_kv_pair_kernel(const float* __restrict__ data_k,
                                            const float* __restrict__ data_v,
                                            uint8_t* __restrict__ q_k, uint8_t* __restrict__ q_v,
                                            int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total)
        return;
    reinterpret_cast<__half*>(q_k)[idx] = __float2half(data_k[idx]);
    reinterpret_cast<__half*>(q_v)[idx] = __float2half(data_v[idx]);
}

void launch_quantize_f16_kv_pair(const float* data_k, const float* data_v, void* q_k, void* q_v,
                                 int num_rows, int row_len, cudaStream_t stream) {
    int total = num_rows * row_len;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    quantize_f16_kv_pair_kernel<<<blocks, threads, 0, stream>>>(
        data_k, data_v, static_cast<uint8_t*>(q_k), static_cast<uint8_t*>(q_v), total);
}

// ---- BF16 Cast (FP32 → BF16) ----
//
// Not a quantization: every FP32 value is representable in BF16's exponent
// range, this only drops the low 16 mantissa bits (round-to-nearest-even). The
// loader hands BF16 weights to the GEMM path untouched, and the activation has
// to be narrowed to match before cuBLAS will take the Tensor Core route.

__global__ void cast_bf16_matrix_kernel(const float* __restrict__ data,
                                        uint16_t* __restrict__ q_data, int num_rows, int row_len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_rows * row_len;
    if (idx >= total)
        return;
    q_data[idx] = static_cast<uint16_t>(__bfloat16_as_ushort(__float2bfloat16(data[idx])));
}

void launch_cast_bf16_matrix(const float* data, void* q_data, int num_rows, int row_len,
                             cudaStream_t stream) {
    int total = num_rows * row_len;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    cast_bf16_matrix_kernel<<<blocks, threads, 0, stream>>>(data, static_cast<uint16_t*>(q_data),
                                                            num_rows, row_len);
}

// ---- FP8 Quantize (FP32 → FP8, per-element, 1 byte/element) ----

__global__ void quantize_fp8_e4m3_matrix_kernel(const float* __restrict__ data,
                                                uint8_t* __restrict__ q_data, int num_rows,
                                                int row_len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_rows * row_len;
    if (idx >= total)
        return;
    q_data[idx] = fp32_to_fp8_e4m3(data[idx]);
}

__global__ void quantize_fp8_e5m2_matrix_kernel(const float* __restrict__ data,
                                                uint8_t* __restrict__ q_data, int num_rows,
                                                int row_len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_rows * row_len;
    if (idx >= total)
        return;
    q_data[idx] = fp32_to_fp8_e5m2(data[idx]);
}

void launch_quantize_fp8_e4m3_matrix(const float* data, void* q_data, int num_rows, int row_len,
                                     cudaStream_t stream) {
    int total = num_rows * row_len;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    quantize_fp8_e4m3_matrix_kernel<<<blocks, threads, 0, stream>>>(
        data, static_cast<uint8_t*>(q_data), num_rows, row_len);
}

void launch_quantize_fp8_e5m2_matrix(const float* data, void* q_data, int num_rows, int row_len,
                                     cudaStream_t stream) {
    int total = num_rows * row_len;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    quantize_fp8_e5m2_matrix_kernel<<<blocks, threads, 0, stream>>>(
        data, static_cast<uint8_t*>(q_data), num_rows, row_len);
}

// ---- FP8 Dequantize (FP8 → FP32) ----
__global__ void dequant_fp8_e4m3_matrix_kernel(const uint8_t* __restrict__ q_data,
                                               float* __restrict__ out, int num_rows, int row_len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_rows * row_len;
    if (idx >= total)
        return;
    out[idx] = fp8_e4m3_to_fp32(q_data[idx]);
}

__global__ void dequant_fp8_e5m2_matrix_kernel(const uint8_t* __restrict__ q_data,
                                               float* __restrict__ out, int num_rows, int row_len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_rows * row_len;
    if (idx >= total)
        return;
    out[idx] = fp8_e5m2_to_fp32(q_data[idx]);
}

void launch_dequant_fp8_e4m3_matrix(const void* q_data, float* out, int num_rows, int row_len,
                                    cudaStream_t stream) {
    int total = num_rows * row_len;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    dequant_fp8_e4m3_matrix_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const uint8_t*>(q_data), out, num_rows, row_len);
}

void launch_dequant_fp8_e5m2_matrix(const void* q_data, float* out, int num_rows, int row_len,
                                    cudaStream_t stream) {
    int total = num_rows * row_len;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    dequant_fp8_e5m2_matrix_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const uint8_t*>(q_data), out, num_rows, row_len);
}

// ---- FP8 Scaled Quantize (FP32 → FP8, per-(row, kv_head) amax scale) ----
// Each (token row, kv head) is normalized by its own amax so the E4M3/E5M2
// mantissa covers the head's full dynamic range. Layout:
//   data/q_data: [num_rows, num_kv_heads * head_dim] head-major
//   scales:      [num_rows * num_kv_heads] float

template <typename Fp8Fmt>
__global__ void quantize_fp8_scaled_kernel(const float* __restrict__ data,
                                           uint8_t* __restrict__ q_data, float* __restrict__ scales,
                                           int num_kv_heads, int head_dim) {
    int nh = blockIdx.x;  // j * num_kv_heads + h
    int base = nh * head_dim;

    float amax = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x)
        amax = fmaxf(amax, fabsf(data[base + d]));

    __shared__ float sbuf[256];
    sbuf[threadIdx.x] = amax;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off)
            sbuf[threadIdx.x] = fmaxf(sbuf[threadIdx.x], sbuf[threadIdx.x + off]);
        __syncthreads();
    }
    float amax_total = sbuf[0];
    // E4M3 max normal = 240, E5M2 max normal = 57344.
    constexpr float FP8_MAX = (std::is_same<Fp8Fmt, Fp8E4M3>::value) ? 240.0f : 57344.0f;
    float scale = (amax_total > 0.0f) ? (amax_total / FP8_MAX) : 1.0f;
    if (threadIdx.x == 0)
        scales[nh] = scale;
    __syncthreads();

    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        q_data[base + d] = fp8_store<Fp8Fmt>(data[base + d] / scale);
    }
}

// ---- FP8 Scaled Dequantize (FP8 → FP32, applies per-(row, kv_head) scale) ----

template <typename Fp8Fmt>
__global__ void dequant_fp8_scaled_kernel(const uint8_t* __restrict__ q_data,
                                          const float* __restrict__ scales, float* __restrict__ out,
                                          int num_kv_heads, int head_dim, int kv_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = gridDim.x * blockDim.x;
    if (idx >= total)
        return;
    int j = idx / kv_dim;
    int h = (idx % kv_dim) / head_dim;
    int nh = j * num_kv_heads + h;
    out[idx] = fp8_load<Fp8Fmt>(q_data, idx) * scales[nh];
}

void launch_quantize_fp8_e4m3_scaled(const float* data, void* q_data, float* scales, int num_rows,
                                     int num_kv_heads, int head_dim, cudaStream_t stream) {
    int blocks = num_rows * num_kv_heads;
    quantize_fp8_scaled_kernel<Fp8E4M3><<<blocks, 256, 0, stream>>>(
        data, static_cast<uint8_t*>(q_data), scales, num_kv_heads, head_dim);
}

void launch_quantize_fp8_e5m2_scaled(const float* data, void* q_data, float* scales, int num_rows,
                                     int num_kv_heads, int head_dim, cudaStream_t stream) {
    int blocks = num_rows * num_kv_heads;
    quantize_fp8_scaled_kernel<Fp8E5M2><<<blocks, 256, 0, stream>>>(
        data, static_cast<uint8_t*>(q_data), scales, num_kv_heads, head_dim);
}

void launch_dequant_fp8_e4m3_scaled(const void* q_data, const float* scales, float* out,
                                    int num_rows, int num_kv_heads, int head_dim,
                                    cudaStream_t stream) {
    int kv_dim = num_kv_heads * head_dim;
    int total = num_rows * kv_dim;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    dequant_fp8_scaled_kernel<Fp8E4M3><<<blocks, threads, 0, stream>>>(
        static_cast<const uint8_t*>(q_data), scales, out, num_kv_heads, head_dim, kv_dim);
}

void launch_dequant_fp8_e5m2_scaled(const void* q_data, const float* scales, float* out,
                                    int num_rows, int num_kv_heads, int head_dim,
                                    cudaStream_t stream) {
    int kv_dim = num_kv_heads * head_dim;
    int total = num_rows * kv_dim;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    dequant_fp8_scaled_kernel<Fp8E5M2><<<blocks, threads, 0, stream>>>(
        static_cast<const uint8_t*>(q_data), scales, out, num_kv_heads, head_dim, kv_dim);
}

// ---- F16 Dequantize (F16 → FP32) ----

__global__ void dequant_f16_matrix_kernel(const uint8_t* __restrict__ q_data,
                                          float* __restrict__ out, int num_rows, int row_len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_rows * row_len;
    if (idx >= total)
        return;

    out[idx] = __half2float(reinterpret_cast<const __half*>(q_data)[idx]);
}

void launch_dequant_f16_matrix(const void* q_data, float* out, int num_rows, int row_len,
                               cudaStream_t stream) {
    int total = num_rows * row_len;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    dequant_f16_matrix_kernel<<<blocks, threads, 0, stream>>>(static_cast<const uint8_t*>(q_data),
                                                              out, num_rows, row_len);
}

// ---- Q8_0 Quantize (FP32 → Q8_0) ----
// Block format: fp16 d (2B) + int8 qs[32] (32B) = 34B per 32 elements

__global__ void quantize_q8_0_matrix_kernel(const float* __restrict__ data,
                                            uint8_t* __restrict__ q_data, int num_rows,
                                            int row_len) {
    const int Q8_0_BLOCK_SIZE = 34;
    const int BLOCK_ELEMS = 32;
    int num_blocks_row = (row_len + BLOCK_ELEMS - 1) / BLOCK_ELEMS;

    int row = blockIdx.x;
    if (row >= num_rows)
        return;

    const float* row_data = data + row * row_len;
    uint8_t* row_q = q_data + row * num_blocks_row * Q8_0_BLOCK_SIZE;

    for (int bi = threadIdx.x; bi < num_blocks_row; bi += blockDim.x) {
        int start = bi * BLOCK_ELEMS;
        int end = min(start + BLOCK_ELEMS, row_len);

        float amax = 0.0f;
        for (int i = start; i < end; ++i) {
            amax = fmaxf(amax, fabsf(row_data[i]));
        }
        float d = amax / 127.0f;
        if (d == 0.0f)
            d = 1.0f;
        float id = 1.0f / d;

        uint8_t* block_ptr = row_q + bi * Q8_0_BLOCK_SIZE;
        // Store the fp16 scale as a single 16-bit store. Writing it via memcpy
        // or two byte-stores into this uint8_t* was observed to be clobbered by
        // the subsequent aliased int8_t qs writes on some toolchains (the low
        // byte was zeroed, producing a ~8%-off scale and logit cosine ~0.93).
        // A 16-bit store is also symmetric with how dequantize/fused-attention
        // read the scale back (uint16_t). block_ptr is 2-byte aligned (34B
        // blocks), so the misaligned-store concern does not apply.
        __half d_half = __float2half(d);
        uint16_t s;
        memcpy(&s, &d_half, sizeof(uint16_t));
        *reinterpret_cast<uint16_t*>(block_ptr) = s;
        int8_t* qs = reinterpret_cast<int8_t*>(block_ptr + 2);

        for (int i = 0; i < BLOCK_ELEMS; ++i) {
            int idx = start + i;
            if (idx < end) {
                float v = row_data[idx] * id;
                v = fmaxf(-128.0f, fminf(127.0f, v));
                qs[i] = static_cast<int8_t>(roundf(v));
            } else {
                qs[i] = 0;
            }
        }
    }
}

void launch_quantize_q8_0_matrix(const float* data, void* q_data, int num_rows, int row_len,
                                 cudaStream_t stream) {
    int threads = 256;
    quantize_q8_0_matrix_kernel<<<num_rows, threads, 0, stream>>>(
        data, static_cast<uint8_t*>(q_data), num_rows, row_len);
}

// ---- Q8_0 Dequantize (Q8_0 → FP32) ----

__global__ void dequant_q8_0_matrix_kernel(const uint8_t* __restrict__ q_data,
                                           float* __restrict__ out, int num_rows, int row_len) {
    const int Q8_0_BLOCK_SIZE = 34;
    const int BLOCK_ELEMS = 32;
    int num_blocks_row = (row_len + BLOCK_ELEMS - 1) / BLOCK_ELEMS;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_rows * row_len;
    if (idx >= total)
        return;

    int row = idx / row_len;
    int col = idx % row_len;

    int bi = col / BLOCK_ELEMS;
    int j = col % BLOCK_ELEMS;

    const uint8_t* row_ptr = q_data + row * num_blocks_row * Q8_0_BLOCK_SIZE;
    const uint8_t* block_ptr = row_ptr + bi * Q8_0_BLOCK_SIZE;

    uint16_t d_bits;
    memcpy(&d_bits, block_ptr, sizeof(uint16_t));
    float d = __half2float(reinterpret_cast<const __half&>(d_bits));

    const int8_t* qs = reinterpret_cast<const int8_t*>(block_ptr + sizeof(uint16_t));
    out[idx] = static_cast<float>(qs[j]) * d;
}

void launch_dequant_q8_0_matrix(const void* q_data, float* out, int num_rows, int row_len,
                                cudaStream_t stream) {
    int total = num_rows * row_len;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    dequant_q8_0_matrix_kernel<<<blocks, threads, 0, stream>>>(static_cast<const uint8_t*>(q_data),
                                                               out, num_rows, row_len);
}

// ---- Q8_0 Matrix Dequantization to FP16 (Phase 3 Tensor Core path) ----
// Block layout (same as dequant_q8_0_matrix_kernel): fp16 scale d (2B) +
// signed int8 qs[32] (32B) per 32 elements, row-major over N rows of K columns.

__global__ void dequant_q8_0_matrix_fp16_kernel(const uint8_t* __restrict__ q_data,
                                                __half* __restrict__ out, int N, int K) {
    const int Q8_0_BLOCK_SIZE = 34;
    const int BLOCK_ELEMS = 32;
    int num_blocks_row = (K + BLOCK_ELEMS - 1) / BLOCK_ELEMS;

    // 2D grid: row = blockIdx.y, col = blockIdx.x*blockDim.x+tid.
    // Avoids int division by K (non-power-of-two, e.g. 2304) per element.
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= K || row >= N)
        return;
    int idx = row * K + col;

    int bi = col / BLOCK_ELEMS;
    int j = col % BLOCK_ELEMS;

    const uint8_t* row_ptr = q_data + (size_t)row * num_blocks_row * Q8_0_BLOCK_SIZE;
    const uint8_t* block_ptr = row_ptr + (size_t)bi * Q8_0_BLOCK_SIZE;

    uint16_t scale_bits;
    memcpy(&scale_bits, block_ptr, sizeof(uint16_t));
    float scale = __half2float(reinterpret_cast<const __half&>(scale_bits));

    const int8_t* qs = reinterpret_cast<const int8_t*>(block_ptr + sizeof(uint16_t));
    out[idx] = __float2half(static_cast<float>(qs[j]) * scale);
}

void launch_dequant_q8_0_matrix_fp16(const void* q_data, void* out, int N, int K,
                                     cudaStream_t stream) {
    int threads = 256;
    dim3 blocks((K + threads - 1) / threads, N);
    dequant_q8_0_matrix_fp16_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const uint8_t*>(q_data), static_cast<__half*>(out), N, K);
}

// ---- Q4_K Quantize (FP32 → Q4_K) ----
// Simplified: uniform scale per 256-element block (dmin=0, all sub-scales=1)
// Block format: fp16 d (2B) + fp16 dmin (2B) + scales[12] + qs[128] = 144B

// Q4_K quantize -> STANDARD GGUF block_q4_K.
//
// Every Q4_K decoder in Forge (dequant_q4_k_matrix, dequantize_q4_k_row,
// fused_attn_q4_k_decode_kernel, and the GGUF weight loaders) reads the same
// standard layout: y = (d*sc_j)*q - (dmin*m_j), q in [0,15], d/dmin fp16,
// sc_j/m_j 6-bit packed in scales[12], qs[128] with a 64-element grouping.
//
// We emit a valid block_q4_K with ONE scale for the whole 256-element super
// block: sc_j = m_j = 1 for all 8 sub-blocks, so
//   offset = max(0, -min(x)),  d = (max(x) + offset)/15
//   q      = clamp(round((x + offset)/d), 0, 15)   ->  d*q - offset == x
// up to 4-bit rounding. This is a plain uniform 4-bit quantizer (no llama.cpp
// RMSE search) but the on-disk format is exact, so KV cache and GGUF weights
// share the very same decoder. The previous encoder wrote a non-standard
// "+8.5 zero point" with a different qs interleave; it was self-consistent
// with nothing and produced a large DC offset (garbage attention output).
__global__ void quantize_q4_k_matrix_kernel(const float* __restrict__ data,
                                            uint8_t* __restrict__ q_data, int num_rows,
                                            int row_len) {
    constexpr int QK_K = 256;
    constexpr int Q4_K_BLOCK_SIZE = 144;
    const int num_blocks_row = (row_len + QK_K - 1) / QK_K;

    const int row = blockIdx.x;
    if (row >= num_rows)
        return;

    const float* row_data = data + row * row_len;
    uint8_t* row_q = q_data + static_cast<size_t>(row) * num_blocks_row * Q4_K_BLOCK_SIZE;

    for (int bi = threadIdx.x; bi < num_blocks_row; bi += blockDim.x) {
        const int start = bi * QK_K;
        const int end = min(start + QK_K, row_len);
        uint8_t* bp = row_q + static_cast<size_t>(bi) * Q4_K_BLOCK_SIZE;

        float lo = 0.0f, hi = 0.0f;
        for (int i = start; i < end; ++i) {
            lo = fminf(lo, row_data[i]);
            hi = fmaxf(hi, row_data[i]);
        }
        const float offset = fmaxf(0.0f, -lo);
        float d = (hi + offset) / 15.0f;
        if (d <= 0.0f)
            d = 1.0f;

        // fp16 d / dmin, stored as 16-bit writes (see q8_0 comment about
        // aliased byte stores clobbering adjacent fields).
        const __half d_h = __float2half(d);
        const __half dm_h = __float2half(offset);
        uint16_t d_bits, dm_bits;
        memcpy(&d_bits, &d_h, sizeof(uint16_t));
        memcpy(&dm_bits, &dm_h, sizeof(uint16_t));
        *reinterpret_cast<uint16_t*>(bp) = d_bits;
        *reinterpret_cast<uint16_t*>(bp + 2) = dm_bits;

        // scales: sc_j = m_j = 1 for all 8 sub-blocks (standard 6-bit pack).
        // j<4: s[j]=sc, s[j+4]=m; j>=4: s[j+4] = (sc&0xF)|((m&0xF)<<4),
        // with the high-2 bits OR'ed into s[0..3]/s[4..7] (both zero here).
        uint8_t* s = bp + 4;
        for (int j = 0; j < 4; ++j) {
            s[j] = 1;
            s[j + 4] = 1;
        }
        for (int j = 4; j < 8; ++j)
            s[j + 4] = 0x11;

        // Match the decoder exactly: it uses fp16-rounded d/dmin, so quantize
        // with those same rounded values (otherwise a scale mismatch appears).
        float d_r = __half2float(d_h);
        if (!(d_r > 0.0f))
            d_r = 1.0f;  // fp16 underflow guard (all-zero / denormal block)
        const float off_r = __half2float(dm_h);
        const float inv_d = 1.0f / d_r;
        uint8_t L[QK_K];
        for (int i = 0; i < QK_K; ++i) {
            const int idx = start + i;
            const float v = (idx < end) ? row_data[idx] : 0.0f;
            int q = static_cast<int>((v + off_r) * inv_d + 0.5f);
            q = min(15, max(0, q));
            L[i] = static_cast<uint8_t>(q);
        }

        // Standard qs interleave: 4 groups of 64 elements, 32 bytes each,
        // low nibble = first 32, high nibble = second 32.
        uint8_t* qs = bp + 16;
        for (int g = 0; g < 4; ++g) {
            for (int l = 0; l < 32; ++l)
                qs[g * 32 + l] = static_cast<uint8_t>(L[g * 64 + l] | (L[g * 64 + 32 + l] << 4));
        }
    }
}

void launch_quantize_q4_k_matrix(const float* data, void* q_data, int num_rows, int row_len,
                                 cudaStream_t stream) {
    int threads = 256;
    quantize_q4_k_matrix_kernel<<<num_rows, threads, 0, stream>>>(
        data, static_cast<uint8_t*>(q_data), num_rows, row_len);
}

// =========================================================================
// IQ2_XXS CUDA Dequantization
// block_iq2_xxs: fp16 d (2B) + 32*uint16_t qs (64B) = 66B per 256 elements
// Reference: llama.cpp convert.cu dequantize_block_iq2_xxs
// =========================================================================

static const uint8_t h_ksigns_iq2xs[128] = {
    0,   129, 130, 3,   132, 5,   6,   135, 136, 9,   10,  139, 12,  141, 142, 15,  144, 17,  18,
    147, 20,  149, 150, 23,  24,  153, 154, 27,  156, 29,  30,  159, 160, 33,  34,  163, 36,  165,
    166, 39,  40,  169, 170, 43,  172, 45,  46,  175, 48,  177, 178, 51,  180, 53,  54,  183, 184,
    57,  58,  187, 60,  189, 190, 63,  192, 65,  66,  195, 68,  197, 198, 71,  72,  201, 202, 75,
    204, 77,  78,  207, 80,  209, 210, 83,  212, 85,  86,  215, 216, 89,  90,  219, 92,  221, 222,
    95,  96,  225, 226, 99,  228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111, 240, 113,
    114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
};

static const uint8_t h_kmask_iq2xs[8] = {1, 2, 4, 8, 16, 32, 64, 128};

static const uint64_t h_iq2xxs_grid[256] = {
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x08080808082b0808,
    0x08080808082b082b, 0x08080808082b2b08, 0x08080808082b2b2b, 0x0808080819080819,
    0x0808080819081908, 0x0808080819190808, 0x0808080819192b08, 0x08080808192b0819,
    0x08080808192b1908, 0x080808082b080808, 0x080808082b08082b, 0x080808082b082b2b,
    0x080808082b2b082b, 0x0808081908080819, 0x0808081908081908, 0x0808081908190808,
    0x0808081908191919, 0x0808081919080808, 0x080808192b081908, 0x080808192b192b08,
    0x0808082b08080808, 0x0808082b0808082b, 0x0808082b082b082b, 0x0808082b2b08082b,
    0x0808190808080819, 0x0808190808081908, 0x0808190808190808, 0x08081908082b0819,
    0x08081908082b1908, 0x0808190819080808, 0x080819081908082b, 0x0808190819082b08,
    0x08081908192b0808, 0x080819082b080819, 0x080819082b081908, 0x080819082b190808,
    0x080819082b2b1908, 0x0808191908080808, 0x080819190808082b, 0x0808191908082b08,
    0x08081919082b0808, 0x080819191908192b, 0x08081919192b2b19, 0x080819192b080808,
    0x080819192b190819, 0x0808192b08082b19, 0x0808192b08190808, 0x0808192b19080808,
    0x0808192b2b081908, 0x0808192b2b2b1908, 0x08082b0808080808, 0x08082b0808081919,
    0x08082b0808082b08, 0x08082b0808191908, 0x08082b08082b2b08, 0x08082b0819080819,
    0x08082b0819081908, 0x08082b0819190808, 0x08082b081919082b, 0x08082b082b082b08,
    0x08082b1908081908, 0x08082b1919080808, 0x08082b2b0808082b, 0x08082b2b08191908,
    0x0819080808080819, 0x0819080808081908, 0x0819080808190808, 0x08190808082b0819,
    0x0819080819080808, 0x08190808192b0808, 0x081908082b081908, 0x081908082b190808,
    0x081908082b191919, 0x0819081908080808, 0x0819081908082b08, 0x08190819082b0808,
    0x0819081919190808, 0x0819081919192b2b, 0x081908192b080808, 0x0819082b082b1908,
    0x0819082b19081919, 0x0819190808080808, 0x0819190808082b08, 0x08191908082b0808,
    0x08191908082b1919, 0x0819190819082b19, 0x081919082b080808, 0x0819191908192b08,
    0x08191919192b082b, 0x0819192b08080808, 0x0819192b0819192b, 0x08192b0808080819,
    0x08192b0808081908, 0x08192b0808190808, 0x08192b0819080808, 0x08192b082b080819,
    0x08192b1908080808, 0x08192b1908081919, 0x08192b192b2b0808, 0x08192b2b19190819,
    0x082b080808080808, 0x082b08080808082b, 0x082b080808082b2b, 0x082b080819081908,
    0x082b0808192b0819, 0x082b08082b080808, 0x082b08082b08082b, 0x082b0819082b2b19,
    0x082b081919082b08, 0x082b082b08080808, 0x082b082b0808082b, 0x082b190808080819,
    0x082b190808081908, 0x082b190808190808, 0x082b190819080808, 0x082b19081919192b,
    0x082b191908080808, 0x082b191919080819, 0x082b1919192b1908, 0x082b192b2b190808,
    0x082b2b0808082b08, 0x082b2b08082b0808, 0x082b2b082b191908, 0x082b2b2b19081908,
    0x1908080808080819, 0x1908080808081908, 0x1908080808190808, 0x1908080808192b08,
    0x19080808082b0819, 0x19080808082b1908, 0x1908080819080808, 0x1908080819082b08,
    0x190808081919192b, 0x19080808192b0808, 0x190808082b080819, 0x190808082b081908,
    0x190808082b190808, 0x1908081908080808, 0x19080819082b0808, 0x19080819192b0819,
    0x190808192b080808, 0x190808192b081919, 0x1908082b08080819, 0x1908082b08190808,
    0x1908082b19082b08, 0x1908082b1919192b, 0x1908082b192b2b08, 0x1908190808080808,
    0x1908190808082b08, 0x19081908082b0808, 0x190819082b080808, 0x190819082b192b19,
    0x190819190819082b, 0x19081919082b1908, 0x1908192b08080808, 0x19082b0808080819,
    0x19082b0808081908, 0x19082b0808190808, 0x19082b0819080808, 0x19082b0819081919,
    0x19082b1908080808, 0x19082b1919192b08, 0x19082b19192b0819, 0x19082b192b08082b,
    0x19082b2b19081919, 0x19082b2b2b190808, 0x1919080808080808, 0x1919080808082b08,
    0x1919080808190819, 0x1919080808192b19, 0x19190808082b0808, 0x191908082b080808,
    0x191908082b082b08, 0x1919081908081908, 0x191908191908082b, 0x191908192b2b1908,
    0x1919082b2b190819, 0x191919082b190808, 0x191919082b19082b, 0x1919191908082b2b,
    0x1919192b08080819, 0x1919192b19191908, 0x19192b0808080808, 0x19192b0808190819,
    0x19192b0808192b19, 0x19192b08192b1908, 0x19192b1919080808, 0x19192b2b08082b08,
    0x192b080808081908, 0x192b080808190808, 0x192b080819080808, 0x192b0808192b2b08,
    0x192b081908080808, 0x192b081919191919, 0x192b082b08192b08, 0x192b082b192b0808,
    0x192b190808080808, 0x192b190808081919, 0x192b191908190808, 0x192b19190819082b,
    0x192b19192b081908, 0x192b2b081908082b, 0x2b08080808080808, 0x2b0808080808082b,
    0x2b08080808082b2b, 0x2b08080819080819, 0x2b0808082b08082b, 0x2b08081908081908,
    0x2b08081908192b08, 0x2b08081919080808, 0x2b08082b08190819, 0x2b08190808080819,
    0x2b08190808081908, 0x2b08190808190808, 0x2b08190808191919, 0x2b08190819080808,
    0x2b081908192b0808, 0x2b08191908080808, 0x2b0819191908192b, 0x2b0819192b191908,
    0x2b08192b08082b19, 0x2b08192b19080808, 0x2b08192b192b0808, 0x2b082b080808082b,
    0x2b082b1908081908, 0x2b082b2b08190819, 0x2b19080808081908, 0x2b19080808190808,
    0x2b190808082b1908, 0x2b19080819080808, 0x2b1908082b2b0819, 0x2b1908190819192b,
    0x2b1908192b080808, 0x2b19082b19081919, 0x2b19190808080808, 0x2b191908082b082b,
    0x2b19190819081908, 0x2b19191919190819, 0x2b192b082b080819, 0x2b192b19082b0808,
    0x2b2b08080808082b, 0x2b2b080819190808, 0x2b2b08082b081919, 0x2b2b081908082b19,
    0x2b2b082b08080808, 0x2b2b190808192b08, 0x2b2b2b0819190808, 0x2b2b2b1908081908,
};

// Constant memory for IQ2_XXS lookup tables
__constant__ uint8_t c_ksigns_iq2xs[128];
__constant__ uint8_t c_kmask_iq2xs[8];
__constant__ uint64_t c_iq2xxs_grid[256];

static bool iq2_xxs_tables_uploaded = false;

static void ensure_iq2_xxs_tables() {
    if (iq2_xxs_tables_uploaded)
        return;
    cudaMemcpyToSymbol(c_ksigns_iq2xs, h_ksigns_iq2xs, sizeof(h_ksigns_iq2xs));
    cudaMemcpyToSymbol(c_kmask_iq2xs, h_kmask_iq2xs, sizeof(h_kmask_iq2xs));
    cudaMemcpyToSymbol(c_iq2xxs_grid, h_iq2xxs_grid, sizeof(h_iq2xxs_grid));
    iq2_xxs_tables_uploaded = true;
}

// IQ2_XXS matrix dequantization kernel
// 32 threads per block, each block handles one 256-element block
__global__ void dequant_iq2_xxs_matrix_kernel(const uint8_t* __restrict__ q_data,
                                              float* __restrict__ out, int N, int K) {
    const int QK_K = 256;
    const int IQ2_XXS_BLOCK_SIZE = 66;
    int blocks_per_row = (K + QK_K - 1) / QK_K;

    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= K || row >= N)
        return;
    int64_t idx = (int64_t)row * K + col;

    int bi = col / QK_K;
    int col_in_block = col % QK_K;

    const uint8_t* row_ptr = q_data + (int64_t)row * blocks_per_row * IQ2_XXS_BLOCK_SIZE;
    const uint8_t* block_ptr = row_ptr + bi * IQ2_XXS_BLOCK_SIZE;

    float d = __half2float(
        reinterpret_cast<const __half&>(*reinterpret_cast<const uint16_t*>(block_ptr)));
    const uint16_t* qs = reinterpret_cast<const uint16_t*>(block_ptr + 2);

    int ib32 = col_in_block / 32;
    int l = (col_in_block % 32) / 8;
    int j = col_in_block % 8;

    const uint16_t* q2 = qs + 4 * ib32;
    uint32_t aux32[2];
    memcpy(aux32, q2, 2 * sizeof(uint32_t));
    const uint8_t* aux8 = reinterpret_cast<const uint8_t*>(aux32);

    // Must match CPU dequantize_iq2_xxs_row(): db = d*(0.5+s)*0.25 where
    // s = aux32[1]>>28. The old `d*(2s+1)*0.25` form was exactly 2x too large.
    const float db = d * (0.5f + (float)(aux32[1] >> 28)) * 0.25f;

    const uint8_t* grid = reinterpret_cast<const uint8_t*>(&c_iq2xxs_grid[aux8[l]]);
    const uint8_t signs = c_ksigns_iq2xs[(aux32[1] >> 7 * l) & 127];

    out[idx] = db * static_cast<float>(grid[j]) * (signs & c_kmask_iq2xs[j] ? -1.f : 1.f);
}

void launch_dequant_iq2_xxs_matrix(const void* q_data, float* out, int N, int K,
                                   cudaStream_t stream) {
    ensure_iq2_xxs_tables();
    int threads = 256;
    dim3 blocks((int)((K + threads - 1) / threads), N);
    dequant_iq2_xxs_matrix_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const uint8_t*>(q_data), out, N, K);
}

// =========================================================================
// IQ2_S CUDA Dequantization
// block_iq2_s: d[2](fp16) + qs[64] + qh[8] + scales[8] = 82B per 256 elements
// qs[0..31] = quantized values, qs[32..63] = sign bits
// =========================================================================

// iq2s_grid is declared at the top of namespace forge (extern).

__constant__ uint64_t c_iq2s_grid[1024];
// c_kmask_iq2xs is already declared and uploaded by ensure_iq2_xxs_tables().

static bool iq2_s_tables_uploaded = false;

static void ensure_iq2_s_tables() {
    if (iq2_s_tables_uploaded)
        return;
    ensure_iq2_xxs_tables();  // uploads c_kmask_iq2xs
    cudaMemcpyToSymbol(c_iq2s_grid, forge::ops::iq2s_grid, sizeof(uint64_t) * 1024);
    iq2_s_tables_uploaded = true;
}

__global__ void dequant_iq2_s_matrix_kernel(const uint8_t* __restrict__ q_data,
                                            float* __restrict__ out, int N, int K) {
    const int QK_K = 256;
    const int IQ2_S_BLOCK_SIZE = 82;
    int blocks_per_row = (K + QK_K - 1) / QK_K;

    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= K || row >= N)
        return;
    int64_t idx = (int64_t)row * K + col;

    int bi = col / QK_K;
    int col_in_block = col % QK_K;

    const uint8_t* row_ptr = q_data + (int64_t)row * blocks_per_row * IQ2_S_BLOCK_SIZE;
    const uint8_t* block_ptr = row_ptr + bi * IQ2_S_BLOCK_SIZE;

    float d = __half2float(
        reinterpret_cast<const __half&>(*reinterpret_cast<const uint16_t*>(block_ptr)));
    const uint8_t* qs = block_ptr + 2;       // [0..31]=values, [32..63]=signs
    const uint8_t* qh = block_ptr + 2 + 64;  // high bits [0..7]
    const uint8_t* sc = block_ptr + 2 + 72;  // scales [0..7]

    int ib32 = col_in_block / 32;
    int l = (col_in_block % 32) / 8;
    int j = col_in_block % 8;

    // Scale: low nibble for l/2==0, high nibble for l/2==1
    float db;
    if (l / 2 == 0) {
        db = d * (0.5f + (sc[ib32] & 0xF)) * 0.25f;
    } else {
        db = d * (0.5f + (sc[ib32] >> 4)) * 0.25f;
    }

    const uint8_t* qs_sub = qs + ib32 * 4;      // 4 bytes of values for this ib32
    const uint8_t* signs = qs + 32 + ib32 * 4;  // 4 bytes of signs for this ib32

    int grid_idx = qs_sub[l] | ((qh[ib32] << (8 - 2 * l)) & 0x300);
    const uint8_t* grid = reinterpret_cast<const uint8_t*>(&c_iq2s_grid[grid_idx]);

    out[idx] = db * static_cast<float>(grid[j]) * (signs[l] & c_kmask_iq2xs[j] ? -1.f : 1.f);
}

void launch_dequant_iq2_s_matrix(const void* q_data, float* out, int N, int K,
                                 cudaStream_t stream) {
    ensure_iq2_s_tables();
    int threads = 256;
    dim3 blocks((int)((K + threads - 1) / threads), N);
    dequant_iq2_s_matrix_kernel<<<blocks, threads, 0, stream>>>(static_cast<const uint8_t*>(q_data),
                                                                out, N, K);
}

// =========================================================================
// IQ2_XS CUDA Dequantization
// block_iq2_xs: fp16 d (2B) + 32*uint16_t qs (64B) + 8B scales = 74B per 256 elements
// Reference: llama.cpp dequantize_row_iq2_xs. Mirrors CPU dequantize_iq2_xs_row.
// Reuses c_ksigns_iq2xs, c_kmask_iq2xs (uploaded by ensure_iq2_xxs_tables).
// =========================================================================

__constant__ uint64_t c_iq2xs_grid[512];

static bool iq2_xs_tables_uploaded = false;

void ensure_iq2_xs_tables() {
    if (iq2_xs_tables_uploaded)
        return;
    ensure_iq2_xxs_tables();  // uploads c_ksigns_iq2xs, c_kmask_iq2xs
    cudaMemcpyToSymbol(c_iq2xs_grid, forge::ops::iq2xs_grid, sizeof(uint64_t) * 512);
    iq2_xs_tables_uploaded = true;
}

// One thread per output element.
__global__ void dequant_iq2_xs_matrix_kernel(const uint8_t* __restrict__ q_data,
                                             float* __restrict__ out, int N, int K) {
    const int QK_K = 256;
    const int IQ2_XS_BLOCK_SIZE = 74;
    int blocks_per_row = (K + QK_K - 1) / QK_K;

    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= K || row >= N)
        return;
    int64_t idx = (int64_t)row * K + col;

    int bi = col / QK_K;
    int col_in_block = col % QK_K;

    const uint8_t* row_ptr = q_data + (int64_t)row * blocks_per_row * IQ2_XS_BLOCK_SIZE;
    const uint8_t* block_ptr = row_ptr + bi * IQ2_XS_BLOCK_SIZE;

    float d = __half2float(
        reinterpret_cast<const __half&>(*reinterpret_cast<const uint16_t*>(block_ptr)));
    const uint16_t* qs = reinterpret_cast<const uint16_t*>(block_ptr + 2);  // 32 uint16_t
    const uint8_t* scales = block_ptr + 2 + 64;                             // 8 bytes

    int ib32 = col_in_block / 32;     // 0..7
    int l = (col_in_block % 32) / 8;  // 0..3
    int j = col_in_block % 8;         // 0..7

    // l in {0,1} -> low nibble of scales[ib32]; l in {2,3} -> high nibble.
    float db = (l / 2 == 0) ? d * (0.5f + (scales[ib32] & 0xF)) * 0.25f
                            : d * (0.5f + (scales[ib32] >> 4)) * 0.25f;

    uint16_t q = qs[4 * ib32 + l];
    const uint8_t* grid = reinterpret_cast<const uint8_t*>(&c_iq2xs_grid[q & 511]);
    uint8_t signs = c_ksigns_iq2xs[q >> 9];

    out[idx] = db * static_cast<float>(grid[j]) * (signs & c_kmask_iq2xs[j] ? -1.f : 1.f);
}

void launch_dequant_iq2_xs_matrix(const void* q_data, float* out, int N, int K,
                                  cudaStream_t stream) {
    ensure_iq2_xs_tables();
    int threads = 256;
    dim3 blocks((int)((K + threads - 1) / threads), N);
    dequant_iq2_xs_matrix_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const uint8_t*>(q_data), out, N, K);
}

// =========================================================================
// IQ3_S CUDA Dequantization
// block_iq3_s: fp16 d (2B) + qs[64B] + qh[8B] + signs[32B] + scales[4B] = 110B per 256 elements
// Reference: llama.cpp dequantize_row_iq3_s (pointer-increment style, unrolled
// here into a direct col -> (iter, sub, l, j) mapping that matches the CPU loop).
// Reuses c_ksigns_iq2xs, c_kmask_iq2xs (uploaded by ensure_iq2_xxs_tables).
// =========================================================================

__constant__ uint32_t c_iq3s_grid[512];

static bool iq3_s_tables_uploaded = false;

void ensure_iq3_s_tables() {
    if (iq3_s_tables_uploaded)
        return;
    ensure_iq2_xxs_tables();  // uploads c_ksigns_iq2xs, c_kmask_iq2xs
    cudaMemcpyToSymbol(c_iq3s_grid, forge::ops::iq3s_grid, sizeof(uint32_t) * 512);
    iq3_s_tables_uploaded = true;
}

// One thread per output element.
__global__ void dequant_iq3_s_matrix_kernel(const uint8_t* __restrict__ q_data,
                                            float* __restrict__ out, int N, int K) {
    const int QK_K = 256;
    const int IQ3_S_BLOCK_SIZE = 110;
    int blocks_per_row = (K + QK_K - 1) / QK_K;

    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= K || row >= N)
        return;
    int64_t idx = (int64_t)row * K + col;

    int bi = col / QK_K;
    int col_in_block = col % QK_K;

    const uint8_t* row_ptr = q_data + (int64_t)row * blocks_per_row * IQ3_S_BLOCK_SIZE;
    const uint8_t* block_ptr = row_ptr + bi * IQ3_S_BLOCK_SIZE;

    float d = __half2float(
        reinterpret_cast<const __half&>(*reinterpret_cast<const uint16_t*>(block_ptr)));
    const uint8_t* qs = block_ptr + 2;                    // 64 bytes
    const uint8_t* qh = block_ptr + 2 + 64;               // 8 bytes
    const uint8_t* signs = block_ptr + 2 + 64 + 8;        // 32 bytes
    const uint8_t* scales = block_ptr + 2 + 64 + 8 + 32;  // 4 bytes

    // The CPU loop iterates ib32 in pairs (0,2,4,6). Each iteration (= "iter")
    // covers 64 elements: sub-block pair (even=sub0, odd=sub1), 4 l, 8 j.
    int iter = col_in_block / 64;    // 0..3  (ib32 = 2*iter)
    int within = col_in_block % 64;  // 0..63
    int sub = within / 32;           // 0 (even, db1) or 1 (odd, db2)
    int within_sub = within % 32;    // 0..31
    int l = within_sub / 8;          // 0..3
    int j = within_sub % 8;          // 0..7

    // Per-iter byte offsets within the block (matching the pointer increments).
    int qs_base = iter * 16 + sub * 8;
    int signs_idx = iter * 8 + sub * 4 + l;
    int qh_idx = iter * 2 + sub;

    float db = (sub == 0) ? d * (1 + 2 * (scales[iter] & 0xF)) : d * (1 + 2 * (scales[iter] >> 4));

    uint8_t qh_byte = qh[qh_idx];
    int grid1_idx = qs[qs_base + 2 * l + 0] | ((qh_byte << (8 - 2 * l)) & 256);
    int grid2_idx = qs[qs_base + 2 * l + 1] | ((qh_byte << (7 - 2 * l)) & 256);

    // Elements 0..3 of the 8-group come from grid1, 4..7 from grid2.
    int grid_idx = (j < 4) ? grid1_idx : grid2_idx;
    int grid_elem = j & 3;  // j % 4

    const uint8_t* grid = reinterpret_cast<const uint8_t*>(&c_iq3s_grid[grid_idx]);
    uint8_t sign_byte = signs[signs_idx];

    out[idx] =
        db * static_cast<float>(grid[grid_elem]) * (sign_byte & c_kmask_iq2xs[j] ? -1.f : 1.f);
}

void launch_dequant_iq3_s_matrix(const void* q_data, float* out, int N, int K,
                                 cudaStream_t stream) {
    ensure_iq3_s_tables();
    int threads = 256;
    dim3 blocks((int)((K + threads - 1) / threads), N);
    dequant_iq3_s_matrix_kernel<<<blocks, threads, 0, stream>>>(static_cast<const uint8_t*>(q_data),
                                                                out, N, K);
}

// Embedding row gather: same per-element IQ3_S block math as the matrix kernel
// above, but the row index comes from `indices` instead of idx/K. Runs fully on
// device — no blocking D2H of the indices, no host dequant, no H2D copy-back.
__global__ void embedding_iq3_s_kernel(const uint8_t* __restrict__ q_weight,
                                       const int32_t* __restrict__ indices, float* __restrict__ out,
                                       int num_indices, int embed_dim, int vocab_size, int row_len,
                                       bool transposed) {
    const int QK_K = 256;
    const int IQ3_S_BLOCK_SIZE = 110;

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)num_indices * embed_dim)
        return;
    int token_idx = static_cast<int>(idx / embed_dim);
    int dim_idx = static_cast<int>(idx % embed_dim);

    int vocab_idx = indices[token_idx];
    if (vocab_idx < 0 || vocab_idx >= vocab_size) {
        out[idx] = 0.0f;
        return;
    }
    // transposed table ([embed_dim, vocab] row-major): row = dim, col = vocab.
    // normal table ([vocab, embed_dim]): row = vocab, col = dim.
    const int row = transposed ? dim_idx : vocab_idx;
    const int col = transposed ? vocab_idx : dim_idx;

    int blocks_per_row = (row_len + QK_K - 1) / QK_K;
    int bi = col / QK_K;
    int col_in_block = col % QK_K;

    const uint8_t* row_ptr = q_weight + (int64_t)row * blocks_per_row * IQ3_S_BLOCK_SIZE;
    const uint8_t* block_ptr = row_ptr + bi * IQ3_S_BLOCK_SIZE;

    float d = __half2float(
        reinterpret_cast<const __half&>(*reinterpret_cast<const uint16_t*>(block_ptr)));
    const uint8_t* qs = block_ptr + 2;                    // 64 bytes
    const uint8_t* qh = block_ptr + 2 + 64;               // 8 bytes
    const uint8_t* signs = block_ptr + 2 + 64 + 8;        // 32 bytes
    const uint8_t* scales = block_ptr + 2 + 64 + 8 + 32;  // 4 bytes

    int iter = col_in_block / 64;    // 0..3  (ib32 = 2*iter)
    int within = col_in_block % 64;  // 0..63
    int sub = within / 32;           // 0 (even, db1) or 1 (odd, db2)
    int within_sub = within % 32;    // 0..31
    int l = within_sub / 8;          // 0..3
    int j = within_sub % 8;          // 0..7

    int qs_base = iter * 16 + sub * 8;
    int signs_idx = iter * 8 + sub * 4 + l;
    int qh_idx = iter * 2 + sub;

    float db = (sub == 0) ? d * (1 + 2 * (scales[iter] & 0xF)) : d * (1 + 2 * (scales[iter] >> 4));

    uint8_t qh_byte = qh[qh_idx];
    int grid1_idx = qs[qs_base + 2 * l + 0] | ((qh_byte << (8 - 2 * l)) & 256);
    int grid2_idx = qs[qs_base + 2 * l + 1] | ((qh_byte << (7 - 2 * l)) & 256);

    int grid_idx = (j < 4) ? grid1_idx : grid2_idx;
    int grid_elem = j & 3;  // j % 4

    const uint8_t* grid = reinterpret_cast<const uint8_t*>(&c_iq3s_grid[grid_idx]);
    uint8_t sign_byte = signs[signs_idx];

    out[idx] =
        db * static_cast<float>(grid[grid_elem]) * (sign_byte & c_kmask_iq2xs[j] ? -1.f : 1.f);
}

void launch_embedding_iq3_s(const void* q_weight, const int32_t* indices, float* out,
                            int num_indices, int embed_dim, int vocab_size, bool transposed,
                            cudaStream_t stream) {
    ensure_iq3_s_tables();
    const int row_len = transposed ? vocab_size : embed_dim;
    int64_t total = (int64_t)num_indices * embed_dim;
    int threads = 256;
    int64_t blocks = (total + threads - 1) / threads;
    embedding_iq3_s_kernel<<<blocks, threads, 0, stream>>>(static_cast<const uint8_t*>(q_weight),
                                                           indices, out, num_indices, embed_dim,
                                                           vocab_size, row_len, transposed);
}

// =========================================================================
// IQ4_NL CUDA Dequantization
// block_iq4_nl: fp16 d (2B) + 16*qs nibble-packed (16B) = 18B per 32 elements
// Uses non-linear lookup table kvalues_iq4nl
// =========================================================================

__constant__ int8_t c_kvalues_iq4nl[16];

static bool iq4_nl_tables_uploaded = false;

static void ensure_iq4_nl_tables() {
    if (iq4_nl_tables_uploaded)
        return;
    static const int8_t h_kvalues_iq4nl[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    };
    cudaMemcpyToSymbol(c_kvalues_iq4nl, h_kvalues_iq4nl, sizeof(h_kvalues_iq4nl));
    iq4_nl_tables_uploaded = true;
}

__global__ void dequant_iq4_nl_matrix_kernel(const uint8_t* __restrict__ q_data,
                                             float* __restrict__ out, int N, int K) {
    const int IQ4_NL_BLOCK_SIZE = 18;
    int blocks_per_row = (K + 31) / 32;

    // 2D grid: row = blockIdx.y, col = blockIdx.x*blockDim.x+tid.
    // Avoids int division by K (non-power-of-two, e.g. 2304) per element.
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= K || row >= N)
        return;
    int idx = row * K + col;

    int bi = col / 32;
    int col_in_block = col % 32;

    const uint8_t* row_ptr = q_data + (int64_t)row * blocks_per_row * IQ4_NL_BLOCK_SIZE;
    const uint8_t* block_ptr = row_ptr + bi * IQ4_NL_BLOCK_SIZE;

    float d = __half2float(
        reinterpret_cast<const __half&>(*reinterpret_cast<const uint16_t*>(block_ptr)));
    const uint8_t* qs = block_ptr + 2;

    // IQ4_NL: qs[i] low nibble → element i, qs[i] high nibble → element i+16
    int nibble_idx = col_in_block < 16 ? col_in_block : col_in_block - 16;
    int8_t val;
    if (col_in_block < 16) {
        val = c_kvalues_iq4nl[qs[nibble_idx] & 0x0F];
    } else {
        val = c_kvalues_iq4nl[(qs[nibble_idx] >> 4) & 0x0F];
    }
    out[idx] = d * static_cast<float>(val);
}

void launch_dequant_iq4_nl_matrix(const void* q_data, float* out, int N, int K,
                                  cudaStream_t stream) {
    ensure_iq4_nl_tables();
    int threads = 256;
    dim3 blocks((K + threads - 1) / threads, N);
    dequant_iq4_nl_matrix_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const uint8_t*>(q_data), out, N, K);
}

// ---- GPU Repeat Penalty ----
// Applies repeat penalty in-place on GPU logits.
// Each thread handles one token_id from history, scattering to logits[tid].
__global__ void repeat_penalty_kernel(float* __restrict__ logits,
                                      const int32_t* __restrict__ token_history, int n_history,
                                      float penalty, int vocab_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_history) {
        int tid = token_history[idx];
        if (tid >= 0 && tid < vocab_size) {
            float val = logits[tid];
            logits[tid] = (val > 0.0f) ? (val / penalty) : (val * penalty);
        }
    }
}

void launch_repeat_penalty(float* logits, const int32_t* token_history, int n_history,
                           float penalty, int vocab_size, cudaStream_t stream) {
    if (n_history <= 0 || penalty == 1.0f)
        return;
    int threads = 256;
    int blocks = (n_history + threads - 1) / threads;
    repeat_penalty_kernel<<<blocks, threads, 0, stream>>>(logits, token_history, n_history, penalty,
                                                          vocab_size);
}

// ---- Graph-capture KV row write (decode, seq_len == 1) ----
//
// Typed CPY_K (cpy_k_kernel_dst) backing: writes one K row and one V row into
// their stores. The write row comes from *dev_row when non-null (CUDA Graph
// replay reads the refreshed device scalar) else from host_row (plain execute
// path). dtype_code = static_cast<int>(KVCacheDType); FP32 stores copy
// straight through, F16 stores take the single-kernel round trip: quantize to
// __half in the store AND dequantize back to the FP32 mirror, so both the
// native-F16 and the FP32 readers stay coherent after the write. Q4_0 stores
// do the same with 18-byte blocks (fp16 scale + packed nibbles) and require a
// non-null mirror, which is what the decode attention node reads.

__global__ void kv_rows_write_f32_kernel(const float* __restrict__ k_row,
                                         const float* __restrict__ v_row,
                                         float* __restrict__ k_store, float* __restrict__ v_store,
                                         int kv_dim, int max_rows,
                                         const int64_t* __restrict__ dev_row, int64_t host_row) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kv_dim)
        return;
    // row = pos % max_rows: 非 ring 层 max_rows = 总容量 > pos（恒等于 pos）；
    // ring 层 max_rows = 窗口大小，写行环绕 —— 捕获安全（max_rows 在构建期烘焙）。
    int64_t row = dev_row ? *dev_row : host_row;
    if (max_rows > 0)
        row %= max_rows;
    k_store[row * kv_dim + i] = k_row[i];
    v_store[row * kv_dim + i] = v_row[i];
}

__global__ void kv_rows_write_f16_kernel(const float* __restrict__ k_row,
                                         const float* __restrict__ v_row,
                                         __half* __restrict__ k_store, __half* __restrict__ v_store,
                                         float* __restrict__ k_mirror, float* __restrict__ v_mirror,
                                         int kv_dim, int max_rows,
                                         const int64_t* __restrict__ dev_row, int64_t host_row) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kv_dim)
        return;
    int64_t row = dev_row ? *dev_row : host_row;
    if (max_rows > 0)
        row %= max_rows;
    const __half kh = __float2half(k_row[i]);
    const __half vh = __float2half(v_row[i]);
    k_store[row * kv_dim + i] = kh;
    v_store[row * kv_dim + i] = vh;
    if (k_mirror)
        k_mirror[row * kv_dim + i] = __half2float(kh);
    if (v_mirror)
        v_mirror[row * kv_dim + i] = __half2float(vh);
}

// Q4_0 store (18-byte blocks: fp16 scale + 16 packed bytes), decoded by the
// graph path. One block per row write; thread `t` owns q4_0 block t of the row.
// The row is quantized with exactly the same arithmetic as
// quantize_q4_0_matrix_kernel, then each block is dequantized with exactly the
// same arithmetic as dequant_q4_0_matrix_kernel into the FP32 mirror attention
// reads — so (store bytes, mirror values) are bit-identical to the imperative
// update() + dequantize_layer() pair the closure path runs.
__device__ __forceinline__ void kv_q4_0_write_block(const float* __restrict__ src, int n,
                                                    uint8_t* __restrict__ blk,
                                                    float* __restrict__ deq) {
    float amax = 0.0f;
    for (int i = 0; i < n; ++i)
        amax = fmaxf(amax, fabsf(src[i]));
    float d = amax / -8.0f;
    if (d == 0.0f)
        d = -1.0f;
    const float id = 1.0f / d;
    __half scale_half = __float2half(d);
    uint16_t s;
    memcpy(&s, &scale_half, sizeof(uint16_t));
    *reinterpret_cast<uint16_t*>(blk) = s;
    uint8_t* qs = blk + 2;
    for (int i = 0; i < 16; ++i) {
        const float x0 = (i < n) ? src[i] * id : 0.0f;
        const float x1 = (i + 16 < n) ? src[i + 16] * id : 0.0f;
        const uint8_t xi0 = (uint8_t)min(15, max(0, (int)(x0 + 8.5f)));
        const uint8_t xi1 = (uint8_t)min(15, max(0, (int)(x1 + 8.5f)));
        qs[i] = (uint8_t)((xi0 & 0x0F) | ((xi1 & 0x0F) << 4));
    }
    // Dequantize the bytes we just wrote (NOT `d`): the imperative reader
    // decodes the rounded fp16 scale from the store, so mirror must too.
    const float scale = __half2float(reinterpret_cast<const __half&>(s));
    for (int j = 0; j < n; ++j)
        deq[j] = static_cast<float>(q4_unpack(qs, j)) * scale;
}

__global__ void kv_rows_write_q4_0_kernel(
    const float* __restrict__ k_row, const float* __restrict__ v_row, uint8_t* __restrict__ k_store,
    uint8_t* __restrict__ v_store, float* __restrict__ k_mirror, float* __restrict__ v_mirror,
    int kv_dim, int max_rows, const int64_t* __restrict__ dev_row, int64_t host_row) {
    constexpr int kBlockElems = 32;
    constexpr int kBlockBytes = 18;  // fp16 scale + 16 packed nibbles
    const int num_blocks_row = (kv_dim + kBlockElems - 1) / kBlockElems;

    int64_t row = dev_row ? *dev_row : host_row;
    if (max_rows > 0)
        row %= max_rows;

    uint8_t* kq_row = k_store + row * static_cast<int64_t>(num_blocks_row) * kBlockBytes;
    uint8_t* vq_row = v_store + row * static_cast<int64_t>(num_blocks_row) * kBlockBytes;
    float* km_row = k_mirror + row * kv_dim;
    float* vm_row = v_mirror + row * kv_dim;

    for (int bi = threadIdx.x; bi < num_blocks_row; bi += blockDim.x) {
        const int start = bi * kBlockElems;
        const int n = min(kBlockElems, kv_dim - start);
        kv_q4_0_write_block(k_row + start, n, kq_row + bi * kBlockBytes, km_row + start);
        kv_q4_0_write_block(v_row + start, n, vq_row + bi * kBlockBytes, vm_row + start);
    }
}

void launch_kv_rows_write(const float* k_row, const float* v_row, void* k_store, void* v_store,
                          void* k_mirror, void* v_mirror, const int64_t* dev_pos, int64_t host_row,
                          int kv_dim, int max_rows, int dtype_code, cudaStream_t stream) {
    if (!k_row || !v_row || !k_store || !v_store || kv_dim <= 0 || max_rows <= 0)
        return;
    int threads = 256;
    int blocks = (kv_dim + threads - 1) / threads;
    switch (dtype_code) {
    case 0:  // KVCacheDType::FP32 (cuda_kernels.h only forward-declares the enum)
        kv_rows_write_f32_kernel<<<blocks, threads, 0, stream>>>(
            k_row, v_row, static_cast<float*>(k_store), static_cast<float*>(v_store), kv_dim,
            max_rows, dev_pos, host_row);
        break;
    case 1:  // KVCacheDType::F16
        kv_rows_write_f16_kernel<<<blocks, threads, 0, stream>>>(
            k_row, v_row, static_cast<__half*>(k_store), static_cast<__half*>(v_store),
            static_cast<float*>(k_mirror), static_cast<float*>(v_mirror), kv_dim, max_rows, dev_pos,
            host_row);
        break;
    case 3:  // KVCacheDType::Q4_0
        if (!k_mirror || !v_mirror) {
            fprintf(stderr, "[ERROR] launch_kv_rows_write: Q4_0 store needs the FP32 mirror\n");
            break;
        }
        // One block per row: the row's q4_0 blocks are distributed over threads
        // (a q4_0 row is only a few hundred bytes; more blocks buys nothing).
        kv_rows_write_q4_0_kernel<<<1, threads, 0, stream>>>(
            k_row, v_row, static_cast<uint8_t*>(k_store), static_cast<uint8_t*>(v_store),
            static_cast<float*>(k_mirror), static_cast<float*>(v_mirror), kv_dim, max_rows, dev_pos,
            host_row);
        break;
    default:
        fprintf(stderr,
                "[ERROR] launch_kv_rows_write: unsupported KV dtype_code=%d "
                "(dst KV write supports FP32/F16/Q4_0 stores)\n",
                dtype_code);
        break;
    }
}

// ---- Ring-buffer KV gather (SWA layers, decode graph path) ----
// Produces a logically-ordered [window, kv_dim] view from the physically
// rotated store. See launch_ring_gather() doc comment in cuda_kernels.h.
// One-thread-per-element: the store is [window, kv_dim] (<=262KB for LFM3), so
// launching a single 256-thread block left the GPU massively under-utilized and
// each thread serialized kv_dim dependent loads -> ~720us per call. Gridding
// over every element saturates the SMs and hides memory latency (<0.3ms).
__global__ void ring_gather_kernel(const float* __restrict__ src, float* __restrict__ dst,
                                   int kv_dim, int window, const int64_t* __restrict__ dev_pos,
                                   int64_t host_row) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(window) * kv_dim;
    if (idx >= total)
        return;
    int64_t l = idx / kv_dim;  // logical row in [0, window)
    int c = static_cast<int>(idx % kv_dim);
    int64_t start_pos = dev_pos ? *dev_pos : host_row;
    int64_t filled = start_pos + 1;
    // Non-wrapped: rows [0 .. filled) already hold positions [0 .. start_pos]
    // in linear order. Wrapped: rotate so the oldest ((start_pos+1) % window)
    // comes first.
    int src_row;
    if (filled <= window) {
        src_row = static_cast<int>(l);
    } else {
        int64_t cursor = (start_pos + 1) % window;  // oldest position
        src_row = static_cast<int>((cursor + l) % window);
    }
    dst[idx] = src[static_cast<int64_t>(src_row) * kv_dim + c];
}

void launch_ring_gather(const float* src, float* dst, int kv_dim, int window,
                        const int64_t* dev_pos, int64_t host_row, cudaStream_t stream) {
    if (!src || !dst || kv_dim <= 0 || window <= 0)
        return;
    int64_t total = static_cast<int64_t>(window) * kv_dim;
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    ring_gather_kernel<<<blocks, threads, 0, stream>>>(src, dst, kv_dim, window, dev_pos, host_row);
}

// ---- Ring/linear KV gather (SWA layers, decode graph path) ----
// Generalized from launch_ring_gather(): when src_rows > 0 the source is a
// LINEAR (non-ring) store of that many rows and we gather the last `window`
// rows in logical order (SWA read-side window); when src_rows <= 0 we fall back
// to the rotated ring gather above. See launch_window_gather() doc in
// cuda_kernels.h.
__global__ void window_gather_kernel(const float* __restrict__ src, float* __restrict__ dst,
                                     int kv_dim, int window, int src_rows,
                                     const int64_t* __restrict__ dev_pos, int64_t host_row) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(window) * kv_dim;
    if (idx >= total)
        return;
    int64_t l = idx / kv_dim;  // logical row in [0, window)
    int c = static_cast<int>(idx % kv_dim);
    if (src_rows > 0) {
        // Linear tail-window: the most recent `window` rows of a linear source
        // of `src_rows` rows, in linear (logical) order.
        int64_t src_row = static_cast<int64_t>(src_rows) - window + l;
        dst[idx] = src[src_row * kv_dim + c];
        return;
    }
    // Ring rotation (identical to ring_gather_kernel).
    int64_t start_pos = dev_pos ? *dev_pos : host_row;
    int64_t filled = start_pos + 1;
    int src_row;
    if (filled <= window) {
        src_row = static_cast<int>(l);
    } else {
        int64_t cursor = (start_pos + 1) % window;  // oldest position
        src_row = static_cast<int>((cursor + l) % window);
    }
    dst[idx] = src[static_cast<int64_t>(src_row) * kv_dim + c];
}

void launch_window_gather(const float* src, float* dst, int kv_dim, int window, int src_rows,
                          const int64_t* dev_pos, int64_t host_row, cudaStream_t stream) {
    if (!src || !dst || kv_dim <= 0 || window <= 0)
        return;
    int64_t total = static_cast<int64_t>(window) * kv_dim;
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    window_gather_kernel<<<blocks, threads, 0, stream>>>(src, dst, kv_dim, window, src_rows,
                                                         dev_pos, host_row);
}

// ---- PTQ1_0 (Prism private ternary, GGUF type 143) ----
// One CUDA block handles one 1024-wide Hadamard block of one row: decode the
// eight 128-trit sub-blocks into shared memory, run an in-place FWHT, then
// apply the explicit sign vector and the 1/sqrt(1024) normalization. This
// undoes the rotation Prism folded into the stored weights, so every caller
// can treat the result as a plain FP32 weight matrix.
__global__ void dequant_ptq1_0_matrix_kernel(const uint8_t* __restrict__ q, float* __restrict__ out,
                                             const int32_t* __restrict__ signs, int N, int K) {
    constexpr int H = 1024;
    constexpr int B_BYTES = 28;
    constexpr int BLK = 128;
    const int row = blockIdx.x;
    const int hb = blockIdx.y;
    const int tid = threadIdx.x;
    __shared__ float s[H];
    const int qblocks_per_row = K / BLK;
    const uint8_t* row_q = q + static_cast<size_t>(row) * qblocks_per_row * B_BYTES;

    for (int e = tid; e < H; e += blockDim.x) {
        const int bi = hb * (H / BLK) + e / BLK;
        const int le = e % BLK;
        const uint8_t* b = row_q + bi * B_BYTES;
        const float d = __half2float(*reinterpret_cast<const __half*>(b + 26));
        int byte, level;
        if (le < 80) {
            byte = le % 16;
            level = le / 16;
        } else if (le < 120) {
            const int r = le - 80;
            byte = 16 + r % 8;
            level = r / 8;
        } else {
            const int r = le - 120;
            byte = 24 + r % 2;
            level = r / 2;
        }
        int p3 = 1;
        for (int l = 0; l < level; ++l)
            p3 *= 3;
        // Prism scales the base-3 code into [0,256); see
        // dequantize_row_ptq1_0 in ggml-quants.c and the CPU path above.
        const uint8_t q = static_cast<uint8_t>(b[byte] * p3);
        const int trit = ((static_cast<uint16_t>(q) * 3) >> 8) - 1;
        s[e] = d * static_cast<float>(trit);
    }
    __syncthreads();

    for (int h = 1; h < H; h <<= 1) {
        for (int i = tid; i < H / 2; i += blockDim.x) {
            const int grp = i / h, j = i % h;
            const int a = grp * 2 * h + j;
            const float u = s[a], v = s[a + h];
            s[a] = u + v;
            s[a + h] = u - v;
        }
        __syncthreads();
    }
    for (int j = tid; j < H; j += blockDim.x) {
        const int src = hb * H + j;
        const float sg = signs ? static_cast<float>(signs[src]) : 1.0f;
        int dst = src;
        // GDN v-grouped (prism.hadamard.gdn_v_grouped=1): only ssm_out
        // (K=6144) reads its value heads in tiled order. The CPU row-dequant
        // applies the inverse permutation after WHT+sign; mirror it here so
        // the CUDA whole-matrix dequant produces the identical row layout.
        if (K == 6144) {
            const int i0 = src % 128;
            const int t = src / 128;
            const int i2 = t % 3;
            const int i1 = t / 3;
            dst = i0 + i1 * 128 + i2 * 2048;
        }
        out[static_cast<size_t>(row) * K + dst] = s[j] * sg * (1.0f / 32.0f);
    }
}

// Upload the full Prism Hadamard sign table exactly once (device side) and
// return the device pointer. Safe to call from any launch; the allocation is
// cached in a file-scope static. Used by both the whole-matrix dequant and the
// fused PTQ1_0 GEMV kernels.
static int32_t* ptq1_device_signs() {
    static int32_t* d_signs = nullptr;
    if (!d_signs) {
        int n_all = 0;
        const int32_t* h_all = forge::ops::ptq1_0_hadamard_all(&n_all);
        if (h_all && n_all > 0) {
            if (cudaMalloc(&d_signs, static_cast<size_t>(n_all) * sizeof(int32_t)) == cudaSuccess) {
                cudaMemcpy(d_signs, h_all, static_cast<size_t>(n_all) * sizeof(int32_t),
                           cudaMemcpyHostToDevice);
            } else {
                d_signs = nullptr;
            }
        }
    }
    return d_signs;
}

void launch_dequant_ptq1_0_matrix(const void* q_data, float* out, int N, int K,
                                  cudaStream_t stream) {
    const int32_t* d_signs = ptq1_device_signs();
    const int off = forge::ops::ptq1_0_hadamard_offset(K);
    const int32_t* signs_dev = (d_signs && off >= 0) ? d_signs + off : nullptr;
    if (K % 1024 != 0)
        return;
    dim3 grid(N, K / 1024);
    dequant_ptq1_0_matrix_kernel<<<grid, 256, 0, stream>>>(static_cast<const uint8_t*>(q_data), out,
                                                           signs_dev, N, K);
}

// ---- Fused PTQ1_0 GEMV with ACTIVATION-SIDE WHT ----
// Mirrors the verified CPU path (ptq1_0_prepare_activation + ptq1_0_row_dot):
// the Walsh-Hadamard transform (per 1024-block) plus sign + GDN perm live on the
// ACTIVATION, computed ONCE per matmul and shared across all N output rows. Each
// row is then a plain ternary dot with the transformed activation. This removes
// the per-row WHT that dominated the earlier weight-side fused kernel (N rows x
// K.logK ops) and, combined with no FP32 weight materialization, is what lets the
// whole model fit on the 6GB GPU.
static float* ptq1_device_rx(size_t need_bytes, size_t* have_bytes) {
    static float* d_rx = nullptr;
    static size_t cap = 0;
    if (need_bytes > cap) {
        if (d_rx)
            cudaFree(d_rx);
        if (cudaMalloc(&d_rx, need_bytes) == cudaSuccess)
            cap = need_bytes;
        else {
            d_rx = nullptr;
            cap = 0;
        }
    }
    *have_bytes = cap;
    return d_rx;
}

// rx = (GDN perm inverse of x) . sign   (no WHT / no scaling yet)
__global__ void ptq1_0_perm_sign_kernel(const float* __restrict__ x,
                                        const int32_t* __restrict__ signs, float* __restrict__ rx,
                                        int K, int no_gdn_perm) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (k >= K)
        return;
    const float* xr = x + static_cast<size_t>(m) * K;
    float* rxr = rx + static_cast<size_t>(m) * K;
    float v = xr[k];
    if (K == 6144 && !no_gdn_perm) {
        const int i0 = k % 128;
        const int t = k / 128;
        const int i2 = t % 3;
        const int i1 = t / 3;
        const int q_idx = i0 + i1 * 128 + i2 * 2048;
        v = xr[q_idx];
    }
    const float s = signs ? static_cast<float>(signs[k]) : 1.0f;
    rxr[k] = v * s;
}

// In-place Walsh-Hadamard (per 1024-block) + 1/32 scaling.
__global__ void ptq1_0_wht_kernel(float* __restrict__ rx, int K) {
    constexpr int H = 1024;
    const int m = blockIdx.y;
    const int hb = blockIdx.x;
    const size_t off = static_cast<size_t>(m) * K + static_cast<size_t>(hb) * H;
    __shared__ float s[H];
    const int tid = threadIdx.x;
    for (int e = tid; e < H; e += blockDim.x)
        s[e] = rx[off + e];
    __syncthreads();
    // Butterfly index b in [0, H/2): group base (b/h)*2h, lane b%h. Processing
    // butterflies in parallel is bit-identical because the groups at each stage
    // touch disjoint pairs, so no element sees a different operation order.
    //
    // The old form looped `i` over groups and `j = tid; j < h` inside, so at
    // h=1 a single thread ran 512 butterflies while 255 lanes idled: ~67us of
    // GPU time per call on the 4050, i.e. the dominant fixed cost of every
    // PTQ1_0 GEMV. This form is H/2 butterflies per stage spread over the block.
#pragma unroll
    for (int h = 1; h < H; h <<= 1) {
        for (int b = tid; b < H / 2; b += blockDim.x) {
            const int i = (b / h) * (2 * h) + (b % h);
            const float a = s[i], c = s[i + h];
            s[i] = a + c;
            s[i + h] = a - c;
        }
        __syncthreads();
    }
    const float inv = 1.0f / 32.0f;
    for (int e = tid; e < H; e += blockDim.x)
        rx[off + e] = s[e] * inv;
}

// M == 1 ternary dot: y[row] = sum d * trit * rx[natural index]
__global__ void ptq1_0_gemv_act_kernel(const uint8_t* __restrict__ q, const float* __restrict__ rx,
                                       float* __restrict__ y, int N, int K) {
    constexpr int BLK = 128, B_BYTES = 28;
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float red[256];
    const int qblocks_per_row = K / BLK;
    const uint8_t* row_q = q + static_cast<size_t>(row) * qblocks_per_row * B_BYTES;
    float acc = 0.0f;
    for (int bi = 0; bi < qblocks_per_row; ++bi) {
        const uint8_t* b = row_q + bi * B_BYTES;
        const float d = __half2float(*reinterpret_cast<const __half*>(b + 26));
        const int base = bi * BLK;
        for (int e = tid; e < BLK; e += blockDim.x) {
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
            int p3 = 1;
            for (int l = 0; l < level; ++l)
                p3 *= 3;
            const uint8_t qv = static_cast<uint8_t>(b[byte] * p3);
            const int trit = ((static_cast<uint16_t>(qv) * 3) >> 8) - 1;
            acc += d * static_cast<float>(trit) * rx[base + e];
        }
    }
    red[tid] = acc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride)
            red[tid] += red[tid + stride];
        __syncthreads();
    }
    if (tid == 0)
        y[row] = red[0];
}

// M > 1 ternary dot (prefill): one block per (output row, batch row).
__global__ void ptq1_0_gemv_act_batch_kernel(const uint8_t* __restrict__ q,
                                             const float* __restrict__ rx, float* __restrict__ y,
                                             int M, int K, int N) {
    constexpr int BLK = 128, B_BYTES = 28;
    const int row = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    __shared__ float red[256];
    const int qblocks_per_row = K / BLK;
    const uint8_t* row_q = q + static_cast<size_t>(row) * qblocks_per_row * B_BYTES;
    const float* rxr = rx + static_cast<size_t>(m) * K;
    float acc = 0.0f;
    for (int bi = 0; bi < qblocks_per_row; ++bi) {
        const uint8_t* b = row_q + bi * B_BYTES;
        const float d = __half2float(*reinterpret_cast<const __half*>(b + 26));
        const int base = bi * BLK;
        for (int e = tid; e < BLK; e += blockDim.x) {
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
            int p3 = 1;
            for (int l = 0; l < level; ++l)
                p3 *= 3;
            const uint8_t qv = static_cast<uint8_t>(b[byte] * p3);
            const int trit = ((static_cast<uint16_t>(qv) * 3) >> 8) - 1;
            acc += d * static_cast<float>(trit) * rxr[base + e];
        }
    }
    red[tid] = acc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride)
            red[tid] += red[tid + stride];
        __syncthreads();
    }
    if (tid == 0)
        y[static_cast<size_t>(m) * N + row] = red[0];
}

// M == 1 dp4a GEMV: one warp per output row, dp4a dot of ternary weights with the
// Q8_1-quantized (WHT-transformed) activation. Numerics match the FP32 ternary-dot
// path to within Q8_1 quantization precision.
__global__ void gemv_ptq1_0_q8_1_kernel_legacy(const block_q8_1_gemv* __restrict__ x_q8,
                                               const uint8_t* __restrict__ q_weight,
                                               float* __restrict__ out, int K, int N) {
    constexpr int BLK_E = 128, BLK_B = 28, Q8S = 4;
    const int num_wblocks = K / BLK_E;
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    if (warp_id >= N)
        return;
    const uint8_t* row_ptr = q_weight + static_cast<size_t>(warp_id) * num_wblocks * BLK_B;
    float sum = 0.0f;
    const int blocks_per_thread = (num_wblocks + 31) / 32;
    for (int b = 0; b < blocks_per_thread; ++b) {
        const int bi = b * 32 + lane;
        if (bi >= num_wblocks)
            break;
        sum += vec_dot_ptq1_0_q8_1_ref(row_ptr + bi * BLK_B, x_q8 + bi * Q8S);
    }
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);
    if (lane == 0)
        out[warp_id] = sum;
}

// Vectorized weight load: a PTQ1_0 row is 28 bytes per 128-element block, so
// the whole row (1120 bytes at K=5120) is a multiple of 16 and can be read as
// coalesced uint4 loads. The warp stages its own row(s) in shared memory with
// all 32 lanes, then every lane runs the exact dp4a dot on its blocks.
//
// RPW output rows per warp: the single-row form issues only one dependent
// weight stream per warp, which measures ~54 GB/s at DRAM scale on the 4050
// while the two-stream FFN gate+up kernel reaches ~114 GB/s. Doubling the rows
// per warp restores the second independent load stream (and the x_q8 reuse),
// with the same per-row accumulation order, so outputs stay bit-identical.
// Requires RPW*num_wblocks*BLK_B % 16 == 0; the launcher falls back otherwise.
template <int RPW>
__global__ void gemv_ptq1_0_q8_1_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                        const uint8_t* __restrict__ q_weight,
                                        float* __restrict__ out, int K, int N, int row_u4) {
    constexpr int BLK_E = 128, BLK_B = 28, Q8S = 4;
    constexpr int WARPS_PER_BLOCK = 8;
    const int num_wblocks = K / BLK_E;
    const int row_bytes = row_u4 * 16;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * WARPS_PER_BLOCK + warp) * RPW;
    if (n0 >= N)
        return;
    const int nr = (N - n0 < RPW) ? (N - n0) : RPW;

    extern __shared__ uint4 smem4[];
    uint4* warp_smem = smem4 + (size_t)warp * (size_t)(RPW * row_u4);
    // Rows are contiguous in the transposed weight, so staging RPW of them is a
    // single coalesced sweep.
    const uint4* base4 = reinterpret_cast<const uint4*>(q_weight + (size_t)n0 * row_bytes);
    const int total_u4 = nr * row_u4;
    for (int c = lane; c < total_u4; c += 32)
        warp_smem[c] = base4[c];
    __syncwarp();

    const uint8_t* row_smem = reinterpret_cast<const uint8_t*>(warp_smem);
    float sum[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r)
        sum[r] = 0.0f;
    for (int bi = lane; bi < num_wblocks; bi += 32) {
        const block_q8_1_gemv* xb = x_q8 + (size_t)bi * Q8S;
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            if (r < nr)
                sum[r] += vec_dot_ptq1_0_q8_1(row_smem + (size_t)r * row_bytes + bi * BLK_B, xb);
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        if (r >= nr)
            break;
        float v = sum[r];
        v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
        if (lane == 0)
            out[n0 + r] = v;
    }
}

// Direct-global form of the same two-rows-per-warp dot: identical math and
// reduction order, but weights are read straight from global instead of being
// staged through shared memory. The FFN gate+up kernel reads global directly
// and reaches ~117 GB/s at DRAM scale, while the shared-staging form tops out
// near 68 GB/s, so both forms are kept and benchmarked.
template <int RPW>
__global__ void gemv_ptq1_0_q8_1_kernel_direct(const block_q8_1_gemv* __restrict__ x_q8,
                                               const uint8_t* __restrict__ q_weight,
                                               float* __restrict__ out, int K, int N) {
    constexpr int BLK_E = 128, BLK_B = 28, Q8S = 4;
    constexpr int WARPS_PER_BLOCK = 8;
    const int num_wblocks = K / BLK_E;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * WARPS_PER_BLOCK + warp) * RPW;
    if (n0 >= N)
        return;
    const int nr = (N - n0 < RPW) ? (N - n0) : RPW;
    const uint8_t* row0 = q_weight + (size_t)n0 * num_wblocks * BLK_B;
    const uint8_t* row1 = row0 + (size_t)num_wblocks * BLK_B;
    float s0 = 0.0f, s1 = 0.0f;
    for (int bi = lane; bi < num_wblocks; bi += 32) {
        const block_q8_1_gemv* xb = x_q8 + (size_t)bi * Q8S;
        s0 += vec_dot_ptq1_0_q8_1(row0 + bi * BLK_B, xb);
        if (nr > 1)
            s1 += vec_dot_ptq1_0_q8_1(row1 + bi * BLK_B, xb);
    }
    s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 16);
    s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 8);
    s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 4);
    s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 2);
    s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 1);
    if (lane == 0)
        out[n0] = s0;
    if (nr > 1) {
        s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 16);
        s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 8);
        s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 4);
        s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 2);
        s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 1);
        if (lane == 0)
            out[n0 + 1] = s1;
    }
}

// M > 1 dp4a GEMV (prefill): one warp per (output row, batch row).
__global__ void gemv_ptq1_0_q8_1_batch_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                              const uint8_t* __restrict__ q_weight,
                                              float* __restrict__ out, int M, int K, int N) {
    constexpr int BLK_E = 128, BLK_B = 28, Q8S = 4;
    const int num_wblocks = K / BLK_E;
    const int num_q8_row = K / 32;
    const int total = M * N;
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    if (warp_id >= total)
        return;
    const int m = warp_id / N;
    const int n = warp_id % N;
    const block_q8_1_gemv* x_row = x_q8 + static_cast<size_t>(m) * num_q8_row;
    const uint8_t* w_row = q_weight + static_cast<size_t>(n) * num_wblocks * BLK_B;
    float sum = 0.0f;
    const int blocks_per_thread = (num_wblocks + 31) / 32;
    for (int b = 0; b < blocks_per_thread; ++b) {
        const int bi = b * 32 + lane;
        if (bi >= num_wblocks)
            break;
        sum += vec_dot_ptq1_0_q8_1(w_row + bi * BLK_B, x_row + bi * Q8S);
    }
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 16);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 8);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 4);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 2);
    sum += __shfl_down_sync(0xFFFFFFFF, sum, 1);
    if (lane == 0)
        out[static_cast<size_t>(m) * N + n] = sum;
}

// Shared launch: transform activation once (perm + sign + WHT — the
// "activation-side WHT" path), then either the exact FP32 ternary-dot
// (FORGE_PTQ1_FP32) or the Q8_1 + dp4a dot. The Q8_1 quantization of rx is what
// lets the ternary dot use integer (dp4a) throughput instead of scalar FP32 MACs.
static void ptq1_launch_gemv(const float* x, const void* q_weight, float* out, int M, int K, int N,
                             cudaStream_t stream) {
    const int32_t* d_signs = ptq1_device_signs();
    const int off = forge::ops::ptq1_0_hadamard_offset(K);
    const int32_t* signs_dev = (d_signs && off >= 0) ? d_signs + off : nullptr;
    if (K % 1024 != 0)
        return;
    const int no_gdn = std::getenv("FORGE_PTQ1_NO_GDN_PERM") ? 1 : 0;
    const int no_wht = std::getenv("FORGE_PTQ1_NO_HADAMARD") ? 1 : 0;
    const size_t need = static_cast<size_t>(M) * K * sizeof(float);
    size_t have = 0;
    float* rx = ptq1_device_rx(need, &have);
    if (!rx)
        return;
    const int num_hb = K / 1024;
    ptq1_0_perm_sign_kernel<<<dim3((K + 255) / 256, M), 256, 0, stream>>>(x, signs_dev, rx, K,
                                                                          no_gdn);
    if (!no_wht)
        ptq1_0_wht_kernel<<<dim3(num_hb, M), 256, 0, stream>>>(rx, K);

    if (std::getenv("FORGE_PTQ1_FP32")) {
        if (M == 1)
            ptq1_0_gemv_act_kernel<<<dim3(N), 256, 0, stream>>>(
                static_cast<const uint8_t*>(q_weight), rx, out, N, K);
        else
            ptq1_0_gemv_act_batch_kernel<<<dim3(N, M), 256, 0, stream>>>(
                static_cast<const uint8_t*>(q_weight), rx, out, M, K, N);
        return;
    }

    // Q8_1 + dp4a path: quantize the transformed activation, then ternary-dot.
    block_q8_1_gemv* x_q8 = gemv_take_x_q8(rx, K, M, stream);
    if (!x_q8)
        return;
    const int warps_per_block = 8;
    const int threads = warps_per_block * 32;
    if (M == 1) {
        const int num_wblocks = K / 128;
        const int row_bytes = num_wblocks * 28;
        // Vector staging needs a 16B-aligned row (K % 512 == 0 here) and must
        // fit the per-block shared slice. Prefer two rows per warp (second
        // independent weight stream -> ~2x DRAM bandwidth on this GPU), fall
        // back to one row, then to the scalar-load legacy kernel.
        const bool align_ok = (row_bytes % 16 == 0);
        const size_t smem1 = (size_t)warps_per_block * row_bytes;
        const size_t smem2 = 2 * smem1;
        const int grid_rpw2 = (N + warps_per_block * 2 - 1) / (warps_per_block * 2);
        const int grid_rpw1 = (N + warps_per_block - 1) / warps_per_block;
        if (std::getenv("FORGE_NO_PTQ1_VECLOAD") || !align_ok) {
            gemv_ptq1_0_q8_1_kernel_legacy<<<grid_rpw1, threads, 0, stream>>>(
                x_q8, static_cast<const uint8_t*>(q_weight), out, K, N);
        } else if (!std::getenv("FORGE_PTQ1_SMEM_STAGE")) {
            // Default: read weights straight from global. Measured ~10-15%
            // faster than shared staging at N=17408/69632 and on the head.
            gemv_ptq1_0_q8_1_kernel_direct<2><<<grid_rpw2, threads, 0, stream>>>(
                x_q8, static_cast<const uint8_t*>(q_weight), out, K, N);
        } else if (smem2 <= 48 * 1024) {
            gemv_ptq1_0_q8_1_kernel<2><<<grid_rpw2, threads, smem2, stream>>>(
                x_q8, static_cast<const uint8_t*>(q_weight), out, K, N, row_bytes / 16);
        } else if (smem1 <= 48 * 1024) {
            gemv_ptq1_0_q8_1_kernel<1><<<grid_rpw1, threads, smem1, stream>>>(
                x_q8, static_cast<const uint8_t*>(q_weight), out, K, N, row_bytes / 16);
        } else {
            gemv_ptq1_0_q8_1_kernel_legacy<<<grid_rpw1, threads, 0, stream>>>(
                x_q8, static_cast<const uint8_t*>(q_weight), out, K, N);
        }
    } else {
        const int total_warps = M * N;
        const int grid_blocks = (total_warps + warps_per_block - 1) / warps_per_block;
        gemv_ptq1_0_q8_1_batch_kernel<<<grid_blocks, threads, 0, stream>>>(
            x_q8, static_cast<const uint8_t*>(q_weight), out, M, K, N);
    }
}

// PTQ1_0 MMQ prefill (re-decode-per-row fallback): one warp owns a weight row
// and reuses it across up to four activation rows in the tile, instead of
// re-reading the ternary weight for every (m, n) pair in the batched GEMV path.
// The default path is mmq_ptq1_0_reuse_kernel below, which also hoists the trit
// decode across the tile rows. Selectable via FORGE_PTQ1_MMQ_NO_REUSE=1.
__global__ void mmq_ptq1_0_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                  const uint8_t* __restrict__ q_weight, float* __restrict__ out,
                                  int M, int K, int N) {
    constexpr int BLK_E = 128, BLK_B = 28, Q8S = 4;
    constexpr int ROWS_PER_BLOCK = 4;
    const int num_wblocks = K / BLK_E;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (warp >= ROWS_PER_BLOCK)
        return;
    const int n = blockIdx.x * ROWS_PER_BLOCK + warp;
    if (n >= N)
        return;
    const uint8_t* row = q_weight + (size_t)n * num_wblocks * BLK_B;

    const int m_start = blockIdx.y * ROWS_PER_BLOCK;
    const int m_end = min(m_start + ROWS_PER_BLOCK, M);
    for (int m = m_start; m < m_end; ++m) {
        const block_q8_1_gemv* x_row = x_q8 + (size_t)m * (K / 32);
        float sum = 0.0f;
        for (int bi = lane; bi < num_wblocks; bi += 32)
            sum += vec_dot_ptq1_0_q8_1(row + bi * BLK_B, x_row + bi * Q8S);
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, 16);
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, 8);
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, 4);
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, 2);
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, 1);
        if (lane == 0)
            out[(size_t)m * N + n] = sum;
    }
}

// PTQ1_0 MMQ variant that decodes each 128-element ternary weight block ONCE
// per warp and reuses the decoded int8 trits across MTILE activation rows.
// The base kernel above re-decodes the block for every (m) row, and the SWAR
// trit decode is instruction-issue bound, so for prefill this removes the
// dominant repeated work at the same dp4a count. The per-m accumulation order
// is unchanged (bi ascending, float add per block), so outputs stay bit-exact.
template <int MTILE>
__global__ void mmq_ptq1_0_reuse_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                        const uint8_t* __restrict__ q_weight,
                                        float* __restrict__ out, int M, int K, int N) {
    constexpr int BLK_E = 128, BLK_B = 28, Q8S = 4;
    constexpr int WARPS_PER_BLOCK = 8;
    const int num_wblocks = K / BLK_E;
    const int xstride = num_wblocks * Q8S;  // block_q8_1_gemv entries per m row
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (n >= N)
        return;
    const uint8_t* row = q_weight + (size_t)n * num_wblocks * BLK_B;

    const int m_start = blockIdx.y * MTILE;
    const int nm = min(MTILE, M - m_start);

    float sum[MTILE];
#pragma unroll
    for (int r = 0; r < MTILE; ++r)
        sum[r] = 0.0f;

    for (int bi = lane; bi < num_wblocks; bi += 32) {
        const uint8_t* wb = row + bi * BLK_B;
        // Decode the whole 128-element block into 32 packed int8x4 words once.
        int32_t packed[32];
        uint16_t d_bits;
        memcpy(&d_bits, wb + 26, sizeof(uint16_t));
        const float d = __half2float(reinterpret_cast<const __half&>(d_bits));
#pragma unroll
        for (int gi = 0; gi < 30; ++gi) {
            const int e = gi * 4;
            int byte0, level;
            if (e < 80) {
                byte0 = e % 16;
                level = e / 16;
            } else {
                const int r = e - 80;
                byte0 = 16 + (r % 8);
                level = r / 8;
            }
            uint32_t b4;
            memcpy(&b4, wb + byte0, sizeof(uint32_t));
            packed[gi] = ptq1_0_trits4_swar(b4, level);
        }
#pragma unroll
        for (int gi = 30; gi < 32; ++gi) {
            const int e = gi * 4;
            packed[gi] =
                static_cast<int32_t>(static_cast<uint8_t>(ptq1_0_trit_at(wb, e + 0))) |
                (static_cast<int32_t>(static_cast<uint8_t>(ptq1_0_trit_at(wb, e + 1))) << 8) |
                (static_cast<int32_t>(static_cast<uint8_t>(ptq1_0_trit_at(wb, e + 2))) << 16) |
                (static_cast<int32_t>(static_cast<uint8_t>(ptq1_0_trit_at(wb, e + 3))) << 24);
        }

#pragma unroll
        for (int r = 0; r < MTILE; ++r) {
            if (r >= nm)
                break;
            const block_q8_1_gemv* xb = x_q8 + (size_t)(m_start + r) * xstride + bi * Q8S;
            int sumi[4] = {0, 0, 0, 0};
#pragma unroll
            for (int gi = 0; gi < 32; ++gi) {
                const int sb = gi / 8;
                sumi[sb] = forge::cuda::forge_dp4a(packed[gi], get_int_b4(xb[sb].qs, gi - sb * 8),
                                                   sumi[sb]);
            }
            sum[r] += d * (xb[0].ds.x * sumi[0] + xb[1].ds.x * sumi[1] + xb[2].ds.x * sumi[2] +
                           xb[3].ds.x * sumi[3]);
        }
    }

#pragma unroll
    for (int r = 0; r < MTILE; ++r) {
        if (r >= nm)
            break;
        float v = sum[r];
        v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
        if (lane == 0)
            out[(size_t)(m_start + r) * N + n] = v;
    }
}

void launch_mmq_ptq1_0(const float* x, const void* q_weight, float* out, int M, int K, int N,
                       cudaStream_t stream) {
    if (K % 1024 != 0 || M <= 1)
        return;
    const int32_t* d_signs = ptq1_device_signs();
    const int off = forge::ops::ptq1_0_hadamard_offset(K);
    const int32_t* signs_dev = (d_signs && off >= 0) ? d_signs + off : nullptr;
    const int no_gdn = std::getenv("FORGE_PTQ1_NO_GDN_PERM") ? 1 : 0;
    const int no_wht = std::getenv("FORGE_PTQ1_NO_HADAMARD") ? 1 : 0;
    size_t have = 0;
    float* rx = ptq1_device_rx((size_t)M * K * sizeof(float), &have);
    if (!rx)
        return;
    ptq1_0_perm_sign_kernel<<<dim3((K + 255) / 256, M), 256, 0, stream>>>(x, signs_dev, rx, K,
                                                                          no_gdn);
    if (!no_wht)
        ptq1_0_wht_kernel<<<dim3(K / 1024, M), 256, 0, stream>>>(rx, K);
    block_q8_1_gemv* x_q8 = gemv_take_x_q8(rx, K, M, stream);
    if (!x_q8)
        return;
    // Default to the decode-once kernel; FORGE_PTQ1_MMQ_NO_REUSE=1 restores the
    // re-decode-per-row variant for A/B.
    if (std::getenv("FORGE_PTQ1_MMQ_NO_REUSE") == nullptr) {
        constexpr int MTILE = 8;
        dim3 grid8((N + 7) / 8, (M + MTILE - 1) / MTILE);
        mmq_ptq1_0_reuse_kernel<MTILE>
            <<<grid8, 256, 0, stream>>>(x_q8, static_cast<const uint8_t*>(q_weight), out, M, K, N);
        return;
    }
    constexpr int rows_per_block = 4;  // keep in sync with ROWS_PER_BLOCK
    dim3 grid((N + rows_per_block - 1) / rows_per_block, (M + rows_per_block - 1) / rows_per_block);
    mmq_ptq1_0_kernel<<<grid, 256, 0, stream>>>(x_q8, static_cast<const uint8_t*>(q_weight), out, M,
                                                K, N);
}

// Fused PTQ1_0 FFN gate+up for decode: one activation transform (perm+sign+
// WHT), one Q8_1 quantization, and one warp computes both the gate and up
// dot products before applying SiLU(gate)*up. Halves the PTQ1_0 projection
// launches and all per-call WHT work for the FFN pair.
__global__ void ffn_up_fused_ptq1_0_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                           const uint8_t* __restrict__ w_gate,
                                           const uint8_t* __restrict__ w_up,
                                           float* __restrict__ out, int K, int N) {
    constexpr int BLK_E = 128, BLK_B = 28, Q8S = 4;
    const int num_wblocks = K / BLK_E;
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x & 31;
    if (warp_id >= N)
        return;
    const uint8_t* gate_row = w_gate + (size_t)warp_id * num_wblocks * BLK_B;
    const uint8_t* up_row = w_up + (size_t)warp_id * num_wblocks * BLK_B;

    float sg = 0.0f, su = 0.0f;
    const int blocks_per_thread = (num_wblocks + 31) / 32;
    for (int b = 0; b < blocks_per_thread; ++b) {
        const int bi = b * 32 + lane;
        if (bi >= num_wblocks)
            break;
        sg += vec_dot_ptq1_0_q8_1(gate_row + bi * BLK_B, x_q8 + bi * Q8S);
        su += vec_dot_ptq1_0_q8_1(up_row + bi * BLK_B, x_q8 + bi * Q8S);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sg += __shfl_down_sync(0xFFFFFFFFu, sg, off);
        su += __shfl_down_sync(0xFFFFFFFFu, su, off);
    }
    if (lane == 0)
        out[warp_id] = (sg / (1.0f + expf(-sg))) * su;
}

// Fused PTQ1_0 FFN down + residual add for decode. RPW output rows per warp:
// a single dependent weight stream only reaches ~54 GB/s at DRAM scale on the
// 4050, while more independent streams reach >100 GB/s. Rows n0..n0+RPW-1 are
// contiguous in the transposed weight, and each row keeps its own accumulation
// order, so outputs stay bit-identical to the one-row form.
//
// RPW/WPB are runtime-tunable (FORGE_PTQ1_DOWN_RPW / FORGE_PTQ1_DOWN_WPB) and
// swept by tools/cuda_op_bench.cu. On the 4050 the fused kernel is flat across
// RPW 1-8 (~70-77 GB/s): extra rows per warp add pressure without raising the
// dependent-weight-stream bandwidth. The real lever is the generic direct GEMV
// fast path in the launcher below, so these knobs stay for A/B only.
template <int RPW, int WPB>
__global__ void ffn_down_fused_ptq1_0_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                             const uint8_t* __restrict__ w_down,
                                             const float* __restrict__ residual,
                                             float* __restrict__ out, int K, int N) {
    constexpr int BLK_E = 128, BLK_B = 28, Q8S = 4;
    const int num_wblocks = K / BLK_E;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * WPB + warp) * RPW;
    if (n0 >= N)
        return;
    const int nr = (N - n0 < RPW) ? (N - n0) : RPW;
    const int row_stride = num_wblocks * BLK_B;
    const uint8_t* row0 = w_down + (size_t)n0 * row_stride;
    // Hoist the per-row base addresses: the generic direct GEMV uses the same
    // `bi += 32` loop and is ~35% faster than the old blocks_per_thread form.
    // `__restrict__` on every element keeps the read-only (__ldg) load path:
    // without it an indexed pointer array loses the constant qualifier and
    // falls back to plain LDG.E.U8 (~70 GB/s instead of ~105 GB/s).
    const uint8_t* __restrict__ rows[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r)
        rows[r] = row0 + (size_t)r * row_stride;
    float s[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r)
        s[r] = 0.0f;
    for (int bi = lane; bi < num_wblocks; bi += 32) {
        const block_q8_1_gemv* xb = x_q8 + (size_t)bi * Q8S;
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            if (r < nr)
                s[r] += vec_dot_ptq1_0_q8_1(rows[r] + bi * BLK_B, xb);
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        if (r >= nr)
            break;
        float v = s[r];
        v += __shfl_down_sync(0xFFFFFFFFu, v, 16);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
        v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
        if (lane == 0)
            out[n0 + r] = v + residual[n0 + r];
    }
}

template <int RPW, int WPB>
static inline void launch_ffn_down_tuned(const block_q8_1_gemv* x_q8, const uint8_t* w_down,
                                         const float* residual, float* out, int K, int N,
                                         cudaStream_t stream) {
    const int grid_blocks = (N + WPB * RPW - 1) / (WPB * RPW);
    ffn_down_fused_ptq1_0_kernel<RPW, WPB>
        <<<grid_blocks, WPB * 32, 0, stream>>>(x_q8, w_down, residual, out, K, N);
}

static int ptq1_down_env_int(const char* name, int def, int lo, int hi) {
    const char* v = std::getenv(name);
    if (!v || !v[0])
        return def;
    const int n = std::atoi(v);
    return (n >= lo && n <= hi) ? n : def;
}

void launch_ffn_down_fused_ptq1_0(const float* x, const void* w_down, const float* residual,
                                  float* out, int K, int N, cudaStream_t stream) {
    stream = ::forge::cuda::route(stream);
    if (K % 1024 != 0)
        return;
    // Fast path: the generic direct GEMV keeps the read-only load path and two
    // rows per warp, which measures 0.190 ms vs 0.253 ms for the fused kernel at
    // the qwen3.5 shape (N=5120, K=17408); the extra residual pass is a few
    // microseconds. Opt out to A/B the tuned fused kernel below.
    if (std::getenv("FORGE_NO_PTQ1_DOWN_GENERIC") == nullptr) {
        ptq1_launch_gemv(x, w_down, out, 1, K, N, stream);
        launch_add_inplace(out, residual, N, stream);
        return;
    }
    const int32_t* d_signs = ptq1_device_signs();
    const int off = forge::ops::ptq1_0_hadamard_offset(K);
    const int32_t* signs_dev = (d_signs && off >= 0) ? d_signs + off : nullptr;
    const int no_gdn = std::getenv("FORGE_PTQ1_NO_GDN_PERM") ? 1 : 0;
    const int no_wht = std::getenv("FORGE_PTQ1_NO_HADAMARD") ? 1 : 0;
    size_t have = 0;
    float* rx = ptq1_device_rx((size_t)K * sizeof(float), &have);
    if (!rx)
        return;
    ptq1_0_perm_sign_kernel<<<(K + 255) / 256, 256, 0, stream>>>(x, signs_dev, rx, K, no_gdn);
    if (!no_wht)
        ptq1_0_wht_kernel<<<dim3(K / 1024, 1), 256, 0, stream>>>(rx, K);
    block_q8_1_gemv* x_q8 = gemv_take_x_q8(rx, K, 1, stream);
    if (!x_q8)
        return;
    const uint8_t* wd = static_cast<const uint8_t*>(w_down);
    const int rpw = ptq1_down_env_int("FORGE_PTQ1_DOWN_RPW", 1, 1, 8);
    const int wpb = ptq1_down_env_int("FORGE_PTQ1_DOWN_WPB", 8, 4, 16);
#define FORGE_FFN_DOWN_CASE(R, W)                                           \
    if (rpw == (R) && wpb == (W)) {                                         \
        launch_ffn_down_tuned<R, W>(x_q8, wd, residual, out, K, N, stream); \
        return;                                                             \
    }
    FORGE_FFN_DOWN_CASE(1, 4)
    FORGE_FFN_DOWN_CASE(1, 8)
    FORGE_FFN_DOWN_CASE(1, 16)
    FORGE_FFN_DOWN_CASE(2, 4)
    FORGE_FFN_DOWN_CASE(2, 8)
    FORGE_FFN_DOWN_CASE(2, 16)
    FORGE_FFN_DOWN_CASE(4, 4)
    FORGE_FFN_DOWN_CASE(4, 8)
    FORGE_FFN_DOWN_CASE(4, 16)
    FORGE_FFN_DOWN_CASE(8, 4)
    FORGE_FFN_DOWN_CASE(8, 8)
    FORGE_FFN_DOWN_CASE(8, 16)
#undef FORGE_FFN_DOWN_CASE
    // Out-of-range env values already collapse to the 1/8 default above.
    launch_ffn_down_tuned<1, 8>(x_q8, wd, residual, out, K, N, stream);
}

// Pair GEMV: two PTQ1_0 projections from the same activation with one WHT/Q8_1
// transform (qkv+z in linear attention, q+k in full attention).
__global__ void ptq1_0_pair_gemv_kernel(const block_q8_1_gemv* __restrict__ x_q8,
                                        const uint8_t* __restrict__ w1,
                                        const uint8_t* __restrict__ w2, float* __restrict__ out1,
                                        float* __restrict__ out2, int K, int N1, int N2) {
    constexpr int BLK_E = 128, BLK_B = 28, Q8S = 4;
    const int num_wblocks = K / BLK_E;
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x & 31;
    if (warp_id >= N1 && warp_id >= N2)
        return;
    const int blocks_per_thread = (num_wblocks + 31) / 32;
    float s1 = 0.0f, s2 = 0.0f;
    const uint8_t* r1 = (warp_id < N1) ? w1 + (size_t)warp_id * num_wblocks * BLK_B : nullptr;
    const uint8_t* r2 = (warp_id < N2) ? w2 + (size_t)warp_id * num_wblocks * BLK_B : nullptr;
    for (int b = 0; b < blocks_per_thread; ++b) {
        const int bi = b * 32 + lane;
        if (bi >= num_wblocks)
            break;
        if (r1)
            s1 += vec_dot_ptq1_0_q8_1(r1 + bi * BLK_B, x_q8 + bi * Q8S);
        if (r2)
            s2 += vec_dot_ptq1_0_q8_1(r2 + bi * BLK_B, x_q8 + bi * Q8S);
    }
    if (r1) {
        s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 16);
        s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 8);
        s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 4);
        s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 2);
        s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 1);
        if (lane == 0)
            out1[warp_id] = s1;
    }
    if (r2) {
        s2 += __shfl_down_sync(0xFFFFFFFFu, s2, 16);
        s2 += __shfl_down_sync(0xFFFFFFFFu, s2, 8);
        s2 += __shfl_down_sync(0xFFFFFFFFu, s2, 4);
        s2 += __shfl_down_sync(0xFFFFFFFFu, s2, 2);
        s2 += __shfl_down_sync(0xFFFFFFFFu, s2, 1);
        if (lane == 0)
            out2[warp_id] = s2;
    }
}

void launch_gemv_ptq1_0_pair(const float* x, const void* w1, const void* w2, float* out1,
                             float* out2, int K, int N1, int N2, cudaStream_t stream) {
    stream = ::forge::cuda::route(stream);
    if (K % 1024 != 0)
        return;
    const int32_t* d_signs = ptq1_device_signs();
    const int off = forge::ops::ptq1_0_hadamard_offset(K);
    const int32_t* signs_dev = (d_signs && off >= 0) ? d_signs + off : nullptr;
    const int no_gdn = std::getenv("FORGE_PTQ1_NO_GDN_PERM") ? 1 : 0;
    const int no_wht = std::getenv("FORGE_PTQ1_NO_HADAMARD") ? 1 : 0;
    size_t have = 0;
    float* rx = ptq1_device_rx((size_t)K * sizeof(float), &have);
    if (!rx)
        return;
    ptq1_0_perm_sign_kernel<<<(K + 255) / 256, 256, 0, stream>>>(x, signs_dev, rx, K, no_gdn);
    if (!no_wht)
        ptq1_0_wht_kernel<<<dim3(K / 1024, 1), 256, 0, stream>>>(rx, K);
    block_q8_1_gemv* x_q8 = gemv_take_x_q8(rx, K, 1, stream);
    if (!x_q8)
        return;
    const int warps_per_block = 8;
    const int n_max = N1 > N2 ? N1 : N2;
    const int grid_blocks = (n_max + warps_per_block - 1) / warps_per_block;
    ptq1_0_pair_gemv_kernel<<<grid_blocks, warps_per_block * 32, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(w1), static_cast<const uint8_t*>(w2), out1, out2, K, N1,
        N2);
}

void launch_ffn_up_fused_ptq1_0(const float* x, const void* w_gate, const void* w_up, float* out,
                                int K, int N, cudaStream_t stream) {
    stream = ::forge::cuda::route(stream);
    if (K % 1024 != 0)
        return;
    const int32_t* d_signs = ptq1_device_signs();
    const int off = forge::ops::ptq1_0_hadamard_offset(K);
    const int32_t* signs_dev = (d_signs && off >= 0) ? d_signs + off : nullptr;
    const int no_gdn = std::getenv("FORGE_PTQ1_NO_GDN_PERM") ? 1 : 0;
    const int no_wht = std::getenv("FORGE_PTQ1_NO_HADAMARD") ? 1 : 0;
    size_t have = 0;
    float* rx = ptq1_device_rx((size_t)K * sizeof(float), &have);
    if (!rx)
        return;
    ptq1_0_perm_sign_kernel<<<(K + 255) / 256, 256, 0, stream>>>(x, signs_dev, rx, K, no_gdn);
    if (!no_wht)
        ptq1_0_wht_kernel<<<dim3(K / 1024, 1), 256, 0, stream>>>(rx, K);
    block_q8_1_gemv* x_q8 = gemv_take_x_q8(rx, K, 1, stream);
    if (!x_q8)
        return;
    const int warps_per_block = 8;
    const int grid_blocks = (N + warps_per_block - 1) / warps_per_block;
    ffn_up_fused_ptq1_0_kernel<<<grid_blocks, warps_per_block * 32, 0, stream>>>(
        x_q8, static_cast<const uint8_t*>(w_gate), static_cast<const uint8_t*>(w_up), out, K, N);
}

void launch_gemv_ptq1_0(const float* x, const void* q_weight, float* out, int K, int N,
                        cudaStream_t stream) {
    ptq1_launch_gemv(x, q_weight, out, 1, K, N, stream);
}

void launch_gemv_ptq1_0_batch(const float* x, const void* q_weight, float* out, int M, int K, int N,
                              cudaStream_t stream) {
    ptq1_launch_gemv(x, q_weight, out, M, K, N, stream);
}

}  // namespace cuda
}  // namespace forge
