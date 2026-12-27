// =========================================================================
// Ampere/Ada Q4_0 INT8 TensorCore GEMM (dequant-on-the-fly), ported from
// llama.cpp's mmq.cuh / mmq-load-tiles.cuh / mmq-vec-dot.cuh / quantize.cu.
//
// Unlike the FP16 dequant + cuBLAS path, this keeps weights in Q4_0 the whole
// time: FP32 activations are quantized to Q8_1_mmq (144B per 128 K elements,
// with a half2(d, sum) per 32 K), and INT8 mma.sync.m16n8k32 computes the
// dot product with per-32-K weight/activation scales. No whole-weight FP16
// materialization.
//
// STATUS: numerically verified against CPU reference (rms_rel 3.65e-3, the
// Q8_1 activation quantization error), and reachable via cuda-op-bench
// FORGE_BENCH_MMA=1 / FORGE_AMPERE_J=64|128. NOT wired into the engine: on
// RTX 4050 Laptop at M=801/N=18944/K=3584 it measures 7.79 ms (J=128) vs
// 5.0 ms for dequant+cuBLAS CUBLAS_COMPUTE_16F, so it is currently slower than
// the FP16-acc path. Winding in llama.cpp's stream-k / fixup scheduling and
// K-loop pipelining would be needed to beat cuBLAS 16F; note llama.cpp's own
// force_mmq (1745 t/s pp512) and force_cublas (1696 t/s pp512) are nearly
// equal on this GPU, so the upside over cuBLAS 16F is small.
//
// Interface: launch_mmq_q4_0_ampere(const float* A [M,K], const void* W Q4_0
// [N,K], float* C [M,N], M, K, N, stream).
// =========================================================================
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace forge {
namespace cuda {

// Q8_1_mmq block: 16B ds4 (4 x half2(d, sum)) + 128B int8 qs = 144B / 128 K.
struct ampere_block_q8_1_mmq {
    __half2 ds4[4];
    int8_t qs[128];
};

// Quantize FP32 activation [M, K] -> transposed Q8_1_mmq [K/128][M][144B].
// Each thread handles 4 consecutive K values; 8 threads (32 K) share one
// half2(d, sum) scale, matching llama.cpp quantize_mmq_q8_1<DS4>.
__global__ void ampere_quantize_q8_1_kernel(const float* __restrict__ x,
                                             ampere_block_q8_1_mmq* __restrict__ y,
                                             int K, int M, int K_blocks) {
    const int m = blockIdx.y;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;  // 4-element group index
    const int i0 = t * 4;
    if (i0 >= K)
        return;
    const float4 xi = reinterpret_cast<const float4*>(x + (int64_t)m * K)[t];
    float amax = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
    float sum = xi.x + xi.y + xi.z + xi.w;
    // 8 threads per 32-K scale block -> shfl xor offsets 4,2,1
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, off, 32));
        sum += __shfl_xor_sync(0xFFFFFFFF, sum, off, 32);
    }
    const float d_inv = 127.0f / amax;
    const float d = 1.0f / d_inv;
    const char4 q = make_char4((int8_t)__float2int_rn(fminf(fmaxf(xi.x * d_inv, -127.0f), 127.0f)),
                               (int8_t)__float2int_rn(fminf(fmaxf(xi.y * d_inv, -127.0f), 127.0f)),
                               (int8_t)__float2int_rn(fminf(fmaxf(xi.z * d_inv, -127.0f), 127.0f)),
                               (int8_t)__float2int_rn(fminf(fmaxf(xi.w * d_inv, -127.0f), 127.0f)));

    const int kb = i0 / 128;         // which 128-K block
    const int iqs = i0 % 128;        // offset within block
    // transposed layout: y[kb * M + m]
    ampere_block_q8_1_mmq* blk = y + (int64_t)kb * M + m;
    reinterpret_cast<char4*>(blk->qs)[iqs / 4] = q;
    if (iqs % 32 == 0)
        blk->ds4[iqs / 32] = make_half2(__float2half(d), __float2half(sum));
}

// ---- minimal llama.cpp mma.cuh tile primitives (NVIDIA DATA_LAYOUT_I_MAJOR) ----
namespace detail {

template <int I_, int J_>
struct mma_tile {
    static constexpr int I = I_, J = J_, ne = I * J / 32;
    int x[ne];
    static __device__ __forceinline__ int get_i(int l) {
        if constexpr (I == 16 && J == 8) return ((l / 2) * 8) + (threadIdx.x / 4);
        else return threadIdx.x / 4;  // 8x8 B
    }
    static __device__ __forceinline__ int get_j(int l) {
        if constexpr (I == 16 && J == 8) return ((threadIdx.x % 4) * 2) + (l % 2);
        else return (l * 4) + (threadIdx.x % 4);  // 8x8 B
    }
};

// A = 16x32 int8 (16 weight rows x 32 K), loaded via ldmatrix.x4 from smem
// with stride sram_stride ints. Each thread's xs points to 16 bytes (4 ints).
__device__ __forceinline__ void load_ldmatrix(int (&dst)[4], const int* xs0, int stride) {
    const int* xs = xs0 + (threadIdx.x % 16) * stride + (threadIdx.x / 16) * 4;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3])
                 : "l"(xs));
}

__device__ __forceinline__ void load_generic(mma_tile<8, 8>& t, const int* __restrict__ xs0,
                                             int stride) {
#pragma unroll
    for (int l = 0; l < t.ne; ++l)
        t.x[l] = xs0[t.get_i(l) * stride + t.get_j(l)];
}

// D(16x8) += A(16x32) * B^T(8x32), int8 -> int32
__device__ __forceinline__ void mma_m16n8k32(int (&D)[4], const int (&A)[4], const int (&B)[2]) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(D[0]), "+r"(D[1]), "+r"(D[2]), "+r"(D[3])
        : "r"(A[0]), "r"(A[1]), "r"(A[2]), "r"(A[3]), "r"(B[0]), "r"(B[1]));
}

}  // namespace detail

// Ampere Q4_0 MMQ kernel, tile I=128 (N rows) x J=64 (M cols), 256 threads (8 warps).
// Weight smem: 128 rows x 76 ints (64 int8 qs + 8 fp32 d4 + 4 pad).
// Activation smem: 64 rows x 36 ints (16B half2 ds4[4] + 128B int8 qs).
template <int J>
__global__ void ampere_mmq_q4_0_kernel(const uint8_t* __restrict__ W,
                                       const ampere_block_q8_1_mmq* __restrict__ Y,
                                       float* __restrict__ C,
                                       int M, int K, int N, int num_blocks_row) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int I = 128;
    constexpr int NWARPS = 8;
    constexpr int STRIDE_X = 76;
    constexpr int STRIDE_Y = 36;  // sizeof(block_q8_1_mmq)/4
    constexpr int rows_per_warp = 32;
    constexpr int ntx = rows_per_warp / 16;  // 2 x 16-row A minitiles per warp

    extern __shared__ int smem[];
    int* tile_y = smem;                               // J * STRIDE_Y ints
    int* tile_x = tile_y + J * STRIDE_Y;              // I * STRIDE_X ints
    int* x_qs = tile_x;
    float* x_df = reinterpret_cast<float*>(tile_x + 2 * 32);  // +64 ints

    const int warp = threadIdx.y;
    const int i0 = (warp / ntx) * rows_per_warp;      // 0,32,64,96
    const int i0_y = (warp % ntx) * 8;                // M-column offset for B (0 or 8)

    float sum[J * I / (NWARPS * 32)] = {0.0f};

    // ---- load Q4_0 weight tile [I, 256] into tile_x ----
    constexpr int threads_per_row = 256 / (4 * 2);  // 32 (QR4_0=2)
    constexpr int nrows = 1;                        // warp_size / threads_per_row
    const int txi = threadIdx.x % threads_per_row;
    const int kbx = txi / 4;    // 0..7 (32-K sub-blocks within 256 K)
    const int kqsx = txi % 4;   // 4-byte groups within one 18B Q4_0 block

    const int num_k_tiles = (K + 255) / 256;
    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int kb0 = kt * 8;  // 32-K block index
        // qs: 8 warps x 1 row per pass, I/8 = 16 passes
#pragma unroll
        for (int p = 0; p < I / (nrows * NWARPS); ++p) {
            const int i = p * (nrows * NWARPS) + warp;
            const int gn = blockIdx.x * I + i;
            const int gkb = kb0 + kbx;
            uint32_t lo = 0, hi = 0;
            if (gn < N && gkb < num_blocks_row) {
                const uint8_t* blk = W + (size_t)gn * num_blocks_row * 18 + (size_t)gkb * 18;
                const uint16_t* qs16 = reinterpret_cast<const uint16_t*>(blk + 2);
                const uint32_t w = (uint32_t)qs16[2 * kqsx] | ((uint32_t)qs16[2 * kqsx + 1] << 16);
                lo = __vsub4(w & 0x0F0F0F0Fu, 0x08080808u);
                hi = __vsub4((w >> 4) & 0x0F0F0F0Fu, 0x08080808u);
                // Interleave low/high nibbles into contiguous K order:
                // byte_perm(lo,hi,0x5140) = [lo0,hi0,lo1,hi1], 0x7362 = [lo2,hi2,lo3,hi3].
                uint32_t c01 = __byte_perm(lo, hi, 0x5140u);
                uint32_t c23 = __byte_perm(lo, hi, 0x7362u);
                lo = c01;
                hi = c23;
                if (kqsx == 0) {
                    uint16_t d_bits;
                    memcpy(&d_bits, blk, 2);
                    x_df[i * STRIDE_X + kbx] = __half2float(*reinterpret_cast<const __half*>(&d_bits));
                }
            } else {
                if (kqsx == 0)
                    x_df[i * STRIDE_X + kbx] = 0.0f;
            }
            x_qs[i * STRIDE_X + kbx * 8 + 2 * kqsx + 0] = (int)lo;
            x_qs[i * STRIDE_X + kbx * 8 + 2 * kqsx + 1] = (int)hi;
        }
        __syncthreads();

        // Two 128-K halves per 256-K iteration.
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            // Load 128-K activation block [J, 144B] = J*36 ints from transposed Y.
            const int k_block = kt * 2 + half;
            const int* by0 = reinterpret_cast<const int*>(Y + (int64_t)k_block * M +
                                                          (size_t)blockIdx.y * J);
            for (int l0 = 0; l0 < J * STRIDE_Y; l0 += NWARPS * 32) {
                const int l = l0 + warp * 32 + threadIdx.x;
                if (blockIdx.y * J + l / STRIDE_Y < M)
                    tile_y[l] = by0[l];
                else
                    tile_y[l] = 0;
            }
            __syncthreads();

            const int k00 = half * 32;  // int8 offset into tile_x row
            const int* y_ds = tile_y + i0_y * STRIDE_Y;
            const int* y_qs = y_ds + 4;  // skip 16B ds4

            using detail::mma_tile;
            mma_tile<16, 8> A[ntx][4];
            float dA[ntx][2][4];
#pragma unroll
            for (int n = 0; n < ntx; ++n) {
#pragma unroll
                for (int k01 = 0; k01 < 32; k01 += 8) {
                    const int k0 = k00 + k01;
                    detail::load_ldmatrix(A[n][k01 / 8].x, x_qs + (i0 + n * 16) * STRIDE_X + k0,
                                          STRIDE_X);
                }
#pragma unroll
                for (int l = 0; l < 2; ++l) {
                    const int i = i0 + n * 16 + mma_tile<16, 8>::get_i(2 * l);
#pragma unroll
                    for (int k01 = 0; k01 < 32; k01 += 8)
                        dA[n][l][k01 / 8] = x_df[i * STRIDE_X + (k00 + k01) / 8];
                }
            }
#pragma unroll
            for (int j0 = 0; j0 < J; j0 += ntx * 8) {
#pragma unroll
                for (int k01 = 0; k01 < 32; k01 += 8) {
                    mma_tile<8, 8> B;
                    detail::load_generic(B, y_qs + j0 * STRIDE_Y + k01, STRIDE_Y);
                    float dB[2];
#pragma unroll
                    for (int l = 0; l < 2; ++l) {
                        const int j = j0 + mma_tile<16, 8>::get_j(l);
                        dB[l] = __low2float(*reinterpret_cast<const __half2*>(
                            y_ds + j * STRIDE_Y + k01 / 8));
                    }
#pragma unroll
                    for (int n = 0; n < ntx; ++n) {
                        int D[4] = {0, 0, 0, 0};
                        detail::mma_m16n8k32(D, A[n][k01 / 8].x, B.x);
#pragma unroll
                        for (int l = 0; l < 4; ++l)
                            sum[(j0 / 8 + n) * 4 + l] +=
                                (float)D[l] * dA[n][l / 2][k01 / 8] * dB[l % 2];
                    }
                }
            }
            __syncthreads();
        }
        __syncthreads();
    }

    // ---- write back FP32 C[M, N] ----
#pragma unroll
    for (int j0 = 0; j0 < J; j0 += ntx * 8) {
#pragma unroll
        for (int n = 0; n < ntx; ++n) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int j = j0 + i0_y + detail::mma_tile<16, 8>::get_j(l);
                const int i = i0 + n * 16 + detail::mma_tile<16, 8>::get_i(l);
                const int row = blockIdx.y * J + j;
                const int col = blockIdx.x * I + i;
                if (row < M && col < N)
                    C[(int64_t)row * N + col] = sum[(j0 / 8 + n) * 4 + l];
            }
        }
    }
#endif
}

bool launch_mmq_q4_0_ampere(const float* A, const void* W, float* C, int M, int K, int N,
                            cudaStream_t stream) {
    if (K % 128 != 0)
        return false;
    static const int J = [] {
        const char* e = getenv("FORGE_AMPERE_J");
        return (e && atoi(e) == 128) ? 128 : 64;
    }();
    const int K_blocks = K / 128;
    const int num_blocks_row = K / 32;
    // scratch for transposed Q8_1_mmq activations [K/128][M][144B]
    static ampere_block_q8_1_mmq* q8 = nullptr;
    static size_t cap = 0;
    const size_t need = (size_t)K_blocks * M;
    if (need > cap) {
        if (q8)
            cudaFree(q8);
        if (cudaMalloc(&q8, need * sizeof(ampere_block_q8_1_mmq)) != cudaSuccess) {
            q8 = nullptr;
            cap = 0;
            return false;
        }
        cap = need;
    }
    const int qthreads = 128;
    ampere_quantize_q8_1_kernel<<<dim3((K / 4 + qthreads - 1) / qthreads, M), qthreads, 0, stream>>>(
        A, q8, K, M, K_blocks);
    constexpr int I = 128;
    constexpr int NWARPS = 8;
    // 2D block (32 lanes, 8 warps) to match llama.cpp's threadIdx.x=lane,
    // threadIdx.y=warp convention used throughout the tile primitives.
    auto launch = [&](auto jtag) {
        constexpr int Jc = decltype(jtag)::value;
        const size_t smem_bytes = (size_t)(Jc * 36 + I * 76) * sizeof(int);
        if (smem_bytes > 48 * 1024)
            cudaFuncSetAttribute(ampere_mmq_q4_0_kernel<Jc>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
        dim3 grid((N + I - 1) / I, (M + Jc - 1) / Jc);
        ampere_mmq_q4_0_kernel<Jc><<<grid, dim3(32, NWARPS), smem_bytes, stream>>>(
            static_cast<const uint8_t*>(W), q8, C, M, K, N, num_blocks_row);
    };
    if (J == 128)
        launch(std::integral_constant<int, 128>{});
    else
        launch(std::integral_constant<int, 64>{});
    return true;
}

}  // namespace cuda
}  // namespace forge
