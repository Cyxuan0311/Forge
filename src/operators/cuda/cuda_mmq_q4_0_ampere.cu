// =========================================================================
// Ampere/Ada Q4_0 INT8 TensorCore GEMM (dequant-on-the-fly) — Q4_0 format
// launchers. The shared templated kernel body lives in
// mmq_llama/ampere_mmq_kernel.cuh; Q8_0 launchers live in
// mmq_llama/cuda_mmq_q8_0_ampere.cu. Keeping each quantization format in
// its own translation unit lets nvcc instantiate only the needed template
// specialization (and its smem attribute) per format.
// =========================================================================
#include "forge/cuda_kernels.h"
#include "mmq_llama/ampere_mmq_kernel.cuh"

namespace forge {
namespace cuda {

bool mmq_q4_0_ampere_supported(int K) {
    return ampere_arch_ok() && K > 0 && K % 128 == 0;
}

bool launch_mmq_q4_0_ampere(const float* A, const void* W, float* C, int M, int K, int N,
                            cudaStream_t stream) {
    if (!ampere_arch_ok() || K % 128 != 0 || M <= 0 || N <= 0)
        return false;
    float* d8 = nullptr;
    int8_t* q8 = ampere_act_scratch(M, K, &d8);
    if (!q8)
        return false;
    ampere_quantize_launch(A, nullptr, 0.0f, q8, d8, M, K, stream);
    return ampere_launch_gemm<false>(q8, d8, W, C, M, K, N, stream);
}

bool launch_mmq_q4_0_ampere_pair(const float* A, const void* W1, const void* W2, float* C1,
                                 float* C2, int M, int K, int N, cudaStream_t stream) {
    if (!ampere_arch_ok() || K % 128 != 0 || M <= 0 || N <= 0)
        return false;
    float* d8 = nullptr;
    int8_t* q8 = ampere_act_scratch(M, K, &d8);
    if (!q8)
        return false;
    ampere_quantize_launch(A, nullptr, 0.0f, q8, d8, M, K, stream);
    if (!ampere_launch_gemm<false>(q8, d8, W1, C1, M, K, N, stream))
        return false;
    return ampere_launch_gemm<false>(q8, d8, W2, C2, M, K, N, stream);
}

bool launch_ffn_up_fused_q4_0_ampere(const float* A, const void* W1, const void* W3, float* out,
                                     int M, int K, int N, cudaStream_t stream) {
    if (!ampere_arch_ok() || K % 128 != 0 || M <= 0 || N <= 0)
        return false;
    float* d8 = nullptr;
    int8_t* q8 = ampere_act_scratch(M, K, &d8);
    if (!q8)
        return false;
    float* gate = static_cast<float*>(ampere_out_pool().ensure((size_t)M * N * sizeof(float)));
    if (!gate)
        return false;
    ampere_quantize_launch(A, nullptr, 0.0f, q8, d8, M, K, stream);
    if (!ampere_launch_gemm<false>(q8, d8, W1, gate, M, K, N, stream))
        return false;
    // Second GEMM applies silu(gate) * up in its epilogue -> writes ffn_mid.
    return ampere_launch_gemm<false>(q8, d8, W3, out, M, K, N, stream, gate);
}

// Fused prefill FFN-up: RMSNorm on the raw residual is folded into the
// activation quantization (no normalized fp32 tensor is materialized).
bool launch_ffn_up_fused_norm_q4_0_ampere(const float* A, const float* norm_w, float eps,
                                          const void* W1, const void* W3, float* out, int M, int K,
                                          int N, cudaStream_t stream) {
    if (!ampere_arch_ok() || K % 128 != 0 || M <= 0 || N <= 0 || !norm_w)
        return false;
    float* d8 = nullptr;
    int8_t* q8 = ampere_act_scratch(M, K, &d8);
    if (!q8)
        return false;
    float* gate = static_cast<float*>(ampere_out_pool().ensure((size_t)M * N * sizeof(float)));
    if (!gate)
        return false;
    ampere_quantize_launch(A, norm_w, eps, q8, d8, M, K, stream);
    if (!ampere_launch_gemm<false>(q8, d8, W1, gate, M, K, N, stream))
        return false;
    return ampere_launch_gemm<false>(q8, d8, W3, out, M, K, N, stream, gate);
}

// Single GEMM with the residual add folded into the epilogue: C = A @ W^T + residual.
bool launch_mmq_q4_0_ampere_residual(const float* A, const void* W, const float* residual,
                                     float* C, int M, int K, int N, cudaStream_t stream) {
    if (!ampere_arch_ok() || K % 128 != 0 || M <= 0 || N <= 0 || !residual)
        return false;
    float* d8 = nullptr;
    int8_t* q8 = ampere_act_scratch(M, K, &d8);
    if (!q8)
        return false;
    ampere_quantize_launch(A, nullptr, 0.0f, q8, d8, M, K, stream);
    return ampere_launch_gemm<false>(q8, d8, W, C, M, K, N, stream, nullptr, residual);
}

// Fused prefill QKV: RMSNorm + one shared activation quantization feeding a
// single grid over Wq/Wk/Wv, with bias and NeoX RoPE applied in the epilogue.
bool launch_qkv_rope_norm_q4_0_ampere(const float* A, const float* norm_w, float eps,
                                      const void* Wq, const void* Wk, const void* Wv,
                                      const float* bq, const float* bk, const float* bv,
                                      float* Q, float* K, float* V, int M, int K_dim, int Nq,
                                      int Nk, int Nv, int head_dim, int64_t rope_pos,
                                      float rope_theta, bool apply_rope, cudaStream_t stream) {
    if (!ampere_arch_ok() || K_dim % 128 != 0 || M <= 0 || Nq <= 0 || Nk <= 0 || Nv <= 0)
        return false;
    if (Nq % MMQ_A_BN != 0 || Nk % MMQ_A_BN != 0 || Nv % MMQ_A_BN != 0)
        return false;
    if (apply_rope) {
        if (head_dim <= 0 || head_dim > MMQ_A_BN || (MMQ_A_BN % head_dim) != 0)
            return false;
    } else {
        head_dim = 0;
    }
    float* d8 = nullptr;
    int8_t* q8 = ampere_act_scratch(M, K_dim, &d8);
    if (!q8)
        return false;
    const float2* rope_cs = nullptr;
    if (apply_rope) {
        const int half = head_dim >> 1;
        float2* table = static_cast<float2*>(
            ampere_rope_pool().ensure((size_t)M * half * sizeof(float2)));
        if (!table)
            return false;
        const int total = M * half;
        rope_cos_sin_table_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            table, M, half, head_dim, rope_pos, rope_theta);
        rope_cs = table;
    }
    ampere_quantize_launch(A, norm_w, eps, q8, d8, M, K_dim, stream);
    return ampere_launch_qkv<false>(q8, d8, Wq, Wk, Wv, Q, K, V, bq, bk, bv, rope_cs, M, K_dim, Nq, Nk,
                             Nv, Nq / MMQ_A_BN, Nk / MMQ_A_BN, Nv / MMQ_A_BN, head_dim, rope_pos,
                             rope_theta, stream);
}

}  // namespace cuda
}  // namespace forge
