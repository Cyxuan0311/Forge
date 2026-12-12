#pragma once

#include "tensor.h"

// 6-A-6.4: stream plumbing (mirrors forge/op_dispatch.h).
#ifdef USE_CUDA
#    include <cuda_runtime.h>
#else
struct CUstream_st;
typedef CUstream_st* cudaStream_t;
#endif

namespace forge {
namespace ops {

TensorPtr matmul(const TensorPtr& a, const TensorPtr& b, const TensorPtr& bias = nullptr);
// 6-A-6.4: stream defaults to 0 (legacy stream). Only the CUDA FP16 native
// path honors a non-zero stream today; all other dtypes keep legacy behavior.
TensorPtr matmul_transB(const TensorPtr& a, const TensorPtr& b, const TensorPtr& bias = nullptr,
                        cudaStream_t stream = 0);
TensorPtr matmul_transB_dual(const TensorPtr& a, const TensorPtr& b1, const TensorPtr& b2);
TensorPtr ffn_up_fused(const TensorPtr& input, const TensorPtr& w1, const TensorPtr& w3,
                       int intermediate_dim);

// CPU-only fused kernels for decode optimization.
// These read the input vector once instead of 2-3 times, saving memory bandwidth.

// Fused QKV projection: computes Q, K, V from a single input read.
// All three weight tensors must be Q4_0 with the same K dimension.
// Returns a tensor of shape [1, N_q + N_k + N_v] with Q, K, V concatenated.
TensorPtr matmul_transB_fused_qkv_q4_0(const TensorPtr& input, const TensorPtr& wq,
                                       const TensorPtr& wk, const TensorPtr& wv);

// Fused Q8_0 QKV for M=1 decode: one activation quantization + one thread
// region across all three weight stacks. Returns [1, Nq+Nk+Nv].
TensorPtr matmul_transB_fused_qkv_q8_0(const TensorPtr& input, const TensorPtr& wq,
                                       const TensorPtr& wk, const TensorPtr& wv);

// Fused attention Q + output-gate projection for IQ2_XXS weights. Returns
// [M, N_q + N_gate] with Q first, gate second. One activation quantization and
// one parallel region are shared by both projections.
TensorPtr matmul_transB_fused_q_gate_iq2_xxs(const TensorPtr& input, const TensorPtr& w_q,
                                             const TensorPtr& w_gate);

// Fused K (IQ4_XS) + V (Q5_K) projections for decode. Returns
// [M, N_k + N_v] with K first, V second.
TensorPtr matmul_transB_fused_kv_iq4_xs_q5_k(const TensorPtr& input, const TensorPtr& w_k,
                                             const TensorPtr& w_v);

// Fused QKV projection for Q4_K weights: reads input once, shares Q8_K quantization
// across Q, K, V projections. Returns concatenated [1, N_q+N_k+N_v].
TensorPtr matmul_transB_fused_qkv_q4_k(const TensorPtr& input, const TensorPtr& wq,
                                       const TensorPtr& wk, const TensorPtr& wv);

// Fused QKV + z + alpha + beta projection for qwen35 linear attention: all four
// projections share the same input and are computed in a single OpenMP region.
// qkv/z must be a K-quant (Q4_K/Q5_K/Q6_K); alpha/beta may additionally be Q8_0.
// Returns the four outputs.
struct FusedQkvZAlphaBeta {
    TensorPtr qkv;
    TensorPtr z;
    TensorPtr alpha;
    TensorPtr beta;
};
FusedQkvZAlphaBeta matmul_transB_fused_qkv_z_ab_fp32(const TensorPtr& input, const TensorPtr& wqkv,
                                                     const TensorPtr& wz, const TensorPtr& walpha,
                                                     const TensorPtr& wbeta);

FusedQkvZAlphaBeta matmul_transB_fused_qkv_z_ab(const TensorPtr& input, const TensorPtr& wqkv,
                                                const TensorPtr& wz, const TensorPtr& walpha,
                                                const TensorPtr& wbeta);

// Fused FFN gate+up: computes SiLU(gate) * up from a single input read.
// Both weight tensors must be Q4_0 with the same K dimension and N.
TensorPtr matmul_transB_fused_ffn_up_q4_0(const TensorPtr& input, const TensorPtr& w_gate,
                                          const TensorPtr& w_up);

// Fused FFN down-projection + residual: computes input @ weight + residual.
// Saves 1 intermediate tensor write + read per layer.
TensorPtr matmul_transB_fused_ffn_down_residual_q4_0(const TensorPtr& input,
                                                     const TensorPtr& weight,
                                                     const TensorPtr& residual);
TensorPtr matmul_transB_fused_ffn_down_residual_q4_1(const TensorPtr& input,
                                                     const TensorPtr& weight,
                                                     const TensorPtr& residual);

// Fused attention output projection + residual: computes attn_out @ wo + residual.
// Fuses the attention output projection with the pre-attention residual add.
// Weight must be Q4_0.
TensorPtr matmul_transB_fused_attn_proj_residual_q4_0(const TensorPtr& input,
                                                      const TensorPtr& weight,
                                                      const TensorPtr& residual);

// Q4_K fused attention output projection + residual.
// Weight must be Q4_K.
TensorPtr matmul_transB_fused_attn_proj_residual_q4_k(const TensorPtr& input,
                                                      const TensorPtr& weight,
                                                      const TensorPtr& residual);

// Q5_K fused attention output projection + residual.
// Weight must be Q5_K.
TensorPtr matmul_transB_fused_attn_proj_residual_q5_k(const TensorPtr& input,
                                                      const TensorPtr& weight,
                                                      const TensorPtr& residual);

// Q6_K fused attention output projection + residual.
// Weight must be Q6_K.
TensorPtr matmul_transB_fused_attn_proj_residual_q6_k(const TensorPtr& input,
                                                      const TensorPtr& weight,
                                                      const TensorPtr& residual);

// Q2_K fused attention output projection + residual.
// Weight must be Q2_K.
TensorPtr matmul_transB_fused_attn_proj_residual_q2_k(const TensorPtr& input,
                                                      const TensorPtr& weight,
                                                      const TensorPtr& residual);

// Q3_K fused attention output projection + residual.
// Weight must be Q3_K.
TensorPtr matmul_transB_fused_attn_proj_residual_q3_k(const TensorPtr& input,
                                                      const TensorPtr& weight,
                                                      const TensorPtr& residual);

// IQ3_S sandwich-norm attention output projection: RMSNorm(raw proj) is applied
// BEFORE the residual add (Gemma2/Muse-Glimmer ordering).
TensorPtr matmul_transB_fused_attn_proj_postnorm_residual_iq3_s(const TensorPtr& input,
                                                                const TensorPtr& weight,
                                                                const TensorPtr& residual,
                                                                const TensorPtr& norm_weight,
                                                                float eps);

// Q4_K fused FFN gate+up: reads input once, produces SiLU(gate)*up directly.
// Both weight tensors must be Q4_K with the same K and N.
TensorPtr matmul_transB_fused_ffn_up_q4_k_repacked(const TensorPtr& input, const TensorPtr& w_gate,
                                                   const TensorPtr& w_up);

// pre-repacked expert variants: pointers come from ops::get_repacked_q4_K/q6_K
// and must stay alive for the lifetime of the model. Avoids per-token cache
// lookup/fingerprint in MoE decode hot loops.
TensorPtr matmul_transB_prepacked_q4_k(const TensorPtr& input, const uint8_t* w_repacked, int K,
                                       int N);
TensorPtr matmul_transB_prepacked_q6_k(const TensorPtr& input, const uint8_t* w_repacked, int K,
                                       int N);

TensorPtr matmul_transB_fused_ffn_up_q4_k(const TensorPtr& input, const TensorPtr& w_gate,
                                          const TensorPtr& w_up);

// IQ4_XS fused FFN gate+up: reads input once, quantizes to Q8_K one time,
// then computes gate and up dot products in parallel, producing SiLU(gate)*up.
// Both weight tensors must be IQ4_XS with the same K and N.
TensorPtr matmul_transB_fused_ffn_up_iq4_xs(const TensorPtr& input, const TensorPtr& w_gate,
                                            const TensorPtr& w_up);

// IQ3_S fused FFN gate+up: same contract as the IQ4_XS variant above.
TensorPtr matmul_transB_fused_ffn_up_iq3_s(const TensorPtr& input, const TensorPtr& w_gate,
                                           const TensorPtr& w_up);

// IQ2_S fused FFN gate+up: same contract as the IQ4_XS variant above.
TensorPtr matmul_transB_fused_ffn_up_iq2_s(const TensorPtr& input, const TensorPtr& w_gate,
                                           const TensorPtr& w_up);

// IQ2_XS / IQ2_XXS fused FFN gate+up: same contract as IQ4_XS above.
TensorPtr matmul_transB_fused_ffn_up_iq2_xs(const TensorPtr& input, const TensorPtr& w_gate,
                                            const TensorPtr& w_up);
TensorPtr matmul_transB_fused_ffn_up_iq2_xxs(const TensorPtr& input, const TensorPtr& w_gate,
                                             const TensorPtr& w_up);

// CPU M=1 expert down GEMV with direct weighted accumulation: out += scale * (x @ W^T).
// Returns false when the AVX2 kernel is unavailable, so callers can fall back.
bool matmul_transB_add_scaled_iq2_s(const float* x, const uint8_t* w, float* out, int K, int N,
                                    float scale);
bool matmul_transB_add_scaled_iq2_xs(const float* x, const uint8_t* w, float* out, int K, int N,
                                     float scale);
bool matmul_transB_add_scaled_iq2_xxs(const float* x, const uint8_t* w, float* out, int K, int N,
                                      float scale);
bool matmul_transB_add_scaled_iq3_s(const float* x, const uint8_t* w, float* out, int K, int N,
                                    float scale);

// Batched MoE gate+up: quantize x once and compute E experts in one parallel region.
// gate_ws/up_ws each contain E contiguous [N,K] weight pointers; out is [E,N].
bool matmul_transB_fused_ffn_up_batch_iq2_s(const float* x, int K, const uint8_t* const* gate_ws,
                                            const uint8_t* const* up_ws, float* out, int E, int N);
bool matmul_transB_fused_ffn_up_batch_iq2_xs(const float* x, int K, const uint8_t* const* gate_ws,
                                             const uint8_t* const* up_ws, float* out, int E, int N);
bool matmul_transB_fused_ffn_up_batch_iq2_xxs(const float* x, int K, const uint8_t* const* gate_ws,
                                              const uint8_t* const* up_ws, float* out, int E,
                                              int N);
bool matmul_transB_fused_ffn_up_batch_iq3_s(const float* x, int K, const uint8_t* const* gate_ws,
                                            const uint8_t* const* up_ws, float* out, int E, int N);
bool matmul_transB_fused_ffn_up_batch_iq3_xxs(const float* x, int K,
                                              const uint8_t* const* gate_ws,
                                              const uint8_t* const* up_ws, float* out, int E,
                                              int N);

// Batched MoE down: partial[E,N] = scale[e] * (xs[e] @ ws[e]^T). The caller
// reduces partial in the original expert order.
bool matmul_transB_add_scaled_batch_iq2_s(const float* const* xs, const uint8_t* const* ws,
                                          const float* scales, float* partial, int E, int K, int N);
bool matmul_transB_add_scaled_batch_iq2_xs(const float* const* xs, const uint8_t* const* ws,
                                           const float* scales, float* partial, int E, int K,
                                           int N);
bool matmul_transB_add_scaled_batch_iq2_xxs(const float* const* xs, const uint8_t* const* ws,
                                            const float* scales, float* partial, int E, int K,
                                            int N);
bool matmul_transB_add_scaled_batch_iq3_s(const float* const* xs, const uint8_t* const* ws,
                                          const float* scales, float* partial, int E, int K, int N);

// Q5_K fused FFN gate+up: reads input once, quantizes to Q8_K one time,
// then computes gate and up dot products in parallel, producing SiLU(gate)*up.
// Both weight tensors must be Q5_K with the same K and N.
TensorPtr matmul_transB_fused_ffn_up_q5_k(const TensorPtr& input, const TensorPtr& w_gate,
                                          const TensorPtr& w_up);

// Q2_K fused FFN gate+up: reads input once, quantizes to Q8_K one time,
// then computes gate and up dot products in parallel, producing SiLU(gate)*up.
TensorPtr matmul_transB_fused_ffn_up_q2_k(const TensorPtr& input, const TensorPtr& w_gate,
                                          const TensorPtr& w_up);

// Q3_K fused FFN gate+up: reads input once, quantizes to Q8_K one time,
// then computes gate and up dot products in parallel, producing SiLU(gate)*up.
// Both weight tensors must be Q3_K with the same K and N.
TensorPtr matmul_transB_fused_ffn_up_q3_k(const TensorPtr& input, const TensorPtr& w_gate,
                                          const TensorPtr& w_up);

// Q3_K fused QK projection: reads input once, shares Q8_K quantization
// across Q and K projections. Returns concatenated [1, N_q+N_k].
// V projection is kept separate (often different quantization in practice).
TensorPtr matmul_transB_fused_qk_q3_k(const TensorPtr& input, const TensorPtr& wq,
                                      const TensorPtr& wk);

// Q3_K fused QKV projection (all-three Q3_K): reads input once, shares Q8_K
// quantization across Q, K, V projections. Returns concatenated [1, N_q+N_k+N_v].
TensorPtr matmul_transB_fused_qkv_q3_k(const TensorPtr& input, const TensorPtr& wq,
                                       const TensorPtr& wk, const TensorPtr& wv);
// Mixed-precision fused QKV: Q3_K (Q,K) + Q4_K (V). Shares Q8_K quantization
// across all three. Returns concatenated [1, N_q+N_k+N_v].
TensorPtr matmul_transB_fused_qkv_q3_k_q4_k(const TensorPtr& input, const TensorPtr& wq,
                                            const TensorPtr& wk, const TensorPtr& wv);

// Q5_K fused QKV projection: reads input once, shares Q8_K quantization
// across Q, K, V projections. Returns concatenated [1, N_q+N_k+N_v].
// All three weight tensors must be Q5_K.
TensorPtr matmul_transB_fused_qkv_q5_k(const TensorPtr& input, const TensorPtr& wq,
                                       const TensorPtr& wk, const TensorPtr& wv);

// Q2_K fused QKV projection: reads input once, shares Q8_K quantization
// across Q, K, V projections. Returns concatenated [1, N_q+N_k+N_v].
// All three weight tensors must be Q2_K.
TensorPtr matmul_transB_fused_qkv_q2_k(const TensorPtr& input, const TensorPtr& wq,
                                       const TensorPtr& wk, const TensorPtr& wv);

// Q4_K fused FFN down-projection + residual: computes input @ weight + residual.
// Weight tensor must be Q4_K.
TensorPtr matmul_transB_fused_ffn_down_residual_q4_k(const TensorPtr& input,
                                                     const TensorPtr& weight,
                                                     const TensorPtr& residual);

// IQ4_XS fused FFN down-projection + residual: computes input @ weight + residual.
// Weight tensor must be IQ4_XS.
TensorPtr matmul_transB_fused_ffn_down_residual_iq4_xs(const TensorPtr& input,
                                                       const TensorPtr& weight,
                                                       const TensorPtr& residual);

// Q6_K fused FFN down-projection + residual: computes input @ weight + residual.
// Weight tensor must be Q6_K.
TensorPtr matmul_transB_fused_ffn_down_residual_q6_k(const TensorPtr& input,
                                                     const TensorPtr& weight,
                                                     const TensorPtr& residual);

// Q5_K fused FFN down-projection + residual: computes input @ weight + residual.
// Weight tensor must be Q5_K.
TensorPtr matmul_transB_fused_ffn_down_residual_q5_k(const TensorPtr& input,
                                                     const TensorPtr& weight,
                                                     const TensorPtr& residual);

// Q2_K fused FFN down-projection + residual: computes input @ weight + residual.
// Weight tensor must be Q2_K.
TensorPtr matmul_transB_fused_ffn_down_residual_q2_k(const TensorPtr& input,
                                                     const TensorPtr& weight,
                                                     const TensorPtr& residual);

// Q3_K fused FFN down-projection + residual: computes input @ weight + residual.
// Weight tensor must be Q3_K.
TensorPtr matmul_transB_fused_ffn_down_residual_q3_k(const TensorPtr& input,
                                                     const TensorPtr& weight,
                                                     const TensorPtr& residual);

// IQ3_XXS fused FFN down-projection + residual: computes input @ weight + residual.
// Weight tensor must be IQ3_XXS.
TensorPtr matmul_transB_fused_ffn_down_residual_iq3_xxs(const TensorPtr& input,
                                                        const TensorPtr& weight,
                                                        const TensorPtr& residual);

// Sandwich-norm variant: RMSNorm(weight) is applied to the raw down projection
// BEFORE the residual add, matching Gemma2/Muse-Glimmer ordering.
TensorPtr matmul_transB_fused_ffn_down_postnorm_residual_iq3_xxs(const TensorPtr& input,
                                                                 const TensorPtr& weight,
                                                                 const TensorPtr& residual,
                                                                 const TensorPtr& norm_weight,
                                                                 float eps);

TensorPtr dequantize_q4_0_weight(const TensorPtr& q_weight);
TensorPtr dequantize_q4_1_weight(const TensorPtr& q_weight);

// Dequantize any quantized weight to FP32 (returns original if already FP32)
TensorPtr dequantize_weight(const TensorPtr& weight);

// Quantize FP32 weight to Q8_0 / Q4_0 format
TensorPtr quantize_q8_0_weight(const TensorPtr& fp32_weight);
TensorPtr quantize_q4_0_weight(const TensorPtr& fp32_weight);

// Re-quantize Q8_0 weight to Q4_0 (dequantize → requantize)
TensorPtr requantize_q8_0_to_q4_0(const TensorPtr& q8_weight);

// Batched MoE gate/up matmul: shared input [1, K] × multiple weight matrices [N, K].
// Quantizes input to Q8_K once, then GEMVs all weights in a single OpenMP region.
// All weights must have the same dtype, K, and N. Returns [n_weights, N].
// Supports IQ2_XS, IQ3_S, IQ4_NL, IQ2_S. Falls back to sequential for other dtypes.
TensorPtr matmul_transB_shared_input(const TensorPtr& input, const std::vector<TensorPtr>& weights);

// Batched MoE down matmul: multiple (input, weight) pairs in one OpenMP region.
// inputs: [n_pairs, K], weights: [n_pairs] of [N, K]. Returns [n_pairs, N].
// Each input row pairs with the corresponding weight. Supports IQ2_XS, IQ3_S,
// IQ4_NL, IQ2_S. Falls back to sequential for other dtypes.
TensorPtr matmul_transB_batched_pairs(const TensorPtr& inputs,
                                      const std::vector<TensorPtr>& weights);

// Load-time prewarm for the CPU TQ1_0 fused GEMV: builds the 2-bit repack for
// a [N, K] weight or for every expert slice of a [E, N, K] MoE tensor. Without
// it the first tokens pay ~0.2 ms per newly touched expert. No-op for other
// dtypes, non-CPU tensors, and builds without AVX2.
void prewarm_tq1_0_repack(const TensorPtr& weight);

// Runtime switch for the CPU TQ1_0 2-bit repack path (v2 kernel + int8
// activation). Defaults to on unless FORGE_NO_TQ1_REPACK is set; the engine
// turns it off at load when the repack copy would not fit in available memory.
bool tq1_0_repack_enabled();
void set_tq1_0_repack_enabled(bool enabled);

}  // namespace ops
}  // namespace forge
