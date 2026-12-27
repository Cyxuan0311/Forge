#pragma once

#include <cstdint>

#include "forge/types.h"

struct CUstream_st;
typedef CUstream_st* cudaStream_t;

namespace forge {
namespace cuda {

// ---- FP32 GEMV ----
// Default args intentionally omitted here to avoid redefinition with cuda_kernels.h.
void launch_gemv_transB(const float* x, const float* W, float* out, int K, int N,
                        cudaStream_t stream);

void launch_gemv(const float* x, const float* W, float* out, int K, int N, cudaStream_t stream);

// ---- Q4_0 GEMV (Q8_1 + dp4a) ----
void launch_gemv_q4_0_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                           cudaStream_t stream = 0);

// Fused Q4_0 GEMV + residual add: out = W·x + residual (M=1 decode attn_proj).
// Default args live in include/forge/cuda_kernels.h to avoid a redefinition
// when a TU includes both headers.
void launch_gemv_q4_0_q8_1_residual(const float* x, const void* q_weight, const float* residual,
                                    float* out, int K, int N, cudaStream_t stream);

// ---- Phase 11-B4: shared-x quantization slot ----
// Quantizes x once so the next `uses` GEMV launches (q/k/v projections share
// the same normalized hidden state) skip their own quantize. The slot is
// consumed by a use counter and invalidated by any mismatched GEMV, so an
// unrelated matmul can never pick up a stale buffer. All single-row (M=1)
// K-quant GEMV launchers call gemv_take_x_q8() and thus participate; missing
// the slot falls back to self-quantization, so behavior is always correct.
void gemv_prepare_shared_x(const float* x, int K, int M, int uses, cudaStream_t stream = 0);

// Fused weighted RMSNorm + Q8_1 quantization (decode M=1, cols % 256 == 0).
// Writes the normed row to `out` and registers the Q8_1 copy as the shared GEMV
// input slot for the next `uses` single-row GEMV launches (keyed by `out`).
// cols <= 4096 uses one fused block; larger cols uses a multi-block pipeline
// (reduce -> combine -> normalize+quantize). Bit-identical to launch_rms_norm
// followed by the quantize kernel. Returns false (writing nothing) when the
// shape is unsupported, the scratch is not primed during capture, or
// FORGE_NO_NORM_Q8_FUSED is set, so callers fall back to the two-kernel path.
bool launch_rms_norm_quantize_q8_1(const float* x, const float* weight, float* out, int cols,
                                   float eps, int uses, cudaStream_t stream = 0);

// Two-plane int8 variant for the opt-in attention 2-bit path: x is split into
// s_hi*q_hi + s_lo*q_lo (one scale per 32 values each), so dp4a keeps ~15 bits
// of the activation instead of the 8 bits of a single Q8_1 plane. Uses its own
// slot and invalidates the 256-scale slot because both draw from the same
// scratch block.
void gemv_prepare_shared_x_i8x2(const float* x, int K, int M, int uses, cudaStream_t stream = 0);

// ---- Q4_0 batched GEMV (Q8_1 + dp4a, for M>1 prefill/small batch) ----
void launch_gemv_q4_0_q8_1_batch(const float* x, const void* q_weight, float* out, int M, int K,
                                 int N, cudaStream_t stream = 0);

// ---- Q2_K batched GEMV (Q8_1 + dp4a, Phase 5) ----
void launch_gemv_q2_k_q8_1_batch(const float* x, const void* q_weight, float* out, int M, int K,
                                 int N, cudaStream_t stream = 0);

// ---- Q3_K batched GEMV (Q8_1 + dp4a, Phase 5) ----
void launch_gemv_q3_k_q8_1_batch(const float* x, const void* q_weight, float* out, int M, int K,
                                 int N, cudaStream_t stream = 0);

// ---- Q4_K batched GEMV (Q8_1 + dp4a, Phase 5) ----
void launch_gemv_q4_k_q8_1_batch(const float* x, const void* q_weight, float* out, int M, int K,
                                 int N, cudaStream_t stream = 0);

// ---- Q5_0 GEMV (Q8_1 + dp4a, Phase 5) ----
void launch_gemv_q5_0_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                           cudaStream_t stream = 0);
void launch_gemv_q5_0_q8_1_batch(const float* x, const void* q_weight, float* out, int M, int K,
                                 int N, cudaStream_t stream = 0);

// ---- Q5_1 GEMV (Q8_1 + dp4a, Phase 5) ----
void launch_gemv_q5_1_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                           cudaStream_t stream = 0);
void launch_gemv_q5_1_q8_1_batch(const float* x, const void* q_weight, float* out, int M, int K,
                                 int N, cudaStream_t stream = 0);

// ---- IQ4_NL GEMV (Q8_1 + dp4a, Phase 5) ----
void launch_gemv_iq4_nl_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                             cudaStream_t stream = 0);
void launch_gemv_iq4_nl_q8_1_batch(const float* x, const void* q_weight, float* out, int M, int K,
                                   int N, cudaStream_t stream = 0);

// ---- IQ4_XS GEMV (Q8_1 + dp4a, llama.cpp block layout: 136B/256elem) ----
void launch_gemv_iq4_xs_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                             cudaStream_t stream = 0);
void launch_gemv_iq4_xs_q8_1_batch(const float* x, const void* q_weight, float* out, int M, int K,
                                   int N, cudaStream_t stream = 0);

// ---- IQ2_XXS GEMV (Q8_1 + dp4a, Phase 5) ----
void launch_gemv_iq2_xxs_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                              cudaStream_t stream = 0);
void launch_gemv_iq2_xxs_q8_1_batch(const float* x, const void* q_weight, float* out, int M, int K,
                                    int N, cudaStream_t stream = 0);

// ---- IQ2_S GEMV (Q8_1 + dp4a, Phase 5) ----
void launch_gemv_iq2_s_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                            cudaStream_t stream = 0);
void launch_gemv_iq2_s_q8_1_batch(const float* x, const void* q_weight, float* out, int M, int K,
                                  int N, cudaStream_t stream = 0);

// ---- Grouped IQ2_S MoE (phimoe): all-device slot-strided gems ----
void launch_moe_expert_iq2_s_gateup(const float* x, const void* q_gate, const void* q_up,
                                    float* out_gate, float* out_up, const int* expert_indices,
                                    int K, int N, int n_expert, int n_expert_used, int n_tokens,
                                    cudaStream_t stream);
void launch_moe_expert_iq2_s_down(const float* x, const void* q_down, float* out,
                                  const int* expert_indices, const float* expert_weights, int K,
                                  int N, int n_expert, int n_expert_used, int n_tokens,
                                  cudaStream_t stream);

// ---- Grouped IQ MoE, DT-generic (IQ2_XXS / IQ2_S / IQ3_XXS / IQ1_M) ----
// Same slot-strided semantics as the IQ2_S kernels above: expert_indices lives
// on device ([n_tokens*k]); one launch covers every (token, slot) pair. For
// unsupported dtypes these are no-ops — the caller falls back to per-expert
// matmul_transB. x is [n_tokens, K] fp32 on device; out_* are caller-owned
// device buffers ([n_tokens*k, N]; down's `out` is [n_tokens, N] and must be
// pre-zeroed — the kernel overwrites rows deterministically in slot order).
void launch_moe_expert_iq_gateup_dt(DataType dt, const float* x, const void* q_gate,
                                    const void* q_up, float* out_gate, float* out_up,
                                    const int* expert_indices, int K, int N, int n_expert,
                                    int n_expert_used, int n_tokens, cudaStream_t stream);
void launch_moe_expert_iq_down_dt(DataType dt, const float* x, const void* q_down, float* out,
                                  const int* expert_indices, const float* expert_weights, int K,
                                  int N, int n_expert, int n_expert_used, int n_tokens,
                                  cudaStream_t stream);

// ---- GDN fused projections, DT-generic (IQ2_XXS / IQ2_S / IQ3_XXS / IQ1_M) ----
// Decode (M==1) multi-weight GEMV: the shared activation is q8-quantized ONCE,
// then one kernel computes up to 4 quantized [N_s, K] weight segments against
// it, writing each segment to its own output buffer. Bit-identical to calling
// launch_gemv_<dt>_q8_1 per weight (same vec_dot, same reduction order), but
// 2*S launches collapse to 2. w/outs/Ns are host arrays of length >= 4
// (unused segments: nullptr / 0). Unsupported dtypes are a no-op — caller
// falls back to per-weight matmul_transB.
void launch_gdn_proj_fused_dt(DataType dt, const float* x, const void* const* w, float* const* outs,
                              const int* Ns, int n_seg, int K, cudaStream_t stream = 0);

// ---- IQ2_XS GEMV (Q8_1 + dp4a) ----
void launch_gemv_iq2_xs_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                             cudaStream_t stream = 0);
void launch_gemv_iq2_xs_q8_1_batch(const float* x, const void* q_weight, float* out, int M, int K,
                                   int N, cudaStream_t stream = 0);

// ---- IQ3_S GEMV (Q8_1 + dp4a) ----
void launch_gemv_iq3_s_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                            cudaStream_t stream = 0);
void launch_gemv_iq3_s_q8_1_batch(const float* x, const void* q_weight, float* out, int M, int K,
                                  int N, cudaStream_t stream = 0);

// ---- IQ3_XXS GEMV (Q8_1 + dp4a, 98B/256elem) ----
void launch_gemv_iq3_xxs_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                              cudaStream_t stream = 0);
void launch_gemv_iq3_xxs_q8_1_batch(const float* x, const void* q_weight, float* out, int M, int K,
                                    int N, cudaStream_t stream = 0);

// ---- IQ1_M GEMV (Q8_1 + dp4a, 56B/256elem) ----
void launch_gemv_iq1_m_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                            cudaStream_t stream = 0);
void launch_gemv_iq1_m_q8_1_batch(const float* x, const void* q_weight, float* out, int M, int K,
                                  int N, cudaStream_t stream = 0);

// ---- IQ1_S GEMV (Q8_1 + dp4a, 8x50B/256elem; requires ds.y sub-block sums) ----
void launch_gemv_q2_0(const float* x, const void* q_weight, float* out, int K, int N,
                      cudaStream_t stream = 0);
void launch_gemv_q2_0_batch(const float* x, const void* q_weight, float* out, int M, int K, int N,
                            cudaStream_t stream = 0);

// Maple TQ1_0 decode GEMV: direct ternary dot, no FP32 weight materialization.
void launch_gemv_tq1_0(const float* x, const void* q_weight, float* out, int K, int N,
                       cudaStream_t stream = 0);
void launch_gemv_tq1_0_batch(const float* x, const void* q_weight, float* out, int M, int K, int N,
                             cudaStream_t stream = 0);

// PTQ1_0 prefill MMQ: weight row reused across up to 8 activation rows.
void launch_mmq_ptq1_0(const float* x, const void* q_weight, float* out, int M, int K, int N,
                       cudaStream_t stream = 0);

// Maple attention-only TQ1_0 2-bit repack (68 B per 256 weights) + two-plane
// int8 dp4a GEMV. tq1_0_2bit_get returns a cached device pack for `weight`,
// building it on first use; nullptr means "not eligible" (too large, not
// 256-aligned, FORGE_ATTN_REPACK not set, or no VRAM headroom) and the caller
// falls back to the native ternary GEMV.
const void* tq1_0_2bit_get(const void* weight, int64_t numel, int K, cudaStream_t stream = 0);
void launch_gemv_tq1_0_2bit(const float* x, const void* packed, float* out, int M, int K, int N,
                            cudaStream_t stream = 0);

void launch_gemv_iq1_s_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                            cudaStream_t stream = 0);
void launch_gemv_iq1_s_q8_1_batch(const float* x, const void* q_weight, float* out, int M, int K,
                                  int N, cudaStream_t stream = 0);

// ---- Q4_1 GEMV (Q8_1 + dp4a, Phase 5) ----
void launch_gemv_q4_1_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                           cudaStream_t stream = 0);
void launch_gemv_q4_1_q8_1_batch(const float* x, const void* q_weight, float* out, int M, int K,
                                 int N, cudaStream_t stream = 0);

// ---- Q8_0 GEMV (Q8_1 + dp4a, Phase 5) ----
void launch_gemv_q8_0_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                           cudaStream_t stream = 0);
void launch_gemv_q8_0_q8_1_batch(const float* x, const void* q_weight, float* out, int M, int K,
                                 int N, cudaStream_t stream = 0);

// ---- Q5_K GEMV (Q8_1 + dp4a, Phase 5) ----
void launch_gemv_q5_k_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                           cudaStream_t stream = 0);
void launch_gemv_q5_k_q8_1_batch(const float* x, const void* q_weight, float* out, int M, int K,
                                 int N, cudaStream_t stream = 0);

// ---- Q6_K GEMV (Q8_1 + dp4a, Phase 5) ----
void launch_gemv_q6_k_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                           cudaStream_t stream = 0);
void launch_gemv_q6_k_q8_1_batch(const float* x, const void* q_weight, float* out, int M, int K,
                                 int N, cudaStream_t stream = 0);
// Decode (M == 1) lm_head projection: Q8_1 + dp4a, two output rows per warp.
// Bit-identical per row to launch_gemv_q6_k_q8_1; falls back to it when
// K % 256 != 0.
void launch_output_proj_q6_k_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                                  cudaStream_t stream);

// ---- Q3_K special GEMV (smem + dp4a) ----
void launch_gemv_q3_k_smem(const float* x, const void* q_weight, float* out, int K, int N,
                           cudaStream_t stream = 0);

// ---- Q2_K special GEMV (Q8_1 + dp4a) ----
void launch_gemv_q2_k_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                           cudaStream_t stream = 0);

// ---- Q4_K special GEMV (Q8_1 + dp4a) ----
void launch_gemv_q4_k_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                           cudaStream_t stream = 0);

// ---- FFN Up Fused: Q3_K gate + Q4_K up (shared Q8_1 + dp4a) ----
void launch_ffn_up_fused_q3k_q4k(const float* x, const void* q_gate, const void* q_up, float* out,
                                 int K, int intermediate_dim, cudaStream_t stream);

// ---- FFN Up Fused: Q2_K gate + Q2_K up (shared Q8_1 + dp4a) ----
void launch_ffn_up_fused_q2k_q2k(const float* x, const void* q_gate, const void* q_up, float* out,
                                 int K, int intermediate_dim, cudaStream_t stream);

// ---- PTQ1_0 fused GEMV (Prism ternary, GGUF type 143) ----
// Fused WHT + sign + GDN perm with the dot product: no FP32 weight
// materialization, which is what previously capped -ngl at a few layers.
void launch_gemv_ptq1_0(const float* x, const void* q_weight, float* out, int K, int N,
                        cudaStream_t stream = 0);
void launch_gemv_ptq1_0_batch(const float* x, const void* q_weight, float* out, int M, int K, int N,
                              cudaStream_t stream = 0);

// ---- Typed GEMV dispatch tables ----
// Indexed by DataType enum value. nullptr for unsupported types.
// Defined in cuda_gemv_instances.cu alongside explicit template instantiations.

using GemvFn = void (*)(const float*, const void*, float*, int, int, cudaStream_t);
using GemvBatchFn = void (*)(const float*, const void*, float*, int, int, int, cudaStream_t);

extern const GemvFn gemv_dispatch[29];
extern const GemvBatchFn gemv_batch_dispatch[29];

}  // namespace cuda
}  // namespace forge
