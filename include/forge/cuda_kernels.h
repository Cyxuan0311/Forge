#pragma once

#include <cstddef>
#include <cstdint>

// CUDA scalar types (__half / __nv_bfloat16) referenced by the launch
// declarations below come from the CUDA toolkit headers on CUDA builds. On
// CPU-only builds (no toolkit) a host-side software fallback with identical
// names/layout/rounding is used instead -- fixes the macOS/Windows/ppc64le CI
// "cuda_bf16.h not found" compile failure.
#if defined(__CUDACC__) || defined(USE_CUDA)
#    include <cuda_bf16.h>
#    include <cuda_fp16.h>
#else
#    include "forge/fp16_compat.h"
#endif

#include "forge/types.h"

struct CUstream_st;
typedef CUstream_st* cudaStream_t;

namespace forge {
// Forward declaration — full definition in forge/kv_cache.h.
// Used only as a parameter type in the paged KV launch functions below.
enum class KVCacheDType : int;
}  // namespace forge

namespace forge {
namespace cuda {

void launch_rms_norm(const float* x, const float* weight, float* out, int rows, int cols, float eps,
                     cudaStream_t stream = 0);

// FP32 LayerNorm (2-D x [rows, cols]); weight/bias may be null. Two-pass
// mean/variance matching the CPU reference in operators/cpu/norm.cpp.
void launch_layer_norm(const float* x, const float* weight, const float* bias, float* out, int rows,
                       int cols, float eps, cudaStream_t stream = 0);

void launch_rms_norm_unweighted(const float* x, float* out, int rows, int cols, float eps,
                                cudaStream_t stream = 0);

// Phase 6-A-2: real native FP16 RMSNorm (FP16 storage/arithmetic, FP32
// reduction). Gated at the operator boundary by forge/dtype_contract.h
// (op_supports_lowp / RMS_NORM).
void launch_rms_norm_fp16(const __half* x, const __half* weight, __half* out, int rows, int cols,
                          float eps, cudaStream_t stream = 0);

// Phase 6-A-2: unweighted native FP16 RMSNorm (out = x * rsqrt(mean(x^2)+eps)).
void launch_rms_norm_unweighted_fp16(const __half* x, __half* out, int rows, int cols, float eps,
                                     cudaStream_t stream = 0);

// Phase 6-B-2: real native BF16 RMSNorm (weighted + unweighted: BF16
// storage/arithmetic, FP32 reduction). Gated at the operator boundary by
// forge/dtype_contract.h (RMS_NORM already whitelisted; require_no_bf16 no
// longer applies to it -- retired op-by-op as native kernels land).
void launch_rms_norm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* weight, __nv_bfloat16* out,
                          int rows, int cols, float eps, cudaStream_t stream = 0);
void launch_rms_norm_unweighted_bf16(const __nv_bfloat16* x, __nv_bfloat16* out, int rows, int cols,
                                     float eps, cudaStream_t stream = 0);

// Phase 6-C-2: real native FP8 E4M3 RMSNorm (weighted + unweighted: FP8
// storage, FP32 reduction/math, FP8 output -- forge E4M3 codec via
// forge/fp8_utils.h). Gated at the operator boundary by forge/dtype_contract.h
// (RMS_NORM retired from the op_supports_fp8 ledger in 6-C-2).
void launch_rms_norm_fp8(const uint8_t* x, const uint8_t* weight, uint8_t* out, int rows, int cols,
                         float eps, cudaStream_t stream = 0);
void launch_rms_norm_unweighted_fp8(const uint8_t* x, uint8_t* out, int rows, int cols, float eps,
                                    cudaStream_t stream = 0);

void launch_silu(const float* x, float* out, int n, cudaStream_t stream = 0);

// Phase 6-A-3: real native FP16 SiLU (FP16 storage, FP32 sigmoid/exp compute,
// FP16 output). Gated at the operator boundary by forge/dtype_contract.h
// (op_supports_lowp / SILU).
void launch_silu_fp16(const __half* x, __half* out, int n, cudaStream_t stream = 0);

void launch_gelu(const float* x, float* out, int n, cudaStream_t stream = 0);

void launch_gelu_tanh(const float* x, float* out, int n, cudaStream_t stream = 0);

// Phase 6-A-4: real native FP16 activation family (FP16 storage, FP32
// transcendental compute, FP16 output) -- mirrors the 6-A-2/6-A-3 policy. Each
// op's gate is op_supports_lowp (whitelisted in forge/dtype_contract.h). The
// gated variants (silu_multiply / gelu_multiply) reuse the SILU / GELU gate.
void launch_gelu_fp16(const __half* x, __half* out, int n, cudaStream_t stream = 0);
void launch_gelu_tanh_fp16(const __half* x, __half* out, int n, cudaStream_t stream = 0);
void launch_silu_multiply_fp16(const __half* gate, const __half* up, __half* out, int n,
                               cudaStream_t stream = 0);
void launch_gelu_multiply_fp16(const __half* gate, const __half* up, __half* out, int n,
                               cudaStream_t stream = 0);

// Phase 6-B-3: real native BF16 activation family (BF16 storage, FP32
// transcendental compute, BF16 output) -- mirrors the 6-A-3/6-A-4 policy.
// SILU / GELU / GELU_TANH are retired from require_no_bf16; the gated variants
// reuse the SILU / GELU gate (no new enum).
void launch_silu_bf16(const __nv_bfloat16* x, __nv_bfloat16* out, int n, cudaStream_t stream = 0);
void launch_gelu_bf16(const __nv_bfloat16* x, __nv_bfloat16* out, int n, cudaStream_t stream = 0);
void launch_gelu_tanh_bf16(const __nv_bfloat16* x, __nv_bfloat16* out, int n,
                           cudaStream_t stream = 0);
void launch_silu_multiply_bf16(const __nv_bfloat16* gate, const __nv_bfloat16* up,
                               __nv_bfloat16* out, int n, cudaStream_t stream = 0);
void launch_gelu_multiply_bf16(const __nv_bfloat16* gate, const __nv_bfloat16* up,
                               __nv_bfloat16* out, int n, cudaStream_t stream = 0);

// Phase 6-C-3: native FP8 E4M3 activation family (FP8 storage, FP32
// transcendental compute, FP8 output -- mirrors the 6-A-3/6-A-4/6-B-3 policy and
// reuses the 6-C-2-perf vec16 hardware FP8 codec). SILU / GELU / GELU_TANH are
// retired from the op_supports_fp8 ledger; the gated variants reuse the SILU /
// GELU gate (no new enum). E4M3 E4M3FN storage via the hardware cvt codec.
void launch_silu_fp8(const uint8_t* x, uint8_t* out, int n, cudaStream_t stream = 0);
void launch_gelu_fp8(const uint8_t* x, uint8_t* out, int n, cudaStream_t stream = 0);
void launch_gelu_tanh_fp8(const uint8_t* x, uint8_t* out, int n, cudaStream_t stream = 0);
void launch_silu_multiply_fp8(const uint8_t* gate, const uint8_t* up, uint8_t* out, int n,
                              cudaStream_t stream = 0);
void launch_gelu_multiply_fp8(const uint8_t* gate, const uint8_t* up, uint8_t* out, int n,
                              cudaStream_t stream = 0);

void launch_gelu_multiply(const float* gate, const float* up, float* out, int n,
                          cudaStream_t stream = 0);

// Gemma3/4 per-layer embedding gate: out[s][d] = gelu(gate[s][d]) *
// ple[(row + s) * n_per * n_layer + layer_idx * n_per + d], where `row` comes
// from row_offset_dev when non-null (CUDA-Graph capture safe) else row_offset.
void launch_gelu_mul_per_layer(const float* gate, const float* ple, float* out, int seq_len,
                               int n_per, int n_layer, int layer_idx, int row_offset,
                               const int* row_offset_dev, cudaStream_t stream = 0);

// Phase 6-A-8.0: native FP16 elementwise ADD / MUL (FP16 storage, FP32 compute
// per element, FP16 output) -- the residual-add and gate*up nodes of the 6-A-8
// end-to-end FP16 loop. Gated by op_supports_lowp (ADD / MUL).
void launch_add_fp16(const __half* a, const __half* b, __half* out, int n, cudaStream_t stream = 0);
void launch_multiply_fp16(const __half* a, const __half* b, __half* out, int n,
                          cudaStream_t stream = 0);

// Phase 6-B-5: native BF16 elementwise ADD / MUL (BF16 storage, FP32 compute
// per element, BF16 output). Gated by op_supports_lowp (ADD / MUL retire from
// require_no_bf16 with this step).
void launch_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int n,
                     cudaStream_t stream = 0);
void launch_multiply_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int n,
                          cudaStream_t stream = 0);

void launch_embedding_fp32(const float* weight, const int32_t* indices, float* out, int num_indices,
                           int embed_dim, int vocab_size, bool transposed, cudaStream_t stream = 0);

// Native FP16/BF16 weight table row-gather (out is always FP32). GGUF F16/BF16
// models keep token_embd in the 2-byte format; reading those bytes as float
// silently produces garbage (every second element lands on a real row start).
void launch_embedding_fp16(const void* weight, const int32_t* indices, float* out, int num_indices,
                           int embed_dim, int vocab_size, bool transposed = false,
                           cudaStream_t stream = 0);
void launch_embedding_bf16(const void* weight, const int32_t* indices, float* out, int num_indices,
                           int embed_dim, int vocab_size, bool transposed = false,
                           cudaStream_t stream = 0);

void launch_embedding_q4_0(const void* q_weight, const int32_t* indices, float* out,
                           int num_indices, int embed_dim, int vocab_size, bool transposed = false,
                           cudaStream_t stream = 0);

void launch_embedding_q4_1(const void* q_weight, const int32_t* indices, float* out,
                           int num_indices, int embed_dim, int vocab_size, bool transposed = false,
                           cudaStream_t stream = 0);

void launch_embedding_q4_k(const void* q_weight, const int32_t* indices, float* out,
                           int num_indices, int embed_dim, int vocab_size, bool transposed = false,
                           cudaStream_t stream = 0);

void launch_embedding_q5_k(const void* q_weight, const int32_t* indices, float* out,
                           int num_indices, int embed_dim, int vocab_size, bool transposed = false,
                           cudaStream_t stream = 0);

void launch_embedding_q6_k(const void* q_weight, const int32_t* indices, float* out,
                           int num_indices, int embed_dim, int vocab_size, bool transposed = false,
                           cudaStream_t stream = 0);

void launch_embedding_q2_k(const void* q_weight, const int32_t* indices, float* out,
                           int num_indices, int embed_dim, int vocab_size, bool transposed = false,
                           cudaStream_t stream = 0);

void launch_embedding_q3_k(const void* q_weight, const int32_t* indices, float* out,
                           int num_indices, int embed_dim, int vocab_size, bool transposed = false,
                           cudaStream_t stream = 0);

void launch_rope_fp32(const float* q, const float* k, float* q_out, float* k_out, int num_heads,
                      int head_dim, int seq_len, int64_t pos, float theta, cudaStream_t stream = 0);

// Hadamard (Walsh-Hadamard) activation rotation, applied in place to `out` which
// holds `rows` independent vectors of length `order`. `order` must be a power of
// two in 32..512; anything else returns false and leaves the data untouched
// rather than applying something subtly different. Self-inverse: the same call
// both rotates and un-rotates.
bool launch_hadamard_rotate(const float* in, float* out, int rows, int order,
                            cudaStream_t stream = 0);

// dev_pos (optional): when non-null the kernel loads the true position from
// this device buffer — used by CUDA Graph capture so replay picks up the new
// position without re-issuing kernel params.
void launch_rope_gqa(const float* q, const float* k, float* q_out, float* k_out, int num_q_heads,
                     int num_kv_heads, int head_dim, int seq_len, int64_t pos, float theta,
                     cudaStream_t stream = 0, const int64_t* dev_pos = nullptr);

// Interleaved (llama.cpp GGML_ROPE_TYPE_NORMAL) GQA rope: rotates pairs of
// consecutive head values (x[2j], x[2j+1]), unlike launch_rope_gqa which pairs
// (x[j], x[j + head_dim/2]).
void launch_rope_gqa_interleaved(const float* q, const float* k, float* q_out, float* k_out,
                                 int num_q_heads, int num_kv_heads, int head_dim, int seq_len,
                                 int64_t pos, float theta, cudaStream_t stream = 0,
                                 const int64_t* dev_pos = nullptr);

// Partial-rotary GQA rope (Qwen3.5 partial-rot / text MRoPE): only the first
// n_rot dims rotate (rotate-half pairs within n_rot, freq theta^(-2d/n_rot));
// dims [n_rot, head_dim) pass through unchanged. n_rot == head_dim is
// equivalent to launch_rope_gqa.
void launch_rope_gqa_partial(const float* q, const float* k, float* q_out, float* k_out,
                             int num_q_heads, int num_kv_heads, int head_dim, int n_rot,
                             int seq_len, int64_t pos, float theta, cudaStream_t stream = 0,
                             const int64_t* dev_pos = nullptr);

// YaRN GQA rope (mellum full-attention layers): theta_i = pos * inv_freq_i *
// pair_scale[i], cos/sin scaled by mscale. pair_scale is a [head_dim/2] per-pair
// frequency table exported from the host-side ggml corr-dims computation.
void launch_rope_gqa_yarn(const float* q, const float* k, float* q_out, float* k_out,
                          int num_q_heads, int num_kv_heads, int head_dim, int seq_len, int64_t pos,
                          float theta, const float* pair_scale, float mscale,
                          cudaStream_t stream = 0);

// YaRN row-batched decode RoPE: q/k hold `rows` consecutive one-token rows,
// per-row positions from dev_positions [rows]. Math identical to
// launch_rope_gqa_yarn. Stream-routed for CUDA Graph capture.
void launch_rope_gqa_yarn_rows(const float* q, const float* k, float* q_out, float* k_out,
                               int num_q_heads, int num_kv_heads, int head_dim, int rows,
                               float theta, const float* pair_scale, float mscale,
                               const int64_t* dev_positions, cudaStream_t stream = 0);

void launch_rope_gemma4_gqa(const float* q, const float* k, float* q_out, float* k_out,
                            int num_q_heads, int num_kv_heads, int head_dim, int seq_len,
                            int64_t pos, float theta, const float* freq_factors,
                            cudaStream_t stream = 0);

void launch_rope_gemma4_q_only(const float* q, float* q_out, int num_heads, int head_dim,
                               int seq_len, int64_t pos, float theta, const float* freq_factors,
                               cudaStream_t stream = 0);

// Batched decode RoPE: q/k hold `rows` consecutive one-token rows, each from a
// different sequence, so the position comes from a device array
// (dev_positions[row]) instead of a host scalar. Pass flat [rows, heads,
// head_dim] buffers; q_out/k_out are flat as well.
void launch_rope_gemma4_gqa_rows(const float* q, const float* k, float* q_out, float* k_out,
                                 int num_q_heads, int num_kv_heads, int head_dim, int rows,
                                 float theta, const float* freq_factors, float q_scale,
                                 const int64_t* dev_positions, cudaStream_t stream = 0);

// Q-only variant for layers that own no KV (Gemma4 shared-KV tail layers).
void launch_rope_gemma4_q_only_rows(const float* q, float* q_out, int num_heads, int head_dim,
                                    int rows, float theta, const float* freq_factors,
                                    const int64_t* dev_positions, cudaStream_t stream = 0);

// LFM3 RoPE: Gemma4 math without the sqrt(head_dim) Q pre-scale (attn_factor 1.0;
// attention scale = 1/sqrt(head_dim) is applied by the SDPA).
void launch_rope_lfm3_gqa(const float* q, const float* k, float* q_out, float* k_out,
                          int num_q_heads, int num_kv_heads, int head_dim, int seq_len, int64_t pos,
                          float theta, const float* freq_factors, cudaStream_t stream = 0);

// LFM3 RoPE, single-sided (graph node processes one of Q/K). Same math as
// launch_rope_lfm3_gqa's per-side launch: Gemma4 kernel with q_scale 1.0 and an
// optional freq-factor divisor (nullptr => full rotation, used by SWA layers).
// dev_pos (device int64) drives the per-step position under CUDA-graph capture
// replay (nullptr => use host `pos`).
void launch_rope_lfm3(const float* x, float* x_out, int num_heads, int head_dim, int seq_len,
                      int64_t pos, float theta, const float* freq_factors, cudaStream_t stream = 0,
                      const int64_t* dev_pos = nullptr);

// Gemma4 RoPE, single-sided with an EXPLICIT scale: sqrt(head_dim) for the Q
// side, 1.0 for K (LFM3 uses 1.0 on both sides and folds the attention scale
// into the SDPA instead). dev_pos (device int64 = dev_dyn[0]) drives the
// per-step position under CUDA-graph capture replay (nullptr => host `pos`).
void launch_rope_gemma4_single(const float* x, float* x_out, int num_heads, int head_dim,
                               int seq_len, int64_t pos, float theta, const float* freq_factors,
                               float scale, cudaStream_t stream = 0,
                               const int64_t* dev_pos = nullptr);

// MRoPE (Qwen3-VL): rotate-half over the first n_rot dims, split into three
// sections (temporal / height / width) that each use a distinct positional
// coordinate. `pos3` (device [3] int64) supplies true t/h/w; when null all
// sections use `pos` (text-degenerate). `dev_pos` (device int64) drives the
// per-step position under CUDA-graph capture replay.
void launch_rope_mrope(const float* x, float* x_out, int num_heads, int head_dim, int n_rot,
                       int seq_len, int64_t pos, float theta, cudaStream_t stream = 0,
                       const int64_t* dev_pos = nullptr, const int64_t* pos3 = nullptr);

// Vision MRoPE (Qwen3-VL ViT): rotate-half pairs over head_dim/2 dims with the
// frequency resetting every head_dim/4 pairs. `positions` is a device [seq_len,
// 4] int32 array of absolute (row, col, _, _) grid coordinates per token. Unlike
// the text MRoPE above there is no per-row position accumulation. In-place is
// supported (x == x_out).
void launch_rope_mrope_vision(const float* x, float* x_out, int num_heads, int head_dim,
                              int seq_len, const int32_t* positions, float theta,
                              cudaStream_t stream = 0);

// Partial split-half RoPE (Spark-X2.5): rotate dims [0, n_rot) as pairs
// (x[d], x[d + n_rot/2]), pass through dims [n_rot, head_dim).
void launch_rope_partial_gqa(const float* q, const float* k, float* q_out, float* k_out,
                             int num_q_heads, int num_kv_heads, int head_dim, int n_rot,
                             int seq_len, int64_t pos, float theta, cudaStream_t stream = 0,
                             const int64_t* pos_dev = nullptr);

// Single-sided variant of the above (Spark-X2.5 graph node): same split-half
// partial RoPE math, but for one tensor (q OR k). num_heads is that side's
// head count so the kernel strides per-head correctly.
void launch_rope_partial_one(const float* x, float* out, int num_heads, int head_dim, int n_rot,
                             int seq_len, int64_t pos, float theta, cudaStream_t stream = 0,
                             const int64_t* pos_dev = nullptr);

// Per-head sigmoid gate multiply: x[s, h*head_dim+d] *= sigmoid(gate[s, h])
// (Spark-X2.5 attn output gate).
void launch_headwise_sigmoid_gate_mul(float* x, const float* gate, int seq_len, int num_heads,
                                      int head_dim, cudaStream_t stream = 0);

void launch_expand_kv(const float* kv, float* out, int seq_len, int num_heads, int num_kv_heads,
                      int head_dim, cudaStream_t stream = 0);

void launch_dequant_q4_0(const void* q_data, float* out, int n, cudaStream_t stream = 0);

void launch_dequant_q4_1(const void* q_data, float* out, int n, cudaStream_t stream = 0);

void launch_dequant_q4_k(const void* q_data, float* out, int n, cudaStream_t stream = 0);

void launch_dequant_q4_k_matrix(const void* q_data, float* out, int N, int K,
                                cudaStream_t stream = 0);

// ---- FP32 GEMV ----
void launch_gemv_transB(const float* x, const float* W, float* out, int K, int N,
                        cudaStream_t stream = 0);

void launch_gemv(const float* x, const float* W, float* out, int K, int N, cudaStream_t stream = 0);

// PTQ1_0 ternary GEMV/MMQ (shared activation WHT + Q8_1 quantization).
// Fused Q4_0 GEMV + residual add: out = W·x + residual (M=1 decode attn_proj).
void launch_gemv_q4_0_q8_1_residual(const float* x, const void* q_weight, const float* residual,
                                    float* out, int K, int N, cudaStream_t stream = 0);

void launch_gemv_ptq1_0(const float* x, const void* q_weight, float* out, int K, int N,
                        cudaStream_t stream);
void launch_gemv_ptq1_0_batch(const float* x, const void* q_weight, float* out, int M, int K, int N,
                              cudaStream_t stream);
void launch_mmq_ptq1_0(const float* x, const void* q_weight, float* out, int M, int K, int N,
                       cudaStream_t stream);

// ---- Typed GEMV dispatch tables (indexed by DataType enum value) ----
using GemvFn = void (*)(const float*, const void*, float*, int, int, cudaStream_t);
using GemvBatchFn = void (*)(const float*, const void*, float*, int, int, int, cudaStream_t);

extern const GemvFn gemv_dispatch[29];
extern const GemvBatchFn gemv_batch_dispatch[29];

// ---- Phase 6: MMQ (Matrix-Matrix Quantized) ----
// For large M (>32), replaces dequantize-to-FP32 + cuBLAS with dp4a.
// Pre-quantizes FP32 activations to Q8_1_mmq, then tiled dp4a dot products.
using MmqFn = void (*)(const float*, const void*, float*, int, int, int, cudaStream_t);

// mmq_dispatch is defined in cuda_gemv_instances.cu (generated from
// kernel_manifest.yaml). Sized via the exported mmq_dispatch_size so the
// kernel selector never hard-codes the table length.
extern const MmqFn mmq_dispatch[];
extern const std::size_t mmq_dispatch_size;

void launch_mmq_q3_k(const float* x, const void* q_weight, float* out, int M, int K, int N,
                     cudaStream_t stream = 0);
void launch_mmq_q4_k(const float* x, const void* q_weight, float* out, int M, int K, int N,
                     cudaStream_t stream = 0);
void launch_mmq_q5_k(const float* x, const void* q_weight, float* out, int M, int K, int N,
                     cudaStream_t stream = 0);
void launch_mmq_q4_0(const float* x, const void* q_weight, float* out, int M, int K, int N,
                     cudaStream_t stream = 0);

// Ampere/Ada Q4_0 INT8 MMA GEMM (dequant-on-the-fly, llama.cpp MMQ port).
bool launch_mmq_q4_0_ampere(const float* A, const void* W, float* C, int M, int K, int N,
                            cudaStream_t stream = 0);

// Runtime check for the sm80+ INT8 MMA Q4_0 prefill kernel (K must be a
// multiple of 128).
bool mmq_q4_0_ampere_supported(int K);

// Ampere/Ada Q8_0 INT8 MMA GEMM (dequant-on-the-fly, Q8_0's 34B blocks).
// Returns false if unsupported so callers can fall back to the FP16 dequant +
// cuBLAS path. A/B: FORGE_NO_AMPERE_Q8_0_MMQ.
bool launch_mmq_q8_0_ampere(const float* A, const void* W, float* C, int M, int K, int N,
                            cudaStream_t stream = 0);

// llama.cpp-style stream-k mul_mat_q Q8_0 kernel (I=128, K_vram=256, D4 Q8_1
// activation quantization, Ampere m16n8k32 MMA). Requires K % 256 == 0.
// Returns false to fall back to launch_mmq_q8_0_ampere / FP16 cuBLAS.
// A/B: FORGE_NO_LLAMA_MMQ.
bool launch_mmq_q8_0_llama(const float* A, const void* W, float* C, int M, int K, int N,
                           cudaStream_t stream = 0);
// Fused Q/K/V prefill: shared activation quantize (D4) + three stream-k GEMMs.
// The D4 buffer depends only on (M, K, J_best(M)), so all three weights can
// reuse it. Same math as three launch_mmq_q8_0_llama calls.
bool launch_mmq_q8_0_llama_qkv(const float* A, const void* Wq, const void* Wk, const void* Wv,
                               float* Cq, float* Ck, float* Cv, int Nq, int Nk, int Nv, int M,
                               int K, cudaStream_t stream = 0);
bool launch_ffn_up_fused_q8_0_ampere(const float* A, const void* W1, const void* W3, float* out,
                                     int M, int K, int N, cudaStream_t stream = 0);
void launch_mmq_q6_k(const float* x, const void* q_weight, float* out, int M, int K, int N,
                     cudaStream_t stream = 0);
void launch_mmq_q2_k(const float* x, const void* q_weight, float* out, int M, int K, int N,
                     cudaStream_t stream = 0);
void launch_mmq_q8_0(const float* x, const void* q_weight, float* out, int M, int K, int N,
                     cudaStream_t stream = 0);

// ---- Fused kernels ----
void launch_qkv_fused_q8_0(const float* x, const void* q_wq, int N_q, const void* q_wk, int N_k,
                           const void* q_wv, int N_v, float* out_q, float* out_k, float* out_v,
                           int K, cudaStream_t stream = 0);

void launch_qkv_fused_q4_0(const float* x, const void* q_wq, int N_q, const void* q_wk, int N_k,
                           const void* q_wv, int N_v, float* out_q, float* out_k, float* out_v,
                           int K, const float* bq = nullptr, const float* bk = nullptr,
                           const float* bv = nullptr, cudaStream_t stream = 0);

void launch_qkv_fused_q4_k(const float* x, const void* q_wq, int N_q, const void* q_wk, int N_k,
                           const void* q_wv, int N_v, float* out_q, float* out_k, float* out_v,
                           int K, cudaStream_t stream = 0);

void launch_qkv_fused_q5_k(const float* x, const void* q_wq, int N_q, const void* q_wk, int N_k,
                           const void* q_wv, int N_v, float* out_q, float* out_k, float* out_v,
                           int K, cudaStream_t stream = 0);

void launch_ffn_up_fused_q4_0(const float* x, const void* q_w1, const void* q_w3, float* out, int K,
                              int intermediate_dim, cudaStream_t stream = 0);

void launch_ffn_up_fused_q5_k(const float* x, const void* q_w1, const void* q_w3, float* out, int K,
                              int intermediate_dim, cudaStream_t stream = 0);

void launch_ffn_up_fused_q4_0_q8_1(const float* x, const void* q_w1, const void* q_w3, float* out,
                                   int K, int intermediate_dim, cudaStream_t stream = 0);

void launch_ffn_up_fused_q4_0_batch(const float* x, const void* q_w1, const void* q_w3, float* out,
                                    int M, int K, int intermediate_dim, cudaStream_t stream = 0);

void launch_ffn_up_fused_q4_0_batch_gemv(const float* x, const void* q_w1, const void* q_w3,
                                         float* out, int M, int K, int N, cudaStream_t stream = 0);

void launch_ffn_up_fused_q4_k_batch(const float* x, const void* q_w1, const void* q_w3, float* out,
                                    int M, int K, int intermediate_dim, cudaStream_t stream = 0);

void launch_ffn_up_fused_q4_k(const float* x, const void* q_w1, const void* q_w3, float* out, int K,
                              int intermediate_dim, cudaStream_t stream = 0);

void launch_ffn_up_fused_q4_k_q8_1(const float* x, const void* q_w1, const void* q_w3, float* out,
                                   int K, int intermediate_dim, cudaStream_t stream = 0);

void launch_ffn_up_fused_q8_0(const float* x, const void* q_w1, const void* q_w3, float* out, int K,
                              int intermediate_dim, cudaStream_t stream = 0);

void launch_ffn_up_fused_iq4_xs_q8_1(const float* x, const void* q_w1, const void* q_w3, float* out,
                                     int K, int intermediate_dim, cudaStream_t stream = 0);

// PTQ1_0 ternary FFN gate+up: shared activation WHT/Q8_1 quantization.
void launch_ffn_up_fused_ptq1_0(const float* x, const void* q_w1, const void* q_w3, float* out,
                                int K, int intermediate_dim, cudaStream_t stream = 0);
// PTQ1_0 FFN down + residual add in one kernel.
void launch_ffn_down_fused_ptq1_0(const float* x, const void* w_down, const float* residual,
                                  float* out, int K, int N, cudaStream_t stream = 0);
// PTQ1_0 two-projection GEMV (qkv+z / q+k) sharing one WHT/Q8_1 transform.
void launch_gemv_ptq1_0_pair(const float* x, const void* w1, const void* w2, float* out1,
                             float* out2, int K, int N1, int N2, cudaStream_t stream = 0);

void launch_ffn_up_fused_q4_k_geglu(const float* x, const void* q_w1, const void* q_w3, float* out,
                                    int K, int intermediate_dim, cudaStream_t stream = 0);

void launch_ffn_up_fused_q4_k_geglu_q8_1(const float* x, const void* q_w1, const void* q_w3,
                                         float* out, int K, int intermediate_dim,
                                         cudaStream_t stream = 0);

void launch_ffn_up_fused_q3k_q4k(const float* x, const void* q_gate, const void* q_up, float* out,
                                 int K, int intermediate_dim, cudaStream_t stream = 0);

void launch_ffn_up_fused_q3k_q3k(const float* x, const void* q_gate, const void* q_up, float* out,
                                 int K, int intermediate_dim, cudaStream_t stream = 0);

void launch_ffn_up_fused_q2k_q2k(const float* x, const void* q_gate, const void* q_up, float* out,
                                 int K, int intermediate_dim, cudaStream_t stream = 0);

void launch_dequant_q5_k_matrix(const void* q_data, float* out, int N, int K,
                                cudaStream_t stream = 0);

void launch_dequant_q6_k_matrix(const void* q_data, float* out, int N, int K,
                                cudaStream_t stream = 0);

void launch_dequant_q2_k_matrix(const void* q_data, float* out, int N, int K,
                                cudaStream_t stream = 0);
// inkling2 MoE down experts: Q2_0 (18B/64elem) and NVFP4 (36B/64elem).
void launch_dequant_iq1_s_matrix(const void* q_data, float* out, int N, int K,
                                 cudaStream_t stream = 0);
void launch_dequant_q2_0_matrix(const void* q_data, float* out, int N, int K,
                                cudaStream_t stream = 0);
// Maple TQ1_0: 54B/256 trits, no Hadamard transform.
void launch_dequant_tq1_0_matrix(const void* q_data, float* out, int N, int K,
                                 cudaStream_t stream = 0);
void launch_dequant_nvfp4_matrix(const void* q_data, float* out, int N, int K,
                                 cudaStream_t stream = 0);

void launch_dequant_q3_k_matrix(const void* q_data, float* out, int N, int K,
                                cudaStream_t stream = 0);

void launch_dequant_q5_0_matrix(const void* q_data, float* out, int N, int K,
                                cudaStream_t stream = 0);

void launch_dequant_q5_1_matrix(const void* q_data, float* out, int N, int K,
                                cudaStream_t stream = 0);

void launch_dequant_iq2_s_matrix(const void* q_data, float* out, int N, int K,
                                 cudaStream_t stream = 0);

void launch_flash_attention(const float* Q, const float* K, const float* V, float* O, int q_len,
                            int kv_len, int num_heads, int head_dim, const float* mask = nullptr,
                            bool causal = true, cudaStream_t stream = 0);

void launch_flash_attention_gqa(const float* Q, const float* K, const float* V, float* O, int q_len,
                                int kv_len, int num_heads, int num_kv_heads, int head_dim,
                                const float* mask = nullptr, bool causal = true,
                                cudaStream_t stream = 0);

// Phase 2-C: Vectorized FP32 prefill (Q tile in shared mem + float4 K/V loads).
// Numerically identical to launch_flash_attention_gqa; prefer via the selector.
void launch_flash_attention_gqa_vectorized(const float* Q, const float* K, const float* V, float* O,
                                           int q_len, int kv_len, int num_heads, int num_kv_heads,
                                           int head_dim, const float* mask = nullptr,
                                           bool causal = true, cudaStream_t stream = 0,
                                           // per-head attention-sink logits ([num_heads]
                                           // FP32, on the current device); nullptr = none.
                                           const float* sinks = nullptr);

void launch_flash_attention_gqa_decode(const float* Q, const float* K, const float* V, float* O,
                                       int kv_len, int num_heads, int num_kv_heads, int head_dim,
                                       const float* mask_row = nullptr, cudaStream_t stream = 0,
                                       const int64_t* dev_kvlen = nullptr,
                                       // per-head attention-sink logits ([num_heads] FP32,
                                       // on the current device); nullptr = none.
                                       const float* sinks = nullptr);

// 6-A-7: native FP16 GQA decode (__half storage, FP32 QK^T/softmax/PV, __half
// output). HD 16/32/64/96/128; larger dims rejected host-side, never fallback.
void launch_flash_attention_gqa_decode_fp16(const __half* Q, const __half* K, const __half* V,
                                            __half* O, int kv_len, int num_heads, int num_kv_heads,
                                            int head_dim, const __half* mask_row_or_null = nullptr,
                                            cudaStream_t stream = 0);

// 6-B-6: native BF16-Q GQA decode (decode-first). Q is __nv_bfloat16, K/V stay
// float (authoritative FP32 KV store), FP32 math, __nv_bfloat16 output.
// HD 16/32/64/96/128; larger dims rejected host-side, never fallback.
void launch_flash_attention_gqa_decode_bf16q(const __nv_bfloat16* Q, const float* K, const float* V,
                                             __nv_bfloat16* O, int kv_len, int num_heads,
                                             int num_kv_heads, int head_dim,
                                             const float* mask_row_or_null = nullptr,
                                             cudaStream_t stream = 0);

// 6-B-6.7: all-BF16 GQA decode (BF16 KV extension; decode-only). Q/K/V all
// __nv_bfloat16, FP32 math, __nv_bfloat16 output. Same scope/HD set.
void launch_flash_attention_gqa_decode_bf16(const __nv_bfloat16* Q, const __nv_bfloat16* K,
                                            const __nv_bfloat16* V, __nv_bfloat16* O, int kv_len,
                                            int num_heads, int num_kv_heads, int head_dim,
                                            const __nv_bfloat16* mask_row_or_null = nullptr,
                                            cudaStream_t stream = 0);

// 6-B-7.0: native BF16 vectorized GQA prefill (E2E unlock). All-BF16 QKV,
// FP32 math, BF16 output. HD 16/32/64/96/128; no wmma.
void launch_flash_attention_gqa_prefill_bf16(const __nv_bfloat16* Q, const __nv_bfloat16* K,
                                             const __nv_bfloat16* V, __nv_bfloat16* O, int q_len,
                                             int kv_len, int num_heads, int num_kv_heads,
                                             int head_dim, const __nv_bfloat16* mask, bool causal,
                                             cudaStream_t stream = 0);

// 6-A-7.2: native FP16 vectorized GQA prefill (same dtype contract as decode).
// HD 16/32/64/96/128; larger dims rejected host-side, never fallback.
// Phase 2 round 5: this symbol is now the EXPLICIT vectorized baseline entry
// (bench A/B arm + fallback). The production entry below routes causal
// no-mask prefill through the promoted wmma kernel (Br=64/Bc=16/4 warps):
// hd=64 always; hd=96/128 additionally when FORGE_MMA_PREFILL_HD=1 (default
// off = bitwise unchanged). Dynamic-smem opt-in failure falls back here too.
void launch_flash_attention_gqa_prefill_fp16(const __half* Q, const __half* K, const __half* V,
                                             __half* O, int q_len, int kv_len, int num_heads,
                                             int num_kv_heads, int head_dim,
                                             const __half* mask_or_null = nullptr,
                                             bool causal = true, cudaStream_t stream = 0);

// Frozen 6-A-7.2 vectorized prefill, reachable explicitly. Test/bench A/B arm
// vs the promoted wmma path, and the target of the production entry's
// fallback for every scope outside (hd=64, causal, no mask).
void launch_flash_attention_gqa_prefill_fp16_vectorized(
    const __half* Q, const __half* K, const __half* V, __half* O, int q_len, int kv_len,
    int num_heads, int num_kv_heads, int head_dim, const __half* mask_or_null = nullptr,
    bool causal = true, cudaStream_t stream = 0);

// Phase 2 round 2: __half2 decode candidate (paired __half22float2 conversions
// + hoisted V loads; same FP32 math contract and summation order as the 6-A-7
// baseline; NOT bitwise vs baseline -- FMA contraction differs between the two
// compilations, measured deviation <= 1 FP16 output ULP). Bench/test-only: NOT
// wired into selector or dispatch; production stays on
// launch_flash_attention_gqa_decode_fp16 until the candidate wins a measured A/B.
void launch_flash_attention_gqa_decode_fp16_h2(const __half* Q, const __half* K, const __half* V,
                                               __half* O, int kv_len, int num_heads,
                                               int num_kv_heads, int head_dim,
                                               const __half* mask_row_or_null = nullptr,
                                               cudaStream_t stream = 0);

// Phase 2 round 3: TensorCore (wmma) prefill candidate. f16 operands, f32
// accumulator: QK^T products exact (f16*f16 exact in f32), accumulation f32;
// PV's P operand stored f16 (documented contract amendment -- the one new
// rounding vs the 6-A-7 vectorized baseline). head_dim 64/96/128 (kernel body
// is HEAD_DIM-templated, requires HEAD_DIM % 16 == 0), causal/no mask only.
// Round-3 default shape (Br=32/Bc=32/2 warps); kept for the round-3/4
// measurement history. hd>64 configs use dynamic shared memory (>48KB).
void launch_flash_attention_gqa_prefill_mma_fp16(const __half* Q, const __half* K, const __half* V,
                                                 __half* O, int q_len, int kv_len, int num_heads,
                                                 int num_kv_heads, int head_dim, bool causal,
                                                 cudaStream_t stream = 0);

// Phase 2 round 4: explicit-tile-config scan entry for the wmma prefill
// candidate (same contract amendment as above). head_dim 64/96/128. Scan set:
// br in {32,64} x bc in {16,32,64} x warps in {2,4}, minus br=32 & warps=4
// (wmma M=16: each warp must own >= 16 query rows). hd=128 & bc=64 is refused
// (108.5KB > 99KB dynamic-smem opt-in). Other combos fail loudly. The round-4
// winner (64,16,4) is wired into launch_flash_attention_gqa_prefill_fp16.
void launch_flash_attention_gqa_prefill_mma_cfg(const __half* Q, const __half* K, const __half* V,
                                                __half* O, int q_len, int kv_len, int num_heads,
                                                int num_kv_heads, int head_dim, bool causal, int br,
                                                int bc, int warps, cudaStream_t stream = 0);

void launch_quantize_q4_0(const float* data, void* q_data, int n, cudaStream_t stream = 0);

void launch_quantize_q4_0_matrix(const float* data, void* q_data, int num_rows, int row_len,
                                 cudaStream_t stream = 0);

void launch_dequant_q4_0_matrix_to_rows(const void* q_data, float* out, int num_rows, int row_len,
                                        int stride, int start_row, cudaStream_t stream = 0);

void launch_dequant_q4_0_kv(const void* q_key, const void* q_value, float* key_out,
                            float* value_out, int seq_len, int kv_dim, int filled,
                            cudaStream_t stream = 0);

void launch_add_bias(const float* data, const float* bias, float* out, int n,
                     cudaStream_t stream = 0);

// Row-broadcast bias: out[r, c] = data[r, c] + bias[c], one launch for the whole
// [rows, cols] matrix.
void launch_add_bias_row(const float* data, const float* bias, float* out, int rows, int cols,
                         cudaStream_t stream = 0);

void launch_multiply(const float* a, const float* b, float* out, int n, cudaStream_t stream = 0);

void launch_scale(float* data, float s, int n, cudaStream_t stream = 0);

// Out-of-place scale: y[i] = x[i] * s. The graph SCALE dst kernel writes a
// planned dst buffer (not the input), which the in-place launch_scale cannot
// express.
void launch_scale_to(const float* x, float* y, float s, int n, cudaStream_t stream = 0);

void launch_scale_accumulate(const float* src, float* dst, float s, int n, cudaStream_t stream = 0);

// In-place elementwise helpers used by TTS codec kernels but kept in the
// shared operator library so both inference and TTS maintain one copy.
void launch_add_inplace(float* dst, const float* src, int n, cudaStream_t stream = 0);
// dst[i] += src[i] * (scale ? scale[i % cols] : 1.f) for [rows, cols] tensors.
void launch_add_scaled_rows(float* dst, const float* src, const float* scale, int rows, int cols,
                            cudaStream_t stream = 0);
// dst[r,c] += src[r,c] * scale[r], with one scalar per row.
void launch_add_scaled_rows_scalar(float* dst, const float* src, const float* scale, int rows,
                                   int cols, cudaStream_t stream = 0);
void launch_add_bias_rows_inplace(float* data, const float* bias, int rows, int cols,
                                  cudaStream_t stream = 0);
void launch_clamp(const float* src, float* dst, int n, float lo, float hi, cudaStream_t stream = 0);
void launch_tanh_inplace(float* x, int n, cudaStream_t stream = 0);

// Shared NN-shaped CUDA helpers used by TTS codecs.
// im2col for causal conv1d: cols[t, i*K+kk] = x[t*stride+kk*dilation-pad, i].
void launch_im2col_conv1d(const float* x, float* cols, int seq, int C, int K, int out_len,
                          int stride, int dilation, int pad, cudaStream_t stream = 0);
// Accumulate one convolution tap into an output pre-zeroed by the caller.
void launch_convt_scatter(const float* contrib, float* out, int seq, int Cout, int stride, int kk,
                          int out_len, cudaStream_t stream = 0);
// out[s, c] = x[s, c] * gamma[c] (per-channel scale).
void launch_mul_channels(const float* x, const float* gamma, float* out, int seq, int C,
                         cudaStream_t stream = 0);
// Snake activation: out = x + sin(alpha[c]*x)^2 / alpha[c].
void launch_snake(const float* x, const float* alpha, float* out, int seq, int C,
                  cudaStream_t stream = 0);
// SnakeBeta with pre-folded parameters: x[i] += sin(a[c]*x[i])^2 * b[c].
void launch_snake_beta_inplace(float* x, const float* a, const float* b, int n, int channels,
                               cudaStream_t stream = 0);
// Depthwise Conv1d with symmetric zero padding and dilation.
void launch_dwconv_same(const float* x, const float* w, const float* b, float* out, int T, int C,
                        int K, int dilation, cudaStream_t stream = 0);
// Causal depthwise Conv1d over an already padded/full input:
// out[t,c] = sum_k xfull[(t+k)*C+c]*w[c*K+k] + b[c].
void launch_dwconv_causal(const float* xfull, const float* w, const float* b, float* out, int T_out,
                          int C, int K, cudaStream_t stream = 0);
// Single-token GQA decode attention (q [n_head,d_head], k/v [kv_len,n_head_kv,d_head]).
void launch_gqa_decode_attention(const float* q, const float* kc, const float* vc, float* out,
                                 int kv_len, int n_head, int n_head_kv, int d_head, float scale,
                                 cudaStream_t stream = 0);
// Banded sliding-window attention over [prefix || N] keys.
void launch_window_attention(const float* q, const float* kwin, const float* vwin, float* out,
                             int N, int nkeys, int prefix, int n_head, int n_head_kv, int d_head,
                             int window, int tfm_pos, float scale, cudaStream_t stream = 0);

// More shared helpers used by IndexTTS GPU stages.
void launch_add_arrays(const float* a, const float* b, float* out, int n, cudaStream_t stream = 0);
// data [C,T] channels-first, bias[c] broadcast over T.
void launch_add_bias_channels_inplace(float* data, const float* bias, int C, int T,
                                      cudaStream_t stream = 0);
// x [rows,cols] -> out [cols,rows].
void launch_transpose(const float* x, float* out, int rows, int cols, cudaStream_t stream = 0);
// Channels-first im2col: x [C,seq] -> cols [(C*K+k)*out_len+t]. `reflect`
// selects DiT's padded-reflect indexing instead of zero padding.
void launch_im2col_conv1d_cf(const float* x, float* cols, int seq, int C, int K, int out_len,
                             int stride, int dilation, int pad, bool reflect,
                             cudaStream_t stream = 0);
// Channels-first ConvTranspose scatter: contrib [(Cout*K+k)*T+t] ->
// out[co*(T*stride) + (t*stride+k-pad)], accumulating. Caller pre-zeroes out.
void launch_convt_scatter_cf(const float* contrib, float* out, int Cout, int T, int K, int stride,
                             int pad, cudaStream_t stream = 0);
// v[C] -> out[c*T+t] = v[c].
void launch_replicate_rows(const float* v, float* out, int C, int T, cudaStream_t stream = 0);
// BigVGAN SnakeBeta: a=exp(alpha[c]), b=exp(beta[c]),
// out = x + sin(a*x)^2 / (b + 1e-9).
void launch_snake_beta_exp(const float* x, const float* alpha, const float* beta, float* out,
                           int seq, int C, cudaStream_t stream = 0);

void launch_gelu_tanh_multiply(float* x, const float* y, int n_per, int n_layer, int layer_idx,
                               int seq_len, cudaStream_t stream = 0);

void launch_silu_multiply(const float* gate, const float* up, float* out, int n,
                          cudaStream_t stream = 0);
// Maple: SiLU(min(gate, limit)) * clamp(up, -limit, limit). limit<=0 disables clamping.
void launch_silu_multiply_clamped(const float* gate, const float* up, float* out, int n,
                                  float limit, cudaStream_t stream = 0);

void launch_situ_multiply(const float* gate, const float* up, float* out, float situ_beta,
                          float situ_linear_beta, int n, cudaStream_t stream = 0);

void launch_split_q_gate(const float* q_full, float* q, float* gate, int seq_len, int num_heads,
                         int head_dim, cudaStream_t stream = 0);

// One half per launch: part 0 = q, 1 = gate (dst kernels have single outputs).
void launch_split_q_half(const float* q_full, float* out, int seq_len, int num_heads, int head_dim,
                         int part, cudaStream_t stream = 0);

// Fused [rows, 3*dim] QKV -> separate contiguous [rows, dim] Q/K/V.
void launch_split_fused_qkv(const float* qkv, float* q, float* k, float* v, int rows, int dim,
                            cudaStream_t stream = 0);

void launch_sigmoid_multiply(const float* gate, float* data, int n, cudaStream_t stream = 0);

// Out-of-place: out = x * sigmoid(gate).
void launch_sigmoid_mul(const float* gate, const float* x, float* out, int n,
                        cudaStream_t stream = 0);

void launch_argmax(const float* data, int32_t* out_idx, int n, cudaStream_t stream = 0);

// ---- Repeat Penalty ----
void launch_repeat_penalty(float* logits, const int32_t* token_history, int n_history,
                           float penalty, int vocab_size, cudaStream_t stream = 0);

// ---- GPU Gumbel-max Sampling ----
void launch_gumbel_sample(const float* logits, int32_t* out_token, float temperature, uint64_t seed,
                          int vocab_size, cudaStream_t stream = 0);

// ---- Logit Softcap ----
void launch_logit_softcap(float* logits, float cap, bool apply_softcap, const int* suppress_tokens,
                          int num_suppress, int vocab_size, cudaStream_t stream = 0,
                          float scale = 1.0f);

void launch_dequant_q4_0_matrix(const void* q_data, float* out, int N, int K,
                                cudaStream_t stream = 0);

void launch_dequant_q4_0_matrix_fp16(const void* q_data, void* out, int N, int K,
                                     cudaStream_t stream = 0);

void launch_dequant_q4_1_matrix_fp16(const void* q_data, void* out, int N, int K,
                                     cudaStream_t stream = 0);

void launch_dequant_q4_k_matrix_fp16(const void* q_data, void* out, int N, int K,
                                     cudaStream_t stream = 0);

void launch_dequant_q6_k_matrix_fp16(const void* q_data, void* out, int N, int K,
                                     cudaStream_t stream = 0);
void launch_dequant_q5_k_matrix_fp16(const void* q_data, void* out, int N, int K,
                                     cudaStream_t stream = 0);
void launch_dequant_q8_0_matrix_fp16(const void* q_data, void* out, int N, int K,
                                     cudaStream_t stream = 0);

// Q3_K joined the FP16 whole-matrix dequant family in Phase 5-D, so
// launch_cublas_gemm_quant_fp16() can serve Q3_K weights. It is deliberately
// not auto-selected: the route measured 3.2x slower than MMQ on sm_89 (see
// tensorcore_eligible() in kernel_selector.cpp). Kept because caching this
// dequant per weight tensor is what should flip the decision later.
void launch_dequant_q3_k_matrix_fp16(const void* q_data, void* out, int N, int K,
                                     cudaStream_t stream = 0);

void launch_dequant_q4_1_matrix(const void* q_data, float* out, int N, int K,
                                cudaStream_t stream = 0);

void launch_cublas_sgemm(const float* A, const float* B, float* C, int M, int K, int N, bool transB,
                         cudaStream_t stream = 0);

void launch_cublas_gemm_fp16_fp32(const float* A, const void* B, float* C, int M, int K, int N,
                                  bool transB, cudaStream_t stream = 0);

// BF16 x BF16 -> FP32 GEMM on Tensor Cores, with an FP32 activation. The
// mixed-precision companion to launch_cublas_gemm_bf16 (all-BF16 chain): the
// weight stays BF16 in memory and the activation is narrowed into a small
// grow-only scratch, FP32 accumulate, FP32 out. Reaches this path whenever a
// natively-BF16 GGUF weight meets the FP32 activation chain, instead of falling
// to launch_cublas_sgemm (FP32 SIMT, no Tensor Cores).
void launch_cublas_gemm_bf16_fp32(const float* A, const void* B, float* C, int M, int K, int N,
                                  bool transB, cudaStream_t stream = 0);

// FP32 -> BF16 narrowing (round-to-nearest-even). Not a quantization: it only
// drops the low 16 mantissa bits. Used to match an FP32 activation to a BF16
// weight before the Tensor Core GEMM.
void launch_cast_bf16_matrix(const float* data, void* q_data, int num_rows, int row_len,
                             cudaStream_t stream = 0);

// Phase 6-A-5: native FP16 × FP16 → FP16 GEMM (FP32 accumulate on Tensor Cores).
// Storage FP16 in/out, FP32 reduction -- matches the 6-A-2..6-A-4 activation
// policy. Used by the native FP16 matmul route (MUL_MAT_TRANSB) so a weight that
// already lives as Tensor::FP16 flows into cuBLAS without an FP32 detour.
void launch_cublas_gemm_fp16(const __half* A, const __half* B, __half* C, int M, int K, int N,
                             bool transB, cudaStream_t stream = 0);

// FP16 x FP16 -> FP16 with FP16 accumulate (CUBLAS_COMPUTE_16F). ~1.6x the
// throughput of CUBLAS_COMPUTE_32F on Ada; ~0.26% rms accumulation error at K=3584.
void launch_cublas_gemm_fp16_acc16(const __half* A, const __half* B, __half* C, int M, int K,
                                   int N, bool transB, cudaStream_t stream = 0);

// Phase 6-B-4: native BF16 x BF16 -> BF16 GEMM (FP32 accumulate on Tensor
// Cores). Storage BF16 in/out, FP32 reduction -- matches the 6-B-2..6-B-3
// activation policy. Used by the native BF16 matmul route (MUL_MAT_TRANSB) so
// a weight that already lives as Tensor::BF16 flows into cuBLAS without an
// FP32 detour. MUL_MAT_TRANSB is retired from require_no_bf16.
void launch_cublas_gemm_bf16(const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C,
                             int M, int K, int N, bool transB, cudaStream_t stream = 0);

// Phase 3/5 (Tensor Core): dequantize the whole quantized B [N, K] matrix to
// FP16 and run the FP16 cuBLAS GEMM (FP32 accumulate) on Tensor Cores.
// Supported for every dtype with an FP16 matrix dequant
// (Q4_0/Q4_K/Q5_K/Q6_K/Q8_0; Q5_K added in Phase 5-B). Returns false when dt
// has no FP16 dequant path or when built without FORGE_USE_CUBLAS (in which
// case nothing is launched), so callers can fall back to their SIMT path.
bool launch_cublas_gemm_quant_fp16(DataType dt, const float* A, const void* B_q, float* C, int M,
                                   int K, int N, bool transB, cudaStream_t stream);

// FA-2 style causal prefill (FP32 Q, contiguous F16 K/V cache, FP32 O).
// Returns false if head_dim is unsupported; caller falls back to the scalar path.
bool launch_fa2_prefill_f32q_f16kv(const float* Q, const __half* K, const __half* V, float* O,
                                   int q_len, int kv_len, int num_heads, int num_kv_heads,
                                   int head_dim, cudaStream_t stream = 0);

// Merged Q4_0 FFN gate+up for prefill (M > 1): dequantizes w1 (gate) and w3
// (up) into one contiguous [2N, K] FP16 buffer and runs a single cuBLAS GEMM
// [M,K]x[K,2N], then fused SiLU(gate)*up into out [M,N]. Avoids one GEMM launch
// and lets cuBLAS pick a higher-throughput tile for the wider N. Returns false
// (leaving out untouched) if the scratch allocation fails, so callers can fall
// back to two separate matmul_transB calls.
bool launch_ffn_up_merged_q4_0(const float* A, const void* w1_q, const void* w3_q, float* out,
                               int M, int K, int N, cudaStream_t stream);

// Prefill Q4_0 FFN down_proj with FP16 accumulate (COMPUTE_16F, ~1.6x on Ada).
// A is FP32 [M,K], w2_q is Q4_0 [N,K], out is FP32 [M,N].
bool launch_ffn_down_fp16_acc16(const float* A, const void* w2_q, float* out, int M, int K, int N,
                                cudaStream_t stream);

// Budget (in MB) for the per-weight FP16 dequant cache used by
// launch_cublas_gemm_quant_fp16(). Set from the CLI (--dequant-cache-mb); if
// unset, resolved from the FORGE_DEQUANT_CACHE_MB env var (default 1024). 0
// disables the cache (callers fall back to transient scratch).
void set_dequant_cache_budget_mb(long mb);
// Same, but records the value as a deliberate user choice so the VRAM-aware
// resolver will not override it. Use this from CLI/server option plumbing.
void set_dequant_cache_budget_mb_explicit(long mb);
// True when the budget was pinned by a user-facing surface or FORGE_DEQUANT_CACHE_MB.
bool dequant_cache_budget_is_explicit();
// Re-derive the cache budget from measured free VRAM and the loaded model's FP16
// working set. All-or-nothing: caches the whole working set if free VRAM (minus
// safety_margin_bytes) can hold it, otherwise disables the cache. Call this once
// the weights and the KV cache are both resident. No-op when the budget is
// explicit. Returns the budget in bytes actually adopted.
size_t resolve_dequant_cache_budget_from_vram(size_t safety_margin_bytes);
long dequant_cache_budget_mb();
// Resolved byte budget for the per-weight FP16 dequant cache (0 disables it).
// Lazily derived from the MB budget above (CLI > FORGE_DEQUANT_CACHE_MB env >
// default 1024); an adaptive plan may re-latch it at runtime via
// set_dequant_cache_budget_mb().
size_t dequant_cache_budget_bytes();

// Drop every per-weight FP16 dequant cache entry (freeing device buffers).
// The cache keys on the raw weight pointer with no content validation, so it
// MUST be invalidated whenever weight memory can be reallocated to new
// contents: model unload/reload, and between tests that reuse addresses.
void dequant_cache_clear();

// Bytes currently resident in the dequant cache. This is the memory the memory
// planner treats as *reclaimable*: it may be counted as available when choosing
// an optional cache budget, and released on demand via dequant_cache_trim_to().
size_t dequant_cache_current_bytes();
// Free cache entries (least-recently-used first) until the cache holds at most
// budget_bytes, returning the number of bytes released. Used to hand optional
// cache memory back before a mandatory (KV / workspace) allocation.
size_t dequant_cache_trim_to(size_t budget_bytes);

// ---- VRAM-aware dispatch accounting --------------------------------------
// The TensorCore prefill path keeps a persistent FP16 dequant working set on top
// of the model + KV weights: a per-weight cache (dequant_cache_budget_bytes) plus
// a grow-only scratch holding the largest single weight's FP16 form. The engine
// informs the allocator of those magnitudes once after loading weights; the
// runtime then feeds them into the GPU memory budget
// (forge::GpuMemoryBudget) to decide the cache level and whether TC is
// affordable (see forge::plan_q3k_execution).
void set_dequant_scratch_peak_bytes(size_t bytes);
size_t dequant_scratch_peak_bytes();
// Sum of the FP16 (N*K*2) dequant of every CUDA quantized weight. The persistent
// cache can never hold more than this, so the cache's contribution to the working
// set is min(total, budget) -- not the full budget (an upper cap).
void set_dequant_total_fp16_bytes(size_t bytes);
size_t dequant_total_fp16_bytes();
// Total persistent TC dequant footprint = min(total_fp16_dequant, cache_budget) + scratch_peak.
size_t dequant_required_bytes();

void launch_gemm_tiled(const float* A, const float* B, float* C, int M, int N, int K, bool transB,
                       cudaStream_t stream = 0);

void launch_ffn_down_fused_q4_0(const float* ffn_mid, const void* q_w2, const float* residual,
                                float* out, int K, int hidden_dim, cudaStream_t stream = 0);

void launch_ffn_down_fused_q4_0_q8_1(const float* ffn_mid, const void* q_w2, const float* residual,
                                     float* out, int K, int hidden_dim, cudaStream_t stream = 0);

void launch_ffn_down_fused_q4_1_q8_1(const float* ffn_mid, const void* q_w2, const float* residual,
                                     float* out, int K, int hidden_dim, cudaStream_t stream = 0);

void launch_ffn_down_fused_q4_k(const float* ffn_mid, const void* q_w2, const float* residual,
                                float* out, int K, int hidden_dim, cudaStream_t stream = 0);

void launch_ffn_down_fused_q4_k_q8_1(const float* ffn_mid, const void* q_w2, const float* residual,
                                     float* out, int K, int hidden_dim, cudaStream_t stream = 0);

void launch_ffn_down_fused_q5_k(const float* ffn_mid, const void* q_w2, const float* residual,
                                float* out, int K, int hidden_dim, cudaStream_t stream = 0);

void launch_ffn_down_fused_q3_k(const float* ffn_mid, const void* q_w2, const float* residual,
                                float* out, int K, int hidden_dim, cudaStream_t stream = 0);

void launch_ffn_down_fused_q6_k(const float* ffn_mid, const void* q_w2, const float* residual,
                                float* out, int K, int hidden_dim, cudaStream_t stream = 0);

// Sandwich-norm variant (LFM3): writes down_output into out[], records a per-block
// sum-of-squares into the thread-local scratch pool, then a follow-up kernel does
// the global rms_norm + residual add. Two kernels, no cooperative grid sync
// (which CUDA-graph capture cannot record).
void launch_ffn_down_fused_q6_k_postnorm(const float* ffn_mid, const void* q_w2,
                                         const float* residual, const float* gamma, float eps,
                                         float* out, int K, int hidden_dim,
                                         cudaStream_t stream = 0);

void launch_ffn_down_fused_q8_0(const float* ffn_mid, const void* q_w2, const float* residual,
                                float* out, int K, int hidden_dim, cudaStream_t stream = 0);

void launch_output_proj_q4_0(const float* x, const void* q_weight, float* out, int K, int N,
                             cudaStream_t stream = 0);

void launch_output_proj_q4_0_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                                  cudaStream_t stream = 0);

// Q4_K decode LM-head: Q8_1 + dp4a, cooperative split-K (no memset/atomicAdd).
void launch_output_proj_q4_k_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                                  cudaStream_t stream = 0);

void launch_output_proj_q4_k(const float* x, const void* q_weight, float* out, int K, int N,
                             cudaStream_t stream = 0);

void launch_output_proj_q5_k(const float* x, const void* q_weight, float* out, int K, int N,
                             cudaStream_t stream = 0);

void launch_output_proj_q6_k(const float* x, const void* q_weight, float* out, int K, int N,
                             cudaStream_t stream = 0);

// Q6_K decode LM-head: Q8_1 + dp4a, two rows per warp (bit-identical per row
// to launch_gemv_q6_k_q8_1; falls back to it when K % 256 != 0).
void launch_output_proj_q6_k_q8_1(const float* x, const void* q_weight, float* out, int K, int N,
                                  cudaStream_t stream = 0);

// ---- Output Proj Q4_K Cooperative (small K, e.g., K=1536) ----
// Uses cooperative warp processing instead of split-K for better lane utilization
void launch_output_proj_q4_k_cooperative(const float* x, const void* q_weight, float* out, int K,
                                         int N, cudaStream_t stream = 0);

// ---- Attn Proj Q5_K Cooperative (M=1, decode, 100% lane utilization) ----
void launch_attn_proj_q5_k_cooperative(const float* x, const void* q_weight, float* out, int K,
                                       int N, cudaStream_t stream = 0);

// Same but with fused logit softcap + suppress tokens (saves one kernel launch)
void launch_output_proj_q4_k_cooperative_softcap(const float* x, const void* q_weight, float* out,
                                                 int K, int N, float softcap, bool apply_softcap,
                                                 const int* suppress_tokens, int num_suppress,
                                                 cudaStream_t stream = 0);

// ---- KV Cache quantization kernels: F16, Q8_0, Q4_K ----

void launch_quantize_f16_matrix(const float* data, void* q_data, int num_rows, int row_len,
                                cudaStream_t stream = 0);
// Fused K+V F16 quantization (one kernel launch per KV-cache update).
void launch_quantize_f16_kv_pair(const float* data_k, const float* data_v, void* q_k, void* q_v,
                                 int num_rows, int row_len, cudaStream_t stream = 0);
void launch_dequant_f16_matrix(const void* q_data, float* out, int num_rows, int row_len,
                               cudaStream_t stream = 0);

// Graph-capture KV row write (decode, seq_len == 1): writes the K/V rows into
// their stores. dtype_code = static_cast<int>(KVCacheDType): 0 = FP32 store,
// 1 = F16 store (+ FP32 mirror, single-kernel round-trip), 3 = Q4_0 store
// (+ FP32 mirror, single-kernel round-trip). The write row is
// taken from *dev_pos when non-null (graph replay), else from host_row (plain
// execute path). k_mirror/v_mirror may be null (FP32 stores have no separate
// mirror; attention reads the store tensor directly); Q4_0 requires both.
void launch_kv_rows_write(const float* k_row, const float* v_row, void* k_store, void* v_store,
                          void* k_mirror, void* v_mirror, const int64_t* dev_pos, int64_t host_row,
                          int kv_dim, int max_rows, int dtype_code, cudaStream_t stream = 0);

// Reorder a ring-buffer KV store (physical rotation) into logical order
// [window, kv_dim]. start_pos = position of the just-written token; the newest
// row sits at start_pos % window, the oldest at (start_pos + 1) % window. When
// the buffer has not yet wrapped (filled <= window) the order is already linear.
// start_pos is read from dev_pos (device dynamic-param buffer, capture-safe) when
// non-null, else from host_row. dst must be a planned [window, kv_dim] buffer.
void launch_ring_gather(const float* src, float* dst, int kv_dim, int window,
                        const int64_t* dev_pos, int64_t host_row, cudaStream_t stream = 0);

// Linear (non-ring) sliding-window gather. `src` is the full [max_rows, kv_dim]
// FP32 mirror of a quantized KV store with rows written at absolute position
// `pos`; `dst` is a [window, kv_dim] logically-ordered buffer. Logical row l
// maps to source row max(0, filled - window) + l (filled = start_pos + 1),
// i.e. the LAST `window` rows in oldest->newest order. This mirrors the
// imperative read-side SWA slice used when ring buffers are disabled.
// `dev_pos` reads dev_dyn[0] on the GPU so captured replays track position.
// dst must be a planned [window, kv_dim] FP32 buffer.
void launch_window_gather(const float* src, float* dst, int kv_dim, int window, int src_rows,
                          const int64_t* dev_pos, int64_t host_row, cudaStream_t stream = 0);

void launch_quantize_q8_0_matrix(const float* data, void* q_data, int num_rows, int row_len,
                                 cudaStream_t stream = 0);
void launch_dequant_q8_0_matrix(const void* q_data, float* out, int num_rows, int row_len,
                                cudaStream_t stream = 0);

// PTQ1_0 (Prism ternary): whole-matrix dequant with the folded Hadamard
// rotation undone per 1024-wide row block.
void launch_dequant_ptq1_0_matrix(const void* q_data, float* out, int num_rows, int row_len,
                                  cudaStream_t stream = 0);

void launch_quantize_q4_k_matrix(const float* data, void* q_data, int num_rows, int row_len,
                                 cudaStream_t stream = 0);

// ---- FP8 KV Cache quantization kernels ----
void launch_quantize_fp8_e4m3_matrix(const float* data, void* q_data, int num_rows, int row_len,
                                     cudaStream_t stream = 0);
void launch_quantize_fp8_e5m2_matrix(const float* data, void* q_data, int num_rows, int row_len,
                                     cudaStream_t stream = 0);
void launch_dequant_fp8_e4m3_matrix(const void* q_data, float* out, int num_rows, int row_len,
                                    cudaStream_t stream = 0);
void launch_dequant_fp8_e5m2_matrix(const void* q_data, float* out, int num_rows, int row_len,
                                    cudaStream_t stream = 0);

// Per-(row, kv_head) scaled FP8 quantize/dequantize (maximizes E4M3/E5M2 mantissa usage).
void launch_quantize_fp8_e4m3_scaled(const float* data, void* q_data, float* scales, int num_rows,
                                     int num_kv_heads, int head_dim, cudaStream_t stream = 0);
void launch_quantize_fp8_e5m2_scaled(const float* data, void* q_data, float* scales, int num_rows,
                                     int num_kv_heads, int head_dim, cudaStream_t stream = 0);
void launch_dequant_fp8_e4m3_scaled(const void* q_data, const float* scales, float* out,
                                    int num_rows, int num_kv_heads, int head_dim,
                                    cudaStream_t stream = 0);
void launch_dequant_fp8_e5m2_scaled(const void* q_data, const float* scales, float* out,
                                    int num_rows, int num_kv_heads, int head_dim,
                                    cudaStream_t stream = 0);
// launch_dequant_q4_k_matrix already declared above

// ---- Fused Flash Attention (decode) ----
// Read quantized KV cache directly without dequantizing the entire layer to FP32.
// Q is FP32; K and V remain in their quantized block format and are dequantized on-the-fly.
//
// q_row_size: bytes per KV row (for the entire kv_dim = num_kv_heads * head_dim)

void launch_fused_flash_attention_gqa_decode_q4_0(const float* Q, const void* q_K, const void* q_V,
                                                  float* O, int kv_len, int num_heads,
                                                  int num_kv_heads, int head_dim, size_t q_row_size,
                                                  const float* mask_row = nullptr,
                                                  cudaStream_t stream = 0);

// Graph-capture variant of the Q4_0 decode kernel: kv_len comes from the
// device-side dynamic param buffer, so graph replay tracks KV growth. Reads the
// same contiguous Q4_0 store as the imperative decode path, keeping the graph
// bit-identical to it.
void launch_fused_flash_attention_gqa_decode_q4_0_dyn(const float* Q, const void* q_K,
                                                      const void* q_V, float* O, int kv_len,
                                                      int num_heads, int num_kv_heads, int head_dim,
                                                      size_t q_row_size, const float* mask_row,
                                                      cudaStream_t stream,
                                                      const int64_t* dev_kvlen);

void launch_fused_flash_attention_gqa_decode_f16(const float* Q, const void* q_K, const void* q_V,
                                                 float* O, int kv_len, int num_heads,
                                                 int num_kv_heads, int head_dim, size_t q_row_size,
                                                 const float* mask_row = nullptr,
                                                 cudaStream_t stream = 0);

// Graph-capture variant: kv_len is read from the device-side dynamic param buffer
// (dev_kvlen) instead of the baked launch arg, so a replaying CUDA Graph tracks KV
// growth per decode step. Used by the graph attention dst kernel for FP16 KV.
void launch_fused_flash_attention_gqa_decode_f16_dyn(const float* Q, const void* q_K,
                                                     const void* q_V, float* O, int kv_len,
                                                     int num_heads, int num_kv_heads, int head_dim,
                                                     size_t q_row_size, const float* mask_row,
                                                     cudaStream_t stream, const int64_t* dev_kvlen);

void launch_fused_flash_attention_gqa_decode_q8_0(const float* Q, const void* q_K, const void* q_V,
                                                  float* O, int kv_len, int num_heads,
                                                  int num_kv_heads, int head_dim, size_t q_row_size,
                                                  const float* mask_row = nullptr,
                                                  cudaStream_t stream = 0);

// Q4_K fused GQA decode (online dequant). PoC only — not yet wired into the engine
// router. Reads Q4_K-quantized KV blocks directly. head_dim must be a multiple of 256
// (one Q4_K block per kv-head) to align with the contiguous KV store layout.
void launch_fused_flash_attention_gqa_decode_q4_k(const float* Q, const void* q_K, const void* q_V,
                                                  float* O, int kv_len, int num_heads,
                                                  int num_kv_heads, int head_dim, size_t q_row_size,
                                                  const float* mask_row = nullptr,
                                                  cudaStream_t stream = 0);

// Mixed-dtype fused GQA decode: K and V may be stored in different formats with
// independent row sizes. k_fmt / v_fmt are 0 = q8_0, 1 = q4_0, 2 = f16.
//
// Returns false for an unsupported (head_dim, format) combination; the caller
// must then fall back to the materialising path and say so, never silently.
bool launch_fused_flash_attention_gqa_decode_mixed(const float* Q, const void* q_K, const void* q_V,
                                                   float* O, int kv_len, int num_heads,
                                                   int num_kv_heads, int head_dim,
                                                   size_t k_row_size, size_t v_row_size, int k_fmt,
                                                   int v_fmt, const float* mask_row = nullptr,
                                                   cudaStream_t stream = 0);

// Paged mixed-dtype decode: same dtype coverage and same head_dim limits as the
// contiguous launcher above, but KV rows are resolved through the page table, so
// an asymmetric K/V pair can be served from paged storage. k_fmt/v_fmt use the
// same codes (0 = q8_0, 1 = q4_0, 2 = f16).
bool launch_paged_flash_attention_gqa_decode_mixed(const float* Q, void* const* k_pages,
                                                   void* const* v_pages, const int32_t* page_ids,
                                                   float* O, int kv_len, int num_heads,
                                                   int num_kv_heads, int head_dim, int page_size,
                                                   size_t k_row_size, size_t v_row_size, int k_fmt,
                                                   int v_fmt, const float* mask_row = nullptr,
                                                   cudaStream_t stream = 0, int ring_pages = 0);

// FP8 fused GQA decode (online dequant). q_K/q_V point at the quantized cache.
void launch_fused_flash_attention_gqa_decode_fp8_e4m3(
    const float* Q, const void* q_K, const void* q_V, float* O, int kv_len, int num_heads,
    int num_kv_heads, int head_dim, size_t q_row_size, const float* mask_row = nullptr,
    const float* k_scales = nullptr, const float* v_scales = nullptr, cudaStream_t stream = 0);
void launch_fused_flash_attention_gqa_decode_fp8_e5m2(
    const float* Q, const void* q_K, const void* q_V, float* O, int kv_len, int num_heads,
    int num_kv_heads, int head_dim, size_t q_row_size, const float* mask_row = nullptr,
    const float* k_scales = nullptr, const float* v_scales = nullptr, cudaStream_t stream = 0);

// ---- KV-tiled flash-attention PREFILL (Phase 2-C tiling + Phase 2-B formats) ----
// One shared kernel template; the KV dtype is a compile-time policy and both
// contiguous and paged layouts are supported. Unlike the kernels above, this
// family does NOT keep a per-thread local_acc[HEAD_DIM] accumulator: KV is
// processed in tiles and the accumulator is distributed over the head dim,
// which is what makes larger head dims viable occupancy-wise.
// mask is the 2-D [q_len, kv_len] mask (or nullptr for causal-only).
// k_scales/v_scales are the per-(row, kv_head) FP8 scale buffers, or nullptr.

// Contiguous FP32 KV (row stride = num_kv_heads * head_dim floats).
void launch_fused_flash_attention_gqa_prefill_fp32(const float* Q, const float* K, const float* V,
                                                   float* O, int q_len, int kv_len, int num_heads,
                                                   int num_kv_heads, int head_dim,
                                                   const float* mask = nullptr, bool causal = true,
                                                   cudaStream_t stream = 0);

// Contiguous quantized KV (row_bytes =
// KVCache::block_nbytes(dtype, num_kv_heads * head_dim)).
#define FORGE_DECL_QUANT_PREFILL(NAME)                                                           \
    void NAME(const float* Q, const void* q_K, const void* q_V, float* O, int q_len, int kv_len, \
              int num_heads, int num_kv_heads, int head_dim, size_t q_row_size,                  \
              const float* mask = nullptr, bool causal = true, const float* k_scales = nullptr,  \
              const float* v_scales = nullptr, cudaStream_t stream = 0)

FORGE_DECL_QUANT_PREFILL(launch_fused_flash_attention_gqa_prefill_q4_0);
FORGE_DECL_QUANT_PREFILL(launch_fused_flash_attention_gqa_prefill_f16);
FORGE_DECL_QUANT_PREFILL(launch_fused_flash_attention_gqa_prefill_q8_0);
FORGE_DECL_QUANT_PREFILL(launch_fused_flash_attention_gqa_prefill_fp8_e4m3);
FORGE_DECL_QUANT_PREFILL(launch_fused_flash_attention_gqa_prefill_fp8_e5m2);

// Paged quantized KV: rows resolve through page_ptrs[page_ids[j / page_size]].
// `ring_pages` (>0) marks a SWA layer whose page table is a fixed-size ring of
// ring_pages entries; a logical KV position j maps to slot
// (j/page_size)%ring_pages. 0 (default) = legacy absolute page indexing.
#define FORGE_DECL_PAGED_PREFILL(NAME)                                                             \
    void NAME(const float* Q, void* const* k_pages, void* const* v_pages, const int32_t* page_ids, \
              float* O, int q_len, int kv_len, int num_heads, int num_kv_heads, int head_dim,      \
              int page_size, size_t q_row_size, const float* mask = nullptr, bool causal = true,   \
              const float* k_scales = nullptr, const float* v_scales = nullptr,                    \
              cudaStream_t stream = 0, int ring_pages = 0)

FORGE_DECL_PAGED_PREFILL(launch_paged_flash_attention_gqa_prefill_fp32);
FORGE_DECL_PAGED_PREFILL(launch_paged_flash_attention_gqa_prefill_q4_0);
FORGE_DECL_PAGED_PREFILL(launch_paged_flash_attention_gqa_prefill_f16);
FORGE_DECL_PAGED_PREFILL(launch_paged_flash_attention_gqa_prefill_q8_0);
FORGE_DECL_PAGED_PREFILL(launch_paged_flash_attention_gqa_prefill_fp8_e4m3);
FORGE_DECL_PAGED_PREFILL(launch_paged_flash_attention_gqa_prefill_fp8_e5m2);

#undef FORGE_DECL_QUANT_PREFILL
#undef FORGE_DECL_PAGED_PREFILL

// ---- Paged Flash Attention (Phase 4) ----
// KV cache is held in fixed-size pages; the sequence page table (page_ids)
// maps logical KV index -> physical page id. K/V rows are resolved through
// the page table at access time, never materialized into a contiguous buffer.
//
// launch_kv_scatter: writes n_tokens FP32 K/V rows starting at logical
// position `pos` into the paged cache, quantizing to `dtype` in-place.
//   k_src/v_src:       device FP32 source rows (n_tokens * kv_dim each)
//   k_page_ptrs/v_page_ptrs: device array of page base pointers (per layer)
//   page_ids:          device array, logical page idx -> physical page id
//   k_row_bytes/v_row_bytes: bytes per K/V row (kv_dim * dtype element size)
//   type_k/type_v: cache dtype per side. Separate because -ctk/-ctv allow an
//                  asymmetric pair; passing one dtype for both wrote V with K's
//                  block layout into storage sized for V's.
//
// launch_paged_flash_attention_gqa_decode_*: paged decode (seq_len==1)
//   Q:                 device FP32 query, [num_heads, head_dim]
//   k_page_ptrs/v_page_ptrs / page_ids: as above
//   O:                 device FP32 output, [num_heads, head_dim]
//   q_row_size:        bytes per KV row (full kv_dim = num_kv_heads*head_dim)
//   kv_start:          first logical position to attend (inclusive). Enables
//                      sliding-window layers to read only their last n rows
//                      without building an additive mask: the loop walks
//                      [kv_start, kv_len) while page indexing stays absolute.
//                      Added after mask_row so existing call sites (which pass
//                      only mask_row and a stream 0) keep their meaning.

void launch_kv_scatter(const float* k_src, const float* v_src, void* const* k_page_ptrs,
                       void* const* v_page_ptrs, const int32_t* page_ids, int n_tokens, int64_t pos,
                       int page_size, int kv_dim, size_t k_row_bytes, size_t v_row_bytes,
                       KVCacheDType type_k, KVCacheDType type_v, cudaStream_t stream = 0,
                       int ring_pages = 0);

// Row-batched scatter for real multi-sequence decode (CUDA Graph capture path):
// one launch serves `rows` sequences, each writing its single K/V token at
// logical position d_pos[r] through its OWN page table page_ids_by_row[r].
// k_src/v_src are flat [rows, kv_dim] FP32. All per-row variation (position,
// page table) comes from device arrays, so the launch shape is identical every
// step and safe to capture.
void launch_kv_scatter_rows(const float* k_src, const float* v_src, void* const* k_page_ptrs,
                            void* const* v_page_ptrs, const int32_t* const* page_ids_by_row,
                            const int64_t* d_pos, int rows, int page_size, int kv_dim,
                            size_t k_row_bytes, size_t v_row_bytes, KVCacheDType type_k,
                            KVCacheDType type_v, cudaStream_t stream = 0, int ring_pages = 0);

// Single-sequence paged decode. `ring_pages` (>0) selects the SWA ring
// page-table slot resolution (j/page_size)%ring_pages; 0 = legacy absolute
// page indexing. Must be passed by the host for any SWA ring layer, otherwise
// j >= window reads past the end of the ring-sized table (illegal access).
void launch_paged_flash_attention_gqa_decode_q4_0(const float* Q, void* const* k_page_ptrs,
                                                  void* const* v_page_ptrs, const int32_t* page_ids,
                                                  float* O, int kv_len, int num_heads,
                                                  int num_kv_heads, int head_dim, int page_size,
                                                  size_t q_row_size,
                                                  const float* mask_row = nullptr, int kv_start = 0,
                                                  cudaStream_t stream = 0, int ring_pages = 0);

void launch_paged_flash_attention_gqa_decode_f16(const float* Q, void* const* k_page_ptrs,
                                                 void* const* v_page_ptrs, const int32_t* page_ids,
                                                 float* O, int kv_len, int num_heads,
                                                 int num_kv_heads, int head_dim, int page_size,
                                                 size_t q_row_size, const float* mask_row = nullptr,
                                                 int kv_start = 0, cudaStream_t stream = 0,
                                                 int ring_pages = 0);

void launch_paged_flash_attention_gqa_decode_q8_0(const float* Q, void* const* k_page_ptrs,
                                                  void* const* v_page_ptrs, const int32_t* page_ids,
                                                  float* O, int kv_len, int num_heads,
                                                  int num_kv_heads, int head_dim, int page_size,
                                                  size_t q_row_size,
                                                  const float* mask_row = nullptr, int kv_start = 0,
                                                  cudaStream_t stream = 0, int ring_pages = 0);

void launch_paged_flash_attention_gqa_decode_q4_k(const float* Q, void* const* k_page_ptrs,
                                                  void* const* v_page_ptrs, const int32_t* page_ids,
                                                  float* O, int kv_len, int num_heads,
                                                  int num_kv_heads, int head_dim, int page_size,
                                                  size_t q_row_size,
                                                  const float* mask_row = nullptr, int kv_start = 0,
                                                  cudaStream_t stream = 0, int ring_pages = 0);

void launch_paged_flash_attention_gqa_decode_fp32(const float* Q, void* const* k_page_ptrs,
                                                  void* const* v_page_ptrs, const int32_t* page_ids,
                                                  float* O, int kv_len, int num_heads,
                                                  int num_kv_heads, int head_dim, int page_size,
                                                  size_t q_row_size,
                                                  const float* mask_row = nullptr, int kv_start = 0,
                                                  cudaStream_t stream = 0, int ring_pages = 0);

void launch_paged_flash_attention_gqa_decode_fp8_e4m3(
    const float* Q, void* const* k_page_ptrs, void* const* v_page_ptrs, const int32_t* page_ids,
    float* O, int kv_len, int num_heads, int num_kv_heads, int head_dim, int page_size,
    size_t q_row_size, const float* mask_row = nullptr, int kv_start = 0, cudaStream_t stream = 0,
    int ring_pages = 0);
void launch_paged_flash_attention_gqa_decode_fp8_e5m2(
    const float* Q, void* const* k_page_ptrs, void* const* v_page_ptrs, const int32_t* page_ids,
    float* O, int kv_len, int num_heads, int num_kv_heads, int head_dim, int page_size,
    size_t q_row_size, const float* mask_row = nullptr, int kv_start = 0, cudaStream_t stream = 0,
    int ring_pages = 0);

// ---- Row-batched paged decode ----
// One launch for the whole batch: grid = rows * num_heads. Q/O are flat
// [rows, num_heads * head_dim] FP32; every row is one token of its own
// sequence, so the page table (page_ids_by_row[row]), kv_len[row] and
// kv_start[row] come from device arrays. The launch shape and argument set
// are step-independent (a precondition for graph capture).
// max_kv_len is used only to size the FP32 kernel's shared-memory page-base
// stage. mask_row is not supported (SWA decode uses per-row kv_start).
#define FORGE_DECL_PAGED_DECODE_ROWS(NAME)                                                         \
    void NAME(const float* Q, void* const* k_page_ptrs, void* const* v_page_ptrs,                  \
              const int32_t* const* page_ids_by_row, float* O, int rows, const int* d_kv_len,      \
              const int* d_kv_start, int num_heads, int num_kv_heads, int head_dim, int page_size, \
              size_t q_row_size, int max_kv_len, int ring_pages = 0, cudaStream_t stream = 0)

FORGE_DECL_PAGED_DECODE_ROWS(launch_paged_flash_attention_gqa_decode_rows_fp32);
// FP32 row-batched paged decode with attention sinks (flint-style): math
// identical to the plain variant, plus per-head sink logits joined into the
// online softmax (running max = sinks[h], running sum = 1). sinks = [num_heads]
// FP32 device array; must be a stable pointer across graph replays.
void launch_paged_flash_attention_gqa_decode_rows_fp32_sinks(
    const float* Q, void* const* k_page_ptrs, void* const* v_page_ptrs,
    const int32_t* const* page_ids_by_row, float* O, int rows, const int* d_kv_len,
    const int* d_kv_start, int num_heads, int num_kv_heads, int head_dim, int page_size,
    size_t q_row_size, int max_kv_len, cudaStream_t stream, const float* sinks, int ring_pages = 0);
void launch_paged_flash_attention_gqa_decode_rows_q8_0_sinks(
    const float* Q, void* const* k_page_ptrs, void* const* v_page_ptrs,
    const int32_t* const* page_ids_by_row, float* O, int rows, const int* d_kv_len,
    const int* d_kv_start, int num_heads, int num_kv_heads, int head_dim, int page_size,
    size_t q_row_size, int max_kv_len, cudaStream_t stream, const float* sinks, int ring_pages = 0);
FORGE_DECL_PAGED_DECODE_ROWS(launch_paged_flash_attention_gqa_decode_rows_f16);
FORGE_DECL_PAGED_DECODE_ROWS(launch_paged_flash_attention_gqa_decode_rows_q8_0);
FORGE_DECL_PAGED_DECODE_ROWS(launch_paged_flash_attention_gqa_decode_rows_q4_0);
FORGE_DECL_PAGED_DECODE_ROWS(launch_paged_flash_attention_gqa_decode_rows_q4_k);
FORGE_DECL_PAGED_DECODE_ROWS(launch_paged_flash_attention_gqa_decode_rows_fp8_e4m3);
FORGE_DECL_PAGED_DECODE_ROWS(launch_paged_flash_attention_gqa_decode_rows_fp8_e5m2);

#undef FORGE_DECL_PAGED_DECODE_ROWS

// ---- MoE Router ----
void launch_moe_router(const float* logits, int* expert_indices, float* expert_weights,
                       float* softmax_buf, int n_expert, int n_expert_used, int seq_len,
                       cudaStream_t stream = 0, float softmax_eps = 1e-8f, float topk_eps = 1e-8f);

// Shared-expert gate: acc[t,i] += sigmoid(dot(x[t], gate)) * shared[t,i].
// The dot uses double accumulation to match the CPU reference order.
void launch_moe_shared_gate_add(const float* x, const float* gate, const float* shared, float* acc,
                                int hidden_dim, int seq_len, cudaStream_t stream = 0);

// bailingmoe3 语义路由 (sigmoid + bias + 分组 top-k + renorm), 全程设备端。
// bias 为 nullptr 时不加偏置; norm_w 非 0 时权重除以 max(topk_sum, 6.1e-5)。
// bias_on_logits 非 0 时偏置加在 logits 上再做 top-k (bienenelfe1), 否则加在
// sigmoid 概率上 (minicpm5-moe / muse-spark)。
void launch_moe_router_sigmoid(const float* logits, const float* bias, int* expert_indices,
                               float* expert_weights, int n_expert, int n_expert_used, int n_group,
                               int n_group_used, int norm_w, float w_scale, int seq_len,
                               cudaStream_t stream = 0, int bias_on_logits = 0);

void launch_moe_router_scale(const float* x, const float* scale, float* out, int hidden_dim,
                             float inv_sqrt, float eps, int seq_len, cudaStream_t stream = 0);

// ---- MoE Expert GEMV ----
// apply_weight=false skips the routing-weight multiply (used for gate/up
// projections, where the weight must only be applied at the down step).
template <DataType DT>
void launch_moe_expert_gemv(const float* x, const void* q_w_3d, float* out,
                            const int* expert_indices, const float* expert_weights, int K, int N,
                            int n_expert, int n_expert_used, int n_tokens, cudaStream_t stream = 0,
                            bool apply_weight = true);

// ---- Slot-Indexed Fused MoE GEMV (per-expert activation) ----
// Reference semantics:
//   out[t] = Σ_k w[t,k] · down_{e[t,k]}( silu(gate_{e[t,k]}(x[t])) ⊙ up_{e[t,k]}(x[t]) )
// The nonlinearity must be applied per expert, so gate/up results are stored per
// slot (slot = t*n_expert_used + k) instead of being atomically accumulated
// across experts like launch_moe_expert_gemv does. Slots match the layout
// launch_moe_router writes for indices/weights — no repacking needed.
template <DataType DT>
void launch_moe_expert_gateup_slots(const float* x, const void* q_gate, const void* q_up,
                                    float* out_gate, float* out_up, const int* expert_indices,
                                    int K, int N, int n_expert, int n_expert_used, int n_tokens,
                                    cudaStream_t stream = 0);

// down: weighted per-slot accumulate into per-token output (deterministic slot
// order, no atomics). x is the gated activation [n_tokens*n_expert_used, K].
template <DataType DT>
void launch_moe_expert_down_slots(const float* x, const void* q_down, float* out,
                                  const int* expert_indices, const float* expert_weights, int K,
                                  int N, int n_expert, int n_expert_used, int n_tokens,
                                  cudaStream_t stream = 0);

// Row-parallel variant for wide-K Q5_K/Q6_K experts: four lanes cooperate on
// one output row (one K block each) and the grid is split over (slot,row).
// `part` must hold n_tokens*n_expert_used*N floats; the launcher reduces it
// into `out` in deterministic slot order.
template <DataType DT>
void launch_moe_expert_down_slots_v3(const float* x, const void* q_down, float* out, float* part,
                                     const int* expert_indices, const float* expert_weights, int K,
                                     int N, int n_expert, int n_expert_used, int n_tokens,
                                     cudaStream_t stream = 0);

// Row-parallel gate/up slots: LANES lanes cooperate on one output row (one K
// block per lane), so K=2048 Q4_K uses all 32 lanes of a warp instead of 8.
// Same slot output layout as launch_moe_expert_gateup_slots; falls back to the
// generic slot kernel when the K direction has more than 8 blocks.
template <DataType DT>
void launch_moe_expert_gateup_slots_rp(const float* x, const void* q_gate, const void* q_up,
                                       float* out_gate, float* out_up, const int* expert_indices,
                                       int K, int N, int n_expert, int n_expert_used, int n_tokens,
                                       cudaStream_t stream = 0);

// ---- GeGLU Split ----
void launch_gelu_tanh_multiply_split(const float* gate_up, float* out, int half_dim, int n_tokens,
                                     cudaStream_t stream = 0);

// ---- Grouped IQ2_S MoE (phimoe): all-device, slot-strided ----
// gate+up: computes both projections for every (token,k) slot in one pass,
// writing unscaled per-slot results (routing weights apply only at the down
// projection). q_gate/q_up are [n_expert, N, K] axis-0 expert slabs.
void launch_moe_expert_iq2_s_gateup(const float* x, const void* q_gate, const void* q_up,
                                    float* out_gate, float* out_up, const int* expert_indices,
                                    int K, int N, int n_expert, int n_expert_used, int n_tokens,
                                    cudaStream_t stream = 0);

// down: weighted per-slot accumulate into per-token output (deterministic
// slot order, no atomics). out must be pre-zeroed.
void launch_moe_expert_iq2_s_down(const float* x, const void* q_down, float* out,
                                  const int* expert_indices, const float* expert_weights, int K,
                                  int N, int n_expert, int n_expert_used, int n_tokens,
                                  cudaStream_t stream = 0);

// ---- I-Quant Dequantization (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_S, IQ4_NL) ----

void launch_dequant_iq2_xxs_matrix(const void* q_data, float* out, int N, int K,
                                   cudaStream_t stream = 0);

void launch_dequant_iq2_xs_matrix(const void* q_data, float* out, int N, int K,
                                  cudaStream_t stream = 0);

void launch_dequant_iq3_s_matrix(const void* q_data, float* out, int N, int K,
                                 cudaStream_t stream = 0);

// Device-side embedding row gather for IQ3_S tables: dequantizes only the
// selected rows straight from the quantized device buffer. Eliminates the
// blocking indices-D2H + host dequant + H2D round trip of the generic IQ
// fallback (that D2H drains the whole default-stream pipeline every decode
// step). Layout must match launch_dequant_iq3_s_matrix: [N rows, K cols],
// quant row-major; transposed tables pass row=dim, col=vocab (K=vocab_size).
void launch_embedding_iq3_s(const void* q_weight, const int32_t* indices, float* out,
                            int num_indices, int embed_dim, int vocab_size, bool transposed,
                            cudaStream_t stream = 0);

void launch_dequant_iq4_nl_matrix(const void* q_data, float* out, int N, int K,
                                  cudaStream_t stream = 0);

// Lazily upload IQ-type lookup tables (grids + sign tables) to constant memory.
// Must be called before any GEMV/MMQ kernel that references them; safe to call
// repeatedly (no-op after the first upload).
void ensure_iq2_xs_tables();
void ensure_iq3_s_tables();

// ---- SSM kernels ----
void launch_ssm_preprocess(const float* alpha, const float* beta, const float* dt_bias,
                           const float* ssm_a, float* gate_out, float* beta_out, int seq_len,
                           int num_v_heads, cudaStream_t stream = 0);

void launch_ssm_conv1d(const float* x, const float* weight, float* conv_state, float* y,
                       int seq_len, int conv_channels, int d_conv, cudaStream_t stream = 0);

void launch_ssm_silu_split(const float* conv_out, float* q, float* k, float* v, int seq_len,
                           int key_dim, int value_dim, cudaStream_t stream = 0);

void launch_ssm_per_head_l2norm(float* data, int seq_len, int num_heads, int head_dim, float eps,
                                cudaStream_t stream = 0);

// Decode-only (seq_len == 1) single-launch SSM prologue: preprocess + causal
// conv1d + SiLU split + per-head L2 norm. Bit-identical to the four standalone
// kernels. Requires head_dim == key_dim/num_k_heads == value_dim/num_v_heads,
// head_dim >= num_v_heads and 2 <= d_conv <= 8.
void launch_ssm_pre_conv_fused(const float* x, const float* conv_w, float* conv_state, float* y,
                               const float* alpha, const float* beta, const float* dt_bias,
                               const float* ssm_a, float* gate_out, float* beta_out, float* q,
                               float* k, float* v, int num_k_heads, int num_v_heads, int head_dim,
                               int key_dim, int value_dim, int d_conv, int conv_channels, float eps,
                               cudaStream_t stream = 0);

void launch_ssm_gated_delta_net(const float* q, const float* k, const float* v, const float* gate,
                                const float* beta, float* ssm_state, float* output, int seq_len,
                                int head_k_dim, int head_v_dim, int num_k_heads, int num_v_heads,
                                cudaStream_t stream = 0);

// Decode-only fused GDN + gated norm. Returns false via `supported` when the
// dimensions or shared-memory budget require the two-kernel fallback.
void launch_ssm_gated_delta_norm_fused(const float* q, const float* k, const float* v,
                                       const float* gate, const float* beta, const float* z,
                                       const float* norm_w, float* ssm_state, float* output,
                                       int seq_len, int head_k_dim, int head_v_dim, int num_k_heads,
                                       int num_v_heads, float eps, cudaStream_t stream = 0,
                                       bool* supported = nullptr);

void launch_ssm_gated_norm(float* delta_out, const float* z, const float* norm_w, int seq_len,
                           int head_v_dim, int num_v_heads, float eps, cudaStream_t stream = 0,
                           bool sigmoid_gate = false);

// Graph-typed variants: dst 注入每节点只有一个计划输出, 多输出内核按 part 拆开,
// 就地内核提供 out-of-place 版本（读计划输入, 写计划 dst）。
// part 语义: preprocess 0=gate(softplus) 1=beta(sigmoid); silu_split 0=q 1=k 2=v。
void launch_ssm_preprocess_part(const float* alpha, const float* beta, const float* dt_bias,
                                const float* ssm_a, float* out, int seq_len, int num_v_heads,
                                int part, cudaStream_t stream = 0);

void launch_ssm_silu_split_part(const float* conv_out, float* out, int seq_len, int key_dim,
                                int value_dim, int part, cudaStream_t stream = 0);

void launch_ssm_per_head_l2norm_out(const float* in, float* out, int seq_len, int num_heads,
                                    int head_dim, float eps, cudaStream_t stream = 0);

void launch_ssm_gated_norm_out(const float* delta_in, const float* z, const float* norm_w,
                               float* out, int seq_len, int head_v_dim, int num_v_heads, float eps,
                               cudaStream_t stream = 0);

// ---- LFM2 shortconv ----
// Splits the fused shortconv in_proj output [T, 3H] (b|c|x chunks) into
// bx = b⊙x and gate = c in one pass.
void launch_lfm2_bcx_split(const float* bcx, float* bx, float* gate, int seq_len, int hidden,
                           cudaStream_t stream = 0);

// ---- Paged MIXED prefill (asymmetric K/V) ----
//
// -ctk/-ctv can give K and V different dtypes, so the row strides AND the
// per-head byte offsets differ per side. Each entry point names its pair; there
// is no monomorphic entry because there is no single row size to pass.
// `ring_pages` (>0) selects SWA ring page-table slot resolution, exactly as
// in FORGE_DECL_PAGED_PREFILL; 0 = legacy absolute indexing.
#define FORGE_DECLARE_PAGED_MIXED_PREFILL(name)                                                    \
    void name(const float* Q, void* const* k_pages, void* const* v_pages, const int32_t* page_ids, \
              float* O, int q_len, int kv_len, int num_heads, int num_kv_heads, int head_dim,      \
              int page_size, size_t k_row_bytes, size_t v_row_bytes, const float* mask,            \
              bool causal, const float* k_scales, const float* v_scales, cudaStream_t stream = 0,  \
              int ring_pages = 0);

FORGE_DECLARE_PAGED_MIXED_PREFILL(launch_paged_flash_attention_gqa_prefill_q8_0_q4_0)
FORGE_DECLARE_PAGED_MIXED_PREFILL(launch_paged_flash_attention_gqa_prefill_q4_0_q8_0)
FORGE_DECLARE_PAGED_MIXED_PREFILL(launch_paged_flash_attention_gqa_prefill_q8_0_f16)
FORGE_DECLARE_PAGED_MIXED_PREFILL(launch_paged_flash_attention_gqa_prefill_f16_q8_0)
FORGE_DECLARE_PAGED_MIXED_PREFILL(launch_paged_flash_attention_gqa_prefill_q4_0_f16)
FORGE_DECLARE_PAGED_MIXED_PREFILL(launch_paged_flash_attention_gqa_prefill_f16_q4_0)
#undef FORGE_DECLARE_PAGED_MIXED_PREFILL

// ---- Inkling2 device-resident forward kernels ----
void launch_l2_clip_rows(const float* x, const float* scale, float* y, int n_heads, int head_dim,
                         float threshold, cudaStream_t stream = 0);
void launch_shortconv(float* x, const float* weight, float* state, int n_chans, int lcache,
                      float inv_scale, const float* dyn_w, int head_dim, cudaStream_t stream = 0);
void launch_depth_mix(const float* states, const float* query, float* out, int n_states, int n_q,
                      int n_embd, cudaStream_t stream = 0);
void launch_attention_rel(const float* Q, const float* K, const float* V, const float* table,
                          const float* sink, float* out, int n_head, int n_kv, int hd, int n_cached,
                          int rel_extent, int pos, int swa_start, cudaStream_t stream = 0);

}  // namespace cuda
}  // namespace forge
