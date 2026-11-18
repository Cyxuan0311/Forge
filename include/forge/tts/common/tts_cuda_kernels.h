#pragma once

// ============================================================================
// Small device kernels for the Qwen3-TTS codec GPU path.
//
// Everything GEMM-shaped goes through ops::matmul_transB (cuBLAS / Forge GEMV).
// What is left are the per-element and per-row steps the codec needs between
// those GEMMs: RMSNorm/LayerNorm, NeoX RoPE, snake activation, GELU, the
// depthwise upsampler conv and the two attention shapes (single-token decode
// for the code predictor, banded sliding-window for the waveform transformer).
//
// All pointers are DEVICE pointers and every launch uses the default stream,
// matching how the Forge ops are invoked on this path.
// ============================================================================

#include <cstddef>
#include <cstdint>

namespace forge {
namespace tts {
namespace cuda {

// out = W * x with W [N, K] row-major stored as BF16 (the code predictor's
// weights). Each warp owns one row and reads 16 B per lane, so the
// bandwidth-bound predictor streams wide, coalesced requests with FP32
// accumulation while paying half the FP32 weight traffic.
void launch_gemv_transB_bf16(const float* x, const uint16_t* W, float* out, int K, int N);

// x [n_tok, n_head * d_head], pairs (i, i + d_head/2), absolute position base.
void launch_rope_neox(float* x, int n_tok, int n_head, int d_head, int pos, float theta);

// In-place weighted RMSNorm of `rows` contiguous rows of `cols` elements.
// `w` may be nullptr (unweighted).
void launch_rmsnorm_rows_inplace(float* x, const float* w, int rows, int cols, float eps);

// In-place LayerNorm over `cols` with bias (ConvNeXt block norm).
void launch_layernorm_rows_inplace(float* x, const float* w, const float* b, int rows, int cols,
                                   float eps);

// SnakeBeta with pre-folded parameters: x + sin(a*x)^2 / beta, per channel.
void launch_snake_inplace(float* x, const float* a, const float* b, int total, int channels);

void launch_gelu_inplace(float* x, int n);

// g[i] = silu(g[i]) * u[i]
void launch_silu_mul_inplace(float* g, const float* u, int n);

void launch_add_inplace(float* dst, const float* src, int n);

// dst[i] += src[i] * (ls ? ls[i % cols] : 1)
void launch_add_scaled_inplace(float* dst, const float* src, const float* ls, int rows, int cols);

void launch_add_bias_rows(float* x, const float* b, int rows, int cols);

// out[t][c] = sum_{k<K} xfull[(t + k)*C + c] * w[c*K + k] + b[c]
void launch_dwconv_causal(const float* xfull, const float* w, const float* b, float* out, int T_out,
                          int C, int K);

// Single-token decode attention: q [n_head*d_head], kc/vc [kv_len, n_head_kv*d_head].
void launch_attn_decode(const float* q, const float* kc, const float* vc, float* out, int kv_len,
                        int n_head, int n_head_kv, int d_head, float scale);

// Banded sliding-window attention over [prefix || N] keys (waveform transformer).
// q [N, n_head*d_head]; kwin/vwin [nkeys, n_head_kv*d_head]; attn [N, n_head*d_head].
void launch_attn_window(const float* q, const float* kwin, const float* vwin, float* attn, int N,
                        int nkeys, int prefix, int n_head, int n_head_kv, int d_head, int window,
                        int tfm_pos, float scale);

void launch_clamp(const float* src, float* dst, int n, float lo, float hi);

// ---- SNAC decoder (Orpheus) ----
// All tensors are [T, C] time-major. Depthwise Conv1d, symmetric zero padding,
// arbitrary dilation (SNAC residual units use 1/3/9).
void launch_dwconv_same(const float* x, const float* w, const float* b, float* out, int T, int C,
                        int K, int dilation);
// Dense Conv1d with symmetric zero padding; for the small output projections.
void launch_conv1d_small(const float* x, const float* w, const float* b, float* out, int T, int IC,
                         int OC, int K);
// One tap of a strided transposed conv: out[t*stride + offset, c] += yk[t, c].
void launch_convt_scatter_off(float* out, const float* yk, int T, int OC, int T_out, int stride,
                              int offset);
// z[t*stride + r, c] += y[t, c] (quantizer level fusion).
void launch_repeat_interleave_add(float* z, const float* y, int T, int C, int stride);
void launch_tanh_inplace(float* x, int n);

// convT overlap-add: y_full[t*stride + k] += yk[t]
void launch_convt_scatter_add(float* y_full, const float* yk, int T, int OC, int k, int stride);

// First `emit` rows of the convT output: fold the carried tail in, keep the rest.
// out[r] = y[r] + tail[r] (r < trim); out[r] = y[r] otherwise.
void launch_convt_tail(const float* y, const float* tail, float* out, int trim, int emit, int OC);

void device_copy(void* dst, const void* src, size_t bytes);
// Host -> device staging copy (pageable source; stream-ordered).
void host_to_device_copy(void* dst, const void* src, size_t bytes);
// Device -> host copy into page-locked memory (stream-ordered, async).
void device_to_host_copy(void* dst, const void* src, size_t bytes);
void device_zero(void* dst, size_t bytes);

}  // namespace cuda
}  // namespace tts
}  // namespace forge
