#pragma once

// ============================================================================
// Small self-contained NN / DSP operators shared across TTS families
// (IndexTTS 2.5 sub-networks such as CAM++, w2v-bert conformer, s2mel and
// BigVGAN, as well as the ZONOS3 backbone). These mirror PyTorch semantics in
// inference (eval) mode, over row-major FP32 buffers.
//
// Only the operators the model actually uses are implemented, to avoid a
// dependency on a external DNN library. Shapes use PyTorch nn convention:
//   conv1d weight: [out_ch, in_ch/groups, k]
//   conv2d weight: [out_ch, in_ch/groups, kh, kw]
//   batchnorm: inference with running_mean/running_var/weight/bias
// ============================================================================

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

#include "forge/tensor.h"

namespace forge {

class GgufModel;

namespace tts {

// Elementwise x = max(x, 0), in place.
void relu_inplace(float* x, size_t n);

// x = x * scale + bias, in place (bias may be null).
void scale_bias_inplace(float* x, size_t n, float scale, const float* bias);

// Out-of-place 2D transpose: input [rows, cols] -> output [cols, rows].
// Cache-tiled so the [C,T] <-> [T,C] conversions in the TTS subnetworks do not
// pay a strided write on every element. in and out must not alias.
void transpose_2d(const float* in, float* out, int rows, int cols);

// Batch normalization (inference): y = (x - mean) / sqrt(var + eps) * gamma + beta.
// Channels are the second dimension: x shape [C, T] row-major (channels-first).
void batch_norm_1d(float* x, int C, int T, const float* mean, const float* var,
                   const float* gamma, const float* beta, float eps = 1e-5f);

// Batch normalization over 4D NCHW tensor: x shape [N,C,H,W].
void batch_norm_2d(float* x, int N, int C, int H, int W, const float* mean,
                   const float* var, const float* gamma, const float* beta,
                   float eps = 1e-5f);

// 1D convolution (channels-first). Input [C_in, T_in], weight [C_out, C_in/groups, K],
// bias [C_out] (may be null). Output length = (T_in + 2*pad - dilation*(K-1) - 1)/stride + 1.
// Output is written into `out` with shape [C_out, T_out].
void conv1d(const float* x, int C_in, int T_in, const float* w, const float* b,
            int C_out, int K, int stride, int pad, int dilation, int groups,
            float* out, int& T_out);

// 1D transposed convolution ("conv1d transpose" / ConvTranspose1d).
// Input [C_in, T_in], weight [C_in, C_out/groups, K], bias [C_out].
// Output length = (T_in-1)*stride - 2*pad + dilation*(K-1) + output_pad + 1.
void conv1d_transpose(const float* x, int C_in, int T_in, const float* w, const float* b,
                      int C_out, int K, int stride, int pad, int output_pad,
                      int dilation, int groups, float* out, int& T_out);

// 2D convolution (channels-first NCHW), no groups.
// Input [C_in,H,W], weight [C_out,C_in,kh,kw], bias [C_out] (may be null).
// Padding and stride apply equally to both spatial dims. Output dims returned.
void conv2d(const float* x, int C_in, int H, int W, const float* w,
            const float* b, int C_out, int kh, int kw, int stride_h, int stride_w,
            int pad_h, int pad_w, float* out, int& H_out, int& W_out);

// 2D transposed convolution (ConvTranspose2d), stride/pad symmetric, no groups.
// Input [C_in,H,W], weight [C_in,C_out,kh,kw], bias [C_out].
void conv2d_transpose(const float* x, int C_in, int H, int W, const float* w,
                      const float* b, int C_out, int kh, int kw, int stride, int pad,
                      int output_pad, float* out, int& H_out, int& W_out);

// Convenience: conv2d with stride=1, pad=0.
void conv2d_valid(const float* x, int C_in, int H, int W, const float* w,
                  const float* b, int C_out, int kh, int kw, float* out,
                  int& H_out, int& W_out);

// Global average pooling over time: x [C,T] -> out [C].
void global_avg_pool1d(const float* x, int C, int T, float* out);

// Global average pooling over spatial: x [C,H,W] -> out [C].
void global_avg_pool2d(const float* x, int C, int H, int W, float* out);

// Softmax over the last `dim` elements of a row-major buffer of shape [rows, dim].
void softmax_rows(const float* x, float* out, int rows, int dim);

// Layer normalization over the last dimension: x/out [rows, dim], eps.
void layer_norm_rows(const float* x, float* out, int rows, int dim,
                     const float* gamma, const float* beta, float eps = 1e-5f);

// GELU (exact, erf-based), in place.
void gelu_inplace(float* x, size_t n);

// SiLU / swish: x * sigmoid(x), in place.
void silu_inplace(float* x, size_t n);

// Reference-math variants used by numerically validated CPU models. They keep
// the exact scalar summation/formula of the original per-model helpers instead
// of the vectorized ops:: path, so A/B output stays bit-identical.
void layer_norm_rows_ref(const float* x, float* out, int rows, int dim,
                         const float* gamma, const float* beta, float eps);
void gelu_erf_inplace(float* x, size_t n);
void silu_mul_inplace(float* gate, const float* up, size_t n);

// Mish: x * tanh(softplus(x)), in place.
void mish_inplace(float* x, size_t n);

// GLU gate: input [2*C, T] -> out [C,T], out[c,t] = a * sigmoid(b).
void glu_1d(const float* x, int C, int T, float* out);

// Dequantize a GGUF tensor to a FP32 vector in PyTorch layout [out,in].
// Handles FP32/FP16/BF16/Q8_0 (the dtypes present in the IndexTTS GGUF).
std::vector<float> load_weight_f32(const forge::TensorPtr& t);

// Loads every GGUF tensor whose name starts with `prefix` into `out`, keyed by
// the suffix after the prefix. Returns false on the first unreadable tensor or
// if nothing matched.
bool load_prefix_weights(forge::GgufModel& gguf, const std::string& prefix,
                         std::unordered_map<std::string, std::vector<float>>& out,
                         std::string* err);

// y[r,o] = sum_i x[r,i]*w[o,i] + b[o]; W is [out,in] (PyTorch Linear layout).
void linear_rows(const float* x, int rows, int in, const float* w, const float* b,
                 int out, float* y);

// Same contract as linear_rows(), with an 8-way unrolled dot product. Kept as a
// separate entry point so callers that already relied on that summation order
// share one implementation instead of maintaining a local copy.
void linear_rows_unrolled(const float* x, int rows, int in, const float* w, const float* b,
                          int out, float* y);

}  // namespace tts
}  // namespace forge
