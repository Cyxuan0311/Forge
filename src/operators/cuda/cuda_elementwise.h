#pragma once

struct CUstream_st;
typedef CUstream_st* cudaStream_t;

namespace forge {
namespace cuda {

// NOTE: default arguments (stream = 0) for these functions live only in
// include/forge/cuda_kernels.h. Do not repeat them here -- a default argument
// may only be specified once per declaration across a translation unit.
void launch_add_bias(const float* data, const float* bias, float* out, int n, cudaStream_t stream);

// Row-broadcast bias: out[r, c] = data[r, c] + bias[c], one launch.
void launch_add_bias_row(const float* data, const float* bias, float* out, int rows, int cols,
                         cudaStream_t stream);

void launch_multiply(const float* a, const float* b, float* out, int n, cudaStream_t stream);

// In-place elementwise helpers shared by inference and TTS codec kernels.
// `launch_add_scaled_rows` treats `scale` as a row-broadcast [cols] vector;
// a null scale means all weights are 1.
void launch_add_inplace(float* dst, const float* src, int n, cudaStream_t stream);
void launch_add_scaled_rows(float* dst, const float* src, const float* scale, int rows, int cols,
                            cudaStream_t stream);
void launch_add_scaled_rows_scalar(float* dst, const float* src, const float* scale, int rows,
                                   int cols, cudaStream_t stream);
void launch_add_bias_rows_inplace(float* data, const float* bias, int rows, int cols,
                                  cudaStream_t stream);
void launch_clamp(const float* src, float* dst, int n, float lo, float hi, cudaStream_t stream);
void launch_tanh_inplace(float* x, int n, cudaStream_t stream);

void launch_silu_multiply(const float* gate, const float* up, float* out, int n,
                          cudaStream_t stream);

void launch_gelu_multiply(const float* gate, const float* up, float* out, int n,
                          cudaStream_t stream);

// Gemma3/4 per-layer embedding gate: out[s][d] = gelu(gate[s][d]) *
// ple[(row + s) * n_per * n_layer + layer_idx * n_per + d].
void launch_gelu_mul_per_layer(const float* gate, const float* ple, float* out, int seq_len,
                               int n_per, int n_layer, int layer_idx, int row_offset,
                               const int* row_offset_dev, cudaStream_t stream);

void launch_split_q_gate(const float* q_full, float* q, float* gate, int seq_len, int num_heads,
                         int head_dim, cudaStream_t stream);

// Split a fused [rows, 3*dim] QKV projection into three contiguous [rows, dim]
// buffers. Keeps the ViT attention split on the device instead of round-tripping
// the fused matrix through the host.
void launch_split_fused_qkv(const float* qkv, float* q, float* k, float* v, int rows, int dim,
                            cudaStream_t stream);

void launch_sigmoid_multiply(const float* gate, float* data, int n, cudaStream_t stream);

// LFM3 per-head gated attention (out-of-place): out[s,h*head_dim+d] =
// x[s,h*head_dim+d] * sigmoid(gate[s,h]). gate is [M, n_head]; x is
// [M, n_head*head_dim].
void launch_sigmoid_mul_head(const float* gate, const float* x, float* out, int seq_len,
                             int num_heads, int head_dim, cudaStream_t stream = 0);

}  // namespace cuda
}  // namespace forge
