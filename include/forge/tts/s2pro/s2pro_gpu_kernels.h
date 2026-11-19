#pragma once

#include <cstdint>
#include <cstddef>

struct CUstream_st;
typedef CUstream_st* cudaStream_t;

namespace forge {
namespace tts {
namespace s2pro {
namespace gpu {

// ggml GGML_ROPE_TYPE_NORMAL: adjacent-pair rotation (q[2i],q[2i+1]) with
// theta_i = pos * base^(-2i/head_dim). Input layout [seq, nheads, head_dim].
void rope_normal(const float* q, float* q_out, int seq, int nheads, int head_dim,
                 int pos0, float base, cudaStream_t stream = 0);

// semantic_mask: out[i] = is_semantic ? 1 : 0, where is_semantic is
// (id >= sem_begin && id <= sem_end). ids are on device (I32).
void semantic_mask(const int32_t* ids, float* out, int n, int sem_begin, int sem_end,
                   cudaStream_t stream = 0);

// token_scale: out[i] = is_semantic ? (1/sqrt(cb_dim)) : 1
void token_scale(const int32_t* ids, float* out, int n, int sem_begin, int sem_end,
                 float scale, cudaStream_t stream = 0);

// scale a [seq, dim] row tensor by a per-row [seq] scale (broadcast over dim).
void scale_rows(const float* x, const float* s, float* out, int seq, int dim,
                cudaStream_t stream = 0);

// elementwise multiply a [seq, dim] tensor by a per-row [seq] mask,
// accumulating into out: out += x * mask (used to zero non-semantic codebook sum).
void mul_add_rows(const float* x, const float* mask, float* out, int seq, int dim,
                  cudaStream_t stream = 0);

// build codebook-major indices: given cb_vals[cb][t] (host) and semantic mask,
// produce gathered codebook embedding indices on device. Simpler: caller builds
// on host and uploads; kept as a device helper for completeness.
void copy_int32(const int32_t* src, int32_t* dst, int n, cudaStream_t stream = 0);

// Reduce [n, ncb, dim] -> [n, dim] by summing over ncb.
void reduce_cb(const float* cb, float* out, int n, int ncb, int dim, cudaStream_t stream = 0);

// int32 add constant: dst[i] = src[i] + c
void add_const_i32(const int32_t* src, int32_t* dst, int n, int c, cudaStream_t stream = 0);

// im2col for causal conv1d: x [seq, C] -> cols [out_len, C*K], where
// cols[t, i*K+kk] = x[t*stride + kk*dilation - pad, i] (0 if out of range).
void conv_im2col(const float* x, float* cols, int seq, int C, int K,
                 int out_len, int stride, int dilation, int pad, cudaStream_t stream = 0);

// conv_transpose scatter: contrib [seq, Cout] -> out[pos*Cout], pos=t*stride+kk
// Accumulates (atomicAdd) into out which is pre-zeroed.
void convT_scatter(const float* contrib, float* out, int seq, int Cout,
                   int stride, int kk, int out_len, cudaStream_t stream = 0);

// assign/scale elementwise: out = x * gamma[c] over [seq, C]
void mul_channels(const float* x, const float* gamma, float* out, int seq, int C,
                  cudaStream_t stream = 0);

}  // namespace gpu
}  // namespace s2pro
}  // namespace tts
}  // namespace forge
