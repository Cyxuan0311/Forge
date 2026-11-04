#pragma once

#include <cstdint>

struct CUstream_st;
typedef CUstream_st* cudaStream_t;

namespace forge {
namespace cuda {

void launch_ffn_up_fused_q4_0(const float* x, const void* q_w1, const void* q_w3, float* out, int K,
                              int intermediate_dim, cudaStream_t stream = 0);

void launch_ffn_up_fused_q4_0_batch(const float* x, const void* q_w1, const void* q_w3, float* out,
                                    int M, int K, int intermediate_dim, cudaStream_t stream = 0);

void launch_ffn_up_fused_q4_0_batch_gemv(const float* x, const void* q_w1, const void* q_w3,
                                         float* out, int M, int K, int N, cudaStream_t stream = 0);

void launch_ffn_up_fused_q4_k(const float* x, const void* q_w1, const void* q_w3, float* out, int K,
                              int intermediate_dim, cudaStream_t stream = 0);

void launch_ffn_up_fused_q4_k_q8_1(const float* x, const void* q_w1, const void* q_w3,
                                     float* out, int K, int intermediate_dim, cudaStream_t stream = 0);

void launch_ffn_up_fused_q8_0(const float* x, const void* q_w1, const void* q_w3, float* out,
                              int K, int intermediate_dim, cudaStream_t stream = 0);

void launch_ffn_up_fused_iq4_xs_q8_1(const float* x, const void* q_w1, const void* q_w3,
                                      float* out, int K, int intermediate_dim, cudaStream_t stream = 0);

void launch_ffn_up_fused_q4_k_batch(const float* x, const void* q_w1, const void* q_w3, float* out,
                                    int M, int K, int intermediate_dim, cudaStream_t stream = 0);

void launch_ffn_down_fused_q4_0(const float* ffn_mid, const void* q_w2, const float* residual,
                                float* out, int K, int hidden_dim, cudaStream_t stream = 0);

void launch_ffn_down_fused_q4_k(const float* ffn_mid, const void* q_w2, const float* residual,
                                float* out, int K, int hidden_dim, cudaStream_t stream = 0);

void launch_ffn_down_fused_q4_k_q8_1(const float* ffn_mid, const void* q_w2,
                                       const float* residual, float* out,
                                       int K, int hidden_dim, cudaStream_t stream = 0);

void launch_ffn_down_fused_q8_0(const float* ffn_mid, const void* q_w2,
                                 const float* residual, float* out,
                                 int K, int hidden_dim, cudaStream_t stream = 0);

void launch_ffn_down_fused_q5_k(const float* ffn_mid, const void* q_w2, const float* residual,
                                float* out, int K, int hidden_dim, cudaStream_t stream = 0);

void launch_ffn_down_fused_q3_k(const float* ffn_mid, const void* q_w2, const float* residual,
                                float* out, int K, int hidden_dim, cudaStream_t stream = 0);

void launch_ffn_down_fused_q6_k(const float* ffn_mid, const void* q_w2, const float* residual,
                                float* out, int K, int hidden_dim, cudaStream_t stream = 0);

// Sandwich-norm variant: writes down_output into out[], records a per-block
// sum-of-squares into a scratch buffer (one float per block), and a follow-up
// kernel does the global rms_norm + residual add. Two kernels, no cooperative
// grid sync (which CUDA-graph capture cannot record). The per-block sum buffer
// is taken from the thread-local scratch pool (primed before capture).
void launch_ffn_down_fused_q6_k_postnorm(const float* ffn_mid, const void* q_w2,
                                         const float* residual, const float* gamma, float eps,
                                         float* out, int K, int hidden_dim,
                                         cudaStream_t stream = 0);

void launch_output_proj_q4_0(const float* x, const void* q_weight, float* out, int K, int N,
                             cudaStream_t stream = 0);

void launch_qkv_fused_q4_0(const float* x, const void* q_wq, int N_q, const void* q_wk, int N_k,
                           const void* q_wv, int N_v, float* out_q, float* out_k, float* out_v,
                           int K, cudaStream_t stream = 0);

void launch_qkv_fused_q4_k(const float* x, const void* q_wq, int N_q,
                             const void* q_wk, int N_k, const void* q_wv, int N_v,
                             float* out_q, float* out_k, float* out_v, int K,
                             cudaStream_t stream = 0);

}  // namespace cuda
}  // namespace forge
