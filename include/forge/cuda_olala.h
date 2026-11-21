#pragma once

#ifdef USE_CUDA

#include <cuda_runtime.h>

namespace forge {
namespace cuda {

// Geodesic residual (Olala): per token row r,
//   g_perp = g - (x.g/||x||^2) x
//   theta  = clamp(((clamp(||g_perp||/||x||,pi/4)*scale + bias)/(il+1)),pi/4)
//   out    = x*cos(theta) + (g_perp/||g_perp||)*||x||*sin(theta)
// x, g, out are [rows, dim] FP32 device tensors.
void launch_olala_geodesic(const float* x, const float* g, float scale, float bias, int il,
                           float* out, int rows, int dim, cudaStream_t stream = 0);

// L2-normalize each row of [rows, dim] FP32 device tensor (eps added to norm).
void launch_olala_l2_norm(const float* x, float* out, int rows, int dim, float eps,
                          cudaStream_t stream = 0);

// ReLU^2 elementwise: out[i] = max(x[i],0)^2.
void launch_olala_relu2(const float* x, float* out, int n, cudaStream_t stream = 0);

// Olala Diff-TPA-V2 attention core: causal GQA attention with attention scale
// 1/head_dim and tanh softcap. Q/K/V are FP32 device tensors laid out as
//   Q: [q_len, num_heads, head_dim]
//   K/V: [kv_len, num_kv_heads, head_dim]
// Q is assumed already scaled by scaler[h]*log(pos+1) (caller does this).
// O: [q_len, num_heads, head_dim]. kv_head = h / (num_heads/num_kv_heads).
void launch_olala_softcap_attention(const float* Q, const float* K, const float* V, float* O,
                                    int q_len, int kv_len, int num_heads, int num_kv_heads,
                                    int head_dim, float softcap, cudaStream_t stream = 0);
void launch_olala_softcap_attention_seq(const float* Q, const float* K, const float* V, float* O,
                                    int q_len, int kv_len, int num_heads, int num_kv_heads,
                                    int head_dim, float softcap, cudaStream_t stream = 0);

}  // namespace cuda
}  // namespace forge

#endif  // USE_CUDA
