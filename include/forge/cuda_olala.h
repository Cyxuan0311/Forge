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

// TPA low-rank expansion: K/V[d,hn,t] = (1/R) * sum_r B[r,d,t]*A[hn,r,t].
// A: [L, Hn*R], B: [L, R*Dh], out: [L, Hn*Dh].
void launch_olala_tpa_expand(const float* A, const float* B, float* out,
                             int L, int Hn, int R, int Dh, cudaStream_t stream = 0);

// Token shift: out = prev*a + cur*(1-a), per (token, kv_head, dim).
// prev for t=0 comes from cached state, else cur[t-1] (handled by caller via
// a shifted pointer). a: [L, Hn].
void launch_olala_token_shift(const float* cur, const float* prev, const float* a,
                              float* out, int L, int Hn, int Dh, cudaStream_t stream = 0);

// Scalable softmax Q pre-scale: Q[t,h,d] *= scaler[h] * log(min(t+1,wsize)).
void launch_olala_q_scale(const float* Q, const float* scaler, float* out,
                          int L, int H, int Dh, float wsize, cudaStream_t stream = 0);

// Diff-TPA combine + silu gate:
//   y[t, hs, d] = (sig[t,hs,d] - noise[t,hn,d]*lam[t,hn]) * silu(gate[t,hs,d]+gate_b)
// attn: [L,H,Dh] with head layout hn*(snr+1)+k (k<snr signal, k==snr noise).
// lam: [L,Hn]; gate: [L,Hs*Dh]; out: [L,Hs*Dh].
void launch_olala_diff_gate(const float* attn, const float* lam, const float* gate, float* out,
                            int L, int Hn, int snr, int Dh, float gate_b,
                            cudaStream_t stream = 0);

// Mamba3-MIMO per-token prep: given proj_static [L,H,per_head=(2Dv+3)] and
// proj_dyn [L, 2*R*Dqk+A], compute qf/kf [L,H,R,Dqk], vf/wf [L,H,R,Dv],
// alpha/beta/gamma [L,H], and update angle state [H,A].
// Weight tensors (b_norm/c_norm [Dqk], b_bias/c_bias [H,R,Dqk],
// mimo_x/z/o [H,R,Dv], dt_bias/d [H]) are FP32 device tensors.
void launch_olala_m3_prep(const float* ps, const float* pd,
                          const float* b_norm, const float* c_norm,
                          const float* b_bias, const float* c_bias,
                          const float* mimo_x, const float* mimo_z, const float* mimo_o,
                          const float* dt_bias, const float* d_skip,
                          float* angle_state,  // [H,A] in/out
                          float* qf, float* kf, float* vf, float* wf,
                          float* alpha, float* beta, float* gamma,
                          int L, int H, int R, int Dqk, int Dv, int A,
                          float eps, cudaStream_t stream = 0);

// Mamba3-MIMO state sweep: for each head h and each state row p (Dv),
// recurrence over tokens: S[h,p,:] updated, output y[L,Dv,H] accumulated.
// S[K|V] state [H,Dv,Dqk | H,R,Dqk | H,R,Dv] persists across calls.
void launch_olala_m3_sweep(const float* qf, const float* kf, const float* vf, const float* wf,
                           const float* alpha, const float* beta, const float* gamma,
                           const float* d_skip,
                           float* S, float* Kst, float* Vst,
                           float* y,  // [L, Dv, H]
                           int L, int H, int R, int Dqk, int Dv,
                           cudaStream_t stream = 0);
void launch_olala_softcap_attention_seq(const float* Q, const float* K, const float* V, float* O,
                                    int q_len, int kv_len, int num_heads, int num_kv_heads,
                                    int head_dim, float softcap, cudaStream_t stream = 0);

}  // namespace cuda
}  // namespace forge

#endif  // USE_CUDA
