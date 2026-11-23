#pragma once

// Inkling2-specific fused CUDA kernels for the device-resident forward path.
#include <cstdint>

struct CUstream_st;
typedef CUstream_st* cudaStream_t;

namespace forge {
namespace cuda {

// Relative-position table: table[h,d] = tau*sum_l R[h,l]*relbias[d,l].
void launch_ink_rel_table(const float* R, const float* rb, float* table,
                          int H, int RL, int RE, float tau, cudaStream_t stream = 0);

// Router: sigmoid+bias -> top-k -> renorm -> scale (matches host semantics).
void launch_ink_router(const float* logits, const float* bias,
                       int* sel, float* w, int NE, int NU, float scale,
                       cudaStream_t stream = 0);

// Loop control: (1-tanh(F h))*cur + tanh(G h)*msg, h=rms([rms(cur);rms(msg)])@D.
void launch_loop_control(float* cur, const float* msg,
                         const float* down, const float* gain, const float* forget,
                         float* tmp_h, float* tmp_hd, float* tmp_g, float* tmp_f,
                         int n_embd, int rank, cudaStream_t stream = 0);

}  // namespace cuda
}  // namespace forge
