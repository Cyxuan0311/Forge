#pragma once

// Inkling2-specific fused CUDA kernels for the device-resident forward path.
#include <cstdint>

struct CUstream_st;
typedef CUstream_st* cudaStream_t;

namespace forge {
namespace cuda {

// Loop control: (1-tanh(F h))*cur + tanh(G h)*msg, h=rms([rms(cur);rms(msg)])@D.
void launch_loop_control(float* cur, const float* msg,
                         const float* down, const float* gain, const float* forget,
                         float* tmp_h, float* tmp_hd, float* tmp_g, float* tmp_f,
                         int n_embd, int rank, cudaStream_t stream = 0);

}  // namespace cuda
}  // namespace forge
