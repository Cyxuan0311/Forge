#pragma once

// Inkling2-specific fused CUDA kernels for the device-resident forward path.
#include <cstdint>

struct CUstream_st;
typedef CUstream_st* cudaStream_t;

namespace forge {
namespace cuda {

// L2 clip per head: y = min(1, threshold/norm(x*scale)) * x*scale.
// scale layout [n_heads, head_dim], x/y layout [n_heads, head_dim].
void launch_l2_clip_rows(const float* x, const float* scale, float* y,
                         int n_heads, int head_dim, float threshold,
                         cudaStream_t stream = 0);

// Causal depthwise shortconv with residual+scale and optional dynamic taps.
// x in/out [n_chans] (one token). state [(lcache-1)*n_chans].
// weight [n_chans, lcache]. dyn_w optional [n_heads, lcache], head_dim for grouping.
void launch_shortconv(float* x, const float* weight, float* state,
                      int n_chans, int lcache, float inv_scale,
                      const float* dyn_w, int head_dim,
                      cudaStream_t stream = 0);

// Depth residual mix: for each query, softmax over [blocks..., cur] of
// dot(query, rms(state_i))/sqrt(n_embd), then weighted sum of states.
// states layout [n_states, n_embd], query [n_q, n_embd], out [n_q, n_embd].
void launch_depth_mix(const float* states, const float* query, float* out,
                      int n_states, int n_q, int n_embd,
                      cudaStream_t stream = 0);

// Attention with per-head relative-position bias table + sinks + SWA window.
// Q [n_head,hd], K/V cache [n_cached, n_kv, hd], table [n_head, rel_extent],
// sink [n_head]. out [n_head, hd].
void launch_attention_rel(const float* Q, const float* K, const float* V,
                          const float* table, const float* sink, float* out,
                          int n_head, int n_kv, int hd, int n_cached,
                          int rel_extent, int pos, int swa_start,
                          cudaStream_t stream = 0);

// Loop control: (1-tanh(F h))*cur + tanh(G h)*msg, h=rms([rms(cur);rms(msg)])@D.
void launch_loop_control(float* cur, const float* msg,
                         const float* down, const float* gain, const float* forget,
                         float* tmp_h, float* tmp_hd, float* tmp_g, float* tmp_f,
                         int n_embd, int rank, cudaStream_t stream = 0);

}  // namespace cuda
}  // namespace forge
