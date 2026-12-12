#pragma once

#include <cstdint>

struct CUstream_st;
typedef CUstream_st* cudaStream_t;

namespace forge {
namespace cuda {

void launch_rope_fp32(const float* q, const float* k, float* q_out, float* k_out, int num_heads,
                      int head_dim, int seq_len, int64_t pos, float theta, cudaStream_t stream = 0);

void launch_rope_gqa(const float* q, const float* k, float* q_out, float* k_out, int num_q_heads,
                     int num_kv_heads, int head_dim, int seq_len, int64_t pos, float theta,
                     cudaStream_t stream = 0);

// llama.cpp GGML_ROPE_TYPE_NORMAL: rotate consecutive pairs (x[2j], x[2j+1]).
void launch_rope_gqa_interleaved(const float* q, const float* k, float* q_out, float* k_out,
                                 int num_q_heads, int num_kv_heads, int head_dim, int seq_len,
                                 int64_t pos, float theta, cudaStream_t stream = 0,
                                 const int64_t* dev_pos = nullptr);

// YaRN GQA rope (mellum 全注意力层): theta_i = pos * inv_freq_i * pair_scale[i],
// cos/sin 再乘 mscale。pair_scale 是 [head_dim/2] 的每对频率 scale 表
// (ggml rope_yarn 的 s_i, 由 host 侧 build_yarn_table 导出), mscale 是
// attn_factor*(1+0.1*ln(1/freq_scale))。
void launch_rope_gqa_yarn(const float* q, const float* k, float* q_out, float* k_out,
                          int num_q_heads, int num_kv_heads, int head_dim, int seq_len, int64_t pos,
                          float theta, const float* pair_scale, float mscale,
                          cudaStream_t stream = 0);

void launch_rope_gemma4_gqa(const float* q, const float* k, float* q_out, float* k_out,
                            int num_q_heads, int num_kv_heads, int head_dim, int seq_len,
                            int64_t pos, float theta, const float* freq_factors,
                            cudaStream_t stream = 0);

void launch_rope_gemma4_q_only(const float* q, float* q_out, int num_heads, int head_dim,
                               int seq_len, int64_t pos, float theta, const float* freq_factors,
                               cudaStream_t stream = 0);

// Single-tensor Gemma4-style RoPE with an EXPLICIT scale: sqrt(head_dim) for the
// Q side, 1.0 for K. Graph path (ROPE_GEMMA4 dst kernel) ropes Q and K in two
// separate nodes, so it needs one-sided launches that the paired gqa launcher
// cannot express. dev_pos (device int64 = dev_dyn[0]) drives the position for
// CUDA-graph capture replay; when null the baked `pos` is used.
void launch_rope_gemma4_single(const float* x, float* x_out, int num_heads, int head_dim,
                               int seq_len, int64_t pos, float theta, const float* freq_factors,
                               float scale, cudaStream_t stream = 0,
                               const int64_t* dev_pos = nullptr);

void launch_expand_kv(const float* kv, float* out, int seq_len, int num_heads, int num_kv_heads,
                      int head_dim, cudaStream_t stream = 0);

// MRoPE (Qwen3-VL): rotate-half over the first n_rot dims, split into three
// sections (temporal / height / width) that each use a distinct positional
// coordinate. For the text-degenerate case all three positions equal `pos`
// (t = h = w), which reduces to the plain partial-rotary math and matches the
// imperative engine's single-position MRoPE. `pos3` (device [3] int64) lets a
// future multimodal caller feed true t/h/w; when null, all sections use `pos`.
// `dev_pos` (device int64 = dev_dyn[0]) drives the position for CUDA-graph
// capture replay; when null the baked `pos` is used.
void launch_rope_mrope(const float* x, float* x_out, int num_heads, int head_dim, int n_rot,
                       int seq_len, int64_t pos, float theta, cudaStream_t stream = 0,
                       const int64_t* dev_pos = nullptr, const int64_t* pos3 = nullptr);

// Vision MRoPE (Qwen3-VL ViT, ggml ROPE_TYPE_VISION): rotate-half pairs
// (d, d + head_dim/2) for d in [0, head_dim/2). The frequency resets every
// head_dim/4 pairs, and each of the first two sections reads its own absolute
// coordinate from `positions` ([seq_len, 4] int32, section 0 = row/height,
// section 1 = column/width). No sequence-position accumulation: the ViT
// positions are already per-token. In-place (x == x_out) is supported.
void launch_rope_mrope_vision(const float* x, float* x_out, int num_heads, int head_dim,
                              int seq_len, const int32_t* positions, float theta,
                              cudaStream_t stream = 0);

}  // namespace cuda
}  // namespace forge
