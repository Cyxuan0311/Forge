#pragma once

#include "tensor.h"

namespace forge {
namespace ops {

TensorPtr scaled_dot_product_attention(const TensorPtr& q, const TensorPtr& k, const TensorPtr& v,
                                       bool causal = true);

TensorPtr scaled_dot_product_attention_2d(const TensorPtr& q, const TensorPtr& k,
                                          const TensorPtr& v, int seq_len, int num_heads,
                                          int head_dim,
                                          const TensorPtr& mask = nullptr,
                                          bool causal = true);

TensorPtr scaled_dot_product_attention_2d(const TensorPtr& q, const TensorPtr& k,
                                          const TensorPtr& v, int q_len, int kv_len, int num_heads,
                                          int head_dim,
                                          const TensorPtr& mask = nullptr,
                                          bool causal = true);

// Attention with additive mask (mask values: 0 = attend, -inf = mask out)
TensorPtr scaled_dot_product_attention_2d_masked(const TensorPtr& q, const TensorPtr& k,
                                                 const TensorPtr& v, int seq_len, int num_heads,
                                                 int head_dim, const TensorPtr& mask);

// GQA attention: supports num_kv_heads < num_heads without explicit KV expansion.
// K/V tensors have layout [kv_len, num_kv_heads, head_dim].
// Q tensor has layout [q_len, num_heads * head_dim].
// For decode (q_len=1), uses direct head mapping instead of physical expand.
// sinks: optional per-head attention-sink logits [num_heads] FP32 on q's device
// (flint-style); when non-null the online softmax initializes to (m=sinks[h], l=1).
TensorPtr scaled_dot_product_attention_2d_gqa(const TensorPtr& q, const TensorPtr& k,
                                              const TensorPtr& v, int q_len, int kv_len,
                                              int num_heads, int num_kv_heads, int head_dim,
                                              const TensorPtr& mask = nullptr,
                                              bool causal = true,
                                              const float* sinks = nullptr);

}  // namespace ops
}  // namespace forge
