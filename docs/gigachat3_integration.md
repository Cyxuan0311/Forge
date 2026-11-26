# GigaChat3-10B-A1.8B integration (commit ea25ad9)

## Model
- `/mnt/g/AI/GigaChat3-10B-A1.8B/GigaChat3-10B-A1.8B-q6_k.gguf` (8.2 GB)
- GGUF `general.architecture = deepseek2` (llama.cpp naming), 26 layers,
  hidden 1536, 32 Q heads / absorbed MLA (kv_lora_rank 512, key_length_mla 192,
  value_length_mla 192, rope_dim 64), YaRN (factor 64), sigmoid MoE
  (64 experts, top-4, 1 shared, 1 leading dense layer).

## Approach
No new engine class: reuse `Xing4_0Engine` (already implements absorbed MLA +
sigmoid MoE) with two config-driven switches:
- `hc_count == 0` -> skip mHC expand/pre/post/mean, plain residual
- full-Q (`wq_a` absent, `wq` present) -> single `matmul_transB` instead of
  the xing4 `wq_a -> rms_norm -> wq_b` low-rank path

New pieces:
- `parse_deepseek2_config` (wraps xing4 parser; `tie_embeddings` when
  `output.weight` missing)
- `init_deepseek2_layer_weights` (no mHC slots; full-Q; MoE slots for
  layers >= leading_dense_block_count)
- GGUF tensor mapping: `attn_q -> wq`, `attn_kv_a_mqa -> kv_a_proj`,
  `attn_kv_a_norm -> kv_a_norm`, `attn_k_b/attn_v_b`, `exp_probs_b.bias ->
  ffn_exp_probs_b`, MoE 8-tensor set
- registration: engine/parser/winit/capability for `deepseek2`

## Usage & measured perf (6-token prompt, greedy, 6GB RTX 4050)
```
# CPU
./forge-cli -m "...q6_k.gguf" -ngl 0 -c 128 ...        # ~151 ms/tok

# CUDA (best partial offload for 6GB VRAM)
./forge-cli -m "...q6_k.gguf" -ngl 16 -c 128 ...       # ~139 ms/tok
```
Offload sweep: -ngl 8 = 209ms, 16 = 139ms (best), 20 = 260ms, 26 = 370ms
(model 8.2GB > 6GB VRAM, so full offload is slower).

CPU and CUDA produce **identical** 16-token greedy output:
"it runs away. The quick brown fox jumps over the lazy dog and then it".
All 89 tests pass.
