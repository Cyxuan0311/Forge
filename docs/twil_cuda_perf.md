# TwIL-8B-Q4_K_M CUDA performance

## Model
- `/mnt/g/AI/TwIL-8B-Q4_K_M-verbose/TwIL-8B-Q4_K_M-verbose.gguf` (5.0 GB)
- GGUF `general.architecture = granite` (IBM Granite 8B, llama-shaped dense).
  40 layers, hidden 4096, 32 Q heads / 8 KV heads, head_dim 128,
  FFN 12800, vocab 100352, native context 131072, Q4_K weights.
- Forge maps `granite` to the generic GQA engine; no model-specific bug found.

## Baseline (-ngl sweep, 8-token decode, no graph)
| -ngl | decode ms/tok |
|---|---|
| 20 | 148.0 |
| 30 | 98.4 |
| 35 | 87.3 |
| 39 | 69.9 |
| **40 (all)** | **57.5** |

Full offload is best (unlike SenseNova/Inkling, no VRAM-pressure cliff).

## Operator profile (CUDA events, 10 tokens, -ngl 40)
- `layer/ffn` 242ms total (~27ms/tok = 51%) — `ffn_up` 14.5ms, `ffn_down` 12.1ms
- `layer/qkv_proj` 8.7ms/tok; `layer/rope` 4.4ms/tok; `layer/attn_proj` 4.0ms/tok
- `layer/kv_cache_update` 2.4ms/tok; `forward/output_proj` (lm_head) 2.4ms/tok
- Fused Q4_K FFN up+gate and fused down+residual are already active in
  `FfnExecutor`; fused Q4_K QKV is active in `AttentionExecutor`.

Conclusion: majority of time is bandwidth-bound Q4_K GEMV over ~3.5 GB of
FFN weights per token. At ~130 GB/s effective this is near the RTX 4050's
practical bandwidth ceiling. No kernel-level low-hanging fruit remains.

## Config optimizations that DO help
| config | decode ms/tok | gain |
|---|---|---|
| -ngl 40 baseline | 56.6–57.7 | — |
| **+ --cuda-graph** | **51.6–54.2** | **~1.08x** |
| + --cuda-graph --kv-cache-dtype q8_0 | 54.1 | marginal |

`--cuda-graph` cuts the per-layer launch overhead of the many small kernels
(rope, kv update, norms). q8_0 KV gives a small further gain with identical
greedy output on the test prompt.

**Recommended**: `-ngl 40 --cuda-graph` → ~19 tok/s (vs 17.4 without graph).

## Not tried / rejected
- Lower-bit GGUF (Q3_K / IQ3_XS): would cut weight traffic 25–45% and is the
  only lever with a large remaining payoff, but no such file is present.
- Kernel fusions (QKV+RoPE): profile shows rope cost is mostly launch overhead,
  already addressed by CUDA Graph; not worth the complexity.
