# LFM3-1.7B CPU performance investigation

## Model
- `/mnt/g/AI/LFM3-1.7B-GGUF/LFM3-1.7B-Q5_K_M.gguf` (1.2 GB)
- Arch `lfm3`: 24 layers, hidden 2048, FFN 7680, 16 Q heads, hybrid
  shortconv/SWA-attention (alternating), native context 262144.
- Q5_K_M weights: attn_q/k/v/gate/output = Q5_K, ffn_gate/up = Q5_K,
  ffn_down = mixed Q5_K/Q6_K, token_embedding = Q6_K.

## Baseline
- `-ngl 0 -t auto(4)`: prefill ~131ms/5tok, decode **39.6 ms/tok (25.3 tok/s)**

## Operator profile (CPU, 10 decode tokens)
- `matmul_transB/q5_k_gemm` 268.94ms total (~30ms/tok = **62%** of decode),
  1224 calls (136/token), avg 0.220ms — **dominant bottleneck**
- `layer/ffn` 269ms (ffn_up 153ms, ffn_down 116ms)
- `forward/output_proj` 6.4ms/tok (lm_head, Q6_K)
- Everything else (attention, rope, norms) < 3ms/tok combined

Root cause: `matmul_transB` M==1 Q5_K routes to `gemm_q5_K_avx2`, a
per-row AVX2 dot kernel. Q4_K and Q6_K have repacked 8x8 Q8_K GEMV paths
(~66 GB/s), but **Q5_K has no 8x8 repack** — it runs ~30 GB/s.

## Optimization attempts (all reverted — no net gain)
| attempt | result |
|---|---|
| threads 2/4/6/8 | 4 optimal (39.6ms); 8 slower (50ms) |
| RM=4 -> RM=8 in gemm_q5_K | no change (39.7ms) |
| Q6_K model instead | **slower** (67.9ms — bigger weights) |
| Q8_0 model | slower (42.0ms) |
| enable fused Q5_K QKV in LFM3 | no change (noise) |
- Note: FFN `matmul_transB_fused_ffn_up_q5_k` is already enabled; no
  additional fusion win available there.

## Conclusion
Q5_K_M is already the fastest available quantization for this model. The
only remaining lever with meaningful payoff is implementing a repacked 8x8
Q5_K GEMV (struct/qh interleave + AVX2 kernel + repack cache + dispatch),
estimated ~1.3-1.5x but a substantial, risky change (complex 5-bit
dequant with separate high-bit array). No code change made.
