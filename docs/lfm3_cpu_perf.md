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

## Attempted: Q5_K repacked 8x8 GEMV (reverted — did not achieve correctness)
Implemented block_q5_Kx8 (qs_lo + qs_hi interleave), gemv_q5_K_8x8_q8_K_avx2,
repack cache (get_repacked_q5_K) and matmul dispatch. Key subtleties found:
- Q5_K ql[128] low nibbles + qh[32] high bits; dequant mapping is
  `qh[l] bit (2*sb)` for group A (ql[l]&0xF), `bit (2*sb+1)` for group B
  (ql[l]>>4), per 64-value sub-block sb (qh indexed by l, not sb*32+l).
- scale/min 6-bit packing is identical to Q4_K (reuse its rearrangement).
- repack cache fingerprint BS must be 176 (Q5_K), not 210 (Q6_K).
- Verified: qh=0 case matches Q4_K kernel exactly (25492 both). High-bit
  injection into nibble via `and(m4b)` + cmpeq(1)<<4 left large errors
  (~30k vs correct). Root cause not fully isolated — likely the 8-row
  interleave of qh high bits vs ql bytes does not line up with the 8x8
  kernel's blend/shuffle lane permutation. Given time/risk, reverted all.
Bottom line: Q5_K repack 8x8 is non-trivial to get bit-exact; not worth
pursuing further without a verified reference port.

## Attempt 2: llama.cpp reference port (reverted — correctness achieved, perf regressed)
With local llama.cpp source available, ported its exact Q5_K repack
(`block_q5_Kx8` with qs[1024] + qh[256], both 8-row interleaved in 8-byte
chunks) and `ggml_gemv_q5_K_8x8_q8_K_generic` kernel. Key facts confirmed:
- llama.cpp high-bit mapping: `qh[qh_idx] bit (qs_idx/32*2 + nibble)`, where
  `qh_idx = qs_idx % 32` — NOT a flat interleave or bit-plane.
- scalar generic kernel is bit-exact (max diff 0.016) but ~920ms/tok (8x
  slower than the existing per-row AVX2 gemm_q5_K at ~40ms/tok). Adding
  OpenMP parallel_for over 8-row groups cut it to ~345ms/tok — still far too slow.
- Attempts to port the Q4_K 8x8 AVX2 maddubs structure with high-bit merge
  repeatedly produced ~15k-37k numeric errors: the 8-row blend/shuffle lane
  permutation of the Q4_K kernel does not line up with Q5_K's qh indexing,
  and `_mm256_srli_epi16(x,4)` cross-byte contamination breaks nibble
  extraction. Controlled single-value tests showed high-bit contribution
  off by 4x, indicating the repack interleave and kernel lane mapping need
  to be redesigned together (not a small patch).
Conclusion: a correct AND fast Q5_K 8x8 needs a from-scratch AVX2 kernel
matching the Q5_K qh interleave (llama.cpp has only a scalar generic version
for x86). Reverted all code; not worth pursuing further.
