# Olala-v1.0-mini-7A1B CUDA Performance

## Model
- `/mnt/g/AI/Olala-v1.0-mini-7A1B-GGUF/Olala-v1.0-mini-7A1B-q5_k_m.gguf` (Q5_K_M, 5.6GB)
- Arch `olala`: 36 layers, hidden 1536, layer_types = 30 Mamba3 ('M') + 6 full-attn ('V'),
  latent MoE (256 experts, 6 active, latent 384), geodesic residual updates,
  attn logit softcapping (150).
- GPU: RTX 4050 6GB laptop.

## Bug fix (commit 3be55e2): MoE down dtype mismatch — was crashing at -ngl>5
The GGUF mixes Q6_K (early blocks) and Q5_K (later blocks) in
`ffn_down_exps.weight`. `olala_moe_cuda` hardcoded the Q6_K down-slots kernel
for all layers. Q5_K blocks are 176B vs Q6_K's 210B per 256 elements, so
reading Q5_K weights through the Q6_K kernel went out of bounds and corrupted
the CUDA context (illegal memory access). Symptom: crash at `-ngl>5` (first
allocation after the first Q5_K MoE layer failed); garbage output at `-ngl<=5`.
Fix: move `vec_dot_q5_K_q8_1` to the shared header, instantiate MoE slots for
Q5_K, and dispatch on `w_dn->dtype()`.

## CUDA decode speed vs offload depth (6-token decode, same binary)
| -ngl | decode ms/tok | prefill |
|---|---|---|
| 0 (CPU) | 234.6 | ~1050 ms |
| 4 | 233.9 | ~958 ms |
| 5 | 198.0 | ~1118 ms |
| 20 | 148.0 | 682 ms |
| 28 | 93.1 | 401 ms |
| 32 | 71.4 | 319 ms |
| 34 | 62.9 | 326 ms |
| **35 (best)** | **57.9** | **272 ms** |
| 36 (all) | 155.8 | 1031 ms |

`-ngl 36` is much slower than 35: with all weights on device VRAM is full
(headroom=0MB), which stalls allocation / dequant workspace. `-ngl 35` leaves
just enough headroom and is the sweet spot (4x faster than CPU).

Longer 20-token decode: 59.4 ms/tok (CUDA) vs 249.8 ms/tok (CPU) = **4.2x**.

## Correctness
- After the fix, CUDA output matches CPU at short prompts (up to kernel-level
  numeric drift); both produce gibberish on bare prompts because this model
  expects a chat template (Qwen2-style pre). Use a proper chat template for
  meaningful output.
- No CUDA errors through all 36 layers (checked with per-layer cudaGetLastError).
- All 88 tests pass.

## Usage
```
./forge-cli -m ".../Olala-v1.0-mini-7A1B-q5_k_m.gguf" -ngl 35 -c 128 ...
```

## Operator-level profiling & optimization (commit 83f6117)
With `FORGE_PROFILING=ON FORGE_PERF_CUDA_EVENTS=1` and added PERF_SCOPE
markers, decode (9 tokens, -ngl 35) breaks down as:
- `olala/mamba3` 233ms (~26ms/tok) — largest
- `olala/moe` 180ms (~20ms/tok), of which expert_down 69ms
- `cuda/gemv_q5_k` 85ms (q5_k projections distributed across layers)
- CPU `q6_k_gemm_8x8_repacked` 40ms — the lm_head (last layer on CPU)

Root cause of the mamba3 cost: `apply_cuda` re-dequantized and re-uploaded 9
small helper weights to the device EVERY token (~14ms/token of pure H2D +
dequant). Caching the FP32 device copies (keyed by source pointer) cut
`olala/mamba3` from 233→113ms. A/B (10-token, same binary,
`OLALA_NO_F32_CACHE` toggle): 53.8 → 41.5 ms/tok (**1.30x**), identical output.

Note: moving lm_head to GPU (`FORGE_OUTPUT_HEAD_GPU`) was tried and REJECTED —
it pushed VRAM over the limit and slowed mamba3 to ~116ms/tok.

## CPU optimization (commit 8e89848)
CPU operator profile (`-ngl 0`, FORGE_PERF_CUDA_EVENTS): `olala/moe` = 78% of
decode (~394ms/tok profiled). Root cause: `gemv_quant()` supported Q8_0 (up)
and Q6_K (down) only, but `ffn_down_exps` is Q5_K in half the layers. Those
hit the FP32 fallback — dequantizing a 384x768 expert slab on every token.
Use `ops::gemv_q5_k_transB_avx2` (Q8_K activation + AVX2 dot) for the down
projection; `OLALA_NO_Q5K_EXPERT=1` restores the fallback.

A/B (8-token decode, same binary): 256.0/205.6 -> 176.7/178.9 ms/tok
(1.3-1.45x), identical output. All 88 tests pass.

## CPU expert GEMV fusion (commit 5a39645)
Each layer's k=6 experts each ran up+down as separate GEMVs (12 thread-pool
regions per layer, 2k activation quantizations). `fused_expert_gemvs()`
quantizes the shared latent once, runs all k up GEMVs (Q8_0) in one
`parallel_for_chunks` region, then relu2 + per-expert Q8_K quantization, then
all k down GEMVs (Q5_K/Q6_K) in a second region — 2 regions instead of 12.
`OLALA_NO_FUSED_EXPERTS=1` restores the old path.

A/B (8-token, 3 interleaved rounds): unfused 184.1/193.0/204.3 -> fused
160.6/166.6/183.9 ms/tok (~1.15x). 20-token greedy output identical.
