# SenseNova-Loop-9B CPU Performance Investigation (Nov 2026)

## CPU baseline (`-ngl 0`, default auto threads = 8)
- prefill ~7.8-9.7s (1 token), decode ~476-800 ms/tok. Very slow.
- `FORGE_PERF_DECODE=1` profile (3 decode tokens, 1903ms total):

| operator | total | avg | share |
|---|---|---|---|
| `decode/forward` | 1903ms | 634ms | (total) |
| `matmul_transB/fp32_gemv_avx2` | 515ms (504 calls) | 1.02ms | 27% |
| `layer/ffn` | 503ms (24) | 20.9ms | 26% |
| `matmul_transB/ffn_down_residual_q6_k` | 455ms (15) | **30.3ms** | 24% |
| `matmul_transB/q4_k_gemm_8x8_repacked` | 372ms (624) | 0.6ms | 20% |
| `matmul_transB/q6_k_gemm` | 123ms (81) | 1.5ms | 6% |
| rms_norm / silu / qk_dot | <20ms total | | <2% |

## BIGGEST FINDING: thread count (2.4x speedup!)
The SSM/GDN projection weights are **FP32** in this GGUF (`attn_qkv`,
`attn_gate`, `ssm_alpha/beta/dt/a/norm/conv1d` all dtype=0), so decode runs
hundreds of small **memory-bandwidth-bound FP32 GEMVs**. More threads only add
wake/barrier + L3 contention. Auto-detection picks 8 (physical cores) using a
Q4_0 FFN-up proxy kernel that does NOT match this model's real bottleneck.

`-ngl 0` decode (12 tokens, same prompt):
| threads | decode | per-token |
|---|---|---|
| **2** | **13003 ms** | 1083 ms |
| 8 (auto) | 31785 ms | 2649 ms |

**Use `-t 2` — 2.4x faster than auto.** Shorter prompts show the same ratio
(T=2 1907ms vs T=8 2487ms for 4 tokens; T=1 single-thread is much worse at
7339ms for 8 tokens, so 2 is the sweet spot, not 1).

## Why code-level fixes did NOT help (do not retry)
- The thread-probe candidates are `{physical/2, physical}` = {4, 8}; adding
  `physical/4`=2 did not change the probe's choice (its Q4_0 FFN-up proxy still
  ranks 8 fastest). Changing the global probe would affect ALL architectures —
  not worth the risk for one model. **`-t 2` is the safe, targeted solution.**
- FFN/Q6_K/FP32 GEMVs are already hand-tuned AVX2 and bandwidth-bound; no
  allocation or kernel-launch waste remains to remove (see CUDA perf doc).
- `USE_OPENBLAS=OFF`; no system pkg-config OpenBLAS installed. cblas_sgemm
  would not help M=1 GEMV anyway.

## Update (commit 25226ed): auto thread detection fixed — no manual -t needed
The thread auto-detection had a logic bug (`|| best_threads < c`) that always
picked the physical-core count (8) regardless of measurements. Fixed to select
on measured time with a robust median, and added an FP32 GEMV proxy. Auto now
picks **4 threads** for all tested models:
- SenseNova-9B: auto(4) 7648ms vs -t 8 24294ms (3.2x faster)
- Llama3.1-8B Q5_K: auto(4) 642ms vs -t 8 713ms
- Qwen2.5-7B Q4_0: auto(4) 4333ms vs -t 8 4155ms (noise)

`-t 2` is marginally faster for SenseNova alone, but 4 is the general-purpose
optimum and requires no per-model flag.

## Update 2 (commit 52a49c0): fused FP32 GDN projections (1.58x)
Profile showed 504 `fp32_gemv_avx2` calls (515ms, 27%): the GDN qkv/gate/
alpha/beta projections are FP32 in GGUF, so CPU decode did 4 separate GEMV
bursts per GDN layer. Added `matmul_transB_fused_qkv_z_ab_fp32`: one thread
region, 4-row AVX2 FMA unroll, shared activation loads. Bit-exact parity test.

A/B (6-token decode, same binary, `INK_NO_FUSED_FP32_GDN` toggle):
- 4 separate GEMVs: 1982 ms/tok
- fused AVX2: 1253 ms/tok (1.58x faster), text identical.

## Output head investigation (NOT a bottleneck — do not optimize)
Requested: apply the fused-GEMV method to the output head. Investigation:
- `lm_head` = Q6_K (dtype 13), shape [248320, 4096] — NOT FP32. It already
  uses the repacked 8x8 AVX2 GEMV (`gemv_q6_K_8x8_q8_K_avx2`), the fastest path.
- Micro-benchmark: 4096 rows in 0.207ms = 66.5 GB/s (near memory bandwidth);
  full 248320 rows ~13ms theoretical.
- Direct chrono measurement (no profiler): steady-state output head = **16.5ms**
  per token (~1% of decode). The first token is 7811ms (mmap cold page faults).
- The earlier profiler figure of 1546ms was an artifact: FORGE_PROFILING=ON
  inflated the whole decode from ~1253ms/tok to ~3462ms/tok.
Conclusion: output head is already optimal; no change made.

## Update 3 (commit 02cad37): keep GDN weights quantized (2.7x) — biggest win
Cross-layer batching of the 42 GDN visits is impossible (each layer's input is
the previous layer's output). The real cost was elsewhere: `split_fused_cols`
dequantized the fused GGUF tensors `attn_qkv_gate` [12288,4096] (Q4_K/Q6_K) and
`beta_alpha` [64,4096] into **FP32 views** — ~202MB per layer instead of ~41MB,
so 42 layers read 8.5GB of FP32 weights per token through the FP32 GEMV.

Each output row is an independent sequence of K-blocks, and K=4096 is
block-aligned (16 blocks), so the fused tensors can be split by raw byte ranges
with the dtype preserved. The existing fused K-quant GEMV then runs
automatically. `INK_NO_QUANT_GDN_SPLIT=1` restores the old FP32 path.

A/B (24-token decode, same binary):
- FP32 split: 835.7 ms/tok
- **quantized split: 305.0 ms/tok (2.74x faster)**
Text identical for 21/24 tokens; the tail differs slightly due to q8_K
activation quantization (standard for quantized inference). CUDA `-ngl 8`
also validated (353 ms/tok). Unit test proves Q4_K/Q6_K row slicing is
dequantization bit-exact. All 88 tests pass.

## Update 4 (rejected): GDN repack 8x8 — no worthwhile gain
Tried to apply the output-head repacked-8x8 trick to GDN projections.
Robust interleaved micro-benchmark (25 trials, median, valid fp16 scales,
SenseNova shapes qkv=[8192,4096], z=[4096,4096], alpha/beta=[32,4096]):

| variant | Q4_K | Q6_K |
|---|---|---|
| current fused per-row | 0.780 ms | 1.020 ms |
| 2x separate 8x8 (qkv, z) | 0.888 ms (0.88x) | 1.205 ms (0.85x) |
| 1x 8x8 on concatenated repacked | 0.715 ms (1.09x) | 1.247 ms (0.82x) |

Only the single-call concatenated Q4_K variant is faster (~9%), and it needs
an extra ~840MB repacked concat cache plus model-load plumbing — ~1% overall
decode gain. Q6_K gets slower. **Rejected**; per-row fused kernel stays.
Earlier apparent 2x gains were artifacts of invalid (subnormal) fp16 scales
in the benchmark and of high run-to-run variance.

## Conclusion
- **CPU usage: `-ngl 0` with auto threads (now 4)** — no manual tuning needed.
- After commit 02cad37, CPU decode is ~305 ms/tok (3.3 tok/s) — comparable to
  CUDA (~353 ms/tok on this 6GB GPU). Prefill is still faster on CUDA (~1.1s
  vs ~2.5s for an 18-token prompt).
- Cumulative CPU speedups: thread-probe fix 3.2x, FP32 GDN fusion 1.58x,
  quantized GDN weights 2.74x.
