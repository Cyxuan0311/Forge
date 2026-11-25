# SenseNova-Loop-9B CUDA Performance Investigation (Nov 2026)

## Model & baseline
- `/mnt/g/AI/SenseNova-Loop-9B/SenseNova-Loop-9B-Q4_K_M.gguf` (5.8 GB, Q4_K_M).
- arch=`sensenova_loop`: 56 execution layers, loop=[4,28)x2 shift=24,
  hidden=4096, 16 heads / 4 KV, 48 mHC layers (two-stream hyper-connections),
  GDN (linear attn) + periodic full attention, YaRN, 524K context.
- Uses imperative Tensor ops path (`SensenovaLoopEngine` extends `Qwen35Engine`),
  NOT a device-resident forward. CUDA Graph explicitly infeasible for this arch.

## `-ngl` sweep (6 GB RTX 4050)
| -ngl | prefill | decode | note |
|---|---|---|---|
| 0 (CPU) | 38.6s | 2063 ms/tok | baseline |
| 8 | 25s (cold) / 0.6-0.7s (warm) | **296-309 ms/tok** | best decode |
| 16 | 6.6s | 916 ms | |
| 28 | 2.0s | 757 ms | best prefill |
| 40 | 2.6s | 1239 ms | VRAM thrash |
| 48 | 3.0s | 1857 ms | headroom=0 |
| 56 | 4.3s | 2838 ms | headroom=0 |

**`-ngl 8` is the decode sweet spot** (3.4 tok/s, ~7x faster than CPU).
Higher offload makes decode SLOWER: VRAM pressure (working set 4660MB >
free), `headroom` down to 0, and boundary transfers grow.

## nsys profile (`-ngl 8`, warm decode)
- cudaMemcpy: **41.6%** — sync D2H at CPU/GPU layer boundary + CPU KV cache writes
- cudaLaunchKernel: 20.1%
- cudaMemcpyAsync: 14.1% — extract_cols (mHC strided column copy)
- cudaFree + cudaMalloc: **21%** — allocation churn (many small Tensors per sublayer)
- scratch working set 1940MB, FP16 dequant cache disabled (does not fit VRAM)

## Experiments & results (all either reverted or no gain)
1. **Fused mHC FFN** (`ffn_up_fused` instead of 4 matmuls): 309 -> 296 ms/tok
   (~4%) BUT greedy text diverged ("你的 AI" vs "SenseNova") — Q8_1 fused
   kernel is not numerically equivalent here, no golden to validate. REVERTED.
2. **Larger cuda_mem_pool caps** (256MB->1GB, 64MB->256MB block): no gain
   (309 -> 301 ms/tok, noise). The alloc churn is not simple cap thrashing.
   REVERTED.
3. **Higher -ngl**: strictly worse for decode (see table). Do not retry.
4. **Persistent scratch for GDN recurrence** (cache 7 per-token buffers +
   4 FP32 weight mirrors in Qwen35LinearAttention, keyed by weight pointer):
   302.6 -> 301.0 ms/tok — within noise. CUDA's memory pool already recycles
   the freed Tensors, so avoiding the allocations buys nothing. REVERTED.
5. **loop alias layers to GPU** (tried before this investigation): negative —
   GDN single-token CUDA recurrence has many small kernels, slower than CPU
   scalar loop. See sensenova_loop_integration_plan.md. Do not retry.
6. **GDN kernel fusion** ( Nov 2026): built two fused CUDA kernels with
   bit-exact CPU-parity tests:
   - silu_split + L2norm(q,k) -> 1 kernel: SLOWER (342 vs 313 ms/tok) —
     more blocks with per-block reduction than the 3 separate tuned kernels.
   - gated_delta_net + gated_norm -> 1 kernel: bit-exact output/state, but
     ~0-1% gain (noise) at n=6 and n=16 — the saved launch is offset by the
     fused kernel's in-block RMS reduction.
   Both REVERTED. Conclusion: the existing GDN kernels are already well-tuned;
   kernel launch count is NOT the bottleneck (nsys 20% launch time is real
   work). Do not retry naive fusion.

## Why further gains are hard
- Model 5.8GB on a 6GB card: only ~2.2GB VRAM free at -ngl 8, so more
  offload triggers pressure. This is a fundamental hardware limit.
- The 48 mHC layers each allocate ~10-12 Tensors per sublayer (packed/branch/
  merged/a/b/x). A persistent-scratch rewrite (like inkling2's static buffers
  + raw launch kernels) is the only structural lever, but it is a large
  rewrite and must preserve the dual-stream mHC semantics exactly.
- No golden llama.cpp fork for this arch is available locally to validate
  numeric equivalence of aggressive optimizations.

## Recommendation
- Use `-ngl 8` for decode, `-ngl 28` for long prefills.
- Current ~296-303 ms/tok is the safe validated state (CPU/CUDA coherent text).
- The allocation-churn theory (21% malloc/free) is DISPROVEN as a fixable
  bottleneck: both bigger pool caps and persistent scratch gave no gain — the
  pool already recycles. The 41.6% cudaMemcpy and 20% launch are real
  boundary/kernel work.
- The ONLY remaining structural lever is fusing GDN's 7-kernel recurrence +
  mHC route/merge into fewer kernels (true device-resident rewrite), which is
  high effort with no local golden for numeric validation. Not pursued.
