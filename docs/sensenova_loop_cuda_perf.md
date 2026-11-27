# SenseNova-Loop-9B CUDA Performance Investigation (Nov 2026)

## Model & baseline
- `/mnt/g/AI/SenseNova-Loop-9B/SenseNova-Loop-9B-Q4_K_M.gguf` (5.8 GB, Q4_K_M).
- arch=`sensenova_loop`: 56 execution layers, loop=[4,28)x2 shift=24,
  hidden=4096, 16 heads / 4 KV, 48 mHC layers (two-stream hyper-connections),
  GDN (linear attn) + periodic full attention, YaRN, 524K context.
- Uses imperative Tensor ops path (`SensenovaLoopEngine` extends `Qwen35Engine`),
  NOT a device-resident forward. A whole-layer graph builder was added later
  (see the Update section); CUDA capture is not possible because the mHC/GDN
  state lives on the engine in host closures.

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

## Update 2026-11-27: CUDA-graph investigation, offload re-check

### CUDA graph is not applicable to this arch (verified, no code change)
- `create_graph_builder()` has no `sensenova_loop` entry, so the execution
  plan sets `supports_graph = false`.
- More fundamentally, `SensenovaLoopEngine::forward_request()` overrides the
  base and drives its own layer loop (dual-stream mHC state `in_mhc_` /
  `stream_b_`, GDN recurrence, looped block). `TransformerEngine::forward_layers()`
  -- the only dispatcher into `GraphRuntime` -- is never reached, so
  `--cuda-graph` is a silent no-op for this arch (no "graph not supported"
  warning is even emitted because the base forward is bypassed).
- Measured: `-ngl 8` 218 -> 277 ms/tok with `--cuda-graph`;
  `-ngl 32` 192 -> 230 ms/tok. The flag is not merely inert, it is ~15-25%
  slower. **Do not use `--cuda-graph` on SenseNova-Loop.**

### Offload sweep re-run on the current build (greedy, 6 GB RTX 4050)
| -ngl | ms/tok (12 gen) |
|---|---|
| 8 | 218 |
| 16 | 263 |
| 24 | 219 |
| **32** | **192** |
| 40 | 779 (VRAM thrash) |
| 48 | 1264 (VRAM thrash) |

`-ngl 32` is now the decode sweet spot (~1.5x faster than the 296-309 ms/tok
recorded above for the old `-ngl 8` recommendation). Full offload (56 layers)
cannot fit: scratch 1940 MB + working set > 6 GB. CPU decode is ~424 ms/tok,
so `-ngl 32` is ~2.2x faster than CPU. CPU/CUDA greedy text verified identical.

### mHC route/merge CPU parallelization attempt (reverted)
- `--perf-cuda-events` profile at `-ngl 32`: `mhc/route_only` 96 calls/token,
  together with `mhc/attn_sublayer` / `mhc/ffn_sublayer` the dominant cost.
  `mhc_route_cpu` / `mhc_merge_cpu` use `parallel_for(seq)`, which is a single
  thread at decode (`seq==1`) even though d=4096 and 9 independent reductions
  are available.
- Rewrote both to split the 9 reductions into a 9-job `parallel_for` and chunk
  the elementwise output. Bit-exact: the existing `test_mhc` passed in both
  modes. BUT 5-round A/B at `-ngl 32` showed 199 -> 242 ms/tok (~20% slower):
  ~192 thread-pool dispatches/token cost more than the saved scalar MACs.
  Reverted; the `FORGE_NO_MHC_PARALLEL` toggle was removed with it.

### Whole-layer graph builder (implemented)
A `SensenovaLoopGraphBuilder` now exists (`src/inference/graph/sensenova_loop_graph_builder.cpp`):
one whole-layer closure node per layer calling `engine->graph_forward_layer()`
(the exact imperative per-layer forward, including dual-stream mHC), plus
typed output-norm/output-proj nodes. `SensenovaLoopEngine::forward_request()`
now delegates to `TransformerEngine::forward_request()` so the layer loop goes
through `forward_layers()` and the graph path is reachable, with an overridden
`forward_layer()` carrying the mHC logic.

**Mixed-device graphs are unsafe**: with part of the layers on CPU the graph
corrupted output after the first token ("Parisxyxy..."). Root cause matches
the base-class guard: graph dst tensors are pre-allocated with the GPU layout,
so CPU-layer kernels can write out of bounds. `graph_requires_full_offload()`
now returns true for this engine (like Gemma4): partial offload falls back to
imperative, full offload uses the graph. Verified:
- `-ngl 32` with `--cuda-graph` -> correct text (fallback), ~161-174 ms/tok
- `-ngl 56` with `--cuda-graph` -> correct text (graph path), but ~2039 ms/tok
  because the 5.5 GB model + 1940 MB scratch thrashes the 6 GB card.

So the builder is correct and usable on larger-VRAM GPUs, but on this 6 GB
card it cannot yield a speedup: full offload (the only mode where graph is
allowed) is far slower than the optimal partial offload.

### Typed mHC operator experiment (reverted, 2026-11-27)
Attempted to mirror Qwen35's fully typed chain so the graph could actually be
captured: added `MHC_ENTER/ROUTE/BRANCH/MERGE/LEAVE` OpTypes, CUDA dst kernels
(dst-injected, whitelisted), memory-planner shape rules, `skip_input_norm` /
`stop_after_attn_proj` hooks in `graph_decode_kit`, and a typed SenseNova builder
(reusing `emit_decode_layer` / `emit_ffn_qwen35_tail` for the sublayers).

Result: the chain is not numerically/dataflow-correct. Several rounds of bugs
were found and fixed (double ref-encoding of node indices, wrong FFN index
argument, wrong result-index decoding), but the typed graph still crashed with
`matmul_transB dimension mismatch: K=12288 K2=4096` on multi-token decode while
single-token decode happened to work — i.e. a buffer/dataflow aliasing problem
that is not safe to leave in. All changes reverted; tree is back to the
whole-layer closure builder + full-offload gate.

Conclusion: making this arch capture-eligible needs a careful device-resident
rewrite of the dual-stream mHC + GDN state (not just new OpTypes), with a
stable reference to validate numerically. Not attempted further here.

### Updated recommendation
- Decode: `./forge-cli -m "...Q4_K_M.gguf" -ngl 32 -c 128 -p "..." --temp 0`
  (~174-192 ms/tok). `--cuda-graph` is harmless here (falls back) but pointless.
- Long prefill: `-ngl 28` as before.
- GDN/mHC kernel fusion and device-resident rewrite remain the only structural
  levers, with no local golden to validate numeric equivalence. Not pursued.
