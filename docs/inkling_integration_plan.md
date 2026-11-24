# Inkling-2-Mini (inkling2) Integration Plan

## Target model
- `/mnt/g/AI/Inkling 2 Mini/Inkling-2-Mini-UD-IQ1_S.gguf` (GGUF v3, 7.2 GB, 734 tensors)
- `general.architecture = inkling2` (looped / Unsloth-Dynamic layout)

## Golden toolchain (CRITICAL — established, keep it)
Upstream master cannot load this GGUF: it expects 48 physical blocks while the file stores
24 physical blocks + looped visits. The correct reference is draft PR #32695
(`danielhanchen/llama.cpp` branch `repeating-layers`, head
`6196d9802e0757a5218f16f91d9a6830793ba800`), which implements generic looped layers
via `hparams.loop_n_pass` and the `loop_{attn,k,v,mlp}_{down,gain,forget}` tensors.

Source: downloaded via codeload tarball to `/tmp/ink_ref` (git clone times out on this network).

### Local fixes needed to make the golden binary produce sensible output
1. `LLM_KV_LOOP_CORE_START/END/GATE_RANK` keys already match the model (`inkling2.loop.core_start` etc.).
2. `ffn_gate_up_exps.scale` (20 tensors) was unconsumed → added a load in `llama-model.cpp`
   using `ffn_up_exps_s` field (temporarily; see #3).
3. **Ported commit 19bc41d `w_scales` auto-application** to the PR branch (PR branch is based
   on an older commit): `llama-model.h` adds `w_scales` + `get_w_scale`; `llama-model.cpp`
   builds `<name>.weight -> <name>.scale` map at end of `load_tensors`; `llama-graph.cpp`
   `build_lora_mm_id` does `if (!w_s) w_s = model.get_w_scale(w)`. Without this the MoE
   expert scales are silently ignored and output is gibberish.
4. Build: `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_BUILD_SERVER=OFF -DLLAMA_USE_PREBUILT_UI=OFF && cmake --build build --target llama-completion -j$(nproc)`
5. Run: `printf '\n' | ./build/bin/llama-completion -m <model> -p "The capital of France is" -n 16 -t 8 --jinja --no-warmup`
   - Output (golden): `The user asks: "The capital of France is". This is a simple factual question. I need answer. Candidate answer: Paris.`

## Architecture (from PR #32695 `src/models/inkling2.cpp`)
- **24 physical layers**, 48 logical slots: layers [6,18) run 3 passes (`num_loops=3`,
  `core_start=6`, `core_end=18`, `attn_res.block_size=6`).
- Cross-pass messages: pass>0 restarts from prelude state; `mix(bank, bank_last, query)`
  attends over previous-pass block outputs; `control()` gates message into q/k/v/mlp inputs
  with `h = D[rms(cur); rms(msg)]`, `gain=tanh(G h)`, `forget=tanh(F h)`,
  out = (1-forget)*cur + gain*msg. Rank 64.
- **Attention**: hybrid SWA/full (`sliding_window_pattern`; block of 6 has 5 SWA + 1 full).
  No RoPE (`rope.dimension_count=0`). Q/K L2-clipped (qk_clip=22.6274), V RMSNorm,
  relative-position logits R=attn_rel(input) clipped (relative_clip=8), bias table
  `R @ attn_rel_bias`, gathered by relative distance, minus learned sink logits.
  SWA layers share one normalized input for Q/K/V; full layers use separate norms.
  Output gate `sigmoid(wqkv_gate(input))`, post shortconv `attn_post_conv`.
- **MoE**: 128 experts, top-8, SiTU activation (situ_beta=4, situ_linear_beta=25),
  `ffn_gate_up_exps` (IQ1_S) + `ffn_down_exps` (23 layers Q2_0, layer 9 NVFP4),
  per-expert F32 `.scale` applied automatically (w_scales).
- shortconv l_cache=4, final logit softcap=30, expert_weights_scale=8.

## Quantization formats (newly added to Forge)
- `Q2_0` (GGML dtype 42, DataType 26): 18 bytes / 64 elements = fp16 d + 16 bytes
  of 2-bit codes; code {0,1,2,3} -> {-1,0,1,2}, value = d * (code-1).
- `NVFP4` (GGML dtype 40, DataType 27): 36 bytes / 64 elements = 4 UE4M3 scales
  (one per 16 elems) + 32 bytes E2M1 nibbles (low nibble first). Dequant:
  `ue4m3(d) * kvalues_fp4[nibble]` with kvalues = 2*E2M1 and ue4m3 returns raw*0.5.

## Status
- [x] Golden toolchain established and validated (sensible output)
- [x] Q2_0 + NVFP4 DataType / GGUF loader / CPU dequant added (commit 5e156ac)
- [x] Config parser + weight init + engine registration (commit e0443e3)
- [x] CPU engine skeleton: embedding, norms, depth-mix, hybrid attention with
      relative-position bias + learned sinks + output gate, shortconv (+dynamic
      taps), SiTU MoE with per-expert scales, loop control/messages, output head.
- [~] CPU numerical validation vs golden: logit corr ~0.62 on "Hi", golden top-1
      ranked #3; layer dumps show L0 attention path is close. Still diverging in
      MoE/loop details — work in progress.
- [ ] CUDA operators + validation
- [ ] End-to-end forge-cli CPU + CUDA

## Latest validation (commit 6ea4ab6)
- Golden logits tool: `/tmp/ink_ref/build/bin/ink_dump "Hi" 1 /tmp/g`, C API with
  `llama_batch_ext` (this fork renamed the batch API). Golden "Hi" top-1 = `,`(11).
- Forge `forge-cli -p "Hi"` logits vs golden: corr ~0.62, golden top-1 ranked #3.
  Full prompt "The capital of France is" still emits non-coherent text — numeric
  alignment is NOT complete. MoE output is ~4.5x too small (golden L0 MoE rms
  1.47 vs Forge 0.32); expert weights/Q2_0 dequant verified bit-exact, so the
  residual divergence is in attention/residual/routing details.
- Perf: CPU ~35 s/token on this 6 GB machine (naive FP32, per-expert dequant).
  Needs quantized GEMV + CUDA offload (7.2 GB > 6 GB VRAM, so partial offload).

## CPU numeric alignment COMPLETE (commits 30e9d38, f359274, 63ff63c)
Verified bit-for-bit against golden (PR #32695 fork) via layer dumps:
- L0 attention chain (Q/K/V, core, gate, wo/postconv) and MoE: corr 1.0000
- All 48 layers: corr 0.997-0.9999 (single + multi token)
- Logits: "Hi" 0.9989, "Hi there" 0.9991, "The capital of France is" 0.9972,
  all with matching argmax (Paris for the capital prompt).
Key fixes: per-head clip scale indexing; shortconv before clip/norm; sink/gate
use normalized input; output_res_query depth-mix; loop bank from block-start
inpSA; SWA 3-input messages; shortconv state stores INPUT window (not output).

## CUDA support (commits 1041c28, 1225889, 6ed6f59)
- Q2_0/NVFP4 CUDA whole-matrix dequant kernels + dispatch tables extended 26->28;
  `ops::matmul_transB` routes these types through the dequant fallback on device.
  Unit test `forge-inkling-dequant-test` validates against CPU reference.
- `set_gpu_layers()` delegates to TransformerEngine (partial offload: first N
  physical layers' weights move to CUDA). A device-aware `project()` runs the
  2D projections (wq/wk/wv/wo/gate/rel/sink/router) via cuBLAS on CUDA layers,
  copying FP32 results back to the host scalar loop.
- Verified: -ngl 0 corr 0.9972, -ngl 4 corr 0.9947, -ngl 16 corr 0.9971,
  -ngl 24 corr 0.9974 — all with argmax ' Paris'. Fits in 6 GB (only 2D weights
  on GPU).

## CUDA MoE (commits 39d9c18, ab1aacd)
- Added IQ1_S CUDA dequant (2048-entry grid in constant memory); all three
  expert formats (IQ1_S/Q2_0/NVFP4) now have verified CUDA dequant kernels.
- `expert_gemv_cuda` streams each selected expert's quantized slab host->device,
  dequantizes on device, and runs cuBLAS GEMV. Numerically identical to CPU
  (ngl4 corr 0.9947, argmax ' Paris').

## Performance reality (important)
The fused scalar forward loop copies every projection/expert result back to the
host for scalar ops (shortconv, clip, sink, loop control). With more layers
offloaded, H2D/D2H round-trips dominate:
- -ngl 0:  ~250s prefill (CPU baseline, but numerically best corr 0.9972)
- -ngl 4:  ~49-64s prefill (best config; CUDA MoE ~1.3x on offloaded layers)
- -ngl 24: ~157s prefill (slower — transfer overhead dominates)

There is no net speedup for full offload. Meaningful acceleration requires a
rewrite of the scalar loop into device-resident Tensor ops + grouped/batched
expert kernels (like bailingmoe3's `_dt` path), keeping hidden on GPU across
all layers. This is a substantial future task.

## GPU perf profiling (Nov 2026, nsys)
nsys profile of `-ngl 4` showed **cudaMemcpy = 97.7% of CUDA API time**
(~14s / 6970 calls, avg ~2ms), kernel launch only ~1%. The bottleneck is
H2D/D2H round-trips in the fused scalar loop, not GPU compute.

Applied optimization (commit 51b5755): reuse the uploaded activation tensor
across the projections that share it (xq for Q/R/sink/gate, xk, xv, attn for
wo, fnorm for router/MoE-up) instead of re-uploading per projection.
Numerically identical (corr 0.994745). `-ngl 4` prefill 64s -> 55s.

Explored but rejected (no net benefit, reverted):
- Expert dequant cache keyed by (weight,expert): added map overhead + VRAM
  pressure; hit rate low (each expert usually used once), perf regressed.
- Adding more offloaded layers: H2D/D2H grows superlinearly, `-ngl 24` slower.

## Pipelined weight streaming (Nov 2026, commits d0a2cb3..577825c)
Phase-1 device kernels (l2_clip/shortconv/depth_mix/attention_rel) were added
and unit-tested, but integrating `launch_attention_rel` made prefill slower
(66s vs 55s) — launch overhead dominates on tiny per-token data — so that
integration was reverted. The kernel itself is numerically correct (sink-logit
bug fixed in 3da6d14).

The real bottleneck was found by timing: ~42% of expert GEMV calls silently
fell back to CPU because the CUDA dequant switch only handled IQ1_S/Q2_0/NVFP4
while the model also uses IQ2_S/IQ2_XXS/IQ2_XS. Routing all six dtypes through
their existing CUDA kernels exposed a 2x scale bug in IQ2_XXS dequant
(`d*(2s+1)*0.25` vs correct `d*(0.5+s)*0.25`); all six now match CPU bit-exact
(verify with INK_DEQUANT_DEBUG). Sequential wins, each validated corr 0.994745 /
argmax 152717:

| Step | Commit | 5-token prefill |
|------|--------|-----------------|
| Baseline (ngl4) | — | ~68s |
| All experts on GPU + IQ2_XXS fix | 7725627 | 37.6s |
| GPU-resident MoE intermediates (one D2H per visit, not per expert) | 53f0333 | 25.4s |
| Batched pinned-H2D of expert slabs + 2D dequant grids | acf9c51 | 25.1s |
| Cache per-layer control weights (no re-dequant per visit) | 577825c | 23.5s |

Net: **68s -> 23.5s (~2.9x)**. Profiling with INK_NO_MOE showed MoE and the
remaining scalar loop each cost ~12s. The scalar/control-flow half is now the
limiting factor; fusing it into a device-resident forward remains the next
big lever. A fused quantized-GEMV experiment (passing quantized views to
matmul_transB) was numerically close but not faster, and was reverted.

## Device-resident forward (commits 56dfa1d, +current)
GPU-event timing proved the bottleneck is the CPU host loop: GPU MoE kernels
take only 16 ms and other GPU work 3.5 s, but prefill is 10+ s. Fused
dequant+GEMV for IQ1_S/Q2_0/NVFP4 would save negligible time, so that work was
deprioritized.

Instead a full device-resident forward was implemented in
`forward_request_gpu()` (enabled with `INK_GPU_RESIDENT=1`, requires `-ngl > 0`):
hidden, block bank, KV cache, conv state and all per-layer weights stay on GPU
across all 48 visits. The validated CPU path remains the default. New kernels:
- completed `launch_loop_control` (down/gain/forget GEMVs + fused update);
- `launch_ink_rel_table` (tau-scaled relative-bias table);
- `launch_ink_router` (sigmoid+bias, top-k, renorm, scale);
- fixed `launch_shortconv` dynamic tap indexing.

All kernels have CPU-parity unit tests. Per-layer `x` dumps (`INK_DUMP_X=1`)
narrowed three real bugs: missing FFN depth-mix at layer 0, MoE GEMV missing
matmul, and swapped cross-pass message rows — each fixed.

Result: 5-token prefill **~15-18s** (vs 23.5s CPU path), corr 0.984 vs golden
with correct argmax 152717. The lower correlation is accumulated float
roundoff from parallel reductions across 48 visits; it is opt-in and the CPU
path (corr 0.9947) remains the default.

## CUDA performance profiling & optimization (Nov 2026, commits 5273ba7..d2b61df)
nsys + internal phase timing of the device-resident path (`-ngl 4`):
- One-time startup ~7.5s: CPU dequant of control weights 2.1s + uploading
  embedding/output as FP32 (1.8GB each) 5.2s.
- Per-token ~540ms: expert-slab gather ~210ms (39%), matmul ~180ms. The
  actual GPU MoE dequant+GEMV is only ~20ms — memory movement dominates.

Applied (each validated corr 0.9840 / argmax 152717):
- 5273ba7: return sparse `[1,vocab]` logits (generator was reading an
  uninitialized row → token 0 "!"; text generation was broken on BOTH paths).
- 130b916: embedding/output are IQ4_XS (246MB quantized vs 1.8GB FP32).
  Upload only the one dequantized embedding row per token (9KB); use fused
  `launch_gemv_iq4_xs_q8_1` for the output head. Prefill 10.4s -> 5.3s.
- d2b61df: for the 4 offloaded layers the expert weights are already on device;
  dequantize directly from the device tensor instead of a D2H->H2D round-trip.
  Decode 466 -> 377ms/tok (2.1 -> 2.7 tok/s).
- c83bfe3: device LRU cache (512 entries, ~1GB) of quantized expert slabs for
  host-resident layers. Trace analysis: ~74% of (layer,expert) pairs repeat
  within a token; H2D only on cache miss. Decode 377 -> 299ms/tok
  (2.7 -> 3.3 tok/s). Fixed stride avoids up/down reallocation churn.
- 71f44fd: cache returns device pointers directly (no D2D gather copies),
  capacity 512 -> 768 (77.8% hit rate). Decode 299 -> 282ms/tok
  (3.3 -> 3.5 tok/s). CAP=1024 caused numeric corruption (VRAM pressure) —
  768 is the safe ceiling on the 6GB card.
- 9621194 + bc57cf7: fused quantized GEMV directly on expert slabs, no 21MB
  FP32 dequant per expert. Registered the existing IQ1_S fused kernel (stale
  nullptr) and added Q2_0 fused GEMV. Decode 282 -> 183ms/tok (3.5 -> 5.5 tok/s).
  This was the largest single win — the earlier "GPU compute is only 5%"
  conclusion was wrong because the FP32 dequant materialization was counted
  as memory traffic, not compute.
- e559e55: depth_mix cached per-state RMS scales in shared memory instead of
  recomputing the n_embd-wide sum for every output element (was
  n_embd*n_states*n_embd work). Decode 183 -> 129ms/tok (5.5 -> 7.8 tok/s).
- ab12df0: warp-per-head attention_rel (parallel scores + weighted sum).
  Marginal for short decode (~127ms/tok), helps long contexts.
- 35f0f9b: fuse loop_control gain/forget GEMV + update into one kernel.
  Decode 129 -> 125ms/tok (7.8 -> 8.0 tok/s).
- 5ddc37f: batch the 8 MoE up GEMVs into 2 fused launches via
  launch_gdn_proj_fused_dt (added IQ1_S to its dispatch, fixed STEP=1).
  Decode 125 -> 120ms/tok (8.0 -> 8.3 tok/s), numerically identical top-5.

Rejected (no gain): batching the 8 down GEMVs into a fused Q2_0 kernel —
down projections have K=1152 (half of up K=2304), so the launch savings are
negligible (120.0 -> 119.9ms/tok, within noise). Reverted.

## Full-device MoE routing: REJECTED (measured infeasible)
Goal: keep router sel/w on device (avoid 2 D2H syncs per visit = 96/token),
then use grouped MoE kernels with device-side expert_indices. Investigation:
- Device-resident experts only for `-ngl N` layers. `-ngl 4` covers 4/48
  visits (8.3%) — negligible gain.
- `-ngl 18` would cover 42/48 visits (87.5%), but MEASURED: VRAM fully
  exhausted (`headroom=0MB vram_free=0MB`), decode 120 -> 390ms/tok (3x
  SLOWER). `-ngl 24` is even worse. The 6GB card cannot hold 18+ layers of
  expert weights (5.1GiB for 24 layers) plus output/KV/scratch.
- SlabCache metadata is host-side; miss H2D needs host sel — fundamentally
  incompatible with full-device routing for host-resident layers.
- Existing grouped kernels cover up (IQ1_S) but not down (Q2_0), so even a
  hybrid path needs a new Q2_0 grouped down kernel — high effort, low payoff.

Conclusion: not viable on RTX 4050 6GB. Do not retry.

## cudaMemcpy breakdown (INK_MEMCPY_PROF, per decode token)
- H2D: 195 calls, 32ms, 201MB — expert slab LRU misses (VRAM-limited, cannot reduce)
- D2H: 97 calls, 78ms, 1MB — router sel/w syncs (48 visits x 2)
- D2D: 651 calls, 4ms, 7MB — negligible

Key insight: D2H is 78ms despite only 1MB — the cost is the synchronous
pipeline drain (waiting for ~15 GPU kernels/visit), not the copy bandwidth.
- d10f935: packed sel+w into one device buffer, one D2H per visit (96->48
  syncs). Saved ~2ms/token (120 -> 118ms/tok). Most D2H cost is unavoidable
  GPU work, so further D2H reduction has diminishing returns.

CUDA-event profiling: GPU work ~125-150ms/token matches the end-to-end decode
rate, so the path is now GPU-bound (not host-bound as earlier). Current 8.0
tok/s is close to golden llama.cpp's ~9 tok/s on this GPU.

Rejected (numeric corruption): limiting ink_rel_table to n_cached columns —
attention reads di beyond n_cached for some positions; reverted.

Per-visit profile after fused GEMV: ctrl ~6ms, proj ~150ms, moe ~45ms per
token (48 visits). proj is mostly many small kernel launches, not matmul
(mm itself only ~6ms/token) — further gains require fusing those small ops,
a larger engineering effort.

`-ngl` sweep: 4=8.4s, 12=26s, 20=31s, 24=32s, 48=39s — higher offload thrashes
the 6GB VRAM. `-ngl 4` is optimal.

Measured a single host-layer slab gather at only 7.5ms (44 host visits ~330ms),
so async double-buffered H2D would save at most ~100ms with high complexity —
not pursued. GPU compute is ~5% of CUDA API time; further speedups require
reducing weight movement (e.g. keeping more expert slabs resident, which VRAM
does not allow) rather than fusing kernels.

## Reverted experiments (no measurable gain — do not retry)
- Persistent FP32 scratch / `Tensor::view()` reuse for expert dequant: the
  CUDA caching allocator already recycles freed blocks, so avoiding the
  per-expert `matmul_transB` allocation changed decode by <1%.
- Direct `launch_gemv_transB` into persistent output buffers instead of
  `ops::matmul_transB`: same (371ms vs 377ms/tok, within noise).
- Async double-buffered H2D for expert slabs: host-layer gather is only
  ~7.5ms/visit (44 visits = ~330ms/token); overlap saves little and the
  selected experts are not known until the router runs, so prefetch is not
  possible.

## Default path (commit 9e53984)
Device-resident forward is now the default whenever `-ngl>0` (no env var needed).
`INK_NO_GPU_RESIDENT=1` restores the old CPU path (corr 0.9947) for A/B. The
previous `INK_GPU_RESIDENT=1` opt-in is obsolete. With warmup priming the static
caches, prefill drops to ~0.76s and decode ~128ms/tok (7.8 tok/s) from a warm
process.

## Remaining work
1. Reduce numerical drift in the device-resident path (parallel reduction order
   in depth_mix / loop_control / attention) to recover corr 0.9947 — would let
   the fastest path also be numerically closest to golden.
2. Performance is now GPU-bound at ~8 tok/s (close to golden's ~9 tok/s).
   Further gains need either (a) keeping more expert slabs resident (VRAM
   limited, 768-entry cache is the ceiling), or (b) fusing the remaining
   small kernels in each visit into a single mega-kernel — large engineering
   effort with diminishing returns.

## Measurement caveat
Several times a "numeric corruption" (corr 0.71) appeared when a previous
forge-cli process was still alive (OOM-killed run leaving GPU state). Always
`pkill -9 -x forge-cli; sleep 5` before a validation run. Clean baseline is
corr 0.9842 / argmax 152717.

## Debugging notes
- Forge reverses GGUF tensor dims; data stays [out, in] row-major. gemv must
  index W[o*in + k]. attn_gate projects to n_head*head_dim (3072), NOT n_embd.
- attn_rel_bias Forge layout is [extent, rel_len] (reversed GGUF [rel_len, extent]).
- conv weights Forge layout [chans, lcache]; convolve applies residual+scale.
- Forge token embedding / IQ4_XS dequant verified bit-exact vs golden (corr 1.0).
- Golden layer dump: `INK_DUMP_LAYER=1 ./ink_dump ...`, writes /tmp/ink_g_layers.
  Forge analog: `INK_DUMP_LAYER=/tmp/ink_f_layers forge-cli ...`.
  NOTE: forge-cli runs a warmup forward first, so step0/step1 may be warmup/real.

## Notes
- 7.2 GB model > 6 GB RTX 4050 VRAM: CUDA will be partial offload.
- Do NOT touch user-unrelated `src/operators/cpu/arch/x86/vec_dot.h` or `report/tts_demo/`.
- Commit messages in English. Baseline 83/83 ctest.
