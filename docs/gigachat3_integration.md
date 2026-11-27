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

## CUDA perf investigation (2026-11-27)
Operator profile (FORGE_PROFILING + CUDA events, ngl=16) showed:
- `layer/moe` 51% (~90ms/tok profiled), `layer/mla` 43% (~75ms/tok)
- `matmul_transB/q6_k_gemm_8x8_repacked` 290ms (CPU q6_k), `cuda/gemv_q6_k` 128ms

Attempted: extend xing4's grouped MoE CUDA path to Q6_K (the model's MoE
dtype) using the existing `moe_expert_*_slots` kernels. Diagnostics confirmed
the grouped path was active with all 3 expert stacks on CUDA (dtype 13=Q6_K),
and 16-token output was identical. However 3-round A/B showed **no gain**
(old 81.7/84.2/82.2 vs new 80.0/82.7/87.7 ms/tok) — Q6_K slots kernels are
not faster than the existing per-expert fallback here. Change reverted.

What DOES help: **CUDA Graph** (`--cuda-graph`) — cuts the many small MLA/MoE
kernel launch overheads. 2-round A/B at ngl=16: 94.7/88.4 -> 85.1/83.2
ms/tok (~1.08x). Text identical. Offload sweep WITH graph:
- ngl=12: 89.4, **ngl=14: 80.4 (best)**, ngl=16: ~83-85, ngl=18: 154.6ms/tok

Recommended CUDA command: `-ngl 14 --cuda-graph -c 128` -> ~80 ms/tok
(12.5 tok/s), vs CPU ~151 ms/tok and vs plain CUDA ~90-95 ms/tok.
Full offload (ngl=26) is slow (~370ms) because 8.2GB > 6GB VRAM.

## CPU perf (commit d48ef3e)
CPU operator profile (ngl=0): `layer/mla` 52% (~89ms/tok), `layer/moe` 44%.
Inside MLA, the value contraction `v[j][h,d] = dot(attn_v_b[h,d,:], c_nope[j,:])`
was a serial triple loop (~3.1M scalar MAC/layer x 26 layers = 81M/token).
Parallelized over the 32 independent heads via cpu::parallel_for(4 threads);
`FORGE_NO_PARALLEL_VCONTRACT=1` restores serial for A/B.

A/B (8-token, 3 rounds): serial 156.2/162.5/163.9 -> parallel
133.8/156.6/147.0 ms/tok (~1.10x, median 162.5 -> 147.0). Output identical.
Recommended CPU command stays `-ngl 0`; ~147 ms/tok (6.8 tok/s) after this fix.

## CPU MoE batching attempt (reverted)
CPU MoE path does 25 layers × (4 experts × 3 + 3 shared + 1 router) ≈ 400
independent matmul_transB calls/token, each re-quantizing the activation and
entering a thread region. Tried `matmul_transB_shared_input_repacked`: concat
the repacked Q6_K expert weights into a cached buffer, quantize activation
once, one 8x8 kernel over all experts. Implemented and fixed a down-proj shape
bug (gate/up N=n_ff=1280, down weights [n_ff, hidden]), but the result was a
**12x regression (~1749 ms/tok)** — the concatenated-repack cache/kernel path
is not viable here. Reverted all changes; CPU perf is back to ~116-147 ms/tok
(the earlier MLA v_all parallelization, commit d48ef3e, is retained).
