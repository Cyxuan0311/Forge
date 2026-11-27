# Hy-MT3-1.8B integration

## Model
- `/mnt/g/AI/Hy-MT3-1.8B-Q4_K_M/Hy-MT3-1.8B-Q4_K_M.gguf` (1.3 GB)
- `/mnt/g/AI/Hy-MT3-1.8B-Q4_K_M/Hy-MT3-1.8B-Q8_0.gguf` (1.8 GB)
- GGUF `general.architecture = hunyuan-dense`, 32 layers, hidden 2048,
  FFN 6144, 16 Q heads / 4 KV heads (GQA), head_dim 128, RoPE base 11158840.
- Per-head Q/K RMSNorm applied AFTER RoPE (Tencent Hunyuan convention).
- Tied embeddings (no `output.weight` tensor).
- Tokenizer: GPT-2 byte-level BPE, vocab 120818,
  `tokenizer.ggml.pre = hunyuan-dense`.

## Approach
No new arch registration was needed: Hy-MT3 reuses the existing
`hunyuan-dense` engine/parser/weight-init/capability registration (originally
added for Hy-MT2-7B). The config parser already sets the correct
`tie_embeddings`, GQA, QK-norm-after-RoPE and `rope_theta` values, and the
GGUF tensor names match the existing `init_gqa_layer_weights` slots:
`attn_q/k/v/output`, `attn_q_norm/k_norm`, `attn_norm/ffn_norm`,
`ffn_gate/up/down`.

The one required fix was tokenizer routing. llama.cpp maps
`pre = "hunyuan-dense"` to the DEEPSEEK3/HUNYUAN_DENSE regex family
(`\p{N}{1,3}` groups + CJK runs + the punctuation/letter rules), which Forge
already implements as `bpe_pre_tokenize_spark25`. Forge previously fell back
to the generic GPT-2 regex for this pre-type. `tokenizer.cpp` now routes
`hunyuan-dense` to the spark25 splitter.

## Usage & measured perf (greedy, 6 GB RTX 4050)
```
# CPU
./forge-cli -m "...Q4_K_M.gguf" -ngl 0 -c 128 -p "..." -n 30 --temp 0 --no-stream
#   ~40 ms/tok (24.7 tok/s)

# CUDA — full offload fits in 6 GB (1.3 GB model)
./forge-cli -m "...Q4_K_M.gguf" -ngl 99 -c 128 -p "..." -n 30 --temp 0 --no-stream
#   ~11.6 ms/tok (86 tok/s) after fused Q8_0 QKV; ~13.5 ms/tok before
#   add --cuda-graph: ~11.0 ms/tok

# Q8_0: CPU ~47 ms/tok, CUDA ~14.8 ms/tok (was ~16.6); with graph ~14.3
```

CPU and CUDA produce **identical** greedy text and token IDs for both
quantizations. Example (Chinese -> English translation prompt):
> The weather is very nice today; let's go for a walk in the park together.

Pinned greedy IDs for `The capital of France is`:
`[13847, 13, 286, 628, 6801, 279, 252, 4052]`.

## CUDA optimization: fused Q8_0 QKV (2026-11-27)
Profiling (`build-prof`, `--perf-cuda-events`) showed 128 Q8_0 GEMV launches
per token (4 per layer: Q/K/V/O). Forge already had fused QKV CUDA kernels
for Q4_0/Q4_K/Q5_K but **not Q8_0**, so Q/K/V were three independent GEMVs,
each re-quantizing the activation. Added `launch_qkv_fused_q8_0` (one Q8_1
quantization + one warp-per-row kernel spanning the three weight stacks) and
a Q8_0 branch in `AttentionExecutor::project_qkv`.

3-round A/B at `-ngl 99` (12 gen tokens): 13.4/13.6/13.7 -> 11.7/11.6/11.6
ms/tok (~14% faster). Output text byte-identical; all 10 integration tests
pass. Q8_0: 16.6 -> 14.8 ms/tok (~11%). CUDA Graph adds a small further gain
(Q4_K_M 11.0, Q8_0 14.3 ms/tok). Offload sweep confirmed full offload is
optimal (ngl=8: 27.1, 16: 23.6, 24: 17.6, 28: 16.1, 32: 13.7 ms/tok before
the fusion).

Note: host-wall-clock `--perf` misattributes the async GPU forward wait to
whichever sampler scope blocks (showed a misleading `repeat_penalty_gpu`
10 ms/tok); `--perf-cuda-events` gives the real device breakdown. Disabling
repeat penalty (`--repeat-penalty 1.0`) did not change wall time, confirming
the model forward — not the sampler — is the bottleneck.

## CPU optimization (2026-11-27)
CPU decode (`-ngl 0`, 8 threads auto-detected on i5-13500H, AVX2) is ~40 ms/tok
for Q4_K_M. Operator profile (caveat: the `build-prof` binary predates the
fused Q4_K FFN-up change, so FFN numbers are slightly pessimistic):
- FFN gate+up (Q4_K 8x8 repacked) — the largest cost; the existing
  `gemv_q4_K_8x8_q8_K_avx2_dual` fusion is active and worth ~3%
  (`FORGE_NO_FUSED_Q4K_FFN_UP=1` A/B: 40.9 vs 39.6 ms/tok)
- Q8_0 GEMV (Q/K/V/O, 128 calls/token) — second-largest
- FFN down (Q6_K, fused residual) and output projection (Q6_K, 120818 rows)

Implemented `matmul_transB_fused_qkv_q8_0` / `gemv_q8_0_fused_qkv_avx2`:
one activation quantization + one thread region across Q/K/V (mirrors the
CUDA fusion). 5-round A/B at `-ngl 0`, 30 tokens: median 41.4 -> 40.3 ms/tok
(~3%, mean ~5%); text byte-identical; `FORGE_NO_FUSED_QKV_Q8_0=1` restores the
old path. All 10 integration tests pass.

Rejected: tail-aware repacked Q6_K for the tied output head (N=120818 is not
a multiple of 8). Repacking the 120816-row prefix costs more than the faster
8x8 kernel saves — 5-round A/B median 38.3 -> 41.2 ms/tok (~7% slower). The
toggle `FORGE_NO_Q6K_TAIL_REPACK` was removed with the change.

Thread sweep: 2=43.3, 4=40.2, 8=39.3, 16=41.3 ms/tok — auto-detected 8
(physical cores) is already optimal. No AVX-512 on this CPU (AVX2 + FMA +
AVX-VNNI only). Verdict: the remaining path is near-optimal for AVX2; for
maximum speed use CUDA (`-ngl 99 --cuda-graph`, ~11 ms/tok).

## Tests
`tests/test_hymt3_integration.py` (skipped when GGUF files are absent):
- tokenizer load, vocab/special IDs, roundtrip, special-token parsing
- config assertions (dims/heads/norms/rope base/tied embeddings)
- single-token forward finite, deterministic greedy
- CPU/CUDA greedy parity (Q4_K_M and Q8_0)
