# ZONOS3-Mini TTS integration plan

Reference: llama.cpp PR #32020 (`src/models/zonos3.cpp`, `tools/mtmd/mtmd-{model,graph,audio,helper-gen}.cpp`)
and Zyphra/ZONOS3-Mini + ZAC-1. Backbone GGUF: `ZONOS3-Mini-AD-Q5_K_M.gguf`;
mmproj: `mmproj-ZONOS3-Mini-F16.gguf`.

## Architecture recap
- Backbone: 11 layers, dim 1024, 9 GDN (Gated DeltaNet) + 2 global attention,
  Full Attention-Residuals bank, latent MoE (64 experts, top-2) from layer 1.
  Internal GPT2 BPE tokenizer (8192+4). Output = 10 codebook logits at 15 Hz.
- ZAC codec (mmproj): 10 codebook heads -> semantic/residual embedding tables ->
  transformer stages -> multi-resolution iSTFT head -> 44.1 kHz PCM.
  27 built-in voice embeddings (192-d) in the mmproj.

## Phases (dependency order)
1. **Backbone numerics** (`src/tts/zonos3/`) — config parse from GGUF, weight
   load/dequant, GDN layer, global-attention layer, AttnRes bank, latent MoE,
   RMSNorm. Self-contained forward; validate layer outputs against a reference
   dump before wiring.
2. **ZAC codec decoder** (`src/tts/zonos3/zac_codec.*`) — codebook heads,
   sem/res tables, transformer stages, iSTFT/OLA/resample, voice embeddings.
   Validate codes -> wav against a reference dump.
3. **End-to-end wiring** — tokenizer (embedded GPT2 BPE), prompt layout
   (text + voice + 3 condition rows), 10-codebook delay sampling, TtsEngine
   registration (`zonos3`), CLI flags. Validate full text -> wav.

## Golden verification (in progress)
- Reference built locally from llama.cpp PR #32020 @ `967726e4` (the commit
  the GGUF was converted against). The current PR head (`c1d3bb*`, merged with
  master) CRASHES in `build_gen_wav`, so use `967726e4`.
- Golden artifacts produced: prompt "Hello, this is a test.", voice
  `Imogen_en-British_F_1`, seed 1234, `-ngl 0`: WAV, 10-codebook frames, raw
  codec audio, final spectra. Generated via patched reference with
  `ZREF_DUMP_CODES / ZREF_DUMP_RAW / ZREF_DUMP_SPEC` env hooks.
- **Blocker for per-layer alignment**: ggml reuses intermediate tensor
  buffers, so `ggml_graph_get_tensor("sem_embd"/"sem_conv_N")` dumps stale
  data. To get trustworthy intermediates they must be added as graph outputs
  (`ggml_set_output`) in the reference, or the graph must be rebuilt per layer.
- Observed so far (unreliable intermediates): final spectra log-magnitude
  correlates ~0.87, phase ~0.12, decoded audio ~0. `zac_latent` diverges
  immediately; exact first divergent layer still to be pinned down with
  reliable dumps.

### Findings from later golden-alignment rounds
- With reliable `ggml_set_output` dumps: sem ConvNeXt blocks and `zac_latent`
  match the reference EXACTLY (corr 1.0000). Fixed a bug where `res_bias` was
  added once per residual codebook instead of once.
- Transformer stages 0-2 correlate 0.99+, but stages 3-4 drop to ~0.86-0.88;
  final spectra ~0.94 (magnitude ~0.96, phase ~0.85); decoded audio still ~0.
  Double-precision matmul accumulation did not help, so the drift is
  structural in the later attention layers, not simple FP rounding.
- A full Numpy reimplementation of the iSTFT synth (spec -> irfft -> OLA ->
  FIR mix -> polyphase resample), fed the REFERENCE spec, reproduces the
  reference raw audio at corr 0.9999995. So the vocoder-side algorithm is
  fully understood; the sole remaining gap is the transformer producing the
  correct spectra/phase.
- Reference ggml intermediate dumps for the MOSS layers remain fragile:
  adding enough `ggml_set_output` tensors triggers heap corruption
  ("free(): invalid next size") in the PR build; an independent Numpy ZAC
  decoder was written but itself only reaches spec corr ~0.77 (not a
  trustworthy oracle). Pinned per-stage alignment of the attention internals
  is therefore still open.

### ZAC codec golden alignment COMPLETE (corr 1.0000)
The attention/stage3-4 gap and all downstream divergence were traced to four
concrete numerical bugs, fixed in commit `1010f00`:
- **RoPE axis bug** (the stage3/4 root cause): qkv is channel-major `[o,t]`
  (flat `o*N+t`), so adjacent head-dim channel pairs are `N` apart, but the
  MOSS `rope()` lambda read `vec[off+i]`/`vec[off+i+1]` (stride 1) — rotating
  along the time axis instead of channels. Fixed to stride `N`. With this,
  Q/K, attention scores, post-wo attention and all 5 stage outputs match
  golden at corr 1.0000 (was stage3 ~0.89, attention ~0).
- **resample.weight kernel length**: read from `shape()[0]` (=735 phases)
  instead of the 770 FIR taps, truncating the weight and zeroing `rs_width`.
  Derived from `numel()/rs_new`.
- **iSTFT flush semantics**: reference finalizes all remaining OLA and
  right-pads the mixer delay line to drain to `L=n_frames*hop`; the port
  zero-padded `rs_buf_` instead (147121 samples with a +5.4 tail spike vs
  the correct 147000). Mirrored the reference flush.
- **head LayerNorm**: used RMS (no mean subtraction); reference uses
  `zonos3_layer_norm` (mean-subtracted) with `convnext_eps`.

Result: 5 stage outputs, final spectra (log-mag + phase), and decoded 44.1 kHz
PCM each match golden at corr 1.0000 (max abs diff < 1e-2) on the canonical
case. Codec status updated to golden-verified in `zac_codec.h`.

Reliable reference-dump technique (for future layers): do NOT use
`ggml_set_output` on multiple intermediates (heap corruption / stale buffers).
Instead set a single named tensor as one graph output and read it with
`ggml_graph_get_tensor` + `ggml_backend_tensor_get` after graph compute.
Reference dump flat layout is row-major `[N,C]` (t-first); my C++ dumps are
`[C,N]` — transpose before comparing.

### Phase 3 (end-to-end wiring) — implemented, NOT golden-verified
A `Zonos3Engine` (`src/tts/zonos3/zonos3_engine.cpp`) now implements the full
text -> codes -> PCM path: GPT-2/SuperBPE tokenizer, prompt layout (voice row +
3 condition rows + BOS/text/EOS + delayed silence), the 10-codebook delay
sampler (reference defaults temp 0.75 / top-k 80 / top-p 0.69 / rep-pen 2.4),
and ZacCodec decode with output gain + limiter. It is registered as `zonos3`
and auto-detected from a `zonos3`-named backbone/mmproj.

The GPT-2 tokenizer with the `zonos3` pre-tokenizer regex was verified to
produce the exact golden token IDs for "Hello, this is a test." (`[2,45,1158,
7063,7082,264,3600,19,3]`). The ZAC vocoder is golden-exact (above).

### Backbone bit-alignment work (in progress, substantially improved)
Beyond the six structural fixes (conv-state off-by-one/size, missing q/k L2
norm, sigmoid→SiLU, GQA kv mapping, MoE SOFTMAX_WEIGHT gating, gated-norm eps
1e-6→1e-5), golden layer dumps revealed ggml's quantized-matmul semantics:
`ggml_mul_mat` **re-quantizes the F32 activation** to the weight's vec-dot type
before an integer dot product (not dequantize-then-F32-dot). The backbone now
replicates these paths bit-for-bit:
- Q8_0 weights: activation re-quantized per 32-block (amax/127), AVX2
  `vec_dot_q8_0_q8_0` accumulation order reproduced in scalar code.
- Q5_K/Q6_K (MoE experts): activation re-quantized to Q8_K (per-256-block),
  generic K-quant dot with the AVX2 8-lane FMA + `hsum_float_8` reduction.
- F32 dot products: ggml's AVX2 4-accumulator FMA reduction order reproduced.
- ggml's fast `ggml_v_expf` approximation for sigmoid/silu/softmax.

Golden dumps also showed the reference KV cache is FP16 (`attn_pregate ==
fp16(V)` exactly), so K/V are rounded to FP16 on cache write and the attention
Q·K / V-weighted dots use a matching `vec_dot_f16_f32` AVX+F16C reduction.

With all these, the ENTIRE first prompt row (all 11 layers) is bit-exact vs
golden (maxdiff 0.0), and the prompt hidden states improved from corr 0.70 →
0.9988+. The engine now emits ~41 frames (was 5) and the first frames match
golden (first divergence moved from frame 2 → frame 6). A residual per-row
drift at rows 1+ still compounds, so the sequence does not fully match golden
yet. Do NOT use for production audio. Codec users should feed golden codes via
`decode_codes_file`.

A key quantization fix: ggml's AVX2 `quantize_row_q8_0` computes the
reciprocal scale as `id = 127/amax` (not `1/(amax/127)`) and rounds with
round-to-nearest-even (`_mm256_round_ps _MM_ROUND_NEAREST`, i.e. `nearbyint`),
NOT `std::round` (half-away-from-zero). Using the wrong form flips int8 codes
at quantization boundaries. After this fix, all QKV projections and layers
0-2 (every GDN layer) are bit-exact vs golden across the prompt rows.

Investigation of the row1+ drift (per-tensor golden dumps, single-output hook
to avoid the multi-output heap corruption): forcing the reference to decode one
row at a time (`n_batch=1`) produces the SAME drift as batched decoding, so GDN
chunked-vs-sequential reduction is NOT the cause. At row1, layers 0-1 are
bit-exact, L2's GDN is bit-exact (attn_out maxdiff 0), and the divergence first
appears in the FFN: `ffn_norm` ~2e-5 → `ffn_latent_in` ~5e-4 → `ffn_moe_out`
~1.5e-4. The amplification comes from ggml's quantized matmuls being
**discontinuous functions of their input**: the Q8_0/Q8_K activation
re-quantization flips int8 codes when the input crosses a quantization boundary,
so even a few-ulp difference in the AttnRes-routed input produces a discrete
jump in the matmul output. Reaching bit-exact codes therefore requires bit-exact
hidden states at every step (including the AttnRes softmax/route reductions),
not just approximate agreement. This is the remaining open item.

## Notes / constraints
- No network in shell; reference fetched via GitHub API during development.
- No reference golden available in-repo; validation uses reference-formula
 self-checks and CPU/GPU equivalence (like IndexTTS).
- GDN/SSM CUDA kernels already exist (`cuda_ssm.h`) and are reusable.
- Keep the subsystem isolated under `src/tts/zonos3/` + `include/forge/tts/zonos3/`,
  matching the staged/decomposed style established for IndexTTS.
