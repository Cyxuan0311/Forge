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

## Notes / constraints
- No network in shell; reference fetched via GitHub API during development.
- No reference golden available in-repo; validation uses reference-formula
 self-checks and CPU/GPU equivalence (like IndexTTS).
- GDN/SSM CUDA kernels already exist (`cuda_ssm.h`) and are reusable.
- Keep the subsystem isolated under `src/tts/zonos3/` + `include/forge/tts/zonos3/`,
  matching the staged/decomposed style established for IndexTTS.
