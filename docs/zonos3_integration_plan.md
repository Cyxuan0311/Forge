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

## Notes / constraints
- No network in shell; reference fetched via GitHub API during development.
- No reference golden available in-repo; validation uses reference-formula
 self-checks and CPU/GPU equivalence (like IndexTTS).
- GDN/SSM CUDA kernels already exist (`cuda_ssm.h`) and are reusable.
- Keep the subsystem isolated under `src/tts/zonos3/` + `include/forge/tts/zonos3/`,
  matching the staged/decomposed style established for IndexTTS.
