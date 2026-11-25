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
