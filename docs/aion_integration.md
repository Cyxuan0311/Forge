# Aion-1.0-Instruct Integration

## Models
- `/mnt/g/AI/Aion-1.0-Instruct-2.3B-Uncensored-GGUF/Aion-1.0-Instruct-2.3B-AD-IQ3_S.gguf` (~1.3 GB)
- `/mnt/g/AI/Aion-1.0-Instruct-2.3B-Uncensored-GGUF/Aion-1.0-Instruct-2.3B-BF16.gguf` (~4.6 GB)

## Architecture
`general.architecture = aion`. A 28-layer dense GQA transformer:
- hidden 2048, 24 heads / 8 KV heads, head_dim 128, FFN 8192
- QK-norm (`attn_q_norm` / `attn_k_norm`)
- YaRN RoPE scaling (factor 16, orig_ctx 2048, base 32000)
- Sliding-window attention (window 2048, per-layer pattern array)

No custom kernels — uses `GenericEngine` + `init_gqa_layer_weights`.

## Usage
Aion is an instruct model with a chat template. Use the compact form (llama.cpp
does not model the tokenizer's special-token rstrip):

```bash
./forge-cli -m ".../Aion-1.0-Instruct-2.3B-AD-IQ3_S.gguf" -ngl 4 -c 128 \
  -p "<|user|>What is the capital of France?<|end|><|assistant|>" -n 16 --temp 0 --no-stream
```

Expected output: `Paris is the capital city of France. ...`

With a bare prompt like `-p "Hello"` the model produces `!` — this is expected
(the model expects the chat template tokens).

## Validation
- Both GGUF variants load and generate correctly on CPU (`-ngl 0`) and CUDA (`-ngl 4`).
- CPU and CUDA greedy output is near-identical (1-word divergence after 16 tokens).
- All 85 project tests pass.
