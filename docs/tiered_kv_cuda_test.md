# Three-tier KV cache — CUDA end-to-end test

## Architecture
- **L1**: GPU paged KV pages, capped to `--kvmem-budget` tokens
- **L2**: host blob pool (`KVBlockSwapper`), reached over PCIe when the
  working set clips a window (synchronous D2H archive / H2D restore)
- **L3**: file-backed LRU store (`--kv-l3-backend file`), used by the prefix
  cache for blobs that lose their L2 slot; the KVMem working set keeps its
  archived pages in L2 by design.

## Test (`tests/test_tiered_kv_cuda.py`, manual, needs GPU + model)
Model: `Llama-3.1-8B-Instruct-Q2_K.gguf` (131072 native context, 3.0 GB,
all 32 layers on GPU). Command shape:
```
forge-server -m <model> -ngl 32 -c 131072 \
  --kvmem --kvmem-budget 512 --kvmem-sink 16 --kvmem-gen-reserve 8 \
  --kvmem-retrieval recent --kv-l3-backend file --kv-l3-dir /tmp/forge_kv_l3_test \
  --kv-l3-bytes 104857600 --kv-l3-segment-bytes 4194304 \
  --kv-host-pool-bytes 33554432 --port 18081
```
Two `delta_messages` turns of ~400 tokens each (827 total) push the 512-token
GPU window over budget. `FORGE_KVMEM_RECALL=8 FORGE_LOG_LEVEL=info` enables
semantic recall + diagnostic logs.

## Measured result (2026-11-26, RTX 4050 6GB)
- server reports `logical ctx=131072, gpu pool=512, page=16` — logical context
  exceeds physical GPU KV by 256x.
- turn 2 clips 467 tokens; 7 archived pages (3584 tokens) recalled from the
  host pool over PCIe (`KVMem restore: layer=...`, `KVMem: recalled 7 archived
  page(s) ... mode=semantic`).
- Output non-empty and bit-identical across two independent server runs of the
  same 2-turn session; no-clip baseline (budget 2048) also generated normally.
- `KVMem` stats (added to forge-cli): archived_pages / recalled_pages /
  archived_tokens / dropped_tokens confirm residency changes.
- `KVM L3 (file backend)` initialized; L3 files appear only when the host
  prefix-cache pool overflows, not for KVMem page archives.

**8/8 assertions passed.** Full ctest 88/88.

## Notes / gotchas
- First turn's clipped history has no resident KV to archive (window empty),
  so it is genuinely lost — this is by design; archival starts from turn 2.
- `--kvmem` is mutually exclusive with continuous batching (single-session
  policy); use `delta_messages` + `session_id` to accumulate history.
- Without `FORGE_LOG_LEVEL=info` the archive/recall INFO logs are hidden by the
  default WARN level (the "no host archive backs..." warning only means recall
  is OFF, not that archival failed).
