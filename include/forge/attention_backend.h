#pragma once

#include <string>

#include "forge/attention_selector.h"  // AttentionPath, KVCacheDType
#include "forge/kv_cache.h"            // KVCacheDType (explicit)
#include "forge/types.h"               // DeviceType, DataType

namespace forge {

// =============================================================================
// M5 (WP3) Attention backend abstraction — WIRING COMPLETE (2026-11-08).
//
// A "backend" is a concrete CUDA attention implementation family. M5 replaced
// the hard-coded switch in choose_attention_path() with this capability table
// + a single selection call, so adding a new KV format / head_dim / paged
// variant is a table entry rather than a parallel edit in every builder.
//
// Two consumers now share this ONE source of truth:
//   * command-side path selection: choose_attention_backend() -> backend_to_path()
//     is consumed by choose_attention_path() (attention_selector.cpp).
//   * graph-side capture gating: graph_attention_capture_capable() is consumed by
//     query_layer_capture_capability() (graph_decode_kit.cpp). The graph path
//     emits one OpType::FLASH_ATTN_GQA node whose internal dispatch mirrors the
//     command-side kernels; this predicate gates which KV dtypes that node can
//     serve CAPTURE-SAFELY (FP32 / FP16 today — every other KV dtype falls to
//     the legacy closure whose kv_len is a host param and freezes under CUDA
//     Graph replay).
//
// Capability sets below mirror the caps baked into the kernels
// (decode head_dim {16,32,64,96,128,256,512}; mixed/paged kernels additionally
// restrict to head_dim {64,96,128} over {q8_0,q4_0,f16}). When the graph node's
// capture-safe support is widened for other KV dtypes / head_dims / paged
// storage, extend graph_attention_capture_capable() in lockstep.
// =============================================================================
enum class CudaAttnBackend : int {
    Fp32Materialize = 0,  // FP32 kernel over dequantized KV (FP32 / Q4_K / fallback)
    FusedFp16,            // fused F16 KV decode/prefill (symmetric)
    FusedQ4_0,            // fused Q4_0 KV (symmetric)
    FusedQ8_0,            // fused Q8_0 KV (symmetric)
    FusedQ4_K,            // fused Q4_K KV (symmetric, HEAD_DIM==256 only)
    FusedFp8E4M3,         // fused FP8-E4M3 KV (symmetric)
    FusedFp8E5M2,         // fused FP8-E5M2 KV (symmetric)
    FusedMixed,           // asymmetric K/V on contiguous storage (hd 64/96/128)
    PagedFp32,            // FP32 materialize over paged KV
    PagedFp16,            // paged F16 KV (symmetric)
    PagedQ4_0,            // paged Q4_0 KV (symmetric)
    PagedQ8_0,            // paged Q8_0 KV (symmetric)
    PagedFp8E4M3,         // paged FP8-E4M3 KV (symmetric)
    PagedFp8E5M2,         // paged FP8-E5M2 KV (symmetric)
    PagedQ4_K,            // paged Q4_K KV (symmetric, HEAD_DIM==256 only)
    PagedMixed,           // asymmetric K/V on paged storage (hd 64/96/128)
    Unsupported
};

// Problem description handed to the selector. Mirrors the inputs that
// choose_attention_path() actually consults.
struct AttnProblem {
    DeviceType device = DeviceType::CUDA;
    DataType q_dtype = DataType::FP32;
    KVCacheDType kv_type_k = KVCacheDType::FP32;
    KVCacheDType kv_type_v = KVCacheDType::FP32;
    int head_dim = 0;
    bool is_prefill = false;
    bool paged = false;
    bool ring = false;
};

const char* attn_backend_name(CudaAttnBackend b);

// Capability query: can `b` serve `p`? Pure host logic (no kernels launched).
bool backend_capable(CudaAttnBackend b, const AttnProblem& p);

// Select the best backend for `p`. Honors FORGE_ATTN_BACKEND when set, but only
// if the override is both known and capable for `p` (otherwise it is ignored so
// a typo cannot silently pick an unsupported backend).
CudaAttnBackend choose_attention_backend(const AttnProblem& p);

// Parse a FORGE_ATTN_BACKEND token (e.g. "fused_q8_0", "paged_fp32").
// Returns Unsupported for an unknown token.
CudaAttnBackend parse_attn_backend_override(const char* value);

// Map a CudaAttnBackend to the legacy AttentionPath it realizes, for migration
// parity checks. `paged` distinguishes the two FP32-materialize paths. Returns
// AttentionPath::UNSUPPORTED for backends without a one-to-one legacy path.
AttentionPath backend_to_path(CudaAttnBackend b, bool is_prefill, bool paged);

// Whether the graph (CUDA-Graph capture) attention node (OpType::FLASH_ATTN_GQA
// / flash_attn_gqa_kernel_dst) produces CORRECT, CAPTURE-SAFE results for `p`.
// This is the single source of truth for graph_decode_kit's
// query_layer_capture_capability, mirroring choose_attention_backend for the
// command-side path. The graph node's capture-safe lanes are FP32 (fast lane)
// and FP16 (decode lane); every other KV dtype routes to the legacy closure
// whose kv_len is a host param, which freezes under CUDA Graph replay and is
// therefore rejected. Extend this predicate when the node's capture-safe support
// is widened (other KV dtypes / head_dims / paged storage).
bool graph_attention_capture_capable(const AttnProblem& p);

}  // namespace forge
