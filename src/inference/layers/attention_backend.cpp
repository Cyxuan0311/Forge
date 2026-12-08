// M5 (WP3) Attention backend abstraction — capability table + selector.
//
// See include/forge/attention_backend.h for the scope note. This file is the
// single source of truth for KV-format / head_dim / paged backend selection,
// consumed by choose_attention_path() (attention_selector.cpp) on the command
// side and by graph_attention_capture_capable() (graph_decode_kit.cpp) on the
// graph side. The host-only test test_attention_backend_selector.cpp is the
// regression net that pins the table.

#include "forge/attention_backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace forge {

const char* attn_backend_name(CudaAttnBackend b) {
    switch (b) {
    case CudaAttnBackend::Fp32Materialize:
        return "fp32_materialize";
    case CudaAttnBackend::FusedFp16:
        return "fused_fp16";
    case CudaAttnBackend::FusedQ4_0:
        return "fused_q4_0";
    case CudaAttnBackend::FusedQ8_0:
        return "fused_q8_0";
    case CudaAttnBackend::FusedQ4_K:
        return "fused_q4_k";
    case CudaAttnBackend::FusedFp8E4M3:
        return "fused_fp8_e4m3";
    case CudaAttnBackend::FusedFp8E5M2:
        return "fused_fp8_e5m2";
    case CudaAttnBackend::FusedMixed:
        return "fused_mixed";
    case CudaAttnBackend::PagedFp32:
        return "paged_fp32";
    case CudaAttnBackend::PagedFp16:
        return "paged_fp16";
    case CudaAttnBackend::PagedQ4_0:
        return "paged_q4_0";
    case CudaAttnBackend::PagedQ8_0:
        return "paged_q8_0";
    case CudaAttnBackend::PagedFp8E4M3:
        return "paged_fp8_e4m3";
    case CudaAttnBackend::PagedFp8E5M2:
        return "paged_fp8_e5m2";
    case CudaAttnBackend::PagedQ4_K:
        return "paged_q4_k";
    case CudaAttnBackend::PagedMixed:
        return "paged_mixed";
    case CudaAttnBackend::Unsupported:
        return "unsupported";
    }
    return "unknown";
}

namespace {

// Decode/prefill head_dim set admitted by the FP32 decode dispatch
// (operators/cpu/attention.cpp). The fused kernels are a subset of this; M5's
// "unify caps table" is where each kernel's exact set is recorded. TODO(M5):
// tighten per-backend once the rewire lands (e.g. the fp16 fused decode kernel
// does not cover head_dim 16/32, but the FP32 decode kernel does).
bool hd_decode_ok(int hd) {
    return hd == 16 || hd == 32 || hd == 64 || hd == 96 || hd == 128 || hd == 256 || hd == 512;
}
// Mixed-dtype fused/paged kernels further restrict to {64,96,128}
// (see choose_attention_path).
bool hd_mixed_ok(int hd) {
    return hd == 64 || hd == 96 || hd == 128;
}
// Mixed kernels only cover these KV formats (see choose_attention_path).
bool mixed_format_ok(KVCacheDType d) {
    return d == KVCacheDType::Q8_0 || d == KVCacheDType::Q4_0 || d == KVCacheDType::F16;
}

}  // namespace

bool backend_capable(CudaAttnBackend b, const AttnProblem& p) {
    if (p.device != DeviceType::CUDA)
        return false;  // CUDA backend set
    switch (b) {
    case CudaAttnBackend::Fp32Materialize:
        // FP32 kernel over dequantized KV: the catch-all. Admitted for any KV
        // type (it materializes), but only on the decode head_dim set and only
        // on contiguous storage (paged FP32 materialize is PagedFp32).
        return hd_decode_ok(p.head_dim) && !p.paged;
    case CudaAttnBackend::FusedFp16:
        return !p.paged && p.kv_type_k == KVCacheDType::F16 && p.kv_type_v == KVCacheDType::F16 &&
               hd_decode_ok(p.head_dim);
    case CudaAttnBackend::FusedQ4_0:
        return !p.paged && p.kv_type_k == KVCacheDType::Q4_0 && p.kv_type_v == KVCacheDType::Q4_0 &&
               hd_decode_ok(p.head_dim);
    case CudaAttnBackend::FusedQ8_0:
        return !p.paged && p.kv_type_k == KVCacheDType::Q8_0 && p.kv_type_v == KVCacheDType::Q8_0 &&
               hd_decode_ok(p.head_dim);
    case CudaAttnBackend::FusedQ4_K:
        // Fused Q4_K decode reads the contiguous Q4_K store directly. The 256-element
        // Q4_K super-block aligns with per-kv-head boundaries only when HEAD_DIM is a
        // multiple of 256; the fused decode kernel is implemented for HEAD_DIM==256.
        // For HEAD_DIM < 256 the store packs two kv-heads per super-block, so the
        // fused kernel would mis-stride and we fall through to Fp32Materialize.
        return !p.paged && p.kv_type_k == KVCacheDType::Q4_K && p.kv_type_v == KVCacheDType::Q4_K &&
               p.head_dim == 256;
    case CudaAttnBackend::FusedFp8E4M3:
        return !p.paged && p.kv_type_k == KVCacheDType::FP8_E4M3 &&
               p.kv_type_v == KVCacheDType::FP8_E4M3 && hd_decode_ok(p.head_dim);
    case CudaAttnBackend::FusedFp8E5M2:
        return !p.paged && p.kv_type_k == KVCacheDType::FP8_E5M2 &&
               p.kv_type_v == KVCacheDType::FP8_E5M2 && hd_decode_ok(p.head_dim);
    case CudaAttnBackend::FusedMixed:
        return !p.paged && p.kv_type_k != p.kv_type_v && hd_mixed_ok(p.head_dim) &&
               mixed_format_ok(p.kv_type_k) && mixed_format_ok(p.kv_type_v);
    case CudaAttnBackend::PagedFp32:
        // Only an FP32 KV cache uses the dedicated paged-FP32 kernel; every other
        // paged type without a dedicated paged policy falls back to Fp32Materialize
        // (which maps to CUDA_FP32_* and reads paged storage via get_kv_on_device),
        // mirroring the legacy selector's switch fall-through.
        return p.paged && p.kv_type_k == KVCacheDType::FP32 && p.kv_type_v == KVCacheDType::FP32 &&
               hd_decode_ok(p.head_dim);
    case CudaAttnBackend::PagedFp16:
        return p.paged && p.kv_type_k == KVCacheDType::F16 && p.kv_type_v == KVCacheDType::F16 &&
               hd_decode_ok(p.head_dim);
    case CudaAttnBackend::PagedQ4_0:
        return p.paged && p.kv_type_k == KVCacheDType::Q4_0 && p.kv_type_v == KVCacheDType::Q4_0 &&
               hd_decode_ok(p.head_dim);
    case CudaAttnBackend::PagedQ8_0:
        return p.paged && p.kv_type_k == KVCacheDType::Q8_0 && p.kv_type_v == KVCacheDType::Q8_0 &&
               hd_decode_ok(p.head_dim);
    case CudaAttnBackend::PagedFp8E4M3:
        return p.paged && p.kv_type_k == KVCacheDType::FP8_E4M3 &&
               p.kv_type_v == KVCacheDType::FP8_E4M3 && hd_decode_ok(p.head_dim);
    case CudaAttnBackend::PagedFp8E5M2:
        return p.paged && p.kv_type_k == KVCacheDType::FP8_E5M2 &&
               p.kv_type_v == KVCacheDType::FP8_E5M2 && hd_decode_ok(p.head_dim);
    case CudaAttnBackend::PagedQ4_K:
        // Paged Q4_K decode reads the paged Q4_K store directly (no materialize).
        // Same HEAD_DIM==256 super-block alignment constraint as the contiguous
        // FusedQ4_K backend (see backend_capable / choose_attention_backend).
        return p.paged && p.kv_type_k == KVCacheDType::Q4_K && p.kv_type_v == KVCacheDType::Q4_K &&
               p.head_dim == 256;
    case CudaAttnBackend::PagedMixed:
        return p.paged && p.kv_type_k != p.kv_type_v && hd_mixed_ok(p.head_dim) &&
               mixed_format_ok(p.kv_type_k) && mixed_format_ok(p.kv_type_v);
    case CudaAttnBackend::Unsupported:
    default:
        return false;
    }
}

bool graph_attention_capture_capable(const AttnProblem& p) {
    // Single source of truth for graph_decode_kit's query_layer_capture_capability.
    // A layer is capture-safe iff the graph attention node can serve its KV dtype
    // capture-safely. Today that means CUDA + single-token decode + a symmetric
    // (non-asymmetric) KV dtype in {FP32, FP16}.
    //
    // p.ring is orthogonal to this gate: a ring / SWA layer is served capture-
    // safely via a RING_GATHER node that re-orders the rotated physical store into
    // logical-window order, and the attention node reads its kv_len from a device
    // scalar (dev_dyn[2], window-clamped) rather than a host-patched param. So a
    // ring layer with FP32/FP16 KV stays capture-capable, while a ring layer with
    // any other KV dtype falls through to the legacy closure exactly as a non-ring
    // layer would. No separate ring branch is needed.
    if (p.device != DeviceType::CUDA)
        return false;
    if (p.is_prefill)
        return false;  // capture is decode-only
    if (p.kv_type_k != p.kv_type_v)
        return false;  // asymmetric not capture-safe
    return p.kv_type_k == KVCacheDType::FP32 || p.kv_type_k == KVCacheDType::F16;
}

CudaAttnBackend choose_attention_backend(const AttnProblem& p) {
    const char* ov = std::getenv("FORGE_ATTN_BACKEND");
    if (ov && ov[0] != '\0') {
        CudaAttnBackend forced = parse_attn_backend_override(ov);
        if (forced != CudaAttnBackend::Unsupported && backend_capable(forced, p))
            return forced;
    }
    const bool mixed = (p.kv_type_k != p.kv_type_v);
    const bool mixed_ok = mixed && hd_mixed_ok(p.head_dim) && mixed_format_ok(p.kv_type_k) &&
                          mixed_format_ok(p.kv_type_v);
    if (p.paged) {
        // Priority mirrors choose_attention_path(): asymmetric K/V first, then
        // symmetric format-specific paged, then FP32 materialize. Asymmetric K/V
        // outside the paged mixed-dtype envelope is Unsupported -- the caller
        // turns that into the legacy hard error. A symmetric type with no paged
        // policy (e.g. Q4_K) falls back to Fp32Materialize, which maps to
        // CUDA_FP32_* and lets the executor read paged storage via
        // get_kv_on_device (the legacy fall-through).
        if (mixed) {
            return mixed_ok ? CudaAttnBackend::PagedMixed : CudaAttnBackend::Unsupported;
        }
        if (backend_capable(CudaAttnBackend::PagedFp16, p))
            return CudaAttnBackend::PagedFp16;
        if (backend_capable(CudaAttnBackend::PagedQ4_0, p))
            return CudaAttnBackend::PagedQ4_0;
        if (backend_capable(CudaAttnBackend::PagedQ8_0, p))
            return CudaAttnBackend::PagedQ8_0;
        if (backend_capable(CudaAttnBackend::PagedFp8E4M3, p))
            return CudaAttnBackend::PagedFp8E4M3;
        if (backend_capable(CudaAttnBackend::PagedFp8E5M2, p))
            return CudaAttnBackend::PagedFp8E5M2;
        if (backend_capable(CudaAttnBackend::PagedQ4_K, p))
            return CudaAttnBackend::PagedQ4_K;
        if (backend_capable(CudaAttnBackend::PagedFp32, p))
            return CudaAttnBackend::PagedFp32;
        return CudaAttnBackend::Fp32Materialize;
    }
    // Contiguous: asymmetric K/V first, then symmetric fused, then FP32
    // materialize (FP32 / Q4_K / unsupported-symmetric / mixed-not-materializable).
    if (mixed_ok)
        return CudaAttnBackend::FusedMixed;
    if (backend_capable(CudaAttnBackend::FusedFp16, p))
        return CudaAttnBackend::FusedFp16;
    if (backend_capable(CudaAttnBackend::FusedQ4_0, p))
        return CudaAttnBackend::FusedQ4_0;
    if (backend_capable(CudaAttnBackend::FusedQ8_0, p))
        return CudaAttnBackend::FusedQ8_0;
    if (backend_capable(CudaAttnBackend::FusedQ4_K, p))
        return CudaAttnBackend::FusedQ4_K;
    if (backend_capable(CudaAttnBackend::FusedFp8E4M3, p))
        return CudaAttnBackend::FusedFp8E4M3;
    if (backend_capable(CudaAttnBackend::FusedFp8E5M2, p))
        return CudaAttnBackend::FusedFp8E5M2;
    if (backend_capable(CudaAttnBackend::Fp32Materialize, p))
        return CudaAttnBackend::Fp32Materialize;
    return CudaAttnBackend::Unsupported;
}

CudaAttnBackend parse_attn_backend_override(const char* value) {
    if (!value)
        return CudaAttnBackend::Unsupported;
    struct {
        const char* name;
        CudaAttnBackend b;
    } table[] = {
        {"fp32_materialize", CudaAttnBackend::Fp32Materialize},
        {"fused_fp16", CudaAttnBackend::FusedFp16},
        {"fused_q4_0", CudaAttnBackend::FusedQ4_0},
        {"fused_q8_0", CudaAttnBackend::FusedQ8_0},
        {"fused_q4_k", CudaAttnBackend::FusedQ4_K},
        {"fused_fp8_e4m3", CudaAttnBackend::FusedFp8E4M3},
        {"fused_fp8_e5m2", CudaAttnBackend::FusedFp8E5M2},
        {"fused_mixed", CudaAttnBackend::FusedMixed},
        {"paged_fp32", CudaAttnBackend::PagedFp32},
        {"paged_fp16", CudaAttnBackend::PagedFp16},
        {"paged_q4_0", CudaAttnBackend::PagedQ4_0},
        {"paged_q8_0", CudaAttnBackend::PagedQ8_0},
        {"paged_fp8_e4m3", CudaAttnBackend::PagedFp8E4M3},
        {"paged_fp8_e5m2", CudaAttnBackend::PagedFp8E5M2},
        {"paged_q4_k", CudaAttnBackend::PagedQ4_K},
        {"paged_mixed", CudaAttnBackend::PagedMixed},
    };
    for (auto& e : table)
        if (std::strcmp(e.name, value) == 0)
            return e.b;
    return CudaAttnBackend::Unsupported;
}

AttentionPath backend_to_path(CudaAttnBackend b, bool is_prefill, bool paged) {
    switch (b) {
    case CudaAttnBackend::Fp32Materialize:
        // Generic FP32 materialize. For a paged cache whose KV type has no
        // dedicated paged policy (e.g. paged Q4_K) the legacy selector falls
        // through to CUDA_FP32_*, and the executor reads paged storage via
        // get_kv_on_device; an FP32 paged cache reaches CUDA_PAGED_FP32_* through
        // the PagedFp32 backend instead. So Fp32Materialize always maps to
        // CUDA_FP32_*.
        return is_prefill ? AttentionPath::CUDA_FP32_PREFILL : AttentionPath::CUDA_FP32_DECODE;
    case CudaAttnBackend::FusedFp16:
        return is_prefill ? AttentionPath::CUDA_FUSED_F16_PREFILL
                          : AttentionPath::CUDA_FUSED_F16_DECODE;
    case CudaAttnBackend::FusedQ4_0:
        return is_prefill ? AttentionPath::CUDA_FUSED_Q4_0_PREFILL
                          : AttentionPath::CUDA_FUSED_Q4_0_DECODE;
    case CudaAttnBackend::FusedQ8_0:
        return is_prefill ? AttentionPath::CUDA_FUSED_Q8_0_PREFILL
                          : AttentionPath::CUDA_FUSED_Q8_0_DECODE;
    case CudaAttnBackend::FusedQ4_K:
        // Decode is served by the fused Q4_K kernel; prefill has no fused Q4_K
        // kernel, so it materializes to FP32 (correct, just not fused).
        return is_prefill ? AttentionPath::CUDA_FP32_PREFILL
                          : AttentionPath::CUDA_FUSED_Q4_K_DECODE;
    case CudaAttnBackend::FusedFp8E4M3:
        return is_prefill ? AttentionPath::CUDA_FUSED_FP8_E4M3_PREFILL
                          : AttentionPath::CUDA_FUSED_FP8_E4M3_DECODE;
    case CudaAttnBackend::FusedFp8E5M2:
        return is_prefill ? AttentionPath::CUDA_FUSED_FP8_E5M2_PREFILL
                          : AttentionPath::CUDA_FUSED_FP8_E5M2_DECODE;
    case CudaAttnBackend::FusedMixed:
        // The contiguous mixed-dtype kernel is decode-shaped but is also what the
        // legacy selector uses for contiguous asymmetric KV prefill (there is no
        // separate FUSED_MIXED_PREFILL enumerator).
        return AttentionPath::CUDA_FUSED_MIXED_DECODE;
    case CudaAttnBackend::PagedFp16:
        return is_prefill ? AttentionPath::CUDA_PAGED_F16_PREFILL
                          : AttentionPath::CUDA_PAGED_F16_DECODE;
    case CudaAttnBackend::PagedFp32:
        return is_prefill ? AttentionPath::CUDA_PAGED_FP32_PREFILL
                          : AttentionPath::CUDA_PAGED_FP32_DECODE;
    case CudaAttnBackend::PagedQ4_0:
        return is_prefill ? AttentionPath::CUDA_PAGED_Q4_0_PREFILL
                          : AttentionPath::CUDA_PAGED_Q4_0_DECODE;
    case CudaAttnBackend::PagedQ8_0:
        return is_prefill ? AttentionPath::CUDA_PAGED_Q8_0_PREFILL
                          : AttentionPath::CUDA_PAGED_Q8_0_DECODE;
    case CudaAttnBackend::PagedFp8E4M3:
        return is_prefill ? AttentionPath::CUDA_PAGED_FP8_E4M3_PREFILL
                          : AttentionPath::CUDA_PAGED_FP8_E4M3_DECODE;
    case CudaAttnBackend::PagedFp8E5M2:
        return is_prefill ? AttentionPath::CUDA_PAGED_FP8_E5M2_PREFILL
                          : AttentionPath::CUDA_PAGED_FP8_E5M2_DECODE;
    case CudaAttnBackend::PagedQ4_K:
        // Decode is served by the paged Q4_K kernel; prefill has no paged Q4_K
        // kernel, so it materializes to FP32 (reads paged storage via
        // get_kv_on_device, identical to the legacy fall-through).
        return is_prefill ? AttentionPath::CUDA_FP32_PREFILL
                          : AttentionPath::CUDA_PAGED_Q4_K_DECODE;
    case CudaAttnBackend::PagedMixed:
        return is_prefill ? AttentionPath::CUDA_PAGED_MIXED_PREFILL
                          : AttentionPath::CUDA_PAGED_MIXED_DECODE;
    case CudaAttnBackend::Unsupported:
    default:
        return AttentionPath::UNSUPPORTED;
    }
}

}  // namespace forge
