#include "forge/attention_selector.h"

#include <stdexcept>

#include <cstdio>

#include "forge/attention_backend.h"
#include "forge/kv_cache_dtype.h"
#include "forge/quant_traits.h"

namespace forge {

AttentionPath choose_attention_path(const AttentionProblem& p) {
    // ---- sinks 兼容性 ----
    // attention-sink 架构 (flint) 的 per-head sink logit 需要 (m=sink, l=1)
    // 的在线 softmax 初始化, 只有物化 FP32 softmax 路径实现了它。提供 sinks 时
    // 直接锁定: CPU → GQA/MHA SDPA; CUDA → FP32 decode/prefill 内核。这里先
    // 抛出 F16/BF16/quantized-KV 路径不支持 sinks 的显式错误, 防止静默丢失。
    if (p.has_sinks && p.device == DeviceType::CUDA) {
        if (p.q_dtype == DataType::FP16 || p.q_dtype == DataType::BF16) {
            throw std::runtime_error(
                "choose_attention_path: attention sinks require an FP32 softmax path, "
                "but the native-FP16/BF16 kernels have no sink support (q dtype="
                + dtype_name(p.q_dtype) + ").");
        }
        return (p.seq_len == 1) ? AttentionPath::CUDA_FP32_DECODE
                                : AttentionPath::CUDA_FP32_PREFILL;
    }

    // ---- CPU paths ----
    if (p.device == DeviceType::CPU) {
        bool is_gqa = (p.num_kv_heads > 0 && p.num_kv_heads < p.num_heads);
        return is_gqa ? AttentionPath::CPU_GQA : AttentionPath::CPU_MHA;
    }

    // ---- CUDA paths ----
    bool is_gqa = (p.num_kv_heads > 0 && p.num_kv_heads < p.num_heads);

    // Non-GQA CUDA: use generic ops path
    if (!is_gqa) {
        return AttentionPath::CUDA_GENERIC_MHA;
    }

    // 6-A-7: native-FP16 QKV (contiguous FP16 tensors, no paged/quantized KV).
    // Locked rule: q FP16 selects the F16 path by seq_len; q FP32 keeps every
    // existing branch below untouched (no dtype-if inside CUDA_FP32_* cases).
    if (p.q_dtype == DataType::FP16) {
        return (p.seq_len == 1) ? AttentionPath::CUDA_F16_DECODE
                                : AttentionPath::CUDA_F16_PREFILL;
    }

    // 6-B-6: native BF16-Q decode (decode-first). q BF16 + seq_len == 1 selects
    // the BF16 path; K/V legitimacy sinks to the executor and op_kernels
    // layers, mirroring the F16 rule above.
    // 6-B-7.0: BF16 prefill unlocked (all-BF16 QKV vectorized kernel) so the
    // E2E closed loop can run prefill natively. K/V legitimacy still sinks
    // downstream (FP32 or BF16 accepted in decode; prefill requires all-BF16).
    if (p.q_dtype == DataType::BF16) {
        return (p.seq_len == 1) ? AttentionPath::CUDA_BF16_DECODE
                                : AttentionPath::CUDA_BF16_PREFILL;
    }

    // ---- GQA, q is FP32: KV backend selection ----
    // Single source of truth: the M5 capability table (attention_backend.cpp).
    // Everything above this point (attention-sink, CPU, non-GQA, native-FP16 /
    // BF16 q) is a structural decision, not a KV-capability decision, and stays
    // here. The table resolves the KV dtype / paged / head_dim combination to a
    // concrete AttentionPath, preserving every legacy branch including the
    // paged-asymmetric hard-error and the asymmetric-materialize warning.
    forge::AttnProblem problem;
    problem.device = p.device;
    problem.q_dtype = p.q_dtype;
    problem.kv_type_k = p.kv_type_k;
    problem.kv_type_v = p.kv_type_v;
    problem.head_dim = p.head_dim;
    problem.is_prefill = (p.seq_len > 1);
    problem.paged = p.paged;

    forge::CudaAttnBackend b = forge::choose_attention_backend(problem);
    if (b == forge::CudaAttnBackend::Unsupported) {
        // Legacy contract: paged asymmetric KV outside the mixed-dtype kernel
        // envelope is a hard configuration error; every other unhandled case
        // materialises to FP32 (the executor reads paged storage via
        // get_kv_on_device, so the CUDA_FP32_* enumerator is correct even when
        // paged is set).
        if (problem.paged && p.has_quantized_kv && p.kv_type_k != p.kv_type_v) {
            const bool hd_ok = p.head_dim == 64 || p.head_dim == 96 || p.head_dim == 128;
            const auto fmt_ok = [](KVCacheDType d) {
                return d == KVCacheDType::Q8_0 || d == KVCacheDType::Q4_0 ||
                       d == KVCacheDType::F16;
            };
            if (!hd_ok) {
                throw std::runtime_error(
                    std::string("asymmetric KV cache (K=") + kv_cache_dtype_name(p.kv_type_k) +
                    ", V=" + kv_cache_dtype_name(p.kv_type_v) +
                    ") with --paged-kv needs a paged mixed-dtype kernel, which covers "
                    "head_dim 64/96/128; this is head_dim " + std::to_string(p.head_dim) + ".");
            }
            if (!fmt_ok(p.kv_type_k) || !fmt_ok(p.kv_type_v)) {
                throw std::runtime_error(
                    std::string("asymmetric KV cache (K=") + kv_cache_dtype_name(p.kv_type_k) +
                    ", V=" + kv_cache_dtype_name(p.kv_type_v) +
                    ") with --paged-kv needs a paged mixed-dtype kernel covering "
                    "{q8_0, q4_0, f16}; one of the types is unsupported.");
            }
        }
        return problem.is_prefill ? AttentionPath::CUDA_FP32_PREFILL
                                  : AttentionPath::CUDA_FP32_DECODE;
    }
    // Preserve the one-time warning for asymmetric contiguous KV that silently
    // materialises to FP32 (legacy contiguous decode branch).
    if (b == forge::CudaAttnBackend::Fp32Materialize && p.has_quantized_kv &&
        p.kv_type_k != p.kv_type_v && !p.paged) {
        static bool warned_mixed = false;
        if (!warned_mixed) {
            warned_mixed = true;
            std::fprintf(stderr,
                         "[Forge WARN] asymmetric KV cache (K=%s, V=%s) with head_dim=%d: no "
                         "fused mixed-dtype kernel for this combination, falling back to FP32 "
                         "materialization. Output is correct; throughput is not optimal.\n",
                         kv_cache_dtype_name(p.kv_type_k), kv_cache_dtype_name(p.kv_type_v),
                         p.head_dim);
        }
    }
    return forge::backend_to_path(b, problem.is_prefill, p.paged);
}

const char* attention_backend_name(AttentionBackend backend) {
    switch (backend) {
    case AttentionBackend::Scalar:
        return "Scalar";
    case AttentionBackend::Vectorized:
        return "Vectorized";
    case AttentionBackend::TensorCore:
        return "TensorCore";
    default:
        return "UNKNOWN";
    }
}

const char* attention_path_name(AttentionPath path) {
    switch (path) {
    case AttentionPath::CPU_MHA:
        return "CPU_MHA";
    case AttentionPath::CPU_GQA:
        return "CPU_GQA";
    case AttentionPath::CUDA_FP32_PREFILL:
        return "CUDA_FP32_PREFILL";
    case AttentionPath::CUDA_FP32_DECODE:
        return "CUDA_FP32_DECODE";
    case AttentionPath::CUDA_F16_PREFILL:
        return "CUDA_F16_PREFILL";
    case AttentionPath::CUDA_F16_DECODE:
        return "CUDA_F16_DECODE";
    case AttentionPath::CUDA_BF16_DECODE:
        return "CUDA_BF16_DECODE";
    case AttentionPath::CUDA_BF16_PREFILL:
        return "CUDA_BF16_PREFILL";
    case AttentionPath::CUDA_GENERIC_MHA:
        return "CUDA_GENERIC_MHA";
    case AttentionPath::CUDA_FUSED_Q4_0_DECODE:
        return "CUDA_FUSED_Q4_0_DECODE";
    case AttentionPath::CUDA_FUSED_F16_DECODE:
        return "CUDA_FUSED_F16_DECODE";
    case AttentionPath::CUDA_FUSED_Q8_0_DECODE:
        return "CUDA_FUSED_Q8_0_DECODE";
    case AttentionPath::CUDA_FUSED_FP8_E4M3_DECODE:
        return "CUDA_FUSED_FP8_E4M3_DECODE";
    case AttentionPath::CUDA_FUSED_FP8_E5M2_DECODE:
        return "CUDA_FUSED_FP8_E5M2_DECODE";
    case AttentionPath::CUDA_FUSED_Q4_K_DECODE:
        return "CUDA_FUSED_Q4_K_DECODE";
    case AttentionPath::CUDA_FUSED_MIXED_DECODE:
        return "CUDA_FUSED_MIXED_DECODE";
    case AttentionPath::CUDA_FUSED_Q4_0_PREFILL:
        return "CUDA_FUSED_Q4_0_PREFILL";
    case AttentionPath::CUDA_FUSED_F16_PREFILL:
        return "CUDA_FUSED_F16_PREFILL";
    case AttentionPath::CUDA_FUSED_Q8_0_PREFILL:
        return "CUDA_FUSED_Q8_0_PREFILL";
    case AttentionPath::CUDA_FUSED_FP8_E4M3_PREFILL:
        return "CUDA_FUSED_FP8_E4M3_PREFILL";
    case AttentionPath::CUDA_FUSED_FP8_E5M2_PREFILL:
        return "CUDA_FUSED_FP8_E5M2_PREFILL";
    case AttentionPath::CUDA_PAGED_FP32_PREFILL:
        return "CUDA_PAGED_FP32_PREFILL";
    case AttentionPath::CUDA_PAGED_Q4_0_PREFILL:
        return "CUDA_PAGED_Q4_0_PREFILL";
    case AttentionPath::CUDA_PAGED_F16_PREFILL:
        return "CUDA_PAGED_F16_PREFILL";
    case AttentionPath::CUDA_PAGED_Q8_0_PREFILL:
        return "CUDA_PAGED_Q8_0_PREFILL";
    case AttentionPath::CUDA_PAGED_FP8_E4M3_PREFILL:
        return "CUDA_PAGED_FP8_E4M3_PREFILL";
    case AttentionPath::CUDA_PAGED_FP8_E5M2_PREFILL:
        return "CUDA_PAGED_FP8_E5M2_PREFILL";
    case AttentionPath::CUDA_PAGED_Q4_0_DECODE:
        return "CUDA_PAGED_Q4_0_DECODE";
    case AttentionPath::CUDA_PAGED_F16_DECODE:
        return "CUDA_PAGED_F16_DECODE";
    case AttentionPath::CUDA_PAGED_Q8_0_DECODE:
        return "CUDA_PAGED_Q8_0_DECODE";
    case AttentionPath::CUDA_PAGED_FP32_DECODE:
        return "CUDA_PAGED_FP32_DECODE";
    case AttentionPath::CUDA_PAGED_FP8_E4M3_DECODE:
        return "CUDA_PAGED_FP8_E4M3_DECODE";
    case AttentionPath::CUDA_PAGED_FP8_E5M2_DECODE:
        return "CUDA_PAGED_FP8_E5M2_DECODE";
    case AttentionPath::CUDA_PAGED_Q4_K_DECODE:
        return "CUDA_PAGED_Q4_K_DECODE";
    case AttentionPath::CUDA_PAGED_MIXED_DECODE:
        return "CUDA_PAGED_MIXED_DECODE";
    case AttentionPath::CUDA_PAGED_MIXED_PREFILL:
        return "CUDA_PAGED_MIXED_PREFILL";
    case AttentionPath::UNSUPPORTED:
        return "UNSUPPORTED";
    default:
        return "UNKNOWN";
    }
}

}  // namespace forge
