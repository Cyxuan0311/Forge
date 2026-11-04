#include "forge/attention_selector.h"

#include <stdexcept>

#include <cstdio>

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

    // GQA decode (seq_len == 1): prefer fused quantized KV if available
    if (p.seq_len == 1) {
        // Paged KV cache (Phase 4): traverse the page table directly.
        // Quantized paged KV has a dedicated decode kernel. FP32 paged also has
        // a dedicated decode kernel now (materialization is not an option: the
        // CUDA paged storage cannot materialize rows — read_key* return null by
        // design — and routing to the paged prefill kernel ran decode-shaped
        // work through a q_len-tiled kernel, ~2x slower at long context).
        if (p.paged && p.has_quantized_kv && p.kv_type_k == p.kv_type_v) {
            switch (p.kv_type_k) {
            case KVCacheDType::Q4_0:
                return AttentionPath::CUDA_PAGED_Q4_0_DECODE;
            case KVCacheDType::F16:
                return AttentionPath::CUDA_PAGED_F16_DECODE;
            case KVCacheDType::Q8_0:
                return AttentionPath::CUDA_PAGED_Q8_0_DECODE;
            case KVCacheDType::FP8_E4M3:
                return AttentionPath::CUDA_PAGED_FP8_E4M3_DECODE;
            case KVCacheDType::FP8_E5M2:
                return AttentionPath::CUDA_PAGED_FP8_E5M2_DECODE;
            case KVCacheDType::FP32:
                return AttentionPath::CUDA_PAGED_FP32_DECODE;
            default:
                break;  // Unsupported symmetric type → FP32 fallback
            }
        }
        // Asymmetric K/V (-ctk/-ctv). The mixed kernel is templated on the pair,
        // so it handles the symmetric cases too -- but the symmetric ones keep
        // their existing dedicated paths so a refactor here cannot perturb the
        // well-tuned f16 / q8_0 / q4_0 decode throughput.
        if (p.paged && p.has_quantized_kv && p.kv_type_k != p.kv_type_v) {
            // Asymmetric K/V on paged storage. The contiguous mixed kernel must
            // NOT be used here: it would be handed the per-layer page POINTER
            // TABLE where it expects KV data, which is what segfaulted this
            // configuration 3 times out of 3 before the paged mixed kernel
            // existed. The paged mixed kernel resolves rows through the page
            // table and templates K and V independently.
            const bool hd_ok = p.head_dim == 64 || p.head_dim == 96 || p.head_dim == 128;
            const auto fmt = [](KVCacheDType d) {
                switch (d) {
                case KVCacheDType::Q8_0: return 0;
                case KVCacheDType::Q4_0: return 1;
                case KVCacheDType::F16:  return 2;
                default: return -1;
                }
            };
            if (hd_ok && fmt(p.kv_type_k) >= 0 && fmt(p.kv_type_v) >= 0)
                return AttentionPath::CUDA_PAGED_MIXED_DECODE;
            throw std::runtime_error(
                std::string("asymmetric KV cache (K=") + kv_cache_dtype_name(p.kv_type_k) +
                ", V=" + kv_cache_dtype_name(p.kv_type_v) +
                ") with --paged-kv needs a paged mixed-dtype kernel, which covers "
                "head_dim 64/96/128 over {q8_0, q4_0, f16}; this is head_dim " +
                std::to_string(p.head_dim) + ".");
        }
        if (p.has_quantized_kv && p.kv_type_k != p.kv_type_v) {
            const auto fmt = [](KVCacheDType d) {
                switch (d) {
                case KVCacheDType::Q8_0: return 0;
                case KVCacheDType::Q4_0: return 1;
                case KVCacheDType::F16:  return 2;
                default: return -1;
                }
            };
            // The kernel covers head_dim 64/96/128 and the {q8_0,q4_0,f16}
            // formats; anything else must fall through to materialisation.
            const bool hd_ok = p.head_dim == 64 || p.head_dim == 96 || p.head_dim == 128;
            if (hd_ok && fmt(p.kv_type_k) >= 0 && fmt(p.kv_type_v) >= 0) {
                return AttentionPath::CUDA_FUSED_MIXED_DECODE;
            }
        }
        if (p.has_quantized_kv && p.kv_type_k == p.kv_type_v) {
            switch (p.kv_type_k) {
            case KVCacheDType::Q4_0:
                return AttentionPath::CUDA_FUSED_Q4_0_DECODE;
            case KVCacheDType::F16:
                return AttentionPath::CUDA_FUSED_F16_DECODE;
            case KVCacheDType::Q8_0:
                return AttentionPath::CUDA_FUSED_Q8_0_DECODE;
            case KVCacheDType::FP8_E4M3:
                return AttentionPath::CUDA_FUSED_FP8_E4M3_DECODE;
            case KVCacheDType::FP8_E5M2:
                return AttentionPath::CUDA_FUSED_FP8_E5M2_DECODE;
            default:
                break;  // Unsupported symmetric type → FP32 fallback
            }
        }
        // FP32, or an ASYMMETRIC K/V pair.
        //
        // Every fused quantized kernel is monomorphic: it takes one q_row_size
        // and hard-codes one block layout for both K and V, so a mixed pair has
        // no fused path and materializes the filled rows to FP32 instead. That
        // is correct -- dequantize_layer() only re-materializes rows
        // [dequantized_filled, filled) -- but it costs memory traffic and it
        // measured noticeably variable (21.2-26.1 tok/s across runs where the
        // symmetric q8_0/q8_0 path held 22.7-22.9), so it must not read as a
        // silent no-op. Log it once per process; the mixed-dtype fused kernels
        // are the follow-up that removes this branch.
        if (p.has_quantized_kv && p.kv_type_k != p.kv_type_v) {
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
        return AttentionPath::CUDA_FP32_DECODE;
    }

    // GQA prefill (seq_len > 1): prefer the fused quantized prefill kernel when
    // the KV cache holds a symmetric quantized type we have a policy for.
    // Paged KV resolves rows through the page table (no materialization).
    // Asymmetric K/V on paged storage, prefill. This must sit OUTSIDE the
    // symmetric guard below, which by construction cannot match when the two
    // dtypes differ.
    if (p.paged && p.has_quantized_kv && p.kv_type_k != p.kv_type_v) {
        if (p.head_dim == 64 || p.head_dim == 96 || p.head_dim == 128)
            return AttentionPath::CUDA_PAGED_MIXED_PREFILL;
        throw std::runtime_error(
            std::string("asymmetric KV cache (K=") + kv_cache_dtype_name(p.kv_type_k) +
            ", V=" + kv_cache_dtype_name(p.kv_type_v) +
            ") with --paged-kv (prefill) needs a paged mixed-dtype kernel covering "
            "head_dim 64/96/128; this is head_dim " + std::to_string(p.head_dim) + ".");
    }
    if (p.has_quantized_kv && p.kv_type_k == p.kv_type_v) {
        if (p.paged) {
            switch (p.kv_type_k) {
            case KVCacheDType::FP32:
                return AttentionPath::CUDA_PAGED_FP32_PREFILL;
            case KVCacheDType::Q4_0:
                return AttentionPath::CUDA_PAGED_Q4_0_PREFILL;
            case KVCacheDType::F16:
                return AttentionPath::CUDA_PAGED_F16_PREFILL;
            case KVCacheDType::Q8_0:
                return AttentionPath::CUDA_PAGED_Q8_0_PREFILL;
            case KVCacheDType::FP8_E4M3:
                return AttentionPath::CUDA_PAGED_FP8_E4M3_PREFILL;
            case KVCacheDType::FP8_E5M2:
                return AttentionPath::CUDA_PAGED_FP8_E5M2_PREFILL;
            default:
                break;  // Q4_K → FP32 materialize prefill
            }
        } else {
            switch (p.kv_type_k) {
            case KVCacheDType::Q4_0:
                return AttentionPath::CUDA_FUSED_Q4_0_PREFILL;
            case KVCacheDType::F16:
                return AttentionPath::CUDA_FUSED_F16_PREFILL;
            case KVCacheDType::Q8_0:
                return AttentionPath::CUDA_FUSED_Q8_0_PREFILL;
            case KVCacheDType::FP8_E4M3:
                return AttentionPath::CUDA_FUSED_FP8_E4M3_PREFILL;
            case KVCacheDType::FP8_E5M2:
                return AttentionPath::CUDA_FUSED_FP8_E5M2_PREFILL;
            default:
                break;  // FP32/Q4_K → FP32 materialize prefill
            }
        }
    }
    return AttentionPath::CUDA_FP32_PREFILL;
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
    case AttentionPath::UNSUPPORTED:
        return "UNSUPPORTED";
    default:
        return "UNKNOWN";
    }
}

}  // namespace forge
