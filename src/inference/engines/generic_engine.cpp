#include "forge/engines/generic_engine.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <vector>

#ifdef USE_CUDA
#    include <cuda_runtime.h>
#    include "../../operators/cuda/cuda_gemv.h"
#endif

#include "cpu/common/thread_pool.h"
#include "cpu/simd.h"
#include "forge/cuda_kernels.h"
#include "forge/cuda_mem_pool.h"
#include "forge/inference/graph/batch_graph_hooks.h"
#include "forge/inference/layers/attn_rot_executor.h"
#include "forge/inference/layers/paged_decode_batch.h"
#include "forge/inference/layers/yarn_rope.h"
#include "forge/inference/tensor_device_utils.h"
#include "forge/inference_batch.h"
#include "forge/kv_storage.h"
#include "forge/logger.h"
#include "forge/model.h"
#include "forge/operators.h"
#include "forge/perf_profiler.h"
#include "forge/quant_traits.h"

namespace {

// Optional config field: some branches add an output logit scale, HEAD does
// not. Keep this optimization independent of that uncommitted config change.
template <typename C>
auto output_logit_scale_of(const C& cfg, int) -> decltype(cfg.f_output_logit_scale) {
    return cfg.f_output_logit_scale;
}
template <typename C>
float output_logit_scale_of(const C&, long) {
    return 1.0f;
}

}  // namespace

namespace forge {

namespace {
#ifdef USE_CUDA
// Fused prefill helpers (CUDA Q4_0 INT8-MMQ paths). All of them require
// seq_len > 1 (prefill), CUDA FP32 activations and plain RMSNorm rows; any
// mismatch falls back to the generic layer path. Each fused stage has its own
// opt-out env var for A/B.
bool fp32_cuda_tensor(const TensorPtr& t) {
    return t && t->dtype() == DataType::FP32 && t->device() == DeviceType::CUDA;
}

bool q4_0_cuda_tensor(const TensorPtr& t) {
    return t && t->dtype() == DataType::Q4_0 && t->device() == DeviceType::CUDA;
}

bool prefill_mmq_path_enabled(const char* opt_out_env) {
    if (opt_out_env && std::getenv(opt_out_env))
        return false;
    if (std::getenv("FORGE_NO_AMPERE_MMQ"))
        return false;
    if (const char* path = std::getenv("FORGE_MATMUL_PATH"); path && std::strcmp(path, "tc") == 0)
        return false;
    if (const char* ftc = std::getenv("FORGE_FORCE_TC"); ftc && ftc[0] == '1')
        return false;
    return true;
}

bool can_fuse_attn_norm_qkv_rope(const ModelConfig& cfg, const LayerWeights& lw,
                                 const TensorPtr& hidden, int seq_len, int layer_idx,
                                 bool batch_decode, bool rope_k_quant, DeviceType dev) {
    if (dev != DeviceType::CUDA || seq_len <= 1 || batch_decode || rope_k_quant)
        return false;
    if (!prefill_mmq_path_enabled("FORGE_NO_FUSED_PREFILL_QKV"))
        return false;
    if (!fp32_cuda_tensor(hidden) || hidden->shape().size() != 2)
        return false;
    if (cfg.norm_type != NormType::RMSNorm || cfg.use_qk_norm || cfg.has_post_attention_norm ||
        cfg.has_attn_output_gate || cfg.use_parallel_residual)
        return false;
    const int head_dim = cfg.head_dim;
    const int num_heads = cfg.num_heads;
    const int num_kv_heads = cfg.num_kv_heads;
    if (head_dim <= 0 || head_dim > 128 || 128 % head_dim != 0 || num_heads <= 0 ||
        num_kv_heads <= 0)
        return false;
    if (cfg.has_rope(layer_idx)) {
        if (cfg.use_mrope || cfg.rope_yarn_enabled || cfg.rope_scaling_factor != 1.0f ||
            cfg.rope_q_scale > 0.0f)
            return false;
        if (cfg.rope_type != RopeType::Standard && cfg.rope_type != RopeType::NeoX)
            return false;
        if (cfg.arch_type == "nanbeige")
            return false;
        if (cfg.rope_dimension_count > 0 && cfg.rope_dimension_count != head_dim)
            return false;
    }
    auto nw = lw.attn_norm();
    auto wq = lw.wq(), wk = lw.wk(), wv = lw.wv();
    if (!fp32_cuda_tensor(nw) || !q4_0_cuda_tensor(wq) || !q4_0_cuda_tensor(wk) ||
        !q4_0_cuda_tensor(wv))
        return false;
    if (wq->shape().size() != 2 || wk->shape().size() != 2 || wv->shape().size() != 2)
        return false;
    const int K = static_cast<int>(hidden->shape()[1]);
    const int Nq = static_cast<int>(wq->shape()[0]);
    const int Nk = static_cast<int>(wk->shape()[0]);
    const int Nv = static_cast<int>(wv->shape()[0]);
    if (wq->shape()[1] != K || wk->shape()[1] != K || wv->shape()[1] != K)
        return false;
    if (static_cast<int>(nw->numel()) != K)
        return false;
    if (Nq != num_heads * head_dim || Nk != num_kv_heads * head_dim || Nv != Nk)
        return false;
    if (K <= 0 || K % 128 != 0 || Nq % 128 != 0 || Nk % 128 != 0 || Nv % 128 != 0)
        return false;
    const bool has_bias = (lw.bq() && lw.bq()->numel() > 0);
    auto bias_ok = [&](const TensorPtr& b, int N) {
        if (!has_bias || !b || b->numel() == 0)
            return true;
        return fp32_cuda_tensor(b) && static_cast<int>(b->numel()) == N;
    };
    if (!bias_ok(lw.bq(), Nq) || !bias_ok(lw.bk(), Nk) || !bias_ok(lw.bv(), Nv))
        return false;
    return cuda::mmq_q4_0_ampere_supported(K);
}

bool can_fuse_prefill_mmq_residual(const TensorPtr& weight, const TensorPtr& x,
                                   const TensorPtr& residual, int seq_len, DeviceType dev) {
    if (dev != DeviceType::CUDA || seq_len <= 1)
        return false;
    if (!prefill_mmq_path_enabled("FORGE_NO_FUSED_PREFILL_RESIDUAL"))
        return false;
    if (!q4_0_cuda_tensor(weight) || !fp32_cuda_tensor(x) || !fp32_cuda_tensor(residual))
        return false;
    if (weight->shape().size() != 2 || x->shape().size() != 2 || residual->shape().size() != 2)
        return false;
    const int M = static_cast<int>(x->shape()[0]);
    const int K = static_cast<int>(x->shape()[1]);
    const int N = static_cast<int>(weight->shape()[0]);
    if (static_cast<int>(weight->shape()[1]) != K || K <= 0 || K % 128 != 0 || M != seq_len)
        return false;
    if (N <= 0 || N % 4 != 0)
        return false;
    if (static_cast<int>(residual->shape()[0]) != M ||
        static_cast<int>(residual->shape()[1]) != N)
        return false;
    return cuda::mmq_q4_0_ampere_supported(K);
}

bool can_fuse_prefill_ffn(const ModelConfig& cfg, const LayerWeights& lw,
                          const TensorPtr& hidden_after_attn, int seq_len, DeviceType dev) {
    if (dev != DeviceType::CUDA || seq_len <= 1)
        return false;
    if (!prefill_mmq_path_enabled("FORGE_NO_FUSED_PREFILL_FFN"))
        return false;
    if (cfg.ffn_type != FFNType::SiLUGated || cfg.norm_type != NormType::RMSNorm ||
        cfg.has_post_ffn_norm || lw.post_ffn_norm())
        return false;
    if (std::getenv("FORGE_FFN_FP16_ACC"))
        return false;
    if (!fp32_cuda_tensor(hidden_after_attn) || hidden_after_attn->shape().size() != 2 ||
        static_cast<int>(hidden_after_attn->shape()[0]) != seq_len)
        return false;
    auto nw = lw.ffn_norm();
    auto w1 = lw.w1(), w2 = lw.w2(), w3 = lw.w3();
    if (!fp32_cuda_tensor(nw) || !q4_0_cuda_tensor(w1) || !q4_0_cuda_tensor(w2) ||
        !q4_0_cuda_tensor(w3))
        return false;
    if (w1->shape().size() != 2 || w2->shape().size() != 2 || w3->shape().size() != 2)
        return false;
    const int K = static_cast<int>(hidden_after_attn->shape()[1]);
    const int N = static_cast<int>(w1->shape()[0]);
    if (static_cast<int>(nw->numel()) != K || K <= 0 || K % 128 != 0)
        return false;
    if (w1->shape()[1] != K || static_cast<int>(w3->shape()[0]) != N ||
        static_cast<int>(w3->shape()[1]) != K)
        return false;
    if (static_cast<int>(w2->shape()[1]) != N || static_cast<int>(w2->shape()[0]) != K)
        return false;
    if (N <= 0 || N % 128 != 0 || N != cfg.intermediate_dim)
        return false;
    return cuda::mmq_q4_0_ampere_supported(K) && cuda::mmq_q4_0_ampere_supported(N);
}
#endif
}  // namespace

#ifdef USE_CUDA
namespace cuda {
// Fused Q4_0 prefill entry points (src/operators/cuda/mmq/launch_ampere_q4_0.cu).
bool launch_qkv_rope_norm_q4_0_ampere(const float* A, const float* norm_w, float eps,
                                      const void* Wq, const void* Wk, const void* Wv,
                                      const float* bq, const float* bk, const float* bv,
                                      float* Q, float* K, float* V, int M, int K_dim, int Nq,
                                      int Nk, int Nv, int head_dim, int64_t rope_pos,
                                      float rope_theta, bool apply_rope, cudaStream_t stream);
bool launch_ffn_up_fused_norm_q4_0_ampere(const float* A, const float* norm_w, float eps,
                                          const void* W1, const void* W3, float* out, int M, int K,
                                          int N, cudaStream_t stream);
bool launch_mmq_q4_0_ampere_residual(const float* A, const void* W, const float* residual,
                                     float* C, int M, int K, int N, cudaStream_t stream);
}  // namespace cuda
#endif

GenericEngine::GenericEngine(Model& model, InferenceContext& ctx)
    : TransformerEngine(model, ctx),
      attention_executor_(kv_cache_, kv_memory_ ? &kv_memory_->storage() : nullptr) {
    if (!init_weights()) {
        throw std::runtime_error("GenericEngine: failed to initialize weights");
    }
}

bool GenericEngine::init_weights() {
    if (!weights_.init(model_.weights(), model_.config())) {
        return false;
    }
    // Load proportional RoPE frequency factors if present
    const auto& cfg = model_.config();
    if (cfg.rope_type == RopeType::Proportional) {
        auto rope_freqs = model_.weights().get("rope_freqs");
        if (!rope_freqs) {
            for (int i = 0; i < cfg.num_layers; ++i) {
                rope_freqs = weights_.layers[i].rope_freqs();
                if (rope_freqs)
                    break;
            }
        }
        if (!rope_freqs && cfg.rope_yarn_enabled) {
            // Mistral3-style YaRN GGUFs carry only scalar scaling metadata (no
            // rope_freqs tensor). build_yarn_freq_table returns the multiplier
            // s (theta = pos * inv_freq * s); the Proportional kernel divides by
            // the factor, so store the reciprocal.
            const int dim = cfg.rope_dimension_count > 0 ? cfg.rope_dimension_count : cfg.head_dim;
            std::vector<float> s;
            float mscale = 1.0f;
            if (build_yarn_freq_table(cfg, dim, s, mscale)) {
                auto pairs = yarn_pair_table(s);
                for (float& v : pairs)
                    v = (v != 0.0f) ? 1.0f / v : 1.0f;
                rope_freqs = std::make_shared<Tensor>(
                    DataType::FP32, std::vector<int64_t>{static_cast<int64_t>(pairs.size())},
                    DeviceType::CPU);
                std::memcpy(rope_freqs->data(), pairs.data(), pairs.size() * sizeof(float));
                synth_rope_freqs_ = rope_freqs;  // shared with the batch rope path
                LOG_INFO("proportional rope: synthesized YaRN factor table (dim " +
                         std::to_string(dim) + ", pairs " + std::to_string(pairs.size()) + ")");
            }
        }
        if (rope_freqs && is_quantized_type(rope_freqs->dtype())) {
            rope_freqs = ops::dequantize_weight(rope_freqs);
        }
        rope_executor_.set_rope_freqs(rope_freqs);
    }
    return true;
}

// ============================================================================
// forward_request() — override to handle embedding scaling and logit softcapping
// ============================================================================

TensorPtr GenericEngine::forward_request(const ForwardRequest& req) {
    const auto& cfg = model_.config();

    // Decode path: use fewer threads (memory-bandwidth bound)
    forge::cpu::set_num_threads(ctx_.params().n_threads);

    init_kv_cache(cfg);

    // Phase 4-C: this engine flushes deferred paged row writes at the end of
    // every forward, so decode K/V rows may hop to the host asynchronously
    // (one stream sync per step) instead of one pipeline-draining D2H per
    // layer. Other engines keep the synchronous write path by default.
    if (kv_memory_)
        kv_memory_->storage().set_defer_device_writes(true);

    DeviceType first_dev = layer_device(0);

    TensorPtr hidden;
    if (req.input_embeddings) {
        // Hidden-state entry (multimodal prefill): the caller already built the
        // full [nt, H] matrix (token embeddings with the vision features
        // spliced in). Skip the embedding lookup — req.input_ids is null here.
        hidden = req.input_embeddings;
        if (hidden->device() != first_dev)
            hidden = transfer_hidden(hidden, first_dev);
    } else {
        auto token_emb = model_.weights().get("token_embedding");
        // The embedding table is not necessarily on the first layer's device:
        // --no-offload-embedding keeps it on the host during partial offload, and
        // the CPU branch dereferences the indices directly. Stage them on the
        // table's device, then move the [nt, H] result to the first layer.
        DeviceType emb_dev = token_emb ? token_emb->device() : first_dev;
        auto ids_on_dev = transfer_hidden(req.input_ids, emb_dev);

        {
            PERF_SCOPE("forward/embedding");
            hidden = ops::embedding(token_emb, ids_on_dev, weights_.token_embedding_fp32);
        }
        if (hidden->device() != first_dev)
            hidden = transfer_hidden(hidden, first_dev);

        // Embedding scaling (Gemma/Gemma2/Gemma4: hidden *= sqrt(n_embd)) —
        // token-embedding property, so it must not touch spliced vision rows.
        if (plan_.use_embedding_scale) {
            PERF_SCOPE("forward/emb_scale");
            float scale = std::sqrt(static_cast<float>(cfg.hidden_dim));
            bool was_cuda = (hidden->device() == DeviceType::CUDA);
            if (was_cuda) {
                auto hidden_cpu =
                    std::make_shared<Tensor>(DataType::FP32, hidden->shape(), DeviceType::CPU);
                hidden_cpu->copy_from(*hidden);
                hidden = hidden_cpu;
            }
            int n = static_cast<int>(hidden->numel());
            float* data = static_cast<float*>(hidden->data());
            for (int i = 0; i < n; ++i) {
                data[i] *= scale;
            }
            if (was_cuda) {
                auto hidden_back =
                    std::make_shared<Tensor>(DataType::FP32, hidden->shape(), DeviceType::CUDA);
                hidden_back->copy_from(*hidden);
                hidden = hidden_back;
            }
        }
    }

    // muse-glimmer: weightless RMSNorm over the embedding rows before the first
    // block (llama.cpp: build_norm(inpL, nullptr, ...)). This engine overrides
    // TransformerEngine::forward_request, so the base-class hook never runs here.
    if (cfg.normalize_token_embeddings && hidden)
        hidden = ops::rms_norm(hidden, nullptr, cfg.rms_norm_eps);

    auto logits = forward_layers(hidden, req);

    // Phase 4-C: land deferred decode K/V rows in their pages before anything
    // reads the logical length — one cudaStreamSynchronize per step instead of
    // one pipeline-draining D2H per layer.
    if (kv_memory_)
        kv_memory_->storage().flush_pending_writes();

    // Logit scale (muse-glimmer) then softcapping (Gemma2/Gemma4).
    const float output_scale = output_logit_scale_of(cfg, 0);
    const bool need_scale = output_scale != 1.0f;
    const bool has_cap = cfg.f_final_logit_softcapping > 0.0f;
    const bool fast_softcap = std::getenv("FORGE_NO_FUSED_LOGIT_SOFTCAP") == nullptr;
    if ((need_scale || has_cap) && logits && fast_softcap) {
        PERF_SCOPE("forward/logit_softcap");
        const int vocab = static_cast<int>(logits->shape().back());
        const int n = static_cast<int>(logits->numel());
        const float cap = has_cap ? cfg.f_final_logit_softcapping : 1.0f;
        float* data = static_cast<float*>(logits->data());
        if (logits->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
            // Softcap and scale stay on device: no D2H/H2D round trip.
            for (int off = 0; off < n; off += vocab) {
                cuda::launch_logit_softcap(data + off, cap, has_cap, nullptr, 0, vocab, 0,
                                           output_scale);
            }
#endif
        } else {
#if defined(FORGE_ARCH_X86) && defined(USE_AVX2)
            cpu::logit_softcap_inplace_avx2(data, n, output_scale, cap, has_cap);
#else
            for (int i = 0; i < n; ++i) {
                float v = data[i] * output_scale;
                data[i] = has_cap ? std::tanh(v / cap) * cap : v;
            }
#endif
        }
    } else if ((need_scale || has_cap) && logits) {
        // A/B reference path: keep the original host round-trip semantics.
        PERF_SCOPE("forward/logit_softcap");
        DeviceType logits_dev = logits->device();
        if (logits_dev == DeviceType::CUDA) {
            auto logits_cpu =
                std::make_shared<Tensor>(DataType::FP32, logits->shape(), DeviceType::CPU);
            logits_cpu->copy_from(*logits);
            logits = logits_cpu;
        }
        const int n = static_cast<int>(logits->numel());
        float* data = static_cast<float*>(logits->data());
        for (int i = 0; i < n; ++i) {
            float v = need_scale ? data[i] * output_scale : data[i];
            data[i] = has_cap ? std::tanh(v / cfg.f_final_logit_softcapping) *
                                    cfg.f_final_logit_softcapping
                              : v;
        }
        if (logits_dev == DeviceType::CUDA) {
            auto logits_back =
                std::make_shared<Tensor>(DataType::FP32, logits->shape(), DeviceType::CUDA);
            logits_back->copy_from(*logits);
            logits = logits_back;
        }
    }

    return logits;
}

// ============================================================================
// forward_batch() — 批量 decode 走 flat 批式路径, 其余保持基类行为
// ============================================================================

bool GenericEngine::batch_decode_supported(const ModelConfig& cfg) const {
    // 批式 RoPE 内核(launch_rope_gemma4_gqa_rows, q_scale=1)只覆盖 NeoX 数学
    // (Proportional 经 freq_factors 缩放频率, 数学相同); SWA 需要 per-query
    // 窗口(kv_start 段), MoE/sinks/qk-norm/LayerNorm/embedding scale 各有
    // 未批式化的算子 —— 这些模型保持基类逐序列路径, 不影响默认行为。
    if (cfg.rope_type != RopeType::NeoX && cfg.rope_type != RopeType::Proportional)
        return false;
    if (cfg.n_swa > 0)
        return false;
    if (cfg.n_expert > 0 || cfg.n_routed_experts > 0)
        return false;
    if (cfg.has_attn_sinks)
        return false;
    if (cfg.use_qk_norm)
        return false;
    if (cfg.norm_type != NormType::RMSNorm)
        return false;
    // 0 = 字段未设置(llama 系解析器不写该字段, 语义即全部层有自有 KV);
    // 非 0 时必须覆盖全部层(gemma4 类部分共享布局不进批式路径)。
    if (cfg.n_layer_kv_from_start != 0 && cfg.n_layer_kv_from_start < cfg.num_layers)
        return false;
    // embedding scale(gemma 家族)在 forward_request 里做, 批式路径绕过了它;
    // 支持它很简单但当前无目标模型, 先门控掉。
    if (plan_.use_embedding_scale)
        return false;
    return true;
}

// ============================================================================
// 批式 decode 差异点 —— 门控/入口/flat/图钩子骨架全部由 TransformerEngine
// 公共路径 + CommonBatchGraphHooks 负责, 这里只保留 llama 系的差异点。
// ============================================================================

// 捕获安全 gate: Hadamard 旋转未批式化; Proportional 频率因子需预热设备
// 副本(捕获区内不得有 pageable H2D)。
bool GenericEngine::batch_graph_extra_gates(const InferenceBatch& batch) const {
    (void)batch;
    if (rope_k_quant())  // Hadamard 旋转未批式化
        return false;
    const auto& cfg = model_.config();
    // Proportional 频率因子: 预热设备副本。
    if (cfg.rope_type == RopeType::Proportional && !batch_rope_freq_factors(cfg))
        return false;
    return true;
}

// head: RMSNorm + lm_head + GPU logit 后处理; 两路(flat/region)都回填
// last_hidden_(与解耦前一致)。
TensorPtr GenericEngine::batch_graph_head(TensorPtr h, const ModelConfig& cfg,
                                          bool /*set_last_hidden*/) {
    if (weights_.output_norm && h->device() != weights_.output_norm->device())
        h = transfer_hidden(h, DeviceTarget(weights_.output_norm->device()));
    h = ops::rms_norm(h, weights_.output_norm, cfg.rms_norm_eps);
    last_hidden_ = h;
    TensorPtr output_weight = weights_.output_weight;
    if (!output_weight && cfg.tie_embeddings)
        output_weight = weights_.token_embedding;
    if (output_weight)
        h = transfer_hidden(h, DeviceTarget(output_weight->device()));
    TensorPtr logits = ops::matmul_transB(h, output_weight);
    apply_batch_logit_postprocess(logits, cfg);
    return logits;
}

const float* GenericEngine::batch_rope_freq_factors(const ModelConfig& cfg) const {
    if (cfg.rope_type != RopeType::Proportional)
        return nullptr;
    if (batch_freq_gpu_)
        return static_cast<const float*>(batch_freq_gpu_->data());
    // 与 init_weights 同源的解析(rope_freqs 全局张量, 退回逐层)。
    auto rope_freqs = model_.weights().get("rope_freqs");
    if (!rope_freqs) {
        for (int i = 0; i < cfg.num_layers; ++i) {
            rope_freqs = weights_.layers[i].rope_freqs();
            if (rope_freqs)
                break;
        }
    }
    if (!rope_freqs)
        rope_freqs = synth_rope_freqs_;  // YaRN table synthesized in init_weights
    if (!rope_freqs)
        return nullptr;
    if (is_quantized_type(rope_freqs->dtype()))
        rope_freqs = ops::dequantize_weight(rope_freqs);
    if (rope_freqs->device() != DeviceType::CUDA) {
        // 惰性上传一份设备副本; usable() 在图路径首步前调用本函数完成预热,
        // 捕获区内只读常量指针。
        auto gpu = std::make_shared<Tensor>(DataType::FP32, rope_freqs->shape(), DeviceType::CUDA);
        gpu->copy_from(*rope_freqs);
        batch_freq_gpu_ = gpu;
    } else {
        batch_freq_gpu_ = rope_freqs;
    }
    return static_cast<const float*>(batch_freq_gpu_->data());
}

void GenericEngine::apply_batch_logit_postprocess(TensorPtr& logits, const ModelConfig& cfg) {
    const float cap = cfg.f_final_logit_softcapping;
    const bool has_softcap = cap > 0.0f;
    const bool has_suppress = !cfg.suppress_tokens.empty();
    const float scale = cfg.f_output_logit_scale;
    const bool has_scale = scale != 1.0f;
    if (!has_softcap && !has_suppress && !has_scale)
        return;
    const int vocab_size = static_cast<int>(logits->shape().back());
#ifdef USE_CUDA
    if (logits->device() == DeviceType::CUDA) {
        if (has_scale)
            cuda::launch_scale(static_cast<float*>(logits->data()), scale,
                               static_cast<int>(logits->numel()), 0);
        if (!has_softcap && !has_suppress)
            return;
        const int* d_suppress = nullptr;
        int n_suppress = 0;
        if (has_suppress) {
            if (!suppress_tokens_gpu_) {
                auto cpu_tokens = std::make_shared<Tensor>(
                    DataType::INT32,
                    std::vector<int64_t>{static_cast<int64_t>(cfg.suppress_tokens.size())},
                    DeviceType::CPU);
                int* cpu_data = static_cast<int*>(cpu_tokens->data());
                for (size_t i = 0; i < cfg.suppress_tokens.size(); ++i)
                    cpu_data[i] = cfg.suppress_tokens[i];
                suppress_tokens_gpu_ = std::make_shared<Tensor>(
                    DataType::INT32,
                    std::vector<int64_t>{static_cast<int64_t>(cfg.suppress_tokens.size())},
                    DeviceType::CUDA);
                suppress_tokens_gpu_->copy_from(*cpu_tokens);
            }
            n_suppress = static_cast<int>(cfg.suppress_tokens.size());
            d_suppress = static_cast<const int*>(suppress_tokens_gpu_->data());
        }
        cuda::launch_logit_softcap(static_cast<float*>(logits->data()), cap, has_softcap,
                                   d_suppress, n_suppress, vocab_size);
        return;
    }
#endif
    // CPU 路径: 与 forward_request 的 softcap/suppress 语义逐位一致。
    logits = ensure_cpu(logits);
    float* data = static_cast<float*>(logits->data());
    const int num_rows = static_cast<int>(logits->numel()) / vocab_size;
    if (has_softcap || has_scale) {
        for (int i = 0; i < num_rows * vocab_size; ++i) {
            float v = has_scale ? data[i] * scale : data[i];
            data[i] = has_softcap ? std::tanh(v / cap) * cap : v;
        }
    }
    for (int tok_id : cfg.suppress_tokens) {
        if (tok_id >= 0 && tok_id < vocab_size) {
            for (int r = 0; r < num_rows; ++r)
                data[static_cast<size_t>(r) * vocab_size + tok_id] = -INFINITY;
        }
    }
}

// ============================================================================
// forward_layer — orchestration only; operators live in inference/layers/*
// ============================================================================

TensorPtr GenericEngine::forward_layer(const TensorPtr& hidden, const LayerExecutionContext& lctx) {
    const auto& cfg = lctx.config;
    const int layer_idx = lctx.layer_idx;
    const int seq_len = lctx.seq_len();
    const int64_t start_pos = lctx.start_pos();
    const int64_t rope_pos = lctx.rope_pos();
    const DeviceType dev = lctx.device.type;
    int num_heads = cfg.num_heads;
    int num_kv_heads = cfg.num_kv_heads;
    int head_dim = cfg.head_dim;
    const auto& lw = lctx.weights;

    // Determine norm type and epsilon
    NormType norm_type = cfg.norm_type;
    float eps = (norm_type == NormType::LayerNorm) ? cfg.layer_norm_eps : cfg.rms_norm_eps;

    // Determine if QKV has bias
    bool has_qkv_bias = (lw.bq() && lw.bq()->numel() > 0);

    // 批量 decode: flat [rows, dim] 批式路径(行独立算子 + 批式 paged
    // attention), 由 forward_batch_decode(_flat) 携带 batch 指针进入。
    // 仅 CUDA 构建可能为真(forward_batch 门控); 基类路径不携带 batch 指针。
#ifdef USE_CUDA
    const bool batch_decode = lctx.request.batch && lctx.request.batch->is_decode();
#else
    const bool batch_decode = false;
#endif

    // ---- 1-4. Pre-attention norm + QKV + QK-norm + RoPE ----
    // Fused CUDA Q4_0 prefill path: the pre-attention RMSNorm is folded into
    // the activation quantization that feeds one multi-matrix MMQ grid over
    // Wq/Wk/Wv; bias and RoPE are applied in the GEMM epilogue. This removes
    // the norm and rope kernels plus two of three activation quantizations
    // and never materializes the normed fp32 tensor.
    TensorPtr pre_attn_norm;
    TensorPtr q, k, v, fused_gate;
    TensorPtr q_rope, k_rope;
    bool fused_qkv_rope = false;
#ifdef USE_CUDA
    if (can_fuse_attn_norm_qkv_rope(cfg, lw, hidden, seq_len, layer_idx, batch_decode,
                                    rope_k_quant(), dev)) {
        const int K = static_cast<int>(hidden->shape()[1]);
        const int Nq = static_cast<int>(lw.wq()->shape()[0]);
        const int Nk = static_cast<int>(lw.wk()->shape()[0]);
        const int Nv = static_cast<int>(lw.wv()->shape()[0]);
        auto q_t = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{seq_len, Nq},
                                            DeviceType::CUDA);
        auto k_t = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{seq_len, Nk},
                                            DeviceType::CUDA);
        auto v_t = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{seq_len, Nv},
                                            DeviceType::CUDA);
        auto bias_ptr = [&](const TensorPtr& b) -> const float* {
            return (has_qkv_bias && b && b->numel() > 0) ? static_cast<const float*>(b->data())
                                                         : nullptr;
        };
        bool ok;
        {
            PERF_SCOPE("layer/qkv_proj");
            ok = cuda::launch_qkv_rope_norm_q4_0_ampere(
                static_cast<const float*>(hidden->data()),
                static_cast<const float*>(lw.attn_norm()->data()), cfg.rms_norm_eps,
                lw.wq()->data(), lw.wk()->data(), lw.wv()->data(), bias_ptr(lw.bq()),
                bias_ptr(lw.bk()), bias_ptr(lw.bv()), static_cast<float*>(q_t->data()),
                static_cast<float*>(k_t->data()), static_cast<float*>(v_t->data()), seq_len, K, Nq,
                Nk, Nv, cfg.head_dim, rope_pos, cfg.rope_theta, cfg.has_rope(layer_idx), 0);
        }
        if (ok) {
            q_rope = q_t;
            k_rope = k_t;
            v = v_t;
            fused_qkv_rope = true;
        }
    }
#endif

    // ---- 3. QK-Norm (per-head RMSNorm) ----
    // Hunyuan-dense applies the norm AFTER RoPE (see step 4a); every other
    // arch applies it here, before RoPE. The batch decode path always keeps
    // the pre-RoPE order (batch decode is gated off for QK-norm models, so
    // this branch never runs with qk_norm_after_rope on the batch path).
    const bool defer_qk_norm = cfg.use_qk_norm && cfg.qk_norm_after_rope && !batch_decode;
    auto apply_qk_norm_now = [&](const TensorPtr& qq, const TensorPtr& kk) {
        auto q2 = qq, k2 = kk;
        if (lw.attn_q_norm() && lw.attn_k_norm() && q2 && k2 &&
            !std::getenv("FORGE_NO_FUSED_QK_NORM_PAIR")) {
            auto r = NormExecutor::apply_qk_norm_pair(q2, k2, lw.attn_q_norm(), lw.attn_k_norm(),
                                                      num_heads, num_kv_heads, head_dim,
                                                      cfg.rms_norm_eps, dev);
            return std::pair<TensorPtr, TensorPtr>(r.q, r.k);
        }
        if (lw.attn_q_norm() && q2) {
            q2 = NormExecutor::apply_qk_norm(q2, lw.attn_q_norm(), num_heads, head_dim,
                                             cfg.rms_norm_eps, dev);
        }
        if (lw.attn_k_norm() && k2) {
            k2 = NormExecutor::apply_qk_norm(k2, lw.attn_k_norm(), num_kv_heads, head_dim,
                                             cfg.rms_norm_eps, dev);
        }
        return std::pair<TensorPtr, TensorPtr>(q2, k2);
    };

    if (!fused_qkv_rope) {
        // ---- 1. Pre-attention norm ----
        {
            PERF_SCOPE("layer/attn_norm");
            auto norm_w = lw.attn_norm();
            auto norm_b = (norm_type == NormType::LayerNorm) ? lw.get("attn_norm_bias") : nullptr;
            bool fused_norm_quant = false;
#ifdef USE_CUDA
            // Decode Q4_0 QKV: fold the Q8_1 activation quantization into the
            // norm so the fused QKV kernel consumes the shared slot directly.
            if (!batch_decode && dev == DeviceType::CUDA && seq_len == 1 &&
                norm_type == NormType::RMSNorm && !norm_b && norm_w &&
                norm_w->dtype() == DataType::FP32 && norm_w->device() == DeviceType::CUDA &&
                fp32_cuda_tensor(hidden) && hidden->shape().size() == 2 && lw.wq() && lw.wk() &&
                lw.wv() && q4_0_cuda_tensor(lw.wq()) && q4_0_cuda_tensor(lw.wk()) &&
                q4_0_cuda_tensor(lw.wv()) &&
                hidden->shape()[1] == lw.wq()->shape()[1]) {
                auto out_t = std::make_shared<Tensor>(DataType::FP32, hidden->shape(),
                                                      DeviceType::CUDA);
                const int K = static_cast<int>(hidden->shape()[1]);
                if (cuda::launch_rms_norm_quantize_q8_1(
                        static_cast<const float*>(hidden->data()),
                        static_cast<const float*>(norm_w->data()),
                        static_cast<float*>(out_t->data()), K, eps, /*uses=*/1, nullptr)) {
                    pre_attn_norm = out_t;
                    fused_norm_quant = true;
                }
            }
#endif
            if (!fused_norm_quant)
                pre_attn_norm = NormExecutor::apply(hidden, norm_w, norm_b, norm_type, eps);
        }

        // ---- 2. QKV projection ----
        {
            PERF_SCOPE("layer/qkv_proj");
            auto qkv_result =
                AttentionExecutor::project_qkv(pre_attn_norm, lw, has_qkv_bias, dev, seq_len);
            q = qkv_result.q;
            k = qkv_result.k;
            v = qkv_result.v;
            fused_gate = qkv_result.gate;
        }

        if (cfg.use_qk_norm && !defer_qk_norm) {
            PERF_SCOPE("layer/qk_norm");
            auto r = apply_qk_norm_now(q, k);
            q = r.first;
            k = r.second;
        }

        // ---- 4. RoPE ----
        if (batch_decode) {
            PERF_SCOPE("layer/rope_batch");
#ifdef USE_CUDA
            const GraphBatchState* gb = lctx.request.batch_graph;
            const int rows = seq_len;  // 图模式 = rows_cap, 非图 = bs
            const int64_t* d_positions = nullptr;
            // 非图: 就地 staging 位置数组(池块, 析构归还; 内核同流异步, 按流序安全)。
            struct PosBuf {
                void* p = nullptr;
                ~PosBuf() {
                    if (p)
                        cuda_mem::deallocate(p);
                }
            } pos_buf;
            if (gb) {
                d_positions = gb->d_pos;  // runner 每步刷新
            } else {
                std::vector<int64_t> pos(static_cast<size_t>(rows));
                for (int i = 0; i < rows; ++i) {
                    const auto& item = lctx.request.batch->items[static_cast<size_t>(i)];
                    pos[static_cast<size_t>(i)] =
                        item.positions.empty() ? item.start_pos : item.positions[0];
                }
                pos_buf.p = cuda_mem::allocate(sizeof(int64_t) * static_cast<size_t>(rows));
                if (!pos_buf.p)
                    throw std::runtime_error("batch decode RoPE: position staging alloc failed");
                cudaMemcpy(pos_buf.p, pos.data(), sizeof(int64_t) * static_cast<size_t>(rows),
                           cudaMemcpyHostToDevice);
                d_positions = static_cast<const int64_t*>(pos_buf.p);
            }
            if (q->device() != DeviceType::CUDA || k->device() != DeviceType::CUDA)
                throw std::runtime_error(
                    "batch decode RoPE requires CUDA q/k (device gate in forward_batch)");
            q_rope = std::make_shared<Tensor>(DataType::FP32, q->shape(), DeviceType::CUDA);
            k_rope = std::make_shared<Tensor>(DataType::FP32, k->shape(), DeviceType::CUDA);
            // NeoX 数学, q_scale=1(通用模型无 Gemma 的 sqrt(head_dim) 预缩放);
            // Proportional 经 freq_factors 缩放频率, 与 rope_executor_ 语义一致。
            // cfg.rope_q_scale (gemma 系 = 1/sqrt(head_dim), granite =
            // attention.scale*sqrt(head_dim)) 必须与 rope_executor 的命令式分支
            // 一致地应用, 否则批式 decode 的 Q 与单序列路径数值不同。
            const float rope_q_scale = cfg.rope_q_scale > 0.0f ? cfg.rope_q_scale : 1.0f;
            if (cfg.has_rope(layer_idx)) {
                cuda::launch_rope_gemma4_gqa_rows(
                    static_cast<const float*>(q->data()), static_cast<const float*>(k->data()),
                    static_cast<float*>(q_rope->data()), static_cast<float*>(k_rope->data()),
                    num_heads, num_kv_heads, head_dim, rows, cfg.rope_theta,
                    batch_rope_freq_factors(cfg), rope_q_scale, d_positions, 0);
            } else {
                // NoPE layer: skip the rotation entirely.
                q_rope = q;
                k_rope = k;
            }
#endif  // USE_CUDA
        } else if (cfg.has_rope(layer_idx)) {
            PERF_SCOPE("layer/rope");
            auto rope_result = rope_executor_.apply(q, k, cfg, rope_pos, seq_len, dev);
            q_rope = rope_result.q_rope;
            k_rope = rope_result.k_rope;
        } else {
            // NoPE layer (muse-glimmer global layers): pass q/k through unchanged.
            q_rope = q;
            k_rope = k;
        }
    }

    // ---- 4a. Deferred QK-Norm (Hunyuan-dense: norm AFTER RoPE) ----
    if (defer_qk_norm && !batch_decode) {
        PERF_SCOPE("layer/qk_norm_post_rope");
        auto r = apply_qk_norm_now(q_rope, k_rope);
        q_rope = r.first;
        k_rope = r.second;
    }

    // ---- 4b. Hadamard rotation (only when something is quantized) ----
    // Q and K share one rotation so their dot product is preserved, V is rotated
    // in 64-wide sub-blocks, and the attention output is un-rotated below.
    // Gated on the KV types because with an f16 cache there is nothing to gain
    // and three transforms per layer is pure cost.
    {
        const auto& kv_cfg = kv_cache_.kv_config();
        const bool k_q = kv_cfg.type_k != KVCacheDType::FP32 && kv_cfg.type_k != KVCacheDType::F16;
        const bool v_q = kv_cfg.type_v != KVCacheDType::FP32 && kv_cfg.type_v != KVCacheDType::F16;
        if (!batch_decode && rope_k_quant() && (k_q || v_q) && q_rope && k_rope && v) {
            // This must run on EVERY call, not once. Every new token contributes a
            // new K/V row, and a row that is not rotated before it reaches the
            // cache is read back as though it had been. The first version latched
            // on "have we rotated yet" to guard against a rotation-setting change,
            // which meant only the very first token was ever rotated and the
            // un-rotated queries were then dotted against that one rotated row --
            // end-to-end answer accuracy fell from 18/24 to 6/24.
            if (!rot_.enabled() || rot_.order() != head_dim)
                rot_.configure(true, head_dim, dev);
            if (rot_.enabled()) {
                rot_.apply_qk(q_rope, k_rope, nullptr, nullptr);
                rot_.apply_v(v);
                rotating_ = true;
            }
        }
    }

    // ---- 5. KV cache update ----
    // 批量 decode 跳过: KV 写由批式 attention 助手完成(图模式 scatter +
    // runner 两相记账; 非图 write_kv 逐行)。
    if (!batch_decode) {
        PERF_SCOPE("layer/kv_cache_update");

        bool paged = kv_memory_ && kv_memory_->is_paged();

        if (paged) {
            // Paged mode: write K/V to PagedKVStorage.
            // CUDA-backed paged storage takes device pointers directly (no D2H);
            // CPU-backed paged storage needs the data on CPU.
            DeviceType storage_dev = kv_memory_->storage().device();
            // Phase 4-C: a single decode row computed on the GPU for a CPU-backed
            // pool goes through the deferred write queue (async D2H into pinned
            // staging; pages updated by flush_pending_writes at end of forward;
            // attention sees the row via the storage's device row mirror). The
            // synchronous staging below stalls the host until this layer's GPU
            // pipeline drains (~2-3 ms per layer at long context, 16x per decode
            // step with partial offload).
            if (storage_dev == DeviceType::CPU && seq_len == 1 &&
                k_rope->device() == DeviceType::CUDA && v->device() == DeviceType::CUDA &&
                kv_memory_->storage().enqueue_device_row_write(layer_idx, lctx.seq_id(), start_pos,
                                                               k_rope, v)) {
                // Deferred: logical_len already advanced, pages land at flush.
            } else {
                const float* k_data;
                const float* v_data;
                TensorPtr k_cpu, v_cpu;  // keep alive for CPU path
                if (storage_dev == DeviceType::CUDA) {
                    k_data = static_cast<const float*>(k_rope->data());
                    v_data = static_cast<const float*>(v->data());
                } else {
                    k_cpu = k_rope;
                    v_cpu = v;
                    if (k_cpu->device() == DeviceType::CUDA) {
                        k_cpu = std::make_shared<Tensor>(k_cpu->dtype(), k_cpu->shape(),
                                                         DeviceType::CPU);
                        k_cpu->copy_from(*k_rope);
                    }
                    if (v_cpu->device() == DeviceType::CUDA) {
                        v_cpu = std::make_shared<Tensor>(v_cpu->dtype(), v_cpu->shape(),
                                                         DeviceType::CPU);
                        v_cpu->copy_from(*v);
                    }
                    k_data = static_cast<const float*>(k_cpu->data());
                    v_data = static_cast<const float*>(v_cpu->data());
                }
                if (!kv_memory_->storage().write_kv_seq(layer_idx, lctx.seq_id(), start_pos,
                                                        seq_len, k_data, v_data)) {
                    // Paged pages are sized from free VRAM at init; an exhausted pool means
                    // the requested context no longer fits. Fail loudly instead of leaving
                    // unwritten KV pages that would corrupt every later token with garbage.
                    throw std::runtime_error(
                        "Paged KV write failed at layer " + std::to_string(layer_idx) + ": pos=" +
                        std::to_string(start_pos) + " seq_len=" + std::to_string(seq_len) +
                        " (page pool exhausted — reduce --ctx-size or free VRAM)");
                }
            }
        } else {
            // Contiguous mode: write to KVCache directly
            if (kv_cache_.update(layer_idx, lctx.seq_id(), start_pos, k_rope, v, seq_len) < 0) {
                // Overflow (or invalid layer/seq): attention would read
                // stale/unwritten cells and produce garbage logits. Fail loud
                // instead of silently corrupting the generation.
                throw std::runtime_error(
                    "KV cache overflow at layer " + std::to_string(layer_idx) + ": write_pos=" +
                    std::to_string(start_pos) + " seq_len=" + std::to_string(seq_len) +
                    " exceeds max_seq_len=" + std::to_string(kv_cache_.max_seq_len()));
            }

            // Fused decode path: skip dequantize_layer() when the fused attention
            // kernel will read the quantized KV cache directly (Q4_0/F16/Q8_0 on CUDA, seq_len==1).
            const auto& kv_cfg = kv_cache_.kv_config();
            bool use_fused_decode =
                (dev == DeviceType::CUDA && seq_len == 1 &&
                 kv_cache_.d_q_key_cache(layer_idx) != nullptr &&
                 ((kv_cfg.type_k == KVCacheDType::Q4_0 && kv_cfg.type_v == KVCacheDType::Q4_0) ||
                  (kv_cfg.type_k == KVCacheDType::F16 && kv_cfg.type_v == KVCacheDType::F16) ||
                  (kv_cfg.type_k == KVCacheDType::Q8_0 && kv_cfg.type_v == KVCacheDType::Q8_0)));

            // For non-fused paths with quantized KV, dequantize the layer into FP32 shadow cache.
            if (!use_fused_decode && kv_cache_.kv_dtype() != KVCacheDType::FP32) {
                kv_cache_.dequantize_layer(layer_idx);
            }
        }
    }

    // ---- 6. Attention ----
    TensorPtr attn_out;
    if (batch_decode) {
        PERF_SCOPE("layer/attention_batch");
#ifdef USE_CUDA
        if (!kv_memory_)
            throw std::runtime_error("batch decode requires paged KV (gated in forward_batch)");
        // 批式 paged KV 写 + 逐行 attention(图模式读 runner 设备数组,
        // 非图就地 staging; 写失败/页池耗尽在助手内大声抛出)。
        attn_out = paged_kv_write_and_attend_rows(kv_memory_.get(), kv_memory_->storage(),
                                                  layer_idx, q_rope, k_rope, v, *lctx.request.batch,
                                                  lctx.request.batch_graph, seq_len, num_heads,
                                                  num_kv_heads, head_dim);
#endif
        if (!attn_out) {
            // forward_batch 的门控(CUDA paged + dtype 白名单)已排除全部已知
            // 前置失败; 到这里说明门控被绕过, 大声失败而非静默出错码。
            throw std::runtime_error("batch decode: batched paged attention unavailable");
        }
    } else {
        PERF_SCOPE("layer/attention");
        attn_out = attention_executor_.attend(q_rope, cfg, layer_idx, seq_len, dev, nullptr,
                                              lctx.seq_id());
        // Self-inverse: same transform that went in comes back out. Only needed
        // for V, and only when V was actually rotated.
        if (rot_.enabled() && rotating_) {
            const auto& kv_cfg = kv_cache_.kv_config();
            if (kv_cfg.type_v != KVCacheDType::FP32 && kv_cfg.type_v != KVCacheDType::F16)
                attn_out = rot_.undo_v(attn_out);
        }
    }

    // ---- 6a. Elementwise attention output gate (muse-glimmer) ----
    // attn_out *= sigmoid(normed_input @ attn_gate^T), before the output
    // projection. The gate width is n_heads*head_dim (one value per element).
    if (cfg.has_attn_output_gate && lw.attn_gate() && attn_out) {
        PERF_SCOPE("layer/attn_gate");
        auto gate = fused_gate ? fused_gate : ops::matmul_transB(pre_attn_norm, lw.attn_gate());
        if (gate) {
#ifdef USE_CUDA
            if (attn_out->device() == DeviceType::CUDA && gate->device() == DeviceType::CUDA) {
                auto gated =
                    std::make_shared<Tensor>(DataType::FP32, attn_out->shape(), DeviceType::CUDA);
                cuda::launch_sigmoid_mul(static_cast<const float*>(gate->data()),
                                         static_cast<const float*>(attn_out->data()),
                                         static_cast<float*>(gated->data()),
                                         static_cast<int>(attn_out->numel()), 0);
                attn_out = gated;
            } else
#endif
            {
                auto attn_cpu = ensure_cpu(attn_out);
                auto gate_cpu = ensure_cpu(gate);
                const int n = static_cast<int>(attn_cpu->numel());
                const float* g = static_cast<const float*>(gate_cpu->data());
                float* o = static_cast<float*>(attn_cpu->data());
                for (int i = 0; i < n; ++i)
                    o[i] *= 1.0f / (1.0f + std::exp(-g[i]));
                attn_out = attn_cpu;
            }
        }
    }

    // ---- 7. Attention output projection (optionally fused with residual) ----
    TensorPtr attn_proj;
    bool fused_attn_residual = false;
    bool fused_attn_postnorm = false;
    {
        PERF_SCOPE("layer/attn_proj");
        // Sandwich-norm models (GLM4/LFM3) apply the post-attention norm BEFORE
        // the residual add. The fused residual kernels below add `hidden`
        // directly and cannot express that ordering, so they are disabled.
        const bool can_fuse_attn_residual = !cfg.has_post_attention_norm;
        if (dev == DeviceType::CPU && seq_len == 1 && lw.wo() &&
            lw.wo()->dtype() == DataType::IQ3_S && cfg.has_post_attention_norm &&
            std::getenv("FORGE_USE_FUSED_IQ3S_ATTN_PROJ")) {
            auto post_norm = lw.attn_post_norm();
            if (!post_norm)
                post_norm = lw.post_attention_norm();
            if (post_norm) {
                attn_proj = ops::matmul_transB_fused_attn_proj_postnorm_residual_iq3_s(
                    attn_out, lw.wo(), hidden, post_norm, cfg.rms_norm_eps);
                fused_attn_residual = true;
                fused_attn_postnorm = true;
            } else {
                attn_proj = ops::matmul_transB(attn_out, lw.wo());
            }
        } else if (can_fuse_attn_residual && dev == DeviceType::CPU && seq_len == 1 &&
                   lw.wo()->dtype() == DataType::Q4_0) {
            attn_proj = ops::matmul_transB_fused_attn_proj_residual_q4_0(attn_out, lw.wo(), hidden);
            fused_attn_residual = true;
        } else if (can_fuse_attn_residual && dev == DeviceType::CPU && seq_len == 1 &&
                   lw.wo()->dtype() == DataType::Q4_K) {
            attn_proj = ops::matmul_transB_fused_attn_proj_residual_q4_k(attn_out, lw.wo(), hidden);
            fused_attn_residual = true;
        } else if (can_fuse_attn_residual && dev == DeviceType::CPU && seq_len == 1 &&
                   lw.wo()->dtype() == DataType::Q5_K) {
            attn_proj = ops::matmul_transB_fused_attn_proj_residual_q5_k(attn_out, lw.wo(), hidden);
            fused_attn_residual = true;
        } else if (can_fuse_attn_residual && dev == DeviceType::CPU && seq_len == 1 &&
                   lw.wo()->dtype() == DataType::Q6_K) {
            attn_proj = ops::matmul_transB_fused_attn_proj_residual_q6_k(attn_out, lw.wo(), hidden);
            fused_attn_residual = true;
        } else if (can_fuse_attn_residual && dev == DeviceType::CPU && seq_len == 1 &&
                   lw.wo()->dtype() == DataType::Q2_K) {
            attn_proj = ops::matmul_transB_fused_attn_proj_residual_q2_k(attn_out, lw.wo(), hidden);
            fused_attn_residual = true;
        } else if (can_fuse_attn_residual && dev == DeviceType::CPU && seq_len == 1 &&
                   lw.wo()->dtype() == DataType::Q3_K) {
            attn_proj = ops::matmul_transB_fused_attn_proj_residual_q3_k(attn_out, lw.wo(), hidden);
            fused_attn_residual = true;
        }
#ifdef USE_CUDA
        else if (can_fuse_attn_residual &&
                 can_fuse_prefill_mmq_residual(lw.wo(), attn_out, hidden, seq_len, dev)) {
            const int M_wo = static_cast<int>(attn_out->shape()[0]);
            const int K_wo = static_cast<int>(lw.wo()->shape()[1]);
            const int N_wo = static_cast<int>(lw.wo()->shape()[0]);
            attn_proj = std::make_shared<Tensor>(DataType::FP32,
                                                 std::vector<int64_t>{M_wo, N_wo},
                                                 DeviceType::CUDA);
            if (cuda::launch_mmq_q4_0_ampere_residual(
                    static_cast<const float*>(attn_out->data()), lw.wo()->data(),
                    static_cast<const float*>(hidden->data()),
                    static_cast<float*>(attn_proj->data()), M_wo, K_wo, N_wo, 0)) {
                fused_attn_residual = true;
            } else {
                attn_proj = ops::matmul_transB(attn_out, lw.wo());
            }
        }
#endif
        else if (can_fuse_attn_residual && dev == DeviceType::CUDA && seq_len == 1 &&
                   lw.wo()->dtype() == DataType::Q4_0) {
#ifdef USE_CUDA
            int K_wo = static_cast<int>(lw.wo()->shape()[1]);
            int N_wo = static_cast<int>(lw.wo()->shape()[0]);
            attn_proj = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{1, N_wo},
                                                 DeviceType::CUDA);
            cuda::launch_gemv_q4_0_q8_1_residual(
                static_cast<const float*>(attn_out->data()), lw.wo()->data(),
                static_cast<const float*>(hidden->data()),
                static_cast<float*>(attn_proj->data()), K_wo, N_wo);
            fused_attn_residual = true;
#endif
        } else if (dev == DeviceType::CUDA && seq_len == 1 && lw.wo()->dtype() == DataType::Q5_K) {
#ifdef USE_CUDA
            int K_wo = static_cast<int>(lw.wo()->shape()[1]);
            int N_wo = static_cast<int>(lw.wo()->shape()[0]);
            attn_proj = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{1, N_wo},
                                                 DeviceType::CUDA);
            cuda::launch_attn_proj_q5_k_cooperative(
                static_cast<const float*>(attn_out->data()), lw.wo()->data(),
                static_cast<float*>(attn_proj->data()), K_wo, N_wo);
#endif
        } else {
            attn_proj = ops::matmul_transB(attn_out, lw.wo());
        }
    }

    // ---- 8. Post-attention norm (Gemma2) ----
    // The fused IQ3_S path already applied RMSNorm before the residual add.
    if (cfg.has_post_attention_norm && !fused_attn_postnorm) {
        PERF_SCOPE("layer/post_attn_norm");
        auto post_attn_norm = lw.attn_post_norm();
        if (!post_attn_norm)
            post_attn_norm = lw.post_attention_norm();
        if (post_attn_norm) {
            attn_proj = NormExecutor::apply(attn_proj, post_attn_norm, nullptr, NormType::RMSNorm,
                                            cfg.rms_norm_eps);
        }
    }

    // ---- 9. Compute output based on residual style ----
    TensorPtr output;

    if (cfg.use_parallel_residual) {
        // Falcon-style: ffn from the same norm, parallel add
        // Determine FFN input: use attn_norm_2 if present (Falcon-40B), else pre_attn_norm
        TensorPtr ffn_in = pre_attn_norm;
        auto attn_norm_2_w = lw.get("attn_norm_2");
        if (attn_norm_2_w) {
            PERF_SCOPE("layer/attn_norm_2");
            auto attn_norm_2_b = lw.get("attn_norm_2_bias");
            ffn_in = NormExecutor::apply(pre_attn_norm, attn_norm_2_w, attn_norm_2_b,
                                         NormType::LayerNorm, cfg.layer_norm_eps);
        }

        TensorPtr ffn_out;
        {
            PERF_SCOPE("layer/ffn");
            ffn_out = FfnExecutor::apply(ffn_in, hidden, cfg, lw, seq_len, dev);
        }

        // Parallel residual: attn_proj + ffn_out + hidden
        // If attn_proj already has hidden fused in, skip second add.
        {
            PERF_SCOPE("layer/residual");
            output = ops::add(attn_proj, ffn_out);
            if (!fused_attn_residual)
                output = ops::add(output, hidden);
        }
    } else {
        // Sequential: norm→attn→residual→norm→ffn→residual
        auto hidden_after_attn = fused_attn_residual ? attn_proj : ops::add(hidden, attn_proj);

        bool fused_ffn_done = false;
#ifdef USE_CUDA
        if (can_fuse_prefill_ffn(cfg, lw, hidden_after_attn, seq_len, dev)) {
            // Fused prefill FFN: FFN RMSNorm folded into the activation
            // quantization for gate+up (silu epilogue), then down_proj with
            // the residual add in the epilogue. No normed fp32 tensor and no
            // separate residual add are materialized.
            const int M_ffn = static_cast<int>(hidden_after_attn->shape()[0]);
            const int K_ffn = static_cast<int>(hidden_after_attn->shape()[1]);
            const int N_ffn = static_cast<int>(lw.w1()->shape()[0]);
            auto ffn_mid = std::make_shared<Tensor>(
                DataType::FP32, std::vector<int64_t>{M_ffn, N_ffn}, DeviceType::CUDA);
            bool ok_up = false;
            {
                PERF_SCOPE("layer/ffn");
                {
                    PERF_SCOPE("layer/ffn_up");
                    ok_up = cuda::launch_ffn_up_fused_norm_q4_0_ampere(
                        static_cast<const float*>(hidden_after_attn->data()),
                        static_cast<const float*>(lw.ffn_norm()->data()), cfg.rms_norm_eps,
                        lw.w1()->data(), lw.w3()->data(), static_cast<float*>(ffn_mid->data()),
                        M_ffn, K_ffn, N_ffn, 0);
                }
                if (ok_up) {
                    PERF_SCOPE("layer/ffn_down");
                    auto out_t = std::make_shared<Tensor>(
                        DataType::FP32, std::vector<int64_t>{M_ffn, K_ffn}, DeviceType::CUDA);
                    if (cuda::launch_mmq_q4_0_ampere_residual(
                            static_cast<const float*>(ffn_mid->data()), lw.w2()->data(),
                            static_cast<const float*>(hidden_after_attn->data()),
                            static_cast<float*>(out_t->data()), M_ffn, N_ffn, K_ffn, 0)) {
                        output = out_t;
                        fused_ffn_done = true;
                    }
                }
            }
        }
#endif
        if (!fused_ffn_done) {
            TensorPtr ffn_normed;
            {
                PERF_SCOPE("layer/ffn_norm");
                bool fused_ffn_norm_quant = false;
#ifdef USE_CUDA
                // Decode Q4_0 gate+up: fold the Q8_1 quantization into ffn_norm so
                // the fused FFN-up kernel consumes the shared slot directly.
                if (!batch_decode && dev == DeviceType::CUDA && seq_len == 1 &&
                    norm_type == NormType::RMSNorm && cfg.ffn_type == FFNType::SiLUGated &&
                    lw.ffn_norm() && lw.ffn_norm()->dtype() == DataType::FP32 &&
                    lw.ffn_norm()->device() == DeviceType::CUDA &&
                    fp32_cuda_tensor(hidden_after_attn) &&
                    hidden_after_attn->shape().size() == 2 && lw.w1() && lw.w3() &&
                    q4_0_cuda_tensor(lw.w1()) && q4_0_cuda_tensor(lw.w3()) &&
                    hidden_after_attn->shape()[1] == lw.w1()->shape()[1]) {
                    auto out_t = std::make_shared<Tensor>(DataType::FP32, hidden_after_attn->shape(),
                                                          DeviceType::CUDA);
                    const int K = static_cast<int>(hidden_after_attn->shape()[1]);
                    if (cuda::launch_rms_norm_quantize_q8_1(
                            static_cast<const float*>(hidden_after_attn->data()),
                            static_cast<const float*>(lw.ffn_norm()->data()),
                            static_cast<float*>(out_t->data()), K, eps, /*uses=*/1, nullptr)) {
                        ffn_normed = out_t;
                        fused_ffn_norm_quant = true;
                    }
                }
#endif
                if (!fused_ffn_norm_quant)
                    ffn_normed = NormExecutor::apply(hidden_after_attn, lw.ffn_norm(), nullptr,
                                                     norm_type, eps);
            }

            TensorPtr ffn_out;
            {
                PERF_SCOPE("layer/ffn");
                ffn_out = FfnExecutor::apply(ffn_normed, hidden_after_attn, cfg, lw, seq_len, dev);
            }

            // Post-FFN norm (Gemma2). A fused IQ3_XXS down kernel applies the same
            // RMSNorm before its residual add, so skip the separate pass there.
            if (cfg.has_post_ffn_norm && !FfnExecutor::residual_fused(cfg, lw, seq_len, dev)) {
                PERF_SCOPE("layer/post_ffn_norm");
                auto post_ffn_norm = lw.post_ffn_norm();
                if (post_ffn_norm) {
                    ffn_out = NormExecutor::apply(ffn_out, post_ffn_norm, nullptr,
                                                  NormType::RMSNorm, cfg.rms_norm_eps);
                }
            }

            // Only skip residual add if a fused SiLUGated kernel already added it
            if (FfnExecutor::residual_fused(cfg, lw, seq_len, dev)) {
                output = ffn_out;  // residual already added in fused kernel
            } else {
                output = ops::add(hidden_after_attn, ffn_out);
            }
        }
    }

    return output;
}

#ifdef USE_CUDA
// 批式图钩子骨架(usable/stage/commit/region)已上收到
// CommonBatchGraphHooks(inference/graph/batch_graph_hooks.cpp); 本引擎的
// 差异点(batch_decode_supported / batch_graph_extra_gates /
// batch_graph_head)在上方。
#endif  // USE_CUDA

GenericEngine::~GenericEngine() = default;

// ============================================================================
// init_kv_cache override (standard — same as base class)
// ============================================================================

void GenericEngine::init_kv_cache(const ModelConfig& cfg) {
    // Use the base class implementation (no per-layer dims needed for
    // Llama/Gemma/Gemma2/Falcon architectures)
    TransformerEngine::init_kv_cache(cfg);
}

}  // namespace forge
