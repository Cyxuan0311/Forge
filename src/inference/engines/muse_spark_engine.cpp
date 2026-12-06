#include "forge/engines/muse_spark_engine.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "cpu/gdn.h"  // ops::expert_quant_view
#include "forge/cuda_kernels.h"
#include "forge/inference/layers/norm_executor.h"
#include "forge/inference/layers/per_head_norm.h"
#include "forge/inference/tensor_device_utils.h"
#include "forge/logger.h"
#include "forge/operators.h"
#include "forge/perf_profiler.h"

#ifdef USE_CUDA
#    include <cuda_runtime.h>
#endif

namespace forge {

namespace {

// x * weight, broadcasting the 1-D `weight` over x's rows ([rows, cols]).
// Decode (rows == 1) is the common case and reuses the plain elementwise op.
TensorPtr row_scale(const TensorPtr& x, const TensorPtr& weight) {
    if (!x || !weight)
        return x;
    const int64_t rows = x->shape()[0];
    const int64_t cols = x->shape()[1];
    if (rows == 1)
        return ops::multiply(x, weight);

    auto wide = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{rows, cols},
                                         x->device());
    if (x->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
        const bool w_on_dev = weight->device() == DeviceType::CUDA;
        auto w_cpu = w_on_dev ? nullptr : ensure_cpu(weight);
        const void* src = w_on_dev ? weight->data() : w_cpu->data();
        const cudaMemcpyKind kind = w_on_dev ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
        for (int64_t r = 0; r < rows; ++r) {
            cudaMemcpy(static_cast<char*>(wide->data()) + r * cols * sizeof(float), src,
                       static_cast<size_t>(cols) * sizeof(float), kind);
        }
#else
        throw std::runtime_error("muse-spark: CUDA tensor without CUDA build");
#endif
    } else {
        auto w_cpu = ensure_cpu(weight);
        for (int64_t r = 0; r < rows; ++r) {
            std::memcpy(static_cast<char*>(wide->data()) + r * cols * sizeof(float),
                        w_cpu->data(), static_cast<size_t>(cols) * sizeof(float));
        }
    }
    return ops::multiply(x, wide);
}

// ab * alpha + bb * beta (norm-preserving residual mixing).
TensorPtr mix_residual(const TensorPtr& a, const TensorPtr& alpha,
                       const TensorPtr& b, const TensorPtr& beta) {
    return ops::add(row_scale(a, alpha), row_scale(b, beta));
}

// Weightless per-head RMSNorm on an attention output [seq, num_heads*head_dim].
TensorPtr per_head_rms_norm(const TensorPtr& x, int seq_len, int num_heads, int head_dim,
                            float eps) {
    const int64_t cols = static_cast<int64_t>(num_heads) * head_dim;
    if (x->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
        auto out = std::make_shared<Tensor>(DataType::FP32, x->shape(), DeviceType::CUDA);
        cuda::launch_rms_norm_unweighted(static_cast<const float*>(x->data()),
                                         static_cast<float*>(out->data()), seq_len * num_heads,
                                         head_dim, eps);
        return out;
#else
        throw std::runtime_error("muse-spark: CUDA tensor without CUDA build");
#endif
    }
    auto out = std::make_shared<Tensor>(DataType::FP32, x->shape(), DeviceType::CPU);
    std::memcpy(out->data(), x->data(), static_cast<size_t>(cols) * seq_len * sizeof(float));
    per_head_rms_norm_cpu(static_cast<float*>(out->data()), nullptr, seq_len, num_heads, head_dim,
                          eps);
    return out;
}

// attn_out *= sigmoid(gate), matching llama.cpp's ggml_mul(attn_out, sigmoid(gate)).
TensorPtr sigmoid_gate(const TensorPtr& attn_out, const TensorPtr& gate, DeviceType dev) {
    auto gated = std::make_shared<Tensor>(DataType::FP32, attn_out->shape(), dev);
    if (dev == DeviceType::CUDA) {
#ifdef USE_CUDA
        if (gate->device() != DeviceType::CUDA || attn_out->device() != DeviceType::CUDA)
            throw std::runtime_error("muse-spark: attention gate device mismatch");
        cuda::launch_sigmoid_mul(static_cast<const float*>(gate->data()),
                                 static_cast<const float*>(attn_out->data()),
                                 static_cast<float*>(gated->data()),
                                 static_cast<int>(attn_out->numel()), 0);
        return gated;
#else
        throw std::runtime_error("muse-spark: CUDA tensor without CUDA build");
#endif
    }
    auto gate_cpu = ensure_cpu(gate);
    auto attn_cpu = ensure_cpu(attn_out);
    const float* g = static_cast<const float*>(gate_cpu->data());
    const float* a = static_cast<const float*>(attn_cpu->data());
    float* o = static_cast<float*>(gated->data());
    const int64_t n = attn_out->numel();
    for (int64_t i = 0; i < n; ++i)
        o[i] = a[i] / (1.0f + std::exp(-g[i]));
    return gated;
}

}  // namespace

MuseSparkEngine::MuseSparkEngine(Model& model, InferenceContext& ctx)
    : GenericEngine(model, ctx),
      attention_executor_(kv_cache_, kv_memory_ ? &kv_memory_->storage() : nullptr) {}

MuseSparkEngine::~MuseSparkEngine() = default;

TensorPtr MuseSparkEngine::forward_layer(const TensorPtr& hidden,
                                         const LayerExecutionContext& lctx) {
    const auto& cfg = lctx.config;
    const auto& lw = lctx.weights;
    const int layer_idx = lctx.layer_idx;
    const int seq_len = lctx.seq_len();
    const int num_heads = cfg.num_heads;
    const int num_kv_heads = cfg.num_kv_heads;
    const int head_dim = cfg.head_dim;
    const DeviceType dev = lctx.device.type;
    const float post_eps = cfg.post_norm_eps > 0.0f ? cfg.post_norm_eps : cfg.rms_norm_eps;

    auto stage_stats = [&](const TensorPtr& t, const char* tag) {
        const char* env = std::getenv("FORGE_DEBUG_STAGES");
        if (!env || std::atoi(env) != layer_idx || !t)
            return;
        auto h = ensure_cpu(t);
        const float* p = static_cast<const float*>(h->data());
        const int64_t n = h->numel();
        double sum = 0.0;
        float mx = 0.0f;
        for (int64_t i = 0; i < n; ++i) {
            sum += std::fabs(static_cast<double>(p[i]));
            mx = std::max(mx, std::fabs(p[i]));
        }
        LOG_ERROR(std::string("[muse-stage] ") + tag + " dev=" +
                  (t->device() == DeviceType::CUDA ? "cuda" : "cpu") + " dt=" +
                  dtype_name(t->dtype()) + " shape=[" + std::to_string(t->shape()[0]) + "," +
                  std::to_string(t->ndim() > 1 ? t->shape()[1] : 0) + "] meanabs=" +
                  std::to_string(sum / n) + " absmax=" + std::to_string(mx) +
                  " p0=" + std::to_string(p[0]));
    };

    stage_stats(hidden, "in");
    // ---- 1. Pre-attention norm + QKV + attention output gate ----
    TensorPtr normed;
    {
        PERF_SCOPE("layer/attn_norm");
        normed = NormExecutor::apply(hidden, lw.attn_norm(), nullptr, NormType::RMSNorm,
                                     cfg.rms_norm_eps);
    }
    stage_stats(normed, "normed");

    TensorPtr q, k, v, gate;
    {
        PERF_SCOPE("layer/attn_proj");
        q = ops::matmul_transB(normed, lw.wq());
        k = ops::matmul_transB(normed, lw.wk());
        v = ops::matmul_transB(normed, lw.wv());
        if (lw.attn_gate())
            gate = ops::matmul_transB(normed, lw.attn_gate());
    }
    stage_stats(q, "q"); stage_stats(k, "k"); stage_stats(v, "v"); stage_stats(gate, "gate");

    // ---- 2. Per-head QK-norm (before RoPE, llama.cpp build_norm on Q/K) ----
    if (lw.attn_q_norm())
        q = NormExecutor::apply_qk_norm(q, lw.attn_q_norm(), num_heads, head_dim,
                                        cfg.rms_norm_eps, dev);
    if (lw.attn_k_norm())
        k = NormExecutor::apply_qk_norm(k, lw.attn_k_norm(), num_kv_heads, head_dim,
                                        cfg.rms_norm_eps, dev);

    // ---- 3. RoPE ----
    auto rope_result = rope_executor_.apply(q, k, cfg, lctx.rope_pos(), seq_len, dev);
    const TensorPtr& q_rope = rope_result.q_rope;
    const TensorPtr& k_rope = rope_result.k_rope;
    stage_stats(q_rope, "q_rope"); stage_stats(k_rope, "k_rope");

    // ---- 4. KV cache write (paged KVStorage or contiguous KVCache) ----
    if (kv_memory_) {
        if (!kv_memory_->write_kv(layer_idx, lctx.seq_id(), lctx.start_pos(), seq_len, k_rope, v)) {
            throw std::runtime_error("muse-spark: KV write failed at layer " +
                                     std::to_string(layer_idx));
        }
    } else {
        if (kv_cache_.update(layer_idx, lctx.seq_id(), lctx.start_pos(), k_rope, v, seq_len) < 0) {
            throw std::runtime_error("muse-spark: KV cache overflow at layer " +
                                     std::to_string(layer_idx) + ": write_pos=" +
                                     std::to_string(lctx.start_pos()) +
                                     " seq_len=" + std::to_string(seq_len));
        }
    }

    // ---- 5. Attention ----
    TensorPtr attn_out;
    {
        if (kv_memory_)
            attention_executor_.set_storage(kv_memory_->is_paged() ? &kv_memory_->storage()
                                                                  : nullptr);
        PERF_SCOPE("layer/attention");
        attn_out = attention_executor_.attend(q_rope, cfg, layer_idx, seq_len, dev, nullptr,
                                              lctx.seq_id());
    }

    // ---- 6. Weightless per-head norm of the attention output ----
    stage_stats(attn_out, "attn_raw");
    {
        PERF_SCOPE("layer/attn_o_norm");
        attn_out = per_head_rms_norm(attn_out, seq_len, num_heads, head_dim, cfg.rms_norm_eps);
    }
    stage_stats(attn_out, "attn_onorm");

    // ---- 7. Elementwise attention output gate, before wo ----
    if (gate) {
        PERF_SCOPE("layer/attn_gate");
        attn_out = sigmoid_gate(attn_out, gate, dev);
    }
    stage_stats(attn_out, "attn_gated");

    TensorPtr attn_proj;
    {
        PERF_SCOPE("layer/attn_proj");
        attn_proj = ops::matmul_transB(attn_out, lw.wo());
    }
    stage_stats(attn_proj, "attn_proj");

    // ---- 8. Weightless post-attention norm ----
    {
        PERF_SCOPE("layer/post_attn_norm");
        attn_proj = ops::rms_norm(attn_proj, nullptr, post_eps);
    }
    stage_stats(attn_proj, "attn_postnorm");

    // ---- 9. Norm-preserving residual: ffn_inp = inpSA*a + attn_out*b ----
    TensorPtr ffn_inp;
    {
        PERF_SCOPE("layer/attn_residual");
        ffn_inp = mix_residual(hidden, lw.get("attn_resid_alpha"), attn_proj,
                               lw.get("attn_resid_beta"));
    }
    stage_stats(ffn_inp, "ffn_inp");

    // ---- 10. Latent MoE FFN (a single expert: the router is a no-op) ----
    TensorPtr ffn_out;
    {
        PERF_SCOPE("layer/ffn");
        auto cur = NormExecutor::apply(ffn_inp, lw.ffn_norm(), nullptr, NormType::RMSNorm,
                                       cfg.rms_norm_eps);

        auto moe_inp = ops::matmul_transB(cur, lw.get("ffn_latent_down"));
        moe_inp = ops::rms_norm(moe_inp, lw.get("ffn_pre_exp_norm"), cfg.rms_norm_eps);
        stage_stats(moe_inp, "moe_inp");

        // With a single expert the converter stores the expert matrices as plain
        // 2-D tensors (the expert axis is squeezed); support both layouts.
        auto expert_view = [](const TensorPtr& t) -> TensorPtr {
            if (!t)
                return nullptr;
            return t->ndim() == 3 ? ops::expert_quant_view(t, 0, 1) : t;
        };
        auto gate_w = expert_view(lw.get("ffn_gate_exps"));
        auto up_w = expert_view(lw.get("ffn_up_exps"));
        auto down_w = expert_view(lw.get("ffn_down_exps"));
        if (!gate_w || !up_w || !down_w) {
            throw std::runtime_error("muse-spark: expert weights missing at layer " +
                                     std::to_string(layer_idx));
        }

        auto g = ops::matmul_transB(moe_inp, gate_w);
        auto u = ops::matmul_transB(moe_inp, up_w);
        auto act = ops::silu_multiply(g, u);
        stage_stats(act, "ffn_act");
        auto moe_out = ops::matmul_transB(act, down_w);

        // build_moe_ffn post_exp_norm: scale then weightless RMSNorm.
        moe_out = row_scale(moe_out, lw.get("ffn_post_exp_norm"));
        moe_out = ops::rms_norm(moe_out, nullptr, post_eps);
        stage_stats(moe_out, "moe_out");

        ffn_out = ops::matmul_transB(moe_out, lw.get("ffn_latent_up"));

        // Post-FFN norm scales the input, then normalizes (weightless).
        ffn_out = row_scale(ffn_out, lw.get("post_ffn_norm"));
        ffn_out = ops::rms_norm(ffn_out, nullptr, post_eps);
        stage_stats(ffn_out, "ffn_out");
    }

    // ---- 11. Norm-preserving FFN residual ----
    TensorPtr out;
    {
        PERF_SCOPE("layer/ffn_residual");
        out = mix_residual(ffn_inp, lw.get("ffn_resid_alpha"), ffn_out,
                           lw.get("ffn_resid_beta"));
    }
    stage_stats(out, "layer_out");
    return out;
}

}  // namespace forge
