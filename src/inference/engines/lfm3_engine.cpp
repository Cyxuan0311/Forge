#include "forge/engines/lfm3_engine.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "cpu/common/thread_pool.h"
#include "forge/cuda_kernels.h"
#include "forge/inference/layers/ffn_executor.h"
#include "forge/inference/layers/per_head_norm.h"
#include "forge/kernel_selector.h"
#include "forge/inference/layers/qwen35_linear_attention.h"  // conv1d_cpu (shared static)
#include "forge/inference/tensor_device_utils.h"
#include "forge/logger.h"
#include "forge/operators.h"
#include "forge/perf_profiler.h"

#ifdef USE_CUDA
#    include <cuda_runtime.h>
#endif

namespace forge {

namespace {

// FORGE_DEBUGşte ablation hooks: FORGE_LFM3_NO_GATE / FORGE_LFM3_NO_FACTORS
static bool env_flag(const char* name) {
    const char* v = std::getenv(name);
    return v && v[0] == '1';
}

// Per-head sigmoid output gate (in place): attn[s, h*head_dim+d] *=
// sigmoid(gate[s, h]). Same math as Spark-X2.5's gate (llama.cpp lfm3.cpp
// ggml_mul(attn_3d, sigmoid(gate_3d)) with the gate input being the normalized
// attention input).
void lfm3_headwise_sigmoid_gate_mul_cpu(float* attn, const float* gate, int seq_len, int num_heads,
                                        int head_dim) {
    for (int s = 0; s < seq_len; ++s) {
        for (int h = 0; h < num_heads; ++h) {
            float g = 1.0f / (1.0f + std::exp(-gate[s * num_heads + h]));
            float* head = attn + (size_t)s * num_heads * head_dim + h * head_dim;
            for (int d = 0; d < head_dim; ++d)
                head[d] *= g;
        }
    }
}

// LFM3 RoPE (CPU), NeoX split-half pairing: pair (d, d+head_dim/2).
// freq = theta^(-2d/head_dim) / factor[d] — factor divisor scaling exactly as
// llama.cpp's ggml rope (`theta/ff`, see ggml-cpu/ops.cpp rope_yarn_far elem
// math). LFM3 stores the partial-rotary mask in rope_freqs.weight: values 1e30
// drive freq ~ 0 => those dims stay frozen; SWA layers pass nullptr (full
// rotation with rope_theta_swa).
void rope_lfm3_cpu(const float* q_data, const float* k_data, float* q_out, float* k_out,
                   int seq_len, int num_heads, int num_kv_heads, int head_dim, int64_t start_pos,
                   float theta, const float* freq_factors) {
    const int half_dim = head_dim / 2;
    const int q_stride = num_heads * head_dim;
    const int k_stride = num_kv_heads * head_dim;
    for (int s = 0; s < seq_len; ++s) {
        const int64_t pos = start_pos + s;
        for (int h = 0; h < num_heads; ++h) {
            for (int d = 0; d < half_dim; ++d) {
                float freq = 1.0f / std::pow(theta, 2.0f * d / static_cast<float>(head_dim));
                if (freq_factors)
                    freq /= freq_factors[d];
                float angle = static_cast<float>(pos) * freq;
                float c = std::cos(angle);
                float sn = std::sin(angle);

                int q_idx0 = s * q_stride + h * head_dim + d;
                int q_idx1 = q_idx0 + half_dim;
                float q0 = q_data[q_idx0];
                float q1 = q_data[q_idx1];
                q_out[q_idx0] = q0 * c - q1 * sn;
                q_out[q_idx1] = q0 * sn + q1 * c;

                if (k_data && h < num_kv_heads) {
                    int k_idx0 = s * k_stride + h * head_dim + d;
                    int k_idx1 = k_idx0 + half_dim;
                    float k0 = k_data[k_idx0];
                    float k1 = k_data[k_idx1];
                    k_out[k_idx0] = k0 * c - k1 * sn;
                    k_out[k_idx1] = k0 * sn + k1 * c;
                }
            }
        }
    }
}

#ifdef USE_CUDA
// Device-aware contiguous row slice/concat for FP32 [N, H] CUDA tensors,
// used by the layer-local SWA ring chunked attention path.
TensorPtr slice_cuda_rows(const TensorPtr& t, int64_t row_start, int64_t row_count) {
    const int64_t H = t->shape()[1];
    auto out = std::make_shared<Tensor>(t->dtype(), std::vector<int64_t>{row_count, H},
                                        DeviceType::CUDA);
    const size_t row_bytes = static_cast<size_t>(H) * sizeof(float);
    cudaMemcpy(out->data(), static_cast<const uint8_t*>(t->data()) + row_start * row_bytes,
               static_cast<size_t>(row_count) * row_bytes, cudaMemcpyDeviceToDevice);
    return out;
}

TensorPtr concat_cuda_rows(const std::vector<TensorPtr>& parts) {
    const int64_t H = parts.front()->shape()[1];
    int64_t total = 0;
    for (const auto& p : parts)
        total += p->shape()[0];
    auto out = std::make_shared<Tensor>(parts.front()->dtype(),
                                        std::vector<int64_t>{total, H}, DeviceType::CUDA);
    const size_t row_bytes = static_cast<size_t>(H) * sizeof(float);
    uint8_t* dst = static_cast<uint8_t*>(out->data());
    for (const auto& p : parts) {
        const size_t bytes = static_cast<size_t>(p->shape()[0]) * row_bytes;
        cudaMemcpy(dst, p->data(), bytes, cudaMemcpyDeviceToDevice);
        dst += bytes;
    }
    return out;
}
#endif

}  // namespace

Lfm3Engine::Lfm3Engine(Model& model, InferenceContext& ctx) : Lfm2Engine(model, ctx) {}

bool Lfm3Engine::is_swa_layer(int layer_idx) const {
    const auto& cfg = model_.config();
    return layer_idx < static_cast<int>(cfg.swa_layers.size()) && cfg.swa_layers[layer_idx] == 1;
}

const float* Lfm3Engine::freq_factors_cpu() {
    if (!rope_freqs_)
        return nullptr;
    rope_freqs_cpu_ = ensure_cpu(rope_freqs_);
    return static_cast<const float*>(rope_freqs_cpu_->data());
}

#ifdef USE_CUDA
const float* Lfm3Engine::freq_factors_cuda(const TensorPtr& ref) {
    if (!rope_freqs_)
        return nullptr;
    if (rope_freqs_->device() == DeviceType::CUDA)
        return static_cast<const float*>(rope_freqs_->data());
    return nullptr;  // host factors: caller falls back to the CPU rope path
}
#endif

// =========================================================================
// Forward: LFM3 sandwich-norm block skeleton
//   h1 = hidden + rms(post_attention_norm, op_out)
//   h2 = h1 + rms(post_ffn_norm, ffn(rms(ffn_norm, h1)))
// (llama.cpp lfm3.cpp graph<>::forward)
// =========================================================================

bool Lfm3Engine::handles_ring_prefill_chunks() const {
    // Opt-in: split SWA ring KV writes/attention to window-sized chunks inside
    // attention_cuda, while FFN and non-ring layers run once at M = seq_len.
    // Only for contiguous KVCache (paged KV has its own ring handling).
    return env_flag("FORGE_RING_SPLIT_ATTN") && !(kv_memory_ && kv_memory_->is_paged()) &&
           kv_cache_.window_size() > 0 && !captures_layer_hiddens();
}

TensorPtr Lfm3Engine::forward_layer(const TensorPtr& hidden, const LayerExecutionContext& lctx) {
    const auto& cfg = lctx.config;
    const auto& lw = lctx.weights;

    if (!lw.attn_norm()) {
        LOG_ERROR("Lfm3Engine: layer " + std::to_string(lctx.layer_idx) + " missing attn_norm");
        return hidden;
    }

    auto normed = ops::rms_norm(hidden, lw.attn_norm(), cfg.rms_norm_eps);

    TensorPtr attn_out;
    if (lw.layer_type == LayerType::FullAttention) {
        if (lctx.device.type == DeviceType::CUDA) {
#ifdef USE_CUDA
            attn_out = attention_cuda(normed, lctx);
#else
            attn_out = attention_cpu(normed, lctx);
#endif
        } else {
            attn_out = attention_cpu(normed, lctx);
        }
    } else {
        if (lctx.device.type == DeviceType::CUDA) {
#ifdef USE_CUDA
            attn_out = shortconv_cuda(normed, lctx);
#else
            attn_out = shortconv_cpu(normed, lctx);
#endif
        } else {
            attn_out = shortconv_cpu(normed, lctx);
        }
    }
    if (!attn_out) {
        return hidden;
    }

    // Sandwich norm: post_attention_norm applies to the op output BEFORE the
    // residual add (so the residual input stays the raw layer input).
    TensorPtr h1;
    if (lw.post_attention_norm() && !env_flag("FORGE_LFM3_NO_SANDWICH")) {
        h1 = ops::add(hidden, ops::rms_norm(attn_out, lw.post_attention_norm(), cfg.rms_norm_eps));
    } else {
        h1 = ops::add(hidden, attn_out);
    }
    return apply_ffn(h1, lctx);
}

TensorPtr Lfm3Engine::apply_ffn(const TensorPtr& hidden_after_attn,
                                const LayerExecutionContext& lctx) {
    const auto& cfg = lctx.config;
    const auto& lw = lctx.weights;

    if (!lw.w1() || !lw.w3() || !lw.w2()) {
        return hidden_after_attn;
    }

    TensorPtr ffn_input = ops::rms_norm(hidden_after_attn, lw.ffn_norm(), cfg.rms_norm_eps);

    int seq_len = static_cast<int>(ffn_input->shape()[0]);
    TensorPtr ffn_out;
    {
        PERF_SCOPE("layer/ffn");
        ffn_out =
            FfnExecutor::apply(ffn_input, hidden_after_attn, cfg, lw, seq_len, lctx.device.type);
    }

    // Down-proj+residual fused kernels add the residual themselves; otherwise
    // norm the raw FFN output with post_ffw_norm (post_ffn_norm) before adding.
    if (!FfnExecutor::residual_fused(cfg, lw, seq_len, lctx.device.type)) {
        if (lw.post_ffn_norm() && !env_flag("FORGE_LFM3_NO_SANDWICH")) {
            ffn_out = ops::rms_norm(ffn_out, lw.post_ffn_norm(), cfg.rms_norm_eps);
        }
        return ops::add(hidden_after_attn, ffn_out);
    }
    return ffn_out;
}

// =========================================================================
// GQA attention layer (LFM3: SWA rope theta / freq factors + sigmoid gate)
// =========================================================================

TensorPtr Lfm3Engine::attention_cpu(const TensorPtr& normed, const LayerExecutionContext& lctx) {
    const auto& cfg = lctx.config;
    const auto& lw = lctx.weights;
    const int seq_len = lctx.seq_len();
    const int num_heads = cfg.num_heads;
    const int num_kv_heads = cfg.num_kv_heads;
    const int head_dim = cfg.head_dim;
    const int layer_idx = lctx.layer_idx;

    TensorPtr q, k, v;
    if (lw.attn_q()->dtype() == DataType::Q4_K && lw.attn_k()->dtype() == DataType::Q4_K &&
        lw.attn_v()->dtype() == DataType::Q4_K) {
        // Shared input: one quantization pass + one OpenMP region.
        auto qkv_fused =
            ops::matmul_transB_fused_qkv_q4_k(normed, lw.attn_q(), lw.attn_k(), lw.attn_v());
        int Nq = static_cast<int>(lw.attn_q()->shape()[0]);
        int Nk = static_cast<int>(lw.attn_k()->shape()[0]);
        int Nv = static_cast<int>(lw.attn_v()->shape()[0]);
        const int row_stride = Nq + Nk + Nv;
        const float* src = static_cast<const float*>(qkv_fused->data());
        q = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{seq_len, Nq},
                                     DeviceType::CPU);
        k = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{seq_len, Nk},
                                     DeviceType::CPU);
        v = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{seq_len, Nv},
                                     DeviceType::CPU);
        for (int s = 0; s < seq_len; ++s) {
            const float* row = src + s * row_stride;
            std::memcpy(static_cast<float*>(q->data()) + s * Nq, row, Nq * sizeof(float));
            std::memcpy(static_cast<float*>(k->data()) + s * Nk, row + Nq, Nk * sizeof(float));
            std::memcpy(static_cast<float*>(v->data()) + s * Nv, row + Nq + Nk, Nv * sizeof(float));
        }
    } else {
        q = ensure_cpu(ops::matmul_transB(normed, lw.attn_q()));
        k = ensure_cpu(ops::matmul_transB(normed, lw.attn_k()));
        v = ensure_cpu(ops::matmul_transB(normed, lw.attn_v()));
    }

    if (lw.attn_q_norm()) {
        per_head_rms_norm_cpu(static_cast<float*>(q->data()),
                              load_head_norm_weight(lw.attn_q_norm(), head_dim).data(), seq_len,
                              num_heads, head_dim, cfg.rms_norm_eps);
    }
    if (lw.attn_k_norm()) {
        per_head_rms_norm_cpu(static_cast<float*>(k->data()),
                              load_head_norm_weight(lw.attn_k_norm(), head_dim).data(), seq_len,
                              num_kv_heads, head_dim, cfg.rms_norm_eps);
    }

    // RoPE: SWA layers rotate fully with rope_theta_swa; full-attention layers
    // use rope_theta with the global rope_freqs divisors (partial rotary).
    {
        PERF_SCOPE("layer/rope");
        const bool swa = is_swa_layer(layer_idx);
        const float theta = swa ? cfg.rope_theta_swa : cfg.rope_theta;
        if (!swa && !rope_freqs_)
            rope_freqs_ = model_.weights().get("rope_freqs");
        const float* factors =
            (!swa && !env_flag("FORGE_LFM3_NO_FACTORS")) ? freq_factors_cpu() : nullptr;
        auto q_rope = std::make_shared<Tensor>(DataType::FP32, q->shape(), DeviceType::CPU);
        auto k_rope = std::make_shared<Tensor>(DataType::FP32, k->shape(), DeviceType::CPU);
        rope_lfm3_cpu(static_cast<const float*>(q->data()), static_cast<const float*>(k->data()),
                      static_cast<float*>(q_rope->data()), static_cast<float*>(k_rope->data()),
                      seq_len, num_heads, num_kv_heads, head_dim, lctx.rope_pos(), theta, factors);
        q = q_rope;
        k = k_rope;
    }

    // ---- KV write (storage-aware: paged PagedKVStorage or contiguous KVCache) ----
    if (kv_memory_) {
        if (!kv_memory_->write_kv(layer_idx, lctx.seq_id(), lctx.start_pos(), seq_len, k, v)) {
            throw std::runtime_error("lfm3: KV write failed at layer " + std::to_string(layer_idx) +
                                     " (paged page pool exhausted or invalid seq)");
        }
    } else {
        if (kv_cache_.update(layer_idx, lctx.seq_id(), lctx.start_pos(), k, v, seq_len) < 0) {
            throw std::runtime_error("lfm3: KV cache overflow at layer " +
                                     std::to_string(layer_idx) +
                                     ": write_pos=" + std::to_string(lctx.start_pos()) +
                                     " seq_len=" + std::to_string(seq_len));
        }
    }

    TensorPtr attn_out;
    {
        PERF_SCOPE("layer/attention");
        attn_out = attn_.attend(q, cfg, layer_idx, seq_len, DeviceType::CPU, nullptr, lctx.seq_id(),
                                /*causal=*/true);
    }

    // ---- Per-head sigmoid output gate (gate input = normalized attn input) ----
    if (!env_flag("FORGE_LFM3_NO_GATE")) {
        PERF_SCOPE("layer/attn_gate");
        auto gate = ensure_cpu(ops::matmul_transB(normed, lw.attn_gate()));  // [T, n_head]
        if (env_flag("FORGE_LFM3_GATE_ONES")) {
            // Identity-gate ablation: sigmoid(0)=1 exact value in the buffer.
            std::memset(static_cast<float*>(gate->data()), 0,
                        (size_t)seq_len * num_heads * sizeof(float));
        }
        if (env_flag("FORGE_LFM3_DUMP") && (seq_len == 1 || seq_len == 6)) {
            static bool dumped = false;
            static bool dumped_prefill = false;
            bool& slot = seq_len == 1 ? dumped : dumped_prefill;
            const char* path = seq_len == 1 ? "/tmp/opencode/lfm3_gate.bin"
                                            : "/tmp/opencode/lfm3_gate_prefill.bin";
            if (!slot && layer_idx == 2) {
                slot = true;
                FILE* f = std::fopen(path, "wb");
                if (f) {
                    std::fwrite(static_cast<const float*>(normed->data()), 4,
                                (size_t)seq_len * cfg.hidden_dim, f);
                    std::fwrite(static_cast<const float*>(gate->data()), 4,
                                (size_t)seq_len * num_heads, f);
                    std::fclose(f);
                }
            }
        }
        attn_out = ensure_cpu(attn_out);
        lfm3_headwise_sigmoid_gate_mul_cpu(static_cast<float*>(attn_out->data()),
                                           static_cast<const float*>(gate->data()), seq_len,
                                           num_heads, head_dim);
    }

    return ops::matmul_transB(attn_out, lw.attn_output());
}

#ifdef USE_CUDA
TensorPtr Lfm3Engine::attention_cuda(const TensorPtr& normed, const LayerExecutionContext& lctx) {
    const auto& cfg = lctx.config;
    const auto& lw = lctx.weights;
    const int seq_len = lctx.seq_len();
    const int num_heads = cfg.num_heads;
    const int num_kv_heads = cfg.num_kv_heads;
    const int head_dim = cfg.head_dim;
    const int layer_idx = lctx.layer_idx;

    cudaStream_t stream = 0;

    auto to_gpu = [](const TensorPtr& t) { return restore_device(t, DeviceType::CUDA); };

    TensorPtr q, k, v;
    bool qkv_fused = false;
    // Prefill Q/K/V share the same activation tensor; the llama-style stream-k
    // path quantizes it once for all three GEMMs instead of three times.
    if (seq_len > 1 && normed && normed->device() == DeviceType::CUDA &&
        normed->dtype() == DataType::FP32 && normed->shape().size() == 2 && lw.attn_q() &&
        lw.attn_k() && lw.attn_v() && lw.attn_q()->dtype() == DataType::Q8_0 &&
        lw.attn_k()->dtype() == DataType::Q8_0 && lw.attn_v()->dtype() == DataType::Q8_0 &&
        lw.attn_q()->device() == DeviceType::CUDA &&
        lw.attn_k()->device() == DeviceType::CUDA &&
        lw.attn_v()->device() == DeviceType::CUDA && lw.attn_q()->shape().size() == 2 &&
        lw.attn_k()->shape().size() == 2 && lw.attn_v()->shape().size() == 2 &&
        !env_flag("FORGE_NO_FUSED_QKV_Q8_0_LLAMA") && !std::getenv("FORGE_AUTOTUNE")) {
        const int M = seq_len;
        const int K = static_cast<int>(normed->shape()[1]);
        const int Nq = static_cast<int>(lw.attn_q()->shape()[0]);
        const int Nk = static_cast<int>(lw.attn_k()->shape()[0]);
        const int Nv = static_cast<int>(lw.attn_v()->shape()[0]);
        bool tc_ok = static_cast<int>(lw.attn_q()->shape()[1]) == K &&
                     static_cast<int>(lw.attn_k()->shape()[1]) == K &&
                     static_cast<int>(lw.attn_v()->shape()[1]) == K && Nq > 0 && Nk > 0 && Nv > 0;
        // Only fuse when the kernel selector would pick the llama stream-k path
        // for all three projections (respects policy/calibration/env overrides).
        const int Ns[3] = {Nq, Nk, Nv};
        for (int t = 0; t < 3 && tc_ok; ++t) {
            KernelProblem prob;
            prob.domain = KernelDomain::MatMul;
            prob.dtype = DataType::Q8_0;
            prob.M = M;
            prob.N = Ns[t];
            prob.K = K;
            tc_ok = select_kernel_cached(prob) == KernelVariant::MMQ_TENSORCORE;
        }
        if (tc_ok) {
            auto q_t = std::make_shared<Tensor>(
                DataType::FP32, std::vector<int64_t>{seq_len, Nq}, DeviceType::CUDA);
            auto k_t = std::make_shared<Tensor>(
                DataType::FP32, std::vector<int64_t>{seq_len, Nk}, DeviceType::CUDA);
            auto v_t = std::make_shared<Tensor>(
                DataType::FP32, std::vector<int64_t>{seq_len, Nv}, DeviceType::CUDA);
            if (forge::cuda::launch_mmq_q8_0_llama_qkv(
                    static_cast<const float*>(normed->data()), lw.attn_q()->data(),
                    lw.attn_k()->data(), lw.attn_v()->data(), static_cast<float*>(q_t->data()),
                    static_cast<float*>(k_t->data()), static_cast<float*>(v_t->data()), Nq, Nk, Nv,
                    M, K, stream)) {
                q = q_t;
                k = k_t;
                v = v_t;
                qkv_fused = true;
            }
        }
    }
    if (!qkv_fused) {
        q = ops::matmul_transB(normed, lw.attn_q());
        k = ops::matmul_transB(normed, lw.attn_k());
        v = ops::matmul_transB(normed, lw.attn_v());
    }

    if (lw.attn_q_norm()) {
        auto q_norm_w = to_gpu(lw.attn_q_norm());
        forge::cuda::launch_rms_norm(static_cast<const float*>(q->data()),
                                     static_cast<const float*>(q_norm_w->data()),
                                     static_cast<float*>(q->data()), seq_len * num_heads, head_dim,
                                     cfg.rms_norm_eps, stream);
    }
    if (lw.attn_k_norm()) {
        auto k_norm_w = to_gpu(lw.attn_k_norm());
        forge::cuda::launch_rms_norm(static_cast<const float*>(k->data()),
                                     static_cast<const float*>(k_norm_w->data()),
                                     static_cast<float*>(k->data()), seq_len * num_kv_heads,
                                     head_dim, cfg.rms_norm_eps, stream);
    }

    // RoPE: SWA layers rotate fully with rope_theta_swa; full-attention layers
    // use rope_theta with the global rope_freqs divisors (partial rotary).
    {
        PERF_SCOPE("layer/rope");
        const bool swa = is_swa_layer(layer_idx);
        const float theta = swa ? cfg.rope_theta_swa : cfg.rope_theta;
        if (!swa && !rope_freqs_)
            rope_freqs_ = model_.weights().get("rope_freqs");
        const bool use_gpu_factors = !swa && rope_freqs_ && !env_flag("FORGE_LFM3_NO_FACTORS") &&
                                     rope_freqs_->device() == DeviceType::CUDA;
        if (env_flag("FORGE_LFM3_DUMP_FACTORS") && !swa && rope_freqs_) {
            auto rf_host = ensure_cpu(rope_freqs_);
            const float* fv = static_cast<const float*>(rf_host->data());
            std::fprintf(stderr, "[factors] numel=%d dev=%d :", (int)rf_host->numel(),
                         (int)rope_freqs_->device());
            for (int i = 0; i < 6 && i < (int)rf_host->numel(); ++i)
                std::fprintf(stderr, " %.6g", fv[i]);
            std::fprintf(stderr, "\n");
        }
        if (use_gpu_factors) {
            const float* d_factors = static_cast<const float*>(rope_freqs_->data());
            auto q_rope = std::make_shared<Tensor>(DataType::FP32, q->shape(), DeviceType::CUDA);
            auto k_rope = std::make_shared<Tensor>(DataType::FP32, k->shape(), DeviceType::CUDA);
            forge::cuda::launch_rope_lfm3_gqa(
                static_cast<const float*>(q->data()), static_cast<const float*>(k->data()),
                static_cast<float*>(q_rope->data()), static_cast<float*>(k_rope->data()), num_heads,
                num_kv_heads, head_dim, seq_len, lctx.rope_pos(), theta, d_factors, stream);
            q = q_rope;
            k = k_rope;
        } else {
            // SWA layers (no factors): plain full-rotation rope, still 1/sqrt
            // free, so reuse the lfm3 launcher with null factors.
            auto q_rope = std::make_shared<Tensor>(DataType::FP32, q->shape(), DeviceType::CUDA);
            auto k_rope = std::make_shared<Tensor>(DataType::FP32, k->shape(), DeviceType::CUDA);
            forge::cuda::launch_rope_lfm3_gqa(
                static_cast<const float*>(q->data()), static_cast<const float*>(k->data()),
                static_cast<float*>(q_rope->data()), static_cast<float*>(k_rope->data()), num_heads,
                num_kv_heads, head_dim, seq_len, lctx.rope_pos(), theta, nullptr, stream);
            q = q_rope;
            k = k_rope;
        }
    }

    // ---- KV write + attention ----
    // Layer-local SWA ring chunking (FORGE_RING_SPLIT_ATTN): QKV/norm/RoPE above
    // ran once at M = seq_len; only the ring layer's KV write + attention are
    // split into window-sized chunks (chunk == window keeps the physical ring
    // layout in logical order, so the fused FA2 prefill reads it linearly). This
    // is numerically identical to forward_layers' whole-layer chunked prefill
    // for ring layers, while FFN and all non-ring layers run once at full M.
    TensorPtr attn_out;
    const bool split_ring = handles_ring_prefill_chunks() && is_swa_layer(layer_idx) &&
                            seq_len > kv_cache_.window_size();
    if (split_ring) {
        const int win = kv_cache_.window_size();
        std::vector<TensorPtr> parts;
        parts.reserve((seq_len + win - 1) / win);
        for (int off = 0; off < seq_len; off += win) {
            const int len = std::min(win, seq_len - off);
            auto kc = slice_cuda_rows(k, off, len);
            auto vc = slice_cuda_rows(v, off, len);
            auto qc = slice_cuda_rows(q, off, len);
            if (kv_cache_.update(layer_idx, lctx.seq_id(), lctx.start_pos() + off, kc, vc, len) <
                0) {
                throw std::runtime_error("lfm3: ring KV overflow at layer " +
                                         std::to_string(layer_idx) + " pos=" +
                                         std::to_string(lctx.start_pos() + off));
            }
            PERF_SCOPE("layer/attention");
            parts.push_back(attn_.attend(qc, cfg, layer_idx, len, DeviceType::CUDA, nullptr,
                                         lctx.seq_id(), /*causal=*/true, stream));
        }
        attn_out = concat_cuda_rows(parts);
    } else {
        if (kv_memory_) {
            if (!kv_memory_->write_kv(layer_idx, lctx.seq_id(), lctx.start_pos(), seq_len, k, v)) {
                throw std::runtime_error("lfm3: KV write failed at layer " +
                                         std::to_string(layer_idx) +
                                         " (paged page pool exhausted or invalid seq)");
            }
        } else {
            if (kv_cache_.update(layer_idx, lctx.seq_id(), lctx.start_pos(), k, v, seq_len) < 0) {
                throw std::runtime_error("lfm3: KV cache overflow at layer " +
                                         std::to_string(layer_idx) +
                                         ": write_pos=" + std::to_string(lctx.start_pos()) +
                                         " seq_len=" + std::to_string(seq_len));
            }
        }
        {
            PERF_SCOPE("layer/attention");
            attn_out = attn_.attend(q, cfg, layer_idx, seq_len, DeviceType::CUDA, nullptr,
                                    lctx.seq_id(), /*causal=*/true, stream);
        }
    }

    // ---- Per-head sigmoid output gate (gate input = normalized attn input) ----
    if (!env_flag("FORGE_LFM3_NO_GATE")) {
        PERF_SCOPE("layer/attn_gate");
        auto gate = ops::matmul_transB(normed, lw.attn_gate());  // [T, n_head]
        if (attn_out->device() == DeviceType::CUDA && gate->device() == DeviceType::CUDA) {
            forge::cuda::launch_headwise_sigmoid_gate_mul(static_cast<float*>(attn_out->data()),
                                                          static_cast<const float*>(gate->data()),
                                                          seq_len, num_heads, head_dim, stream);
            if (env_flag("FORGE_LFM3_SYNC_GATE"))
                cudaStreamSynchronize(stream);
        } else {
            auto attn_cpu = ensure_cpu(attn_out);
            auto gate_cpu = ensure_cpu(gate);
            lfm3_headwise_sigmoid_gate_mul_cpu(static_cast<float*>(attn_cpu->data()),
                                               static_cast<const float*>(gate_cpu->data()), seq_len,
                                               num_heads, head_dim);
            attn_out = restore_device(attn_cpu, DeviceType::CUDA);
        }
    }

    return ops::matmul_transB(attn_out, lw.attn_output());
}
#endif

}  // namespace forge
