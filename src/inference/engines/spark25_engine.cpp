#include "forge/engines/spark25_engine.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "forge/cuda_kernels.h"
#include "forge/inference_batch.h"
#include "forge/inference/layers/attention_executor.h"
#include "forge/inference/layers/ffn_executor.h"
#include "forge/inference/layers/paged_decode_batch.h"
#include "forge/inference/tensor_device_utils.h"
#include "forge/logger.h"
#include "forge/operators.h"
#include "forge/perf_profiler.h"

#include <vector>

namespace forge {

namespace {

// Split-half partial RoPE: 旋转前 n_rot 维 (配对 x[d], x[d + n_rot/2]),
// dims [n_rot, head_dim) 原样拷贝。Spark-X2.5 全注意力层 n_rot=64 (head_dim=256),
// SWA 层 n_rot=256 (= head_dim, 全旋转)。
void rope_partial_cpu(const float* x, float* out, int seq_len, int num_heads, int head_dim,
                      int n_rot, int64_t pos, float theta) {
    const int half_rot = n_rot / 2;
    const int stride = num_heads * head_dim;
    for (int s = 0; s < seq_len; ++s) {
        const int64_t p = pos + s;
        for (int h = 0; h < num_heads; ++h) {
            float* head_out = out + (size_t)s * stride + h * head_dim;
            const float* head_in = x + (size_t)s * stride + h * head_dim;
            for (int d = 0; d < head_dim; ++d) {
                if (d >= n_rot) {
                    head_out[d] = head_in[d];
                } else if (d < half_rot) {
                    float freq = 1.0f / std::pow(theta, 2.0f * d / static_cast<float>(n_rot));
                    float angle = static_cast<float>(p) * freq;
                    float c = std::cos(angle);
                    float sn = std::sin(angle);
                    float x0 = head_in[d];
                    float x1 = head_in[d + half_rot];
                    head_out[d] = x0 * c - x1 * sn;
                    head_out[d + half_rot] = x0 * sn + x1 * c;
                }
                // d in [half_rot, n_rot): 已由配对 owner 写入
            }
        }
    }
}

// Per-head sigmoid 门控 (原地): attn[s, h*head_dim+d] *= sigmoid(gate[s, h])。
// sigmoid 融合在乘法里 (ops::sigmoid 未实现)。
void headwise_sigmoid_gate_mul_cpu(float* attn, const float* gate, int seq_len, int num_heads,
                                   int head_dim) {
    for (int s = 0; s < seq_len; ++s) {
        for (int h = 0; h < num_heads; ++h) {
            float gv = gate[s * num_heads + h];
            float g = 1.0f / (1.0f + std::exp(-gv));
            float* head = attn + (size_t)s * num_heads * head_dim + h * head_dim;
            for (int d = 0; d < head_dim; ++d)
                head[d] *= g;
        }
    }
}

}  // namespace

Spark25Engine::Spark25Engine(Model& model, InferenceContext& ctx)
    : TransformerEngine(model, ctx) {
    if (!init_weights()) {
        throw std::runtime_error("Spark25Engine: failed to initialize weights");
    }
}

bool Spark25Engine::init_weights() {
    return weights_.init(model_.weights(), model_.config());
}

void Spark25Engine::init_kv_cache(const ModelConfig& cfg) {
    if (kv_cache_initialized())
        return;

    // Paged batch path: delegate to base, which builds the paged storage and
    // installs SlidingWindow layer policies for SWA layers. The per-sequence
    // fallback (bs=1) also reads from kv_memory_, so the contiguous per-layer
    // kv_cache_ is intentionally left unallocated here to avoid splitting a
    // sequence's KV across two backends as concurrency shifts between bs=1 and
    // bs>1.
    if (kv_memory_ && kv_memory_->is_paged()) {
        // reset_kv_cache() clears the memory "initialized" flag but keeps the
        // paged page slabs allocated (contents only). Re-running the base
        // init_kv_cache() here would call set_layer_policies() for the 27 SWA
        // layers, which zeroes layer_pools_[].max_pages and makes
        // PagedKVStorage::init() think the geometry changed -> it cudaFree()s
        // and reallocates every layer slab. Under continuous batching that
        // yanks the KV pages out from under the other in-flight sequences
        // (crash / hang). Once the pool exists, just restore the flag.
        if (kv_memory_->nbytes() > 0) {
            set_kv_cache_initialized(true);
            return;
        }
        TransformerEngine::init_kv_cache(cfg);
        return;
    }

    if (kv_cache_.nbytes() > 0 && kv_cache_.max_seq_len() > 0) {
        LOG_INFO("KV cache reusing resident buffers: max_seq_len=" +
                 std::to_string(kv_cache_.max_seq_len()) + ", " +
                 std::to_string(kv_cache_.nbytes() / (1024 * 1024)) + " MB");
        set_kv_cache_initialized(true);
        return;
    }

    int kv_max_seq = kv_cache_max_seq_len_ > 0 ? kv_cache_max_seq_len_ : cfg.max_seq_len;
    const int KV_MAX_SEQ_CAP = 4096;
    if (kv_cache_max_seq_len_ <= 0 && kv_max_seq > KV_MAX_SEQ_CAP) {
        LOG_INFO("Capping KV cache max_seq_len from " + std::to_string(kv_max_seq) + " to " +
                 std::to_string(KV_MAX_SEQ_CAP) + " to avoid OOM");
        kv_max_seq = KV_MAX_SEQ_CAP;
    }
    if (kv_max_seq < cfg.n_swa) {
        // SWA ring buffer 至少要容纳一个完整窗口
        kv_max_seq = cfg.n_swa;
    }

    DeviceType kv_dev;
    if (ctx_.params().offload_kqv) {
        bool all_layers_cuda = !layer_devices_.empty();
        for (const auto& t : layer_devices_) {
            if (!t.is_cuda()) {
                all_layers_cuda = false;
                break;
            }
        }
        kv_dev = all_layers_cuda ? DeviceType::CUDA : DeviceType::CPU;
    } else {
        kv_dev = DeviceType::CPU;
    }

    // 所有层同几何: n_kv_heads * head_dim (4 * 256)
    std::vector<int> kv_dims(cfg.num_layers, cfg.num_kv_heads * cfg.head_dim);

    LOG_INFO("KV cache init (Spark25 per-layer): layers=" + std::to_string(cfg.num_layers) +
             ", max_seq_len=" + std::to_string(kv_max_seq) +
             ", dev=" + (kv_dev == DeviceType::CUDA ? "CUDA" : "CPU") +
             ", n_swa=" + std::to_string(cfg.n_swa));

    // Pass the resolved K/V type config, like TransformerEngine::init_kv_cache
    // does for init_quantized(). The old call relied on init_per_layer()'s
    // default {} (FP32), which made --kv-cache-dtype (and -ctk/-ctv) a silent
    // no-op for Spark2_5 on the contiguous path, while the paged path delegated
    // to the base and honored them -- the two paths disagreed.
    //
    // DEFAULT-BEHAVIOUR DECISION: align with the global default (f16), i.e. the
    // same value every other architecture gets. The implicit FP32 cache was an
    // accident of this bug, not a deliberate choice; f16 halves KV VRAM. Users
    // who need the old behaviour can pass --kv-cache-dtype fp32 explicitly.
    kv_cache_.init_per_layer(cfg.num_layers, kv_dims, kv_max_seq, kv_dev, {},
                             kv_cache_type_config_);

    // SWA 层用 ring buffer 逐出; 全注意力层线性增长
    if (cfg.n_swa > 0) {
        std::vector<KVLayerPolicy> policies(cfg.num_layers, KVLayerPolicy::Full);
        for (int i = 0; i < cfg.num_layers; ++i) {
            if (i < (int)cfg.swa_layers.size() && cfg.swa_layers[i] == 1)
                policies[i] = KVLayerPolicy::SlidingWindow;
        }
        kv_cache_.set_layer_policies(policies, cfg.n_swa);
    }
    if (!layer_devices_.empty()) {
        kv_cache_.set_layer_devices(layer_devices_);
    }
    set_kv_cache_initialized(true);

    LOG_INFO("KV cache initialized successfully, actual size: " +
             std::to_string(kv_cache_.nbytes() / (1024 * 1024)) + " MB");
}

TensorPtr Spark25Engine::forward_layer(const TensorPtr& hidden, const LayerExecutionContext& lctx) {
    const auto& cfg = lctx.config;
    const auto& lw = lctx.weights;
    const int seq_len = lctx.seq_len();
    const DeviceType dev = lctx.device.type;

    // ---- 1. Pre-attention norm (门控输入也用它) ----
    TensorPtr normed = ops::rms_norm(hidden, lw.attn_norm(), cfg.rms_norm_eps);

    // ---- 2-7. Attention block (shared with the graph path) ----
    TensorPtr attn_proj = graph_attention_block(normed, lctx);

    // ---- 8. Output projection residual + FFN ----
    auto ffn_inp = ops::add(hidden, attn_proj);
    TensorPtr ffn_normed = ops::rms_norm(ffn_inp, lw.ffn_norm(), cfg.rms_norm_eps);
    TensorPtr ffn_out = FfnExecutor::apply(ffn_normed, ffn_inp, cfg, lw, seq_len, dev);
    if (FfnExecutor::residual_fused(cfg, lw, seq_len, dev)) {
        return ffn_out;  // 融合 kernel 已加残差
    }
    return ops::add(ffn_inp, ffn_out);
}

TensorPtr Spark25Engine::graph_attention_block(const TensorPtr& normed,
                                               const LayerExecutionContext& lctx) {
    const auto& cfg = lctx.config;
    const auto& lw = lctx.weights;
    const int layer_idx = lctx.layer_idx;
    const int seq_len = lctx.seq_len();
    const int64_t rope_pos = lctx.rope_pos();
    const DeviceType dev = lctx.device.type;
    const int num_heads = cfg.num_heads;
    const int num_kv_heads = cfg.num_kv_heads;
    const int head_dim = cfg.head_dim;

    bool is_swa = (layer_idx < (int)cfg.swa_layers.size() && cfg.swa_layers[layer_idx] == 1);
    int n_rot = is_swa ? (cfg.rope_dim_count_swa > 0 ? cfg.rope_dim_count_swa : cfg.head_dim)
                       : (cfg.rope_dim_count > 0 ? cfg.rope_dim_count : cfg.head_dim);
    float theta = is_swa ? cfg.rope_theta_swa : cfg.rope_theta;

    // ---- 2. QKV projection (loader 已把 fused attn_qkv 切分为 wq/wk/wv) ----
    TensorPtr q, k, v;
    {
        q = ops::matmul_transB(normed, lw.wq());
        k = ops::matmul_transB(normed, lw.wk());
        v = ops::matmul_transB(normed, lw.wv());
    }

    // ---- Batch decode (paged KV): partial RoPE per-row + paged write/attend ----
#ifdef USE_CUDA
    const bool batch_decode =
        lctx.request.batch && lctx.request.batch->is_decode();
#else
    const bool batch_decode = false;
#endif
    if (batch_decode) {
#ifdef USE_CUDA
        const auto& batch = *lctx.request.batch;
        const int bs = batch.size();
        const int q_hidden = num_heads * head_dim;
        const int kv_hidden = num_kv_heads * head_dim;

        // Partial RoPE with per-row positions. Decode rows are independent
        // single-token rows, so we loop the existing single-row kernel
        // (no new rows kernel needed).
        TensorPtr q_rope = std::make_shared<Tensor>(DataType::FP32, q->shape(), DeviceType::CUDA);
        TensorPtr k_rope = std::make_shared<Tensor>(DataType::FP32, k->shape(), DeviceType::CUDA);
        for (int i = 0; i < bs; ++i) {
            const auto& item = batch.items[static_cast<size_t>(i)];
            int64_t pos = item.positions.empty() ? item.start_pos : item.positions[0];
            cuda::launch_rope_partial_gqa(
                static_cast<const float*>(q->data()) + (size_t)i * q_hidden,
                static_cast<const float*>(k->data()) + (size_t)i * kv_hidden,
                static_cast<float*>(q_rope->data()) + (size_t)i * q_hidden,
                static_cast<float*>(k_rope->data()) + (size_t)i * kv_hidden, num_heads,
                num_kv_heads, head_dim, n_rot, 1, pos, theta);
        }

        // Paged write + attention. SWA layers clip the visible window via
        // host_starts; the paged storage's SlidingWindow policy also evicts old
        // pages, so attending the retained segment already respects SWA.
        std::vector<int32_t> starts;
        BatchKvWindow window;
        if (is_swa) {
            starts.resize(static_cast<size_t>(bs), 0);
            for (int i = 0; i < bs; ++i) {
                const auto& item = batch.items[static_cast<size_t>(i)];
                int64_t pos = item.positions.empty() ? item.start_pos : item.positions[0];
                int64_t start = pos - (int64_t)cfg.n_swa + 1;
                starts[static_cast<size_t>(i)] = start > 0 ? static_cast<int32_t>(start) : 0;
            }
            window.host_starts = starts.data();
        }
        TensorPtr attn_out = paged_kv_write_and_attend_rows(
            kv_memory_.get(), kv_memory_->storage(), layer_idx, q_rope, k_rope, v, batch, nullptr,
            bs, num_heads, num_kv_heads, head_dim, &window);
        if (!attn_out)
            throw std::runtime_error("Spark25 batch decode: paged attention unavailable");

        // Per-head sigmoid output gate (batch-leading [bs, num_heads*head_dim]).
        TensorPtr gate = ops::matmul_transB(normed, lw.attn_gate());  // [bs, num_heads] F32
        cuda::launch_headwise_sigmoid_gate_mul(static_cast<float*>(attn_out->data()),
                                               static_cast<const float*>(gate->data()), bs,
                                               num_heads, head_dim);

        return ops::matmul_transB(attn_out, lw.wo());
#else
        (void)batch_decode;
#endif
    }

    // ---- Non-batch (per-sequence): existing per-layer cache, or paged KV ----
    // ---- 3. RoPE (每层 n_rot / theta 不同) ----
    TensorPtr q_rope, k_rope;
    {
#ifdef USE_CUDA
        if (dev == DeviceType::CUDA && q->device() == DeviceType::CUDA &&
            k->device() == DeviceType::CUDA) {
            q_rope = std::make_shared<Tensor>(DataType::FP32, q->shape(), DeviceType::CUDA);
            k_rope = std::make_shared<Tensor>(DataType::FP32, k->shape(), DeviceType::CUDA);
            cuda::launch_rope_partial_gqa(static_cast<const float*>(q->data()),
                                          static_cast<const float*>(k->data()),
                                          static_cast<float*>(q_rope->data()),
                                          static_cast<float*>(k_rope->data()), num_heads,
                                          num_kv_heads, head_dim, n_rot, seq_len, rope_pos, theta);
        } else
#endif
        {
            q = ensure_cpu(q);
            k = ensure_cpu(k);
            q_rope = std::make_shared<Tensor>(DataType::FP32, q->shape(), DeviceType::CPU);
            k_rope = std::make_shared<Tensor>(DataType::FP32, k->shape(), DeviceType::CPU);
            rope_partial_cpu(static_cast<const float*>(q->data()),
                             static_cast<float*>(q_rope->data()), seq_len, num_heads, head_dim,
                             n_rot, rope_pos, theta);
            rope_partial_cpu(static_cast<const float*>(k->data()),
                             static_cast<float*>(k_rope->data()), seq_len, num_kv_heads, head_dim,
                             n_rot, rope_pos, theta);
            if (dev == DeviceType::CUDA) {
                auto q_dev = std::make_shared<Tensor>(DataType::FP32, q_rope->shape(),
                                                      DeviceType::CUDA);
                auto k_dev = std::make_shared<Tensor>(DataType::FP32, k_rope->shape(),
                                                      DeviceType::CUDA);
                q_dev->copy_from(*q_rope);
                k_dev->copy_from(*k_rope);
                q_rope = q_dev;
                k_rope = k_dev;
            }
        }
    }

    // ---- 4. KV cache update + 5. Attention ----
    TensorPtr attn_out;
    if (kv_memory_ && kv_memory_->is_paged()) {
        // Paged per-seq: write KV then attend from paged storage. SWA is handled
        // by the storage's SlidingWindow policy (only the window's pages are
        // retained). Keeping the sequence on kv_memory_ even at bs=1 avoids
        // splitting its KV across two backends as concurrency shifts.
        if (!kv_memory_->write_kv(layer_idx, lctx.seq_id(), lctx.start_pos(), seq_len, k_rope,
                                  v)) {
            throw std::runtime_error(
                "Spark25: paged KV write failed at layer " + std::to_string(layer_idx) +
                " seq=" + std::to_string(lctx.seq_id()) +
                " start_pos=" + std::to_string(lctx.start_pos()));
        }
        AttentionExecutor attn(kv_cache_);
        attn.set_storage(&kv_memory_->storage());
        attn_out = attn.attend(q_rope, cfg, layer_idx, seq_len, dev, nullptr, lctx.seq_id(),
                               /*causal=*/true);
    } else {
        if (kv_cache_.update(layer_idx, lctx.seq_id(), lctx.start_pos(), k_rope, v, seq_len) < 0) {
            throw std::runtime_error(
                "KV cache overflow at layer " + std::to_string(layer_idx) +
                ": write_pos=" + std::to_string(lctx.start_pos()) +
                " seq_len=" + std::to_string(seq_len) +
                " exceeds max_seq_len=" + std::to_string(kv_cache_.max_seq_len()));
        }
        if (kv_cache_.use_ring_buffer(layer_idx)) {
            // SWA 的滑动窗口由 KV cache 的 ring buffer 处理, get_key_filled()/filled()
            // 已只返回最后 window_size 个位置, 这里不再手工切片 (同 Gemma4Engine)。
            // 融合量化解码内核按物理连续 d_q_key_cache 线性读取、不旋转, 对 ring 层会
            // 读错序, 因此 ring 层保留物化路径 (与改动前一致)。
            // 非 FP32 KV (f16/q8_0/q4_k/...) 的 FP32 物化视图由 dequantize_layer()
            // 增量生成; 缺了它 get_key_filled() 返回 nullptr 导致 attention 崩溃。
            // FP32 时该函数是 no-op (与改动前一致), 其他引擎 (generic/gemma4) 的
            // 物化路径同样先调用它。
            kv_cache_.dequantize_layer(layer_idx);
            int total_len = kv_cache_.filled(layer_idx);
            auto k_c = kv_cache_.get_key_filled(layer_idx);
            auto v_c = kv_cache_.get_value_filled(layer_idx);

            if (dev == DeviceType::CUDA && k_c && k_c->device() == DeviceType::CPU) {
                auto k_cuda =
                    std::make_shared<Tensor>(DataType::FP32, k_c->shape(), DeviceType::CUDA);
                k_cuda->copy_from(*k_c);
                k_c = k_cuda;
                auto v_cuda =
                    std::make_shared<Tensor>(DataType::FP32, v_c->shape(), DeviceType::CUDA);
                v_cuda->copy_from(*v_c);
                v_c = v_cuda;
            }

            attn_out = ops::scaled_dot_product_attention_2d_gqa(q_rope, k_c, v_c, seq_len, total_len,
                                                                num_heads, num_kv_heads, head_dim,
                                                                nullptr, true);
        } else {
            // 非 ring 层走统一 M5 能力表 (AttentionExecutor::attend ->
            // choose_attention_path), 受 FORGE_ATTN_BACKEND 覆盖影响; Q4_K +
            // head_dim==256 可选 fused_q4_k 解码内核。与 paged 分支调用形式一致。
            AttentionExecutor attn(kv_cache_);
            attn_out = attn.attend(q_rope, cfg, layer_idx, seq_len, dev, nullptr, lctx.seq_id(),
                                   /*causal=*/true);
        }
    }

    // ---- 6. Per-head sigmoid 输出门控 (门控输入 = 归一化后的输入) ----
    {
        auto gate = ops::matmul_transB(normed, lw.attn_gate());  // [T, n_head] F32
#ifdef USE_CUDA
        if (dev == DeviceType::CUDA && attn_out->device() == DeviceType::CUDA &&
            gate->device() == DeviceType::CUDA) {
            cuda::launch_headwise_sigmoid_gate_mul(static_cast<float*>(attn_out->data()),
                                                   static_cast<const float*>(gate->data()),
                                                   seq_len, num_heads, head_dim);
        } else
#endif
        {
            attn_out = ensure_cpu(attn_out);
            gate = ensure_cpu(gate);
            headwise_sigmoid_gate_mul_cpu(static_cast<float*>(attn_out->data()),
                                          static_cast<const float*>(gate->data()), seq_len,
                                          num_heads, head_dim);
            if (dev == DeviceType::CUDA) {
                auto attn_dev =
                    std::make_shared<Tensor>(DataType::FP32, attn_out->shape(), DeviceType::CUDA);
                attn_dev->copy_from(*attn_out);
                attn_out = attn_dev;
            }
        }
    }

    // ---- 7. Output projection ----
    return ops::matmul_transB(attn_out, lw.wo());
}

bool Spark25Engine::batch_decode_supported(const ModelConfig& cfg) const {
    // FORGE_NO_SPARK25_BATCH=1: 强制回退到旧的逐序列 decode 路径, 用于 A/B
    // 对比与紧急回退(旧行为 = 每个请求各占一个 slot、并发互相串行)。
    if (std::getenv("FORGE_NO_SPARK25_BATCH"))
        return false;
    // Spark-X2.5 用 RMSNorm, 无 qk-norm; paged 后端由公共骨架按 is_paged() +
    // batch_kv_dtype_supported() 进一步门控。
    if (cfg.norm_type != NormType::RMSNorm)
        return false;
    return true;
}

bool Spark25Engine::batch_graph_extra_gates(const InferenceBatch&) const {
    // Spark25 批式走 flat paged 路径; 批式 CUDA Graph 捕获未实现, 强制回退 flat。
    return false;
}

}  // namespace forge
