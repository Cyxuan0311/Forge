#include "forge/inference/layers/gemma4_attention.h"

#include <cmath>

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <vector>

#ifdef USE_CUDA
#    include <cuda_runtime.h>
#endif

#include "forge/cuda_kernels.h"
#include "forge/cuda_mem_pool.h"
#include "forge/inference/layers/per_head_norm.h"
#include "forge/inference/tensor_device_utils.h"
#include "forge/inference_batch.h"
#include "forge/kv_memory.h"
#include "forge/operators.h"
#include "forge/perf_profiler.h"

namespace forge {

namespace {

// Gemma4 RoPE: NeoX 风格 split-half + Q 的 sqrt(head_dim) 预缩放。
// freq_factors 非空时对每个维度做频率缩放 (Proportional RoPE)。
// k_data/k_out 为空时只处理 Q (无自有 KV 的层)。
void rope_gemma4_cpu(const float* q_data, const float* k_data, float* q_out, float* k_out,
                     int seq_len, int num_heads, int num_kv_heads, int head_dim, int64_t start_pos,
                     float theta, const float* freq_factors) {
    int half_dim = head_dim / 2;
    int q_stride = num_heads * head_dim;
    int k_stride = num_kv_heads * head_dim;
    float q_scale = std::sqrt(static_cast<float>(head_dim));

    for (int s = 0; s < seq_len; ++s) {
        int64_t pos = start_pos + s;
        for (int h = 0; h < num_heads; ++h) {
            for (int d = 0; d < half_dim; ++d) {
                float base_freq = 1.0f / std::pow(theta, 2.0f * d / head_dim);
                float freq = freq_factors ? base_freq / freq_factors[d] : base_freq;
                float angle = pos * freq;
                float cos_a = std::cos(angle);
                float sin_a = std::sin(angle);

                int q_idx0 = s * q_stride + h * head_dim + d;
                int q_idx1 = q_idx0 + half_dim;

                float q0 = q_data[q_idx0];
                float q1 = q_data[q_idx1];
                q_out[q_idx0] = (q0 * cos_a - q1 * sin_a) * q_scale;
                q_out[q_idx1] = (q0 * sin_a + q1 * cos_a) * q_scale;

                if (k_data && h < num_kv_heads) {
                    int k_idx0 = s * k_stride + h * head_dim + d;
                    int k_idx1 = k_idx0 + half_dim;

                    float k0 = k_data[k_idx0];
                    float k1 = k_data[k_idx1];
                    k_out[k_idx0] = k0 * cos_a - k1 * sin_a;
                    k_out[k_idx1] = k0 * sin_a + k1 * cos_a;
                }
            }
        }
    }
}

// SWA 带形加性 mask: 覆盖序列第 [total_len - kv_len, total_len) 这些行, 其中
// query i 的绝对位置 pos = total_len - q_len + i, 可见集
// [max(0, pos - window + 1), pos] (逐 query 窗口 + 因果上界)。
//
// 为什么必须逐 query: 统一切掉前 total_len - n_swa 行(旧做法)会丢掉除最后一个
// query 外所有 query 的最旧有效 key; 而当 q_len 本身超过窗口时, 靠前 query 的
// 可见集会被切空 -> softmax 全 -inf -> NaN。这也是 decode 步最后一个 token 的
// 可见集, 于是 prefill 与 decode 语义一致。
//
// 结果按 (q_len, kv_len, total_len, window, device) 缓存并跨层共享: 一步里所有
// SWA 层需要的是同一块矩阵, 逐层重建会白占 n_swa_layers x q_len x kv_len 个 float
// (12B 上几十 MB)。槽位固定 4 个, 供批量 prefill 的不同序列交替使用。
TensorPtr swa_band_mask(int q_len, int kv_len, int total_len, int window, DeviceType dev) {
    struct Slot {
        int q_len = 0;
        int kv_len = 0;
        int total_len = 0;
        int window = 0;
        DeviceType dev = DeviceType::CPU;
        TensorPtr mask;
        int64_t used_at = 0;
    };
    static constexpr int kSlots = 4;
    static Slot slots[kSlots];
    static int64_t tick = 0;
    static std::mutex mu;

    if (q_len <= 0 || kv_len <= 0 || window <= 0 || kv_len > total_len)
        return nullptr;

    std::lock_guard<std::mutex> lock(mu);
    Slot* victim = &slots[0];
    for (auto& slot : slots) {
        if (slot.mask && slot.q_len == q_len && slot.kv_len == kv_len &&
            slot.total_len == total_len && slot.window == window && slot.dev == dev) {
            slot.used_at = ++tick;
            return slot.mask;
        }
        if (!slot.mask || slot.used_at < victim->used_at)
            victim = &slot;
    }

    const int row_offset = total_len - kv_len;
    auto host = std::make_shared<Tensor>(DataType::FP32,
                                         std::vector<int64_t>{q_len, kv_len}, DeviceType::CPU);
    float* m = static_cast<float*>(host->data());
    for (int i = 0; i < q_len; ++i) {
        const int pos = total_len - q_len + i;
        const int lo = std::max(0, pos - window + 1);
        float* row = m + static_cast<size_t>(i) * kv_len;
        std::fill(row, row + kv_len, 0.0f);
        const int lo_rel = lo - row_offset;    // 可见区起点(相对切片)
        const int hi_rel = pos - row_offset;   // 因果上界(相对切片)
        if (lo_rel > 0)
            std::fill(row, row + std::min(lo_rel, kv_len), -1e30f);
        if (hi_rel + 1 < kv_len)
            std::fill(row + std::max(hi_rel + 1, 0), row + kv_len, -1e30f);
    }
    auto dev_mask = std::make_shared<Tensor>(DataType::FP32,
                                             std::vector<int64_t>{q_len, kv_len}, dev);
    dev_mask->copy_from(*host);

    victim->q_len = q_len;
    victim->kv_len = kv_len;
    victim->total_len = total_len;
    victim->window = window;
    victim->dev = dev;
    victim->mask = dev_mask;
    victim->used_at = ++tick;
    return dev_mask;
}

}  // namespace

TensorPtr Gemma4Attention::attend(const TensorPtr& normed, const LayerExecutionContext& lctx) {
    // 多序列批量 decode: flat 投影 + 按序列 RoPE/KV/attention。
    if (lctx.request.batch && lctx.request.batch->is_decode())
        return attend_batch(normed, lctx);

    const auto& cfg = lctx.config;
    const auto& lw = lctx.weights;
    const int layer_idx = lctx.layer_idx;
    const int seq_len = lctx.seq_len();
    const int64_t start_pos = lctx.start_pos();
    const int64_t rope_pos = lctx.rope_pos();
    const DeviceType dev = lctx.device.type;

    bool is_swa_layer = (layer_idx < (int)cfg.swa_layers.size() && cfg.swa_layers[layer_idx] == 1);
    bool has_kv = (layer_idx < cfg.n_layer_kv_from_start);

    int head_dim = is_swa_layer ? cfg.head_dim_swa : cfg.head_dim;
    int num_heads = is_swa_layer ? cfg.num_heads_swa : cfg.num_heads;
    int num_kv_heads = cfg.kv_heads_for_layer(layer_idx, is_swa_layer);

    TensorPtr q = ops::matmul_transB(normed, lw.wq());

    // ---- Q-Norm (per-head RMSNorm) ----
    if (lw.attn_q_norm()) {
        PERF_SCOPE("layer/q_norm");
#ifdef USE_CUDA
        if (q->device() == DeviceType::CUDA && lw.attn_q_norm()->device() == DeviceType::CUDA) {
            auto q_out = std::make_shared<Tensor>(DataType::FP32, q->shape(), DeviceType::CUDA);
            cuda::launch_rms_norm(static_cast<const float*>(q->data()),
                                  static_cast<const float*>(lw.attn_q_norm()->data()),
                                  static_cast<float*>(q_out->data()), seq_len * num_heads, head_dim,
                                  cfg.rms_norm_eps);
            q = q_out;
        } else
#endif
        {
            q = ensure_cpu(q);
            auto qn_w = ensure_cpu(lw.attn_q_norm());
            per_head_rms_norm_cpu(static_cast<float*>(q->data()),
                                  static_cast<const float*>(qn_w->data()), seq_len, num_heads,
                                  head_dim, cfg.rms_norm_eps);
        }
    }

    float theta = is_swa_layer ? cfg.rope_theta_swa : cfg.rope_theta;

    // full-attention 层使用 Proportional RoPE 频率因子; SWA 层不使用。
    auto resolve_freq_factors = [&](const TensorPtr& ref, TensorPtr& gpu_temp) -> const float* {
        if (is_swa_layer || !rope_freqs_) return nullptr;
        if (ref->device() == DeviceType::CUDA) {
            if (rope_freqs_->device() == DeviceType::CUDA) {
                return static_cast<const float*>(rope_freqs_->data());
            }
            gpu_temp = std::make_shared<Tensor>(DataType::FP32, rope_freqs_->shape(),
                                                DeviceType::CUDA);
            gpu_temp->copy_from(*rope_freqs_);
            return static_cast<const float*>(gpu_temp->data());
        }
        rope_freqs_cpu_ = ensure_cpu(rope_freqs_);
        return static_cast<const float*>(rope_freqs_cpu_->data());
    };

    auto q_rope = std::make_shared<Tensor>(DataType::FP32, q->shape(), DeviceType::CPU);
    TensorPtr q_rope_out = q_rope;
    TensorPtr k_rope, v;

    if (has_kv) {
        TensorPtr k = ops::matmul_transB(normed, lw.wk());
        v = lw.wv() ? ops::matmul_transB(normed, lw.wv()) : k;

        // ---- K-Norm ----
        if (lw.attn_k_norm()) {
            PERF_SCOPE("layer/k_norm");
#ifdef USE_CUDA
            if (k->device() == DeviceType::CUDA && lw.attn_k_norm()->device() == DeviceType::CUDA) {
                auto k_out = std::make_shared<Tensor>(DataType::FP32, k->shape(), DeviceType::CUDA);
                cuda::launch_rms_norm(static_cast<const float*>(k->data()),
                                      static_cast<const float*>(lw.attn_k_norm()->data()),
                                      static_cast<float*>(k_out->data()), seq_len * num_kv_heads,
                                      head_dim, cfg.rms_norm_eps);
                k = k_out;
            } else
#endif
            {
                k = ensure_cpu(k);
                auto kn_w = ensure_cpu(lw.attn_k_norm());
                per_head_rms_norm_cpu(static_cast<float*>(k->data()),
                                      static_cast<const float*>(kn_w->data()), seq_len,
                                      num_kv_heads, head_dim, cfg.rms_norm_eps);
            }
        }

        // ---- V-Norm (无 learned weight) ----
        {
            PERF_SCOPE("layer/v_norm");
#ifdef USE_CUDA
            if (v->device() == DeviceType::CUDA) {
                auto v_out = std::make_shared<Tensor>(DataType::FP32, v->shape(), DeviceType::CUDA);
                cuda::launch_rms_norm_unweighted(static_cast<const float*>(v->data()),
                                                 static_cast<float*>(v_out->data()),
                                                 seq_len * num_kv_heads, head_dim,
                                                 cfg.rms_norm_eps);
                v = v_out;
            } else
#endif
            {
                per_head_rms_norm_cpu(static_cast<float*>(v->data()), nullptr, seq_len,
                                      num_kv_heads, head_dim, cfg.rms_norm_eps);
            }
        }

        TensorPtr rope_freqs_gpu_temp;
        const float* d_freq_factors = resolve_freq_factors(q, rope_freqs_gpu_temp);

#ifdef USE_CUDA
        if (q->device() == DeviceType::CUDA && k->device() == DeviceType::CUDA) {
            PERF_SCOPE("layer/rope");
            q_rope_out = std::make_shared<Tensor>(DataType::FP32, q->shape(), DeviceType::CUDA);
            k_rope = std::make_shared<Tensor>(DataType::FP32, k->shape(), DeviceType::CUDA);
            cuda::launch_rope_gemma4_gqa(
                static_cast<const float*>(q->data()), static_cast<const float*>(k->data()),
                static_cast<float*>(q_rope_out->data()), static_cast<float*>(k_rope->data()),
                num_heads, num_kv_heads, head_dim, seq_len, rope_pos, theta, d_freq_factors);
        } else
#endif
        {
            PERF_SCOPE("layer/rope");
            q = ensure_cpu(q);
            k = ensure_cpu(k);
            k_rope = std::make_shared<Tensor>(DataType::FP32, k->shape(), DeviceType::CPU);
            rope_gemma4_cpu(static_cast<const float*>(q->data()),
                            static_cast<const float*>(k->data()),
                            static_cast<float*>(q_rope->data()),
                            static_cast<float*>(k_rope->data()), seq_len, num_heads, num_kv_heads,
                            head_dim, rope_pos, theta, d_freq_factors);
        }

        {
            PERF_SCOPE("layer/kv_cache_update");
            if (kv_mem_) {
                // Paged mode: KVMemory::write_kv is the single write facade -- it
                // stages K/V for the storage backend (host pools need the rows on
                // the host; quantization happens per page write) and appends to
                // the sequence's pages.
                if (!kv_mem_->write_kv(layer_idx, lctx.seq_id(), start_pos, seq_len, k_rope, v)) {
                    throw KVOverflowError("paged KV write failed at layer " +
                                          std::to_string(layer_idx) +
                                          ": pos=" + std::to_string(start_pos) +
                                          " seq_len=" + std::to_string(seq_len) +
                                          " (page pool exhausted -- reduce --ctx-size "
                                          "or free memory)");
                }
            } else if (kv_cache_.update(layer_idx, lctx.seq_id(), start_pos, k_rope, v, seq_len) <
                       0) {
                // KVOverflowError, not a bare runtime_error: the entry points
                // catch this type and print an actionable message, whereas an
                // uncaught std::runtime_error here aborted the process with a
                // core dump.
                throw KVOverflowError("context too long for the KV cache at layer " +
                                      std::to_string(layer_idx) + ": writing " +
                                      std::to_string(seq_len) + " token(s) at position " +
                                      std::to_string(start_pos) + ", which exceeds the " +
                                      std::to_string(kv_cache_.max_seq_len()) + "-token context");
            }
        }
    } else {
        // 无自有 KV 的层: 只对 Q 应用 RoPE, KV 复用其他层。
        TensorPtr rope_freqs_gpu_temp;
        const float* d_freq_factors = resolve_freq_factors(q, rope_freqs_gpu_temp);

#ifdef USE_CUDA
        if (q->device() == DeviceType::CUDA) {
            PERF_SCOPE("layer/rope_q_only");
            q_rope_out = std::make_shared<Tensor>(DataType::FP32, q->shape(), DeviceType::CUDA);
            cuda::launch_rope_gemma4_q_only(static_cast<const float*>(q->data()),
                                            static_cast<float*>(q_rope_out->data()), num_heads,
                                            head_dim, seq_len, rope_pos, theta, d_freq_factors);
        } else
#endif
        {
            PERF_SCOPE("layer/rope_q_only");
            q = ensure_cpu(q);
            rope_gemma4_cpu(static_cast<const float*>(q->data()), nullptr,
                            static_cast<float*>(q_rope->data()), nullptr, seq_len, num_heads,
                            num_kv_heads, head_dim, rope_pos, theta, d_freq_factors);
        }
    }

    q_rope_out = restore_device(q_rope_out, dev);

    // ---- Attention ----
    PERF_SCOPE("layer/attention");
    return attend_kv(q_rope_out, cfg, layer_idx, lctx.seq_id(), seq_len, is_swa_layer, has_kv,
                     num_heads, num_kv_heads, head_dim, dev);
}

TensorPtr Gemma4Attention::attend_kv(const TensorPtr& q_rope, const ModelConfig& cfg,
                                     int layer_idx, int seq_id, int seq_len, bool is_swa_layer,
                                     bool has_kv, int num_heads, int num_kv_heads, int head_dim,
                                     DeviceType dev) {
    PERF_SCOPE("layer/attention");
    int total_len = 0;
    TensorPtr k_sliced, v_sliced;
    int attn_num_kv_heads = num_kv_heads;
    int attn_head_dim = head_dim;

    // KV actually read: own layer when it has KV, otherwise the reused layer.
    // SWA 层复用 n_layer_kv_from_start - 2, full-attention 层复用 - 1,
    // 与 llama.cpp 参考实现一致。
    int read_layer = layer_idx;
    bool read_is_swa = is_swa_layer;
    if (!has_kv) {
        read_layer =
            is_swa_layer ? (cfg.n_layer_kv_from_start - 2) : (cfg.n_layer_kv_from_start - 1);
        read_is_swa = (read_layer < (int)cfg.swa_layers.size() && cfg.swa_layers[read_layer] == 1);
        attn_num_kv_heads = cfg.kv_heads_for_layer(read_layer, read_is_swa);
        attn_head_dim = read_is_swa ? cfg.head_dim_swa : cfg.head_dim;
    }

    if (kv_mem_) {
        // Paged mode: resolve K/V per sequence from the storage backend. The
        // row-mirror fast paths (device mirror for CUDA compute, host mirror for
        // CPU compute) hand back persistent views; the fallback materializes the
        // sequence's rows (dequantizing quantized pages on the fly).
        KVStorage& st = kv_mem_->storage();
        const int sid = seq_id;
        total_len = sid >= 0 ? st.seq_filled(read_layer, sid) : st.filled(read_layer);
        if (total_len <= 0) {
            // Empty view: nothing written yet -- causal attention has no valid
            // keys. Return zeros (mirrors AttentionExecutor's guard).
            auto out = std::make_shared<Tensor>(
                DataType::FP32, std::vector<int64_t>{seq_len, num_heads * head_dim}, dev);
            out->zero_();
            return out;
        }
#ifdef USE_CUDA
        // 分页 prefill 融合路径: 一次按 page 表读完该序列的 KV, 执行整段 query
        // 的 tiled flash prefill, 不再逐层物化窗口 (物化在 CUDA 页池上不可用)。
        if (seq_len > 1) {
            if (auto fused = attend_paged_prefill(q_rope, cfg, read_layer, sid, total_len,
                                                  read_is_swa, num_heads, attn_num_kv_heads,
                                                  attn_head_dim, dev)) {
                return fused;
            }
        }
        // 分页 decode 融合路径: 有 CUDA 分页存储的 page 表时直接读页, 不物化。
        if (seq_len == 1) {
            if (auto fused = attend_paged_decode(q_rope, cfg, read_layer, sid, total_len,
                                                 read_is_swa, num_heads, attn_num_kv_heads,
                                                 attn_head_dim, dev)) {
                return fused;
            }
        }
#endif
        if (sid >= 0) {
            if (dev == DeviceType::CUDA && st.device() == DeviceType::CPU)
                st.read_window_cuda(read_layer, sid, &k_sliced, &v_sliced);
            else if (dev == DeviceType::CPU && st.device() == DeviceType::CPU)
                st.read_window_host(read_layer, sid, &k_sliced, &v_sliced);
            if (!k_sliced)
                k_sliced = st.read_key_seq(read_layer, sid);
            if (!v_sliced)
                v_sliced = st.read_value_seq(read_layer, sid);
        }
        if (!k_sliced)
            k_sliced = st.read_key(read_layer);
        if (!v_sliced)
            v_sliced = st.read_value(read_layer);
        if (!k_sliced || !v_sliced) {
            throw std::runtime_error(
                "paged KV storage cannot materialize K/V for attention (layer=" +
                std::to_string(read_layer) + ", seq=" + std::to_string(seq_id) + ")");
        }
    } else {
        // Contiguous mode. Quantized stores have no live FP32 rows --
        // dequantize_layer() refreshes the FP32 shadow incrementally and is a
        // no-op for FP32 caches (and for ring layers, whose shadow is the native
        // store itself).
        kv_cache_.dequantize_layer(read_layer);
        total_len = kv_cache_.filled(read_layer);
        k_sliced = kv_cache_.get_key_filled(read_layer);
        v_sliced = kv_cache_.get_value_filled(read_layer);
    }

    // SWA 的滑动窗口由 KV cache 的 ring buffer 处理, get_key_filled()/filled()
    // 已只返回最后 window_size 个位置。ring 未启用时(量化 store 没有实时 FP32
    // 镜像, 分页后端没有 ring) 窗口语义在读取侧执行, 且必须逐 query: 只切到
    // 最后一个 query 的窗口起点会丢掉靠前 query 的有效 key, 块长超过窗口时更会
    // 让靠前 query 的可见集为空(全 -inf -> NaN softmax)。这里把切片起点放到
    // *最早* 那个 query 的窗口起点, 再用加性 mask 表达每个 query 各自的窗口。
    const bool ring_handled = !kv_mem_ && kv_cache_.use_ring_buffer(read_layer);
    TensorPtr swa_mask;
    bool attn_causal = true;
    if (read_is_swa && cfg.n_swa > 0 && !ring_handled && total_len > cfg.n_swa) {
        const int total_len_abs = total_len;
        const int64_t first_lo =
            std::max<int64_t>(0, static_cast<int64_t>(total_len_abs) - seq_len - cfg.n_swa + 1);
        if (first_lo > 0) {
            k_sliced = std::make_shared<Tensor>(k_sliced->slice(0, first_lo, total_len_abs));
            v_sliced = std::make_shared<Tensor>(v_sliced->slice(0, first_lo, total_len_abs));
            total_len = static_cast<int>(total_len_abs - first_lo);
        }
        // 单 query(decode) 切出来的正好是它自己的窗口, 纯 causal 就精确; 多 query
        // 时每个 query 的窗口终点不同, 只能用 mask 编码(同时含因果上界)。
        if (seq_len > 1) {
            swa_mask = swa_band_mask(seq_len, total_len, total_len_abs, cfg.n_swa, dev);
            if (!swa_mask) {
                throw std::runtime_error(
                    "gemma4 attention: failed to build the SWA band mask (layer=" +
                    std::to_string(read_layer) + ", q_len=" + std::to_string(seq_len) +
                    ", kv_len=" + std::to_string(total_len_abs) + ")");
            }
            attn_causal = false;
        }
    }

    // KV reuse crosses layer devices under mixed offload (-ngl < n_layers): a
    // CPU layer reuses KV held by a CUDA layer (and vice versa). Transfer the
    // slice to this layer's device, or the attention kernel dereferences a
    // foreign pointer (host SEGV for CPU layers, sticky illegal access for
    // CUDA layers).
    if (k_sliced && k_sliced->device() != dev) {
        auto k_dev = std::make_shared<Tensor>(DataType::FP32, k_sliced->shape(), dev);
        k_dev->copy_from(*k_sliced);
        k_sliced = k_dev;
        auto v_dev = std::make_shared<Tensor>(DataType::FP32, v_sliced->shape(), dev);
        v_dev->copy_from(*v_sliced);
        v_sliced = v_dev;
    }

    if (attn_num_kv_heads < num_heads) {
        auto out = ops::scaled_dot_product_attention_2d_gqa(q_rope, k_sliced, v_sliced, seq_len,
                                                            total_len, num_heads, attn_num_kv_heads,
                                                            attn_head_dim, swa_mask, attn_causal);
        return out;
    }
    auto out2 =
        ops::scaled_dot_product_attention_2d(q_rope, k_sliced, v_sliced, seq_len, total_len,
                                             num_heads, attn_head_dim, swa_mask, attn_causal);
    return out2;
}

TensorPtr Gemma4Attention::attend_paged_decode(const TensorPtr& q_rope, const ModelConfig& cfg,
                                               int read_layer, int seq_id, int total_len,
                                               bool read_is_swa, int num_heads,
                                               int attn_num_kv_heads, int attn_head_dim,
                                               DeviceType dev) {
#ifdef USE_CUDA
    if (!kv_mem_ || dev != DeviceType::CUDA || seq_id < 0)
        return nullptr;
    KVStorage& st = kv_mem_->storage();
    if (!st.is_cuda() || st.page_size() <= 0)
        return nullptr;
    void* const* k_pages = st.d_key_page_ptrs(read_layer);
    void* const* v_pages = st.d_value_page_ptrs(read_layer);
    if (!k_pages || !v_pages)
        return nullptr;

    // 融合内核用一个行宽同时解析 K/V, 因此只支持 K/V 同 dtype; 混合精度
    // (--kv-cache-dtype 的 ctk/ctv 不同) 走物化回退。
    const KVCacheDType tk = st.kv_type_k();
    const KVCacheDType tv = st.kv_type_v();
    if (tk != tv)
        return nullptr;

    const int32_t* d_page_ids = st.upload_seq_page_table(read_layer, seq_id);
    if (!d_page_ids)
        return nullptr;

    // SWA 窗口: 只读最后 n_swa 行。内核按 kv_start 起跳, page 索引仍是绝对
    // 位置, 所以不需要构造 kv_len 长的 additive mask。
    int kv_start = 0;
    if (read_is_swa && cfg.n_swa > 0 && total_len > cfg.n_swa)
        kv_start = total_len - cfg.n_swa;

    const int page_size = st.page_size();
    const size_t row_bytes = KVCache::block_nbytes(tk, attn_num_kv_heads * attn_head_dim);

    auto out = std::make_shared<Tensor>(DataType::FP32,
                                        std::vector<int64_t>{1, num_heads * attn_head_dim},
                                        DeviceType::CUDA);
    const float* Q = static_cast<const float*>(q_rope->data());
    float* O = static_cast<float*>(out->data());

#define FORGE_GEMMA4_PAGED_DECODE(LAUNCH_FN)                        \
    LAUNCH_FN(Q, k_pages, v_pages, d_page_ids, O, total_len, num_heads, \
              attn_num_kv_heads, attn_head_dim, page_size, row_bytes, nullptr, kv_start, 0)

    switch (tk) {
    case KVCacheDType::FP32:
        FORGE_GEMMA4_PAGED_DECODE(cuda::launch_paged_flash_attention_gqa_decode_fp32);
        break;
    case KVCacheDType::F16:
        FORGE_GEMMA4_PAGED_DECODE(cuda::launch_paged_flash_attention_gqa_decode_f16);
        break;
    case KVCacheDType::Q8_0:
        FORGE_GEMMA4_PAGED_DECODE(cuda::launch_paged_flash_attention_gqa_decode_q8_0);
        break;
    case KVCacheDType::Q4_0:
        FORGE_GEMMA4_PAGED_DECODE(cuda::launch_paged_flash_attention_gqa_decode_q4_0);
        break;
    case KVCacheDType::FP8_E4M3:
        FORGE_GEMMA4_PAGED_DECODE(cuda::launch_paged_flash_attention_gqa_decode_fp8_e4m3);
        break;
    case KVCacheDType::FP8_E5M2:
        FORGE_GEMMA4_PAGED_DECODE(cuda::launch_paged_flash_attention_gqa_decode_fp8_e5m2);
        break;
    default:
        return nullptr;
    }
#undef FORGE_GEMMA4_PAGED_DECODE

    return out;
#else
    (void)q_rope;
    (void)cfg;
    (void)read_layer;
    (void)seq_id;
    (void)total_len;
    (void)read_is_swa;
    (void)num_heads;
    (void)attn_num_kv_heads;
    (void)attn_head_dim;
    (void)dev;
    return nullptr;
#endif
}

TensorPtr Gemma4Attention::attend_paged_prefill(const TensorPtr& q_rope, const ModelConfig& cfg,
                                                int read_layer, int seq_id, int total_len,
                                                bool read_is_swa, int num_heads,
                                                int attn_num_kv_heads, int attn_head_dim,
                                                DeviceType dev) {
#ifdef USE_CUDA
    if (!kv_mem_ || dev != DeviceType::CUDA || seq_id < 0 ||
        q_rope->device() != DeviceType::CUDA)
        return nullptr;
    KVStorage& st = kv_mem_->storage();
    if (!st.is_cuda() || st.page_size() <= 0)
        return nullptr;
    // The kernel maps head h to kv head h / (num_heads / num_kv_heads); a
    // non-integral group would silently read the wrong KV head.
    if (attn_num_kv_heads <= 0 || num_heads % attn_num_kv_heads != 0)
        return nullptr;
    void* const* k_pages = st.d_key_page_ptrs(read_layer);
    void* const* v_pages = st.d_value_page_ptrs(read_layer);
    if (!k_pages || !v_pages)
        return nullptr;

    // One row width resolves both sides, so only symmetric KV dtypes are served
    // here (asymmetric pairs have their own launchers but no decode counterpart,
    // and the engine keeps the host pool for them).
    const KVCacheDType tk = st.kv_type_k();
    const KVCacheDType tv = st.kv_type_v();
    if (tk != tv)
        return nullptr;

    const int32_t* d_page_ids = st.upload_seq_page_table(read_layer, seq_id);
    if (!d_page_ids)
        return nullptr;

    const int q_len = static_cast<int>(q_rope->shape()[0]);
    if (q_len <= 0 || total_len < q_len)
        return nullptr;

    // SWA window: each query may see at most `n_swa` rows ending at its own
    // position. While the whole sequence still fits in the window the plain
    // causal rule is exactly that set, so a mask is only needed once the sequence
    // has grown past n_swa.
    const bool swa_clamped = read_is_swa && cfg.n_swa > 0 && total_len > cfg.n_swa;

    const float* d_mask = nullptr;
    TensorPtr mask_holder;
    if (swa_clamped) {
        mask_holder = swa_band_mask(q_len, total_len, total_len, cfg.n_swa, DeviceType::CUDA);
        if (!mask_holder)
            return nullptr;
        d_mask = static_cast<const float*>(mask_holder->data());
    }

    const int page_size = st.page_size();
    // SWA ring: this layer's page table is a fixed-size ring of ring_pages
    // entries (0 = legacy absolute-indexed table). The paged prefill kernels
    // wrap the page-table index into [0, ring_pages); see kv_storage.cpp.
    const int ring_pages = st.ring_pages(read_layer);
    const size_t row_bytes = KVCache::block_nbytes(tk, attn_num_kv_heads * attn_head_dim);

    auto out = std::make_shared<Tensor>(DataType::FP32,
                                        std::vector<int64_t>{q_len, num_heads * attn_head_dim},
                                        DeviceType::CUDA);
    const float* Q = static_cast<const float*>(q_rope->data());
    float* O = static_cast<float*>(out->data());

#define FORGE_GEMMA4_PAGED_PREFILL(LAUNCH_FN)                                               \
    LAUNCH_FN(Q, k_pages, v_pages, d_page_ids, O, q_len, total_len, num_heads,              \
              attn_num_kv_heads, attn_head_dim, page_size, row_bytes, d_mask,               \
              /*causal=*/!swa_clamped, nullptr, nullptr, 0, ring_pages)

    switch (tk) {
    case KVCacheDType::FP32:
        FORGE_GEMMA4_PAGED_PREFILL(cuda::launch_paged_flash_attention_gqa_prefill_fp32);
        break;
    case KVCacheDType::F16:
        FORGE_GEMMA4_PAGED_PREFILL(cuda::launch_paged_flash_attention_gqa_prefill_f16);
        break;
    case KVCacheDType::Q8_0:
        FORGE_GEMMA4_PAGED_PREFILL(cuda::launch_paged_flash_attention_gqa_prefill_q8_0);
        break;
    case KVCacheDType::Q4_0:
        FORGE_GEMMA4_PAGED_PREFILL(cuda::launch_paged_flash_attention_gqa_prefill_q4_0);
        break;
    default:
        return nullptr;
    }
#undef FORGE_GEMMA4_PAGED_PREFILL

    return out;
#else
    (void)q_rope;
    (void)cfg;
    (void)read_layer;
    (void)seq_id;
    (void)total_len;
    (void)read_is_swa;
    (void)num_heads;
    (void)attn_num_kv_heads;
    (void)attn_head_dim;
    (void)dev;
    return nullptr;
#endif
}

Gemma4Attention::BatchScratch::~BatchScratch() {
#ifdef USE_CUDA
    if (d_pos)
        cuda_mem::deallocate(d_pos);
    if (d_kv_len)
        cuda_mem::deallocate(d_kv_len);
    if (d_kv_start)
        cuda_mem::deallocate(d_kv_start);
    if (d_page_ids)
        cuda_mem::deallocate(d_page_ids);
#endif
}

bool Gemma4Attention::BatchScratch::reserve(int n_rows, int n_q_elems, int n_k_elems) {
#ifdef USE_CUDA
    if (n_rows <= 0 || n_q_elems <= 0 || n_k_elems <= 0)
        return false;
    if (n_rows > rows) {
        if (d_pos)
            cuda_mem::deallocate(d_pos);
        if (d_kv_len)
            cuda_mem::deallocate(d_kv_len);
        if (d_kv_start)
            cuda_mem::deallocate(d_kv_start);
        if (d_page_ids)
            cuda_mem::deallocate(d_page_ids);
        d_pos = cuda_mem::allocate(sizeof(int64_t) * static_cast<size_t>(n_rows));
        d_kv_len = cuda_mem::allocate(sizeof(int32_t) * static_cast<size_t>(n_rows));
        d_kv_start = cuda_mem::allocate(sizeof(int32_t) * static_cast<size_t>(n_rows));
        d_page_ids = cuda_mem::allocate(sizeof(void*) * static_cast<size_t>(n_rows));
        if (!d_pos || !d_kv_len || !d_kv_start || !d_page_ids) {
            d_pos = d_kv_len = d_kv_start = d_page_ids = nullptr;
            rows = 0;
            return false;
        }
        rows = n_rows;
    }
    if (!q_rope || n_rows > static_cast<int>(q_rope->shape()[0]) ||
        n_q_elems != static_cast<int>(q_rope->shape()[1]) || n_k_elems != k_elems) {
        q_rope = std::make_shared<Tensor>(DataType::FP32,
                                          std::vector<int64_t>{n_rows, n_q_elems},
                                          DeviceType::CUDA);
        k_rope = std::make_shared<Tensor>(DataType::FP32,
                                          std::vector<int64_t>{n_rows, n_k_elems},
                                          DeviceType::CUDA);
        k_elems = n_k_elems;
    }
    return true;
#else
    (void)n_rows;
    (void)n_q_elems;
    (void)n_k_elems;
    return false;
#endif
}

TensorPtr Gemma4Attention::attend_paged_decode_batch(
    const TensorPtr& q, const TensorPtr& k, const TensorPtr& v, const InferenceBatch& batch,
    const ModelConfig& cfg, int layer_idx, bool is_swa_layer, bool has_kv, int num_heads,
    int num_kv_heads, int head_dim, float theta, const float* d_freq_factors,
    const GraphBatchState* gb) {
#ifdef USE_CUDA
    // 图捕获模式: 行数固定为 rows_cap(实际 bs 不足时由 runner 补行), 逐行参数全部
    // 来自 runner 预上传的设备数组; 普通模式: 行数 = batch 大小, 参数就地 staging。
    const int rows = gb ? gb->rows_cap : batch.size();
    if (!kv_mem_ || rows <= 0 || q->device() != DeviceType::CUDA || num_heads <= 0)
        return nullptr;
    KVStorage& st = kv_mem_->storage();
    if (!st.is_cuda() || st.page_size() <= 0)
        return nullptr;

    // KV 实际读取的层: 无自有 KV 的层复用其他层的 store, 与 attend_kv 一致。
    int read_layer = layer_idx;
    bool read_is_swa = is_swa_layer;
    int attn_num_kv_heads = num_kv_heads;
    int attn_head_dim = head_dim;
    if (!has_kv) {
        read_layer =
            is_swa_layer ? (cfg.n_layer_kv_from_start - 2) : (cfg.n_layer_kv_from_start - 1);
        read_is_swa = (read_layer < (int)cfg.swa_layers.size() && cfg.swa_layers[read_layer] == 1);
        attn_num_kv_heads = cfg.kv_heads_for_layer(read_layer, read_is_swa);
        attn_head_dim = read_is_swa ? cfg.head_dim_swa : cfg.head_dim;
    }
    // 内核按 head 分组映射 KV head, 复用层的几何必须与本层一致; Gemma4 的共享
    // KV 层正好复用同几何的层, 不一致说明配置异常, 回退物化路径。
    if (attn_head_dim != head_dim || attn_num_kv_heads <= 0 ||
        num_heads % attn_num_kv_heads != 0)
        return nullptr;

    // 融合内核用一个行宽同时解析 K/V, 只支持 K/V 同 dtype; 其它组合走回退。
    const KVCacheDType tk = st.kv_type_k();
    const KVCacheDType tv = st.kv_type_v();
    if (tk != tv)
        return nullptr;
    switch (tk) {
    case KVCacheDType::FP32:
    case KVCacheDType::F16:
    case KVCacheDType::Q8_0:
    case KVCacheDType::Q4_0:
    case KVCacheDType::FP8_E4M3:
    case KVCacheDType::FP8_E5M2:
        break;
    default:
        return nullptr;
    }

    if (!batch_scratch_.reserve(rows, num_heads * head_dim, attn_num_kv_heads * attn_head_dim))
        return nullptr;

    const int64_t* d_positions;
    if (gb) {
        // 图模式: 位置数组由 runner 每步刷新, 这里只读。
        d_positions = gb->d_pos;
    } else {
        std::vector<int64_t> pos(static_cast<size_t>(rows));
        for (int i = 0; i < rows; ++i) {
            const auto& item = batch.items[i];
            pos[static_cast<size_t>(i)] =
                item.positions.empty() ? item.start_pos : item.positions[0];
        }
        if (pos != last_pos_) {
            cudaMemcpyAsync(batch_scratch_.d_pos, pos.data(),
                            sizeof(int64_t) * static_cast<size_t>(rows), cudaMemcpyHostToDevice);
            last_pos_ = pos;
        }
        d_positions = static_cast<const int64_t*>(batch_scratch_.d_pos);
    }
    if (has_kv) {
        cuda::launch_rope_gemma4_gqa_rows(
            static_cast<const float*>(q->data()), static_cast<const float*>(k->data()),
            static_cast<float*>(batch_scratch_.q_rope->data()),
            static_cast<float*>(batch_scratch_.k_rope->data()), num_heads, num_kv_heads, head_dim,
            rows, theta, d_freq_factors, std::sqrt(static_cast<float>(head_dim)), d_positions);
    } else {
        cuda::launch_rope_gemma4_q_only_rows(
            static_cast<const float*>(q->data()),
            static_cast<float*>(batch_scratch_.q_rope->data()), num_heads, head_dim, rows, theta,
            d_freq_factors, d_positions);
    }

    // ---- KV 写: 每序列一 token ----
    if (has_kv) {
        if (gb) {
            // 图模式: 一个批式 scatter(位置/页表运行期读自设备数组, launch 形状
            // 恒定)。host 记账(容量/镜像/filled 游标)由 runner 在图外以
            // prepare/commit 两相完成, 捕获区内不做任何存储 host 调用。
            const int kv_dim = attn_num_kv_heads * attn_head_dim;
            cuda::launch_kv_scatter_rows(
                static_cast<const float*>(batch_scratch_.k_rope->data()),
                static_cast<const float*>(v->data()), st.d_key_page_ptrs(layer_idx),
                st.d_value_page_ptrs(layer_idx),
                gb->d_tables_write + static_cast<size_t>(layer_idx) * rows, gb->d_pos, rows,
                st.page_size(), kv_dim, KVCache::block_nbytes(st.kv_type_k(), kv_dim),
                KVCache::block_nbytes(st.kv_type_v(), kv_dim), st.kv_type_k(), st.kv_type_v(), 0);
        } else {
            for (int i = 0; i < rows; ++i) {
                const auto& item = batch.items[i];
                auto k_row = std::make_shared<Tensor>(
                    batch_scratch_.k_rope->slice(0, i, i + 1));
                auto v_row = std::make_shared<Tensor>(v->slice(0, i, i + 1));
                if (!kv_mem_->write_kv(layer_idx, item.seq_id, item.start_pos, 1, k_row, v_row)) {
                    throw KVOverflowError("paged KV write failed at layer " +
                                          std::to_string(layer_idx) + ": pos=" +
                                          std::to_string(item.start_pos) +
                                          " (page pool exhausted)");
                }
            }
        }
    }

    // ---- 写入之后的逐行可见长度与页表(必须先写后取, 新 token 在本层可见) ----
    // 图模式: 这些参数由 runner 图外算好并预上传(GraphBatchState), 捕获区内
    // 不做任何 host 侧存储查询或 H2D。
    int max_len = 0;
    void* const* k_pages;
    if (gb) {
        k_pages = st.d_key_page_ptrs(read_layer);
        // 过大的 max_len 只会让内核放弃 fp32 smem staging(更慢但数值正确)。
        max_len = st.max_seq_len();
    } else {
    std::vector<int32_t> kv_len(static_cast<size_t>(rows));
    std::vector<int32_t> kv_start(static_cast<size_t>(rows));
    std::vector<const int32_t*> tables(static_cast<size_t>(rows));
    for (int i = 0; i < rows; ++i) {
        const int sid = batch.items[i].seq_id;
        const int total = sid >= 0 ? st.seq_filled(read_layer, sid) : st.filled(read_layer);
        const int32_t* table = st.upload_seq_page_table(read_layer, sid);
        if (total <= 0 || !table) {
            // 空视图(还没有任何 KV) 交给逐序列路径返回零输出。
            return nullptr;
        }
        tables[static_cast<size_t>(i)] = table;
        kv_len[static_cast<size_t>(i)] = total;
        int start = 0;
        if (read_is_swa && cfg.n_swa > 0 && total > cfg.n_swa)
            start = total - cfg.n_swa;
        kv_start[static_cast<size_t>(i)] = start;
        max_len = std::max(max_len, total);
    }

    if (kv_len != last_kv_len_) {
        cudaMemcpyAsync(batch_scratch_.d_kv_len, kv_len.data(),
                        sizeof(int32_t) * static_cast<size_t>(rows), cudaMemcpyHostToDevice);
        last_kv_len_ = kv_len;
    }
    if (kv_start != last_kv_start_) {
        cudaMemcpyAsync(batch_scratch_.d_kv_start, kv_start.data(),
                        sizeof(int32_t) * static_cast<size_t>(rows), cudaMemcpyHostToDevice);
        last_kv_start_ = kv_start;
    }
    // 页表指针每层都不同, 因此每层刷新一次(rows 个指针, 几十字节)。
    cudaMemcpyAsync(batch_scratch_.d_page_ids, tables.data(),
                    sizeof(void*) * static_cast<size_t>(rows), cudaMemcpyHostToDevice);

    k_pages = st.d_key_page_ptrs(read_layer);
    }
    void* const* v_pages = st.d_value_page_ptrs(read_layer);
    if (!k_pages || !v_pages)
        return nullptr;

    auto out = std::make_shared<Tensor>(
        DataType::FP32, std::vector<int64_t>{rows, num_heads * attn_head_dim}, DeviceType::CUDA);
    const float* Q = static_cast<const float*>(batch_scratch_.q_rope->data());
    float* O = static_cast<float*>(out->data());

    const int page_size = st.page_size();
    const size_t row_bytes = KVCache::block_nbytes(tk, attn_num_kv_heads * attn_head_dim);
    // 图模式: 页表/长度/窗口起点直接引用 runner 预上传的设备数组(swa 侧窗口
    // 排在 d_kv_start 的 [rows, 2*rows) 段)。普通模式: 读捕获前刷新的 scratch。
    const int32_t* const* d_tables =
        gb ? gb->d_tables_attn + static_cast<size_t>(read_layer) * rows
           : reinterpret_cast<const int32_t* const*>(batch_scratch_.d_page_ids);
    const int* d_len = gb ? gb->d_kv_len : static_cast<const int*>(batch_scratch_.d_kv_len);
    const int* d_start =
        gb ? gb->d_kv_start + (read_is_swa ? rows : 0)
           : static_cast<const int*>(batch_scratch_.d_kv_start);

#define FORGE_GEMMA4_PAGED_DECODE_ROWS(LAUNCH_FN)                                              \
    LAUNCH_FN(Q, k_pages, v_pages, d_tables, O, rows, d_len, d_start, num_heads,               \
              attn_num_kv_heads, attn_head_dim, page_size, row_bytes, max_len, 0)

    switch (tk) {
    case KVCacheDType::FP32:
        FORGE_GEMMA4_PAGED_DECODE_ROWS(cuda::launch_paged_flash_attention_gqa_decode_rows_fp32);
        break;
    case KVCacheDType::F16:
        FORGE_GEMMA4_PAGED_DECODE_ROWS(cuda::launch_paged_flash_attention_gqa_decode_rows_f16);
        break;
    case KVCacheDType::Q8_0:
        FORGE_GEMMA4_PAGED_DECODE_ROWS(cuda::launch_paged_flash_attention_gqa_decode_rows_q8_0);
        break;
    case KVCacheDType::Q4_0:
        FORGE_GEMMA4_PAGED_DECODE_ROWS(cuda::launch_paged_flash_attention_gqa_decode_rows_q4_0);
        break;
    case KVCacheDType::FP8_E4M3:
        FORGE_GEMMA4_PAGED_DECODE_ROWS(
            cuda::launch_paged_flash_attention_gqa_decode_rows_fp8_e4m3);
        break;
    case KVCacheDType::FP8_E5M2:
        FORGE_GEMMA4_PAGED_DECODE_ROWS(
            cuda::launch_paged_flash_attention_gqa_decode_rows_fp8_e5m2);
        break;
    default:
        return nullptr;
    }
#undef FORGE_GEMMA4_PAGED_DECODE_ROWS

    return out;
#else
    (void)q;
    (void)k;
    (void)v;
    (void)batch;
    (void)cfg;
    (void)layer_idx;
    (void)is_swa_layer;
    (void)has_kv;
    (void)num_heads;
    (void)num_kv_heads;
    (void)head_dim;
    (void)theta;
    (void)d_freq_factors;
    return nullptr;
#endif
}

TensorPtr Gemma4Attention::attend_batch(const TensorPtr& normed,
                                        const LayerExecutionContext& lctx) {
    const auto& batch = *lctx.request.batch;
    const auto& cfg = lctx.config;
    const auto& lw = lctx.weights;
    const int layer_idx = lctx.layer_idx;
    // 图捕获模式: 行数固定为 rows_cap(runner 补行后的嵌入行数), 使 QKV 投影/
    // per-head norm 的 launch 形状逐步恒定; 普通模式: 行数 = batch 大小。
    const GraphBatchState* gb = lctx.request.batch_graph;
    const int bs = gb ? gb->rows_cap : batch.size();
    const DeviceType dev = lctx.device.type;

    bool is_swa_layer = (layer_idx < (int)cfg.swa_layers.size() && cfg.swa_layers[layer_idx] == 1);
    bool has_kv = (layer_idx < cfg.n_layer_kv_from_start);

    int head_dim = is_swa_layer ? cfg.head_dim_swa : cfg.head_dim;
    int num_heads = is_swa_layer ? cfg.num_heads_swa : cfg.num_heads;
    int num_kv_heads = cfg.kv_heads_for_layer(layer_idx, is_swa_layer);
    float theta = is_swa_layer ? cfg.rope_theta_swa : cfg.rope_theta;

    // ---- Flat Q projection + Q-Norm (行独立, rows = bs * num_heads) ----
    TensorPtr q = ops::matmul_transB(normed, lw.wq());
    if (lw.attn_q_norm()) {
        PERF_SCOPE("layer/q_norm");
#ifdef USE_CUDA
        if (q->device() == DeviceType::CUDA && lw.attn_q_norm()->device() == DeviceType::CUDA) {
            auto q_out = std::make_shared<Tensor>(DataType::FP32, q->shape(), DeviceType::CUDA);
            cuda::launch_rms_norm(static_cast<const float*>(q->data()),
                                  static_cast<const float*>(lw.attn_q_norm()->data()),
                                  static_cast<float*>(q_out->data()), bs * num_heads, head_dim,
                                  cfg.rms_norm_eps);
            q = q_out;
        } else
#endif
        {
            q = ensure_cpu(q);
            auto qn_w = ensure_cpu(lw.attn_q_norm());
            per_head_rms_norm_cpu(static_cast<float*>(q->data()),
                                  static_cast<const float*>(qn_w->data()), bs, num_heads, head_dim,
                                  cfg.rms_norm_eps);
        }
    }

    TensorPtr k, v;
    if (has_kv) {
        // ---- Flat K/V projection + K/V-Norm ----
        k = ops::matmul_transB(normed, lw.wk());
        v = lw.wv() ? ops::matmul_transB(normed, lw.wv()) : k;

        if (lw.attn_k_norm()) {
            PERF_SCOPE("layer/k_norm");
#ifdef USE_CUDA
            if (k->device() == DeviceType::CUDA &&
                lw.attn_k_norm()->device() == DeviceType::CUDA) {
                auto k_out = std::make_shared<Tensor>(DataType::FP32, k->shape(), DeviceType::CUDA);
                cuda::launch_rms_norm(static_cast<const float*>(k->data()),
                                      static_cast<const float*>(lw.attn_k_norm()->data()),
                                      static_cast<float*>(k_out->data()), bs * num_kv_heads,
                                      head_dim, cfg.rms_norm_eps);
                k = k_out;
            } else
#endif
            {
                k = ensure_cpu(k);
                auto kn_w = ensure_cpu(lw.attn_k_norm());
                per_head_rms_norm_cpu(static_cast<float*>(k->data()),
                                      static_cast<const float*>(kn_w->data()), bs, num_kv_heads,
                                      head_dim, cfg.rms_norm_eps);
            }
        }

        {
            PERF_SCOPE("layer/v_norm");
#ifdef USE_CUDA
            if (v->device() == DeviceType::CUDA) {
                auto v_out = std::make_shared<Tensor>(DataType::FP32, v->shape(), DeviceType::CUDA);
                cuda::launch_rms_norm_unweighted(static_cast<const float*>(v->data()),
                                                 static_cast<float*>(v_out->data()),
                                                 bs * num_kv_heads, head_dim, cfg.rms_norm_eps);
                v = v_out;
            } else
#endif
            {
                per_head_rms_norm_cpu(static_cast<float*>(v->data()), nullptr, bs, num_kv_heads,
                                      head_dim, cfg.rms_norm_eps);
            }
        }
    }

    // ---- Proportional RoPE 频率因子 (整批解析一次) ----
    const float* d_freq_factors = nullptr;
    TensorPtr rope_freqs_gpu_temp;
    if (!is_swa_layer && rope_freqs_) {
        if (q->device() == DeviceType::CUDA) {
            if (rope_freqs_->device() == DeviceType::CUDA) {
                d_freq_factors = static_cast<const float*>(rope_freqs_->data());
            } else {
                rope_freqs_gpu_temp = std::make_shared<Tensor>(DataType::FP32, rope_freqs_->shape(),
                                                               DeviceType::CUDA);
                rope_freqs_gpu_temp->copy_from(*rope_freqs_);
                d_freq_factors = static_cast<const float*>(rope_freqs_gpu_temp->data());
            }
        } else {
            rope_freqs_cpu_ = ensure_cpu(rope_freqs_);
            d_freq_factors = static_cast<const float*>(rope_freqs_cpu_->data());
        }
    }

    // ---- 整批融合路径 ----
    // 一次 RoPE + 一次 rows*num_heads 的批式 paged decode: 每层把 bs 个
    // num_heads-block 的串行 launch 合成一个更大的网格, 这是批量 decode
    // 能真正扩展的地方(GEMV->GEMM 只解决投影段)。不适用时(CPU 计算、
    // 非 CUDA 页池、混合 KV dtype)回退下面的逐序列路径。
#ifdef USE_CUDA
    if (auto fused = attend_paged_decode_batch(q, k, v, batch, cfg, layer_idx, is_swa_layer,
                                               has_kv, num_heads, num_kv_heads, head_dim, theta,
                                               d_freq_factors, lctx.request.batch_graph))
        return fused;
    // 图模式下融合批式注意力不可用无法回退到逐序列路径(补行的行数与
    // batch.size() 不一致), 只能 loud fail: runner 捕获异常后整步走非图路径。
    if (lctx.request.batch_graph)
        throw std::runtime_error(
            "attend_batch: graph-mode fused paged attention unavailable (unsupported "
            "KV dtype/pool state) -- step falls back to the non-graph path");
#endif

    // ---- 按序列: RoPE / KV 写 / attention ----
    // 每序列的 Q/K/V 已在 flat 投影中算好(行独立), 这里只拆行; 收益来自
    // bs 个 GEMM 合并为 1 个, 拆分侧都是小 kernel。
    auto out = std::make_shared<Tensor>(DataType::FP32,
                                        std::vector<int64_t>{bs, num_heads * head_dim}, dev);
    float* out_data = static_cast<float*>(out->data());
    const int64_t out_row = num_heads * head_dim;

    for (int i = 0; i < bs; ++i) {
        const auto& item = batch.items[i];
        const int64_t pos = item.positions.empty()
                                ? item.start_pos
                                : item.positions[0];

        auto slice_row = [](const TensorPtr& t, int row) {
            return std::make_shared<Tensor>(t->slice(0, row, row + 1));
        };
        TensorPtr q_i = slice_row(q, i);
        TensorPtr q_rope_i, k_rope_i;

        if (has_kv) {
            TensorPtr k_i = slice_row(k, i);
            TensorPtr v_i = slice_row(v, i);

#ifdef USE_CUDA
            if (q->device() == DeviceType::CUDA && k->device() == DeviceType::CUDA) {
                q_rope_i = std::make_shared<Tensor>(DataType::FP32, q_i->shape(), DeviceType::CUDA);
                k_rope_i = std::make_shared<Tensor>(DataType::FP32, k_i->shape(), DeviceType::CUDA);
                cuda::launch_rope_gemma4_gqa(
                    static_cast<const float*>(q_i->data()), static_cast<const float*>(k_i->data()),
                    static_cast<float*>(q_rope_i->data()), static_cast<float*>(k_rope_i->data()),
                    num_heads, num_kv_heads, head_dim, 1, pos, theta, d_freq_factors);
            } else
#endif
            {
                q_i = ensure_cpu(q_i);
                k_i = ensure_cpu(k_i);
                q_rope_i = std::make_shared<Tensor>(DataType::FP32, q_i->shape(), DeviceType::CPU);
                k_rope_i = std::make_shared<Tensor>(DataType::FP32, k_i->shape(), DeviceType::CPU);
                rope_gemma4_cpu(static_cast<const float*>(q_i->data()),
                                static_cast<const float*>(k_i->data()),
                                static_cast<float*>(q_rope_i->data()),
                                static_cast<float*>(k_rope_i->data()), 1, num_heads, num_kv_heads,
                                head_dim, pos, theta, d_freq_factors);
            }

            // KV 写: 每序列写到自己的 (seq_id, start_pos)。
            {
                PERF_SCOPE("layer/kv_cache_update");
                if (kv_mem_) {
                    if (!kv_mem_->write_kv(layer_idx, item.seq_id, item.start_pos, 1, k_rope_i,
                                           v_i)) {
                        throw KVOverflowError("paged KV write failed at layer " +
                                              std::to_string(layer_idx) + ": pos=" +
                                              std::to_string(item.start_pos) +
                                              " (page pool exhausted)");
                    }
                } else if (kv_cache_.update(layer_idx, item.seq_id, item.start_pos, k_rope_i, v_i,
                                            1) < 0) {
                    throw KVOverflowError("context too long for the KV cache at layer " +
                                          std::to_string(layer_idx) + ": writing 1 token at " +
                                          "position " + std::to_string(item.start_pos) +
                                          ", which exceeds the " +
                                          std::to_string(kv_cache_.max_seq_len()) +
                                          "-token context");
                }
            }
        } else {
            // 无自有 KV 的层: 只对 Q 应用 RoPE。
#ifdef USE_CUDA
            if (q->device() == DeviceType::CUDA) {
                q_rope_i = std::make_shared<Tensor>(DataType::FP32, q_i->shape(), DeviceType::CUDA);
                cuda::launch_rope_gemma4_q_only(static_cast<const float*>(q_i->data()),
                                                static_cast<float*>(q_rope_i->data()), num_heads,
                                                head_dim, 1, pos, theta, d_freq_factors);
            } else
#endif
            {
                q_i = ensure_cpu(q_i);
                q_rope_i = std::make_shared<Tensor>(DataType::FP32, q_i->shape(), DeviceType::CPU);
                rope_gemma4_cpu(static_cast<const float*>(q_i->data()), nullptr,
                                static_cast<float*>(q_rope_i->data()), nullptr, 1, num_heads,
                                num_kv_heads, head_dim, pos, theta, d_freq_factors);
            }
        }

        q_rope_i = restore_device(q_rope_i, dev);
        auto attn_i = attend_kv(q_rope_i, cfg, layer_idx, item.seq_id, 1, is_swa_layer, has_kv,
                                num_heads, num_kv_heads, head_dim, dev);

        // 收集本序列的 attention 输出到 flat 结果的第 i 行。
#ifdef USE_CUDA
        if (dev == DeviceType::CUDA && attn_i->device() == DeviceType::CUDA) {
            cudaMemcpyAsync(out_data + i * out_row,
                            static_cast<const float*>(attn_i->data()), out_row * sizeof(float),
                            cudaMemcpyDeviceToDevice);
        } else
#endif
        {
            auto attn_cpu = ensure_cpu(attn_i);
            std::memcpy(out_data + i * out_row, static_cast<const float*>(attn_cpu->data()),
                        out_row * sizeof(float));
        }
    }

    return out;
}

}  // namespace forge
