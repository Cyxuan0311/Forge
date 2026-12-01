#include "forge/engines/mellum_engine.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "cpu/common/thread_pool.h"
#include "forge/cuda_kernels.h"
#include "cuda/cuda_gemv.h"  // gemv_prepare_shared_x_i8x2 (q/k/v share one quantization)
#include "forge/cuda_mem_pool.h"
#include "forge/inference/graph/batch_graph_hooks.h"
#include "forge/inference/layers/mellum_moe.h"
#include "forge/inference/layers/moe_fused_common.h"
#include "forge/inference/layers/paged_decode_batch.h"
#include "forge/inference/layers/per_head_norm.h"
#include "forge/inference/layers/yarn_rope.h"
#include "forge/inference/tensor_device_utils.h"
#include "forge/inference_batch.h"
#include "forge/kv_storage.h"
#include "forge/logger.h"
#include "forge/operators.h"
#include "forge/perf_profiler.h"

#include <string_view>

#ifdef USE_CUDA
#include <cuda_runtime.h>
#endif

namespace forge {

namespace {

// Partial RoPE (Maple): rotate the first n_rot dims with half-split pairs and
// copy the [n_rot, head_dim) tail unchanged. Matches cuda::launch_rope_gqa_partial.
void apply_rope_partial_qk(const float* q, const float* k, float* q_out, float* k_out,
                           int seq_len, int num_heads, int num_kv_heads, int head_dim,
                           int n_rot, int64_t start_pos, float theta) {
    auto apply = [&](const float* x, float* out, int heads) {
        const int half = n_rot / 2;
        const int stride = heads * head_dim;
        for (int s = 0; s < seq_len; ++s) {
            const double p = static_cast<double>(start_pos + s);
            for (int h = 0; h < heads; ++h) {
                const float* in = x + static_cast<size_t>(s) * stride + h * head_dim;
                float* o = out + static_cast<size_t>(s) * stride + h * head_dim;
                for (int d = 0; d < half; ++d) {
                    const float freq = static_cast<float>(
                        1.0 / std::pow(static_cast<double>(theta), 2.0 * d / n_rot));
                    const float angle = static_cast<float>(p * freq);
                    const float c = std::cos(angle), sn = std::sin(angle);
                    const float x0 = in[d], x1 = in[d + half];
                    o[d] = x0 * c - x1 * sn;
                    o[d + half] = x0 * sn + x1 * c;
                }
                for (int d = n_rot; d < head_dim; ++d)
                    o[d] = in[d];
            }
        }
    };
    apply(q, q_out, num_heads);
    apply(k, k_out, num_kv_heads);
}

// YaRN rope (CPU): theta_i = pos * inv_freq_i * pair_scale[d], cos/sin 乘 mscale。
// half-split 配对, 与 TransformerEngine::apply_rope_standard / CUDA rope_yarn_kernel
// 完全同构。
void apply_rope_yarn_cpu(const float* q_data, const float* k_data, float* q_out, float* k_out,
                         int seq_len, int num_heads, int num_kv_heads, int head_dim,
                         int64_t start_pos, float theta, const float* pair_scale, float mscale) {
    int half_dim = head_dim / 2;
    int q_stride = num_heads * head_dim;
    int k_stride = num_kv_heads * head_dim;
    for (int s = 0; s < seq_len; ++s) {
        int64_t pos = start_pos + s;
        for (int h = 0; h < num_heads; ++h) {
            for (int d = 0; d < half_dim; ++d) {
                float freq = 1.0f / std::pow(theta, 2.0f * d / head_dim);
                float angle = pos * freq * pair_scale[d];
                float cos_a = std::cos(angle) * mscale;
                float sin_a = std::sin(angle) * mscale;

                int q_idx0 = s * q_stride + h * head_dim + d;
                int q_idx1 = q_idx0 + half_dim;
                q_out[q_idx0] = q_data[q_idx0] * cos_a - q_data[q_idx1] * sin_a;
                q_out[q_idx1] = q_data[q_idx0] * sin_a + q_data[q_idx1] * cos_a;

                if (h < num_kv_heads) {
                    int k_idx0 = s * k_stride + h * head_dim + d;
                    int k_idx1 = k_idx0 + half_dim;
                    k_out[k_idx0] = k_data[k_idx0] * cos_a - k_data[k_idx1] * sin_a;
                    k_out[k_idx1] = k_data[k_idx0] * sin_a + k_data[k_idx1] * cos_a;
                }
            }
        }
    }
}

}  // namespace

// ============================================================================
// Construction / yarn tables
// ============================================================================

MellumEngine::MellumEngine(Model& model, InferenceContext& ctx)
    : TransformerEngine(model, ctx), attn_(kv_cache_) {
    if (!init_weights())
        throw std::runtime_error("MellumEngine: failed to initialize weights");
}

namespace {

// MemAvailable from /proc/meminfo: free RAM plus reclaimable page cache, which
// is what a new multi-GB allocation can realistically use. Returns 0 when
// unknown (non-Linux), in which case callers keep the conservative default.
size_t available_memory_bytes() {
#if defined(__linux__)
    std::FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    unsigned long long kb = 0;
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "MemAvailable:", 13) == 0) {
            std::sscanf(line + 13, "%llu", &kb);
            break;
        }
    }
    std::fclose(f);
    return static_cast<size_t>(kb) * 1024;
#else
    return 0;
#endif
}

}  // namespace

bool MellumEngine::init_weights() {
    build_yarn_table();
    if (!weights_.init(model_.weights(), model_.config()))
        return false;

    // CPU TQ1_0 v2 kernel (2-bit repack + int8 activation) reads a repacked copy
    // of every ternary weight: 66 B per 256 weights, ~5 GB for this model. Built
    // lazily it costs ~13 ms/token at 4 threads (the router keeps touching
    // experts whose copy is missing), so build it once here. Only do that when
    // it fits: keep 2 GiB of MemAvailable for the runtime. FORGE_NO_TQ1_REPACK
    // forces v1 (exact FP32 numerics, no copy); FORGE_TQ1_REPACK forces the
    // repack even when memory is tight.
    if (ops::tq1_0_repack_enabled() && std::getenv("FORGE_NO_TQ1_FUSED") == nullptr) {
        size_t repack_bytes = 0;
        for (const auto& lw : weights_.layers) {
            for (const auto& entry : lw.weights) {
                const TensorPtr& w = entry.second;
                if (!w || w->dtype() != DataType::TQ1_0 || w->device() != DeviceType::CPU)
                    continue;
                const auto& shp = w->shape();
                if (!shp.empty() && shp.back() % 256 == 0)
                    repack_bytes += static_cast<size_t>(w->numel()) / 256 * 66;
            }
        }
        constexpr size_t kReserveBytes = size_t(2) << 30;
        const size_t avail = available_memory_bytes();
        const bool force = std::getenv("FORGE_TQ1_REPACK") != nullptr;
        if (repack_bytes > 0 && !force && avail > 0 && avail < repack_bytes + kReserveBytes) {
            ops::set_tq1_0_repack_enabled(false);
            LOG_WARN("mellum: TQ1_0 2-bit repack needs " + std::to_string(repack_bytes >> 20) +
                     " MB, only " + std::to_string(avail >> 20) +
                     " MB available; falling back to the v1 FP32 GEMV");
        } else if (repack_bytes > 0) {
            const auto t0 = std::chrono::steady_clock::now();
            size_t tensors = 0;
            for (auto& lw : weights_.layers) {
                for (auto& entry : lw.weights) {
                    TensorPtr& w = entry.second;
                    if (!w || w->dtype() != DataType::TQ1_0 || w->device() != DeviceType::CPU)
                        continue;
                    ops::prewarm_tq1_0_repack(w);
                    ++tensors;
                }
            }
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0).count();
            LOG_INFO("mellum: prewarmed TQ1_0 2-bit repack for " + std::to_string(tensors) +
                     " tensors (" + std::to_string(repack_bytes >> 20) + " MB) in " +
                     std::to_string(static_cast<long long>(ms)) + " ms");
        }
    }
    return true;
}

// Per-dimension YaRN 频率 scale (镜像 ggml rope_yarn + ggml_rope_yarn_corr_dims)。
// 只被全注意力层消费; SWA 层用 plain rope。
void MellumEngine::build_yarn_table() {
    const auto& cfg = model_.config();
    yarn_s_.clear();
    yarn_pair_s_.clear();
    yarn_mscale_ = 1.0f;
    yarn_pair_s_dev_ = nullptr;

    // mellum 在 rope_dimension_count 未设置时回退到 head_dim (与 xing4 不同)。
    const int dim = cfg.rope_dimension_count > 0 ? cfg.rope_dimension_count : cfg.head_dim;
    if (!build_yarn_freq_table(cfg, dim, yarn_s_, yarn_mscale_))
        return;

    // 导出 per-pair 表: half-split 配对 (d, d+half) 对应 ggml dim 对 (2d, 2d+1)。
    yarn_pair_s_ = yarn_pair_table(yarn_s_);

    LOG_INFO("mellum: yarn table built (dim " + std::to_string(dim) + ", mscale " +
             std::to_string(yarn_mscale_) + ")");
}

const float* MellumEngine::yarn_pair_s_dev_ptr() {
    return yarn_table_dev_ptr(yarn_pair_s_, yarn_pair_s_dev_);
}

// ============================================================================
// forward_layer: attn (dual-mode rope) + routed MoE
// ============================================================================

TensorPtr MellumEngine::forward_layer(const TensorPtr& hidden, const LayerExecutionContext& lctx) {
    const auto& cfg = lctx.config;
    const auto& lw = lctx.weights;
    const int seq_len = lctx.seq_len();
    const int num_heads = cfg.num_heads;
    const int num_kv_heads = cfg.num_kv_heads;
    const int head_dim = cfg.head_dim;

    bool is_swa = (lctx.layer_idx < (int)cfg.swa_layers.size()) && cfg.swa_layers[lctx.layer_idx] == 1;

    // ---- Attention ----
    TensorPtr normed;
    {
        PERF_SCOPE("layer/attn_norm");
        normed = ops::rms_norm(hidden, lw.attn_norm(), cfg.rms_norm_eps);
    }

    const DeviceType dev = lctx.device.type;
    TensorPtr q, k, v;
    if (dev == DeviceType::CUDA) {
#ifdef USE_CUDA
        PERF_SCOPE("layer/attn_proj");
        cudaStream_t stream = 0;
        // q/k/v share the same normalized hidden state: quantize it once for
        // the three TQ1_0 decode GEMVs instead of once per projection.
        static const bool attn_repack = (std::getenv("FORGE_ATTN_REPACK") != nullptr);
        if (seq_len <= 4 && attn_repack)
            cuda::gemv_prepare_shared_x_i8x2(static_cast<const float*>(normed->data()),
                                             cfg.hidden_dim, seq_len, 3, stream);
        q = ops::matmul_transB(normed, lw.wq());
        k = ops::matmul_transB(normed, lw.wk());
        v = ops::matmul_transB(normed, lw.wv());
        if (lw.attn_q_norm()) {
            auto q_norm_w = restore_device(lw.attn_q_norm(), DeviceType::CUDA);
            cuda::launch_rms_norm(static_cast<const float*>(q->data()),
                                  static_cast<const float*>(q_norm_w->data()),
                                  static_cast<float*>(q->data()), seq_len * num_heads, head_dim,
                                  cfg.rms_norm_eps, stream);
        }
        if (lw.attn_k_norm()) {
            auto k_norm_w = restore_device(lw.attn_k_norm(), DeviceType::CUDA);
            cuda::launch_rms_norm(static_cast<const float*>(k->data()),
                                  static_cast<const float*>(k_norm_w->data()),
                                  static_cast<float*>(k->data()), seq_len * num_kv_heads,
                                  head_dim, cfg.rms_norm_eps, stream);
        }
#endif
    } else {
        PERF_SCOPE("layer/attn_proj");
        q = ensure_cpu(ops::matmul_transB(normed, lw.wq()));
        k = ensure_cpu(ops::matmul_transB(normed, lw.wk()));
        v = ensure_cpu(ops::matmul_transB(normed, lw.wv()));
        if (lw.attn_q_norm())
            per_head_rms_norm_cpu(static_cast<float*>(q->data()),
                                  load_head_norm_weight(lw.attn_q_norm(), head_dim), seq_len,
                                  num_heads, head_dim, cfg.rms_norm_eps);
        if (lw.attn_k_norm())
            per_head_rms_norm_cpu(static_cast<float*>(k->data()),
                                  load_head_norm_weight(lw.attn_k_norm(), head_dim), seq_len,
                                  num_kv_heads, head_dim, cfg.rms_norm_eps);
    }

    // ---- RoPE: SWA 层 plain (freq_base_swa) / 全注意力层 yarn (freq_base) ----
    // 批量 decode: flat [rows, dim] 批式路径(行独立算子 + 批式 paged
    // attention), 由 forward_batch_decode(_flat) 携带 batch 指针进入。
#ifdef USE_CUDA
    const bool batch_decode = lctx.request.batch && lctx.request.batch->is_decode();
#else
    const bool batch_decode = false;
#endif
    auto q_rope = std::make_shared<Tensor>(DataType::FP32, q->shape(), dev);
    auto k_rope = std::make_shared<Tensor>(DataType::FP32, k->shape(), dev);
    int n_rot = is_swa ? cfg.rope_dim_count_swa : cfg.rope_dim_count;
    if (n_rot <= 0)
        n_rot = cfg.rope_dimension_count > 0 ? cfg.rope_dimension_count : head_dim;
    const bool partial_rope = n_rot < head_dim;
    if (batch_decode) {
        PERF_SCOPE("layer/rope_batch");
#ifdef USE_CUDA
        if (dev != DeviceType::CUDA)
            throw std::runtime_error(
                "batch decode RoPE requires CUDA layer (device gate in forward_batch)");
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
        if (is_swa || !cfg.rope_yarn_enabled) {
            const float theta = is_swa ? cfg.rope_theta_swa : cfg.rope_theta;
            // plain 数学 = NeoX half-split, q_scale=1, 无 freq factors。
            if (partial_rope) {
                cuda::launch_rope_gqa_partial(
                    static_cast<const float*>(q->data()), static_cast<const float*>(k->data()),
                    static_cast<float*>(q_rope->data()), static_cast<float*>(k_rope->data()),
                    num_heads, num_kv_heads, head_dim, n_rot, rows, 0, theta, 0, d_positions);
            } else {
                cuda::launch_rope_gemma4_gqa_rows(
                    static_cast<const float*>(q->data()), static_cast<const float*>(k->data()),
                    static_cast<float*>(q_rope->data()), static_cast<float*>(k_rope->data()),
                    num_heads, num_kv_heads, head_dim, rows, theta, nullptr, 1.0f, d_positions, 0);
            }
        } else {
            // yarn 批式内核: 数学与 launch_rope_gqa_yarn 逐位一致, 位置逐行。
            cuda::launch_rope_gqa_yarn_rows(
                static_cast<const float*>(q->data()), static_cast<const float*>(k->data()),
                static_cast<float*>(q_rope->data()), static_cast<float*>(k_rope->data()),
                num_heads, num_kv_heads, head_dim, rows, cfg.rope_theta, yarn_pair_s_dev_ptr(),
                yarn_mscale_, d_positions, 0);
        }
#endif  // USE_CUDA
    } else if (is_swa || !cfg.rope_yarn_enabled) {
        const float theta = is_swa ? cfg.rope_theta_swa : cfg.rope_theta;
        if (dev == DeviceType::CUDA) {
#ifdef USE_CUDA
            if (partial_rope) {
                cuda::launch_rope_gqa_partial(
                    static_cast<const float*>(q->data()), static_cast<const float*>(k->data()),
                    static_cast<float*>(q_rope->data()), static_cast<float*>(k_rope->data()),
                    num_heads, num_kv_heads, head_dim, n_rot, seq_len, lctx.rope_pos(), theta);
            } else {
                cuda::launch_rope_gqa(static_cast<const float*>(q->data()),
                                      static_cast<const float*>(k->data()),
                                      static_cast<float*>(q_rope->data()),
                                      static_cast<float*>(k_rope->data()), num_heads, num_kv_heads,
                                      head_dim, seq_len, lctx.rope_pos(), theta);
            }
#endif
        } else if (partial_rope) {
            apply_rope_partial_qk(static_cast<const float*>(q->data()),
                                  static_cast<const float*>(k->data()),
                                  static_cast<float*>(q_rope->data()),
                                  static_cast<float*>(k_rope->data()), seq_len, num_heads,
                                  num_kv_heads, head_dim, n_rot, lctx.rope_pos(), theta);
        } else {
            apply_rope_standard(static_cast<const float*>(q->data()),
                                static_cast<const float*>(k->data()),
                                static_cast<float*>(q_rope->data()),
                                static_cast<float*>(k_rope->data()), seq_len, num_heads,
                                num_kv_heads, head_dim, lctx.rope_pos(), theta);
        }
    } else {
        if (dev == DeviceType::CUDA) {
#ifdef USE_CUDA
            cuda::launch_rope_gqa_yarn(
                static_cast<const float*>(q->data()), static_cast<const float*>(k->data()),
                static_cast<float*>(q_rope->data()), static_cast<float*>(k_rope->data()),
                num_heads, num_kv_heads, head_dim, seq_len, lctx.rope_pos(), cfg.rope_theta,
                yarn_pair_s_dev_ptr(), yarn_mscale_);
#endif
        } else {
            apply_rope_yarn_cpu(static_cast<const float*>(q->data()),
                                static_cast<const float*>(k->data()),
                                static_cast<float*>(q_rope->data()),
                                static_cast<float*>(k_rope->data()), seq_len, num_heads,
                                num_kv_heads, head_dim, lctx.rope_pos(), cfg.rope_theta,
                                yarn_pair_s_.data(), yarn_mscale_);
        }
    }

    // ---- KV write (storage-aware: paged PagedKVStorage or contiguous KVCache) ----
    // 批量 decode 跳过: KV 写由批式 attention 助手完成(图模式 scatter +
    // runner 两相记账; 非图 write_kv 逐行)。
    if (!batch_decode) {
    if (kv_memory_) {
        if (!kv_memory_->write_kv(lctx.layer_idx, lctx.seq_id(), lctx.start_pos(), seq_len, k_rope,
                                  v)) {
            throw std::runtime_error("mellum: KV write failed at layer " +
                                     std::to_string(lctx.layer_idx) +
                                     " (paged page pool exhausted or invalid seq)");
        }
    } else {
        if (kv_cache_.update(lctx.layer_idx, lctx.seq_id(), lctx.start_pos(), k_rope, v,
                             seq_len) < 0) {
            throw std::runtime_error("mellum: KV cache overflow at layer " +
                                     std::to_string(lctx.layer_idx) + ": write_pos=" +
                                     std::to_string(lctx.start_pos()) + " seq_len=" +
                                     std::to_string(seq_len));
        }
    }
    }

    // ---- Attention ----
    TensorPtr attn_out;
    if (batch_decode) {
        PERF_SCOPE("layer/attention_batch");
#ifdef USE_CUDA
        if (!kv_memory_ || !kv_memory_->is_paged())
            throw std::runtime_error("batch decode requires paged KV (gated in forward_batch)");
        // SWA 层: 可见段 [max(0, pos-n_swa+1), pos]。图模式用 runner 预上传的
        // d_kv_start 第 [1] 半; 非图模式就地 staging 逐行窗口起点。
        BatchKvWindow window;
        std::vector<int32_t> swa_starts;
        if (is_swa && cfg.n_swa > 0) {
            window.kv_start_half = 1;
            swa_starts.resize(static_cast<size_t>(seq_len));
            for (int i = 0; i < seq_len; ++i) {
                const auto& item = lctx.request.batch->items[static_cast<size_t>(i)];
                const int64_t pos =
                    item.positions.empty() ? item.start_pos : item.positions[0];
                swa_starts[static_cast<size_t>(i)] =
                    static_cast<int32_t>(std::max<int64_t>(0, pos + 1 - cfg.n_swa));
            }
            window.host_starts = swa_starts.data();
        }
        attn_out = paged_kv_write_and_attend_rows(
            kv_memory_.get(), kv_memory_->storage(), lctx.layer_idx, q_rope, k_rope, v,
            *lctx.request.batch, lctx.request.batch_graph, seq_len, num_heads, num_kv_heads,
            head_dim, is_swa && cfg.n_swa > 0 ? &window : nullptr);
        if (!attn_out) {
            // forward_batch 的门控(paged + dtype 白名单)已排除全部已知前置
            // 失败; 到这里说明门控被绕过, 大声失败而非静默出错码。
            throw std::runtime_error("batch decode: batched paged attention unavailable");
        }
#endif
    } else {
        // (shared, storage-aware executor; scale 1/sqrt(head_dim) 内置)
        // Bind the paged storage (if any) so attend reads K/V from kv_memory_ when
        // paged; mirrors Qwen35FullAttention::attend.
        if (kv_memory_) {
            attn_.set_storage(kv_memory_->is_paged() ? &kv_memory_->storage() : nullptr);
        }
        PERF_SCOPE("layer/attention");
        attn_out =
            attn_.attend(q_rope, cfg, lctx.layer_idx, seq_len, dev, nullptr, lctx.seq_id(),
                         /*causal=*/true);
    }

    // ---- wo 投影 + 残差 ----
    {
        PERF_SCOPE("layer/attn_proj");
        attn_out = ops::matmul_transB(attn_out, lw.wo());
    }
    auto attn_residual = ops::add(hidden, attn_out);

    // ---- 路由-only SiLU MoE + 残差 ----
    TensorPtr moe_out = MellumMoe::apply(attn_residual, lctx, this);
    return ops::add(attn_residual, moe_out);
}

// ============================================================================
// 批量 decode(paged KV)—— flat 批式路径 + CUDA Graph(BatchGraphRunner)
// ============================================================================
// 与 GenericEngine 同骨架, 差异仅:
//   - RoPE 双模式: SWA 层 plain(批式 NeoX half-split 内核) / 全注意力层 yarn
//     (launch_rope_gqa_yarn_rows, 数学与单序列 yarn 内核逐位一致, 位置逐行);
//   - SWA 层 attention 用批式助手的 per-row kv_start 段
//     ([max(0, pos-n_swa+1), pos], 页表仍绝对索引);
//   - MoE fused 路径行独立, [rows, H] 直接支持(图路径跳过 router 上报 D2H);
//   - per-head Q/K RMSNorm 行独立(launch_rms_norm 在 [rows*heads, head_dim])。

bool MellumEngine::batch_decode_supported(const ModelConfig& cfg) const {
    // yarn (全注意力层) 与 plain (SWA 层) 都有批式内核; per-head QK-norm
    // 由 launch_rms_norm 逐头处理, 无需门控。
    if (cfg.n_expert <= 0 || cfg.n_expert_used <= 0)
        return false;
    if (cfg.norm_type != NormType::RMSNorm)
        return false;
    return true;
}

// ============================================================================
// 批式 decode 差异点 —— 门控/入口/flat/图钩子骨架全部由 TransformerEngine
// 公共路径 + CommonBatchGraphHooks 负责, 这里只保留 mellum 的差异点。
// ============================================================================

// 捕获安全 gate: MoE 必须走 fused 全设备路径; 回退路径是 CPU 往返(不可
// 捕获); per-head Q/K norm 权重的惰性 H2D 在捕获区内是非法 pageable 拷贝。
bool MellumEngine::batch_graph_extra_gates(const InferenceBatch& batch) const {
    (void)batch;
    const auto& cfg = model_.config();
    if (expert_paging_enabled())
        return false;
    if (std::getenv("FORGE_FORCE_MOE_FALLBACK"))
        return false;
    for (int i = 0; i < cfg.num_layers; ++i) {
        const auto& lw = weights_.layers[static_cast<size_t>(i)];
        auto g3 = lw.ffn_gate_exps();
        auto u3 = lw.ffn_up_exps();
        auto d3 = lw.ffn_down_exps();
        if (!g3 || !u3 || !d3 || g3->device() != DeviceType::CUDA)
            return false;
        const bool widths_equal = g3->shape()[1] == u3->shape()[1];
        if (!widths_equal)
            return false;
        if (!moe_kernel_supported(g3->dtype(), ctx_.params().n_batch) ||
            !moe_kernel_supported(u3->dtype(), ctx_.params().n_batch) ||
            !moe_kernel_supported(d3->dtype(), ctx_.params().n_batch))
            return false;
        if (!expert_axis_outermost(g3, cfg.n_expert) ||
            !expert_axis_outermost(u3, cfg.n_expert) ||
            !expert_axis_outermost(d3, cfg.n_expert))
            return false;
        // per-head Q/K norm 权重必须已在 CUDA: restore_device 的惰性 H2D
        // 在捕获区内是非法 pageable 拷贝(单序列路径每次调用都会重拷, 捕获
        // 区内不允许)。
        if (lw.attn_q_norm() && lw.attn_q_norm()->device() != DeviceType::CUDA)
            return false;
        if (lw.attn_k_norm() && lw.attn_k_norm()->device() != DeviceType::CUDA)
            return false;
    }
    return true;
}

#ifdef USE_CUDA
// 批式图钩子骨架(usable/stage/commit/region, 含 SWA 窗口段填充与 fused MoE
// 检查)已上收到 CommonBatchGraphHooks(inference/graph/batch_graph_hooks.cpp)
// 与本引擎的 batch_graph_extra_gates; stage 的 SWA kv_start 公式由公共骨架
// 统一按 cfg.n_swa 填充。
#endif  // USE_CUDA

}  // namespace forge
