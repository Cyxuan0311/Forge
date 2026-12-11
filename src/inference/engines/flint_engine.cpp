#include "forge/engines/flint_engine.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "cpu/common/thread_pool.h"
#include "cpu/gdn.h"  // ops::expert_quant_view (逐专家回退路径)
#ifdef USE_AVX2
#    include "cpu/arch/x86/repack.h"  // ops::get_repacked_q4_K/q6_K
#endif
#include <string_view>

#include "cuda/cuda_gdn.h"
#include "cuda/cuda_gemv.h"  // grouped IQ MoE (gateup/down _dt) + moe_accumulate (cuda_gdn.h)
#include "forge/cuda_kernels.h"
#include "forge/cuda_mem_pool.h"
#include "forge/inference/graph/batch_graph_hooks.h"
#include "forge/inference/layers/paged_decode_batch.h"
#include "forge/inference/layers/per_head_norm.h"
#include "forge/inference/tensor_device_utils.h"
#include "forge/inference_batch.h"
#include "forge/kv_storage.h"
#include "forge/logger.h"
#include "forge/operators.h"
#include "forge/perf_profiler.h"

#ifdef USE_CUDA
#    include <cuda_runtime.h>
#endif

namespace forge {

namespace {

// MoE 融化路径支持的专家 dtype (launch_moe_expert_iq_*_dt 覆盖的集合)。
bool moe_dt_supported(DataType dt) {
    switch (dt) {
    case DataType::IQ2_XXS:
    case DataType::IQ2_S:
    case DataType::IQ3_XXS:
    case DataType::IQ1_M:
    case DataType::IQ1_S:
    case DataType::IQ4_XS:
        return true;
    default:
        return false;
    }
}

// K-quant 专家 dtype 走 slot 语义的分组 GEMM 内核 (Q4_K_M 常态:
// gate/up=Q4_K, down=Q6_K), 与逐专家回退路径的数学一致, 但路由留在设备端。
bool moe_slots_dt_supported(DataType dt) {
    switch (dt) {
    case DataType::Q4_0:
    case DataType::Q4_K:
    case DataType::Q5_0:
    case DataType::Q5_K:
    case DataType::Q6_K:
    case DataType::Q8_0:
        return true;
    default:
        return false;
    }
}

#ifdef USE_CUDA
// slot 语义 gate/up: 输出按 [n_tokens*n_expert_used, N] 逐专家存放。
// use_rp: 行并行内核 (K 方向每 lane 一块), 仅 decode 小 M 使用。
void moe_slots_gateup(DataType dt, const float* x, const void* q_gate, const void* q_up,
                      float* out_gate, float* out_up, const int* expert_indices, int K, int N,
                      int n_expert, int n_expert_used, int n_tokens, bool use_rp) {
#    define FORGE_MOE_GATEUP_CASE(DT)                                                          \
        do {                                                                                   \
            if (use_rp)                                                                        \
                cuda::launch_moe_expert_gateup_slots_rp<DT>(x, q_gate, q_up, out_gate, out_up, \
                                                            expert_indices, K, N, n_expert,    \
                                                            n_expert_used, n_tokens, 0);       \
            else                                                                               \
                cuda::launch_moe_expert_gateup_slots<DT>(x, q_gate, q_up, out_gate, out_up,    \
                                                         expert_indices, K, N, n_expert,       \
                                                         n_expert_used, n_tokens, 0);          \
        } while (0)
    switch (dt) {
    case DataType::Q4_0:
        FORGE_MOE_GATEUP_CASE(DataType::Q4_0);
        break;
    case DataType::Q5_0:
        FORGE_MOE_GATEUP_CASE(DataType::Q5_0);
        break;
    case DataType::Q4_K:
        FORGE_MOE_GATEUP_CASE(DataType::Q4_K);
        break;
    case DataType::Q5_K:
        FORGE_MOE_GATEUP_CASE(DataType::Q5_K);
        break;
    case DataType::Q6_K:
        FORGE_MOE_GATEUP_CASE(DataType::Q6_K);
        break;
    case DataType::Q8_0:
        FORGE_MOE_GATEUP_CASE(DataType::Q8_0);
        break;
    default:
        break;
    }
#    undef FORGE_MOE_GATEUP_CASE
}

// slot 语义 down: 同一 token 的 top-k 专家按 slot 序加权累加到 out[token, :]。
// use_v3: 逐 slot 行并行内核 (K 方向块少时远快于通用 slot 内核) + 归约,
// 仅 decode 小 M 使用; prefill 走通用内核。
void moe_slots_down(DataType dt, const float* x, const void* q_down, float* out, float* part,
                    const int* expert_indices, const float* expert_weights, int K, int N,
                    int n_expert, int n_expert_used, int n_tokens, bool use_v3) {
#    define FORGE_MOE_DOWN_CASE(DT)                                                             \
        do {                                                                                    \
            if (use_v3)                                                                         \
                cuda::launch_moe_expert_down_slots_v3<DT>(x, q_down, out, part, expert_indices, \
                                                          expert_weights, K, N, n_expert,       \
                                                          n_expert_used, n_tokens, 0);          \
            else                                                                                \
                cuda::launch_moe_expert_down_slots<DT>(x, q_down, out, expert_indices,          \
                                                       expert_weights, K, N, n_expert,          \
                                                       n_expert_used, n_tokens, 0);             \
        } while (0)
    switch (dt) {
    case DataType::Q4_0:
        FORGE_MOE_DOWN_CASE(DataType::Q4_0);
        break;
    case DataType::Q5_0:
        FORGE_MOE_DOWN_CASE(DataType::Q5_0);
        break;
    case DataType::Q4_K:
        FORGE_MOE_DOWN_CASE(DataType::Q4_K);
        break;
    case DataType::Q5_K:
        FORGE_MOE_DOWN_CASE(DataType::Q5_K);
        break;
    case DataType::Q6_K:
        FORGE_MOE_DOWN_CASE(DataType::Q6_K);
        break;
    case DataType::Q8_0:
        FORGE_MOE_DOWN_CASE(DataType::Q8_0);
        break;
    default:
        break;
    }
#    undef FORGE_MOE_DOWN_CASE
}
#endif  // USE_CUDA

// 排障逃生门: FORGE_MOE_NO_FUSE=1 强制逐专家回退 (host 路由 + matmul_transB),
// 用于区分"融化内核组成"与"注意力/其它层"导致的数值偏差。默认走融化路径。
bool moe_fuse_disabled() {
    const char* e = getenv("FORGE_MOE_NO_FUSE");
    return e && e[0] != '0';
}

}  // namespace

FlintEngine::FlintEngine(Model& model, InferenceContext& ctx)
    : TransformerEngine(model, ctx), attn_(kv_cache_) {
    if (!init_weights())
        throw std::runtime_error("FlintEngine: failed to initialize weights");
}

bool FlintEngine::init_weights() {
    return weights_.init(model_.weights(), model_.config());
}

std::shared_ptr<FlintEngine::PrepackedExperts> FlintEngine::get_prepacked_experts(
    const LayerWeights& lw, int layer_idx) {
    std::lock_guard<std::mutex> lock(prepack_mutex_);
    auto it = prepack_cache_.find(layer_idx);
    if (it != prepack_cache_.end())
        return it->second;

    auto cache = std::make_shared<PrepackedExperts>();
#ifdef USE_AVX2
    auto gate = lw.ffn_gate_exps();
    auto up = lw.ffn_up_exps();
    auto down = lw.ffn_down_exps();
    if (gate && up && down && gate->device() == DeviceType::CPU &&
        up->device() == DeviceType::CPU && down->device() == DeviceType::CPU &&
        gate->dtype() == DataType::Q4_K && up->dtype() == DataType::Q4_K &&
        (down->dtype() == DataType::Q4_K || down->dtype() == DataType::Q6_K) && gate->ndim() == 3 &&
        up->ndim() == 3 && down->ndim() == 3) {
        const int n_expert = static_cast<int>(gate->shape()[0]);
        // gate/up: [n_expert, n_ff, hidden]; down: [n_expert, hidden, n_ff].
        const int N = static_cast<int>(gate->shape()[1]);
        const int K = static_cast<int>(gate->shape()[2]);
        const int down_N = static_cast<int>(down->shape()[1]);
        const int down_K = static_cast<int>(down->shape()[2]);
        if (N > 0 && K % 256 == 0 && N % 16 == 0 && n_expert > 0 && up->shape()[0] == n_expert &&
            down->shape()[0] == n_expert && up->shape()[1] == N && up->shape()[2] == K &&
            down_N > 0 && down_N % 8 == 0 && down_K == N) {
            cache->valid = true;
            cache->K = K;
            cache->N = N;
            cache->down_K = down_K;
            cache->down_N = down_N;
            cache->down_dtype = down->dtype();
            cache->gate_w = gate;
            cache->up_w = up;
            cache->down_w = down;
            cache->n_expert = n_expert;
            cache->gate.reset(new std::atomic<const uint8_t*>[n_expert]);
            cache->up.reset(new std::atomic<const uint8_t*>[n_expert]);
            cache->down.reset(new std::atomic<const uint8_t*>[n_expert]);
            for (int e = 0; e < n_expert; ++e) {
                cache->gate[e].store(nullptr, std::memory_order_relaxed);
                cache->up[e].store(nullptr, std::memory_order_relaxed);
                cache->down[e].store(nullptr, std::memory_order_relaxed);
            }
        }
    }
#endif
    prepack_cache_[layer_idx] = cache;
    return cache;
}

bool FlintEngine::ensure_prepacked_expert(const std::shared_ptr<PrepackedExperts>& cache, int e) {
#ifdef USE_AVX2
    if (!cache || !cache->valid || e < 0 || e >= cache->n_expert)
        return false;
    if (cache->gate[e].load(std::memory_order_acquire) &&
        cache->up[e].load(std::memory_order_acquire) &&
        cache->down[e].load(std::memory_order_acquire))
        return true;
    {
        std::lock_guard<std::mutex> lock(cache->mutex);
        if (!cache->gate[e].load(std::memory_order_relaxed)) {
            const int n_expert = static_cast<int>(cache->gate_w->shape()[0]);
            auto gv = ops::expert_quant_view(cache->gate_w, e, n_expert);
            auto uv = ops::expert_quant_view(cache->up_w, e, n_expert);
            auto dv = ops::expert_quant_view(cache->down_w, e, n_expert);
            if (!gv || !uv || !dv)
                return false;
            cache->gate[e].store(ops::get_repacked_q4_K(gv->data(), cache->K, cache->N),
                                 std::memory_order_release);
            cache->up[e].store(ops::get_repacked_q4_K(uv->data(), cache->K, cache->N),
                               std::memory_order_release);
            cache->down[e].store(
                cache->down_dtype == DataType::Q4_K
                    ? ops::get_repacked_q4_K(dv->data(), cache->down_K, cache->down_N)
                    : ops::get_repacked_q6_K(dv->data(), cache->down_K, cache->down_N),
                std::memory_order_release);
        }
    }
    return cache->gate[e].load(std::memory_order_acquire) &&
           cache->up[e].load(std::memory_order_acquire) &&
           cache->down[e].load(std::memory_order_acquire);
#else
    (void)cache;
    (void)e;
    return false;
#endif
}

// ============================================================================
// forward_layer: 条件 RoPE attn(+sinks) + lead-dense / 无分组 sigmoid MoE
// ============================================================================

TensorPtr FlintEngine::forward_layer(const TensorPtr& hidden, const LayerExecutionContext& lctx) {
    const auto& cfg = lctx.config;
    const auto& lw = lctx.weights;
    const int seq_len = lctx.seq_len();
    const int num_heads = cfg.num_heads;
    const int num_kv_heads = cfg.num_kv_heads;
    const int head_dim = cfg.head_dim;

    bool is_swa = (lctx.layer_idx < static_cast<int>(cfg.swa_layers.size())) &&
                  cfg.swa_layers[lctx.layer_idx] == 1;
    (void)is_swa;  // SWA 窗口语义在 KV cache ring (基类) 内实现

    // ---- Attention ----
    TensorPtr normed;
    {
        PERF_SCOPE("layer/attn_norm");
        normed = ops::rms_norm(hidden, lw.attn_norm(), cfg.rms_norm_eps);
    }

    const DeviceType dev = lctx.device.type;

    auto stage_stats = [&](const TensorPtr& t, const char* tag) {
        const char* env = getenv("FORGE_DEBUG_STAGES");
        if (!env || atoi(env) != lctx.layer_idx || !t)
            return;
        auto h = ensure_cpu(t);
        const float* p = static_cast<const float*>(h->data());
        const int64_t n = h->numel();
        double sum = 0.0;
        float mx = 0.0f;
        for (int64_t i = 0; i < n; ++i) {
            sum += std::fabs((double)p[i]);
            mx = std::max(mx, std::fabs(p[i]));
        }
        LOG_ERROR("[stage] il=" + std::to_string(lctx.layer_idx) + " " + tag +
                  " meanabs=" + std::to_string(sum / (double)n) + " absmax=" + std::to_string(mx) +
                  " p=[" + std::to_string(p[0]) + ", " + std::to_string(p[1]) + ", " +
                  std::to_string(p[2]) + ", " + std::to_string(p[3]) + ", " + std::to_string(p[4]) +
                  ", " + std::to_string(p[5]) + ", " + std::to_string(p[6]) + ", " +
                  std::to_string(p[7]) + "]");
    };

    TensorPtr q, k, v;
    TensorPtr q_norm_w_h, k_norm_w_h;  // CPU 路径保活

    // MiniCPM5 attention gate is a PROJECTION, not a per-channel vector:
    //   gate = sigmoid(attn_norm(x) @ W_gate^T)   // [seq, n_heads*head_dim]
    //   attn_out *= gate                           // before wo
    // llama.cpp minicpm5-moe builds it from the same normalized input as Q/K/V.
    TensorPtr attn_gate_proj;
    if (lw.attn_gate()) {
        PERF_SCOPE("layer/attn_gate_proj");
        attn_gate_proj = ops::matmul_transB(normed, lw.attn_gate());
        if (dev == DeviceType::CUDA)
            attn_gate_proj = restore_device(attn_gate_proj, DeviceType::CUDA);
        else
            attn_gate_proj = ensure_cpu(attn_gate_proj);
    }
    if (dev == DeviceType::CUDA) {
#ifdef USE_CUDA
        PERF_SCOPE("layer/attn_proj");
        q = ops::matmul_transB(normed, lw.wq());
        k = ops::matmul_transB(normed, lw.wk());
        v = ops::matmul_transB(normed, lw.wv());
        cudaStream_t stream = 0;
        // QK-norm 在 rope 前做, 投影后逐头 RMS ([seq*heads, head_dim] 行主)。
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
                                  static_cast<float*>(k->data()), seq_len * num_kv_heads, head_dim,
                                  cfg.rms_norm_eps, stream);
        }
#endif
    } else {
        PERF_SCOPE("layer/attn_proj");
        q = ensure_cpu(ops::matmul_transB(normed, lw.wq()));
        k = ensure_cpu(ops::matmul_transB(normed, lw.wk()));
        v = ensure_cpu(ops::matmul_transB(normed, lw.wv()));
        if (lw.attn_q_norm()) {
            q_norm_w_h = ensure_cpu(lw.attn_q_norm());
            per_head_rms_norm_cpu(static_cast<float*>(q->data()),
                                  static_cast<const float*>(q_norm_w_h->data()), seq_len, num_heads,
                                  head_dim, cfg.rms_norm_eps);
        }
        if (lw.attn_k_norm()) {
            k_norm_w_h = ensure_cpu(lw.attn_k_norm());
            per_head_rms_norm_cpu(static_cast<float*>(k->data()),
                                  static_cast<const float*>(k_norm_w_h->data()), seq_len,
                                  num_kv_heads, head_dim, cfg.rms_norm_eps);
        }
    }

    {
        stage_stats(normed, "normed");
        stage_stats(lw.attn_sinks(), "sinks");
        stage_stats(q, "q_after_qknorm");
        stage_stats(k, "k_after_qknorm");
        stage_stats(v, "v");
    }

    // 批量 decode: flat [rows, dim] 批式路径(行独立算子 + 批式 paged
    // attention), 由 forward_batch_decode(_flat) 携带 batch 指针进入。
#ifdef USE_CUDA
    const bool batch_decode = lctx.request.batch && lctx.request.batch->is_decode();
#else
    const bool batch_decode = false;
#endif

    // ---- RoPE: 条件应用 (attention.rope_pattern[i]); standard half-split plain ----
    TensorPtr q_rope = q, k_rope = k;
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
        if (cfg.has_rope(lctx.layer_idx)) {
            q_rope = std::make_shared<Tensor>(DataType::FP32, q->shape(), DeviceType::CUDA);
            k_rope = std::make_shared<Tensor>(DataType::FP32, k->shape(), DeviceType::CUDA);
            // standard half-split plain 数学, q_scale=1, 无 freq factors。
            cuda::launch_rope_gemma4_gqa_rows(
                static_cast<const float*>(q->data()), static_cast<const float*>(k->data()),
                static_cast<float*>(q_rope->data()), static_cast<float*>(k_rope->data()), num_heads,
                num_kv_heads, head_dim, rows, cfg.rope_theta, nullptr, 1.0f, d_positions, 0);
        }
#endif  // USE_CUDA
    } else if (cfg.has_rope(lctx.layer_idx)) {
        PERF_SCOPE("layer/rope");
        auto rope_result = rope_executor_.apply(q, k, cfg, lctx.rope_pos(), seq_len, dev);
        q_rope = rope_result.q_rope;
        k_rope = rope_result.k_rope;
    }

    // ---- KV write (storage-aware: paged PagedKVStorage or contiguous KVCache) ----
    // 批量 decode 跳过: KV 写由批式 attention 助手完成(图模式 scatter +
    // runner 两相记账; 非图 write_kv 逐行)。
    if (!batch_decode) {
        if (kv_memory_) {
            if (!kv_memory_->write_kv(lctx.layer_idx, lctx.seq_id(), lctx.start_pos(), seq_len,
                                      k_rope, v)) {
                throw std::runtime_error("flint: KV write failed at layer " +
                                         std::to_string(lctx.layer_idx) +
                                         " (paged page pool exhausted or invalid seq)");
            }
        } else {
            if (kv_cache_.update(lctx.layer_idx, lctx.seq_id(), lctx.start_pos(), k_rope, v,
                                 seq_len) < 0) {
                throw std::runtime_error("flint: KV cache overflow at layer " +
                                         std::to_string(lctx.layer_idx) +
                                         ": write_pos=" + std::to_string(lctx.start_pos()) +
                                         " seq_len=" + std::to_string(seq_len));
            }
        }
    }

    stage_stats(q_rope, "q_rope");
    stage_stats(k_rope, "k_rope");
    // ---- Attention (per-head sink logit 参与在线 softmax) ----
    TensorPtr attn_out;
    if (batch_decode) {
        PERF_SCOPE("layer/attention_batch");
#ifdef USE_CUDA
        if (!kv_memory_ || !kv_memory_->is_paged())
            throw std::runtime_error("batch decode requires paged KV (gated in forward_batch)");
        // per-seq paged 路径(基类 attend)不施加 SWA 窗口 → 批式路径同样
        // 全因果段(kv_start_half=0), 与 flat/图两路一致。
        BatchKvWindow window;
        window.sinks = batch_sinks_dev_ ? static_cast<const float*>(batch_sinks_dev_->data()) +
                                              static_cast<size_t>(lctx.layer_idx) *
                                                  static_cast<size_t>(num_heads)
                                        : nullptr;
        attn_out = paged_kv_write_and_attend_rows(
            kv_memory_.get(), kv_memory_->storage(), lctx.layer_idx, q_rope, k_rope, v,
            *lctx.request.batch, lctx.request.batch_graph, seq_len, num_heads, num_kv_heads,
            head_dim, &window);
        if (!attn_out) {
            // forward_batch 的门控(paged + dtype 白名单 + sinks 已建)已排除
            // 全部已知前置失败; 到这里说明门控被绕过, 大声失败而非静默。
            throw std::runtime_error("batch decode: batched paged attention unavailable");
        }
#endif
    } else {
        if (kv_memory_) {
            attn_.set_storage(kv_memory_->is_paged() ? &kv_memory_->storage() : nullptr);
        }
        PERF_SCOPE("layer/attention");
        attn_out = attn_.attend(q_rope, cfg, lctx.layer_idx, seq_len, dev, nullptr, lctx.seq_id(),
                                /*causal=*/true, 0, lw.attn_sinks());
    }

    stage_stats(attn_out, "attn_raw");

    // Optional per-head attention output gate (MiniCPM5): attn_out *= sigmoid(gate).
    // `gate` here is the projected [seq, num_heads*head_dim] activation computed
    // above (W_attn_gate is a full matrix), applied before the wo projection.
    if (attn_gate_proj && attn_out) {
        PERF_SCOPE("layer/attn_gate");
        auto gated = std::make_shared<Tensor>(DataType::FP32, attn_out->shape(), dev);
        if (dev == DeviceType::CUDA) {
#ifdef USE_CUDA
            auto gate_dev = restore_device(attn_gate_proj, DeviceType::CUDA);
            cuda::launch_sigmoid_mul(static_cast<const float*>(gate_dev->data()),
                                     static_cast<const float*>(attn_out->data()),
                                     static_cast<float*>(gated->data()),
                                     static_cast<int>(attn_out->numel()), 0);
#endif
        } else {
            auto gate_cpu = ensure_cpu(attn_gate_proj);
            auto attn_cpu = ensure_cpu(attn_out);
            const float* g = static_cast<const float*>(gate_cpu->data());
            const float* a = static_cast<const float*>(attn_cpu->data());
            float* o = static_cast<float*>(gated->data());
            const int64_t n = attn_out->numel();
            for (int64_t i = 0; i < n; ++i)
                o[i] = a[i] / (1.0f + std::exp(-g[i]));
        }
        attn_out = gated;
    }

    // ---- wo 投影 + 残差 ----
    {
        PERF_SCOPE("layer/attn_proj");
        attn_out = ops::matmul_transB(attn_out, lw.wo());
    }
    auto attn_residual = ops::add(hidden, attn_out);

    auto debug_stats = [&](const TensorPtr& t, const char* tag) {
        const char* env = getenv("FORGE_DEBUG_LAYER");
        if (!env || !t)
            return;
        const bool all = std::strcmp(env, "all") == 0;
        if (!all && atoi(env) != lctx.layer_idx)
            return;
        if (all && std::strcmp(tag, "post_attn") == 0)
            return;
        auto h = ensure_cpu(t);
        const float* p = static_cast<const float*>(h->data());
        const int64_t n = h->numel();
        double sum = 0.0;
        float mx = 0.0f;
        for (int64_t i = 0; i < n; ++i) {
            sum += std::fabs((double)p[i]);
            mx = std::max(mx, std::fabs(p[i]));
        }
        LOG_ERROR("[dbg] layer " + std::to_string(lctx.layer_idx) + " " + tag +
                  " n=" + std::to_string(n) + " meanabs=" + std::to_string(sum / (double)n) +
                  " absmax=" + std::to_string(mx) + " head=[" + std::to_string(p[0]) + ", " +
                  std::to_string(p[1]) + ", " + std::to_string(p[2]) + ", " + std::to_string(p[3]) +
                  "]");
    };
    debug_stats(attn_residual, "post_attn");

    // ---- FFN: leading dense 块 / sigmoid MoE + 残差 ----
    if (lctx.layer_idx < cfg.leading_dense_block_count || !lw.ffn_gate_exps()) {
        // 层数 < leading_dense_block_count 走稠密 FFN; MoE 张量缺失时也退化到
        // 稠密路径 (缺 w1/w2/w3 则跳过, 只做恒等)。
        if (!lw.w1() || !lw.w2() || !lw.w3()) {
            LOG_WARN("FlintEngine: dense FFN layer " + std::to_string(lctx.layer_idx) +
                     " missing w1/w2/w3");
            return attn_residual;
        }
        auto out = apply_dense_ffn(attn_residual, lctx);
        debug_stats(out, "post_ffn");
        return out;
    }
    auto out = apply_moe_ffn(attn_residual, lctx);
    debug_stats(out, "post_ffn");
    return out;
}

TensorPtr FlintEngine::apply_dense_ffn(const TensorPtr& x, const LayerExecutionContext& lctx) {
    const auto& cfg = lctx.config;
    const auto& lw = lctx.weights;
    PERF_SCOPE("layer/ffn_dense");
    TensorPtr ffn_normed = ops::rms_norm(x, lw.ffn_norm(), cfg.rms_norm_eps);
    TensorPtr gate = ops::matmul_transB(ffn_normed, lw.w1());
    TensorPtr up = ops::matmul_transB(ffn_normed, lw.w3());
    TensorPtr gated = ops::silu_multiply(gate, up);
    TensorPtr out = ops::matmul_transB(gated, lw.w2());
    return ops::add(x, out);
}

// ============================================================================
// MoE: sigmoid 门控 (无分组, 无 bias) + 可选 top-k 权重归一 + scale + 共享专家。
// CUDA 融化路径: gate/up 同 dtype、down 可为另一 dtype (UD 混合量化常态), 且各
// dtype ∈ {IQ2_XXS, IQ2_S, IQ3_XXS, IQ1_M, IQ1_S, IQ4_XS} 时走
// launch_moe_expert_iq_*_dt 融化内核 (gateup 与 down 按各自 dtype 分别起内核);
// 其余 dtype / gate 与 up 混合 dtype / CPU 层走逐专家回退 (expert_quant_view +
// matmul_transB 融合点积内核)。
// ============================================================================

TensorPtr FlintEngine::apply_moe_ffn(const TensorPtr& x, const LayerExecutionContext& lctx) {
    const auto& cfg = lctx.config;
    const auto& lw = lctx.weights;
    const int seq_len = lctx.seq_len();
    PERF_SCOPE("layer/moe");

    TensorPtr ffn_normed = ops::rms_norm(x, lw.ffn_norm(), cfg.rms_norm_eps);

    // 共享专家 (SiLU FFN), llama.cpp: cur = add(moe_out, ffn_shexp)。
    TensorPtr shared_out;
    if (lw.ffn_gate_shexp() && lw.ffn_up_shexp() && lw.ffn_down_shexp()) {
        TensorPtr s_gate = ops::matmul_transB(ffn_normed, lw.ffn_gate_shexp());
        TensorPtr s_up = ops::matmul_transB(ffn_normed, lw.ffn_up_shexp());
        TensorPtr s_gated = ops::silu_multiply(s_gate, s_up);
        shared_out = ops::matmul_transB(s_gated, lw.ffn_down_shexp());
    }

    // 路由专家: sigmoid 门控 + 无分组 top-k + 无偏权重归一化。
    // Mirrors llama.cpp build_moe_ffn with expert_gating_func=SIGMOID,
    // n_group=0: probs = sigmoid(logits) 保持无偏, 后乘 norm/scale。
    const int n_expert = cfg.n_expert;
    const int n_expert_used = cfg.n_expert_used > 0 ? cfg.n_expert_used : 1;
    const int hidden_dim = cfg.hidden_dim;
    const DeviceType dev = lctx.device.type;
    const bool on_cuda = dev == DeviceType::CUDA;

    TensorPtr router_logits = ops::matmul_transB(ffn_normed, lw.ffn_gate_inp());  // [seq, n_expert]

    // Optional routing bias (MiniCPM5: exp_probs_b.bias). Used only for top-k
    // selection; expert weights still use the unbiased sigmoid probabilities.
    TensorPtr bias_cpu_holder, bias_dev_holder;
    const float* bias_host = nullptr;
    const float* bias_dev = nullptr;
    if (lw.ffn_exp_probs_b()) {
        bias_cpu_holder = ensure_cpu(lw.ffn_exp_probs_b());
        bias_host = static_cast<const float*>(bias_cpu_holder->data());
        if (on_cuda) {
            bias_dev_holder = restore_device(lw.ffn_exp_probs_b(), DeviceType::CUDA);
            bias_dev = static_cast<const float*>(bias_dev_holder->data());
        }
    }

    const int n_ids = seq_len * n_expert_used;
    if (!moe_.idx_h || moe_.idx_h->numel() < n_ids) {
        moe_.idx_h =
            std::make_shared<Tensor>(DataType::INT32, std::vector<int64_t>{n_ids}, DeviceType::CPU);
        moe_.w_h =
            std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{n_ids}, DeviceType::CPU);
        if (on_cuda) {
            moe_.idx_d = std::make_shared<Tensor>(DataType::INT32, std::vector<int64_t>{n_ids},
                                                  DeviceType::CUDA);
            moe_.w_d = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{n_ids},
                                                DeviceType::CUDA);
        }
    }

    auto gate3d = lw.ffn_gate_exps();
    auto up3d = lw.ffn_up_exps();
    auto down3d = lw.ffn_down_exps();
    // 融化路径: gate/up 同 dtype、down 独立 dtype (UD 混合量化常态, 例如
    // gate/up=IQ1_S + down=IQ2_XXS), 三个张量都在层设备且 dtype 属于已验证 IQ
    // 集合时, gate/up 融化内核与 down 融化内核分别按各自 dtype 走。
    const bool gu_fusable =
        gate3d && up3d && gate3d->device() == DeviceType::CUDA &&
        up3d->device() == DeviceType::CUDA && gate3d->dtype() == up3d->dtype() &&
        (moe_dt_supported(gate3d->dtype()) || moe_slots_dt_supported(gate3d->dtype()));
    const bool down_fusable =
        down3d && down3d->device() == DeviceType::CUDA &&
        (moe_dt_supported(down3d->dtype()) || moe_slots_dt_supported(down3d->dtype()));
    // K-quant 的 slot 分组内核只在小 M (decode) 下优于逐专家批量 GEMV;
    // prefill 的 M 较大时保留逐专家 matmul_transB。
    const bool kq_slot_ok = seq_len <= 8;
    // gate/up 行并行内核按 lane 切 K 块, 专家权重已溢出到 host 共享内存时
    // (显存放不下) 这种多流访问比通用内核的顺序读更慢, 故默认关闭, 由
    // FORGE_MOE_GATEUP_RP=1 在确认整层驻留显存后开启。
    static const bool gateup_rp = (std::getenv("FORGE_MOE_GATEUP_RP") != nullptr);
    const bool use_rp = kq_slot_ok && gateup_rp;
    const bool fused = on_cuda && gu_fusable && down_fusable &&
                       (moe_dt_supported(gate3d->dtype()) || kq_slot_ok) && !moe_fuse_disabled() &&
                       !expert_slot_bank_enabled();

#ifdef USE_CUDA
    // 混合 offload (-ngl 部分) 时首个层可能是 CPU: host scratch 已建, CUDA scratch
    // 未必 — 走融合路径前补建 (grow 复用)。
    if (on_cuda && (!moe_.idx_d || moe_.idx_d->numel() < n_ids)) {
        moe_.idx_d = std::make_shared<Tensor>(DataType::INT32, std::vector<int64_t>{n_ids},
                                              DeviceType::CUDA);
        moe_.w_d =
            std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{n_ids}, DeviceType::CUDA);
    }
#endif

    if (fused) {
#ifdef USE_CUDA
        PERF_SCOPE("moe/router");
        // 设备端路由: sigmoid + 无分组 top-k + renorm + scale, n_group=0。
        cuda::launch_moe_router_sigmoid(
            static_cast<const float*>(router_logits->data()), bias_dev,
            static_cast<int*>(moe_.idx_d->data()), static_cast<float*>(moe_.w_d->data()), n_expert,
            n_expert_used, 0, 0, cfg.moe_weights_norm ? 1 : 0, cfg.moe_weights_scale, seq_len, 0);

        const int n_ff = static_cast<int>(gate3d->shape()[1]);
        const size_t n_gated = static_cast<size_t>(n_ids) * n_ff;
        if (!moe_.gate_out || static_cast<size_t>(moe_.gate_out->numel()) < n_gated) {
            std::vector<int64_t> shp{n_ids, n_ff};
            moe_.gate_out = std::make_shared<Tensor>(DataType::FP32, shp, DeviceType::CUDA);
            moe_.up_out = std::make_shared<Tensor>(DataType::FP32, shp, DeviceType::CUDA);
            moe_.gated_out = std::make_shared<Tensor>(DataType::FP32, shp, DeviceType::CUDA);
        }
        if (!moe_.expert_out ||
            moe_.expert_out->numel() < static_cast<int64_t>(seq_len) * hidden_dim) {
            moe_.expert_out = std::make_shared<Tensor>(
                DataType::FP32, std::vector<int64_t>{seq_len, hidden_dim}, DeviceType::CUDA);
        }
        moe_.expert_out->zero_();

        // gate/up: 激活量化一次, 每 (token, slot) 两个投影 (gate/up 同 dtype)。
        {
            PERF_SCOPE("moe/gateup");
            if (moe_dt_supported(gate3d->dtype())) {
                cuda::launch_moe_expert_iq_gateup_dt(
                    gate3d->dtype(), static_cast<const float*>(ffn_normed->data()), gate3d->data(),
                    up3d->data(), static_cast<float*>(moe_.gate_out->data()),
                    static_cast<float*>(moe_.up_out->data()),
                    static_cast<const int*>(moe_.idx_d->data()), hidden_dim, n_ff, n_expert,
                    n_expert_used, seq_len, 0);
            } else {
                moe_slots_gateup(gate3d->dtype(), static_cast<const float*>(ffn_normed->data()),
                                 gate3d->data(), up3d->data(),
                                 static_cast<float*>(moe_.gate_out->data()),
                                 static_cast<float*>(moe_.up_out->data()),
                                 static_cast<const int*>(moe_.idx_d->data()), hidden_dim, n_ff,
                                 n_expert, n_expert_used, seq_len, use_rp);
            }
        }
        {
            PERF_SCOPE("moe/silu");
            cuda::launch_silu_multiply(static_cast<const float*>(moe_.gate_out->data()),
                                       static_cast<const float*>(moe_.up_out->data()),
                                       static_cast<float*>(moe_.gated_out->data()),
                                       static_cast<int>(n_gated));
        }
        // down: 逐 token 加权累加, slot 顺序确定性覆盖写 (内部重量化 gated)。
        {
            PERF_SCOPE("moe/down");
            if (moe_dt_supported(down3d->dtype())) {
                cuda::launch_moe_expert_iq_down_dt(
                    down3d->dtype(), static_cast<const float*>(moe_.gated_out->data()),
                    down3d->data(), static_cast<float*>(moe_.expert_out->data()),
                    static_cast<const int*>(moe_.idx_d->data()),
                    static_cast<const float*>(moe_.w_d->data()), n_ff, hidden_dim, n_expert,
                    n_expert_used, seq_len, 0);
            } else {
                const size_t part_n = static_cast<size_t>(n_ids) * hidden_dim;
                if (!moe_.down_part || static_cast<size_t>(moe_.down_part->numel()) < part_n)
                    moe_.down_part = std::make_shared<Tensor>(
                        DataType::FP32, std::vector<int64_t>{n_ids, hidden_dim}, DeviceType::CUDA);
                moe_slots_down(down3d->dtype(), static_cast<const float*>(moe_.gated_out->data()),
                               down3d->data(), static_cast<float*>(moe_.expert_out->data()),
                               static_cast<float*>(moe_.down_part->data()),
                               static_cast<const int*>(moe_.idx_d->data()),
                               static_cast<const float*>(moe_.w_d->data()), n_ff, hidden_dim,
                               n_expert, n_expert_used, seq_len, kq_slot_ok);
            }
        }

        // Residual: llama.cpp does `cur = add(moe, shared); cur = add(cur, ffn_inp)`.
        auto ffn_out = shared_out ? ops::add(shared_out, moe_.expert_out) : moe_.expert_out;
        return ops::add(x, ffn_out);
#endif
    }

    // ---- Host 路由 (CPU 路径与 CUDA 逐专家回退路径) ----
    TensorPtr rl_host = on_cuda ? ensure_cpu(router_logits) : router_logits;
    const float* rl = static_cast<const float*>(rl_host->data());
    int* h_idx = static_cast<int*>(moe_.idx_h->data());
    float* h_w = static_cast<float*>(moe_.w_h->data());

    for (int s = 0; s < seq_len; ++s) {
        const float* lrow = rl + s * n_expert;
        std::vector<float> probs(n_expert), sel(n_expert);
        for (int e = 0; e < n_expert; ++e) {
            probs[e] = 1.0f / (1.0f + std::exp(-lrow[e]));
            sel[e] = bias_host ? probs[e] + bias_host[e] : probs[e];
        }

        std::vector<int> idx(n_expert);
        for (int e = 0; e < n_expert; ++e)
            idx[e] = e;
        // 降序 stable top-k (平局取小 index, 顺序扫描严格 > 即保持)。
        std::partial_sort(idx.begin(), idx.begin() + n_expert_used, idx.end(), [&](int a, int b) {
            if (sel[a] != sel[b])
                return sel[a] > sel[b];
            return a < b;
        });
        float topk_sum = 0.0f;
        for (int k = 0; k < n_expert_used; ++k)
            topk_sum += probs[idx[k]];

        for (int k = 0; k < n_expert_used; ++k) {
            const int e = idx[k];
            // norm_w: 除以 top-k 无偏概率和, clamp 到最小 F16 (llama.cpp:
            // 6.103515625e-5), 再乘 scale。
            float w;
            if (cfg.moe_weights_norm) {
                const float denom = std::max(topk_sum, 6.103515625e-5f);
                w = probs[e] / denom;
            } else {
                w = probs[e];
            }
            if (cfg.moe_weights_scale != 0.0f && cfg.moe_weights_scale != 1.0f)
                w *= cfg.moe_weights_scale;
            h_idx[s * n_expert_used + k] = e;
            h_w[s * n_expert_used + k] = w;
        }
    }

    // 逐专家回退: route 结果读 h_idx/h_w。
    auto expert_out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{seq_len, hidden_dim},
                                 on_cuda ? DeviceType::CUDA : DeviceType::CPU);
    float* eo = static_cast<float*>(expert_out->data());
    if (on_cuda) {
#ifdef USE_CUDA
        cudaMemset(eo, 0, static_cast<size_t>(seq_len) * hidden_dim * sizeof(float));
#endif
    } else {
        std::fill_n(eo, static_cast<size_t>(seq_len) * hidden_dim, 0.0f);
    }

    std::shared_ptr<PrepackedExperts> prepacked;
    if (!on_cuda && !std::getenv("FORGE_NO_PREPACK_EXPERTS"))
        prepacked = get_prepacked_experts(lw, lctx.layer_idx);

    if (!on_cuda) {
        // CPU 逐专家回退: 每个 token 只开一个并行区。任务粒度是"一段连续专家"
        // (任务数=物理线程数), 内部用 SerialRegion 关闭线程池分发, 让三个 GEMV
        // 留在本线程执行。之前每专家一个小 GEMV、各自唤醒/汇合线程池, 实测
        // 48 次/层, 有效带宽只有 4-8 GB/s。
        std::vector<float> weighted(static_cast<size_t>(n_expert_used) * hidden_dim);
        const int n_workers = std::max(1, std::min(n_expert_used, cpu::get_num_threads()));
        for (int s = 0; s < seq_len; ++s) {
            float* orow = eo + static_cast<int64_t>(s) * hidden_dim;
            // 同一 token 的所有专家共用同一行输入: 只分配/拷贝一次。
            TensorPtr th = std::make_shared<Tensor>(
                DataType::FP32, std::vector<int64_t>{1, hidden_dim}, DeviceType::CPU);
            std::memcpy(th->data(),
                        static_cast<const char*>(ffn_normed->data()) +
                            static_cast<int64_t>(s) * hidden_dim * sizeof(float),
                        hidden_dim * sizeof(float));

            cpu::parallel_for_dynamic(n_workers, 1, [&](int w) {
                cpu::SerialRegion serial;
                const int k0 =
                    static_cast<int>(static_cast<int64_t>(n_expert_used) * w / n_workers);
                const int k1 =
                    static_cast<int>(static_cast<int64_t>(n_expert_used) * (w + 1) / n_workers);
                for (int k = k0; k < k1; ++k) {
                    const int e = h_idx[s * n_expert_used + k];
                    const float wgt = h_w[s * n_expert_used + k];
                    float* dst = weighted.data() + static_cast<size_t>(k) * hidden_dim;

                    TensorPtr gw, uw, dw;
                    auto ensure_views = [&]() {
                        // Expert weights are already [n_expert, rows, cols] contiguous;
                        // do NOT flatten_rows() here — extract_expert() needs the
                        // per-expert shape.
                        if (!gw)
                            gw = ops::expert_quant_view(gate3d, e, n_expert);
                        if (!uw)
                            uw = ops::expert_quant_view(up3d, e, n_expert);
                        if (!dw)
                            dw = ops::expert_quant_view(down3d, e, n_expert);
                    };

                    TensorPtr gated, er;
                    const bool use_prepacked =
                        prepacked && prepacked->valid && e >= 0 && e < prepacked->n_expert;
                    if (use_prepacked && ensure_prepacked_expert(prepacked, e)) {
                        const uint8_t* gp = prepacked->gate[e].load(std::memory_order_acquire);
                        const uint8_t* up = prepacked->up[e].load(std::memory_order_acquire);
                        const uint8_t* dp = prepacked->down[e].load(std::memory_order_acquire);
                        auto g =
                            ops::matmul_transB_prepacked_q4_k(th, gp, prepacked->K, prepacked->N);
                        auto u =
                            ops::matmul_transB_prepacked_q4_k(th, up, prepacked->K, prepacked->N);
                        if (g && u)
                            gated = ops::silu_multiply(g, u);
                        if (gated) {
                            er = prepacked->down_dtype == DataType::Q4_K
                                     ? ops::matmul_transB_prepacked_q4_k(
                                           gated, dp, prepacked->down_K, prepacked->down_N)
                                     : ops::matmul_transB_prepacked_q6_k(
                                           gated, dp, prepacked->down_K, prepacked->down_N);
                        }
                    }
                    if (!gated || !er) {
                        ensure_views();
                        if (!gw || !uw || !dw) {
                            std::fill_n(dst, hidden_dim, 0.0f);
                            continue;
                        }
                        if (!gated) {
                            TensorPtr g = ops::matmul_transB(th, gw);
                            TensorPtr u = ops::matmul_transB(th, uw);
                            gated = ops::silu_multiply(g, u);
                        }
                        if (!er)
                            er = ops::matmul_transB(gated, dw);
                    }
                    const float* erd = static_cast<const float*>(er->data());
                    for (int d = 0; d < hidden_dim; ++d)
                        dst[d] = wgt * erd[d];
                }
            });
            // 按专家升序累加, 与逐专家路径的累加顺序一致。
            for (int k = 0; k < n_expert_used; ++k) {
                const float* src = weighted.data() + static_cast<size_t>(k) * hidden_dim;
                for (int d = 0; d < hidden_dim; ++d)
                    orow[d] += src[d];
            }
        }
    } else {
        {
            std::vector<int> active(h_idx, h_idx + static_cast<size_t>(seq_len) * n_expert_used);
            sync_experts_resident(lctx.layer_idx, active);
        }
        for (int s = 0; s < seq_len; ++s) {
            float* orow = eo + s * hidden_dim;
            for (int k = 0; k < n_expert_used; ++k) {
                const int e = h_idx[s * n_expert_used + k];
                const float w = h_w[s * n_expert_used + k];

                // Expert weights are already [n_expert, rows, cols] contiguous; do NOT
                // flatten_rows() here — that collapses to [n_expert, rows*cols] and
                // extract_expert() can no longer recover the per-expert sub-shape.
                // Borrowed quantized views feed matmul_transB's fused dot kernels
                // directly (zero dequant per token; llama.cpp mul_mat semantics).
                const DeviceTarget want = on_cuda ? DeviceTarget::cuda() : DeviceTarget::cpu();
                auto gw = expert_weight_for_compute(
                    lctx.layer_idx, e, ExpertSlot::Gate, ops::expert_quant_view(gate3d, e, n_expert),
                    want);
                auto uw = expert_weight_for_compute(
                    lctx.layer_idx, e, ExpertSlot::Up, ops::expert_quant_view(up3d, e, n_expert), want);
                auto dw = expert_weight_for_compute(
                    lctx.layer_idx, e, ExpertSlot::Down, ops::expert_quant_view(down3d, e, n_expert),
                    want);
                if (!gw || !uw || !dw)
                    continue;

                // 每 token 输入行: CUDA 模式下在设备内做 D2D 拷贝, 让专家 GEMM
                // 全部留在 GPU (专家权重也在设备上)。
                TensorPtr th = std::make_shared<Tensor>(
                    DataType::FP32, std::vector<int64_t>{1, hidden_dim}, DeviceType::CUDA);
                {
                    PERF_SCOPE("moe/expert_prep");
                    const char* row_src = static_cast<const char*>(ffn_normed->data()) +
                                          static_cast<int64_t>(s) * hidden_dim * sizeof(float);
#ifdef USE_CUDA
                    cudaMemcpy(th->data(), row_src, hidden_dim * sizeof(float),
                               cudaMemcpyDeviceToDevice);
#endif
                }
                TensorPtr g = ops::matmul_transB(th, gw);
                TensorPtr u = ops::matmul_transB(th, uw);
                TensorPtr gated = ops::silu_multiply(g, u);
                TensorPtr er = ops::matmul_transB(gated, dw);
                PERF_SCOPE("moe/expert_accum");
#ifdef USE_CUDA
                // 设备端加权累加: expert_out[s,:] += w * er
                cuda::moe_accumulate_launch(orow, static_cast<const float*>(er->data()), w,
                                            hidden_dim);
#endif
            }
        }
    }

    // Residual: llama.cpp does `cur = add(moe, shared); cur = add(cur, ffn_inp)`.
    auto ffn_out = shared_out ? ops::add(shared_out, expert_out) : expert_out;
    return ops::add(x, ffn_out);
}

// ============================================================================
// 批量 decode(paged KV)—— flat 批式路径 + CUDA Graph(BatchGraphRunner)
// ============================================================================
// 与 GenericEngine 同骨架, 差异仅:
//   - 条件 RoPE (rope_pattern): 无 rope 层直接透传 q/k;
//   - per-head Q/K RMSNorm ([rows*heads, head_dim] 行主, 行独立);
//   - attention 带 per-head sinks(批式 fp32 paged 内核已支持);
//   - fused sigmoid MoE (launch_moe_router_sigmoid + IQ gateup/down _dt)
//     全设备行独立; fused 条件不成立时回退 host 路由路径(不可捕获 → 图门控)。
// 注意: per-seq paged 路径不施加 SWA 窗口, 批式路径保持一致(全因果段)。

bool FlintEngine::batch_decode_supported(const ModelConfig& cfg) const {
    if (cfg.norm_type != NormType::RMSNorm)
        return false;
    // MiniCPM5-style variants without per-head sinks use the per-sequence path.
    if (!cfg.has_attn_sinks)
        return false;
    return true;
}

// [num_layers, num_heads] FP32 CUDA sinks 表, 一次性构建(图外), 指针跨重放稳定。
void FlintEngine::ensure_batch_sinks_dev() {
#ifdef USE_CUDA
    if (batch_sinks_dev_)
        return;
    const auto& cfg = model_.config();
    const int num_heads = cfg.num_heads;
    auto host = std::make_shared<Tensor>(
        DataType::FP32, std::vector<int64_t>{cfg.num_layers, num_heads}, DeviceType::CPU);
    float* dst = static_cast<float*>(host->data());
    for (int l = 0; l < cfg.num_layers; ++l) {
        const auto& lw = weights_.layers[static_cast<size_t>(l)];
        if (!lw.attn_sinks())
            throw std::runtime_error("flint batch: layer " + std::to_string(l) +
                                     " missing attn_sinks");
        auto s = ensure_cpu(lw.attn_sinks());
        std::memcpy(dst + static_cast<size_t>(l) * num_heads, s->data(), sizeof(float) * num_heads);
    }
    batch_sinks_dev_ = std::make_shared<Tensor>(
        DataType::FP32, std::vector<int64_t>{cfg.num_layers, num_heads}, DeviceType::CUDA);
    cudaMemcpy(batch_sinks_dev_->data(), host->data(),
               sizeof(float) * static_cast<size_t>(cfg.num_layers) * num_heads,
               cudaMemcpyHostToDevice);
#endif
}

// ============================================================================
// 批式 decode 差异点 —— 门控/入口/flat/图钩子骨架全部由 TransformerEngine
// 公共路径 + CommonBatchGraphHooks 负责, 这里只保留 flint 的差异点。
// ============================================================================

// decode 入口预备: sinks dtype 白名单 + sinks 表构建(图外一次性, 指针跨重放
// 稳定)。缺 sinks 的 throw 保持原 loud 语义。
bool FlintEngine::batch_decode_entry_ready() {
    const auto& st = kv_memory_->storage();
    // sinks 语义只在 fp32/q8_0 行内核实现(paged_decode_batch 白名单同源);
    // 其他 dtype paged 存储退回逐序列路径(sinks 物化 FP32 softmax)。
    if (st.kv_type_k() != KVCacheDType::FP32 && st.kv_type_k() != KVCacheDType::Q8_0)
        return false;
    ensure_batch_sinks_dev();
    return true;
}

// 捕获安全 gate: fused MoE 条件须逐层成立(host 路由回退路径不可捕获);
// sinks 齐备; qk-norm 权重惰性 H2D 在捕获区内是非法 pageable 拷贝。
bool FlintEngine::batch_graph_extra_gates(const InferenceBatch& batch) const {
    (void)batch;
    const auto& cfg = model_.config();
    if (std::getenv("FORGE_MOE_NO_FUSE"))
        return false;
    if (cfg.head_dim > 256)
        return false;  // fp32 rows 内核 head_dim 档位上限(64..256)
    for (int i = 0; i < cfg.num_layers; ++i) {
        const auto& lw = weights_.layers[static_cast<size_t>(i)];
        auto g3 = lw.ffn_gate_exps();
        auto d3 = lw.ffn_down_exps();
        if (i >= cfg.leading_dense_block_count && g3) {
            auto u3 = lw.ffn_up_exps();
            if (!u3 || g3->device() != DeviceType::CUDA || g3->dtype() != u3->dtype() ||
                !moe_dt_supported(g3->dtype()) || !d3 || d3->device() != DeviceType::CUDA ||
                !moe_dt_supported(d3->dtype()))
                return false;
        } else if (d3 && d3->device() == DeviceType::CUDA) {
            if (d3->dtype() != DataType::IQ2_S && d3->dtype() != DataType::IQ1_M)
                return false;
        }
        if (!lw.attn_sinks())
            return false;
        if (lw.attn_q_norm() && lw.attn_q_norm()->device() != DeviceType::CUDA)
            return false;
        if (lw.attn_k_norm() && lw.attn_k_norm()->device() != DeviceType::CUDA)
            return false;
    }
    return true;
}

#ifdef USE_CUDA
// 批式图钩子骨架(usable/stage/commit/region)已上收到
// CommonBatchGraphHooks(inference/graph/batch_graph_hooks.cpp); 本引擎的
// 差异点(batch_decode_supported / batch_decode_entry_ready /
// batch_graph_extra_gates)在上方 —— sinks 表由 decode 入口预备, stage 不再
// 重复构建。
#endif  // USE_CUDA

}  // namespace forge
