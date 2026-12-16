#include "forge/inference/layers/qwen4exp_moe.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "forge/cuda_kernels.h"
#include "forge/engines/transformer_engine.h"
#include "forge/inference/layers/moe_cpu_fused_dispatch.h"
#include "forge/inference/tensor_device_utils.h"
#include "forge/operator_matmul.h"
#include "forge/operators.h"
#include "forge/perf_profiler.h"
#include "forge/quant_traits.h"

namespace forge {
namespace {

struct MoeStats {
    std::atomic<uint64_t> calls{0};
    std::atomic<uint64_t> cpu_tokens{0};
    std::atomic<uint64_t> gpu_tokens{0};
    std::atomic<uint64_t> gate_batch_try{0};
    std::atomic<uint64_t> gate_batch_hit{0};
    std::atomic<uint64_t> gate_fallback_experts{0};
    std::atomic<uint64_t> gate_fused_experts{0};
    std::atomic<uint64_t> gate_matmul_experts{0};
    std::atomic<uint64_t> down_batch_try{0};
    std::atomic<uint64_t> down_batch_hit{0};
    std::atomic<uint64_t> down_add_experts{0};
    std::atomic<uint64_t> down_matmul_experts{0};
    std::atomic<uint64_t> gpu_experts{0};
    std::atomic<uint64_t> slot_views{0};
    std::atomic<uint64_t> gpu_d2h{0};
    std::atomic<uint64_t> shared_calls{0};
    std::atomic<uint64_t> shared_d2h{0};
    std::atomic<uint64_t> dtype[32];

    MoeStats() {
        for (auto& c : dtype)
            c.store(0);
    }
};

MoeStats g_moe_stats;

struct MoeStatsReport {
    ~MoeStatsReport() {
        if (!std::getenv("FORGE_QWEN4_MOE_STATS"))
            return;
        std::string dtypes;
        for (int i = 0; i < 32; ++i) {
            const uint64_t n = g_moe_stats.dtype[i].load();
            if (!n)
                continue;
            dtypes += dtype_name(static_cast<DataType>(i)) + "=" + std::to_string(n) + " ";
        }
        std::fprintf(stderr,
                     "[Qwen4ExpMoE] calls=%llu tokens(cpu=%llu gpu=%llu) dtype{%s}"
                     " gate_batch=%llu/%llu gate_fallback=%llu fused=%llu matmul=%llu"
                     " down_batch=%llu/%llu down_add=%llu down_matmul=%llu"
                     " gpu_experts=%llu slot_views=%llu gpu_d2h=%llu shared=%llu shared_d2h=%llu\n",
                     (unsigned long long)g_moe_stats.calls.load(),
                     (unsigned long long)g_moe_stats.cpu_tokens.load(),
                     (unsigned long long)g_moe_stats.gpu_tokens.load(), dtypes.c_str(),
                     (unsigned long long)g_moe_stats.gate_batch_hit.load(),
                     (unsigned long long)g_moe_stats.gate_batch_try.load(),
                     (unsigned long long)g_moe_stats.gate_fallback_experts.load(),
                     (unsigned long long)g_moe_stats.gate_fused_experts.load(),
                     (unsigned long long)g_moe_stats.gate_matmul_experts.load(),
                     (unsigned long long)g_moe_stats.down_batch_hit.load(),
                     (unsigned long long)g_moe_stats.down_batch_try.load(),
                     (unsigned long long)g_moe_stats.down_add_experts.load(),
                     (unsigned long long)g_moe_stats.down_matmul_experts.load(),
                     (unsigned long long)g_moe_stats.gpu_experts.load(),
                     (unsigned long long)g_moe_stats.slot_views.load(),
                     (unsigned long long)g_moe_stats.gpu_d2h.load(),
                     (unsigned long long)g_moe_stats.shared_calls.load(),
                     (unsigned long long)g_moe_stats.shared_d2h.load());
    }
};

MoeStatsReport g_moe_stats_report;

void add_shared_expert_cpu(const TensorPtr& x, const LayerWeights& lw, int H, int seq, float* acc) {
    if (!lw.ffn_gate_shexp() || !lw.ffn_up_shexp() || !lw.ffn_down_shexp())
        return;
    ++g_moe_stats.shared_calls;
    g_moe_stats.shared_d2h += 3;  // shared, x and gate vectors
    PERF_SCOPE("qwen4exp/moe_shared");

    auto sg = ops::matmul_transB(x, lw.ffn_gate_shexp());
    auto su = ops::matmul_transB(x, lw.ffn_up_shexp());
    if (!sg || !su)
        return;
    auto sgu = ops::silu_multiply(sg, su);
    auto shared = ops::matmul_transB(sgu, lw.ffn_down_shexp());
    if (!shared)
        return;

    auto sh_cpu = ensure_cpu(shared);
    const float* shp = static_cast<const float*>(sh_cpu->data());
    auto gate_w = lw.get("ffn_gate_inp_shexp");
    auto x_cpu = ensure_cpu(x);
    const float* xp = static_cast<const float*>(x_cpu->data());
    const float* gp = gate_w && gate_w->numel() == H
                          ? static_cast<const float*>(ensure_cpu(gate_w)->data())
                          : nullptr;
    for (int s = 0; s < seq; ++s) {
        float scale = 1.0f;
        if (gp) {
            double dot = 0.0;
            for (int i = 0; i < H; ++i)
                dot += static_cast<double>(xp[static_cast<size_t>(s) * H + i]) * gp[i];
            scale = 1.0f / (1.0f + std::exp(-static_cast<float>(dot)));
        }
        float* out_row = acc + static_cast<size_t>(s) * H;
        const float* sh_row = shp + static_cast<size_t>(s) * H;
        for (int i = 0; i < H; ++i)
            out_row[i] += scale * sh_row[i];
    }
}

#ifdef USE_CUDA
TensorPtr apply_gpu_native(const TensorPtr& x, const TensorPtr& logits, const TensorPtr& gate_exps,
                           const TensorPtr& up_exps, const TensorPtr& down_exps,
                           const ModelConfig& cfg, int n_expert, int k,
                           const LayerExecutionContext& lctx, TransformerEngine* engine) {
    const int H = cfg.hidden_dim;
    const int seq = static_cast<int>(x->shape()[0]);
    const int n_slots = seq * k;

    // The CUDA router uses slightly different softmax/top-k normalization than
    // the CPU reference, which changes greedy output. Keep routing exact on CPU
    // and upload only the tiny top-k result; all expert GEMVs stay on GPU.
    ++g_moe_stats.gpu_d2h;
    auto logits_cpu = ensure_cpu(logits);
    const float* lp = static_cast<const float*>(logits_cpu->data());
    std::vector<int> host_indices(n_slots);
    std::vector<float> host_weights(n_slots);
    std::vector<int> order(n_expert);
    std::vector<float> probs(n_expert);

    for (int s = 0; s < seq; ++s) {
        const float* row = lp + static_cast<size_t>(s) * n_expert;
        float max_logit = -std::numeric_limits<float>::infinity();
        for (int e = 0; e < n_expert; ++e)
            max_logit = std::max(max_logit, row[e]);
        float sum_exp = 0.0f;
        for (int e = 0; e < n_expert; ++e) {
            probs[e] = std::exp(row[e] - max_logit);
            sum_exp += probs[e];
        }
        const float inv = sum_exp > 0.0f ? 1.0f / sum_exp : 0.0f;
        for (int e = 0; e < n_expert; ++e)
            probs[e] *= inv;

        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + k, order.end(),
                          [&](int a, int b) { return probs[a] > probs[b]; });
        float topk_sum = 0.0f;
        for (int j = 0; j < k; ++j)
            topk_sum += probs[order[j]];
        const float norm = topk_sum > 0.0f ? 1.0f / topk_sum : 0.0f;
        for (int j = 0; j < k; ++j) {
            const int slot = s * k + j;
            host_indices[slot] = order[j];
            host_weights[slot] = probs[order[j]] * norm;
        }
    }

    auto indices_host =
        std::make_shared<Tensor>(DataType::INT32, std::vector<int64_t>{n_slots}, DeviceType::CPU);
    std::memcpy(indices_host->data(), host_indices.data(), host_indices.size() * sizeof(int));
    auto indices = restore_device(indices_host, DeviceType::CUDA);
    auto weights_host =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{n_slots}, DeviceType::CPU);
    std::memcpy(weights_host->data(), host_weights.data(), host_weights.size() * sizeof(float));
    auto weights = restore_device(weights_host, DeviceType::CUDA);

    const float* d_weights = static_cast<const float*>(weights->data());

    if (engine) {
        PERF_SCOPE("qwen4exp/moe_sync");
        engine->sync_experts_resident(lctx.layer_idx, host_indices);
    }

    auto acc =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{seq, H}, DeviceType::CUDA);
    cudaMemsetAsync(acc->data(), 0, static_cast<size_t>(seq) * H * sizeof(float), 0);
    float* acc_data = static_cast<float*>(acc->data());

    for (int s = 0; s < seq; ++s) {
        auto token = std::make_shared<Tensor>(Tensor::from_buffer(
            static_cast<uint8_t*>(x->data()) + static_cast<size_t>(s) * H * sizeof(float),
            DataType::FP32, std::vector<int64_t>{1, H}, DeviceType::CUDA, /*own=*/false));

        for (int j = 0; j < k; ++j) {
            const int slot = s * k + j;
            const int e = host_indices[slot];
            auto pick = [&](const TensorPtr& fallback, ExpertSlot kind) {
                TensorPtr w = fallback;
                if (engine) {
                    w = engine->expert_weight_for_compute(lctx.layer_idx, e, kind, fallback,
                                                          engine->layer_target(lctx.layer_idx));
                    if (w != fallback)
                        ++g_moe_stats.slot_views;
                }
                return w;
            };
            auto gate_w = pick(moe_cpu_dispatch::expert_view_2d(gate_exps, e), ExpertSlot::Gate);
            auto up_w = pick(moe_cpu_dispatch::expert_view_2d(up_exps, e), ExpertSlot::Up);
            auto down_w = pick(moe_cpu_dispatch::expert_view_2d(down_exps, e), ExpertSlot::Down);

            const DataType edt = gate_w ? gate_w->dtype() : gate_exps->dtype();
            if (static_cast<size_t>(edt) < 32)
                ++g_moe_stats.dtype[static_cast<size_t>(edt)];
            ++g_moe_stats.gpu_experts;
            ++g_moe_stats.gate_matmul_experts;
            ++g_moe_stats.down_matmul_experts;

            auto g = ops::matmul_transB(token, gate_w);
            auto u = ops::matmul_transB(token, up_w);
            if (!g || !u)
                continue;
            auto gu = ops::silu_multiply(g, u);
            auto y = ops::matmul_transB(gu, down_w);
            if (!y)
                continue;
            cuda::launch_add_scaled_rows_scalar(acc_data + static_cast<size_t>(s) * H,
                                                static_cast<const float*>(y->data()),
                                                d_weights + slot, 1, H);
        }
    }
    return acc;
}

void add_shared_expert_gpu(const TensorPtr& x, const LayerWeights& lw, int H, int seq, float* acc) {
    if (!lw.ffn_gate_shexp() || !lw.ffn_up_shexp() || !lw.ffn_down_shexp())
        return;
    ++g_moe_stats.shared_calls;
    PERF_SCOPE("qwen4exp/moe_shared");

    auto sg = ops::matmul_transB(x, lw.ffn_gate_shexp());
    auto su = ops::matmul_transB(x, lw.ffn_up_shexp());
    if (!sg || !su)
        return;
    auto sgu = ops::silu_multiply(sg, su);
    auto shared = ops::matmul_transB(sgu, lw.ffn_down_shexp());
    if (!shared)
        return;

    auto gate_w = lw.get("ffn_gate_inp_shexp");
    if (gate_w && gate_w->numel() == H) {
        auto gate_dev = restore_device(gate_w, DeviceType::CUDA);
        cuda::launch_moe_shared_gate_add(static_cast<const float*>(x->data()),
                                         static_cast<const float*>(gate_dev->data()),
                                         static_cast<const float*>(shared->data()), acc, H, seq);
    } else {
        cuda::launch_add_inplace(acc, static_cast<const float*>(shared->data()),
                                 static_cast<int>(static_cast<size_t>(seq) * H));
    }
}
#endif  // USE_CUDA

}  // namespace

TensorPtr Qwen4ExpMoe::apply(const TensorPtr& x, const ModelConfig& cfg, const LayerWeights& lw,
                             const LayerExecutionContext& lctx, TransformerEngine* engine) {
    PERF_SCOPE("qwen4exp/moe_total");
    auto gate_inp = lw.ffn_gate_inp();
    auto gate_exps = lw.ffn_gate_exps();
    auto up_exps = lw.ffn_up_exps();
    auto down_exps = lw.ffn_down_exps();
    if (!gate_inp || !gate_exps || !up_exps || !down_exps)
        return nullptr;

    const int H = cfg.hidden_dim;
    const int seq = static_cast<int>(x->shape()[0]);
    const int n_expert = cfg.n_expert > 0 ? cfg.n_expert : static_cast<int>(gate_inp->shape()[0]);
    const int k = cfg.n_expert_used > 0 ? cfg.n_expert_used : 1;
    const DeviceType dev = x->device();

    // --cpu-moe can pin a GPU layer's experts to host memory. In that case run
    // the whole MoE (router, experts and shared expert) on CPU and move only the
    // final [seq,H] result back to the layer device.
    TensorPtr x_compute = x;
    DeviceType compute_dev = dev;
    const bool slot_bank_active = engine && engine->expert_slot_bank_enabled();
    if (!slot_bank_active &&
        (gate_exps->device() == DeviceType::CPU || up_exps->device() == DeviceType::CPU ||
         down_exps->device() == DeviceType::CPU)) {
        x_compute = ensure_cpu(x);
        compute_dev = DeviceType::CPU;
    }

    ++g_moe_stats.calls;
    if (dev == DeviceType::CPU)
        g_moe_stats.cpu_tokens += seq;
    else
        g_moe_stats.gpu_tokens += seq;

    auto logits = ops::matmul_transB(x_compute, gate_inp);  // [seq, n_expert]
    if (!logits)
        return nullptr;

#ifdef USE_CUDA
    if (compute_dev == DeviceType::CUDA && logits->device() == DeviceType::CUDA) {
        auto routed_gpu = apply_gpu_native(x_compute, logits, gate_exps, up_exps, down_exps, cfg,
                                           n_expert, k, lctx, engine);
        if (routed_gpu) {
            add_shared_expert_gpu(x_compute, lw, H, seq, static_cast<float*>(routed_gpu->data()));
            ++g_moe_stats.gpu_d2h;
            auto acc_cpu = ensure_cpu(routed_gpu);
            auto out = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{seq, H},
                                                DeviceType::CPU);
            std::memcpy(out->data(), acc_cpu->data(), static_cast<size_t>(seq) * H * sizeof(float));
            return restore_device(out, dev);
        }
    }
#endif

    auto logits_cpu = ensure_cpu(logits);
    const float* lp = static_cast<const float*>(logits_cpu->data());

    std::vector<float> acc(static_cast<size_t>(seq) * H, 0.0f);
    std::vector<int> indices(n_expert);
    std::vector<float> probs(n_expert);

    for (int s = 0; s < seq; ++s) {
        const float* row = lp + static_cast<size_t>(s) * n_expert;
        float max_logit = -std::numeric_limits<float>::infinity();
        for (int e = 0; e < n_expert; ++e)
            max_logit = std::max(max_logit, row[e]);
        float sum_exp = 0.0f;
        for (int e = 0; e < n_expert; ++e) {
            probs[e] = std::exp(row[e] - max_logit);
            sum_exp += probs[e];
        }
        const float inv = sum_exp > 0.0f ? 1.0f / sum_exp : 0.0f;
        for (int e = 0; e < n_expert; ++e)
            probs[e] *= inv;

        std::iota(indices.begin(), indices.end(), 0);
        std::partial_sort(indices.begin(), indices.begin() + k, indices.end(),
                          [&](int a, int b) { return probs[a] > probs[b]; });
        float topk_sum = 0.0f;
        for (int j = 0; j < k; ++j)
            topk_sum += probs[indices[j]];
        const float norm = topk_sum > 0.0f ? 1.0f / topk_sum : 0.0f;

        std::vector<int> active(indices.begin(), indices.begin() + k);
        {
            PERF_SCOPE("qwen4exp/moe_sync");
            if (engine)
                engine->sync_experts_resident(lctx.layer_idx, active);
        }

        // Gather this token's routed expert views once. gate/up outputs are
        // staged in gu_all[j*ff ...] so batch and fallback paths share the
        // same down-projection code.
        std::vector<TensorPtr> gate_ws(k), up_ws(k), down_ws(k);
        int ff = 0;
        for (int j = 0; j < k; ++j) {
            const int e = indices[j];
            auto pick_cpu = [&](const TensorPtr& fallback, ExpertSlot kind) {
                return engine ? engine->expert_weight_for_compute(lctx.layer_idx, e, kind, fallback,
                                                                  DeviceTarget::cpu())
                              : fallback;
            };
            gate_ws[j] = pick_cpu(moe_cpu_dispatch::expert_view_2d(gate_exps, e), ExpertSlot::Gate);
            up_ws[j] = pick_cpu(moe_cpu_dispatch::expert_view_2d(up_exps, e), ExpertSlot::Up);
            down_ws[j] = pick_cpu(moe_cpu_dispatch::expert_view_2d(down_exps, e), ExpertSlot::Down);
            const DataType edt = gate_ws[j] ? gate_ws[j]->dtype() : gate_exps->dtype();
            if (static_cast<size_t>(edt) < 32)
                ++g_moe_stats.dtype[static_cast<size_t>(edt)];
            if (ff == 0 && gate_ws[j] && gate_ws[j]->ndim() == 2)
                ff = static_cast<int>(gate_ws[j]->shape()[0]);
        }
        std::vector<float> gu_all(static_cast<size_t>(k) * static_cast<size_t>(ff), 0.0f);
        std::vector<char> ready(static_cast<size_t>(k), 0);

        if (compute_dev == DeviceType::CPU && ff > 0) {
            PERF_SCOPE("qwen4exp/moe_batch");
            struct Group {
                DataType dt;
                std::vector<int> slots;
            };
            std::vector<Group> groups;
            for (int j = 0; j < k; ++j) {
                auto gw = gate_ws[j], uw = up_ws[j];
                if (!gw || !uw || gw->dtype() != uw->dtype() || gw->device() != DeviceType::CPU ||
                    gw->ndim() != 2 || uw->ndim() != 2 || gw->shape()[0] != ff ||
                    uw->shape()[0] != ff)
                    continue;
                auto it = std::find_if(groups.begin(), groups.end(),
                                       [&](const Group& g) { return g.dt == gw->dtype(); });
                if (it == groups.end()) {
                    groups.push_back({gw->dtype(), {}});
                    it = groups.end() - 1;
                }
                it->slots.push_back(j);
            }
            for (const auto& g : groups) {
                const int E = static_cast<int>(g.slots.size());
                std::vector<const uint8_t*> gptrs(E), uptrs(E);
                for (int i = 0; i < E; ++i) {
                    gptrs[i] = static_cast<const uint8_t*>(gate_ws[g.slots[i]]->data());
                    uptrs[i] = static_cast<const uint8_t*>(up_ws[g.slots[i]]->data());
                }
                std::vector<float> batch_out(static_cast<size_t>(E) * static_cast<size_t>(ff));
                const float* token_data = static_cast<const float*>(x_compute->data()) + s * H;
                ++g_moe_stats.gate_batch_try;
                if (moe_cpu_dispatch::batch_fused_gate_up(g.dt, token_data, H, gptrs.data(),
                                                          uptrs.data(), batch_out.data(), E, ff)) {
                    ++g_moe_stats.gate_batch_hit;
                    for (int i = 0; i < E; ++i) {
                        std::memcpy(gu_all.data() + static_cast<size_t>(g.slots[i]) * ff,
                                    batch_out.data() + static_cast<size_t>(i) * ff,
                                    static_cast<size_t>(ff) * sizeof(float));
                        ready[g.slots[i]] = 1;
                    }
                }
            }
        }

        // [1, H] zero-copy view of this token's row for the fallback path.
        auto token = std::make_shared<Tensor>(Tensor::from_buffer(
            static_cast<uint8_t*>(x_compute->data()) + static_cast<size_t>(s) * H * sizeof(float),
            DataType::FP32, std::vector<int64_t>{1, H}, compute_dev, /*own=*/false));

        float* out_row = acc.data() + static_cast<size_t>(s) * H;
        std::vector<char> down_done(static_cast<size_t>(k), 0);
        if (compute_dev == DeviceType::CPU && ff > 0) {
            PERF_SCOPE("qwen4exp/moe_down_batch");
            struct DGroup {
                DataType dt;
                std::vector<int> slots;
            };
            std::vector<DGroup> groups;
            bool all_ready = true;
            for (int j = 0; j < k; ++j) {
                auto dw = down_ws[j];
                if (!ready[j] || !dw || dw->device() != DeviceType::CPU || dw->ndim() != 2 ||
                    dw->shape()[0] != H)
                    continue;
                auto it = std::find_if(groups.begin(), groups.end(),
                                       [&](const DGroup& g) { return g.dt == dw->dtype(); });
                if (it == groups.end()) {
                    groups.push_back({dw->dtype(), {}});
                    it = groups.end() - 1;
                }
                it->slots.push_back(j);
            }

            std::vector<float> partial(static_cast<size_t>(k) * static_cast<size_t>(H), 0.0f);
            std::vector<char> staged(static_cast<size_t>(k), 0);
            for (const auto& g : groups) {
                const int E = static_cast<int>(g.slots.size());
                std::vector<const float*> xs(E);
                std::vector<const uint8_t*> ws(E);
                std::vector<float> scales(E);
                for (int i = 0; i < E; ++i) {
                    const int j = g.slots[i];
                    xs[i] = gu_all.data() + static_cast<size_t>(j) * ff;
                    ws[i] = static_cast<const uint8_t*>(down_ws[j]->data());
                    scales[i] = probs[indices[j]] * norm;
                }
                std::vector<float> group_partial(static_cast<size_t>(E) * static_cast<size_t>(H));
                ++g_moe_stats.down_batch_try;
                if (moe_cpu_dispatch::batch_add_scaled_expert_down(
                        g.dt, xs.data(), ws.data(), scales.data(), group_partial.data(), E, ff,
                        H)) {
                    ++g_moe_stats.down_batch_hit;
                    for (int i = 0; i < E; ++i) {
                        std::memcpy(partial.data() + static_cast<size_t>(g.slots[i]) * H,
                                    group_partial.data() + static_cast<size_t>(i) * H,
                                    static_cast<size_t>(H) * sizeof(float));
                        staged[g.slots[i]] = 1;
                    }
                }
            }
            for (int j = 0; j < k; ++j)
                all_ready = all_ready && staged[j];
            if (all_ready) {
                for (int i = 0; i < H; ++i)
                    for (int j = 0; j < k; ++j)
                        out_row[i] += partial[static_cast<size_t>(j) * H + i];
                std::fill(down_done.begin(), down_done.end(), 1);
            }
        }

        for (int j = 0; j < k; ++j) {
            PERF_SCOPE("qwen4exp/moe_expert");
            const int e = indices[j];
            const float w = probs[e] * norm;
            if (compute_dev != DeviceType::CPU) {
                // Keep the device path entirely on-device; batching is CPU-only.
                ++g_moe_stats.gpu_experts;
                TensorPtr gu = moe_cpu_dispatch::fused_expert_gate_up(token, gate_ws[j], up_ws[j]);
                if (gu) {
                    ++g_moe_stats.gate_fused_experts;
                } else {
                    ++g_moe_stats.gate_matmul_experts;
                    auto g = ops::matmul_transB(token, gate_ws[j]);
                    auto u = ops::matmul_transB(token, up_ws[j]);
                    if (!g || !u)
                        continue;
                    gu = ops::silu_multiply(g, u);
                }
                auto y = ops::matmul_transB(gu, down_ws[j]);
                if (!y)
                    continue;
                ++g_moe_stats.gpu_d2h;
                auto y_cpu = ensure_cpu(y);
                const float* yp = static_cast<const float*>(y_cpu->data());
                for (int i = 0; i < H; ++i)
                    out_row[i] += w * yp[i];
                continue;
            }
            float* gu_row = gu_all.data() + static_cast<size_t>(j) * ff;
            if (!ready[j]) {
                ++g_moe_stats.gate_fallback_experts;
                TensorPtr gu = moe_cpu_dispatch::fused_expert_gate_up(token, gate_ws[j], up_ws[j]);
                if (gu) {
                    ++g_moe_stats.gate_fused_experts;
                } else {
                    ++g_moe_stats.gate_matmul_experts;
                    auto g = ops::matmul_transB(token, gate_ws[j]);
                    auto u = ops::matmul_transB(token, up_ws[j]);
                    if (!g || !u)
                        continue;
                    gu = ops::silu_multiply(g, u);
                }
                std::memcpy(gu_row, gu->data(), static_cast<size_t>(ff) * sizeof(float));
            }
            if (down_done[j])
                continue;
            auto down_w = down_ws[j];
            if (compute_dev == DeviceType::CPU && down_w && down_w->device() == DeviceType::CPU &&
                moe_cpu_dispatch::add_scaled_expert_down(
                    down_w->dtype(), gu_row, static_cast<const uint8_t*>(down_w->data()), out_row,
                    ff, static_cast<int>(down_w->shape()[0]), w)) {
                ++g_moe_stats.down_add_experts;
                continue;
            }
            auto gu = std::make_shared<Tensor>(
                Tensor::from_buffer(reinterpret_cast<uint8_t*>(gu_row), DataType::FP32,
                                    std::vector<int64_t>{1, ff}, DeviceType::CPU, /*own=*/false));
            auto y = ops::matmul_transB(gu, down_w);
            if (!y)
                continue;
            ++g_moe_stats.down_matmul_experts;
            auto y_cpu = ensure_cpu(y);
            const float* yp = static_cast<const float*>(y_cpu->data());
            for (int i = 0; i < H; ++i)
                out_row[i] += w * yp[i];
        }
    }

    // Shared expert (SiLU FFN) with its per-token sigmoid input gate.
    add_shared_expert_cpu(x_compute, lw, H, seq, acc.data());

    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{seq, H}, DeviceType::CPU);
    std::memcpy(out->data(), acc.data(), acc.size() * sizeof(float));
    return restore_device(out, dev);
}

}  // namespace forge
