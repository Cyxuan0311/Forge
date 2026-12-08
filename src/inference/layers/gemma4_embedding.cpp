#include "forge/inference/layers/gemma4_embedding.h"

#include <cmath>

#include "forge/cuda_kernels.h"
#include "forge/inference/graph/graph_runtime.h"
#include "forge/inference/tensor_device_utils.h"
#include "forge/operators.h"
#include "forge/perf_profiler.h"

namespace forge {

TensorPtr Gemma4Embedding::embed(const TensorPtr& ids_on_dev, const TensorPtr& token_emb,
                                 const ModelWeights& weights, const ModelConfig& cfg,
                                 DeviceType dev, int seq_len) {
    TensorPtr hidden;
    {
        PERF_SCOPE("forward/embedding");
        hidden = ops::embedding(token_emb, ids_on_dev, weights.token_embedding_fp32);
    }

    // Gemma embedding scaling: hidden *= sqrt(n_embd)
    {
        PERF_SCOPE("forward/emb_scale");
        float scale = std::sqrt(static_cast<float>(cfg.hidden_dim));
        hidden = ensure_cpu(hidden);
        int n = static_cast<int>(hidden->numel());
        float* data = static_cast<float*>(hidden->data());
        for (int i = 0; i < n; ++i) {
            data[i] *= scale;
        }
        hidden = restore_device(hidden, dev);
    }

    // Gemma4 per-layer embedding projection
    if (cfg.n_embd_per_layer > 0 && weights.per_layer_model_proj) {
        PERF_SCOPE("forward/per_layer_proj");
        auto proj = ops::matmul_transB(hidden, weights.per_layer_model_proj);

        proj = ensure_cpu(proj);
        float proj_scale = 1.0f / std::sqrt(static_cast<float>(cfg.hidden_dim));
        float* proj_data = static_cast<float*>(proj->data());
        int proj_n = static_cast<int>(proj->numel());
        for (int i = 0; i < proj_n; ++i) {
            proj_data[i] *= proj_scale;
        }

        if (weights.per_layer_proj_norm) {
            int n_layer = cfg.num_layers;
            int n_per = cfg.n_embd_per_layer;
            auto norm_w = ensure_cpu(weights.per_layer_proj_norm);
            for (int s = 0; s < seq_len; ++s) {
                for (int l = 0; l < n_layer; ++l) {
                    float* chunk = proj_data + s * n_layer * n_per + l * n_per;
                    float ss = 0.0f;
                    for (int d = 0; d < n_per; ++d)
                        ss += chunk[d] * chunk[d];
                    float inv_rms = 1.0f / (std::sqrt(ss / n_per + cfg.rms_norm_eps));
                    const float* nw = static_cast<const float*>(norm_w->data());
                    for (int d = 0; d < n_per; ++d)
                        chunk[d] = chunk[d] * inv_rms * nw[d];
                }
            }
        }

        per_layer_proj_cache_ = proj;
    }

    // per-layer token embeddings
    if (cfg.n_embd_per_layer > 0 && weights.per_layer_tok_embd) {
        PERF_SCOPE("forward/per_layer_embd");
        int n_per = cfg.n_embd_per_layer;
        float embd_scale = std::sqrt(static_cast<float>(n_per));

        // ops::embedding 会按行反量化 (Q6_K), 比整体反量化便宜。
        auto ple = ops::embedding(weights.per_layer_tok_embd, ids_on_dev, nullptr);

        ple = ensure_cpu(ple);
        float* ple_data = static_cast<float*>(ple->data());
        int64_t total = ple->numel();
        for (int64_t j = 0; j < total; ++j) {
            ple_data[j] *= embd_scale;
        }

        if (per_layer_proj_cache_) {
            auto proj_cpu = ensure_cpu(per_layer_proj_cache_);
            float* proj_data = static_cast<float*>(proj_cpu->data());
            float input_scale = 1.0f / std::sqrt(2.0f);
            for (int64_t j = 0; j < total; ++j) {
                ple_data[j] = (ple_data[j] + proj_data[j]) * input_scale;
            }
        }

        per_layer_input_cache_ = ple;
    } else if (cfg.n_embd_per_layer > 0 && per_layer_proj_cache_) {
        // gemma-embedding2 has NO per-layer token embeddings: the per-layer
        // input is the (already RMS-normalized) projection alone
        // (llama.cpp build_inp_per_layer). Share the projection cache.
        per_layer_input_cache_ = per_layer_proj_cache_;
    }

    // Keep a STABLE device mirror of the per-layer input cache ready for the
    // graph path. The mirror pointer is constant across decode steps (only its
    // contents are refreshed by GraphRuntime each step), so the graph builder
    // can bake views of it into node params and stay CUDA-Graph capture-safe.
    // Without this, the first decode step would find ple_dev_ null at graph
    // build time (the node path never calls apply_per_layer to allocate it).
    ensure_ple_dev();

    return hidden;
}

void Gemma4Embedding::ensure_ple_dev() {
#ifdef USE_CUDA
    if (!per_layer_input_cache_ || per_layer_input_cache_->device() != DeviceType::CPU)
        return;
    // Capacity is grow-only: the pointer must stay stable across requests, because
    // the graph builder bakes it into GELU_MUL_PER_LAYER params and a captured
    // graph's H2D nodes reference it. Shrinking (prefill N rows -> decode 1 row)
    // would reallocate and strand every cached graph on a dead buffer.
    const int64_t need = per_layer_input_cache_->numel();
    bool need_upload = false;
    if (!ple_dev_ || ple_dev_->numel() < need) {
        ple_dev_ =
            std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{need}, DeviceType::CUDA);
        need_upload = true;
    }
    // The closure path calls this once per layer; only the first call of a request
    // (new host cache) has to upload.
    if (!cached_host_ || cached_host_.get() != per_layer_input_cache_.get())
        need_upload = true;
    // Copy only this request's rows into the front of the (possibly larger) buffer.
    if (need_upload) {
        cudaMemcpyAsync(ple_dev_->data(), per_layer_input_cache_->data(),
                        per_layer_input_cache_->nbytes(), cudaMemcpyHostToDevice, 0);
        cached_host_ = per_layer_input_cache_;
    }
#endif
}

TensorPtr Gemma4Embedding::apply_per_layer(const TensorPtr& output,
                                           const LayerExecutionContext& lctx) {
    const auto& lw = lctx.weights;
    if (!lw.per_layer_inp_gate() || !lw.per_layer_proj() || !per_layer_input_cache_) {
        return output;
    }

    PERF_SCOPE("layer/per_layer_embd");
    const auto& cfg = lctx.config;
    const int n_per = cfg.n_embd_per_layer;
    const int n_layer = cfg.num_layers;
    const int seq_len = lctx.seq_len();
    const int layer_idx = lctx.layer_idx;
    const DeviceType dev = lctx.device.type;

#ifdef USE_CUDA
    // All-device path: the per-layer embedding cache lives in a STABLE device
    // buffer (ple_dev_, pointer constant across steps) so the graph path can bake
    // per-layer views of it into node params and stay CUDA-Graph capture-safe.
    // GraphRuntime refreshes that buffer each step (pinned-staging H2D); this
    // closure only runs for prefill / non-graph execution and does its own H2D.
    if (dev == DeviceType::CUDA && output->device() == DeviceType::CUDA) {
        ensure_ple_dev();

        auto gate = ops::matmul_transB(output, lw.per_layer_inp_gate());
        auto gated = std::make_shared<Tensor>(DataType::FP32, gate->shape(), DeviceType::CUDA);
        // Row base is 0: per_layer_input_cache_ is request-local and holds exactly
        // `seq_len` rows (row s of THIS forward), not the whole KV history. Using
        // start_pos here read past the end of the 1-row decode cache (garbage
        // per-layer embeddings -> degenerate output). Must match the CPU slice
        // path below, which uses `s` alone.
        cuda::launch_gelu_mul_per_layer(
            static_cast<const float*>(gate->data()), static_cast<const float*>(ple_dev_->data()),
            static_cast<float*>(gated->data()), seq_len, n_per, n_layer, layer_idx, 0, nullptr, 0);

        auto pe_out = ops::matmul_transB(gated, lw.per_layer_proj());
        if (lw.per_layer_post_norm()) {
            pe_out = ops::rms_norm(pe_out, lw.per_layer_post_norm(), cfg.rms_norm_eps);
        }
        return ops::add(output, pe_out);
    }
#endif

    auto gated = ops::matmul_transB(output, lw.per_layer_inp_gate());

    // Exact-erf GELU (llama.cpp ggml_gelu), NOT the tanh approximation.
    // per_layer_input_cache_ is always CPU (embed() leaves it there), so the
    // slice-multiply runs on CPU and hops the small [seq, n_per] gate back.
    gated = ensure_cpu(gated);
    float* gated_data = static_cast<float*>(gated->data());
    for (int i = 0; i < static_cast<int>(gated->numel()); ++i) {
        float x = gated_data[i];
        gated_data[i] = 0.5f * x * (1.0f + std::erf(x * 0.7071067811865475f));
    }
    auto ple_cpu = ensure_cpu(per_layer_input_cache_);
    const float* ple_data = static_cast<const float*>(ple_cpu->data());
    for (int s = 0; s < seq_len; ++s) {
        const float* layer_embd = ple_data + s * n_per * n_layer + layer_idx * n_per;
        float* gated_row = gated_data + s * n_per;
        for (int d = 0; d < n_per; ++d) {
            gated_row[d] *= layer_embd[d];
        }
    }
    gated = restore_device(gated, dev);

    auto pe_out = ops::matmul_transB(gated, lw.per_layer_proj());
    if (lw.per_layer_post_norm()) {
        pe_out = ops::rms_norm(pe_out, lw.per_layer_post_norm(), cfg.rms_norm_eps);
    }

    return ops::add(output, pe_out);
}

void Gemma4Embedding::register_with_runtime(class GraphRuntime& rt) {
    // 每步 embed() 重建 host 缓存, 但稳定设备缓冲 ple_dev_ 仅在尺寸变化时重分配。
    // 登记后 GraphRuntime 每步经 pinned staging 把 host 缓存上传到 ple_dev_, 使图
    // 路径的 per-layer embedding 节点（烤入按层偏移的视图指针）跨步稳定、可捕获。
    rt.set_ple(per_layer_input_cache_, ple_dev_);
}

}  // namespace forge