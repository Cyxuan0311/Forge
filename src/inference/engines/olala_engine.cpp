#include "forge/engines/olala_engine.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "forge/inference/layers/olala_geodesic.h"
#include "forge/inference/layers/olala_moe.h"
#include "forge/inference/tensor_device_utils.h"
#include "forge/operator_elementwise.h"
#include "forge/operator_embedding.h"
#include "forge/operator_matmul.h"
#include "forge/perf_profiler.h"
#ifdef USE_CUDA
#    include <cuda_runtime.h>

#    include "forge/cuda_olala.h"
#endif

namespace forge {

OlalaEngine::OlalaEngine(Model& model, InferenceContext& ctx)
    : TransformerEngine(model, ctx), mamba3_memory_(make_mamba3_dims()), mamba3_(mamba3_memory_) {
    if (!init_weights())
        throw std::runtime_error("OlalaEngine: failed to initialize weights");
}

OlalaMamba3Dims OlalaEngine::make_mamba3_dims() const {
    OlalaMamba3Dims d;
    const auto& cfg = model_.config();
    d.d_state = cfg.ssm_state_size;
    d.d_inner = cfg.ssm_inner_size;
    d.dt_rank = cfg.ssm_time_step_rank;
    d.n_group = cfg.ssm_group_count;
    d.mimo_dim = cfg.mamba_mimo_dim;
    d.num_angles = cfg.num_rope_angles;
    d.num_heads = cfg.ssm_inner_size / cfg.ssm_time_step_rank;
    return d;
}

TensorPtr OlalaEngine::forward_layer(const TensorPtr& hidden, const LayerExecutionContext& lctx) {
    // Single-layer entry (unused by forward_request). Runs one full Olala block.
    const auto& cfg = model_.config();
    const bool is_m =
        (lctx.layer_idx < (int)cfg.layer_types.size()) && cfg.layer_types[lctx.layer_idx] == 'M';
    TensorPtr y = is_m ? mamba3_.apply(hidden, lctx) : v_attn_.apply(hidden, lctx);
    if (!y)
        return nullptr;
    const auto& lw = lctx.weights;
    auto p = olala_geodesic(hidden, y, lw.get("geo_mixer_scale"), lw.get("geo_mixer_bias"),
                            lctx.layer_idx);
    auto m = olala_moe(p, lctx);
    return olala_geodesic(p, m, lw.get("geo_mlp_scale"), lw.get("geo_mlp_bias"), lctx.layer_idx);
}

bool OlalaEngine::init_weights() {
    return weights_.init(model_.weights(), model_.config());
}

void OlalaEngine::reset() {
    TransformerEngine::reset();
    mamba3_memory_.reset();
    v_attn_.reset();
}

TensorPtr OlalaEngine::forward_request(const ForwardRequest& req) {
    const auto& cfg = model_.config();
    {
        SyncScopeTimer t("req/0_init_kv_cache");
        init_kv_cache(cfg);
    }

    DeviceTarget first_dev = layer_device_target(0);
    auto token_emb = model_.weights().get("token_embedding");
    if (!token_emb) {
        std::fprintf(stderr, "[Olala] NULL token_embedding\n");
        return nullptr;
    }
    auto ids = transfer_hidden(req.input_ids, first_dev);
    auto hidden = ops::embedding(token_emb, ids, weights_.token_embedding_fp32);
    if (!hidden) {
        std::fprintf(stderr, "[Olala] embedding failed\n");
        return nullptr;
    }
    // Olala L2-normalizes each embedding row before the first block
    // (normalize_embeddings_ngpt). Without this, hidden is ~5.7x too large.
#ifdef USE_CUDA
    if (hidden->device() == DeviceType::CUDA) {
        auto normed = std::make_shared<Tensor>(DataType::FP32, hidden->shape(), DeviceType::CUDA);
        cuda::launch_olala_l2_norm((const float*)hidden->data(), (float*)normed->data(),
                                   (int)hidden->shape()[0], (int)hidden->shape()[1], 1e-12f);
        hidden = normed;
    } else
#endif
        hidden = ops::l2_normalize(hidden, 1e-12f);
    if (std::getenv("OLALA_LAYER_DUMP")) {
        auto hc = ensure_cpu(hidden);
        FILE* f = fopen("/tmp/ol_mylayers/embed.bin", "wb");
        if (f) {
            fwrite(hc->data(), 4, hc->numel(), f);
            fclose(f);
        }
    }

    for (int i = 0; i < cfg.num_layers; ++i) {
        auto dev = layer_device_target(i);
        if (hidden && hidden->device() != dev.type)
            hidden = transfer_hidden(hidden, dev);
        auto lctx = make_layer_context(i, req, dev);
        const auto& lw = lctx.weights;
        const bool is_m = (i < (int)cfg.layer_types.size()) && cfg.layer_types[i] == 'M';

        TensorPtr y_mixer;
        if (is_m) {
            PERF_SCOPE("olala/mamba3");
            y_mixer = mamba3_.apply(hidden, lctx);
        } else {
            PERF_SCOPE("olala/v_attn");
            y_mixer = v_attn_.apply(hidden, lctx);
        }
        if (!y_mixer) {
            std::fprintf(stderr, "[Olala] layer %d mixer failed\n", i);
            return nullptr;
        }

        // Geodesic #1: residual = hidden, g = y_mixer
        auto gs = lw.get("geo_mixer_scale"), gb = lw.get("geo_mixer_bias");
        TensorPtr post_mixer;
        {
            PERF_SCOPE("olala/geodesic1");
            post_mixer = olala_geodesic(hidden, y_mixer, gs, gb, i);
        }
        if (!post_mixer)
            return nullptr;

        // MoE + geodesic #2
        TensorPtr y_mlp;
        {
            PERF_SCOPE("olala/moe");
            y_mlp = olala_moe(post_mixer, lctx);
        }
        if (!y_mlp) {
            std::fprintf(stderr, "[Olala] layer %d MoE failed\n", i);
            return nullptr;
        }
        auto gs2 = lw.get("geo_mlp_scale"), gb2 = lw.get("geo_mlp_bias");
        {
            PERF_SCOPE("olala/geodesic2");
            hidden = olala_geodesic(post_mixer, y_mlp, gs2, gb2, i);
        }
        if (!hidden)
            return nullptr;
        if (std::getenv("OLALA_LAYER_DUMP")) {
            auto hc = ensure_cpu(hidden);
            char fn[128];
            snprintf(fn, sizeof(fn), "/tmp/ol_mylayers/L%02d.bin", i);
            FILE* f = fopen(fn, "wb");
            if (f) {
                fwrite(hc->data(), 4, hc->numel(), f);
                fclose(f);
            }
        }
    }

    // No final norm (olala.final_norm=False): lm_head directly.
    auto lm_head = weights_.output_weight;
    if (!lm_head)
        lm_head = model_.weights().get("token_embedding");
    return ops::matmul_transB(hidden, lm_head);
}

}  // namespace forge
