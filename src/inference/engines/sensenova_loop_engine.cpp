#include "forge/engines/sensenova_loop_engine.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "forge/inference/tensor_device_utils.h"
#include "forge/operator_activation.h"
#include "forge/operator_elementwise.h"
#include "forge/operator_matmul.h"
#include "forge/operator_mhc.h"
#include "forge/operator_norm.h"
#include "forge/operators.h"
#include "forge/perf_profiler.h"

#ifdef USE_CUDA
#    include <cuda_runtime.h>
#    include "forge/cuda_stream_route.h"
#endif

namespace forge {

namespace {
// Extract columns [c0,c1) from a contiguous 2D tensor `parent` [rows, W]
// (row stride W) into a fresh contiguous FP32 [rows, c1-c0] tensor. This avoids
// Tensor::slice, whose recomputed strides are wrong for a partial-column slice.
static TensorPtr extract_cols(const TensorPtr& parent, int64_t c0, int64_t c1) {
    const int64_t rows = parent->shape()[0], W = parent->shape()[1];
    const int64_t cols = c1 - c0;
#ifdef USE_CUDA
    if (parent->device() == DeviceType::CUDA && parent->dtype() == DataType::FP32) {
        // Device-side strided 2D copy: no D2H round-trip. Under partial offload
        // mHC packs/streams live on the GPU; pulling them to the host and back
        // three times per sublayer cost far more than the copy itself.
        auto dev = std::make_shared<Tensor>(DataType::FP32,
                                            std::vector<int64_t>{rows, cols}, DeviceType::CUDA);
        cudaMemcpy2DAsync(dev->data(), static_cast<size_t>(cols) * sizeof(float),
                          static_cast<const float*>(parent->data()) + c0,
                          static_cast<size_t>(W) * sizeof(float),
                          static_cast<size_t>(cols) * sizeof(float),
                          static_cast<size_t>(rows), cudaMemcpyDeviceToDevice,
                          forge::cuda::route(nullptr));
        return dev;
    }
#endif
    auto cpu = ensure_cpu(parent);
    auto out = std::make_shared<Tensor>(DataType::FP32,
                                        std::vector<int64_t>{rows, cols}, DeviceType::CPU);
    const float* src = static_cast<const float*>(cpu->data());
    float* dst = static_cast<float*>(out->data());
    for (int64_t r = 0; r < rows; ++r)
        std::copy_n(src + r * W + c0, cols, dst + r * cols);
    if (parent->device() != DeviceType::CPU) {
        auto dev = std::make_shared<Tensor>(DataType::FP32,
                                            std::vector<int64_t>{rows, cols}, parent->device());
        dev->copy_from(*out);
        return dev;
    }
    return out;
}
}  // namespace

SensenovaLoopEngine::SensenovaLoopEngine(Model& model, InferenceContext& ctx)
    : Qwen35Engine(model, ctx) {
    sn_cfg_ = &model.config();
    std::fprintf(stderr,
                 "[SensenovaLoop] engine init: layers=%d loop=[%d,%d)x%d shift=%d mhc_streams=%d\n",
                 sn_cfg_->num_layers, sn_cfg_->loop_start, sn_cfg_->loop_end,
                 sn_cfg_->loop_count, sn_cfg_->loop_shift, sn_cfg_->mhc_streams);
}

void SensenovaLoopEngine::reset() {
    Qwen35Engine::reset();
    stream_b_.reset();
    in_mhc_ = false;
}

void SensenovaLoopEngine::mhcSublayer(TensorPtr& a, TensorPtr& b, int layer_idx,
                                      const TensorPtr& w, const TensorPtr& bias,
                                      const TensorPtr& norm_w, bool is_attn,
                                      const ForwardRequest& req, DeviceTarget dev) {
    if (!w || !bias) {  // no mHC weights — fall back to plain single-stream
        TensorPtr h = a;
        if (norm_w) h = ops::rms_norm(a, norm_w, sn_cfg_->rms_norm_eps);
        if (is_attn) {
            auto lctx = make_layer_context(layer_idx, req, dev);
            auto lw = lctx.weights;
            // Use the engine's existing sublayer through forward_layer on the
            // normed input (forward_layer norms again — acceptable degrade path).
            h = Qwen35Engine::forward_layer(a, lctx);
        } else {
            auto lctx = make_layer_context(layer_idx, req, dev);
            h = apply_ffn(a, lctx);
        }
        a = h; b = h;
        return;
    }

    const int64_t d = a->shape()[1];   // [seq, d]
    const int seq = static_cast<int>(a->shape()[0]);
    // mHC operates on FP32 streams; ensure all operands share one device. The
    // stream tensors (a/b) live where the layer runs; mHC router weights may be
    // on CPU under partial offload, so move them to match.
    TensorPtr w_dev = w, bias_dev = bias;
    if (w_dev->device() != dev.type) w_dev = transfer_hidden(w_dev, dev);
    if (bias_dev->device() != dev.type) bias_dev = transfer_hidden(bias_dev, dev);
    // route -> packed [seq, d+6]
    auto packed = std::make_shared<Tensor>(DataType::FP32,
                                           std::vector<int64_t>{seq, d + 6}, dev.type);
    { PERF_SCOPE("mhc/route_only");
      ops::mhc_route(static_cast<const float*>(a->data()),
                     static_cast<const float*>(b->data()),
                     static_cast<const float*>(w_dev->data()),
                     static_cast<const float*>(bias_dev->data()),
                     static_cast<float*>(packed->data()), seq, static_cast<int>(d), dev.type); }

    // routed branch = packed[:, 0:d] — a strided slice; compact before use.
    auto branch = extract_cols(packed, 0, d);
    // norm on the branch (reference folds norm into the mHC sublayer)
    TensorPtr x = norm_w ? ops::rms_norm(branch, norm_w, sn_cfg_->rms_norm_eps) : branch;

    TensorPtr sub_out;
    if (is_attn) {
        PERF_SCOPE("mhc/attn_sublayer");
        auto lctx = make_layer_context(layer_idx, req, dev);
        const auto& lw = lctx.weights;
        if (lw.layer_type == LayerType::FullAttention)
            sub_out = full_attention_.attend(x, lctx);
        else
            sub_out = linear_attention_.apply(x, lctx);
    } else {
        PERF_SCOPE("mhc/ffn_sublayer");
        // SwiGLU FFN on the normed branch (no residual here; merge handles it).
        auto lctx = make_layer_context(layer_idx, req, dev);
        const auto& lw = lctx.weights;
        if (lw.w1() && lw.w3() && lw.w2()) {
            auto g = ops::matmul_transB(x, lw.w1());
            auto u = ops::matmul_transB(x, lw.w3());
            auto gu = ops::silu_multiply(g, u);
            sub_out = ops::matmul_transB(gu, lw.w2());
        } else {
            sub_out = x;
        }
    }
    if (!sub_out) sub_out = x;

    // merge -> [seq, 2d]
    auto merged = std::make_shared<Tensor>(DataType::FP32,
                                           std::vector<int64_t>{seq, 2 * d}, dev.type);
    ops::mhc_merge(static_cast<const float*>(a->data()),
                   static_cast<const float*>(b->data()),
                   static_cast<const float*>(sub_out->data()),
                   static_cast<const float*>(packed->data()),
                   static_cast<float*>(merged->data()), seq, static_cast<int>(d), dev.type);
    a = extract_cols(merged, 0, d);
    b = extract_cols(merged, d, 2 * d);
}

TensorPtr SensenovaLoopEngine::forward_layer(const TensorPtr& hidden_in,
                                             const LayerExecutionContext& lctx) {
    const auto& cfg = *sn_cfg_;
    auto dev = lctx.device;
    TensorPtr hidden = hidden_in;
    if (hidden && hidden->device() != dev.type)
        hidden = transfer_hidden(hidden, dev);
    if (stream_b_ && stream_b_->device() != dev.type)
        stream_b_ = transfer_hidden(stream_b_, dev);

    const int i = lctx.layer_idx;
    const ForwardRequest& req = lctx.request;
    const int kind = (i < static_cast<int>(cfg.mhc_layer_kinds.size()))
                   ? cfg.mhc_layer_kinds[i] : 0;
    const auto& lw = lctx.weights;

    if (kind == 0 && !in_mhc_) {
        // Plain residual layer: reuse Qwen35Engine's full forward_layer.
        return Qwen35Engine::forward_layer(hidden, lctx);
    }

    // mHC kinds (official converter): 1=enter, 4=plain router, 2=leave,
    // 3=both. Entering: both streams start equal to the single residual.
    const bool enters = (kind == 1 || kind == 3);
    const bool leaves = (kind == 2 || kind == 3);
    if (enters || !in_mhc_) {
        stream_b_ = hidden;
        in_mhc_ = true;
    }
    TensorPtr a = hidden, b = stream_b_;
    mhcSublayer(a, b, i, lw.get("hc_attn_w"), lw.get("hc_attn_b"), lw.attn_norm(),
                true, req, dev);
    mhcSublayer(a, b, i, lw.get("hc_ffn_w"), lw.get("hc_ffn_b"), lw.post_attention_norm(),
                false, req, dev);
    if (leaves) {
        auto sum = ops::add(a, b);
        auto half = std::make_shared<Tensor>(DataType::FP32, sum->shape(), sum->device());
        auto hc = ensure_cpu(half);
        std::fill_n(static_cast<float*>(hc->data()), hc->numel(), 0.5f);
        if (half->device() != DeviceType::CPU) half->copy_from(*hc);
        hidden = ops::multiply(sum, half);
        stream_b_.reset();
        in_mhc_ = false;
    } else {
        hidden = a;
        stream_b_ = b;
    }
    return hidden;
}

TensorPtr SensenovaLoopEngine::forward_request(const ForwardRequest& req) {
    // Per-forward mHC stream state; reset before the base layer loop (which
    // drives forward_layer both imperatively and from the whole-layer graph).
    in_mhc_ = false;
    stream_b_.reset();
    return TransformerEngine::forward_request(req);
}

}  // namespace forge
