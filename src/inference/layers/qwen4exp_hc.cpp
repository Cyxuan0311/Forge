#include "forge/inference/layers/qwen4exp_hc.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "forge/inference/layers/per_head_norm.h"
#include "forge/inference/tensor_device_utils.h"
#include "forge/operator_activation.h"
#include "forge/operator_matmul.h"
#include "forge/perf_profiler.h"

namespace forge {

TensorPtr Qwen4ExpHcMixer::grouped_norm(const TensorPtr& streams, const TensorPtr& gamma, int H,
                                        int S, float eps) {
    PERF_SCOPE("qwen4exp/grouped_norm");
    return grouped_rms_norm_cpu(streams, gamma, H, S, eps);
}

TensorPtr Qwen4ExpHcMixer::cpu_weight(const TensorPtr& w) const {
    if (!w)
        return nullptr;
    const Tensor* key = w.get();
    auto it = weight_cache_.find(key);
    if (it != weight_cache_.end())
        return it->second;
    // Preserve the original dtype: mHC matmuls rely on the quantized kernels,
    // so converting weights to FP32 changes the numerical path.
    TensorPtr cpu = ensure_cpu(w);
    weight_cache_.emplace(key, cpu);
    return cpu;
}

TensorPtr Qwen4ExpHcMixer::init_streams(const TensorPtr& hidden, DeviceTarget dev) const {
    const int seq = static_cast<int>(hidden->shape()[0]);
    const int H = static_cast<int>(hidden->shape()[1]);
    const int S = cfg_->hc_count > 0 ? cfg_->hc_count : 4;

    auto h_cpu = ensure_cpu(hidden);
    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{seq, S * H}, DeviceType::CPU);
    const float* src = static_cast<const float*>(h_cpu->data());
    float* dst = static_cast<float*>(out->data());
    for (int r = 0; r < seq; ++r) {
        for (int s = 0; s < S; ++s) {
            std::memcpy(dst + static_cast<size_t>(r) * S * H + static_cast<size_t>(s) * H,
                        src + static_cast<size_t>(r) * H, sizeof(float) * H);
        }
    }
    return restore_device(out, dev);
}

bool Qwen4ExpHcMixer::pre(const TensorPtr& streams, const LayerWeights& lw, const char* tag,
                          const LayerExecutionContext& lctx, TensorPtr* branch,
                          TensorPtr* code) const {
    PERF_SCOPE_FMT("qwen4exp/hc_pre_%s", tag);
    const auto& cfg = *cfg_;
    const std::string prefix = std::string("hc_") + tag + "_";
    TensorPtr norm = cpu_weight(lw.get(prefix + "norm"));
    TensorPtr down = cpu_weight(lw.get(prefix + "down_inject"));
    TensorPtr up = cpu_weight(lw.get(prefix + "up"));
    if (!norm || !down || !up)
        return false;

    const int H = cfg.hidden_dim;
    const int S = cfg.hc_count > 0 ? cfg.hc_count : 4;
    const int seq = static_cast<int>(streams->shape()[0]);
    const int total = static_cast<int>(down->shape()[0]);
    const int low = total > S ? total - S : cfg.hc_low_rank;
    if (low <= 0 || total != low + S)
        return false;

    auto n = grouped_norm(streams, norm, H, S, cfg.rms_norm_eps);
    auto comp = ops::matmul_transB(n, ensure_cpu(down));
    if (!comp)
        return false;
    auto comp_cpu = ensure_cpu(comp);
    const float* cp = static_cast<const float*>(comp_cpu->data());
    const float* np = static_cast<const float*>(n->data());

    const float scale = 1.0f / static_cast<float>(S);
    auto lo_cpu =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{seq, low}, DeviceType::CPU);
    auto inject_cpu =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{seq, S}, DeviceType::CPU);
    float* lp = static_cast<float*>(lo_cpu->data());
    float* ip = static_cast<float*>(inject_cpu->data());
    for (int r = 0; r < seq; ++r) {
        const float* row = cp + static_cast<size_t>(r) * total;
        for (int j = 0; j < low; ++j)
            lp[static_cast<size_t>(r) * low + j] = ops::silu_scalar(row[j] * scale);
        for (int s = 0; s < S; ++s)
            ip[static_cast<size_t>(r) * S + s] = row[low + s] * scale;
    }

    auto gate = ops::matmul_transB(lo_cpu, ensure_cpu(up));
    if (!gate)
        return false;
    auto gate_cpu = ensure_cpu(gate);
    const float* gp = static_cast<const float*>(gate_cpu->data());

    auto branch_cpu =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{seq, H}, DeviceType::CPU);
    float* bp = static_cast<float*>(branch_cpu->data());
    std::fill_n(bp, static_cast<size_t>(seq) * H, 0.0f);
    for (int r = 0; r < seq; ++r) {
        float* out_row = bp + static_cast<size_t>(r) * H;
        for (int s = 0; s < S; ++s) {
            const size_t off = static_cast<size_t>(r) * S * H + static_cast<size_t>(s) * H;
            for (int i = 0; i < H; ++i)
                out_row[i] += np[off + i] * ops::sigmoid_scalar(gp[off + i]);
        }
        for (int i = 0; i < H; ++i)
            out_row[i] *= scale;
    }

    *branch = restore_device(branch_cpu, lctx.device);
    *code = inject_cpu;  // mHC post runs on CPU; avoid a device round-trip.
    return true;
}

TensorPtr Qwen4ExpHcMixer::post(const TensorPtr& streams, const TensorPtr& sub_out,
                                const TensorPtr& code, const char* tag, DeviceTarget dev) const {
    PERF_SCOPE_FMT("qwen4exp/hc_post_%s", tag);
    (void)tag;
    const auto& cfg = *cfg_;
    const int H = cfg.hidden_dim;
    const int S = cfg.hc_count > 0 ? cfg.hc_count : 4;
    const int seq = static_cast<int>(sub_out->shape()[0]);

    auto ic = ensure_cpu(code);
    auto sc = ensure_cpu(streams);
    auto oc = ensure_cpu(sub_out);
    const float* ip = static_cast<const float*>(ic->data());
    const float* sp = static_cast<const float*>(sc->data());
    const float* op = static_cast<const float*>(oc->data());

    auto next =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{seq, S * H}, DeviceType::CPU);
    float* np = static_cast<float*>(next->data());
    for (int r = 0; r < seq; ++r) {
        const float* o_row = op + static_cast<size_t>(r) * H;
        for (int s = 0; s < S; ++s) {
            const size_t off = static_cast<size_t>(r) * S * H + static_cast<size_t>(s) * H;
            const float w = 2.0f * ops::sigmoid_scalar(ip[static_cast<size_t>(r) * S + s]);
            for (int i = 0; i < H; ++i)
                np[off + i] = sp[off + i] + w * o_row[i];
        }
    }
    return restore_device(next, dev);
}

TensorPtr Qwen4ExpHcMixer::collapse(const TensorPtr& streams, const Model& model,
                                    DeviceTarget dev) const {
    PERF_SCOPE("qwen4exp/collapse");
    const auto& cfg = *cfg_;
    const int H = cfg.hidden_dim;
    const int S = cfg.hc_count > 0 ? cfg.hc_count : 4;
    const int seq = static_cast<int>(streams->shape()[0]);

    auto norm = cpu_weight(model.weights().get("output_hc_norm"));
    auto down = cpu_weight(model.weights().get("output_hc_down"));
    auto up = cpu_weight(model.weights().get("output_hc_up"));

    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{seq, H}, DeviceType::CPU);
    float* op = static_cast<float*>(out->data());
    const float scale = 1.0f / static_cast<float>(S);

    if (!norm || !down || !up) {
        auto sc = ensure_cpu(streams);
        const float* sp = static_cast<const float*>(sc->data());
        for (int r = 0; r < seq; ++r)
            for (int s = 0; s < S; ++s) {
                const size_t off = static_cast<size_t>(r) * S * H + static_cast<size_t>(s) * H;
                for (int i = 0; i < H; ++i)
                    op[r * H + i] += sp[off + i] * scale;
            }
        return restore_device(out, dev);
    }

    auto n = grouped_norm(streams, norm, H, S, cfg.rms_norm_eps);
    auto z = ops::matmul_transB(n, ensure_cpu(down));
    if (!z)
        return restore_device(out, dev);
    auto z_cpu = ensure_cpu(z);
    const int low = static_cast<int>(z_cpu->shape()[1]);
    const float* zp = static_cast<const float*>(z_cpu->data());
    auto lo =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{seq, low}, DeviceType::CPU);
    float* lp = static_cast<float*>(lo->data());
    for (size_t i = 0; i < static_cast<size_t>(seq) * low; ++i)
        lp[i] = ops::silu_scalar(zp[i] * scale);

    auto gate = ops::matmul_transB(lo, ensure_cpu(up));
    if (!gate)
        return restore_device(out, dev);
    auto gate_cpu = ensure_cpu(gate);
    const float* np = static_cast<const float*>(n->data());
    const float* gp = static_cast<const float*>(gate_cpu->data());
    for (int r = 0; r < seq; ++r)
        for (int s = 0; s < S; ++s) {
            const size_t off = static_cast<size_t>(r) * S * H + static_cast<size_t>(s) * H;
            for (int i = 0; i < H; ++i)
                op[r * H + i] += np[off + i] * ops::sigmoid_scalar(gp[off + i]) * scale;
        }
    return restore_device(out, dev);
}

}  // namespace forge
