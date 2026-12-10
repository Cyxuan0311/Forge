#include "forge/inference/layers/qwen4exp_ple.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "forge/inference/layers/per_head_norm.h"
#include "forge/inference/tensor_device_utils.h"
#include "forge/logger.h"
#include "forge/operator_activation.h"
#include "forge/operator_matmul.h"
#include "forge/perf_profiler.h"
#include "forge/quant_traits.h"

namespace forge {

// ---------------------------------------------------------------------------
// PLE: hashed n-gram per-layer embedding
// ---------------------------------------------------------------------------
// per_layer_token_embd.weight is [n_rows, 128] Q8_0 (~21.8 GB) and lives in the
// ngram split shard. It is mmap-backed: only the rows hashed for the current
// batch are dequantized, so the table never becomes resident.
//
// Hash layout (inferred from qwen4exp metadata + tensor shapes):
//   16 heads = 8 bigram heads + 8 trigram heads (heads_per_ngram = 8)
//   head h owns rows [offset[h], offset[h] + vocab[h])
//   bucket = (id*mult[0] + prev1*mult[1] + prev2*mult[2]) % vocab[h]
// Feature width = 16 * 128 = 2048 (matches ple_key / ple_value inputs).
//
// Injection (shape-inferred, no reference implementation):
//   q = norm_conv(conv1d_causal(norm_query(concat(streams))))   [seq, 4H]
//   k = norm_key(ple_key(ngram_feature))                        [seq, 4H]
//   v = ple_value(ngram_feature)                                [seq, H]
//   gate_s = sigmoid(mean_i(q_s[i]*k_s[i]) / sqrt(H))
//   streams[s] += v * gate_s
// Marked approximate: swap the gate algebra here once a reference lands.

TensorPtr Qwen4ExpPle::grouped_norm(const TensorPtr& streams, const TensorPtr& gamma, int H, int S,
                                    float eps) {
    PERF_SCOPE("qwen4exp/grouped_norm");
    return grouped_rms_norm_cpu(streams, gamma, H, S, eps);
}

void Qwen4ExpPle::reset() {
    token_hist_.clear();
}

bool Qwen4ExpPle::weights_ready(const LayerWeights& lw) {
    if (ready_)
        return true;
    if (disabled_)
        return false;

    const auto& cfg = *cfg_;
    if (cfg.ple_layers.empty() || cfg.ple_head_offsets.empty() ||
        cfg.ple_head_offsets.size() != cfg.ple_head_vocab_sizes.size()) {
        disabled_ = true;
        LOG_WARN("qwen4exp PLE: hash metadata incomplete; PLE disabled");
        return false;
    }

    table_ = model_->weights().get("ple_table");
    auto key = lw.get("ple_key");
    auto value = lw.get("ple_value");
    auto conv = lw.get("ple_conv1d");
    auto nconv = lw.get("ple_norm_conv");
    auto nkey = lw.get("ple_norm_key");
    auto nquery = lw.get("ple_norm_query");
    if (!table_ || !key || !value || !conv || !nconv || !nkey || !nquery) {
        disabled_ = true;
        LOG_WARN(
            "qwen4exp PLE: weights missing (is the ngram split shard present?); "
            "PLE disabled");
        return false;
    }
    if (table_->ndim() != 2) {
        disabled_ = true;
        LOG_WARN("qwen4exp PLE: per_layer_token_embd is not 2-D; PLE disabled");
        return false;
    }

    dim_ = static_cast<int>(table_->shape()[1]);
    heads_ = static_cast<int>(cfg.ple_head_offsets.size());
    int64_t needed_rows = 0;
    for (size_t h = 0; h < cfg.ple_head_offsets.size(); ++h)
        needed_rows = std::max(needed_rows, cfg.ple_head_offsets[h] + cfg.ple_head_vocab_sizes[h]);
    if (needed_rows > table_->shape()[0]) {
        disabled_ = true;
        LOG_WARN("qwen4exp PLE: table has " + std::to_string(table_->shape()[0]) +
                 " rows but hash metadata needs " + std::to_string(needed_rows) + "; PLE disabled");
        return false;
    }

    key_ = to_fp32_cpu(key);
    value_ = to_fp32_cpu(value);
    conv1d_ = to_fp32_cpu(conv);
    norm_conv_ = to_fp32_cpu(nconv);
    norm_key_ = to_fp32_cpu(nkey);
    norm_query_ = to_fp32_cpu(nquery);
    if (!key_ || !value_ || !conv1d_ || !norm_conv_ || !norm_key_ || !norm_query_) {
        disabled_ = true;
        LOG_WARN("qwen4exp PLE: failed to materialize FP32 PLE weights; PLE disabled");
        return false;
    }

    pad_id_ = cfg.ple_eos_token_id >= 0 ? cfg.ple_eos_token_id : 0;
    ready_ = true;
    LOG_INFO("qwen4exp PLE enabled: table=[" + std::to_string(table_->shape()[0]) + "," +
             std::to_string(dim_) + "] " + dtype_name(table_->dtype()) + " heads=" +
             std::to_string(heads_) + " layers=" + std::to_string(cfg.ple_layers.size()));
    return true;
}

void Qwen4ExpPle::record_tokens(const LayerExecutionContext& lctx) {
    const auto& req = lctx.request;
    if (req.batch != nullptr || !req.input_ids)
        return;
    auto ids = ensure_cpu(req.input_ids);
    if (!ids || ids->numel() <= 0)
        return;

    const int64_t start = req.start_pos;
    auto& hist = token_hist_[req.seq_id];
    if (start == 0)
        hist.clear();
    if (static_cast<int64_t>(hist.size()) > start)
        hist.resize(static_cast<size_t>(start));
    if (static_cast<int64_t>(hist.size()) < start)
        hist.resize(static_cast<size_t>(start), pad_id_);

    const int64_t n = std::min<int64_t>(req.n_tokens, ids->numel());
    if (ids->dtype() == DataType::INT32) {
        const int32_t* p = static_cast<const int32_t*>(ids->data());
        for (int64_t i = 0; i < n; ++i)
            hist.push_back(p[i]);
    } else if (ids->dtype() == DataType::FP32) {
        const float* p = static_cast<const float*>(ids->data());
        for (int64_t i = 0; i < n; ++i)
            hist.push_back(static_cast<int32_t>(p[i]));
    }
}

bool Qwen4ExpPle::build_ngram_feature(const ForwardRequest& req, std::vector<float>* feat) {
    PERF_SCOPE("qwen4exp/ple_hash");
    auto it = token_hist_.find(req.seq_id);
    if (it == token_hist_.end())
        return false;
    const auto& hist = it->second;
    const int64_t start = req.start_pos;
    const int64_t n = req.n_tokens;
    if (start < 0 || start + n > static_cast<int64_t>(hist.size()))
        return false;

    const auto dequant_fn = get_dequant_row_fn(table_->dtype());
    if (!dequant_fn)
        return false;
    const uint8_t* table = static_cast<const uint8_t*>(table_->data());
    const int64_t row_bytes = compute_quantized_bytes(dim_, table_->dtype());
    if (row_bytes <= 0)
        return false;

    const auto& cfg = *cfg_;
    const int half = heads_ / 2;  // first half bigram, second half trigram
    const uint64_t m0 = static_cast<uint64_t>(
        cfg.ple_layer_multipliers.size() > 0 ? cfg.ple_layer_multipliers[0] : 1);
    const uint64_t m1 = static_cast<uint64_t>(
        cfg.ple_layer_multipliers.size() > 1 ? cfg.ple_layer_multipliers[1] : 1);
    const uint64_t m2 = static_cast<uint64_t>(
        cfg.ple_layer_multipliers.size() > 2 ? cfg.ple_layer_multipliers[2] : 1);

    feat->assign(static_cast<size_t>(n) * heads_ * dim_, 0.0f);
    for (int64_t t = 0; t < n; ++t) {
        const int64_t pos = start + t;
        const uint64_t id = static_cast<uint64_t>(hist[pos]);
        const uint64_t prev1 = static_cast<uint64_t>(pos >= 1 ? hist[pos - 1] : pad_id_);
        const uint64_t prev2 = static_cast<uint64_t>(pos >= 2 ? hist[pos - 2] : pad_id_);
        for (int h = 0; h < heads_; ++h) {
            uint64_t hash = id * m0;
            hash ^= prev1 * m1;
            if (h >= half)
                hash ^= prev2 * m2;
            const uint64_t vocab = static_cast<uint64_t>(cfg.ple_head_vocab_sizes[h]);
            if (vocab == 0)
                continue;
            const uint64_t bucket = hash % vocab;
            const int64_t row = cfg.ple_head_offsets[h] + static_cast<int64_t>(bucket);
            float* dst = feat->data() + (t * heads_ + h) * dim_;
            dequant_fn(table + row * row_bytes, dst, dim_, 0);
        }
    }
    return true;
}

bool Qwen4ExpPle::apply(const LayerExecutionContext& lctx, TensorPtr* streams_inout) {
    // A/B escape hatch: FORGE_NO_PLE=1 disables the inferred PLE injection so
    // the trunk can be validated independently.
    static const bool disabled_by_env = std::getenv("FORGE_NO_PLE") != nullptr;
    if (disabled_by_env)
        return false;
    PERF_SCOPE("qwen4exp/ple_gate_conv");
    const auto& cfg = *cfg_;
    if (!weights_ready(lctx.weights))
        return false;

    record_tokens(lctx);
    std::vector<float> feature;
    if (!build_ngram_feature(lctx.request, &feature))
        return false;

    const int seq = lctx.seq_len();
    const int H = cfg.hidden_dim;
    const int S = cfg.hc_count > 0 ? cfg.hc_count : 4;
    const int D = heads_ * dim_;
    if (D != H) {
        LOG_WARN("qwen4exp PLE: feature width " + std::to_string(D) + " != hidden " +
                 std::to_string(H) + "; skipping PLE");
        return false;
    }

    auto feat =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{seq, D}, DeviceType::CPU);
    std::memcpy(feat->data(), feature.data(), feature.size() * sizeof(float));

    auto key = ops::matmul_transB(feat, key_);      // [seq, S*H]
    auto value = ops::matmul_transB(feat, value_);  // [seq, H]
    if (!key || !value)
        return false;
    auto streams_cpu = ensure_cpu(*streams_inout);
    if (!streams_cpu || streams_cpu->shape()[0] != seq)
        return false;

    const int C = S * H;
    // Both PLE norms are grouped over one hc stream (not the whole [S,H] row).
    auto key_n = grouped_norm(key, norm_key_, H, S, cfg.rms_norm_eps);
    auto query_n = grouped_norm(streams_cpu, norm_query_, H, S, cfg.rms_norm_eps);
    const float* kp = static_cast<const float*>(key_n->data());
    const float* qp = static_cast<const float*>(query_n->data());
    const float* vp = static_cast<const float*>(value->data());
    const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(H));

    auto gated =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{seq, C}, DeviceType::CPU);
    float* gated_p = static_cast<float*>(gated->data());
    for (int t = 0; t < seq; ++t)
        for (int s = 0; s < S; ++s) {
            const size_t off = static_cast<size_t>(t) * C + static_cast<size_t>(s) * H;
            double dot = 0.0;
            for (int i = 0; i < H; ++i)
                dot += static_cast<double>(qp[off + i]) * kp[off + i];
            const float sgn_dot = static_cast<float>(dot) * inv_sqrt_h;
            const float mag = std::sqrt(std::max(std::fabs(sgn_dot), 1e-6f));
            const float gate = 1.0f / (1.0f + std::exp(-(sgn_dot >= 0.0f ? mag : -mag)));
            const float* v_row = vp + static_cast<size_t>(t) * H;
            for (int i = 0; i < H; ++i)
                gated_p[off + i] = v_row[i] * gate;
        }

    // Depthwise causal conv, dilated by ngram_size: out[t,c] = sum_j w[c,j]*x[t-(K-1-j)*d,c].
    const int K = cfg.ple_conv_kernel > 0 ? cfg.ple_conv_kernel : 4;
    const int dil = cfg.ple_ngram_size > 0 ? cfg.ple_ngram_size : 3;
    if (conv1d_->numel() != static_cast<int64_t>(C) * K) {
        LOG_WARN("qwen4exp PLE: ple_conv1d shape mismatch; skipping PLE");
        return false;
    }
    auto norm_gated = grouped_norm(gated, norm_conv_, H, S, cfg.rms_norm_eps);
    auto conv_out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{seq, C}, DeviceType::CPU);
    const float* np = static_cast<const float*>(norm_gated->data());
    const float* w = static_cast<const float*>(conv1d_->data());
    float* y = static_cast<float*>(conv_out->data());
    for (int t = 0; t < seq; ++t)
        for (int c = 0; c < C; ++c) {
            float acc = 0.0f;
            for (int j = 0; j < K; ++j) {
                const int src = t - (K - 1 - j) * dil;
                if (src >= 0)
                    acc += w[static_cast<size_t>(c) * K + j] * np[static_cast<size_t>(src) * C + c];
            }
            y[static_cast<size_t>(t) * C + c] = ops::silu_scalar(acc);
        }

    float* sp = static_cast<float*>(streams_cpu->data());
    const float* cp = static_cast<const float*>(conv_out->data());
    for (size_t i = 0; i < static_cast<size_t>(seq) * C; ++i)
        sp[i] += gated_p[i] + cp[i];

    *streams_inout = streams_cpu;  // mHC consumes streams on CPU.
    if (!applied_) {
        applied_ = true;
        LOG_INFO("qwen4exp PLE: applied at layer " + std::to_string(lctx.layer_idx) +
                 " (seq=" + std::to_string(seq) + ", heads=" + std::to_string(heads_) +
                 ", conv_k=" + std::to_string(K) + ")");
    }
    return true;
}

}  // namespace forge
