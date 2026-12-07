#include "forge/engines/qwen4exp_engine.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

#include "forge/inference/tensor_device_utils.h"
#include "forge/fp16_compat.h"
#include "forge/logger.h"
#include "forge/quant_traits.h"
#include "forge/operator_activation.h"
#include "forge/operator_elementwise.h"
#include "forge/operator_matmul.h"
#include "forge/operator_norm.h"
#include "forge/operators.h"
#include "forge/perf_profiler.h"

namespace forge {

namespace {

// 3-D expert tensor [n_expert, rows, cols] -> 2-D [rows, cols] view of expert e.
// Built with from_buffer so the downstream matmul sees a plain contiguous view
// (Tensor::slice metadata pushes some kernels onto a slow path).
TensorPtr expert_view_2d(const TensorPtr& w3d, int e) {
    if (!w3d) return nullptr;
    const auto& shp = w3d->shape();
    if (shp.size() < 3) return w3d;
    if (e < 0 || e >= shp[0]) return nullptr;
    auto slice = w3d->slice(0, e, e + 1);
    return std::make_shared<Tensor>(Tensor::from_buffer(
        slice.data(), w3d->dtype(), std::vector<int64_t>{shp[1], shp[2]}, w3d->device(),
        /*own=*/false));
}

// CPU M=1 gate+up fusion. Returns nullptr when the dtype has no fused API or
// when the per-dtype A/B opt-out is set; callers fall back to separate GEMVs.
TensorPtr fused_expert_gate_up(const TensorPtr& token, const TensorPtr& gate_w,
                               const TensorPtr& up_w) {
    if (!gate_w || !up_w || gate_w->dtype() != up_w->dtype()) return nullptr;
    if (token->device() != DeviceType::CPU || token->shape()[0] != 1) return nullptr;
    auto disabled = [](const char* name) { return std::getenv(name) != nullptr; };
    switch (gate_w->dtype()) {
        case DataType::IQ3_S:
            if (!disabled("FORGE_NO_IQ3S_MOE_FUSED"))
                return ops::matmul_transB_fused_ffn_up_iq3_s(token, gate_w, up_w);
            break;
        case DataType::IQ2_S:
            if (!disabled("FORGE_NO_IQ2S_MOE_FUSED"))
                return ops::matmul_transB_fused_ffn_up_iq2_s(token, gate_w, up_w);
            break;
        case DataType::IQ2_XS:
            if (!disabled("FORGE_NO_IQ2XS_MOE_FUSED"))
                return ops::matmul_transB_fused_ffn_up_iq2_xs(token, gate_w, up_w);
            break;
        case DataType::IQ2_XXS:
            if (!disabled("FORGE_NO_IQ2XXS_MOE_FUSED"))
                return ops::matmul_transB_fused_ffn_up_iq2_xxs(token, gate_w, up_w);
            break;
        case DataType::IQ4_XS:
            if (!disabled("FORGE_NO_IQ4XS_MOE_FUSED"))
                return ops::matmul_transB_fused_ffn_up_iq4_xs(token, gate_w, up_w);
            break;
        default:
            break;
    }
    return nullptr;
}

}  // namespace

Qwen4ExpEngine::Qwen4ExpEngine(Model& model, InferenceContext& ctx)
    : Qwen35Engine(model, ctx) {
    q4_cfg_ = &model.config();
    std::fprintf(stderr,
                 "[Qwen4Exp] engine init: layers=%d hidden=%d hc=%d low_rank=%d "
                 "experts=%d/%d indexer=%dx%d\n",
                 q4_cfg_->num_layers, q4_cfg_->hidden_dim, q4_cfg_->hc_count,
                 q4_cfg_->hc_low_rank, q4_cfg_->n_expert_used, q4_cfg_->n_expert,
                 q4_cfg_->indexer_head_count, q4_cfg_->indexer_key_length);
}

void Qwen4ExpEngine::reset() {
    Qwen35Engine::reset();
    streams_.reset();
    token_hist_.clear();
}

void Qwen4ExpEngine::init_streams(const TensorPtr& hidden) {
    const int seq = static_cast<int>(hidden->shape()[0]);
    const int H = static_cast<int>(hidden->shape()[1]);
    const int S = q4_cfg_->hc_count > 0 ? q4_cfg_->hc_count : 4;

    auto h_cpu = ensure_cpu(hidden);
    auto out = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{seq, S * H},
                                        DeviceType::CPU);
    const float* src = static_cast<const float*>(h_cpu->data());
    float* dst = static_cast<float*>(out->data());
    for (int r = 0; r < seq; ++r) {
        for (int s = 0; s < S; ++s) {
            std::memcpy(dst + static_cast<size_t>(r) * S * H + static_cast<size_t>(s) * H,
                        src + static_cast<size_t>(r) * H, sizeof(float) * H);
        }
    }
    streams_ = restore_device(out, hidden->device());
}

// Helpers mirroring llama.cpp's qwen4exp hyper-connection graph.
static inline float hc_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
static inline float hc_silu(float x) { return x / (1.0f + std::exp(-x)); }

// Grouped RMSNorm: reduce over one stream, then scale every stream with a
// flattened [S,H] gamma. The converter folds the gamma to (1 + w).
static TensorPtr grouped_hc_norm(const TensorPtr& streams, const TensorPtr& gamma, int H, int S,
                                 float eps) {
    auto x = ensure_cpu(streams);
    const int seq = static_cast<int>(x->shape()[0]);
    auto out = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{seq, S * H},
                                        DeviceType::CPU);
    const float* xp = static_cast<const float*>(x->data());
    float* yp = static_cast<float*>(out->data());
    const float* gp = nullptr;
    if (gamma) gp = static_cast<const float*>(ensure_cpu(gamma)->data());

    for (int r = 0; r < seq; ++r) {
        for (int s = 0; s < S; ++s) {
            const size_t xo = static_cast<size_t>(r) * S * H + static_cast<size_t>(s) * H;
            double ss = 0.0;
            for (int i = 0; i < H; ++i) ss += static_cast<double>(xp[xo + i]) * xp[xo + i];
            const float scale = 1.0f / std::sqrt(static_cast<float>(ss / H) + eps);
            for (int i = 0; i < H; ++i) {
                const float g = gp ? gp[static_cast<size_t>(s) * H + i] : 1.0f;
                yp[xo + i] = xp[xo + i] * scale * g;
            }
        }
    }
    return out;
}

// hc_pre: lo = silu(down(xn)/S); gate = up(lo); inject = down_inject(xn)[S:]/S;
//         branch = mean_s(xn * sigmoid(gate)).
bool Qwen4ExpEngine::hc_pre(const TensorPtr& streams, const LayerWeights& lw, const char* tag,
                            const LayerExecutionContext& lctx, TensorPtr* branch,
                            TensorPtr* code) {
    const auto& cfg = *q4_cfg_;
    const std::string prefix = std::string("hc_") + tag + "_";
    TensorPtr norm = lw.get(prefix + "norm");
    TensorPtr down = lw.get(prefix + "down_inject");
    TensorPtr up = lw.get(prefix + "up");
    if (!norm || !down || !up) return false;

    const int H = cfg.hidden_dim;
    const int S = cfg.hc_count > 0 ? cfg.hc_count : 4;
    const int seq = static_cast<int>(streams->shape()[0]);
    const int total = static_cast<int>(down->shape()[0]);
    const int low = total > S ? total - S : cfg.hc_low_rank;
    if (low <= 0 || total != low + S) return false;

    auto n = grouped_hc_norm(streams, norm, H, S, cfg.rms_norm_eps);
    auto comp = ops::matmul_transB(n, ensure_cpu(down));
    if (!comp) return false;
    auto comp_cpu = ensure_cpu(comp);
    const float* cp = static_cast<const float*>(comp_cpu->data());
    const float* np = static_cast<const float*>(n->data());

    const float scale = 1.0f / static_cast<float>(S);
    auto lo_cpu = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{seq, low},
                                           DeviceType::CPU);
    auto inject_cpu = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{seq, S},
                                               DeviceType::CPU);
    float* lp = static_cast<float*>(lo_cpu->data());
    float* ip = static_cast<float*>(inject_cpu->data());
    for (int r = 0; r < seq; ++r) {
        const float* row = cp + static_cast<size_t>(r) * total;
        for (int j = 0; j < low; ++j)
            lp[static_cast<size_t>(r) * low + j] = hc_silu(row[j] * scale);
        for (int s = 0; s < S; ++s)
            ip[static_cast<size_t>(r) * S + s] = row[low + s] * scale;
    }

    auto gate = ops::matmul_transB(lo_cpu, ensure_cpu(up));
    if (!gate) return false;
    auto gate_cpu = ensure_cpu(gate);
    const float* gp = static_cast<const float*>(gate_cpu->data());

    auto branch_cpu = std::make_shared<Tensor>(DataType::FP32,
                                               std::vector<int64_t>{seq, H}, DeviceType::CPU);
    float* bp = static_cast<float*>(branch_cpu->data());
    std::fill_n(bp, static_cast<size_t>(seq) * H, 0.0f);
    for (int r = 0; r < seq; ++r) {
        float* out_row = bp + static_cast<size_t>(r) * H;
        for (int s = 0; s < S; ++s) {
            const size_t off = static_cast<size_t>(r) * S * H + static_cast<size_t>(s) * H;
            for (int i = 0; i < H; ++i)
                out_row[i] += np[off + i] * hc_sigmoid(gp[off + i]);
        }
        for (int i = 0; i < H; ++i) out_row[i] *= scale;
    }

    *branch = restore_device(branch_cpu, lctx.device);
    *code = restore_device(inject_cpu, lctx.device);
    return true;
}

// hc_post: streams[s] += 2*sigmoid(inject[:,s]) * sub_out
bool Qwen4ExpEngine::hc_post(const TensorPtr& sub_out, const TensorPtr& code,
                             const LayerWeights& lw, const char* tag, DeviceTarget dev) {
    (void)lw;
    (void)tag;
    const auto& cfg = *q4_cfg_;
    const int H = cfg.hidden_dim;
    const int S = cfg.hc_count > 0 ? cfg.hc_count : 4;
    const int seq = static_cast<int>(sub_out->shape()[0]);

    auto ic = ensure_cpu(code);
    auto sc = ensure_cpu(streams_);
    auto oc = ensure_cpu(sub_out);
    const float* ip = static_cast<const float*>(ic->data());
    const float* sp = static_cast<const float*>(sc->data());
    const float* op = static_cast<const float*>(oc->data());

    auto next = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{seq, S * H},
                                         DeviceType::CPU);
    float* np = static_cast<float*>(next->data());
    for (int r = 0; r < seq; ++r) {
        const float* o_row = op + static_cast<size_t>(r) * H;
        for (int s = 0; s < S; ++s) {
            const size_t off = static_cast<size_t>(r) * S * H + static_cast<size_t>(s) * H;
            const float w = 2.0f * hc_sigmoid(ip[static_cast<size_t>(r) * S + s]);
            for (int i = 0; i < H; ++i) np[off + i] = sp[off + i] + w * o_row[i];
        }
    }
    streams_ = restore_device(next, dev);
    return true;
}

TensorPtr Qwen4ExpEngine::collapse_streams(const TensorPtr& streams, DeviceTarget dev) {
    const auto& cfg = *q4_cfg_;
    const int H = cfg.hidden_dim;
    const int S = cfg.hc_count > 0 ? cfg.hc_count : 4;
    const int seq = static_cast<int>(streams->shape()[0]);

    auto norm = model_.weights().get("output_hc_norm");
    auto down = model_.weights().get("output_hc_down");
    auto up = model_.weights().get("output_hc_up");

    auto out = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{seq, H},
                                        DeviceType::CPU);
    float* op = static_cast<float*>(out->data());
    const float scale = 1.0f / static_cast<float>(S);

    if (!norm || !down || !up) {
        auto sc = ensure_cpu(streams);
        const float* sp = static_cast<const float*>(sc->data());
        for (int r = 0; r < seq; ++r)
            for (int s = 0; s < S; ++s) {
                const size_t off = static_cast<size_t>(r) * S * H + static_cast<size_t>(s) * H;
                for (int i = 0; i < H; ++i) op[r * H + i] += sp[off + i] * scale;
            }
        return restore_device(out, dev);
    }

    auto n = grouped_hc_norm(streams, norm, H, S, cfg.rms_norm_eps);
    auto z = ops::matmul_transB(n, ensure_cpu(down));
    if (!z) return restore_device(out, dev);
    auto z_cpu = ensure_cpu(z);
    const int low = static_cast<int>(z_cpu->shape()[1]);
    const float* zp = static_cast<const float*>(z_cpu->data());
    auto lo = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{seq, low},
                                       DeviceType::CPU);
    float* lp = static_cast<float*>(lo->data());
    for (size_t i = 0; i < static_cast<size_t>(seq) * low; ++i)
        lp[i] = hc_silu(zp[i] * scale);

    auto gate = ops::matmul_transB(lo, ensure_cpu(up));
    if (!gate) return restore_device(out, dev);
    auto gate_cpu = ensure_cpu(gate);
    const float* np = static_cast<const float*>(n->data());
    const float* gp = static_cast<const float*>(gate_cpu->data());
    for (int r = 0; r < seq; ++r)
        for (int s = 0; s < S; ++s) {
            const size_t off = static_cast<size_t>(r) * S * H + static_cast<size_t>(s) * H;
            for (int i = 0; i < H; ++i)
                op[r * H + i] += np[off + i] * hc_sigmoid(gp[off + i]) * scale;
        }
    return restore_device(out, dev);
}

TensorPtr Qwen4ExpEngine::apply_moe(const TensorPtr& x, const LayerWeights& lw,
                                    const LayerExecutionContext& lctx) {
    const auto& cfg = *q4_cfg_;
    auto gate_inp = lw.ffn_gate_inp();
    auto gate_exps = lw.ffn_gate_exps();
    auto up_exps = lw.ffn_up_exps();
    auto down_exps = lw.ffn_down_exps();
    if (!gate_inp || !gate_exps || !up_exps || !down_exps) return nullptr;

    const int H = cfg.hidden_dim;
    const int seq = static_cast<int>(x->shape()[0]);
    const int n_expert = cfg.n_expert > 0 ? cfg.n_expert : static_cast<int>(gate_inp->shape()[0]);
    const int k = cfg.n_expert_used > 0 ? cfg.n_expert_used : 1;
    const DeviceType dev = x->device();

    auto logits = ops::matmul_transB(x, gate_inp);  // [seq, n_expert]
    if (!logits) return nullptr;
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
        for (int e = 0; e < n_expert; ++e) probs[e] *= inv;

        std::iota(indices.begin(), indices.end(), 0);
        std::partial_sort(indices.begin(), indices.begin() + k, indices.end(),
                          [&](int a, int b) { return probs[a] > probs[b]; });
        float topk_sum = 0.0f;
        for (int j = 0; j < k; ++j) topk_sum += probs[indices[j]];
        const float norm = topk_sum > 0.0f ? 1.0f / topk_sum : 0.0f;

        std::vector<int> active(indices.begin(), indices.begin() + k);
        sync_experts_resident(lctx.layer_idx, active);

        // [1, H] zero-copy view of this token's row.
        auto token = std::make_shared<Tensor>(Tensor::from_buffer(
            static_cast<uint8_t*>(x->data()) + static_cast<size_t>(s) * H * sizeof(float),
            DataType::FP32, std::vector<int64_t>{1, H}, dev, /*own=*/false));

        float* out_row = acc.data() + static_cast<size_t>(s) * H;
        for (int j = 0; j < k; ++j) {
            const int e = indices[j];
            const float w = probs[e] * norm;
            auto gate_w = expert_view_2d(gate_exps, e);
            auto up_w = expert_view_2d(up_exps, e);
            TensorPtr gu = fused_expert_gate_up(token, gate_w, up_w);
            if (!gu) {
                auto g = ops::matmul_transB(token, gate_w);
                auto u = ops::matmul_transB(token, up_w);
                if (!g || !u) continue;
                gu = ops::silu_multiply(g, u);
            }
            auto y = ops::matmul_transB(gu, expert_view_2d(down_exps, e));
            if (!y) continue;
            auto y_cpu = ensure_cpu(y);
            const float* yp = static_cast<const float*>(y_cpu->data());
            for (int i = 0; i < H; ++i) out_row[i] += w * yp[i];
        }
    }

    // Shared expert (SiLU FFN) with its per-token sigmoid input gate.
    if (lw.ffn_gate_shexp() && lw.ffn_up_shexp() && lw.ffn_down_shexp()) {
        auto sg = ops::matmul_transB(x, lw.ffn_gate_shexp());
        auto su = ops::matmul_transB(x, lw.ffn_up_shexp());
        if (sg && su) {
            auto sgu = ops::silu_multiply(sg, su);
            auto shared = ops::matmul_transB(sgu, lw.ffn_down_shexp());
            if (shared) {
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
                    float* out_row = acc.data() + static_cast<size_t>(s) * H;
                    const float* sh_row = shp + static_cast<size_t>(s) * H;
                    for (int i = 0; i < H; ++i) out_row[i] += scale * sh_row[i];
                }
            }
        }
    }

    auto out = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{seq, H},
                                        DeviceType::CPU);
    std::memcpy(out->data(), acc.data(), acc.size() * sizeof(float));
    return restore_device(out, dev);
}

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
TensorPtr Qwen4ExpEngine::to_fp32_cpu(const TensorPtr& t) {
    if (!t) return nullptr;
    if (t->device() != DeviceType::CPU) {
        auto cpu = std::make_shared<Tensor>(t->dtype(), t->shape(), DeviceType::CPU);
        cpu->copy_from(*t);
        return to_fp32_cpu(cpu);
    }
    if (t->dtype() == DataType::FP32) return t;

    const int64_t numel = t->numel();
    auto out = std::make_shared<Tensor>(DataType::FP32, t->shape(), DeviceType::CPU);
    float* dst = static_cast<float*>(out->data());
    if (t->dtype() == DataType::BF16 || t->dtype() == DataType::FP16) {
        const uint16_t* src = static_cast<const uint16_t*>(t->data());
        if (t->dtype() == DataType::BF16) {
            for (int64_t i = 0; i < numel; ++i) {
                uint32_t bits = static_cast<uint32_t>(src[i]) << 16;
                std::memcpy(dst + i, &bits, sizeof(float));
            }
        } else {
            for (int64_t i = 0; i < numel; ++i)
                dst[i] = fp16_detail::float_from_bits(fp16_detail::half_to_float_bits(src[i]));
        }
        return out;
    }
    auto dequant_fn = get_dequant_row_fn(t->dtype());
    if (!dequant_fn) return nullptr;
    const int64_t rows = t->ndim() >= 2 ? t->shape()[0] : 1;
    const int64_t row_len = rows > 0 ? numel / rows : numel;
    const uint8_t* q = static_cast<const uint8_t*>(t->data());
    for (int64_t r = 0; r < rows; ++r)
        dequant_fn(q, dst + r * row_len, static_cast<int>(row_len), static_cast<int>(r));
    return out;
}

bool Qwen4ExpEngine::ple_weights_ready(const LayerWeights& lw) {
    if (ple_ready_) return true;
    if (ple_disabled_) return false;

    const auto& cfg = *q4_cfg_;
    if (cfg.ple_layers.empty() || cfg.ple_head_offsets.empty() ||
        cfg.ple_head_offsets.size() != cfg.ple_head_vocab_sizes.size()) {
        ple_disabled_ = true;
        LOG_WARN("qwen4exp PLE: hash metadata incomplete; PLE disabled");
        return false;
    }

    ple_table_ = model_.weights().get("ple_table");
    auto key = lw.get("ple_key");
    auto value = lw.get("ple_value");
    auto conv = lw.get("ple_conv1d");
    auto nconv = lw.get("ple_norm_conv");
    auto nkey = lw.get("ple_norm_key");
    auto nquery = lw.get("ple_norm_query");
    if (!ple_table_ || !key || !value || !conv || !nconv || !nkey || !nquery) {
        ple_disabled_ = true;
        LOG_WARN("qwen4exp PLE: weights missing (is the ngram split shard present?); "
                 "PLE disabled");
        return false;
    }
    if (ple_table_->ndim() != 2) {
        ple_disabled_ = true;
        LOG_WARN("qwen4exp PLE: per_layer_token_embd is not 2-D; PLE disabled");
        return false;
    }

    ple_dim_ = static_cast<int>(ple_table_->shape()[1]);
    ple_heads_ = static_cast<int>(cfg.ple_head_offsets.size());
    int64_t needed_rows = 0;
    for (size_t h = 0; h < cfg.ple_head_offsets.size(); ++h)
        needed_rows = std::max(needed_rows, cfg.ple_head_offsets[h] + cfg.ple_head_vocab_sizes[h]);
    if (needed_rows > ple_table_->shape()[0]) {
        ple_disabled_ = true;
        LOG_WARN("qwen4exp PLE: table has " + std::to_string(ple_table_->shape()[0]) +
                 " rows but hash metadata needs " + std::to_string(needed_rows) +
                 "; PLE disabled");
        return false;
    }

    ple_key_ = to_fp32_cpu(key);
    ple_value_ = to_fp32_cpu(value);
    ple_conv1d_ = to_fp32_cpu(conv);
    ple_norm_conv_ = to_fp32_cpu(nconv);
    ple_norm_key_ = to_fp32_cpu(nkey);
    ple_norm_query_ = to_fp32_cpu(nquery);
    if (!ple_key_ || !ple_value_ || !ple_conv1d_ || !ple_norm_conv_ || !ple_norm_key_ ||
        !ple_norm_query_) {
        ple_disabled_ = true;
        LOG_WARN("qwen4exp PLE: failed to materialize FP32 PLE weights; PLE disabled");
        return false;
    }

    ple_pad_id_ = cfg.ple_eos_token_id >= 0 ? cfg.ple_eos_token_id : 0;
    ple_ready_ = true;
    LOG_INFO("qwen4exp PLE enabled: table=[" + std::to_string(ple_table_->shape()[0]) + "," +
             std::to_string(ple_dim_) + "] " + dtype_name(ple_table_->dtype()) +
             " heads=" + std::to_string(ple_heads_) + " layers=" +
             std::to_string(cfg.ple_layers.size()));
    return true;
}

void Qwen4ExpEngine::record_tokens(const LayerExecutionContext& lctx) {
    const auto& req = lctx.request;
    if (req.batch != nullptr || !req.input_ids) return;
    auto ids = ensure_cpu(req.input_ids);
    if (!ids || ids->numel() <= 0) return;

    const int64_t start = req.start_pos;
    auto& hist = token_hist_[req.seq_id];
    if (start == 0) hist.clear();
    if (static_cast<int64_t>(hist.size()) > start) hist.resize(static_cast<size_t>(start));
    if (static_cast<int64_t>(hist.size()) < start)
        hist.resize(static_cast<size_t>(start), ple_pad_id_);

    const int64_t n = std::min<int64_t>(req.n_tokens, ids->numel());
    if (ids->dtype() == DataType::INT32) {
        const int32_t* p = static_cast<const int32_t*>(ids->data());
        for (int64_t i = 0; i < n; ++i) hist.push_back(p[i]);
    } else if (ids->dtype() == DataType::FP32) {
        const float* p = static_cast<const float*>(ids->data());
        for (int64_t i = 0; i < n; ++i) hist.push_back(static_cast<int32_t>(p[i]));
    }
}

bool Qwen4ExpEngine::build_ngram_feature(const ForwardRequest& req,
                                         std::vector<float>* feat) {
    auto it = token_hist_.find(req.seq_id);
    if (it == token_hist_.end()) return false;
    const auto& hist = it->second;
    const int64_t start = req.start_pos;
    const int64_t n = req.n_tokens;
    if (start < 0 || start + n > static_cast<int64_t>(hist.size())) return false;

    const auto dequant_fn = get_dequant_row_fn(ple_table_->dtype());
    if (!dequant_fn) return false;
    const uint8_t* table = static_cast<const uint8_t*>(ple_table_->data());
    const int64_t row_bytes = compute_quantized_bytes(ple_dim_, ple_table_->dtype());
    if (row_bytes <= 0) return false;

    const auto& cfg = *q4_cfg_;
    const int half = ple_heads_ / 2;  // first half bigram, second half trigram
    const uint64_t m0 = static_cast<uint64_t>(cfg.ple_layer_multipliers.size() > 0
                                                  ? cfg.ple_layer_multipliers[0]
                                                  : 1);
    const uint64_t m1 = static_cast<uint64_t>(cfg.ple_layer_multipliers.size() > 1
                                                  ? cfg.ple_layer_multipliers[1]
                                                  : 1);
    const uint64_t m2 = static_cast<uint64_t>(cfg.ple_layer_multipliers.size() > 2
                                                  ? cfg.ple_layer_multipliers[2]
                                                  : 1);

    feat->assign(static_cast<size_t>(n) * ple_heads_ * ple_dim_, 0.0f);
    for (int64_t t = 0; t < n; ++t) {
        const int64_t pos = start + t;
        const uint64_t id = static_cast<uint64_t>(hist[pos]);
        const uint64_t prev1 =
            static_cast<uint64_t>(pos >= 1 ? hist[pos - 1] : ple_pad_id_);
        const uint64_t prev2 =
            static_cast<uint64_t>(pos >= 2 ? hist[pos - 2] : ple_pad_id_);
        for (int h = 0; h < ple_heads_; ++h) {
            uint64_t hash = id * m0;
            hash ^= prev1 * m1;
            if (h >= half) hash ^= prev2 * m2;
            const uint64_t vocab = static_cast<uint64_t>(cfg.ple_head_vocab_sizes[h]);
            if (vocab == 0) continue;
            const uint64_t bucket = hash % vocab;
            const int64_t row = cfg.ple_head_offsets[h] + static_cast<int64_t>(bucket);
            float* dst = feat->data() + (t * ple_heads_ + h) * ple_dim_;
            dequant_fn(table + row * row_bytes, dst, ple_dim_, 0);
        }
    }
    return true;
}

bool Qwen4ExpEngine::apply_ple(const LayerExecutionContext& lctx) {
    // A/B escape hatch: FORGE_NO_PLE=1 disables the inferred PLE injection so
    // the trunk can be validated independently.
    static const bool disabled_by_env = std::getenv("FORGE_NO_PLE") != nullptr;
    if (disabled_by_env) return false;
    const auto& cfg = *q4_cfg_;
    if (!ple_weights_ready(lctx.weights)) return false;

    record_tokens(lctx);
    std::vector<float> feature;
    if (!build_ngram_feature(lctx.request, &feature)) return false;

    const int seq = lctx.seq_len();
    const int H = cfg.hidden_dim;
    const int S = cfg.hc_count > 0 ? cfg.hc_count : 4;
    const int D = ple_heads_ * ple_dim_;
    if (D != H) {
        LOG_WARN("qwen4exp PLE: feature width " + std::to_string(D) +
                 " != hidden " + std::to_string(H) + "; skipping PLE");
        return false;
    }

    auto feat = std::make_shared<Tensor>(DataType::FP32,
                                         std::vector<int64_t>{seq, D}, DeviceType::CPU);
    std::memcpy(feat->data(), feature.data(), feature.size() * sizeof(float));

    auto key = ops::matmul_transB(feat, ple_key_);    // [seq, S*H]
    auto value = ops::matmul_transB(feat, ple_value_);  // [seq, H]
    if (!key || !value) return false;
    auto streams_cpu = ensure_cpu(streams_);
    if (!streams_cpu || streams_cpu->shape()[0] != seq) return false;

    const int C = S * H;
    // Both PLE norms are grouped over one hc stream (not the whole [S,H] row).
    auto key_n = grouped_hc_norm(key, ple_norm_key_, H, S, cfg.rms_norm_eps);
    auto query_n = grouped_hc_norm(streams_cpu, ple_norm_query_, H, S, cfg.rms_norm_eps);
    const float* kp = static_cast<const float*>(key_n->data());
    const float* qp = static_cast<const float*>(query_n->data());
    const float* vp = static_cast<const float*>(value->data());
    const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(H));

    auto gated = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{seq, C},
                                          DeviceType::CPU);
    float* gated_p = static_cast<float*>(gated->data());
    for (int t = 0; t < seq; ++t)
        for (int s = 0; s < S; ++s) {
            const size_t off = static_cast<size_t>(t) * C + static_cast<size_t>(s) * H;
            double dot = 0.0;
            for (int i = 0; i < H; ++i) dot += static_cast<double>(qp[off + i]) * kp[off + i];
            const float sgn_dot = static_cast<float>(dot) * inv_sqrt_h;
            const float mag = std::sqrt(std::max(std::fabs(sgn_dot), 1e-6f));
            const float gate = 1.0f / (1.0f + std::exp(-(sgn_dot >= 0.0f ? mag : -mag)));
            const float* v_row = vp + static_cast<size_t>(t) * H;
            for (int i = 0; i < H; ++i) gated_p[off + i] = v_row[i] * gate;
        }

    // Depthwise causal conv, dilated by ngram_size: out[t,c] = sum_j w[c,j]*x[t-(K-1-j)*d,c].
    const int K = cfg.ple_conv_kernel > 0 ? cfg.ple_conv_kernel : 4;
    const int dil = cfg.ple_ngram_size > 0 ? cfg.ple_ngram_size : 3;
    if (ple_conv1d_->numel() != static_cast<int64_t>(C) * K) {
        LOG_WARN("qwen4exp PLE: ple_conv1d shape mismatch; skipping PLE");
        return false;
    }
    auto norm_gated = grouped_hc_norm(gated, ple_norm_conv_, H, S, cfg.rms_norm_eps);
    auto conv_out = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{seq, C},
                                             DeviceType::CPU);
    const float* np = static_cast<const float*>(norm_gated->data());
    const float* w = static_cast<const float*>(ple_conv1d_->data());
    float* y = static_cast<float*>(conv_out->data());
    for (int t = 0; t < seq; ++t)
        for (int c = 0; c < C; ++c) {
            float acc = 0.0f;
            for (int j = 0; j < K; ++j) {
                const int src = t - (K - 1 - j) * dil;
                if (src >= 0) acc += w[static_cast<size_t>(c) * K + j] *
                                     np[static_cast<size_t>(src) * C + c];
            }
            y[static_cast<size_t>(t) * C + c] = hc_silu(acc);
        }

    float* sp = static_cast<float*>(streams_cpu->data());
    const float* cp = static_cast<const float*>(conv_out->data());
    for (size_t i = 0; i < static_cast<size_t>(seq) * C; ++i)
        sp[i] += gated_p[i] + cp[i];

    streams_ = restore_device(streams_cpu, lctx.device);
    if (!ple_applied_) {
        ple_applied_ = true;
        LOG_INFO("qwen4exp PLE: applied at layer " + std::to_string(lctx.layer_idx) +
                 " (seq=" + std::to_string(seq) + ", heads=" + std::to_string(ple_heads_) +
                 ", conv_k=" + std::to_string(K) + ")");
    }
    return true;
}

TensorPtr Qwen4ExpEngine::forward_layer(const TensorPtr& hidden,
                                        const LayerExecutionContext& lctx) {
    const auto& cfg = *q4_cfg_;
    const int i = lctx.layer_idx;
    const auto& lw = lctx.weights;

    // A/B escape hatch: keep qwen4exp attention/MoE weights but replace the
    // reconstructed 4-stream mHC residual with an ordinary single-stream one.
    static const bool mhc_disabled_by_env = std::getenv("FORGE_NO_MHC") != nullptr;
    if (mhc_disabled_by_env) {
        TensorPtr attn_out;
        if (lw.layer_type == LayerType::FullAttention)
            attn_out = full_attention_.attend(hidden, lctx);
        else
            attn_out = linear_attention_.apply(hidden, lctx);
        if (!attn_out) return hidden;
        auto h = ops::add(hidden, attn_out);
        auto ffn_out = apply_moe(h, lw, lctx);
        if (!ffn_out) return h;
        return ops::add(h, ffn_out);
    }

    if (i == 0 || !streams_ || static_cast<int>(streams_->shape()[0]) != lctx.seq_len())
        init_streams(hidden);
    else if (streams_->device() != lctx.device.type)
        streams_ = restore_device(streams_, lctx.device);

    // Per-layer n-gram embedding injection (ple.layers, usually {1}). It folds
    // hashed n-gram information into the residual streams before the layer's
    // attention/FFN sublayers consume them.
    if (std::find(q4_cfg_->ple_layers.begin(), q4_cfg_->ple_layers.end(), i) !=
        q4_cfg_->ple_layers.end()) {
        apply_ple(lctx);
    }

    TensorPtr branch, code;
    if (!hc_pre(streams_, lw, "attn", lctx, &branch, &code)) {
        // No mHC weights (e.g. an MTP/aux block): plain single-stream layer.
        return Qwen35Engine::forward_layer(hidden, lctx);
    }

    TensorPtr attn_out;
    if (lw.layer_type == LayerType::FullAttention) {
        attn_out = full_attention_.attend(branch, lctx);
    } else {
        attn_out = linear_attention_.apply(branch, lctx);
    }
    if (!attn_out) return hidden;
    hc_post(attn_out, code, lw, "attn", lctx.device);

    if (!hc_pre(streams_, lw, "ffn", lctx, &branch, &code)) return hidden;
    TensorPtr ffn_out = apply_moe(branch, lw, lctx);
    if (ffn_out) hc_post(ffn_out, code, lw, "ffn", lctx.device);

    if (i == cfg.num_layers - 1) {
        TensorPtr out = collapse_streams(streams_, lctx.device);
        streams_.reset();
        return out;
    }
    // Intermediate layers keep the streams as engine state; the return value is
    // only forwarded to the next layer, which ignores it (hidden_ is unused).
    return hidden;
}

}  // namespace forge
