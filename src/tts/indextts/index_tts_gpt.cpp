#include "forge/tts/indextts/index_tts_gpt.h"

#include <cmath>
#include <cstring>
#include <limits>

#include "forge/operator_activation.h"
#include "forge/operator_attention.h"
#include "forge/operator_elementwise.h"
#include "forge/operator_matmul.h"
#include "forge/operator_norm.h"
#include "forge/tts/common/nn_utils.h"

#ifdef USE_CUDA
#    include <cuda_runtime.h>

#    include "forge/cuda_kernels.h"
#    include "forge/tts/common/compute_backend.h"
#endif

namespace forge {
namespace tts {
namespace indextts {

namespace {

TensorPtr make_f32(const std::vector<int64_t>& shape, std::vector<float>&& data) {
    auto t = std::make_shared<Tensor>(DataType::FP32, shape, DeviceType::CPU);
    std::memcpy(t->data(), data.data(), data.size() * sizeof(float));
    return t;
}

TensorPtr load_weight_f32(GgufModel& gguf, const std::string& name, int64_t rows, int64_t cols,
                          std::string* err) {
    auto t = gguf.get_tensor(name, DeviceType::CPU);
    if (!t || t->shape().size() != 2 || t->shape()[0] != rows || t->shape()[1] != cols) {
        if (err)
            *err = "missing/shape-mismatch 2D tensor: " + name;
        return nullptr;
    }
    if (t->dtype() == DataType::FP32)
        return t;
    // Any quantized dtype (Q8_0 etc.) goes through the shared dequantizer.
    std::vector<float> v = forge::tts::load_weight_f32(t);
    if (v.empty()) {
        if (err)
            *err = "unsupported weight dtype for " + name;
        return nullptr;
    }
    return make_f32(std::vector<int64_t>{rows, cols}, std::move(v));
}

TensorPtr load_vector_f32(GgufModel& gguf, const std::string& name, int64_t n, std::string* err) {
    auto t = gguf.get_tensor(name, DeviceType::CPU);
    if (!t || t->shape().size() != 1 || t->shape()[0] != n || t->dtype() != DataType::FP32) {
        if (err)
            *err = "missing/invalid FP32 vector: " + name;
        return nullptr;
    }
    return t;
}

}  // namespace

TensorPtr IndexTtsGpt::load_weight(GgufModel& gguf, const std::string& name, int64_t rows,
                                   int64_t cols, std::string* err) {
    return load_weight_f32(gguf, name, rows, cols, err);
}

TensorPtr IndexTtsGpt::load_vector(GgufModel& gguf, const std::string& name, int64_t n,
                                   std::string* err) {
    return load_vector_f32(gguf, name, n, err);
}

bool IndexTtsGpt::load(GgufModel& gguf, std::string* err, ComputeBackend* backend) {
    const int64_t D = cfg_.dim;
    const int64_t F = 4 * D;
    blocks_.assign(cfg_.layers, {});
    for (int i = 0; i < cfg_.layers; ++i) {
        const std::string p = "gpt.gpt.h." + std::to_string(i) + ".";
        Block& b = blocks_[i];
        if (!(b.ln1_w = load_vector(gguf, p + "ln_1.weight", D, err)))
            return false;
        if (!(b.ln1_b = load_vector(gguf, p + "ln_1.bias", D, err)))
            return false;
        if (!(b.attn_c_attn_w = load_weight(gguf, p + "attn.c_attn.weight", 3 * D, D, err)))
            return false;
        if (!(b.attn_c_attn_b = load_vector(gguf, p + "attn.c_attn.bias", 3 * D, err)))
            return false;
        if (!(b.attn_c_proj_w = load_weight(gguf, p + "attn.c_proj.weight", D, D, err)))
            return false;
        if (!(b.attn_c_proj_b = load_vector(gguf, p + "attn.c_proj.bias", D, err)))
            return false;
        if (!(b.ln2_w = load_vector(gguf, p + "ln_2.weight", D, err)))
            return false;
        if (!(b.ln2_b = load_vector(gguf, p + "ln_2.bias", D, err)))
            return false;
        if (!(b.mlp_c_fc_w = load_weight(gguf, p + "mlp.c_fc.weight", F, D, err)))
            return false;
        if (!(b.mlp_c_fc_b = load_vector(gguf, p + "mlp.c_fc.bias", F, err)))
            return false;
        if (!(b.mlp_c_proj_w = load_weight(gguf, p + "mlp.c_proj.weight", D, F, err)))
            return false;
        if (!(b.mlp_c_proj_b = load_vector(gguf, p + "mlp.c_proj.bias", D, err)))
            return false;
    }
    if (!(ln_f_w_ = load_vector(gguf, "gpt.gpt.ln_f.weight", D, err)))
        return false;
    if (!(ln_f_b_ = load_vector(gguf, "gpt.gpt.ln_f.bias", D, err)))
        return false;
    if (!(mel_head_w_ = load_weight(gguf, "gpt.mel_head.weight", cfg_.num_mel_codes, D, err)))
        return false;
    if (!(mel_head_b_ = load_vector(gguf, "gpt.mel_head.bias", cfg_.num_mel_codes, err)))
        return false;
    k_cache_.assign(cfg_.layers, {});
    v_cache_.assign(cfg_.layers, {});
    cached_len_ = 0;
    loaded_ = true;
#ifdef USE_CUDA
    if (backend && backend->ready()) {
        backend_ = backend;
        gpu_ = gpu_init_weights();
        ok_ = gpu_;
    }
#else
    (void)backend;
#endif
    return true;
}

void IndexTtsGpt::reset_cache() {
    for (auto& k : k_cache_)
        k.clear();
    for (auto& v : v_cache_)
        v.clear();
    cached_len_ = 0;
}

IndexTtsGpt::~IndexTtsGpt() {
#ifdef USE_CUDA
    gpu_free();
#endif
}

#ifdef USE_CUDA

namespace {
// M=1 GEMV per row; prefill rows are few (single sequence), so this keeps the
// kernel set tiny without needing a second GEMM path.
void gpu_linear_rows(float* y, const float* x, int rows, int in, const float* w, int out,
                     const float* b) {
    for (int r = 0; r < rows; ++r)
        ::forge::cuda::launch_gemv_transB(x + static_cast<size_t>(r) * in, w,
                                          y + static_cast<size_t>(r) * out, in, out, 0);
    if (b)
        ::forge::cuda::launch_add_bias_rows_inplace(y, b, rows, out, 0);
}
}  // namespace

bool IndexTtsGpt::gpu_ensure_capacity(int64_t need) {
    if (need <= gcap_)
        return true;
    int64_t cap = gcap_ > 0 ? gcap_ : 256;
    while (cap < need)
        cap *= 2;
    const size_t rowbytes = static_cast<size_t>(cfg_.dim) * sizeof(float);
    std::vector<float*> nk(cfg_.layers, nullptr), nv(cfg_.layers, nullptr);
    bool ok = true;
    for (int i = 0; i < cfg_.layers && ok; ++i) {
        ok = cudaMalloc(&nk[i], static_cast<size_t>(cap) * rowbytes) == cudaSuccess &&
             cudaMalloc(&nv[i], static_cast<size_t>(cap) * rowbytes) == cudaSuccess;
        if (ok && gcap_ > 0 && cached_len_ > 0 && gk_[i] && gv_[i]) {
            const size_t nb = static_cast<size_t>(cached_len_) * rowbytes;
            ok = cudaMemcpy(nk[i], gk_[i], nb, cudaMemcpyDeviceToDevice) == cudaSuccess &&
                 cudaMemcpy(nv[i], gv_[i], nb, cudaMemcpyDeviceToDevice) == cudaSuccess;
        }
    }
    if (!ok) {
        for (int i = 0; i < cfg_.layers; ++i) {
            if (nk[i])
                cudaFree(nk[i]);
            if (nv[i])
                cudaFree(nv[i]);
        }
        return false;
    }
    for (float* p : gk_)
        if (p)
            cudaFree(p);
    for (float* p : gv_)
        if (p)
            cudaFree(p);
    gk_.swap(nk);
    gv_.swap(nv);
    gcap_ = cap;
    return true;
}

bool IndexTtsGpt::gpu_init_weights() {
    auto up = [this](const TensorPtr& t, float** dst) -> bool {
        if (!t || !dst)
            return false;
        *dst = const_cast<float*>(backend_->upload_tensor(t));
        return *dst != nullptr;
    };
    gblk_.assign(cfg_.layers, {});
    for (int i = 0; i < cfg_.layers; ++i) {
        const Block& b = blocks_[i];
        BlockGpu& g = gblk_[i];
        if (!(up(b.ln1_w, &g.ln1_w) && up(b.ln1_b, &g.ln1_b) && up(b.attn_c_attn_w, &g.qkv_w) &&
              up(b.attn_c_attn_b, &g.qkv_b) && up(b.attn_c_proj_w, &g.proj_w) &&
              up(b.attn_c_proj_b, &g.proj_b) && up(b.ln2_w, &g.ln2_w) && up(b.ln2_b, &g.ln2_b) &&
              up(b.mlp_c_fc_w, &g.fc_w) && up(b.mlp_c_fc_b, &g.fc_b) &&
              up(b.mlp_c_proj_w, &g.fcproj_w) && up(b.mlp_c_proj_b, &g.fcproj_b))) {
            gpu_free();
            return false;
        }
    }
    if (!(up(ln_f_w_, &g_lnf_w_) && up(ln_f_b_, &g_lnf_b_) && up(mel_head_w_, &g_head_w_) &&
          up(mel_head_b_, &g_head_b_))) {
        gpu_free();
        return false;
    }
    if (!gpu_ensure_capacity(256)) {
        gpu_free();
        return false;
    }
    return true;
}

void IndexTtsGpt::gpu_free() {
    // Weight device copies are owned by the shared ComputeBackend/GpuGemm
    // registry; KV cache is module-specific and the generic FP32 scratch is
    // released by GpuModule.
    gblk_.clear();
    g_lnf_w_ = g_lnf_b_ = g_head_w_ = g_head_b_ = nullptr;
    for (float* p : gk_)
        if (p)
            cudaFree(p);
    for (float* p : gv_)
        if (p)
            cudaFree(p);
    gk_.clear();
    gv_.clear();
    gcap_ = 0;
    release();
}

TensorPtr IndexTtsGpt::gpu_run(const float* emb_host, int S, bool write_cache) {
    if (!gpu_ || !emb_host || S <= 0)
        return nullptr;
    const int64_t D = cfg_.dim;
    const int64_t hd = D / cfg_.heads;
    const int64_t cb = cached_len_;
    if (!gpu_ensure_capacity(cb + S))
        return nullptr;

    float* gh = buf("h", static_cast<size_t>(S) * D);
    float* ghn = buf("hn", static_cast<size_t>(S) * D);
    float* gqkv = buf("qkv", static_cast<size_t>(S) * 3 * D);
    float* gq = buf("q", static_cast<size_t>(S) * D);
    float* gk = buf("k", static_cast<size_t>(S) * D);
    float* gv = buf("v", static_cast<size_t>(S) * D);
    float* gattn = buf("attn", static_cast<size_t>(S) * D);
    float* gtmp = buf("tmp", static_cast<size_t>(S) * D);
    float* gfc = buf("fc", static_cast<size_t>(S) * 4 * D);
    if (!gh || !ghn || !gqkv || !gq || !gk || !gv || !gattn || !gtmp || !gfc)
        return nullptr;
    if (cudaMemcpy(gh, emb_host, static_cast<size_t>(S) * D * sizeof(float),
                   cudaMemcpyHostToDevice) != cudaSuccess)
        return nullptr;

    const int64_t kv_len = cb + S;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    for (int li = 0; li < cfg_.layers; ++li) {
        const BlockGpu& g = gblk_[li];
        ::forge::cuda::launch_layer_norm(gh, g.ln1_w, g.ln1_b, ghn, S, static_cast<int>(D),
                                         cfg_.layer_norm_eps, 0);
        gpu_linear_rows(gqkv, ghn, S, static_cast<int>(D), g.qkv_w, static_cast<int>(3 * D),
                        g.qkv_b);
        ::forge::cuda::launch_split_fused_qkv(gqkv, gq, gk, gv, S, static_cast<int>(D), 0);
        if (write_cache) {
            cudaMemcpyAsync(gk_[li] + static_cast<size_t>(cb) * D, gk,
                            static_cast<size_t>(S) * D * sizeof(float), cudaMemcpyDeviceToDevice,
                            0);
            cudaMemcpyAsync(gv_[li] + static_cast<size_t>(cb) * D, gv,
                            static_cast<size_t>(S) * D * sizeof(float), cudaMemcpyDeviceToDevice,
                            0);
        }
        if (S == 1) {
            ::forge::cuda::launch_gqa_decode_attention(gq, gk_[li], gv_[li], gattn,
                                                       static_cast<int>(kv_len), cfg_.heads,
                                                       cfg_.heads, static_cast<int>(hd), scale, 0);
        } else {
            ::forge::cuda::launch_fused_flash_attention_gqa_prefill_fp32(
                gq, gk_[li], gv_[li], gattn, S, static_cast<int>(kv_len), cfg_.heads, cfg_.heads,
                static_cast<int>(hd), nullptr, true, 0);
        }
        gpu_linear_rows(gtmp, gattn, S, static_cast<int>(D), g.proj_w, static_cast<int>(D),
                        g.proj_b);
        ::forge::cuda::launch_add_inplace(gh, gtmp, static_cast<int>(static_cast<size_t>(S) * D),
                                          0);

        ::forge::cuda::launch_layer_norm(gh, g.ln2_w, g.ln2_b, ghn, S, static_cast<int>(D),
                                         cfg_.layer_norm_eps, 0);
        gpu_linear_rows(gfc, ghn, S, static_cast<int>(D), g.fc_w, static_cast<int>(4 * D), g.fc_b);
        ::forge::cuda::launch_gelu_tanh(gfc, gfc, static_cast<int>(static_cast<size_t>(S) * 4 * D),
                                        0);
        gpu_linear_rows(gtmp, gfc, S, static_cast<int>(4 * D), g.fcproj_w, static_cast<int>(D),
                        g.fcproj_b);
        ::forge::cuda::launch_add_inplace(gh, gtmp, static_cast<int>(static_cast<size_t>(S) * D),
                                          0);
    }
    cached_len_ = cb + S;

    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{S, D}, DeviceType::CPU);
    if (cudaMemcpy(out->data(), gh, static_cast<size_t>(S) * D * sizeof(float),
                   cudaMemcpyDeviceToHost) != cudaSuccess)
        return nullptr;
    return out;
}

TensorPtr IndexTtsGpt::gpu_project(const TensorPtr& hidden, bool with_head) {
    if (!gpu_ || !hidden)
        return nullptr;
    const int64_t S = hidden->shape()[0];
    const int64_t D = cfg_.dim;
    float* gh = buf("h", static_cast<size_t>(S) * D);
    float* ghn = buf("hn", static_cast<size_t>(S) * D);
    if (!gh || !ghn)
        return nullptr;
    if (cudaMemcpy(gh, hidden->data(), static_cast<size_t>(S) * D * sizeof(float),
                   cudaMemcpyHostToDevice) != cudaSuccess)
        return nullptr;
    ::forge::cuda::launch_layer_norm(gh, g_lnf_w_, g_lnf_b_, ghn, S, static_cast<int>(D),
                                     cfg_.layer_norm_eps, 0);
    if (!with_head) {
        auto out =
            std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{S, D}, DeviceType::CPU);
        if (cudaMemcpy(out->data(), ghn, static_cast<size_t>(S) * D * sizeof(float),
                       cudaMemcpyDeviceToHost) != cudaSuccess)
            return nullptr;
        return out;
    }
    const int64_t V = cfg_.num_mel_codes;
    float* glog = buf("logits", static_cast<size_t>(S) * V);
    if (!glog)
        return nullptr;
    gpu_linear_rows(glog, ghn, S, static_cast<int>(D), g_head_w_, static_cast<int>(V), g_head_b_);
    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{S, V}, DeviceType::CPU);
    if (cudaMemcpy(out->data(), glog, static_cast<size_t>(S) * V * sizeof(float),
                   cudaMemcpyDeviceToHost) != cudaSuccess)
        return nullptr;
    return out;
}

#endif  // USE_CUDA

TensorPtr IndexTtsGpt::block_forward(const TensorPtr& h, int layer, bool write_cache) {
    const Block& blk = blocks_[layer];
    const int64_t D = cfg_.dim;
    const int64_t S = h->shape()[0];
    const int64_t hd = D / cfg_.heads;
    const int64_t cached_before = cached_len_;

    // ---- ln_1 -> fused QKV ----
    auto hn = ops::layer_norm(h, blk.ln1_w, blk.ln1_b, cfg_.layer_norm_eps);
    auto qkv = ops::matmul_transB(hn, blk.attn_c_attn_w, blk.attn_c_attn_b);
    const float* qkvp = static_cast<const float*>(qkv->data());

    // ---- append K/V to cache (row-major [S_total, D], head-interleaved) ----
    if (write_cache) {
        k_cache_[layer].resize(static_cast<size_t>(cached_before + S) * D);
        v_cache_[layer].resize(static_cast<size_t>(cached_before + S) * D);
        for (int64_t s = 0; s < S; ++s) {
            std::memcpy(k_cache_[layer].data() + (cached_before + s) * D, qkvp + s * 3 * D + D,
                        D * sizeof(float));
            std::memcpy(v_cache_[layer].data() + (cached_before + s) * D, qkvp + s * 3 * D + 2 * D,
                        D * sizeof(float));
        }
    }
    if (layer == cfg_.layers - 1)
        cached_len_ = cached_before + S;
    const float* kc = k_cache_[layer].data();
    const float* vc = v_cache_[layer].data();
    const int64_t key_len = cached_before + S;

    // ---- causal attention over the cache (shared GQA operator) ----
    std::vector<float> q_copy(static_cast<size_t>(S) * D);
    for (int64_t s = 0; s < S; ++s)
        std::memcpy(q_copy.data() + s * D, qkvp + s * 3 * D, D * sizeof(float));
    auto q_t = make_f32({S, D}, std::move(q_copy));
    auto k_t = make_f32({key_len, D}, std::vector<float>(kc, kc + key_len * D));
    auto v_t = make_f32({key_len, D}, std::vector<float>(vc, vc + key_len * D));
    auto attn_t = ops::scaled_dot_product_attention_2d_gqa(
        q_t, k_t, v_t, static_cast<int>(S), static_cast<int>(key_len), cfg_.heads, cfg_.heads,
        static_cast<int>(hd), nullptr, true);

    // ---- c_proj + residual ----
    auto proj = ops::matmul_transB(attn_t, blk.attn_c_proj_w, blk.attn_c_proj_b);
    auto h1 = ops::add(h, proj);
    const float* h1p = static_cast<const float*>(h1->data());

    // ---- ln_2 -> c_fc -> gelu_new -> c_proj + residual ----
    auto hn2 = ops::layer_norm(h1, blk.ln2_w, blk.ln2_b, cfg_.layer_norm_eps);
    auto fc = ops::gelu_tanh(ops::matmul_transB(hn2, blk.mlp_c_fc_w, blk.mlp_c_fc_b));
    const int64_t F = fc->shape()[1];
    auto proj2 = ops::matmul_transB(fc, blk.mlp_c_proj_w, blk.mlp_c_proj_b);
    return ops::add(h1, proj2);
}

TensorPtr IndexTtsGpt::forward(const TensorPtr& emb) {
    reset_cache();
    layer_outputs.clear();
#ifdef USE_CUDA
    if (gpu_ && !capture_layers && emb)
        return gpu_run(static_cast<const float*>(emb->data()), static_cast<int>(emb->shape()[0]),
                       /*write_cache=*/true);
#endif
    TensorPtr h = emb;
    for (int i = 0; i < cfg_.layers; ++i) {
        h = block_forward(h, i, /*write_cache=*/true);
        if (capture_layers)
            layer_outputs.push_back(h);
    }
    return h;
}

TensorPtr IndexTtsGpt::forward_step(const TensorPtr& emb) {
#ifdef USE_CUDA
    if (gpu_ && !capture_layers && emb)
        return gpu_run(static_cast<const float*>(emb->data()), 1, /*write_cache=*/true);
#endif
    TensorPtr h = emb;
    for (int i = 0; i < cfg_.layers; ++i) {
        h = block_forward(h, i, /*write_cache=*/true);
        if (capture_layers)
            layer_outputs.push_back(h);
    }
    return h;
}

TensorPtr IndexTtsGpt::final_norm(const TensorPtr& hidden) {
#ifdef USE_CUDA
    if (gpu_)
        return gpu_project(hidden, /*with_head=*/false);
#endif
    return ops::layer_norm(hidden, ln_f_w_, ln_f_b_, cfg_.layer_norm_eps);
}

TensorPtr IndexTtsGpt::logits(const TensorPtr& hidden) {
#ifdef USE_CUDA
    if (gpu_)
        return gpu_project(hidden, /*with_head=*/true);
#endif
    return ops::matmul_transB(final_norm(hidden), mel_head_w_, mel_head_b_);
}

// ============================ IndexTtsGptEmbeddings ============================

bool IndexTtsGptEmbeddings::load(GgufModel& gguf, std::string* err) {
    constexpr int64_t D = 1280;
    if (!(spk_w_ = load_weight_f32(gguf, "gpt.spk_emb_proj.weight", D, 192, err)))
        return false;
    if (!(spk_b_ = load_vector_f32(gguf, "gpt.spk_emb_proj.bias", D, err)))
        return false;
    if (!(text_emb_ = load_weight_f32(gguf, "gpt.text_embedding.weight", 60510, D, err)))
        return false;
    if (!(text_pos_ = load_weight_f32(gguf, "gpt.text_pos_embedding.emb.weight", 602, D, err)))
        return false;
    if (!(lang_emb_ = load_weight_f32(gguf, "gpt.lang_embedding.weight", 107, D, err)))
        return false;
    if (!(mel_emb_ = load_weight_f32(gguf, "gpt.mel_embedding.weight", 8194, D, err)))
        return false;
    if (!(mel_pos_ = load_weight_f32(gguf, "gpt.mel_pos_embedding.emb.weight", 1818, D, err)))
        return false;
    return true;
}

TensorPtr IndexTtsGptEmbeddings::build_prefill(const float* spk_192, const float* emo_vec,
                                               const std::vector<int64_t>& text_tokens,
                                               int64_t lang_row,
                                               const IndexTtsGptConfig& cfg) const {
    constexpr int64_t D = 1280;
    const int64_t Lt = static_cast<int64_t>(text_tokens.size()) + 2;
    const int64_t S = 3 + Lt + 1;

    auto spk_x =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{1, 192}, DeviceType::CPU);
    std::memcpy(spk_x->data(), spk_192, 192 * sizeof(float));
    auto spk_y = ops::matmul_transB(spk_x, spk_w_, spk_b_);  // [1, 1280]

    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{S, D}, DeviceType::CPU);
    float* o = static_cast<float*>(out->data());
    std::memset(o, 0, static_cast<size_t>(S) * D * sizeof(float));

    // conds row 0: spk_emb_proj(spk) + emo_vec; rows 1..2 stay zero
    const float* sy = static_cast<const float*>(spk_y->data());
    for (int64_t d = 0; d < D; ++d)
        o[d] = sy[d] + (emo_vec ? emo_vec[d] : 0.0f);

    // text rows: text_embedding[tok] + text_pos[i] + lang_embedding[lang_row]
    const float* te = static_cast<const float*>(text_emb_->data());
    const float* tp = static_cast<const float*>(text_pos_->data());
    const float* le = static_cast<const float*>(lang_emb_->data()) + lang_row * D;
    const int64_t vocab = text_emb_->shape()[0];
    for (int64_t i = 0; i < Lt; ++i) {
        const int64_t tok = (i == 0)        ? cfg.start_text_token
                            : (i == Lt - 1) ? cfg.stop_text_token
                                            : text_tokens[static_cast<size_t>(i - 1)];
        if (tok < 0 || tok >= vocab)
            return nullptr;
        float* row = o + (3 + i) * D;
        for (int64_t d = 0; d < D; ++d)
            row[d] = te[tok * D + d] + tp[i * D + d] + le[d];
    }

    // mel start row: mel_embedding[start_mel] + mel_pos[0]
    const float* me = static_cast<const float*>(mel_emb_->data()) + cfg.start_mel_token * D;
    const float* mp = static_cast<const float*>(mel_pos_->data());
    float* row = o + (S - 1) * D;
    for (int64_t d = 0; d < D; ++d)
        row[d] = me[d] + mp[d];
    return out;
}

TensorPtr IndexTtsGptEmbeddings::decode_emb(int64_t mel_token, int64_t mel_pos) const {
    constexpr int64_t D = 1280;
    const float* me = static_cast<const float*>(mel_emb_->data()) + mel_token * D;
    const float* mp = static_cast<const float*>(mel_pos_->data()) + mel_pos * D;
    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{1, D}, DeviceType::CPU);
    float* o = static_cast<float*>(out->data());
    for (int64_t d = 0; d < D; ++d)
        o[d] = me[d] + mp[d];
    return out;
}

}  // namespace indextts
}  // namespace tts
}  // namespace forge
