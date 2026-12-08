#include "forge/tts/s2pro/s2pro_backbone_gpu.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#ifdef USE_CUDA
#    include <cuda_runtime.h>

#    include "forge/cuda_kernels.h"
#    include "forge/operator_embedding.h"
#    include "forge/operator_matmul.h"
#    include "forge/tts/s2pro/s2pro_gpu_kernels.h"
#endif

#include "forge/gguf_model.h"
#include "forge/tensor.h"
#include "forge/tts/common/nn_utils.h"

namespace forge {
namespace tts {
namespace s2pro {

namespace {
inline TensorPtr g2(int64_t r, int64_t c) {
    return std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{r, c}, DeviceType::CUDA);
}
inline TensorPtr gi(int64_t n) {
    return std::make_shared<Tensor>(DataType::INT32, std::vector<int64_t>{n}, DeviceType::CUDA);
}
inline TensorPtr gf(int64_t n) {
    return std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{n}, DeviceType::CUDA);
}
}  // namespace

bool S2ProBackboneGPU::load(GgufModel& model, const S2ProConfig& cfg, std::string* err) {
#ifndef USE_CUDA
    if (err)
        *err = "s2pro GPU: not built with CUDA";
    return false;
#else
    model_ = &model;
    cfg_ = &cfg;
    dim_ = cfg.embedding_length;
    vocab_size_ = cfg.vocab_size;
    n_head_ = cfg.head_count;
    n_kv_ = cfg.head_count_kv;
    nb_cb_ = cfg.num_codebooks;
    codebook_size_ = cfg.codebook_size;
    sem_begin_ = cfg.semantic_begin_id;
    sem_end_ = cfg.semantic_end_id;
    rope_base_ = cfg.rope_freq_base;
    eps_ = cfg.rms_norm_eps;
    has_qk_norm_ = cfg.attention_qk_norm;
    scale_cb_ = cfg.scale_codebook_embeddings;
    head_dim_ = n_head_ > 0 ? dim_ / n_head_ : 128;
    {
        auto t = model.get_tensor("layers.0.attention.q_norm.weight");
        if (t)
            head_dim_ = (int)t->numel();
    }
    fast_dim_ = cfg.fast_embedding_length;
    fast_n_head_ = cfg.fast_head_count;
    fast_n_kv_ = cfg.fast_head_count_kv;
    fast_head_dim_ =
        cfg.fast_head_dim > 0 ? cfg.fast_head_dim : (fast_dim_ / std::max(1, fast_n_head_));
    fast_rope_base_ = cfg.fast_rope_freq_base;
    fast_eps_ = cfg.fast_rms_norm_eps;

    auto qw = [&](const std::string& n) { return model.get_tensor(n, DeviceType::CUDA); };
    auto f32w = [&](const std::string& n) -> TensorPtr {
        auto t = model.get_tensor(n, DeviceType::CPU);
        if (!t)
            return nullptr;
        auto f = load_weight_f32(t);
        auto g = gf((int64_t)f.size());
        if (!f.empty())
            cudaMemcpy(g->data(), f.data(), f.size() * sizeof(float), cudaMemcpyHostToDevice);
        return g;
    };
    auto outdim = [&](const TensorPtr& t) -> int { return t ? (int)t->shape()[0] : 0; };

    emb_ = qw("embeddings.weight");
    cb_emb_ = qw("codebook_embeddings.weight");
    final_norm_ = f32w("norm.weight");
    if (!emb_ || !cb_emb_ || !final_norm_) {
        if (err)
            *err = "s2pro GPU: missing embeddings/norm";
        return false;
    }

    for (int il = 0; il < cfg.block_count; ++il) {
        std::string s = "layers." + std::to_string(il);
        LayerW L;
        L.wqkv = qw(s + ".attention.wqkv.weight");
        L.wo = qw(s + ".attention.wo.weight");
        L.w1 = qw(s + ".feed_forward.w1.weight");
        L.w2 = qw(s + ".feed_forward.w2.weight");
        L.w3 = qw(s + ".feed_forward.w3.weight");
        L.attn_norm = f32w(s + ".attention_norm.weight");
        L.ffn_norm = f32w(s + ".ffn_norm.weight");
        if (has_qk_norm_) {
            L.q_norm = f32w(s + ".attention.q_norm.weight");
            L.k_norm = f32w(s + ".attention.k_norm.weight");
        }
        L.ff_dim = outdim(L.w1);
        if (!L.wqkv || !L.wo || !L.w1) {
            if (err)
                *err = "s2pro GPU: missing layer " + s;
            return false;
        }
        layers_.push_back(std::move(L));
    }

    fast_emb_ = qw("fast_embeddings.weight");
    fast_out_ = qw("fast_output.weight");
    fast_norm_ = f32w("fast_norm.weight");
    {
        auto t = model.get_tensor("fast_project_in.weight");
        if (t)
            fast_project_in_ = f32w("fast_project_in.weight");
    }
    for (int il = 0; il < cfg.fast_block_count; ++il) {
        std::string s = "fast_layers." + std::to_string(il);
        FastLayerW L;
        L.wqkv = qw(s + ".attention.wqkv.weight");
        L.wo = qw(s + ".attention.wo.weight");
        L.w1 = qw(s + ".feed_forward.w1.weight");
        L.w2 = qw(s + ".feed_forward.w2.weight");
        L.w3 = qw(s + ".feed_forward.w3.weight");
        L.attn_norm = f32w(s + ".attention_norm.weight");
        L.ffn_norm = f32w(s + ".ffn_norm.weight");
        L.ff_dim = outdim(L.w1);
        fast_layers_.push_back(std::move(L));
    }

    max_seq_ = std::min(std::max(cfg.context_length, 256), 2048);
    kc_.resize(layers_.size());
    vc_.resize(layers_.size());
    for (size_t i = 0; i < layers_.size(); ++i) {
        kc_[i] = gf((int64_t)max_seq_ * n_kv_ * head_dim_);
        vc_[i] = gf((int64_t)max_seq_ * n_kv_ * head_dim_);
        cudaMemset(kc_[i]->data(), 0, kc_[i]->nbytes());
        cudaMemset(vc_[i]->data(), 0, vc_[i]->nbytes());
    }
    n_past_ = 0;
    supported_ = true;
    return true;
#endif
}

void S2ProBackboneGPU::reset() {
    n_past_ = 0;
}

#ifdef USE_CUDA
// Process one token through all slow layers; KV cache appended at n_past_.
// tok: [cb_dim] host. Returns last hidden [1, dim] GPU.
static void upload_i32(const int32_t* host, int n, TensorPtr& dst) {
    if (!dst || dst->numel() != n)
        dst = gi(n);
    cudaMemcpy(dst->data(), host, n * sizeof(int32_t), cudaMemcpyHostToDevice);
}

TensorPtr S2ProBackboneGPU::slowForward(const int32_t* flat, int n_tokens, TensorPtr& hidden_out) {
    int cb_dim = nb_cb_ + 1;
    int q_size = n_head_ * head_dim_, kv_size = n_kv_ * head_dim_;
    // Process tokens one at a time (decode attention per token over growing KV cache).
    TensorPtr x;  // [1, dim] current hidden
    for (int t = 0; t < n_tokens; ++t) {
        const int32_t* tok = flat + (size_t)t * cb_dim;
        int sem = tok[0];
        bool is_sem = (sem >= sem_begin_ && sem <= sem_end_);

        // ---- embedding ----
        auto sem_id = gi(1);
        int sem_id_v = sem;
        cudaMemcpy(sem_id->data(), &sem_id_v, sizeof(int32_t), cudaMemcpyHostToDevice);
        auto x_tok = ops::embedding(emb_, sem_id);  // [1, dim]

        if (is_sem) {
            // codebook sum: gather each book's embedding with id+cb*size
            auto cb_sum = gf((int64_t)dim_);
            cudaMemset(cb_sum->data(), 0, cb_sum->nbytes());
            for (int cb = 0; cb < nb_cb_; ++cb) {
                int id = tok[cb + 1] + cb * codebook_size_;
                auto cb_id = gi(1);
                cudaMemcpy(cb_id->data(), &id, sizeof(int32_t), cudaMemcpyHostToDevice);
                auto e = ops::embedding(cb_emb_, cb_id);  // [1, dim]
                cuda::launch_scale_accumulate((const float*)e->data(), (float*)cb_sum->data(), 1.0f,
                                              dim_);
            }
            float sc = scale_cb_ ? 1.0f / std::sqrt((float)cb_dim) : 1.0f;
            cuda::launch_scale_accumulate((const float*)cb_sum->data(), (float*)x_tok->data(), sc,
                                          dim_);
        }
        x = x_tok;

        for (size_t il = 0; il < layers_.size(); ++il) {
            const LayerW& L = layers_[il];
            auto xn = g2(1, dim_);
            cuda::launch_rms_norm((const float*)x->data(), (const float*)L.attn_norm->data(),
                                  (float*)xn->data(), 1, dim_, eps_);
            auto qkv = ops::matmul_transB(xn, L.wqkv);  // [1, qs+2kvs]
            int row = q_size + 2 * kv_size;
            auto q = gf(q_size), k = gf(kv_size), v = gf(kv_size);
            {
                const float* base = (const float*)qkv->data();
                cudaMemcpy(q->data(), base, q_size * sizeof(float), cudaMemcpyDeviceToDevice);
                cudaMemcpy(k->data(), base + q_size, kv_size * sizeof(float),
                           cudaMemcpyDeviceToDevice);
                cudaMemcpy(v->data(), base + q_size + kv_size, kv_size * sizeof(float),
                           cudaMemcpyDeviceToDevice);
            }
            if (has_qk_norm_) {
                cuda::launch_rms_norm((const float*)q->data(), (const float*)L.q_norm->data(),
                                      (float*)q->data(), n_head_, head_dim_, eps_);
                cuda::launch_rms_norm((const float*)k->data(), (const float*)L.k_norm->data(),
                                      (float*)k->data(), n_kv_, head_dim_, eps_);
            }
            auto qr = gf(q_size), kr = gf(kv_size);
            gpu::rope_normal((const float*)q->data(), (float*)qr->data(), 1, n_head_, head_dim_,
                             n_past_, rope_base_);
            gpu::rope_normal((const float*)k->data(), (float*)kr->data(), 1, n_kv_, head_dim_,
                             n_past_, rope_base_);
            // append K,V to cache at n_past_
            {
                size_t off = (size_t)n_past_ * kv_size * sizeof(float);
                cudaMemcpy((char*)kc_[il]->data() + off, kr->data(), kv_size * sizeof(float),
                           cudaMemcpyDeviceToDevice);
                cudaMemcpy((char*)vc_[il]->data() + off, v->data(), kv_size * sizeof(float),
                           cudaMemcpyDeviceToDevice);
            }
            // decode attention over cache [0, n_past_]
            auto attn = g2(1, q_size);
            cuda::launch_flash_attention_gqa_decode(
                (const float*)qr->data(), (const float*)kc_[il]->data(),
                (const float*)vc_[il]->data(), (float*)attn->data(), n_past_ + 1, n_head_, n_kv_,
                head_dim_);
            auto ao = ops::matmul_transB(attn, L.wo);
            cuda::launch_scale_accumulate((const float*)ao->data(), (float*)x->data(), 1.0f,
                                          (int)x->numel());
            // FFN
            auto hn = g2(1, dim_);
            cuda::launch_rms_norm((const float*)x->data(), (const float*)L.ffn_norm->data(),
                                  (float*)hn->data(), 1, dim_, eps_);
            auto g = ops::matmul_transB(hn, L.w1);
            auto u = ops::matmul_transB(hn, L.w3);
            auto gu = g2(1, L.ff_dim);
            cuda::launch_silu_multiply((const float*)g->data(), (const float*)u->data(),
                                       (float*)gu->data(), (int)g->numel());
            auto fo = ops::matmul_transB(gu, L.w2);
            cuda::launch_scale_accumulate((const float*)fo->data(), (float*)x->data(), 1.0f,
                                          (int)x->numel());
        }
        ++n_past_;
    }
    // final norm on last token
    auto hidden = g2(1, dim_);
    cuda::launch_rms_norm((const float*)x->data(), (const float*)final_norm_->data(),
                          (float*)hidden->data(), 1, dim_, eps_);
    hidden_out = hidden;
    return hidden;
}
#endif

bool S2ProBackboneGPU::prefill(const int32_t* flat, int n_tokens, std::vector<float>& hidden,
                               std::vector<float>& logits, std::string* err) {
#ifndef USE_CUDA
    return false;
#else
    if (n_past_ + n_tokens > max_seq_) {
        if (err)
            *err = "s2pro GPU: KV overflow";
        return false;
    }
    TensorPtr hid;
    slowForward(flat, n_tokens, hid);
    auto lg = ops::matmul_transB(hid, emb_);
    hidden.resize(dim_);
    logits.resize(vocab_size_);
    cudaMemcpy(hidden.data(), hid->data(), dim_ * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(logits.data(), lg->data(), vocab_size_ * sizeof(float), cudaMemcpyDeviceToHost);
    return true;
#endif
}

bool S2ProBackboneGPU::step(const int32_t* flat, std::vector<float>& hidden,
                            std::vector<float>& logits, std::string* err) {
    return prefill(flat, 1, hidden, logits, err);
}

bool S2ProBackboneGPU::fast_decode(const std::vector<float>& hidden, const int32_t* prefix,
                                   int n_prefix, std::vector<float>& logits, std::string* err) {
#ifndef USE_CUDA
    return false;
#else
    int n_tokens = n_prefix + 1;
    // x = [projected hidden (or hidden), prefix embeddings...]
    auto x = g2(n_tokens, fast_dim_);
    // token 0 = hidden
    if (!fast_project_in_) {
        // dim must match fast_dim
        cudaMemcpy(x->data(), hidden.data(), (size_t)std::min(dim_, fast_dim_) * sizeof(float),
                   cudaMemcpyHostToDevice);
    } else {
        auto h = gf(dim_);
        cudaMemcpy(h->data(), hidden.data(), dim_ * sizeof(float), cudaMemcpyHostToDevice);
        auto proj = ops::matmul_transB(h, fast_project_in_);
        cudaMemcpy(x->data(), proj->data(), fast_dim_ * sizeof(float), cudaMemcpyDeviceToDevice);
    }
    for (int i = 0; i < n_prefix; ++i) {
        int id = prefix[i];
        auto pid = gi(1);
        cudaMemcpy(pid->data(), &id, sizeof(int32_t), cudaMemcpyHostToDevice);
        auto e = ops::embedding(fast_emb_, pid);
        cudaMemcpy((char*)x->data() + (size_t)(i + 1) * fast_dim_ * sizeof(float), e->data(),
                   fast_dim_ * sizeof(float), cudaMemcpyDeviceToDevice);
    }
    for (size_t il = 0; il < fast_layers_.size(); ++il) {
        const FastLayerW& L = fast_layers_[il];
        auto xn = g2(n_tokens, fast_dim_);
        cuda::launch_rms_norm((const float*)x->data(), (const float*)L.attn_norm->data(),
                              (float*)xn->data(), n_tokens, fast_dim_, fast_eps_);
        auto qkv = ops::matmul_transB(xn, L.wqkv);
        int row = fast_n_head_ * fast_head_dim_ + 2 * fast_n_kv_ * fast_head_dim_;
        int qs = fast_n_head_ * fast_head_dim_, kvs = fast_n_kv_ * fast_head_dim_;
        auto q = g2(n_tokens, qs), k = g2(n_tokens, kvs), v = g2(n_tokens, kvs);
        for (int t = 0; t < n_tokens; ++t) {
            const float* base = (const float*)qkv->data() + (size_t)t * row;
            cudaMemcpy((char*)q->data() + (size_t)t * qs * sizeof(float), base, qs * sizeof(float),
                       cudaMemcpyDeviceToDevice);
            cudaMemcpy((char*)k->data() + (size_t)t * kvs * sizeof(float), base + qs,
                       kvs * sizeof(float), cudaMemcpyDeviceToDevice);
            cudaMemcpy((char*)v->data() + (size_t)t * kvs * sizeof(float), base + qs + kvs,
                       kvs * sizeof(float), cudaMemcpyDeviceToDevice);
        }
        auto qr = g2(n_tokens, qs), kr = g2(n_tokens, kvs);
        gpu::rope_normal((const float*)q->data(), (float*)qr->data(), n_tokens, fast_n_head_,
                         fast_head_dim_, 0, fast_rope_base_);
        gpu::rope_normal((const float*)k->data(), (float*)kr->data(), n_tokens, fast_n_kv_,
                         fast_head_dim_, 0, fast_rope_base_);
        auto attn = g2(n_tokens, qs);
        cuda::launch_flash_attention_gqa((const float*)qr->data(), (const float*)kr->data(),
                                         (const float*)v->data(), (float*)attn->data(), n_tokens,
                                         n_tokens, fast_n_head_, fast_n_kv_, fast_head_dim_,
                                         nullptr, true);
        auto ao = ops::matmul_transB(attn, L.wo);
        cuda::launch_scale_accumulate((const float*)ao->data(), (float*)x->data(), 1.0f,
                                      (int)x->numel());
        auto hn = g2(n_tokens, fast_dim_);
        cuda::launch_rms_norm((const float*)x->data(), (const float*)L.ffn_norm->data(),
                              (float*)hn->data(), n_tokens, fast_dim_, fast_eps_);
        auto g = ops::matmul_transB(hn, L.w1);
        auto u = ops::matmul_transB(hn, L.w3);
        auto gu = g2(n_tokens, L.ff_dim);
        cuda::launch_silu_multiply((const float*)g->data(), (const float*)u->data(),
                                   (float*)gu->data(), (int)g->numel());
        auto fo = ops::matmul_transB(gu, L.w2);
        cuda::launch_scale_accumulate((const float*)fo->data(), (float*)x->data(), 1.0f,
                                      (int)x->numel());
    }
    // last token -> fast_out logits
    auto last = g2(1, fast_dim_);
    cudaMemcpy(last->data(),
               (const char*)x->data() + (size_t)(n_tokens - 1) * fast_dim_ * sizeof(float),
               fast_dim_ * sizeof(float), cudaMemcpyDeviceToDevice);
    cuda::launch_rms_norm((const float*)last->data(), (const float*)fast_norm_->data(),
                          (float*)last->data(), 1, fast_dim_, fast_eps_);
    auto lg = ops::matmul_transB(last, fast_out_);
    logits.resize(fast_out_->shape()[0]);
    cudaMemcpy(logits.data(), lg->data(), logits.size() * sizeof(float), cudaMemcpyDeviceToHost);
    return true;
#endif
}

}  // namespace s2pro
}  // namespace tts
}  // namespace forge
