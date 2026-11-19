#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace forge {
class GgufModel;

namespace tts {
namespace s2pro {

struct S2ProConfig;

// Qwen3-style dual autoregressive transformer (Slow-AR + Fast-AR) for Fish
// Speech S2 Pro. Uses dequantized FP32 weights and straightforward FP32 math;
// bit-exactness with the ggml quantized-matmul path is NOT a goal here.
class S2ProBackbone {
public:
    bool load(GgufModel& model, const S2ProConfig& cfg, std::string* err = nullptr);
    void reset();
    void set_max_seq(int n);

    // flat_tokens: [n_tokens][num_codebooks+1], row-major. Row 0 = main token,
    // rows 1..N = codebook codes. Processes n_tokens and advances KV cache.
    // Returns hidden of the last token (dim) and logits (vocab_size).
    bool prefill(const int32_t* flat_tokens, int n_tokens,
                 std::vector<float>& hidden, std::vector<float>& logits,
                 std::string* err = nullptr);
    bool step(const int32_t* flat_tokens, std::vector<float>& hidden,
              std::vector<float>& logits, std::string* err = nullptr);

    // Fast-AR: predict logits for the next residual codebook given slow hidden
    // and the codebook prefix generated so far.
    bool fast_decode(const std::vector<float>& hidden, const int32_t* prefix, int n_prefix,
                     std::vector<float>& logits, std::string* err = nullptr);

    int dim() const { return dim_; }
    int vocab_size() const { return vocab_size_; }
    int codebook_size() const { return codebook_size_; }
    int semantic_begin() const { return sem_begin_; }
    int semantic_end() const { return sem_end_; }

public:
    struct Mat {
        std::vector<float> d;       // FP32 (used for small/exact matrices)
        std::vector<uint16_t> h;    // FP16 storage (used for big transformer weights)
        int out = 0, in = 0;
    };
private:
    struct Layer {
        Mat wqkv, wo, w1, w2, w3;
        std::vector<float> attn_norm, ffn_norm, q_norm, k_norm;
    };
    struct FastLayer {
        Mat wqkv, wo, w1, w2, w3;
        std::vector<float> attn_norm, ffn_norm;
    };

    void slowForward(const int32_t* flat, int n_tokens, std::vector<float>& hidden,
                     std::vector<float>& logits);

    // FP32 KV cache [layers][tokens][n_kv*head_dim] for K and V
    std::vector<std::vector<float>> kc_, vc_;
    int n_past_ = 0, max_seq_ = 2048;

    std::unordered_map<std::string, std::vector<float>> weights_;
    Mat emb_, cb_emb_, head_w_, fast_emb_, fast_out_;
    std::vector<float> final_norm_, fast_norm_, fast_project_in_;
    std::vector<Layer> layers_;
    std::vector<FastLayer> fast_layers_;
    bool has_qk_norm_ = false, scale_cb_ = false;
    bool has_fast_ = false;

    int dim_ = 2560, vocab_size_ = 0, n_head_ = 32, n_kv_ = 8, head_dim_ = 128;
    int nb_cb_ = 10, codebook_size_ = 4096;
    int sem_begin_ = 0, sem_end_ = 0;
    int fast_dim_ = 2560, fast_n_head_ = 32, fast_n_kv_ = 8, fast_head_dim_ = 128;
    float rope_base_ = 10000.0f, eps_ = 1e-6f;
    float fast_rope_base_ = 10000.0f, fast_eps_ = 1e-6f;
};

}  // namespace s2pro
}  // namespace tts
}  // namespace forge
