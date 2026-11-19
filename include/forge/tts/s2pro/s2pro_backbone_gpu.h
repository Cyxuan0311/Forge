#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "forge/tensor.h"
#include "forge/tts/s2pro/s2pro_config.h"

namespace forge {
class GgufModel;

namespace tts {
namespace s2pro {

// CUDA-path dual-AR transformer for Fish Speech S2 Pro.
// Weights stay in their native GGUF quantized form on GPU (~2.6 GB total) and
// go through ops::matmul_transB's CUDA quantized GEMV/TensorCore dispatch.
// Activations, KV cache are FP32 CUDA tensors. Elementwise/attention use the
// project's CUDA kernels. Interface mirrors the CPU S2ProBackbone.
class S2ProBackboneGPU {
public:
    bool load(GgufModel& model, const S2ProConfig& cfg, std::string* err = nullptr);
    bool supported() const { return supported_; }
    void reset();

    bool prefill(const int32_t* flat_tokens, int n_tokens,
                 std::vector<float>& hidden, std::vector<float>& logits,
                 std::string* err = nullptr);
    bool step(const int32_t* flat_tokens, std::vector<float>& hidden,
              std::vector<float>& logits, std::string* err = nullptr);
    bool fast_decode(const std::vector<float>& hidden, const int32_t* prefix, int n_prefix,
                     std::vector<float>& logits, std::string* err = nullptr);

    int dim() const { return dim_; }
    int vocab_size() const { return vocab_size_; }
    int codebook_size() const { return codebook_size_; }
    int semantic_begin() const { return sem_begin_; }
    int semantic_end() const { return sem_end_; }

private:
    struct LayerW {
        TensorPtr wqkv, wo, w1, w2, w3;         // quantized, GPU
        TensorPtr attn_norm, ffn_norm, q_norm, k_norm;  // FP32, GPU
        int ff_dim = 0;                         // w1/w3 output dim (SwiGLU intermediate)
    };
    struct FastLayerW {
        TensorPtr wqkv, wo, w1, w2, w3;
        TensorPtr attn_norm, ffn_norm;
        int ff_dim = 0;
    };

    // one transformer forward over `tokens` (flat [n][cb_dim]); returns last hidden GPU tensor
    TensorPtr slowForward(const int32_t* flat, int n_tokens, TensorPtr& hidden_out);
    TensorPtr fastForward(const TensorPtr& hidden, const int32_t* prefix, int n_prefix);

    TensorPtr emb_, cb_emb_;                     // quantized, GPU
    TensorPtr final_norm_;                       // FP32, GPU
    std::vector<LayerW> layers_;
    TensorPtr fast_emb_, fast_out_;              // quantized, GPU
    TensorPtr fast_norm_, fast_project_in_;      // FP32, GPU
    std::vector<FastLayerW> fast_layers_;

    // KV cache: [layers] x [max_seq, n_kv*head_dim] FP32 GPU
    std::vector<TensorPtr> kc_, vc_;
    int n_past_ = 0, max_seq_ = 1024;

    bool supported_ = false;
    GgufModel* model_ = nullptr;
    const S2ProConfig* cfg_ = nullptr;

    int dim_ = 2560, vocab_size_ = 0, n_head_ = 32, n_kv_ = 8, head_dim_ = 128;
    int nb_cb_ = 10, codebook_size_ = 4096;
    int sem_begin_ = 0, sem_end_ = 0;
    int fast_dim_ = 2560, fast_n_head_ = 32, fast_n_kv_ = 8, fast_head_dim_ = 128;
    float rope_base_ = 10000.0f, eps_ = 1e-6f;
    float fast_rope_base_ = 10000.0f, fast_eps_ = 1e-6f;
    bool has_qk_norm_ = false, scale_cb_ = false;
};

}  // namespace s2pro
}  // namespace tts
}  // namespace forge
