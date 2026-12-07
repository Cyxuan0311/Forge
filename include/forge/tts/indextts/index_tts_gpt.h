#pragma once

// ============================================================================
// IndexTTS 2.5 GPT backbone (§TTS).
//
// Standard GPT-2 stack imported from the official checkpoint (GGUF):
//   ln_1 -> c_attn(QKV fused) -> causal attention (20 heads, scale
//   1/sqrt(head_dim)) -> c_proj + residual; ln_2 -> c_fc -> gelu_new ->
//   c_proj + residual.  ln_f -> mel_head.
//
// Deviations from a stock HF GPT2 (verified against the official sources):
//   - positional embeddings are NOT applied inside the backbone: the official
//     model overrides gpt.wpe with a null embedding, and mel/text position
//     embeddings are added by the caller when building the input embeddings.
//   - no padding mask is applied: single-sequence inference uses an all-ones
//     attention mask (the official additive mask is 0 there).
//
// Weight policy: Q8_0 GGUF weights are dequantized to FP32 at load
// (torch layout [out_features, in_features]) and run through
// ops::matmul_transB / ops::layer_norm — the golden-grade path. The Q8_0
// GEMV fast path is a later, optional optimization.
//
// The autoregressive KV cache is kept per layer as [S_total, D] row-major
// matrices (head-interleaved layout, identical to the QKV split order).
// forward() resets the cache (prefill); forward_step() appends one token.
// ============================================================================

#include <string>
#include <vector>

#include "forge/gguf_model.h"
#include "forge/tensor.h"
#include "forge/tts/common/compute_backend.h"
#include "forge/tts/common/gpu_module.h"

namespace forge {
namespace tts {
namespace indextts {

struct IndexTtsGptConfig {
    int layers = 20;
    int heads = 20;
    int dim = 1280;
    float layer_norm_eps = 1e-5f;
    int64_t start_text_token = 0;
    int64_t stop_text_token = 1;
    int64_t start_mel_token = 8192;
    int64_t stop_mel_token = 8193;
    int64_t num_mel_codes = 8194;  // mel_head output vocabulary
};

class IndexTtsGpt : public GpuModule {
public:
    // Loads and dequantizes all backbone weights from the GGUF. Heavy (FP32
    // copies of the Q8_0 tensors); call once per engine lifetime. When a
    // CUDA-ready `backend` is supplied, the weights are also mirrored to the
    // GPU so decode stays fully device-resident.
    bool load(GgufModel& gguf, std::string* err = nullptr,
              ComputeBackend* backend = nullptr);
    ~IndexTtsGpt();

    // Full forward over input embeddings [S, D] (row-major). Resets the KV
    // cache and stores K/V for every layer. Returns the final hidden states
    // BEFORE ln_f (per-layer output of block 19), shape [S, D].
    TensorPtr forward(const TensorPtr& emb);

    // One decode step: embeddings of the next token [1, D]. Appends to the
    // KV cache and returns the new hidden state [1, D].
    TensorPtr forward_step(const TensorPtr& emb);

    // Project hidden states [S, D] to mel-code logits [S, num_mel_codes].
    // (ln_f is applied here, mirroring lm_head = Sequential(final_norm, head).)
    TensorPtr logits(const TensorPtr& hidden);

    // Apply the final layer norm (gpt.gpt.ln_f). This is exactly the "latent"
    // the official pipeline returns (get_logits return_latent path).
    TensorPtr final_norm(const TensorPtr& hidden);

    void reset_cache();

    // Debug aid: when true, forward()/forward_step() keep the post-block hidden
    // states of every layer in layer_outputs (index = layer).
    bool capture_layers = false;
    std::vector<TensorPtr> layer_outputs;

    // Current KV cache length (number of tokens stored, prefill + steps).
    int64_t cached_len() const { return cached_len_; }

    const IndexTtsGptConfig& config() const { return cfg_; }

private:
    struct Block {
        TensorPtr ln1_w, ln1_b;
        TensorPtr attn_c_attn_w, attn_c_attn_b;  // [3D, D]
        TensorPtr attn_c_proj_w, attn_c_proj_b;  // [D, D]
        TensorPtr ln2_w, ln2_b;
        TensorPtr mlp_c_fc_w, mlp_c_fc_b;        // [4D, D]
        TensorPtr mlp_c_proj_w, mlp_c_proj_b;    // [D, 4D]
    };

    // Loads one 2D Q8_0/F32 weight, dequantized to FP32 [out, in].
    TensorPtr load_weight(GgufModel& gguf, const std::string& name, int64_t rows,
                          int64_t cols, std::string* err);
    TensorPtr load_vector(GgufModel& gguf, const std::string& name, int64_t n,
                          std::string* err);

    TensorPtr block_forward(const TensorPtr& h, int layer, bool write_cache);

    IndexTtsGptConfig cfg_;
    std::vector<Block> blocks_;
    TensorPtr ln_f_w_, ln_f_b_;
    TensorPtr mel_head_w_, mel_head_b_;

    // KV cache, one [S_total, D] row-major buffer per layer (FP32).
    std::vector<std::vector<float>> k_cache_, v_cache_;
    int64_t cached_len_ = 0;

    bool loaded_ = false;

#ifdef USE_CUDA
    // ---- Device-resident decode path ----
    struct BlockGpu {
        float *ln1_w = nullptr, *ln1_b = nullptr;
        float *qkv_w = nullptr, *qkv_b = nullptr;
        float *proj_w = nullptr, *proj_b = nullptr;
        float *ln2_w = nullptr, *ln2_b = nullptr;
        float *fc_w = nullptr, *fc_b = nullptr;
        float *fcproj_w = nullptr, *fcproj_b = nullptr;
    };
    bool gpu_ensure_capacity(int64_t need);
    bool gpu_init_weights();
    void gpu_free();
    TensorPtr gpu_run(const float* emb_host, int S, bool write_cache);
    TensorPtr gpu_project(const TensorPtr& hidden, bool with_head);

    ComputeBackend* backend_ = nullptr;
    bool gpu_ = false;
    std::vector<BlockGpu> gblk_;
    float *g_lnf_w_ = nullptr, *g_lnf_b_ = nullptr;
    float *g_head_w_ = nullptr, *g_head_b_ = nullptr;
    std::vector<float*> gk_, gv_;
    int64_t gcap_ = 0;
#endif
};

// ============================================================================
// Embedding tables for the IndexTTS GPT inference path
// (text/mel/lang token embeddings + mel/text position embeddings + the
// campplus->model-space speaker projection).
//
// Assembles the prefill input the way GPT2InferenceModel.forward /
// prepare_gpt_inputs do (single batch, no padding):
//   [ spk_emb_proj(spk) + emo_vec, 0, 0 ]                        (3 conds)
//   [ text_embedding[start+tokens+stop] + text_pos[arange]
//     + lang_embedding[lang_row] ]                               (Lt rows)
//   [ mel_embedding[start_mel] + mel_pos[0] ]                    (1 row)
// Decode step i: mel_embedding[tok] + mel_pos[i + 1] (mel positions start
// at 1 for the first generated token).
// ============================================================================
class IndexTtsGptEmbeddings {
public:
    bool load(GgufModel& gguf, std::string* err = nullptr);

    // spk_192: campplus speaker embedding [192]; emo_vec: optional [1280]
    // (null = zeros). Returns row-major [3 + Lt + 1, D] FP32.
    TensorPtr build_prefill(const float* spk_192, const float* emo_vec,
                            const std::vector<int64_t>& text_tokens,
                            int64_t lang_row, const IndexTtsGptConfig& cfg) const;

    TensorPtr decode_emb(int64_t mel_token, int64_t mel_pos) const;

private:
    TensorPtr load_table(GgufModel& gguf, const std::string& name, int64_t rows,
                         int64_t cols, std::string* err);

    TensorPtr spk_w_, spk_b_;                    // [1280, 192]
    TensorPtr text_emb_, text_pos_, lang_emb_;   // [vocab, D] tables
    TensorPtr mel_emb_, mel_pos_;
};

}  // namespace indextts
}  // namespace tts
}  // namespace forge
