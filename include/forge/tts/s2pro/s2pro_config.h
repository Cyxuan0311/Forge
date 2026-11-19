#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace forge {
class GgufModel;

namespace tts {
namespace s2pro {

// Hyperparameters parsed from the fish-speech / fish_speech GGUF metadata.
// Structure mirrors the reference s2.cpp ModelHParams + codec config.
struct S2ProConfig {
    // Slow-AR transformer
    int32_t context_length = 0;
    int32_t vocab_size = 0;
    int32_t embedding_length = 0;
    int32_t feed_forward_length = 0;
    int32_t block_count = 0;
    int32_t head_count = 0;
    int32_t head_count_kv = 0;
    float   rope_freq_base = 10000.0f;
    float   rms_norm_eps = 1e-6f;
    bool    tie_word_embeddings = true;
    bool    attention_qk_norm = false;
    bool    scale_codebook_embeddings = false;
    bool    norm_fastlayer_input = false;

    // Fast-AR transformer
    int32_t fast_context_length = 0;
    int32_t fast_embedding_length = 0;
    int32_t fast_feed_forward_length = 0;
    int32_t fast_block_count = 0;
    int32_t fast_head_count = 0;
    int32_t fast_head_count_kv = 0;
    int32_t fast_head_dim = 0;
    float   fast_rope_freq_base = 10000.0f;
    float   fast_rms_norm_eps = 1e-6f;
    bool    fast_attention_qk_norm = false;
    bool    fast_has_project_in = false;

    // Codec / RVQ
    int32_t codebook_size = 4096;
    int32_t semantic_codebook_size = 4096;
    int32_t residual_codebook_size = 1024;
    int32_t quantizer_residual_codebooks = 9;
    int32_t num_codebooks = 10;
    int32_t semantic_begin_id = 0;
    int32_t semantic_end_id = 0;
    int32_t audio_pad_token_id = 0;

    int32_t sample_rate = 44100;
    int32_t hop_length = 512;
    int32_t frame_length = 2048;
    int32_t latent_dim = 1024;
    std::vector<int32_t> decoder_rates;
    std::vector<int32_t> quantizer_downsample_factor;

    int32_t rvq_transformer_block_size = 2048;
    int32_t rvq_transformer_head_dim = 64;
    int32_t rvq_transformer_n_local_heads = -1;
    int32_t rvq_transformer_window_size = 128;
    float   rvq_transformer_rope_base = 10000.0f;
    float   rvq_transformer_norm_eps = 1e-5f;

    int32_t samples_per_code_frame() const { return frame_length; }  // 2048

    static S2ProConfig from(GgufModel& model);
};

}  // namespace s2pro
}  // namespace tts
}  // namespace forge
