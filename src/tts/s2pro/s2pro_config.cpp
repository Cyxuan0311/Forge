#include "forge/tts/s2pro/s2pro_config.h"

#include "forge/gguf_model.h"

namespace forge {
namespace tts {
namespace s2pro {

S2ProConfig S2ProConfig::from(GgufModel& m) {
    S2ProConfig c;
    auto i = [&](const char* k, int64_t d = 0) { return (int32_t)m.get_metadata_int(k, d); };
    auto f = [&](const char* k, double d = 0.0) { return (float)m.get_metadata_float(k, d); };
    auto b = [&](const char* k, bool d = false) {
        return m.get_metadata_int(k, d ? 1 : 0) != 0;
    };

    c.context_length        = i("fish-speech.context_length");
    c.vocab_size            = i("fish-speech.vocab_size");
    c.embedding_length      = i("fish-speech.embedding_length");
    c.feed_forward_length   = i("fish-speech.feed_forward_length");
    c.block_count           = i("fish-speech.block_count");
    c.head_count            = i("fish-speech.attention.head_count");
    c.head_count_kv         = i("fish-speech.attention.head_count_kv");
    c.rope_freq_base        = f("fish-speech.rope.freq_base", 10000.0);
    c.rms_norm_eps          = f("fish-speech.attention.layer_norm_rms_epsilon", 1e-6);
    c.tie_word_embeddings   = b("fish_speech.tie_word_embeddings", true);
    c.attention_qk_norm     = b("fish_speech.attention_qk_norm", false);
    c.scale_codebook_embeddings = b("fish_speech.scale_codebook_embeddings", false);
    c.norm_fastlayer_input  = b("fish_speech.norm_fastlayer_input", false);

    c.fast_context_length       = i("fish_speech.fast_context_length");
    c.fast_embedding_length     = i("fish_speech.fast_embedding_length");
    c.fast_feed_forward_length  = i("fish_speech.fast_feed_forward_length");
    c.fast_block_count          = i("fish_speech.fast_block_count");
    c.fast_head_count           = i("fish_speech.fast_head_count");
    c.fast_head_count_kv        = i("fish_speech.fast_head_count_kv");
    c.fast_head_dim             = i("fish_speech.fast_head_dim");
    c.fast_rope_freq_base       = f("fish_speech.fast_rope_freq_base", 10000.0);
    c.fast_rms_norm_eps         = f("fish_speech.fast_layer_norm_rms_eps", 1e-6);
    c.fast_attention_qk_norm    = b("fish_speech.fast_attention_qk_norm", false);
    c.fast_has_project_in       = b("fish_speech.fast_project_in", false);

    c.codebook_size             = i("fish_speech.codebook_size", 4096);
    c.semantic_codebook_size    = i("fish_speech.codec.quantizer_semantic_codebook_size", 4096);
    c.residual_codebook_size    = i("fish_speech.codec.quantizer_residual_codebook_size", 1024);
    c.quantizer_residual_codebooks = i("fish_speech.codec.quantizer_residual_codebooks", 9);
    c.num_codebooks             = i("fish_speech.num_codebooks", 10);
    c.semantic_begin_id         = i("fish_speech.semantic_begin_id");
    c.semantic_end_id           = i("fish_speech.semantic_end_id");
    c.audio_pad_token_id        = i("fish_speech.audio_pad_token_id");

    c.sample_rate               = i("fish_speech.codec.sample_rate", 44100);
    c.hop_length                = i("fish_speech.codec.hop_length", 512);
    c.frame_length              = i("fish_speech.codec.frame_length", 2048);
    c.latent_dim                = i("fish_speech.codec.latent_dim", 1024);
    c.decoder_rates             = m.get_metadata_int_array("fish_speech.codec.decoder_rates", {8,8,4,2});
    c.quantizer_downsample_factor = m.get_metadata_int_array("fish_speech.codec.quantizer_downsample_factor", {2,2});

    c.rvq_transformer_block_size    = i("fish_speech.codec.rvq_transformer.block_size", 2048);
    c.rvq_transformer_head_dim      = i("fish_speech.codec.rvq_transformer.head_dim", 64);
    c.rvq_transformer_n_local_heads = i("fish_speech.codec.rvq_transformer.n_local_heads", -1);
    c.rvq_transformer_window_size   = i("fish_speech.codec.rvq_transformer.window_size", 128);
    c.rvq_transformer_rope_base     = f("fish_speech.codec.rvq_transformer.rope_freq_base", 10000.0);
    c.rvq_transformer_norm_eps      = f("fish_speech.codec.rvq_transformer.layer_norm_rms_eps", 1e-5);

    return c;
}

}  // namespace s2pro
}  // namespace tts
}  // namespace forge
