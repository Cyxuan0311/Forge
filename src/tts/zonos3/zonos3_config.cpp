#include "forge/tts/zonos3/zonos3_config.h"

namespace forge {
namespace tts {
namespace zonos3 {

Zonos3Config Zonos3Config::from(GgufModel& gguf) {
    Zonos3Config c;
    const char* P = "zonos3.";
    auto i = [&](const char* k, int def) {
        return static_cast<int>(gguf.get_metadata_int((std::string(P) + k).c_str(), def));
    };
    auto f = [&](const char* k, float def) {
        return gguf.get_metadata_float((std::string(P) + k).c_str(), def);
    };
    c.block_count = i("block_count", c.block_count);
    c.context_length = i("context_length", c.context_length);
    c.embedding_length = i("embedding_length", c.embedding_length);
    c.feed_forward_length = i("feed_forward_length", c.feed_forward_length);
    c.head_count = i("attention.head_count", c.head_count);
    c.head_count_kv = i("attention.head_count_kv", c.head_count_kv);
    c.key_length = i("attention.key_length", c.key_length);
    c.value_length = i("attention.value_length", c.value_length);
    c.rope_dim = i("rope.dimension_count", c.rope_dim);
    c.rope_freq_base = f("rope.freq_base", c.rope_freq_base);
    c.norm_rms_eps = f("attention.layer_norm_rms_epsilon", c.norm_rms_eps);
    c.full_attn_interval = i("full_attention_interval", c.full_attn_interval);
    c.ssm_conv_kernel = i("ssm.conv_kernel", c.ssm_conv_kernel);
    c.ssm_inner_size = i("ssm.inner_size", c.ssm_inner_size);
    c.ssm_state_size = i("ssm.state_size", c.ssm_state_size);
    c.ssm_time_step_rank = i("ssm.time_step_rank", c.ssm_time_step_rank);
    c.ssm_group_count = i("ssm.group_count", c.ssm_group_count);
    c.leading_dense_block_count = i("leading_dense_block_count", c.leading_dense_block_count);
    c.expert_count = i("expert_count", c.expert_count);
    c.expert_used_count = i("expert_used_count", c.expert_used_count);
    c.expert_ff_length = i("expert_feed_forward_length", c.expert_ff_length);
    c.moe_latent_size = i("moe_latent_size", c.moe_latent_size);
    if (c.full_attn_interval <= 0)
        c.full_attn_interval = 4;
    return c;
}

}  // namespace zonos3
}  // namespace tts
}  // namespace forge
