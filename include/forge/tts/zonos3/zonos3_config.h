#pragma once

// ============================================================================
// ZONOS3-Mini config, parsed from the GGUF `zonos3.*` metadata.
// Mirrors llama.cpp's llama_model_zonos3::load_arch_hparams.
// ============================================================================

#include <cstdint>
#include <vector>

#include "forge/gguf_model.h"

namespace forge {
namespace tts {
namespace zonos3 {

struct Zonos3Config {
    int block_count = 11;
    int context_length = 32768;
    int embedding_length = 1024;
    int feed_forward_length = 2048;
    int head_count = 16;
    int head_count_kv = 4;
    int key_length = 32;
    int value_length = 32;
    int rope_dim = 32;
    float rope_freq_base = 10000.0f;
    float norm_rms_eps = 1e-5f;
    int full_attn_interval = 4;      // layers (i+1)%interval==0 are global attention
    int ssm_conv_kernel = 4;
    int ssm_inner_size = 512;        // d_inner (GDN value dim total)
    int ssm_state_size = 128;        // per-head state dim
    int ssm_time_step_rank = 4;      // number of GDN value heads
    int ssm_group_count = 4;         // number of GDN key heads
    int leading_dense_block_count = 1;
    int expert_count = 64;
    int expert_used_count = 2;
    int expert_ff_length = 1536;
    int moe_latent_size = 256;

    int vocab_size = 8256;

    // Which layers are recurrent (GDN) vs global attention.
    // is_recr(i) = (i+1) % full_attn_interval != 0
    bool is_recurrent(int i) const {
        return full_attn_interval > 0 && (i + 1) % full_attn_interval != 0;
    }
    bool is_dense_ffn(int i) const { return i < leading_dense_block_count; }

    static Zonos3Config from(GgufModel& gguf);
};

}  // namespace zonos3
}  // namespace tts
}  // namespace forge
