#pragma once

// Named weight init functions for each architecture category.
// These are referenced by arch_registrations.cpp for FORGE_REGISTER_ARCH.

#include "forge/model.h"

namespace forge {

void init_gqa_layer_weights(LayerWeightInitContext& ctx);
void init_glm4_layer_weights(LayerWeightInitContext& ctx);
void init_mla_layer_weights(LayerWeightInitContext& ctx);
void init_qwen35_layer_weights(LayerWeightInitContext& ctx);
void init_qwen4exp_layer_weights(LayerWeightInitContext& ctx);
void init_lfm2_layer_weights(LayerWeightInitContext& ctx);
void init_falcon_layer_weights(LayerWeightInitContext& ctx);
void init_gemma4_layer_weights(LayerWeightInitContext& ctx);
void init_spark25_layer_weights(LayerWeightInitContext& ctx);
void init_phimoe_layer_weights(LayerWeightInitContext& ctx);
void init_bailingmoe3_layer_weights(LayerWeightInitContext& ctx);
void init_xing4_0_layer_weights(LayerWeightInitContext& ctx);
void init_deepseek2_layer_weights(LayerWeightInitContext& ctx);
void init_flint_layer_weights(LayerWeightInitContext& ctx);
void init_bienenelfe1_layer_weights(LayerWeightInitContext& ctx);
void init_minicpm5_moe_layer_weights(LayerWeightInitContext& ctx);
void init_olala_layer_weights(LayerWeightInitContext& ctx);
void init_inkling2_layer_weights(LayerWeightInitContext& ctx);
void init_muse_glimmer_layer_weights(LayerWeightInitContext& ctx);
void init_muse_spark_layer_weights(LayerWeightInitContext& ctx);

}  // namespace forge
