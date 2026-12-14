#pragma once

// Named config parser functions for each architecture.
// These are referenced by arch_registrations.cpp for FORGE_REGISTER_ARCH.

#include "forge/model.h"

namespace forge {

ModelConfig parse_llama_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_granite_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_mistral_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_mistral3_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_qwen_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_qwen2_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_nanbeige_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_qwen3vl_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_qwen3tts_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_glm4_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_yi_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_deepseek_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_deepseek_v2_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_deepseek2_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_deepseek_v3_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_qwen35_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_qwen4exp_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_aion_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_sensenova_loop_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_lfm2_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_lfm3_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_phi3_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_phimoe_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_gemma_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_gemma2_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_falcon_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_gemma4_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_mellum_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_maple_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_gemma_embedding2_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_spark25_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_dflash_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_bailingmoe3_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_xing4_0_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_flint_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_bienenelfe1_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_minicpm5_moe_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_hunyuan_dense_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_raon1_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_olala_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_inkling2_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_muse_glimmer_config(ModelLoader& loader, const std::string& arch);
ModelConfig parse_muse_spark_config(ModelLoader& loader, const std::string& arch);

}  // namespace forge
