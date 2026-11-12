#pragma once

#include <memory>
#include <string>
#include "types.h"

namespace forge {

class Tensor;
using TensorPtr = std::shared_ptr<Tensor>;

// Per-tensor 混合精度策略（参考 llama.cpp Q4_K_M）
// 不同类别的权重使用不同量化精度：关键权重更高精度，其余默认精度
struct QuantPolicy {
    DataType default_type     = DataType::Q4_K;  // 默认量化类型
    DataType attn_wv_type     = DataType::Q4_K;  // value projection（默认与 default 相同 = 不启用）
    DataType ffn_down_type    = DataType::Q4_K;  // FFN down proj
    DataType output_type      = DataType::Q4_K;  // output head
    // 更细粒度混合精度槽位（WP2 加载侧格式转换）；仅在“显式区别于 default_type”
    // 时才覆盖（见 select_quant_type / enabled 的对称语义）。
    DataType attn_qk_type     = DataType::Q4_K;  // attn_q / attn_k
    DataType ffn_gate_type    = DataType::Q4_K;  // FFN gate proj
    DataType ffn_up_type      = DataType::Q4_K;  // FFN up proj
    DataType emb_type         = DataType::Q4_K;  // token embedding
    DataType moe_expert_type  = DataType::Q4_K;  // MoE 专家权重 (ffn_*_exps)

    bool enabled() const {
        return attn_wv_type != default_type ||
               ffn_down_type != default_type ||
               output_type != default_type ||
               attn_qk_type != default_type ||
               ffn_gate_type != default_type ||
               ffn_up_type != default_type ||
               emb_type != default_type ||
               moe_expert_type != default_type;
    }

    // Q4_K_M 预设：关键权重更高精度
    static QuantPolicy q4_k_m() {
        QuantPolicy p;
        p.default_type  = DataType::Q4_K;
        p.attn_wv_type  = DataType::Q5_K;
        p.ffn_down_type = DataType::Q5_K;
        p.output_type   = DataType::Q6_K;
        return p;
    }

    // 低位混合精度预设：以 Q3_K 为默认、ffn_down 降到 Q2_K、head 提到 Q4_K，
    // 演示加载侧 requant 把权重转换到 Q2_K / Q3_K（WP2）。
    static QuantPolicy q3_k_m() {
        QuantPolicy p;
        p.default_type     = DataType::Q3_K;
        p.attn_wv_type     = DataType::Q3_K;
        p.ffn_down_type    = DataType::Q2_K;
        p.output_type      = DataType::Q4_K;
        p.attn_qk_type     = DataType::Q3_K;
        p.ffn_gate_type    = DataType::Q3_K;
        p.ffn_up_type      = DataType::Q3_K;
        p.emb_type         = DataType::Q3_K;
        p.moe_expert_type  = DataType::Q3_K;
        return p;
    }
};

// 按 GGUF tensor 名称模式匹配选择量化类型
DataType select_quant_type(const QuantPolicy& policy, const std::string& tensor_name);

// 将 tensor 重新量化到目标类型（dequant → FP32 → re-quant）
TensorPtr requant_tensor(const TensorPtr& src, DataType target_type);

}  // namespace forge
