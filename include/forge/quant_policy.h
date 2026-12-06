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
    // Muse-Spark 等架构的辅助矩阵：attention 输出门与 latent-MoE 瓶颈投影
    // （源文件通常是 Q8_0，即每条 token 都要整块读取的带宽热点）。
    DataType attn_gate_type     = DataType::Q4_K;
    DataType ffn_latent_type    = DataType::Q4_K;

    // 可选的“按源 dtype”重量化规则（与名称槽位互斥，优先级更高）：开启后只把
    // 源 dtype == from_type 的张量转成 to_type，其余张量原样保留。用于
    // “把所有 Q8_0 辅助矩阵换成 Q4_K”这类整体规则（CPU 上 Q4_K/GEMV 更快）。
    bool     requant_by_dtype = false;
    DataType from_type = DataType::Q8_0;
    DataType to_type   = DataType::Q4_K;

    bool enabled() const {
        return requant_by_dtype ||
               attn_wv_type != default_type ||
               ffn_down_type != default_type ||
               output_type != default_type ||
               attn_qk_type != default_type ||
               ffn_gate_type != default_type ||
               ffn_up_type != default_type ||
               emb_type != default_type ||
               moe_expert_type != default_type ||
               attn_gate_type != default_type ||
               ffn_latent_type != default_type;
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

    // 全量 Q4_K（未命中的量化张量统一转 Q4_K），只把 attn_gate / ffn_latent_* /
    // output 留在 Q5_K。实测在本机 Q4_K 的 GEMV 解包效率高于 Q3_K/Q5_K，即使
    // q/k/gate/up 的字节数 +31%，每 token 仍更快。
    static QuantPolicy q4_all() {
        QuantPolicy p;
        p.attn_gate_type  = DataType::Q5_K;
        p.ffn_latent_type = DataType::Q5_K;
        p.output_type     = DataType::Q5_K;
        return p;
    }

    // Q8_0 -> Q4_K（按源 dtype）：只转换文件里 8.5bpw 的辅助矩阵，其余保持原样。
    static QuantPolicy q8_to_q4() {
        QuantPolicy p;
        p.requant_by_dtype = true;
        p.from_type = DataType::Q8_0;
        p.to_type   = DataType::Q4_K;
        return p;
    }
};

// 按 GGUF tensor 名称模式匹配选择量化类型
DataType select_quant_type(const QuantPolicy& policy, const std::string& tensor_name);

// 将 tensor 重新量化到目标类型（dequant → FP32 → re-quant）
TensorPtr requant_tensor(const TensorPtr& src, DataType target_type);

}  // namespace forge
