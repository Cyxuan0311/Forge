#pragma once

// Spark25GraphBuilder: iFlytek Spark-X2.5 (arch spark2_5)。
//
// 层结构 (参照 llama.cpp spark2-5.cpp / Spark25Engine):
//   attn_norm -> QKV proj -> 分层双 RoPE (SWA 全旋转@10k / full 部分旋转@5M)
//   -> KV update -> GQA attention -> per-head sigmoid 输出门控 -> wo -> 残差
//   -> ffn_norm -> gelu(gate)*up -> down -> 残差
//   末尾 rms_norm + tied embedding 输出头。
//
// 全节点化 (可捕获): attention 块拆为 ROPE_PARTIAL (分层 n_rot, 设备侧
// start_pos) + emit_kv_nodes (CPY_K typed 写) + FLASH_ATTN_GQA + SIGMOID_MUL_HEAD
// (per-head sigmoid 输出门) + MUL_MAT_TRANSB (QKV/wo/FFN 投影); FFN / 归一化 /
// 输出头用标准算子 (RMS_NORM / GELU_MUL / ADD / OUTPUT_PROJ)。SWA 层由
// emit_kv_nodes 自动退化为 RING_GATHER + 窗口夹紧 kv_len, 与命令式逐位一致。

#include "forge/inference/graph/layer_graph_builder.h"

namespace forge {

class Spark25GraphBuilder : public LayerGraphBuilder {
public:
    std::string name() const override { return "Spark25GraphBuilder"; }

    // 返回本层输出节点在图中的下标。
    int build_layer(const GraphBuildContext& bctx) override;

    // 输出头 (output norm + 投影)。不涉及运行期状态。
    int build_output(ComputeGraph& graph, int hidden_idx, const ModelWeights& weights,
                     const ModelConfig& cfg, DeviceType dev) override;
};

}  // namespace forge
