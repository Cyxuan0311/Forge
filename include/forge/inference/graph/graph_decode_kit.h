#pragma once

// graph_decode_kit: 解码层图构件的公共实现（Phase 11）。
//
// 由来: llama / deepseek / qwen35 / qwen3vl 四个 builder 的解码层几乎相同
// （RMSNorm -> QKV -> RoPE -> KV 写入 -> GQA 注意力 -> 输出投影 + 残差 ->
//   FFN + 残差），差别只在 RoPE 变体、KV 几何与 FFN 量化选择。此前每个
// builder 各写一份, 优化（dst 注入、KV 全量视图、参数槽）就要改四处。
//
// 这里把"可复用且与架构无关"的部分抽成自由函数:
//   - pack_rope_params / emit_rope_node : RoPE 参数布局 + start_pos 槽登记
//   - emit_kv_nodes                     : KV 写入 + 读取节点
//   - emit_flash_attn_node              : GQA 注意力节点 + kv_len 槽登记
//   - emit_ffn                          : FFN 半段（含量化融合分支）
//
// 与 llama.cpp 的对应关系: llama.cpp 在 build_llama 系列里同样把 KV 写入
// (ggml_cpy)、读取与注意力拼成固定子图, 并把位置/长度作为 graph 参数;
// 本 kit 承担同样的角色, 只是参数回填走 GraphRuntime 的 op_params 槽。

#include <cstdint>
#include <vector>

#include "forge/inference/graph/layer_graph_builder.h"
#include "forge/tensor.h"

namespace forge {

// 解码层几何与 RoPE 配置。builder 只需填这几个字段。
struct DecodeKitConfig {
    int num_heads = 0;
    int num_kv_heads = 0;
    int head_dim = 0;
    float rope_theta = 10000.0f;
    bool use_neox_rope = false;
    // 旋转维度（partial rotary / 文本 MRoPE）: 只旋转前 rope_rot_dim 维,
    // [rope_rot_dim, head_dim) 透传。0 = 整个 head_dim（默认）。
    int rope_rot_dim = 0;

    // true: 注意力读整块 KV store（指针每步恒定, 无 slice 分配），
    //       可见行数由 op_params 里的 kv_len 槽给出。
    // false: 注意力读 kv_cache.get_key_filled() 的 [filled, kv_dim] 切片视图
    //       （每步构造一个新 Tensor 视图，指针随 filled 变化）。
    bool full_kv_view = true;
};

struct KVNodes {
    int write_idx = -1;  // KV 写入节点
    int k_idx = -1;      // K 读取节点
    int v_idx = -1;      // V 读取节点
    // 读取侧是否返回整块 KV store。false = 返回 [filled, kv_dim] 切片视图
    // （ring buffer / SWA 层被迫走这条路: 物理行序是旋转的）。
    bool full_view = true;
    // k_idx/v_idx 的寻址语义: true = graph 输入下标（dst 模式, 注意力节点直接
    // 用正数下标引用）; false = 节点下标（闭包模式, 必须 ref() 成负数引用）。
    // 两者都是正数, 不能靠符号区分 —— 这是 dst KV 写入链路引入时的实际 bug。
    bool stores_as_inputs = false;
};

// RoPE op_params 布局（与 op_kernels.cpp 的 rope_kernel 一致）:
//   [0] is_q  [1] num_heads  [2] head_dim  [3] seq_len
//   [4..5] start_pos (int64, 由 GraphRuntime 每次执行前回填)
//   [6] theta (float)  [7] (unused)  [8] use_neox  [9] is_cuda
//   [10..11] dev_dyn 指针  [12] n_rot（0 = 整个 head_dim）
constexpr int kRopeStartPosOffset = 4;

// FLASH_ATTN_GQA op_params 布局（op_kernels.cpp flash_attn_gqa_kernel*）:
//   [0] num_heads  [1] num_kv_heads  [2] head_dim  [3] causal  [4] is_cuda
//   [5..6] kv_len (int64, <=0 表示从 K 张量形状推导)
constexpr int kAttnKvLenOffset = 5;

void pack_rope_params(int32_t* p, int is_q, int num_h, int head_dim, int seq_len, float theta,
                      bool use_neox, DeviceType dev, int n_rot = 0);

// 添加一个 RoPE 节点并登记 start_pos 回填槽（漏登记会导致 decode 每步
// 复用构建时的位置 -> 输出退化）。
int emit_rope_node(const GraphBuildContext& bctx, int src_idx, int is_q, int num_h,
                   const DecodeKitConfig& kcfg);

// 添加 KV 写入 + K/V 读取三个节点。K/V 读取是 cpy 节点的输入依赖，
// 不能只靠索引顺序（写入快照先于读取会拿到旧数据）。
// ring buffer (SWA) 层自动退回切片视图: 其物理行序被旋转, 整块视图 +
// 线性 kv_len 会读错顺序。
KVNodes emit_kv_nodes(const GraphBuildContext& bctx, int k_rope_idx, int v_idx,
                      bool full_view = true);

// 添加 GQA 注意力节点并登记 kv_len 回填槽。
int emit_flash_attn_node(const GraphBuildContext& bctx, int q_rope_idx, const KVNodes& kv,
                         const DecodeKitConfig& kcfg);

// FFN 半段: ffn_norm -> (融合 up | gate+up+silu_mul) -> (融合 down+残差 | down+残差)。
// 输入是 attention 之后的 hidden（残差分支），返回本层最终输出节点。
int emit_ffn(const GraphBuildContext& bctx, int after_attn_idx);

// Phase 11-B4: 在 q/k/v 三个投影之前发射一个"共享 x 量化"节点，让三个 GEMV
// 复用同一份 Q8_1 量化结果（省 2 次量化发射/层）。
// 仅当 (a) M==1（只有 gemv 路径会消费该槽）, (b) 三个权重同 dtype 且是已接入
// gemv_take_x_q8 的类型, (c) 没有设置可能改写分发的 env 时才发射 —— 否则槽
// 不会被消费，留在原地可能污染后续不相关的 matmul。
void maybe_emit_shared_x_quant(const GraphBuildContext& bctx, int normed_idx);

}  // namespace forge
