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
#include <functional>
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

    // 多段 MRoPE (Qwen3-VL): head_dim 拆成 t/h/w 三段分别用不同位置旋转。
    // 文本退化情形 t=h=w=pos 时退化为单位置 partial rotary（与命令式引擎一致）。
    bool use_mrope = false;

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
    // >0: 本层有 SWA 窗口且走 dst 路径。k_idx/v_idx 是 RING_GATHER 节点下标,
    // 输出为逻辑序 [window, kv_dim]; 注意力 kv_len 需夹紧到 window。
    // ring 层（物理环绕）与 linear 层（非 ring，读取侧窗口）都用它。
    int ring_window = 0;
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

// dev_dyn: 设备侧动态参数缓冲（GraphRuntime::dev_dyn_，[0]=start_pos）。非 null 时
// 烤进 [10..11]，rope 内核直接解引用取位置 —— CUDA Graph 捕获下这是唯一能在 replay
// 时推进位置的通道：op_params 本身被烤死，host 侧 record_start_pos_slot 补丁对已捕获
// 的图无效，漏传会让 decode 每步复用捕获时的位置（输出退化）。null = host 补丁回退。
void pack_rope_params(int32_t* p, int is_q, int num_h, int head_dim, int seq_len, float theta,
                      bool use_neox, DeviceType dev, int n_rot = 0,
                      const void* dev_dyn = nullptr);

// 添加一个 RoPE 节点并登记 start_pos 回填槽（漏登记会导致 decode 每步
// 复用构建时的位置 -> 输出退化）。
int emit_rope_node(const GraphBuildContext& bctx, int src_idx, int is_q, int num_h,
                   const DecodeKitConfig& kcfg);

// 添加 KV 写入 + K/V 读取三个节点。K/V 读取是 cpy 节点的输入依赖，
// 不能只靠索引顺序（写入快照先于读取会拿到旧数据）。
// ring buffer (SWA) 层自动退回切片视图: 其物理行序被旋转, 整块视图 +
// 线性 kv_len 会读错顺序。
// read_layer: 实际读取 KV 的层（默认 = 本层; Gemma4 的共享-KV 层无自有 KV,
//   从 n_layer_kv_from_start-1(全) / -2(SWA) 层的 store 读, 用以支持无闭包 typed）。
// do_write: 是否发射 KV 写节点（CPY_K / kv_cache.update）。共享-KV 层设 false
//   —— 它们只读不写, 否则会错误地往共享源的 store 重复写入。
// linear_window > 0: this layer's KV is a LINEAR (non-ring) store with a
// read-side SWA window of that many rows. The F16 path then feeds attention
// from the FP32 mirror through a RING_GATHER node in linear mode (last
// `linear_window` rows, logical order) instead of the FP16 store view. This is
// what Gemma4 needs with the default F16 KV cache: ring buffers are disabled
// there, and the imperative path enforces the window by slicing the FP32
// mirror. kv_len is clamped to the window via dev_dyn slot 2.
//
// fp32_mirror_view: force the F16 path to feed attention from the FP32 mirror
// (needed when the imperative attention consumes FP32 K/V, e.g. Gemma4's
// scaled_dot_product_attention_2d_gqa) rather than the FP16 fused-decode lane.
KVNodes emit_kv_nodes(const GraphBuildContext& bctx, int k_rope_idx, int v_idx,
                      bool full_view = true, int read_layer = -1, bool do_write = true,
                      int linear_window = 0, bool fp32_mirror_view = false);

// 添加 GQA 注意力节点并登记 kv_len 回填槽。
int emit_flash_attn_node(const GraphBuildContext& bctx, int q_rope_idx, const KVNodes& kv,
                         const DecodeKitConfig& kcfg);

// FFN 半段: ffn_norm -> (融合 up | gate+up+silu_mul) -> (融合 down+残差 | down+残差)。
// 输入是 attention 之后的 hidden（残差分支），返回本层最终输出节点。
// gelu=true 时走 GeGLU 路径（gelu(gate)*up，精确 erf GELU），用于 spark2_5 等
// ffn_type=GeGLU 的模型；默认 false 走 SiLUGated（silu(gate)*up），其余 builder 不变。
int emit_ffn(const GraphBuildContext& bctx, int after_attn_idx, bool gelu = false);

// Phase 11-B4: 在 q/k/v 三个投影之前发射一个"共享 x 量化"节点，让三个 GEMV
// 复用同一份 Q8_1 量化结果（省 2 次量化发射/层）。
// 仅当 (a) M==1（只有 gemv 路径会消费该槽）, (b) 三个权重同 dtype 且是已接入
// gemv_take_x_q8 的类型, (c) 没有设置可能改写分发的 env 时才发射 —— 否则槽
// 不会被消费，留在原地可能污染后续不相关的 matmul。
void maybe_emit_shared_x_quant(const GraphBuildContext& bctx, int normed_idx);

// 泛化版: ws 是共享同一份 normed x 的量化 GEMV 权重列表（例如 qwen35 GDN 的
// qkvz 四个投影）, uses 必须等于紧随其后的消费 GEMV 数（槽按 uses_left 计数
// 耗尽后清空; 不匹配会让槽残留, 可能污染复用同地址缓冲的后续 matmul）。
void maybe_emit_shared_x_quant_ws(const GraphBuildContext& bctx, int normed_idx,
                                  const std::vector<TensorPtr>& ws, int uses);

// 单层 CUDA Graph 捕获能力。让 builder（或 kit 自身的 dst 回退）能报告
// 「某一层为何不能捕获」, 例如量化 KV cache dtype 没有 dst 注入支持。这是
// WP4 方案 B（按层降级）的基础, 也是拒因诊断的核心信号。
enum class CaptureCapability {
    Ok = 0,
    NotCuda,             // 层构建在 CPU 上
    MultiToken,          // seq_len > 1（prefill）: CPY_K 只支持单行写
    KvDtypeUnsupported,  // 量化 KV cache dtype 无 dst 注入
};

std::string capture_capability_reason(CaptureCapability c);

// 给定构建上下文, 返回单层解码层的捕获能力。与 emit_kv_nodes 里的 dst 路径
// 门控保持一致（CUDA + 单 token + KV dtype ∈ {FP32, F16}）。
CaptureCapability query_layer_capture_capability(const GraphBuildContext& bctx);

// 全层解码模板: attn_norm -> QKV -> (QK_NORM) -> (gate split) -> RoPE -> KV
// -> GQA 注意力 -> (attn gate) -> 输出投影+残差 -> FFN+残差。
//
// 由上面的 kit 辅助函数顺序组合而成, 但通过 DecodeLayerHooks 暴露"与架构相关"
// 的那部分（权重访问器、RoPE 变体、QK-Norm、注意力输出门控、post-attn-norm、
// FFN 形态）, 让标准 GQA transformer 之外、但仍是"一个 RoPE+GQA 注意力 + 残差
// + FFN"结构的架构（lfm2 / lfm3 / qwen35 full-attn / spark25）也能复用同一套
// 骨架, 只需填 hooks 注入差异, 不必每人重写一份 build_layer。
//
// 默认值即 llama / qwen2 / deepseek 的标准 GQA 行为（wq/wk/wv/wo + 无 QK-Norm
// + 无门控 + SiLUGated FFN + CPU 融合 out_proj+残差）。其它架构在 builder 里
// 构造带差异的 hooks 即可。
struct DecodeLayerHooks {
    // QKV / 输出投影权重访问器: false = llama 系 wq/wk/wv/wo; true = lfm/qwen35
    // 系的 attn_q/attn_k/attn_v/attn_output。QKV bias (bq/bk/bv) 仅在 false 时附加。
    bool use_attn_qkv_accessors = false;

    // 可选 per-head Q/K RMS-Norm（lfm3 / qwen35 full-attn 的 attn_q_norm/k_norm）。
    bool use_qk_norm = false;

    // 可选 attention 输出门控。None = 无; HeadwiseMulHead = gate 经 SIGMOID_MUL_HEAD
    // 逐头乘（lfm3 / spark25）; SigmoidMul = gate 经 SIGMOID_MUL 标量乘（qwen35）。
    enum class AttnGate { None, HeadwiseMulHead, SigmoidMul };
    AttnGate attn_gate = AttnGate::None;

    // true: gate 张量由 Q 投影经 SPLIT_Q_GATE 切出（qwen35, 与 Q 同一次投影）;
    //       此时 attn_gate 必须 = SigmoidMul。
    // false: gate 是独立权重 attn_gate 对 normed 的投影（lfm3 / spark25）。
    bool attn_gate_from_q_split = false;

    // 可选 post-attention（sandwich）norm: 施加在 out_proj 输出上、残差相加之前
    // （lfm3）。false = 标准（out_proj 直接 + 残差）。
    bool post_attn_norm = false;

    // FFN 形态: false = SiLUGated（默认）; true = GeGLU（spark25）。
    bool ffn_gelu = false;

    // 允许 CPU decode 融合 out_proj+残差闭包（与 llama 手工路径一致）。
    bool allow_attn_proj_fused = true;

    // 自定义 RoPE: 返回 src 的 rope 节点下标。空 = 用 emit_rope_node（标准 /
    // MRoPE, 读 kcfg）。lfm3（ROPE_LFM3）/ spark25（ROPE_PARTIAL）覆盖此项。
    std::function<int(const GraphBuildContext&, int src_idx, int is_q, int num_h)> rope;

    // 自定义 FFN: 接收 attention 之后的 hidden, 返回本层最终输出节点。空 = 用
    // 内置 emit_ffn（ffn_gelu 控制 GeGLU/SiLUGated）。qwen35 覆盖为它特有的
    // post_attention_norm 尾段（emit_ffn_qwen35_tail）。
    std::function<int(const GraphBuildContext&, int after_attn_idx)> ffn;
};

int emit_decode_layer(const GraphBuildContext& bctx, const DecodeKitConfig& kcfg,
                      const DecodeLayerHooks& hooks = DecodeLayerHooks{});

// qwen35 专属 FFN 尾段: post_attention_norm -> gate/up -> silu*mul -> down + 残差,
// 含 CUDA M=1 融合内核分支（FORGE_FFN_FUSED opt-in）。与 qwen35 命令式路径逐位一致。
// 抽出到 kit 以便 qwen35 builder 的手工路径与 kit 路径共用同一份实现。
int emit_ffn_qwen35_tail(const GraphBuildContext& bctx, int after_attn_idx);

}  // namespace forge
