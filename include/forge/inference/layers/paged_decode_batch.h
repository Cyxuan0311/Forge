#pragma once

// paged_kv_write_and_attend_rows —— 批量 decode 的 paged KV 写 + 逐行 paged
// flash attention（RoPE 之后调用）。Gemma4Attention::attend_paged_decode_batch
// 的写/读段在此通用化, 供 GenericEngine(llama 系)批量 decode 与 CUDA Graph
// 批量捕获共用; Gemma4 保留其带持久 scratch 的原实现。

#include "forge/tensor.h"

namespace forge {

class KVMemory;
class KVStorage;
struct InferenceBatch;
struct GraphBatchState;

// q_rope: 已过 RoPE 的 flat [rows, num_heads*head_dim] 设备张量;
// k_rope/v: 已过 RoPE(V 未经变换)的 flat [rows, kv_heads*head_dim] 设备张量。
// rows: 图模式恒为 gb->rows_cap(runner 补行), 非图模式 = batch.size()。
// window: SWA 段选择(空指针 = 全因果段, 与原行为一致):
//   - 图模式取 gb->d_kv_start 的第 kv_start_half 半([0]=全因果, [1]=SWA 窗口
//     起点, runner stage 时预上传); 非图模式优先 host_starts(逐行窗口起点,
//     numel = rows)。SWA 层语义: 可见段 [max(0, pos-n_swa+1), pos]。
// 图模式(gb 非空): 位置/页表/可见长度全部读 runner 预上传的设备数组
// (GraphBatchState), 捕获区内安全; KV 写只做 scatter, host 记账(容量/镜像/
// 游标)由 runner 在图外以 prepare/commit 两相完成。
// 非图模式(gb 空): 就地 staging 位置/长度/页表, KV 写走 kv_mem->write_kv
// (逐行, 含完整记账); kv_mem 为空时无法写, 返回 nullptr。
// 返回 nullptr = 前置条件不满足(CUDA 页池/dtype/设备不符), 调用方回退。
struct BatchKvWindow {
    int kv_start_half = 0;                 // 图模式: gb->d_kv_start 半段选择
    const int32_t* host_starts = nullptr;  // 非图模式: 逐行窗口起点(逻辑序列绝对索引)
    const float* sinks = nullptr;          // [num_heads] 设备 FP32, fp32 内核专用
};

TensorPtr paged_kv_write_and_attend_rows(KVMemory* kv_mem, KVStorage& st, int layer_idx,
                                         const TensorPtr& q_rope, const TensorPtr& k_rope,
                                         const TensorPtr& v, const InferenceBatch& batch,
                                         const GraphBatchState* gb, int rows, int num_heads,
                                         int num_kv_heads, int head_dim,
                                         const BatchKvWindow* window = nullptr);

}  // namespace forge
