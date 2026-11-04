#pragma once

// CommonBatchGraphHooks —— 批式 decode CUDA Graph 的共享钩子实现。
//
// 从五个引擎(generic/phimoe/mellum/flint/gemma4)各自内嵌的 BatchGraphHooksImpl
// 上收而来。模型无关的不变量全部在这里(与解耦前逐字等价):
//   usable —— decode/bs/paged/dtype/全层同 CUDA 设备/head 权重位置 + 引擎
//             差异 gate(batch_decode_supported + batch_graph_extra_gates)
//   stage  —— 两相记账第一相(prepare_decode_write) + host 表填充(pos/ids/
//             kv_len/kv_start 含 SWA 窗口公式 + 补行复制 row0) + 页表收集
//             (read_layer 映射) + embed + staging H2D
//   commit —— 两相记账第二相(commit_decode_write 游标推进, has_kv 过滤)
//   region —— 被捕获区间: layer 循环 + head(batch_graph_head) + logits_out
//             稳定拷贝
//
// 引擎差异点经 TransformerEngine 的 batch_graph_* 虚函数注入(见
// transformer_engine.h), 本类是 TransformerEngine 的 friend。
//
// 设备侧约定(d_pos/d_kv_len/d_kv_start/d_tables_*)由 GraphBatchState
// (forward_request.h)定义, attention 侧的 attend_paged_decode_batch 按它消费。

#include "forge/inference/graph/batch_graph_runner.h"

#include "forge/kv_storage.h"

namespace forge {

class TransformerEngine;

// 批式 paged attention 融合内核按 K/V 同 dtype 解析行宽; 与
// paged_kv_write_and_attend_rows 的白名单保持一致, 供公共 gate 与
// hooks usable() 共用(门控先行, 不支持即整批走逐序列路径)。
// (原为 generic/phimoe/mellum/flint 四个引擎 cpp 内的逐字重复。)
inline bool batch_kv_dtype_supported(const KVStorage& st) {
    if (st.kv_type_k() != st.kv_type_v())
        return false;
    switch (st.kv_type_k()) {
    case KVCacheDType::FP32:
    case KVCacheDType::F16:
    case KVCacheDType::Q8_0:
    case KVCacheDType::Q4_0:
    case KVCacheDType::FP8_E4M3:
    case KVCacheDType::FP8_E5M2:
        return true;
    default:
        return false;
    }
}

class CommonBatchGraphHooks final : public BatchGraphHooks {
public:
    // 引擎持有其生命周期, 必须活得比 runner 久。
    explicit CommonBatchGraphHooks(TransformerEngine& e) : eng_(e) {}

    bool usable(const InferenceBatch& batch) override;
    bool stage(const InferenceBatch& batch, BatchGraphRunner& runner) override;
    void commit(const InferenceBatch& batch, BatchGraphRunner& runner) override;
    void region(const InferenceBatch& batch, cudaStream_t s_out,
                BatchGraphRunner& runner) override;

private:
    TransformerEngine& eng_;
};

}  // namespace forge
