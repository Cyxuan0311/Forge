#pragma once

// BatchGraphRunner —— 批量 decode CUDA Graph 的通用骨架（②(3) 图捕获）。
//
// 从 Gemma4Engine 的内嵌实现解耦而来: runner 只负责模型无关的部分 --
// tier_for 分档、execs_ 档位执行体缓存、稳定缓冲管理、捕获协议（cuda_mem
// 私有池 scope + 侧流捕获 + Instantiate + 立即 launch）与逐步重放; 模型
// 相关的部分通过 BatchGraphHooks 注入:
//   usable —— 可用性检查（paged KV / 同设备 / KV dtype / 权重位置）
//   stage  —— 每步图外 staging（两相记账第一相 + host 表填充 + embed + H2D）
//   region —— 被捕获区间（layer 循环 + output norm + lm_head + 输出拷贝）
//   commit —— KV 写提交（游标推进）
//
// runner 拥有 GraphBatchState 与 pinned/device staging 缓冲; hooks 经 runner
// 的访问器读写它们。设备侧约定（d_pos/d_kv_len/d_kv_start/d_tables_*）由
// GraphBatchState（forward_request.h）定义, attention 侧的
// attend_paged_decode_batch 按它消费。
//
// 捕获协议（与解耦前逐字一致）: begin_capture 把分配器 free list 搬入私有池
// → warmup 真实执行一步（分配落私有池）→ 侧流 BeginCapture(Global) 复跑同
// 一段（同序分配→同地址, 漏 route 的 launch 打到 legacy 流会大声失效）→
// EndCapture → Instantiate → end_capture（私有池块保持独占直到整档重建或
// teardown）→ 立即 cudaGraphLaunch 产出本步真实输出。任何失败: 清理后整步
// 回退非图路径。

#include <cstddef>
#include <unordered_map>

#include "forge/inference/forward_request.h"

#ifdef USE_CUDA
#    include <cuda_runtime.h>
#else
// 非 CUDA 构建仅为可包含性保留: 与 cuda_runtime.h 的 typedef 保持一致。
typedef struct CUstream_st* cudaStream_t;
#endif

namespace forge {

struct InferenceBatch;

// 模型相关钩子。实现方（engine）持有其生命周期, 必须活得比 runner 久。
class BatchGraphHooks {
public:
    virtual ~BatchGraphHooks() = default;

    // 本批是否可走图路径（环境开关 FORGE_BATCH_GRAPH 由 runner 负责）。
    virtual bool usable(const InferenceBatch& batch) = 0;

    // 每步 staging: 失败返回 false, run() 静默回退非图路径（此时只做了
    // write_kv_seq 的一个子集, 非图回退路径的记账不受影响）。
    virtual bool stage(const InferenceBatch& batch, class BatchGraphRunner& runner) = 0;

    // warmup 与捕获复用的被捕获区间。s_out 为输出拷贝所在流（捕获时是侧流）。
    // 区间内不得有 host 侧存储记账 / pageable H2D / 未 route 的 launch。
    virtual void region(const InferenceBatch& batch, cudaStream_t s_out,
                        class BatchGraphRunner& runner) = 0;

    // 图 launch 之后的 KV 写提交（两相记账的第二相），读 h_pos 决定游标。
    virtual void commit(const InferenceBatch& batch, class BatchGraphRunner& runner) = 0;
};

class BatchGraphRunner {
public:
#ifdef USE_CUDA
    // hooks 生命周期由调用方管理。n_layers/hidden_dim/vocab 决定稳定缓冲
    // 尺寸; vocab 需按 tie_embeddings 解析后的 output weight 行数传入。
    BatchGraphRunner(BatchGraphHooks* hooks, int n_layers, int hidden_dim, int vocab);
    ~BatchGraphRunner();
    BatchGraphRunner(const BatchGraphRunner&) = delete;
    BatchGraphRunner& operator=(const BatchGraphRunner&) = delete;

    // 返回 nullptr 表示本批不可用/捕获失败/重放失败, 调用方回退非图路径。
    TensorPtr run(const InferenceBatch& batch);

    // ---- hooks 访问器 ----
    int rows_cap() const { return rows_cap_; }
    int n_layers() const { return n_layers_; }
    int vocab() const { return vocab_; }
    GraphBatchState& state() { return state_; }
    TensorPtr& hidden_in() { return hidden_in_; }
    TensorPtr& logits_out() { return logits_out_; }
    size_t hidden_row_bytes() const { return hidden_row_bytes_; }
    // pinned staging（常量地址, 图 launch 前 host 侧填充; runner 不解释内容）
    int32_t* h_ids() { return h_ids_; }
    int64_t* h_pos() { return h_pos_; }
    int32_t* h_kv_len() { return h_kv_len_; }
    int32_t* h_kv_start() { return h_kv_start_; }               // [2][rows_cap]
    const int32_t** h_tables_attn() { return h_tables_attn_; }  // [n_layers][rows_cap]
    const int32_t** h_tables_write() { return h_tables_write_; }
    // 设备 staging（指针已烤入图, 只刷新内容, 不重新分配）
    void* d_pos() { return d_pos_; }
    void* d_kv_len() { return d_kv_len_; }
    void* d_kv_start() { return d_kv_start_; }
    void* d_tables_attn() { return d_tables_attn_; }
    void* d_tables_write() { return d_tables_write_; }
#endif  // USE_CUDA

private:
#ifdef USE_CUDA
    static bool env_enabled();
    static int tier_for(int bs);
    bool do_capture(const InferenceBatch& batch, int tier);
    void destroy_graphs();
    void teardown();
    bool alloc_buffers(int rows);
    void free_buffers();

    // 档位图执行体缓存上限: 封顶连续批处理扫全值域时的 exec 显存。
    static constexpr size_t kMaxCachedTiers = 24;

    BatchGraphHooks* hooks_ = nullptr;
    int n_layers_ = 0;
    int hidden_dim_ = 0;
    int vocab_ = 0;

    bool disabled_ = false;
    int rows_cap_ = 0;
    size_t hidden_row_bytes_ = 0;
    GraphBatchState state_;

    TensorPtr hidden_in_;    // [rows_buf, hidden] 图输入稳定缓冲(按最大档分配)
    TensorPtr logits_out_;   // [rows_buf, vocab] 图输出稳定缓冲(按最大档分配)

    // pinned staging(host) — 常量地址, cudaGraphLaunch 前 H2D 刷新
    int32_t* h_ids_ = nullptr;
    int64_t* h_pos_ = nullptr;
    int32_t* h_kv_len_ = nullptr;
    int32_t* h_kv_start_ = nullptr;           // [2][rows_cap]
    const int32_t** h_tables_attn_ = nullptr; // [n_layers][rows_cap]
    const int32_t** h_tables_write_ = nullptr;

    // 设备 staging(分配器常量缓冲, 指针烤入图)
    void* d_pos_ = nullptr;
    void* d_kv_len_ = nullptr;
    void* d_kv_start_ = nullptr;
    void* d_tables_attn_ = nullptr;
    void* d_tables_write_ = nullptr;

    // 各档位(rows_cap -> exec)的图执行体缓存; 全部共享同一套稳定缓冲。
    std::unordered_map<int, cudaGraphExec_t> execs_;
    int rows_buf_ = 0;  // 稳定缓冲的行容量(= 迄今最大档位)
    cudaStream_t capture_stream_ = nullptr;
#endif  // USE_CUDA
};

}  // namespace forge
