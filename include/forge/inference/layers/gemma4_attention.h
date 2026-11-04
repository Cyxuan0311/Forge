#pragma once

// Gemma4Attention: Gemma4 的 attention。
//
// 从 Gemma4Engine::forward_layer 的 Q/K/V 投影、Q/K/V norm、Gemma4 RoPE、
// KV cache 更新和 attention 段抽出。SWA 与 full-attention 层的 head 维度差异、
// 无自有 KV 层复用其他层 KV 的规则都收敛在这里。
//
// 返回 attention 输出 (未过 wo)。

#include <vector>

#include "forge/inference/layer_execution_context.h"
#include "forge/kv_cache.h"
#include "forge/model.h"

namespace forge {

class KVMemory;
struct InferenceBatch;
struct GraphBatchState;

class Gemma4Attention {
public:
    explicit Gemma4Attention(KVCache& kv_cache) : kv_cache_(kv_cache) {}

    // full-attention 层的 Proportional RoPE 频率因子, 由 engine 在权重加载后注入。
    void set_rope_freqs(TensorPtr freqs) { rope_freqs_ = std::move(freqs); }

    // Paged KV 路由: 非空时写入经 KVMemory::write_kv (面向分页后端的统一入口,
    // 内部处理设备搬运与量化), 读取按 sequence 从 PagedKVStorage 物化。
    // nullptr = 连续 KVCache 路径 (默认)。
    void set_kv_memory(KVMemory* kv_mem) { kv_mem_ = kv_mem; }

    TensorPtr attend(const TensorPtr& normed, const LayerExecutionContext& lctx);

    // 多序列批量 decode (req.batch 非空且全部 item 为 1 token):
    // Q/K/V 投影与 per-head norm 在 flat [bs, dim] 上一次完成(行独立), 仅
    // RoPE / KV 写 / attention 按序列拆分。返回 flat [bs, num_heads*head_dim]。
    TensorPtr attend_batch(const TensorPtr& normed, const LayerExecutionContext& lctx);

private:
    // attend() 尾部的 KV 读取 + attention kernel 段: 为一条已过 RoPE 的 query
    // 序列解析 K/V(paged 按序列物化 / contiguous 读 filled rows, SWA 读侧窗口),
    // 执行 GQA attention。供 attend() 与 attend_batch() 共用。
    TensorPtr attend_kv(const TensorPtr& q_rope, const ModelConfig& cfg, int layer_idx,
                        int seq_id, int seq_len, bool is_swa_layer, bool has_kv,
                        int num_heads, int num_kv_heads, int head_dim, DeviceType dev);

    // 分页 decode 融合路径: 直接按 page 表读取 K/V 并执行 flash decode 内核,
    // 不再逐序列物化 K/V(物化是分页路径 decode 的主要开销: 每层每序列都要
    // 拷一遍整段窗口)。仅在单 token、CUDA 计算、CUDA 分页存储、K/V 同 dtype
    // 时可用; 返回 nullptr 表示不适用, 调用方回退到物化路径。
    // read_layer 是实际持有 KV 的层(无自有 KV 的层复用其他层)。
    TensorPtr attend_paged_decode(const TensorPtr& q_rope, const ModelConfig& cfg, int read_layer,
                                  int seq_id, int total_len, bool read_is_swa, int num_heads,
                                  int attn_num_kv_heads, int attn_head_dim, DeviceType dev);

    // 分页 prefill 融合路径: 与 attend_paged_decode 对称, 一次读完 page 表执行
    // 整段 query 的 tiled flash prefill。CUDA 分页池没有 host/device 行镜像
    // (read_window_* 只服务 host 池), 因此这条路径是页池搬到 CUDA 后 prefill
    // 的唯一可用读取方式。
    // SWA 层: 内核的 causal 与显式 mask 二选一, 所以窗口生效(总长超过 n_swa)
    // 时用缓存的 [q_len, kv_len] 带形加性 mask 精确复现窗口语义
    // (逐 query 下界 max(0, pos - n_swa + 1), 上界随 query 位置推进)。
    // 逐 query 下界(而非统一切掉前 total_len - n_swa 行)是关键: 统一切法会丢掉
    // 除最后一个 query 外所有 query 的最旧有效 key, 且当 prefill 块本身长于窗口时
    // 会让靠前的 query 可见集为空 -> 全 -inf -> NaN 输出。
    TensorPtr attend_paged_prefill(const TensorPtr& q_rope, const ModelConfig& cfg,
                                   int read_layer, int seq_id, int total_len, bool read_is_swa,
                                   int num_heads, int attn_num_kv_heads, int attn_head_dim,
                                   DeviceType dev);

    // 整批融合 decode: 一次 RoPE + 一次 rows*num_heads 的批式分页 decode 内核。
    // 每序列各发一次 attention 时, 网格只有 num_heads 个 block(小 GPU 上填不满
    // SM), 序列之间还只能串行 —— 这是 bs>1 时 attention 段不随批量扩展的原因。
    // 逐行参数(position / kv_len / kv_start / 页表指针)一律走设备数组, 使 launch
    // 形状与每步取值无关, 为后续按固定 B 捕获 CUDA Graph 留出前置条件。
    // 返回 nullptr 表示不适用(非 CUDA 页池 / 混合 KV dtype / 复用层几何不一致),
    // 调用方回退逐序列物化路径。
    // gb 非空 = CUDA Graph 捕获模式: 行数取 gb->rows_cap(补齐行), 全部逐行参数
    // 来自 runner 预上传的设备数组, KV 写用批式 scatter_rows(位置/页表运行期读),
    // 且不做任何 host 侧存储记账(捕获区内非法; runner 图外两相完成)。
    TensorPtr attend_paged_decode_batch(const TensorPtr& q, const TensorPtr& k,
                                        const TensorPtr& v, const InferenceBatch& batch,
                                        const ModelConfig& cfg, int layer_idx, bool is_swa_layer,
                                        bool has_kv, int num_heads, int num_kv_heads, int head_dim,
                                        float theta, const float* d_freq_factors,
                                        const GraphBatchState* gb = nullptr);

    // 批量 decode 的跨层固定 scratch: Q/K 的 RoPE 输出与逐行设备参数数组。
    // grow-only, 地址跨步恒定 —— 捕获图重放读的正是这些地址。
    struct BatchScratch {
        void* d_pos = nullptr;       // int64_t [rows]: 每序列当前位置
        void* d_kv_len = nullptr;    // int32_t [rows]: 每序列可见 KV 长度
        void* d_kv_start = nullptr;  // int32_t [rows]: SWA 逐行窗口起点
        void* d_page_ids = nullptr;  // const int32_t* [rows]: 每序列页表
        int rows = 0;                 // 上述设备数组的容量
        int q_elems = 0;              // q_rope 每行元素数
        int k_elems = 0;              // k_rope 每行元素数
        TensorPtr q_rope;             // [rows, num_heads * head_dim] FP32 CUDA
        TensorPtr k_rope;             // [rows, num_kv_heads * head_dim] FP32 CUDA
        ~BatchScratch();
        bool reserve(int n_rows, int q_elems, int k_elems);
    };
    BatchScratch batch_scratch_;
    // 三个逐行标量数组跨层通常不变(只有页表指针每层不同), 相同则不重复 H2D。
    std::vector<int64_t> last_pos_;
    std::vector<int32_t> last_kv_len_;
    std::vector<int32_t> last_kv_start_;

    KVCache& kv_cache_;
    KVMemory* kv_mem_ = nullptr;
    TensorPtr rope_freqs_;
    TensorPtr rope_freqs_cpu_;
};


}  // namespace forge
