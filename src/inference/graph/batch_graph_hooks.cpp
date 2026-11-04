#include "forge/inference/graph/batch_graph_hooks.h"

#ifdef USE_CUDA

#include <algorithm>
#include <cstring>

#include "forge/engines/transformer_engine.h"
#include "forge/inference_batch.h"
#include "forge/logger.h"
#include "forge/model.h"
#include "forge/operators.h"

namespace forge {

// =========================================================================
// 五引擎共享的批式图钩子。与解耦前各引擎内嵌实现逐字等价; 模型差异点全部
// 走 TransformerEngine::batch_graph_* 虚函数(默认实现 = llama 系 plain 行为):
//   batch_decode_supported      —— 架构门控(各引擎原有)
//   batch_graph_extra_gates     —— 捕获安全 gate(MoE fused/rope 旋转等)
//   batch_graph_layer_has_kv    —— 共享 KV 布局的层过滤(gemma4)
//   batch_graph_kv_read_layer   —— 共享 KV 的读层映射(gemma4 from-1/-2)
//   batch_graph_embed           —— plain lookup / gemma4 per-layer embedding
//   batch_graph_head            —— norm + lm_head(+bias/后处理)
// =========================================================================

bool CommonBatchGraphHooks::usable(const InferenceBatch& batch) {
    TransformerEngine& e = eng_;
    if (!batch.is_decode() || batch.size() < 2)
        return false;
    const auto& cfg = e.model_.config();
    if (!e.batch_decode_supported(cfg))
        return false;
    if (!e.batch_graph_extra_gates(batch))
        return false;
    if (!e.kv_memory_ || !e.kv_memory_->is_paged())
        return false;
    KVStorage& st = e.kv_memory_->storage();
    if (!st.is_cuda() || st.page_size() <= 0)
        return false;
    if (!batch_kv_dtype_supported(st))
        return false;
    // runner 要求全部层在同一 CUDA 设备(逐层跳设备的 transfer 不可捕获),
    // 且输出 norm / lm_head 在设备上。
    const DeviceTarget dev0 = e.layer_device_target(0);
    if (!dev0.is_cuda())
        return false;
    for (int i = 0; i < cfg.num_layers; ++i) {
        DeviceTarget t = e.layer_device_target(i);
        if (!t.is_cuda() || t.device_id != dev0.device_id)
            return false;
    }
    if (!e.weights_.output_norm || e.weights_.output_norm->device() != DeviceType::CUDA)
        return false;
    TensorPtr ow = e.weights_.output_weight;
    if (!ow && cfg.tie_embeddings)
        ow = e.weights_.token_embedding;
    if (!ow || ow->device() != DeviceType::CUDA)
        return false;
    for (const auto& item : batch.items) {
        if (item.seq_id < 0)
            return false;
    }
    return true;
}

// ---- 每步 staging: prepare + host 表 + embed + hidden_in + H2D ----
bool CommonBatchGraphHooks::stage(const InferenceBatch& batch, BatchGraphRunner& g) {
    TransformerEngine& e = eng_;
    const auto& cfg = e.model_.config();
    // usable() 已保证 paged KV; 两相记账 API 在 PagedKVStorage 上。
    PagedKVStorage& st = static_cast<PagedKVStorage&>(e.kv_memory_->storage());
    const int bs = batch.size();
    const int rows_cap = g.rows_cap();
    int64_t* h_pos = g.h_pos();
    int32_t* h_ids = g.h_ids();
    int32_t* h_kv_len = g.h_kv_len();
    int32_t* h_kv_start = g.h_kv_start();  // [2][rows_cap]
    const int32_t** h_tables_attn = g.h_tables_attn();
    const int32_t** h_tables_write = g.h_tables_write();

    for (int i = 0; i < bs; ++i) {
        const auto& item = batch.items[static_cast<size_t>(i)];
        const int64_t pos = item.positions.empty() ? item.start_pos : item.positions[0];
        h_pos[i] = pos;
        h_ids[i] = item.tokens[0];
        h_kv_len[i] = static_cast<int32_t>(pos + 1);
        h_kv_start[i] = 0;  // [0] 半 = 全因果段
        // [1] 半 = SWA 窗口起点(SWA 层消费); 无 SWA 架构(n_swa==0, 门控排除)
        // 退化为 0, 与原 generic/phimoe/flint 的恒 0 填充等价。
        h_kv_start[rows_cap + i] =
            cfg.n_swa > 0
                ? static_cast<int32_t>(std::max<int64_t>(0, pos + 1 - cfg.n_swa))
                : 0;
    }
    // 补行 = 复制 row0: 同 id/同 pos → 行独立算子产出与 row0 逐位相同的
    // 数据, KV 写落在 row0 的 (seq,pos) 上是幂等覆写。
    for (int i = bs; i < rows_cap; ++i) {
        h_pos[i] = h_pos[0];
        h_ids[i] = h_ids[0];
        h_kv_len[i] = h_kv_len[0];
        h_kv_start[i] = h_kv_start[0];
        h_kv_start[rows_cap + i] = h_kv_start[rows_cap];
    }

    // 两相记账的第一相(容量/镜像/归档页), 并为每层收集页表。
    // prepare 只对有自有 KV 的层做(共享-KV 布局只读不写, gemma4)。
    for (int layer = 0; layer < g.n_layers(); ++layer) {
        if (!e.batch_graph_layer_has_kv(layer))
            continue;
        for (int i = 0; i < bs; ++i) {
            const auto& item = batch.items[static_cast<size_t>(i)];
            if (!st.prepare_decode_write(layer, item.seq_id, h_pos[i]))
                return false;
        }
    }
    // 读页表按 attention 的 read_layer 映射填(无自有 KV 的层读别的层);
    // prepare 已把页表镜像刷好, upload 只解析设备指针(幂等, 同层只解析一次)。
    for (int layer = 0; layer < g.n_layers(); ++layer) {
        const int read_layer = e.batch_graph_kv_read_layer(layer);
        if (read_layer < 0)
            return false;
        const bool has_kv = e.batch_graph_layer_has_kv(layer);
        for (int i = 0; i < bs; ++i) {
            const auto& item = batch.items[static_cast<size_t>(i)];
            const int32_t* t = st.upload_seq_page_table(read_layer, item.seq_id);
            if (!t)
                return false;
            h_tables_attn[static_cast<size_t>(read_layer) * rows_cap + i] = t;
            if (has_kv) {
                h_tables_write[static_cast<size_t>(layer) * rows_cap + i] =
                    read_layer == layer
                        ? t
                        : st.upload_seq_page_table(layer, item.seq_id);
            }
        }
        for (int i = bs; i < rows_cap; ++i) {  // 补行复制 row0
            h_tables_attn[static_cast<size_t>(read_layer) * rows_cap + i] =
                h_tables_attn[static_cast<size_t>(read_layer) * rows_cap];
            if (has_kv)
                h_tables_write[static_cast<size_t>(layer) * rows_cap + i] =
                    h_tables_write[static_cast<size_t>(layer) * rows_cap];
        }
    }

    // ---- embed 在图外(行独立, 行数恒 rows_cap; 引擎差异: gemma4 的
    //      per-layer embedding + ple 稳定设备缓冲在 override 内就绪) ----
    auto flat_ids = std::make_shared<Tensor>(DataType::INT32,
                                             std::vector<int64_t>{rows_cap},
                                             DeviceType::CPU);
    std::memcpy(flat_ids->data(), h_ids, sizeof(int32_t) * static_cast<size_t>(rows_cap));
    const DeviceTarget dev = e.layer_device_target(0);
    auto ids_on_dev = e.transfer_hidden(flat_ids, dev);
    TensorPtr hidden = e.batch_graph_embed(ids_on_dev, rows_cap);
    if (!hidden)
        return false;
    if (hidden->device() != dev.type)
        hidden = e.transfer_hidden(hidden, dev);
    cudaMemcpyAsync(g.hidden_in()->data(), hidden->data(),
                    g.hidden_row_bytes() * rows_cap, cudaMemcpyDeviceToDevice, 0);

    // ---- staging H2D(stream 0, 先于图 launch, 天然有序) ----
    cudaMemcpyAsync(g.d_pos(), h_pos, sizeof(int64_t) * rows_cap, cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(g.d_kv_len(), h_kv_len, sizeof(int32_t) * rows_cap,
                    cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(g.d_kv_start(), h_kv_start, sizeof(int32_t) * 2 * rows_cap,
                    cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(g.d_tables_attn(),
                    h_tables_attn, sizeof(void*) * g.n_layers() * rows_cap,
                    cudaMemcpyHostToDevice, 0);
    cudaMemcpyAsync(g.d_tables_write(),
                    h_tables_write, sizeof(void*) * g.n_layers() * rows_cap,
                    cudaMemcpyHostToDevice, 0);
    return true;
}

void CommonBatchGraphHooks::commit(const InferenceBatch& batch, BatchGraphRunner& g) {
    TransformerEngine& e = eng_;
    PagedKVStorage& st = static_cast<PagedKVStorage&>(e.kv_memory_->storage());
    const int bs = batch.size();
    const int64_t* h_pos = g.h_pos();
    for (int layer = 0; layer < g.n_layers(); ++layer) {
        if (!e.batch_graph_layer_has_kv(layer))
            continue;  // 共享-KV 层只读不写, 无游标可推进
        for (int i = 0; i < bs; ++i) {
            const auto& item = batch.items[static_cast<size_t>(i)];
            st.commit_decode_write(layer, item.seq_id, h_pos[i]);
        }
    }
}

// ---- 被捕获区间(warmup 与 capture 复用同一段代码) ----
void CommonBatchGraphHooks::region(const InferenceBatch& batch, cudaStream_t s_out,
                                   BatchGraphRunner& g) {
    TransformerEngine& e = eng_;
    // last_hidden_ 指向上一次 warmup 区间内的池块: 置空让它先归还私有池,
    // 否则 capture 步的第一次分配会 miss → 活跃捕获内 cudaMalloc。
    e.last_hidden_ = nullptr;

    ForwardRequest breq = ForwardRequest::from_hidden(
        g.rows_cap(), batch.items[0].start_pos, batch.items[0].seq_id);
    breq.batch = &batch;
    breq.batch_graph = &g.state();

    TensorPtr h = g.hidden_in();
    for (int layer = 0; layer < g.n_layers(); ++layer) {
        DeviceTarget d = e.layer_device_target(layer);
        h = e.transfer_hidden(h, d);
        h = e.forward_layer(h, e.make_layer_context(layer, breq, d));
    }
    // head: 输出 norm + lm_head(+ 引擎特有 bias/logit 后处理)。region 内
    // 不回填 last_hidden_(set_last_hidden=false; generic/gemma4 的 head
    // override 自行决定, 与解耦前一致)。
    h = e.batch_graph_head(std::move(h), e.model_.config(), /*set_last_hidden=*/false);
    // 稳定输出: 拷进 logits_out(捕获模式下这是一个 memcpy 节点)。
    cudaMemcpyAsync(g.logits_out()->data(), h->data(),
                    sizeof(float) * static_cast<size_t>(g.rows_cap()) * g.vocab(),
                    cudaMemcpyDeviceToDevice, s_out);
}

}  // namespace forge

#endif  // USE_CUDA
