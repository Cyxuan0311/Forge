#include "forge/inference/layers/paged_decode_batch.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "forge/cuda_kernels.h"
#include "forge/cuda_mem_pool.h"
#include "forge/inference/forward_request.h"
#include "forge/inference_batch.h"
#include "forge/kv_cache.h"
#include "forge/kv_cache_dtype.h"
#include "forge/kv_memory.h"
#include "forge/logger.h"

namespace forge {

TensorPtr paged_kv_write_and_attend_rows(KVMemory* kv_mem, KVStorage& st, int layer_idx,
                                         const TensorPtr& q_rope, const TensorPtr& k_rope,
                                         const TensorPtr& v, const InferenceBatch& batch,
                                         const GraphBatchState* gb, int rows, int num_heads,
                                         int num_kv_heads, int head_dim,
                                         const BatchKvWindow* window) {
#ifdef USE_CUDA
    if (rows <= 0 || num_heads <= 0 || num_kv_heads <= 0)
        return nullptr;
    if (!st.is_cuda() || st.page_size() <= 0)
        return nullptr;
    if (!q_rope || !k_rope || !v || q_rope->device() != DeviceType::CUDA ||
        k_rope->device() != DeviceType::CUDA || v->device() != DeviceType::CUDA)
        return nullptr;

    // 融合内核按 K/V 同 dtype 解析行宽; 其它组合回退。
    const KVCacheDType tk = st.kv_type_k();
    const KVCacheDType tv = st.kv_type_v();
    if (tk != tv)
        return nullptr;
    switch (tk) {
    case KVCacheDType::FP32:
    case KVCacheDType::F16:
    case KVCacheDType::Q8_0:
    case KVCacheDType::Q4_0:
    case KVCacheDType::Q4_K:
    case KVCacheDType::FP8_E4M3:
    case KVCacheDType::FP8_E5M2:
        break;
    default:
        return nullptr;
    }

    const int kv_dim = num_kv_heads * head_dim;
    const int page_size = st.page_size();
    const size_t row_bytes = KVCache::block_nbytes(tk, kv_dim);
    // SWA ring: the layer's page table is a fixed-size ring of `ring_pages`
    // entries. 0 means a legacy (absolute-indexed) page table. Gated behind
    // FORGE_SWA_RING at the storage layer (see kv_storage.cpp).
    const int ring_pages = st.ring_pages(layer_idx);

    // ---- 逐行位置 ----
    const int64_t* d_positions = nullptr;
    // 非图模式 staging(池块, 函数末归还; 内核同流异步, 复用按流序安全)。
    struct RawBuf {
        void* p = nullptr;
        ~RawBuf() {
            if (p)
                cuda_mem::deallocate(p);
        }
    } pos_raw, len_raw, start_raw, tables_raw;
    const size_t rc = static_cast<size_t>(rows);
    if (gb) {
        // 图模式: 位置数组由 runner 每步刷新, 这里只读。
        d_positions = gb->d_pos;
    } else {
        std::vector<int64_t> pos(rc);
        for (int i = 0; i < rows; ++i) {
            const auto& item = batch.items[static_cast<size_t>(i)];
            pos[static_cast<size_t>(i)] =
                item.positions.empty() ? item.start_pos : item.positions[0];
        }
        pos_raw.p = cuda_mem::allocate(sizeof(int64_t) * rc);
        if (!pos_raw.p)
            return nullptr;
        cudaMemcpy(pos_raw.p, pos.data(), sizeof(int64_t) * rc, cudaMemcpyHostToDevice);
        d_positions = static_cast<const int64_t*>(pos_raw.p);
    }

    // ---- KV 写: 每序列一 token ----
    if (gb) {
        // 图模式: 一个批式 scatter(位置/页表运行期读自设备数组, launch 形状
        // 恒定)。host 记账由 runner 两相完成, 捕获区内不做任何存储 host 调用。
        cuda::launch_kv_scatter_rows(
            static_cast<const float*>(k_rope->data()), static_cast<const float*>(v->data()),
            st.d_key_page_ptrs(layer_idx), st.d_value_page_ptrs(layer_idx),
            gb->d_tables_write + static_cast<size_t>(layer_idx) * rows, gb->d_pos, rows,
            page_size, kv_dim,             KVCache::block_nbytes(st.kv_type_k(), kv_dim),
            KVCache::block_nbytes(st.kv_type_v(), kv_dim), tk, tv, 0, ring_pages);
    } else {
        if (!kv_mem)
            return nullptr;
        for (int i = 0; i < rows; ++i) {
            const auto& item = batch.items[static_cast<size_t>(i)];
            auto k_row = std::make_shared<Tensor>(k_rope->slice(0, i, i + 1));
            auto v_row = std::make_shared<Tensor>(v->slice(0, i, i + 1));
            if (!kv_mem->write_kv(layer_idx, item.seq_id,
                                  item.positions.empty() ? item.start_pos : item.positions[0], 1,
                                  k_row, v_row)) {
                // 页池耗尽 = 该上下文已装不下, 与逐序列路径同语义: 大声失败,
                // 而不是让回退路径在部分写入的 KV 上继续(静默出错码)。
                throw std::runtime_error(
                    "paged batch decode: KV write failed at layer " + std::to_string(layer_idx) +
                    " (page pool exhausted)");
            }
        }
    }

    // ---- 写入之后的逐行可见长度与页表(必须先写后取, 新 token 在本层可见) ----
    int max_len = 0;
    void* const* k_pages = nullptr;
    const int32_t* const* d_tables = nullptr;
    const int* d_len = nullptr;
    const int* d_start = nullptr;
    if (gb) {
        k_pages = st.d_key_page_ptrs(layer_idx);
        d_tables = gb->d_tables_attn + static_cast<size_t>(layer_idx) * rows;
        d_len = gb->d_kv_len;
        // SWA 段选择: window->kv_start_half 指定 d_kv_start 的半段
        // ([0]=全因果, [1]=SWA 窗口起点); 全因果(空 window)用 [0]。
        const int* d_start = gb->d_kv_start;
        if (window && window->kv_start_half != 0 && gb->rows_cap > 0)
            d_start = gb->d_kv_start + window->kv_start_half * gb->rows_cap;
        max_len = st.max_seq_len();
    } else {
        std::vector<int32_t> kv_len(rc);
        std::vector<int32_t> kv_start(rc, 0);
        std::vector<const int32_t*> tables(rc);
        for (int i = 0; i < rows; ++i) {
            const int sid = batch.items[static_cast<size_t>(i)].seq_id;
            const int total = sid >= 0 ? st.seq_filled(layer_idx, sid) : st.filled(layer_idx);
            const int32_t* table = st.upload_seq_page_table(layer_idx, sid);
            if (total <= 0 || !table)
                return nullptr;  // 空视图(还没有任何 KV)
            tables[static_cast<size_t>(i)] = table;
            kv_len[static_cast<size_t>(i)] = total;
            // SWA: 非图模式用调用方提供的逐行窗口起点(全因果段 = 恒 0)。
            if (window && window->host_starts)
                kv_start[static_cast<size_t>(i)] = window->host_starts[i];
            max_len = std::max(max_len, total);
        }
        len_raw.p = cuda_mem::allocate(sizeof(int32_t) * rc);
        start_raw.p = cuda_mem::allocate(sizeof(int32_t) * rc);
        tables_raw.p = cuda_mem::allocate(sizeof(void*) * rc);
        if (!len_raw.p || !start_raw.p || !tables_raw.p)
            return nullptr;
        cudaMemcpy(len_raw.p, kv_len.data(), sizeof(int32_t) * rc, cudaMemcpyHostToDevice);
        cudaMemcpy(start_raw.p, kv_start.data(), sizeof(int32_t) * rc, cudaMemcpyHostToDevice);
        cudaMemcpy(tables_raw.p, tables.data(), sizeof(void*) * rc, cudaMemcpyHostToDevice);
        d_len = static_cast<const int*>(len_raw.p);
        d_start = static_cast<const int*>(start_raw.p);
        d_tables = static_cast<const int32_t* const*>(tables_raw.p);
        k_pages = st.d_key_page_ptrs(layer_idx);
    }
    void* const* v_pages = st.d_value_page_ptrs(layer_idx);
    if (!k_pages || !v_pages)
        return nullptr;

    auto out = std::make_shared<Tensor>(DataType::FP32,
                                        std::vector<int64_t>{rows, num_heads * head_dim},
                                        DeviceType::CUDA);
    const float* Q = static_cast<const float*>(q_rope->data());
    float* O = static_cast<float*>(out->data());

    // sinks 语义由带 sinks 的行内核实现(fp32 / q8_0 — 后者是 RequestScheduler
    // 路径的默认 KV dtype, flint 经此运行); 其他 dtype 带 sinks 直接回退
    // (nullptr), 不静默吞掉语义。
    if (window && window->sinks && tk != KVCacheDType::FP32 && tk != KVCacheDType::Q8_0)
        return nullptr;
#define FORGE_PAGED_DECODE_ROWS(LAUNCH_FN)                                                    \
    LAUNCH_FN(Q, k_pages, v_pages, d_tables, O, rows, d_len, d_start, num_heads,              \
              num_kv_heads, head_dim, page_size, row_bytes, max_len, ring_pages, 0)
#define FORGE_PAGED_DECODE_ROWS_SINKS(LAUNCH_FN)                                              \
    LAUNCH_FN(Q, k_pages, v_pages, d_tables, O, rows, d_len, d_start, num_heads,              \
              num_kv_heads, head_dim, page_size, row_bytes, max_len, 0,                       \
              window ? window->sinks : nullptr, ring_pages)

    switch (tk) {
    case KVCacheDType::FP32:
        FORGE_PAGED_DECODE_ROWS_SINKS(
            cuda::launch_paged_flash_attention_gqa_decode_rows_fp32_sinks);
        break;
    case KVCacheDType::F16:
        FORGE_PAGED_DECODE_ROWS(cuda::launch_paged_flash_attention_gqa_decode_rows_f16);
        break;
    case KVCacheDType::Q8_0:
        if (window && window->sinks)
            FORGE_PAGED_DECODE_ROWS_SINKS(
                cuda::launch_paged_flash_attention_gqa_decode_rows_q8_0_sinks);
        else
            FORGE_PAGED_DECODE_ROWS(cuda::launch_paged_flash_attention_gqa_decode_rows_q8_0);
        break;
    case KVCacheDType::Q4_0:
        FORGE_PAGED_DECODE_ROWS(cuda::launch_paged_flash_attention_gqa_decode_rows_q4_0);
        break;
    case KVCacheDType::Q4_K:
        FORGE_PAGED_DECODE_ROWS(cuda::launch_paged_flash_attention_gqa_decode_rows_q4_k);
        break;
    case KVCacheDType::FP8_E4M3:
        FORGE_PAGED_DECODE_ROWS(cuda::launch_paged_flash_attention_gqa_decode_rows_fp8_e4m3);
        break;
    case KVCacheDType::FP8_E5M2:
        FORGE_PAGED_DECODE_ROWS(cuda::launch_paged_flash_attention_gqa_decode_rows_fp8_e5m2);
        break;
    default:
        return nullptr;
    }
#undef FORGE_PAGED_DECODE_ROWS

    return out;
#else
    (void)kv_mem;
    (void)st;
    (void)layer_idx;
    (void)q_rope;
    (void)k_rope;
    (void)v;
    (void)batch;
    (void)gb;
    (void)rows;
    (void)num_heads;
    (void)num_kv_heads;
    (void)head_dim;
    return nullptr;
#endif
}

}  // namespace forge
