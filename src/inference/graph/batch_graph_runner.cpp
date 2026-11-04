#include "forge/inference/graph/batch_graph_runner.h"

#ifdef USE_CUDA

#include <cstdlib>
#include <cstring>

#include "forge/cuda_mem_pool.h"
#include "forge/cuda_stream_route.h"
#include "forge/inference_batch.h"
#include "forge/logger.h"

namespace forge {

// =========================================================================
// BatchGraphRunner —— ②(3) 图捕获: 按档位 rows_cap(小 bs 精确, 大 bs 阶梯)
// 把 hooks->region 划定的"layer 循环 + output norm + lm_head + logit 后处理"
// 捕获成 CUDA Graph, 逐步重放; 各档执行体缓存于 execs_, 共享同一套稳定缓冲。
//
// 图外每步(常规路径不变量全部保留):
//   1. hooks->stage: prepare_decode_write(容量/镜像) + 逐行 staging(host 算
//      kv_len/kv_start) + embed + ensure_ple_dev + staging H2D
//   2. cudaGraphLaunch(stream 0)
//   3. hooks->commit: commit_decode_write(游标推进) + 拷出前 bs 行 logits
// =========================================================================

BatchGraphRunner::BatchGraphRunner(BatchGraphHooks* hooks, int n_layers, int hidden_dim,
                                   int vocab)
    : hooks_(hooks), n_layers_(n_layers), hidden_dim_(hidden_dim), vocab_(vocab) {}

BatchGraphRunner::~BatchGraphRunner() {
    teardown();
}

bool BatchGraphRunner::env_enabled() {
    static const bool v = std::getenv("FORGE_BATCH_GRAPH") != nullptr;
    return v;
}

// 档位: 小批量(bs<=16)精确捕获(零补行, matmul M 维与基线一致); 更大批量
// 按 ~1.25x 阶梯(20,25,31,38,...)取档, 最坏补行比例 25%(对比 2 的幂阶梯
// 的最坏 2x)。hooks->usable() 已保证 bs >= 2。
int BatchGraphRunner::tier_for(int bs) {
    if (bs <= 16)
        return bs;
    int t = 20;
    while (t < bs)
        t += t / 4;
    return t;
}

TensorPtr BatchGraphRunner::run(const InferenceBatch& batch) {
    if (disabled_ || !env_enabled() || !hooks_->usable(batch))
        return nullptr;
    const int bs = batch.size();
    // 分档捕获: 小 bs 精确、大 bs 阶梯(见 tier_for)。各档图执行体缓存于
    // execs_, 共享同一套稳定缓冲(按最大档分配, 小档图只使用前缀行)。
    int tier = tier_for(bs);
    // 档位缓存上限: 连续批处理下 bs 会扫过整个值域, 每个档位一次
    // instantiate 的 exec 显存需要封顶; 超限后复用最小的 >=bs 已缓存档。
    // 找不到 >=bs 的缓存档时忽略上限照常捕获新档(rows < bs 的图会截断
    // 输出, 正确性优先, 上限只是软约束)。
    if (execs_.find(tier) == execs_.end() && execs_.size() >= kMaxCachedTiers) {
        int best = -1;
        for (const auto& [rows, ex] : execs_) {
            if (rows >= bs && (best < 0 || rows < best))
                best = rows;
        }
        if (best > 0)
            tier = best;
    }
    // 需要更大档位: 图地址烤入了缓冲指针, 缓冲按最大档分配, 因此整体
    // 重建(先销毁全部 exec, 再 free_buffers, 最后 release_capture --
    // 私有池协议要求 exec 全部消亡后释放)。
    if (tier > rows_buf_ && rows_buf_ > 0) {
        destroy_graphs();
        free_buffers();
        cuda_mem::release_capture();
        rows_buf_ = 0;
    }
    rows_cap_ = tier;
    state_.rows_cap = tier;
    auto it = execs_.find(tier);
    if (it != execs_.end()) {
        // staging(含 prepare): 失败时只做了 write_kv_seq 的一个子集,
        // 非图回退路径的记账不受影响。
        if (!hooks_->stage(batch, *this))
            return nullptr;
        cudaError_t err = cudaGraphLaunch(it->second, 0);
        if (err != cudaSuccess) {
            LOG_WARN("BatchGraphRunner: cudaGraphLaunch failed: " +
                     std::string(cudaGetErrorString(err)));
            // 只销毁该档 exec: 其他档的私有池块仍被各自图引用,
            // 此处不能 release_capture。
            cudaGraphExecDestroy(it->second);
            execs_.erase(it);
            return nullptr;
        }
    } else {
        // do_capture 内部完成 staging + warmup + 捕获 + 立即 launch(产出
        // 本步真实输出与 KV 写)。
        if (!do_capture(batch, tier)) {
            LOG_WARN("BatchGraphRunner: capture failed, disabling graph decode "
                     "(falling back to the imperative path)");
            disabled_ = true;
            return nullptr;
        }
    }
    hooks_->commit(batch, *this);

    // 拷出前 bs 行(补行输出是复制的 row0 输入产生的数据, 不外泄)。
    auto out = std::make_shared<Tensor>(DataType::FP32,
                                        std::vector<int64_t>{bs, vocab_},
                                        DeviceType::CUDA);
    cudaMemcpyAsync(out->data(), logits_out_->data(),
                    sizeof(float) * static_cast<size_t>(bs) * vocab_,
                    cudaMemcpyDeviceToDevice, 0);
    return out;
}

bool BatchGraphRunner::do_capture(const InferenceBatch& batch, int tier) {
    rows_cap_ = tier;
    state_.rows_cap = rows_cap_;

    if (!capture_stream_ && cudaStreamCreate(&capture_stream_) != cudaSuccess)
        return false;
    // 稳定缓冲按首次档位分配(地址将烤入本档图); 小档图复用大缓冲的
    // 前缀行, 更大档位由 run() 整体重建。
    if (!hidden_in_) {
        if (!alloc_buffers(rows_cap_))
            return false;
        rows_buf_ = rows_cap_;
    }
    // 本步 staging 先行(warmup 需要 prepare/表/embed 都就绪)。
    if (!hooks_->stage(batch, *this))
        return false;

    // 私有池 scope: warmup 真实执行(分配落私有池), 捕获步同序命中同地址。
    cuda_mem::begin_capture();
    cudaGraph_t g = nullptr;
    cudaGraphExec_t ex = nullptr;
    bool ok = false;
    hooks_->region(batch, 0, *this);  // warmup: 真实执行(KV 写 + 本步 warmup 输出)
    do {
        cudaError_t err =
            cudaStreamBeginCapture(capture_stream_, cudaStreamCaptureModeGlobal);
        if (err != cudaSuccess) {
            LOG_WARN("BatchGraphRunner: cudaStreamBeginCapture failed: " +
                     std::string(cudaGetErrorString(err)));
            break;
        }
        bool threw = false;
        forge::cuda::route_target = capture_stream_;
        try {
            hooks_->region(batch, capture_stream_, *this);
        } catch (const std::exception& e) {
            LOG_WARN(std::string("BatchGraphRunner: capture region threw: ") + e.what());
            threw = true;
        } catch (...) {
            threw = true;
        }
        forge::cuda::route_target = nullptr;
        err = cudaStreamEndCapture(capture_stream_, &g);
        if (threw || err != cudaSuccess || !g) {
            if (g)
                cudaGraphDestroy(g);
            g = nullptr;
            LOG_WARN(std::string("BatchGraphRunner: capture invalidated: ") +
                     cudaGetErrorString(err));
            break;
        }
        err = cudaGraphInstantiate(&ex, g, 0);
        if (err != cudaSuccess) {
            LOG_WARN("BatchGraphRunner: cudaGraphInstantiate failed: " +
                     std::string(cudaGetErrorString(err)));
            break;
        }
        // 立即 launch: 捕获只记录未执行, 这次 launch 产出本步真实输出与 KV 写。
        err = cudaGraphLaunch(ex, 0);
        if (err != cudaSuccess) {
            LOG_WARN("BatchGraphRunner: post-capture cudaGraphLaunch failed: " +
                     std::string(cudaGetErrorString(err)));
            break;
        }
        ok = true;
    } while (false);
    cuda_mem::end_capture();  // 私有池块保持独占, 直到整体重建/teardown
    if (g)
        cudaGraphDestroy(g);
    if (!ok) {
        // 单档失败: 只丢弃本档 exec, 不 release_capture -- 其他档的图仍
        // 引用各自捕获期烤入的私有池块。
        if (ex)
            cudaGraphExecDestroy(ex);
    } else {
        execs_[rows_cap_] = ex;
        LOG_INFO("BatchGraphRunner: captured batch-decode graph (rows_cap=" +
                 std::to_string(rows_cap_) + ", layers=" + std::to_string(n_layers_) + ")");
    }
    return ok;
}

void BatchGraphRunner::destroy_graphs() {
    for (auto& [rows, ex] : execs_)
        cudaGraphExecDestroy(ex);
    execs_.clear();
}

void BatchGraphRunner::teardown() {
    destroy_graphs();
    free_buffers();
    cuda_mem::release_capture();  // 全部 exec 消亡后统一释放私有池块
    if (capture_stream_) {
        cudaStreamDestroy(capture_stream_);
        capture_stream_ = nullptr;
    }
}

bool BatchGraphRunner::alloc_buffers(int rows) {
    const size_t rc = static_cast<size_t>(rows);
    hidden_in_ = std::make_shared<Tensor>(DataType::FP32,
                                          std::vector<int64_t>{rows, hidden_dim_},
                                          DeviceType::CUDA);
    logits_out_ = std::make_shared<Tensor>(DataType::FP32,
                                           std::vector<int64_t>{rows, vocab_},
                                           DeviceType::CUDA);
    hidden_row_bytes_ = sizeof(float) * static_cast<size_t>(hidden_dim_);
    auto p = [](size_t bytes) { return static_cast<int32_t*>(cuda_mem::allocate(bytes)); };
    d_pos_ = cuda_mem::allocate(sizeof(int64_t) * rc);
    d_kv_len_ = p(sizeof(int32_t) * rc);
    d_kv_start_ = p(sizeof(int32_t) * 2 * rc);
    d_tables_attn_ = p(sizeof(void*) * n_layers_ * rc);
    d_tables_write_ = p(sizeof(void*) * n_layers_ * rc);
    if (!hidden_in_->data() || !logits_out_->data() || !d_pos_ || !d_kv_len_ ||
        !d_kv_start_ || !d_tables_attn_ || !d_tables_write_)
        return false;
    state_.d_pos = static_cast<const int64_t*>(d_pos_);
    state_.d_kv_len = static_cast<const int*>(d_kv_len_);
    state_.d_kv_start = static_cast<const int*>(d_kv_start_);
    state_.d_tables_attn = static_cast<const int32_t* const*>(d_tables_attn_);
    state_.d_tables_write = static_cast<const int32_t* const*>(d_tables_write_);
    auto hp = [](size_t bytes, void** slot) {
        return cudaMallocHost(slot, bytes) == cudaSuccess;
    };
    if (!hp(sizeof(int32_t) * rc, (void**)&h_ids_) ||
        !hp(sizeof(int64_t) * rc, (void**)&h_pos_) ||
        !hp(sizeof(int32_t) * rc, (void**)&h_kv_len_) ||
        !hp(sizeof(int32_t) * 2 * rc, (void**)&h_kv_start_) ||
        !hp(sizeof(void*) * n_layers_ * rc, (void**)&h_tables_attn_) ||
        !hp(sizeof(void*) * n_layers_ * rc, (void**)&h_tables_write_))
        return false;
    return true;
}

void BatchGraphRunner::free_buffers() {
    auto fh = [&](void** p) {
        if (*p) {
            cudaFreeHost(*p);
            *p = nullptr;
        }
    };
    fh(reinterpret_cast<void**>(&h_ids_));
    fh(reinterpret_cast<void**>(&h_pos_));
    fh(reinterpret_cast<void**>(&h_kv_len_));
    fh(reinterpret_cast<void**>(&h_kv_start_));
    fh(reinterpret_cast<void**>(&h_tables_attn_));
    fh(reinterpret_cast<void**>(&h_tables_write_));
    auto fd = [&](void*& p) {
        if (p) {
            cuda_mem::deallocate(p);
            p = nullptr;
        }
    };
    fd(d_pos_);
    fd(d_kv_len_);
    fd(d_kv_start_);
    fd(d_tables_attn_);
    fd(d_tables_write_);
    hidden_in_ = nullptr;
    logits_out_ = nullptr;
}

}  // namespace forge

#endif  // USE_CUDA
