#include "forge/inference/graph/graph_decode_kit.h"

#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>

#include "forge/attention_backend.h"
#include "forge/cuda_kernels.h"
#include "forge/logger.h"
#include "forge/op_enum.h"
#include "forge/operators.h"

#ifdef USE_CUDA
#    include <cuda_runtime.h>

#    include "cuda/cuda_gemv.h"
#endif

namespace forge {

namespace {

// 图内节点引用使用负数编码, 与 GraphNode::input_indices 约定一致。
inline int ref(int node_idx) {
    return -(node_idx + 1);
}

}  // namespace

void pack_rope_params(int32_t* p, int is_q, int num_h, int head_dim, int seq_len, float theta,
                      bool use_neox, DeviceType dev, int n_rot, const void* dev_dyn) {
    p[0] = is_q;
    p[1] = num_h;
    p[2] = head_dim;
    p[3] = seq_len;
    int64_t zero_pos = 0;
    std::memcpy(p + kRopeStartPosOffset, &zero_pos, sizeof(int64_t));
    std::memcpy(p + 6, &theta, sizeof(float));
    p[8] = use_neox ? 1 : 0;
    p[9] = (dev == DeviceType::CUDA) ? 1 : 0;
    p[12] = n_rot;  // partial rotary (0 = full head_dim); read by rope_kernel_dst
    // [10..11] = dev_dyn 指针。rope_kernel_dst 读它并把 dev_dyn[0] 当 start_pos 用；
    // 缺失时内核退回烤死的 params[4..5]，CUDA Graph replay 下位置不再推进。
    std::memcpy(p + 10, &dev_dyn, sizeof(void*));
}

int emit_rope_node(const GraphBuildContext& bctx, int src_idx, int is_q, int num_h,
                   const DecodeKitConfig& kcfg) {
    const std::string L = "L" + std::to_string(bctx.layer_idx) + ":";
    int32_t rope_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
    if (kcfg.use_mrope) {
        // Multi-segment MRoPE: rotate-half over the first rope_rot_dim dims,
        // split into t/h/w sections. [13..14] = device [3] int64 (t,h,w) pointer;
        // nullptr => text-degenerate (t=h=w=pos, driven by dev_dyn[0]).
        rope_params[0] = is_q;
        rope_params[1] = num_h;
        rope_params[2] = kcfg.head_dim;
        rope_params[3] = bctx.seq_len;
        int64_t zero_pos = 0;
        std::memcpy(rope_params + kRopeStartPosOffset, &zero_pos, sizeof(int64_t));
        std::memcpy(rope_params + 6, &kcfg.rope_theta, sizeof(float));
        rope_params[8] = kcfg.use_neox_rope ? 1 : 0;
        rope_params[9] = (bctx.device == DeviceType::CUDA) ? 1 : 0;
        rope_params[12] = kcfg.rope_rot_dim;  // n_rot
        // [10..11] = dev_dyn (dev_pos: dev_dyn[0] = start_pos, drives all sections
        // for the text-degenerate case). [13..14] = pos3 pointer; nullptr => all
        // sections share start_pos (true t/h/w requires a device [3] buffer).
        std::memcpy(rope_params + 10, &bctx.dev_dyn_params, sizeof(void*));
        void* null_pos3 = nullptr;
        std::memcpy(rope_params + 13, &null_pos3, sizeof(void*));
        int idx = bctx.graph.add_node(is_q ? L + "q_rope" : L + "k_rope", OpType::ROPE_MROPE,
                                      {ref(src_idx)}, rope_params, bctx.device);
        bctx.record_start_pos_slot(idx, kRopeStartPosOffset);
        return idx;
    }
    // 与 MRoPE 分支一致: 把 dev_dyn 烤进 [10..11]。缺少它时捕获的 decode 图每步
    // 复用捕获时的 start_pos（llama/qwen2 架构在 --cuda-graph 下输出退化的根因）。
    pack_rope_params(rope_params, is_q, num_h, kcfg.head_dim, bctx.seq_len, kcfg.rope_theta,
                     kcfg.use_neox_rope, bctx.device, kcfg.rope_rot_dim, bctx.dev_dyn_params);
    rope_params[15] = kcfg.rope_interleaved ? 1 : 0;
    int idx = bctx.graph.add_node(is_q ? L + "q_rope" : L + "k_rope", OpType::ROPE, {ref(src_idx)},
                                  rope_params, bctx.device);
    bctx.record_start_pos_slot(idx, kRopeStartPosOffset);
    return idx;
}

KVNodes emit_kv_nodes(const GraphBuildContext& bctx, int k_rope_idx, int v_idx, bool full_view,
                      int read_layer, bool do_write, int linear_window, bool fp32_mirror_view) {
    ComputeGraph& graph = bctx.graph;
    KVCache& kv_cache = bctx.kv_cache;
    const int layer_idx = bctx.layer_idx;
    const std::string L = "L" + std::to_string(layer_idx) + ":";
    // Report why a layer's KV path cannot use the capture-friendly dst injection.
    // Gated behind FORGE_GRAPH_DEBUG so normal runs stay quiet; this is the
    // single most useful "why isn't my arch capturing?" signal.
    auto report_dst_fallback = [&](const char* why) {
        if (bctx.device == DeviceType::CUDA && std::getenv("FORGE_GRAPH_DEBUG")) {
            LOG_INFO("graph_decode_kit: " + L + "KV dst path unavailable (" + std::string(why) +
                     ")");
        }
    };
    // 实际读 KV 的层: 默认本层; Gemma4 共享-KV 层传入 read_layer 从源层 store 读。
    const int rlayer = (read_layer >= 0) ? read_layer : layer_idx;
    const int seq_len = bctx.seq_len;
    const DeviceType dev = bctx.device;
    auto runtime = bctx.runtime;
    // ring buffer 层: 物理行序被旋转, 整块视图 + 线性 kv_len 会读错序。但 dst
    // 路径下可用 RING_GATHER 节点把物理旋转重排成逻辑序 [window, kv_dim], 因此
    // ring 层也能走捕获友好的 typed 路径（写行按 pos%window 环绕, 读侧 reorder）。
    const bool ring = kv_cache.use_ring_buffer(rlayer);
    // Non-ring SWA layers with a quantized KV cache (Gemma4 default F16): the
    // ring is disabled because a wrap would overwrite rows still owned by
    // dequantize_layer's incremental cursor, so the window is enforced at READ
    // time. Reproduce that with a linear tail-window gather over the FP32 mirror.
    const bool linear_windowed = (linear_window > 0 && !ring);
    if (ring || linear_windowed)
        full_view = false;

    KVNodes out;

    // 写一个 RING_GATHER 节点, 把 store 重排成逻辑序 [window, kv_dim]。
    // ring 模式: 物理旋转重排。linear 模式（linear_src_rows > 0）: 从整块线性
    // FP32 mirror 取最后 window 行。start_pos 来自 dev_dyn[0]（捕获安全）。
    auto make_ring_gather = [&](int store_in_idx, int window, int linear_src_rows) -> int {
        int32_t rg_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
        // kv_dim / window 来自 KVCache API（稳定）: ring 层的物理 store 行数 =
        // layer_rows（可能 > 窗口, 例如 -c 1024 时 store 有 1024 行但窗口只有 256）,
        // 而旋转发生在 window_size() 内。用 store->shape() 会烤错窗口尺寸。
        rg_params[0] = kv_cache.kv_dim(rlayer);  // kv_dim
        rg_params[1] = window;
        int64_t host_row0 = 0;
        std::memcpy(rg_params + 2, &host_row0, sizeof(int64_t));          // start_pos 回退
        std::memcpy(rg_params + 4, &bctx.dev_dyn_params, sizeof(void*));  // dev_dyn[0]
        if (linear_src_rows > 0) {
            rg_params[6] = 1;                // linear tail-window mode
            rg_params[7] = linear_src_rows;  // rows in the source mirror
        }
        // 注意: store_in_idx 是图输入下标（>=0）, 直接引用; 不能套 ref()（ref 会把
        // 正数转成节点下标, 导致 RING_GATHER 读到错误的节点输出而非 store 输入）。
        int idx =
            graph.add_node(L + "ring_gather", OpType::RING_GATHER, {store_in_idx}, rg_params, dev);
        bctx.record_start_pos_slot(idx, 2);
        return idx;
    };

    // Dst 模式（捕获路径）: CUDA + 整块 store 视图 + 非量化 KV + 单 token。
    // CPY_K dst 内核把 k_rope/v 就地写进 store —— store 作为图输入, 指针跨 step
    // 恒定, 因此可被 CUDA Graph 捕获。注意力直接读 store 输入, 不再经过 get_k/get_v
    // 闭包（闭包被 is_compatible 拒绝, 整个 decode 图无法捕获）。写入节点 build 顺序
    // 早于注意力, 同流内核 FIFO, 故 cpy_k 先于注意力完成（无需显式依赖边）。
    // 多 token 写入（prefill）需要按区间写 store, 内核只支持单行, 退回闭包。
    // linear_windowed 同样有整块 store 作输入（只是读侧要 gather 成窗口视图）,
    // 因此也属于捕获友好的 dst 路径。
    bool can_dst =
        (dev == DeviceType::CUDA && seq_len == 1 && (full_view || ring || linear_windowed));
    if (can_dst) {
        const KVCacheDType kdt = kv_cache.kv_dtype();
        if (kdt == KVCacheDType::FP32) {
            // FP32: store tensor 既写也读, 无 mirror。dtype_code=0。
            auto k_store = kv_cache.get_key(rlayer);
            auto v_store = kv_cache.get_value(rlayer);
            if (k_store && v_store && k_store->device() == DeviceType::CUDA &&
                k_store->dtype() == DataType::FP32) {
                int32_t cpy_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
                // 布局必须与 cpy_k_kernel_dst 一致: store 指针烤进 params, 写行来自
                // dev_dyn[0]（捕获时）或 params[13..14]（host 回退, record_start_pos_slot 补丁）。
                void* k_ptr = k_store->data();
                void* v_ptr = v_store->data();
                std::memcpy(cpy_params + 0, &k_ptr, sizeof(void*));
                std::memcpy(cpy_params + 2, &v_ptr, sizeof(void*));
                std::memcpy(cpy_params + 8, &bctx.dev_dyn_params, sizeof(void*));
                cpy_params[10] = static_cast<int>(k_store->shape()[1]);  // kv_dim
                // ring 层写行必须按窗口环绕（pos % window），否则与 RING_GATHER
                // 的旋转（src_row = l % window）错位; 非 ring 层用 store 行数。
                cpy_params[11] = ring ? kv_cache.window_size()
                                      : static_cast<int>(k_store->shape()[0]);  // max_rows
                cpy_params[12] = 0;  // KVCacheDType::FP32
                int64_t host_row0 = 0;
                std::memcpy(cpy_params + 13, &host_row0, sizeof(int64_t));

                if (do_write) {
                    out.write_idx = graph.add_node(L + "cache_cpy", OpType::CPY_K,
                                                   {ref(k_rope_idx), ref(v_idx)}, cpy_params, dev);
                    bctx.record_start_pos_slot(out.write_idx, 13);
                    if (bctx.kv_write_layers)
                        bctx.kv_write_layers->push_back(layer_idx);
                }
                if (ring) {
                    int k_in = graph.add_input(k_store);
                    int v_in = graph.add_input(v_store);
                    out.k_idx = make_ring_gather(k_in, kv_cache.window_size(), 0);
                    out.v_idx = make_ring_gather(v_in, kv_cache.window_size(), 0);
                    out.full_view = false;
                    out.stores_as_inputs = false;
                    out.ring_window = kv_cache.window_size();
                } else {
                    out.full_view = true;
                    out.stores_as_inputs = true;
                    out.k_idx = graph.add_input(k_store);
                    out.v_idx = graph.add_input(v_store);
                }
                return out;
            }
            can_dst = false;
            report_dst_fallback("k_store missing or not CUDA/FP32");
        } else if (kdt == KVCacheDType::F16) {
            // F16: 量化数据在 store.bytes（无 Tensor）, 注意力读的是 dequantize_layer
            // 维护的 FP32 mirror（get_key 返回它）。捕获路径必须双写: 内核把行量化成
            // F16 写 store.bytes, 同时把 dequant(F16) 写 mirror —— 与闭包路径
            // （update + dequantize_layer）的数值逐位一致。mirror 为空时在 build 期
            // 物化一次（host 侧, 捕获外, 指针此后恒定）。
            void* k_bytes = kv_cache.d_q_key_cache(rlayer);
            void* v_bytes = kv_cache.d_q_value_cache(rlayer);
            auto k_mirror = kv_cache.get_key(rlayer);
            auto v_mirror = kv_cache.get_value(rlayer);
            if ((!k_mirror || !v_mirror) && k_bytes && v_bytes) {
                kv_cache.dequantize_layer(rlayer);
                k_mirror = kv_cache.get_key(rlayer);
                v_mirror = kv_cache.get_value(rlayer);
            }
            if (k_bytes && v_bytes && k_mirror && v_mirror &&
                k_mirror->device() == DeviceType::CUDA && k_mirror->dtype() == DataType::FP32 &&
                k_mirror->shape()[1] == v_mirror->shape()[1]) {
                int32_t cpy_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
                std::memcpy(cpy_params + 0, &k_bytes, sizeof(void*));  // F16 store
                std::memcpy(cpy_params + 2, &v_bytes, sizeof(void*));
                void* km = k_mirror->data();
                void* vm = v_mirror->data();
                std::memcpy(cpy_params + 4, &km, sizeof(void*));  // FP32 mirror
                std::memcpy(cpy_params + 6, &vm, sizeof(void*));
                std::memcpy(cpy_params + 8, &bctx.dev_dyn_params, sizeof(void*));
                cpy_params[10] = static_cast<int>(k_mirror->shape()[1]);  // kv_dim
                cpy_params[11] = ring ? kv_cache.window_size()
                                      : static_cast<int>(k_mirror->shape()[0]);  // max_rows
                cpy_params[12] = 1;  // KVCacheDType::F16
                int64_t host_row0 = 0;
                std::memcpy(cpy_params + 13, &host_row0, sizeof(int64_t));

                if (do_write) {
                    out.write_idx = graph.add_node(L + "cache_cpy", OpType::CPY_K,
                                                   {ref(k_rope_idx), ref(v_idx)}, cpy_params, dev);
                    bctx.record_start_pos_slot(out.write_idx, 13);
                    if (bctx.kv_write_layers)
                        bctx.kv_write_layers->push_back(layer_idx);
                }
                if (ring) {
                    int k_in = graph.add_input(k_mirror);
                    int v_in = graph.add_input(v_mirror);
                    out.k_idx = make_ring_gather(k_in, kv_cache.window_size(), 0);
                    out.v_idx = make_ring_gather(v_in, kv_cache.window_size(), 0);
                    out.full_view = false;
                    out.stores_as_inputs = false;
                    out.ring_window = kv_cache.window_size();
                } else if (linear_windowed) {
                    // Gemma4 (F16 KV, ring disabled): mirror 是线性 store, 窗口在读取侧
                    // 生效。发射一个线性尾部窗口 gather, 输出逻辑序 [window, kv_dim],
                    // 注意力 kv_len 夹紧到 window（dev_dyn 槽 2）。这与命令式
                    // get_key_filled() + slice(first_lo, total_len) 完全等价。
                    const int src_rows = static_cast<int>(k_mirror->shape()[0]);
                    const int window = std::min(linear_window, src_rows);
                    int k_in = graph.add_input(k_mirror);
                    int v_in = graph.add_input(v_mirror);
                    out.k_idx = make_ring_gather(k_in, window, src_rows);
                    out.v_idx = make_ring_gather(v_in, window, src_rows);
                    out.full_view = false;
                    out.stores_as_inputs = false;
                    out.ring_window = window;
                } else if (fp32_mirror_view) {
                    // 注意力读 FP32 mirror 整块视图（命令式用 FP32 K/V 的架构, 如
                    // Gemma4 的非 SWA 层）。指针恒定, 捕获安全; kv_len 用槽 1（end_pos）。
                    out.full_view = true;
                    out.stores_as_inputs = true;
                    out.k_idx = graph.add_input(k_mirror);
                    out.v_idx = graph.add_input(v_mirror);
                } else {
                    out.full_view = true;
                    out.stores_as_inputs = true;
                    // 注意力输入 = FP16 store（与内联 CUDA_FUSED_F16_DECODE 读同一块缓冲,
                    // 直接读 fp16 而非 fp32 mirror → 数值与命令式一致）。指针恒定, 捕获安全。
                    // 仅非 ring 层: ring SWA 层仍走 mirror + RING_GATHER（fp16 ring gather 另议）。
                    const int k_rows = static_cast<int>(k_mirror->shape()[0]);
                    const int kv_dim = static_cast<int>(k_mirror->shape()[1]);
                    auto k_fp16 = std::make_shared<Tensor>(Tensor::from_buffer(
                        k_bytes, DataType::FP16, {k_rows, kv_dim}, DeviceType::CUDA,
                        /*own=*/false));
                    auto v_fp16 = std::make_shared<Tensor>(Tensor::from_buffer(
                        v_bytes, DataType::FP16, {k_rows, kv_dim}, DeviceType::CUDA,
                        /*own=*/false));
                    out.k_idx = graph.add_input(k_fp16);
                    out.v_idx = graph.add_input(v_fp16);
                }
                return out;
            }
            can_dst = false;
            report_dst_fallback("F16 mirror missing");
        } else if (kdt == KVCacheDType::Q4_0 && !ring && !linear_windowed &&
                   bctx.config.num_kv_heads > 0 &&
                   bctx.config.num_kv_heads < bctx.config.num_heads &&
                   (bctx.config.head_dim == 64 || bctx.config.head_dim == 96 ||
                    bctx.config.head_dim == 128 || bctx.config.head_dim == 256 ||
                    bctx.config.head_dim == 512) &&
                   std::getenv("FORGE_NO_KV_DST_Q4_0") == nullptr) {
            // Q4_0: 量化数据在 store.bytes（无 Tensor）。CPY_K dst 内核把行量化成
            // 18 字节块写 store.bytes, 同时把 dequant(块) 写 FP32 mirror —— 与闭包
            // 路径（update + dequantize_layer）逐位一致。mirror 在 build 期物化
            // （捕获外, 指针此后恒定）。注意力直接读 Q4_0 store（与命令式
            // CUDA_FUSED_Q4_0_DECODE 同一内核, 逐位一致）, 省掉 FP32 mirror 带宽;
            // mirror 仍双写, 保证 prefill/MTP 等命令式消费者看到一致数据。
            // ring 层物理行序被旋转, 暂不支持。FORGE_NO_KV_DST_Q4_0=1 回退闭包（A/B）。
            void* k_bytes = kv_cache.d_q_key_cache(rlayer);
            void* v_bytes = kv_cache.d_q_value_cache(rlayer);
            if (k_bytes && v_bytes && kv_cache.ensure_dequant_mirror(rlayer)) {
                auto k_mirror = kv_cache.get_key(rlayer);
                auto v_mirror = kv_cache.get_value(rlayer);
                if (k_mirror && v_mirror && k_mirror->device() == DeviceType::CUDA &&
                    k_mirror->dtype() == DataType::FP32 && v_mirror->dtype() == DataType::FP32 &&
                    k_mirror->shape()[1] == v_mirror->shape()[1]) {
                    int32_t cpy_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
                    std::memcpy(cpy_params + 0, &k_bytes, sizeof(void*));  // Q4_0 store
                    std::memcpy(cpy_params + 2, &v_bytes, sizeof(void*));
                    void* km = k_mirror->data();
                    void* vm = v_mirror->data();
                    std::memcpy(cpy_params + 4, &km, sizeof(void*));  // FP32 mirror
                    std::memcpy(cpy_params + 6, &vm, sizeof(void*));
                    std::memcpy(cpy_params + 8, &bctx.dev_dyn_params, sizeof(void*));
                    cpy_params[10] = static_cast<int>(k_mirror->shape()[1]);  // kv_dim
                    cpy_params[11] = static_cast<int>(k_mirror->shape()[0]);  // max_rows
                    cpy_params[12] = static_cast<int>(KVCacheDType::Q4_0);
                    int64_t host_row0 = 0;
                    std::memcpy(cpy_params + 13, &host_row0, sizeof(int64_t));

                    if (do_write) {
                        out.write_idx =
                            graph.add_node(L + "cache_cpy", OpType::CPY_K,
                                           {ref(k_rope_idx), ref(v_idx)}, cpy_params, dev);
                        bctx.record_start_pos_slot(out.write_idx, 13);
                        if (bctx.kv_write_layers)
                            bctx.kv_write_layers->push_back(layer_idx);
                    }
                    // 注意力直接读 Q4_0 store（与命令式 CUDA_FUSED_Q4_0_DECODE 同一
                    // 内核, 逐位一致）。store 指针恒定, 捕获安全; mirror 仍双写,
                    // 保证命令式消费者（prefill/MTP）看到一致数据。
                    const int64_t rows = k_mirror->shape()[0];
                    const int64_t row_bytes = static_cast<int64_t>((cpy_params[10] + 31) / 32) * 18;
                    auto k_store = std::make_shared<Tensor>(Tensor::from_buffer(
                        k_bytes, DataType::Q4_0, {rows, row_bytes}, DeviceType::CUDA,
                        /*own=*/false));
                    auto v_store = std::make_shared<Tensor>(Tensor::from_buffer(
                        v_bytes, DataType::Q4_0, {rows, row_bytes}, DeviceType::CUDA,
                        /*own=*/false));
                    out.full_view = true;
                    out.stores_as_inputs = true;
                    out.k_idx = graph.add_input(k_store);
                    out.v_idx = graph.add_input(v_store);
                    return out;
                }
            }
            can_dst = false;
            report_dst_fallback("Q4_0 mirror unavailable");
        } else {
            can_dst = false;  // 量化 KV: 退回闭包
            report_dst_fallback("quantized KV dtype (not FP32/F16)");
        }
    }

    // 写入节点没有有意义的输出, 但图节点必须返回一个 Tensor。构建时分配一次并
    // 捕获进闭包: 否则每个 decode step 每层都要 cudaMalloc(4B) + free 一次
    // (28 层 = 56 次分配/token, 全部是纯开销)。
    auto placeholder = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{1}, dev);

    // 写入: start_pos / seq_id 从 runtime 读取而非捕获, 使缓存图可跨位置复用。
    // 共享-KV 层 (do_write=false) 跳过写入 —— 它们只读源层的 store。
    if (do_write) {
        out.write_idx = graph.add_node(
            L + "cache_cpy", "cpy_k", {ref(k_rope_idx), ref(v_idx)},
            [&kv_cache, layer_idx, seq_len, dev, runtime,
             placeholder](const std::vector<TensorPtr>& inputs) -> TensorPtr {
                kv_cache.update(layer_idx, runtime->seq_id, runtime->start_pos, inputs[0],
                                inputs[1], seq_len);
                // dequantize for ANY non-FP32 KV cache dtype (FP16, Q8_0, Q4_0, ...),
                // not just Q4_0. dequantize_layer early-returns for FP32.
                kv_cache.dequantize_layer(layer_idx);
                return placeholder;
            },
            dev);
    } else {
        out.write_idx = -1;
    }

    // 读取: 返回整块 KV store（指针恒定）。注意力只读前 kv_len 行, 所以
    // store 中尚未写入的行不会被访问。整块视图消除了每步一次 slice 构造。
    auto read_k = [&kv_cache, rlayer, dev, full_view](const std::vector<TensorPtr>&) -> TensorPtr {
        TensorPtr k = full_view ? kv_cache.get_key(rlayer) : kv_cache.get_key_filled(rlayer);
        if (dev == DeviceType::CUDA && k && k->device() == DeviceType::CPU) {
            auto k_cuda = std::make_shared<Tensor>(DataType::FP32, k->shape(), DeviceType::CUDA);
            k_cuda->copy_from(*k);
            k = k_cuda;
        }
        return k;
    };
    auto read_v = [&kv_cache, rlayer, dev, full_view](const std::vector<TensorPtr>&) -> TensorPtr {
        TensorPtr v = full_view ? kv_cache.get_value(rlayer) : kv_cache.get_value_filled(rlayer);
        if (dev == DeviceType::CUDA && v && v->device() == DeviceType::CPU) {
            auto v_cuda = std::make_shared<Tensor>(DataType::FP32, v->shape(), DeviceType::CUDA);
            v_cuda->copy_from(*v);
            v = v_cuda;
        }
        return v;
    };

    out.full_view = full_view;
    out.k_idx = graph.add_node(L + "get_k", L + "get_k", {ref(out.write_idx)}, read_k, dev);
    out.v_idx = graph.add_node(L + "get_v", L + "get_v", {ref(out.write_idx)}, read_v, dev);
    return out;
}

// True when `ws` can share one Q8_1 activation through the GEMV shared slot:
// decode-only, all weights present and consuming the slot, no dispatch env
// overrides, and the shared-x A/B opt-out not set.
static bool shared_x_ws_eligible(const GraphBuildContext& bctx,
                                 const std::vector<TensorPtr>& ws) {
    if (bctx.device != DeviceType::CUDA || bctx.seq_len != 1)
        return false;
    if (ws.empty())
        return false;
    for (const auto& w : ws)
        if (!w)
            return false;
    // 641cb9c 起单行 K-quant GEMV launcher 均接入 gemv_take_x_q8()
    // (Q5_K/Q6_K: cuda_gemv.cu launch_gemv_q5_k_q8_1 / launch_gemv_q6_k_q8_1)。
    // 槽位只按 (x, K, M) 匹配, 与权重 dtype 无关, 因此混合 dtype 的投影组
    // 也能共享一份 Q8_1 —— 例如 GDN 层 attn_qkv=Q6_K +
    // attn_gate/ssm_alpha/ssm_beta=Q4_K, full-attn 层 q/k=Q4_K + v=Q6_K。
    // 早期"所有权重 dtype 必须相同"的检查会让这些层全部跳过量化共享。
    // 只保留已验证会消费槽位的 dtype, 避免 uses 与实际消费数不匹配。
    auto consumes_slot = [](DataType t) {
        return t == DataType::Q4_0 || t == DataType::Q4_K || t == DataType::Q5_K ||
               t == DataType::Q6_K || t == DataType::Q8_0;
    };
    for (const auto& w : ws)
        if (!consumes_slot(w->dtype()))
            return false;
    // 分发被 env 改写时 kernel 变体不可预期, 不启用。
    if (std::getenv("FORGE_MATMUL_PATH") || std::getenv("FORGE_FORCE_TC") ||
        std::getenv("FORGE_FORCE_MMQ"))
        return false;
    // A/B 开关。
    if (std::getenv("FORGE_NO_SHARED_X"))
        return false;
    return true;
}

// Phase 11-B4: 共享 x 量化节点。见头文件注释。
void maybe_emit_shared_x_quant_ws(const GraphBuildContext& bctx, int normed_idx,
                                  const std::vector<TensorPtr>& ws, int uses) {
#ifndef USE_CUDA
    (void)bctx;
    (void)normed_idx;
    (void)ws;
    (void)uses;
#else
    if (uses <= 0)
        return;
    if (!shared_x_ws_eligible(bctx, ws))
        return;

    ComputeGraph& graph = bctx.graph;
    // SHARED_X_QUANT dst 节点: 无闭包, 可被 CUDA Graph 捕获。内核就地量化 x 到
    // 共享槽（uses 匹配消费 GEMV 数）, 不分配输出（dst 缓冲被内核忽略）。
    int32_t sx_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
    sx_params[0] = uses;
    graph.add_node("qkv_x_quant", OpType::SHARED_X_QUANT, {ref(normed_idx)}, sx_params,
                   DeviceType::CUDA);
#endif
}

int emit_fused_attn_norm(const GraphBuildContext& bctx, const std::string& name, int hidden_idx,
                         const TensorPtr& norm_weight, const std::vector<TensorPtr>& ws, int uses) {
    ComputeGraph& graph = bctx.graph;
    const DeviceType dev = bctx.device;
    int w_idx = graph.add_input(norm_weight);
    int32_t eps_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
    float eps = bctx.config.rms_norm_eps;
    std::memcpy(eps_params, &eps, sizeof(float));
    bool fuse = false;
#ifdef USE_CUDA
    fuse = uses > 0 && norm_weight && norm_weight->dtype() == DataType::FP32 &&
           norm_weight->device() == DeviceType::CUDA &&
           bctx.config.hidden_dim > 0 && (bctx.config.hidden_dim % 256) == 0 &&
           std::getenv("FORGE_NO_NORM_Q8_FUSED") == nullptr &&
           shared_x_ws_eligible(bctx, ws);
    if (fuse) {
        for (const auto& w : ws) {
            if (w->shape().size() < 2 || w->shape()[1] != bctx.config.hidden_dim) {
                fuse = false;
                break;
            }
        }
    }
    if (fuse)
        eps_params[1] = uses;  // RMS_NORM dst kernel: also fill the shared Q8_1 slot
#else
    (void)uses;
#endif
    int normed_idx =
        graph.add_node(name, OpType::RMS_NORM, {hidden_idx, w_idx}, eps_params, dev);
    if (!fuse)
        maybe_emit_shared_x_quant_ws(bctx, normed_idx, ws, uses);
    return normed_idx;
}

void maybe_emit_shared_x_quant(const GraphBuildContext& bctx, int normed_idx) {
#ifndef USE_CUDA
    (void)bctx;
    (void)normed_idx;
#else
    const auto& lw = bctx.weights;
    // Llama 系把 QKV 存为 wq/wk/wv; LFM2 系存为 attn_q/attn_k/attn_v。两者取其一。
    auto wq = lw.wq() ? lw.wq() : lw.attn_q();
    auto wk = lw.wk() ? lw.wk() : lw.attn_k();
    auto wv = lw.wv() ? lw.wv() : lw.attn_v();
    if (!wq || !wk || !wv)
        return;
    maybe_emit_shared_x_quant_ws(bctx, normed_idx, {wq, wk, wv}, /*uses=*/3);
#endif
}

int emit_flash_attn_node(const GraphBuildContext& bctx, int q_rope_idx, const KVNodes& kv,
                         const DecodeKitConfig& kcfg) {
    ComputeGraph& graph = bctx.graph;
    const std::string L = "L" + std::to_string(bctx.layer_idx) + ":";
    const DeviceType dev = bctx.device;

    int32_t fa_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
    fa_params[0] = kcfg.num_heads;
    fa_params[1] = kcfg.num_kv_heads;
    fa_params[2] = kcfg.head_dim;
    fa_params[3] = 1;  // causal
    fa_params[4] = (dev == DeviceType::CUDA) ? 1 : 0;
    // [5..6] kv_len: 由 GraphRuntime 每次执行前回填为 start_pos + n_tokens。
    // 读取整块 store 时必填; 传 0 则回退到"从 K 张量形状推导"(切片视图模式)。
    int64_t kv_len0 = 0;
    std::memcpy(fa_params + kAttnKvLenOffset, &kv_len0, sizeof(int64_t));
    // 捕获时 kv_len 必须来自设备标量槽：op_params 被烤进 graph, host 侧的
    // record_kv_len_slot 补丁对已捕获的图无效 —— ring 层若退回 params[5..6],
    // 每步都会复用捕获时的可见长度, 从第 ~9 个 token 起输出发散。
    // 槽 1 = end_pos（未夹紧, 供非 ring 层）; 槽 2 = min(end_pos, window)（ring 层:
    // 上下文越过窗口后不能读窗口外的行）。
    const bool ring = kv.ring_window > 0;
    std::memcpy(fa_params + 7, &bctx.dev_dyn_params, sizeof(void*));
    fa_params[9] = ring ? 2 : 1;

    // K/V 引用: dst 模式下 kv.k_idx/v_idx 是 store 的图输入下标(>=0), 直接作为图输入;
    // 闭包模式下是 get_k/get_v 节点下标(也是正数!), 必须 ref() 引用 —— 用
    // stores_as_inputs 标志区分, 不能靠符号。
    std::vector<int> attn_inputs = {ref(q_rope_idx)};
    attn_inputs.push_back(kv.stores_as_inputs ? kv.k_idx : ref(kv.k_idx));
    attn_inputs.push_back(kv.stores_as_inputs ? kv.v_idx : ref(kv.v_idx));
    int idx = graph.add_node(L + "attention", OpType::FLASH_ATTN_GQA, attn_inputs, fa_params, dev);
    // 只有整块视图模式才需要显式长度; 切片模式的形状已经隐含了正确长度,
    // 但仍然登记（值相同）以便两种模式共用一条代码路径。ring 层用 window 夹紧 kv_len。
    if (kv.full_view || ring)
        bctx.record_kv_len_slot(idx, kAttnKvLenOffset, kv.ring_window);
    return idx;
}

int emit_ffn(const GraphBuildContext& bctx, int after_attn_idx, bool gelu) {
    ComputeGraph& graph = bctx.graph;
    const std::string L = "L" + std::to_string(bctx.layer_idx) + ":";
    const auto& lw = bctx.weights;
    const DeviceType dev = bctx.device;
    const int seq_len = bctx.seq_len;

    // Sandwich-norm architectures (LFM2.5/LFM3, Qwen3-Next) apply rms_norm on the
    // FFN output BEFORE the residual add. The fused down+residual kernels cannot
    // express that ordering, so any model with a post-FFN norm must use the
    // generic down + (norm) + add path. This mirrors FfnExecutor::residual_fused.
    const bool has_post_ffn = static_cast<bool>(lw.post_ffn_norm());

    int ffn_w_idx = graph.add_input(lw.ffn_norm());
    int32_t eps_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
    float ffn_eps = bctx.config.rms_norm_eps;
    std::memcpy(eps_params, &ffn_eps, sizeof(float));
    // Phase 12: decode Q4_0 gate+up consumes the GEMV shared slot, so fold the
    // Q8_1 quantization into ffn_norm (params[1] = uses) and skip the separate
    // quantize inside the fused FFN-up kernel.
    bool fuse_ffn_norm_quant = false;
#ifdef USE_CUDA
    fuse_ffn_norm_quant =
        dev == DeviceType::CUDA && seq_len == 1 && !gelu && lw.ffn_norm() &&
        lw.ffn_norm()->dtype() == DataType::FP32 && lw.ffn_norm()->device() == DeviceType::CUDA &&
        bctx.config.hidden_dim > 0 && (bctx.config.hidden_dim % 256) == 0 && lw.w1() && lw.w3() &&
        lw.w1()->dtype() == DataType::Q4_0 && lw.w3()->dtype() == DataType::Q4_0 &&
        lw.w1()->device() == DeviceType::CUDA && lw.w3()->device() == DeviceType::CUDA &&
        lw.w1()->shape().size() >= 2 && lw.w3()->shape().size() >= 2 &&
        lw.w1()->shape()[1] == bctx.config.hidden_dim &&
        lw.w3()->shape()[1] == bctx.config.hidden_dim &&
        std::getenv("FORGE_NO_NORM_Q8_FUSED") == nullptr && std::getenv("FORGE_NO_SHARED_X") == nullptr;
    if (fuse_ffn_norm_quant)
        eps_params[1] = 1;
#endif
    int ffn_normed_idx = graph.add_node(L + "ffn_norm", OpType::RMS_NORM,
                                        {ref(after_attn_idx), ffn_w_idx}, eps_params, dev);

    int ffn_mid_idx;
    if (gelu) {
        // GeGLU: gelu(gate) * up (exact-erf GELU, matches ops::gelu_multiply /
        // the GEMU_MUL graph node, so GeGLU models stay bit-identical to the
        // imperative path). NOTE: we deliberately do NOT use a fused up kernel
        // here. The only existing fused GeGLU up kernel (ffn_up_fused_q4_k_geglu)
        // uses the tanh-approx GELU (Gemma4-specific) and a q8_1 *fused* dot
        // product that differs from the Q4_K GEMV dot (vec_dot_q4_K_q8_1) the
        // imperative FfnExecutor uses — using it would diverge the graph path from
        // the imperative path. The gate+up+GELU_MUL split below is exactly the
        // prior spark node-ized FFN (bit-identical) and is what we keep.
        int w1_idx = graph.add_input(lw.w1());
        int gate_idx = graph.add_node(L + "gate_proj", OpType::MUL_MAT_TRANSB,
                                      {ref(ffn_normed_idx), w1_idx}, nullptr, dev);
        int w3_idx = graph.add_input(lw.w3());
        int up_idx = graph.add_node(L + "up_proj", OpType::MUL_MAT_TRANSB,
                                    {ref(ffn_normed_idx), w3_idx}, nullptr, dev);
        ffn_mid_idx = graph.add_node(L + "ffn_gelu", OpType::GELU_MUL, {ref(gate_idx), ref(up_idx)},
                                     nullptr, dev);
    } else {
        // SiLUGated: silu(gate) * up. Fused up for supported dtypes (decode),
        // else the gate+up+SILU+MUL split (all dst-injected, bit-identical).
        // Gate must mirror FfnExecutor::apply / cuda_ffn_up_fused's decode
        // (M == 1) capability table. Q3_K/Q3_K, Q3_K/Q4_K and Q2_K/Q2_K have
        // dedicated fused kernels (shared Q8_1 quantization of x) and the
        // imperative FFN uses them; omitting them here made e.g. Qwen3-VL-Q3_K_M
        // fall back to two separate GEMVs + SILU + MUL (four kernels, x
        // quantized twice per layer), measurably slower than imperative.
        const DataType dt1 = lw.w1()->dtype();
        const DataType dt3 = lw.w3()->dtype();
        // Q3_K/Q3_K and Q3_K/Q4_K: verified bit-identical to the split chain
        // (both use the same Q8_1 dot; fusing only removes the duplicate
        // activation quantization), so they are enabled by default.
        const bool extra_fused_pair = (dt1 == DataType::Q3_K && dt3 == DataType::Q3_K) ||
                                      (dt1 == DataType::Q3_K && dt3 == DataType::Q4_K);
        // A/B veto for the newly enabled Q3_K pairs.
        const bool allow_extra_fused = (std::getenv("FORGE_NO_Q3K_FFN_FUSED") == nullptr);
        // Q2_K/Q2_K has a fused kernel too, but its dot product differs from
        // the two separate GEMVs, so switching it changes the greedy token
        // trajectory. Keep it opt-in to honor the "default bit-identical" rule.
        const bool allow_q2k_fused = (std::getenv("FORGE_Q2K_FFN_FUSED") != nullptr) &&
                                     (std::getenv("FORGE_NO_Q2K_FFN_FUSED") == nullptr) &&
                                     dt1 == DataType::Q2_K && dt3 == DataType::Q2_K;
        bool use_ffn_up_fused = (dev == DeviceType::CUDA && seq_len == 1 &&
                                 ((dt1 == DataType::Q4_0 && dt3 == DataType::Q4_0) ||
                                  (dt1 == DataType::Q4_K && dt3 == DataType::Q4_K) ||
                                  (dt1 == DataType::Q5_K && dt3 == DataType::Q5_K) ||
                                  (dt1 == DataType::Q8_0 && dt3 == DataType::Q8_0) ||
                                  (allow_extra_fused && extra_fused_pair) || allow_q2k_fused));
        if (use_ffn_up_fused) {
            // Phase 11: typed FFN_UP_FUSED 节点（dst 内核 + planner 形状传播已接入）。
            int w1_idx = graph.add_input(lw.w1());
            int w3_idx = graph.add_input(lw.w3());
            ffn_mid_idx = graph.add_node(L + "ffn_up_fused", OpType::FFN_UP_FUSED,
                                         {ref(ffn_normed_idx), w1_idx, w3_idx}, nullptr, dev);
        } else {
            int w1_idx = graph.add_input(lw.w1());
            int gate_idx = graph.add_node(L + "gate_proj", OpType::MUL_MAT_TRANSB,
                                          {ref(ffn_normed_idx), w1_idx}, nullptr, dev);
            int w3_idx = graph.add_input(lw.w3());
            int up_idx = graph.add_node(L + "up_proj", OpType::MUL_MAT_TRANSB,
                                        {ref(ffn_normed_idx), w3_idx}, nullptr, dev);
            // Phase 11: silu(gate) * up 拆成两个 typed 节点（都有 dst 内核）。
            // 闭包版每步分配一个 [M, inter] 张量再拷回 planner 缓冲; 拆开后全程
            // dst 注入, 零分配 —— 数值完全一致（逐元素, 无归约）。
            int silu_idx =
                graph.add_node(L + "gate_silu", OpType::SILU, {ref(gate_idx)}, nullptr, dev);
            ffn_mid_idx = graph.add_node(L + "silu_multiply", OpType::MUL,
                                         {ref(silu_idx), ref(up_idx)}, nullptr, dev);
        }
    }

    // 融合 down 的 CUDA 内核只实现 M == 1（decode）: prefill 必须走
    // down_proj + 残差, 否则整段 prefill 只写第一行 -> 首个 token 起就乱码。
    // post-FFN sandwich norm 必须 norm 再残差, 融合内核原本做不到; 现已扩展 Q6_K
    // 的 down 融合内核支持 post-FFN RMS norm（双内核, 捕获安全）, 故 Q6_K 走融合。
    // NOTE (GeGLU): FFN_DOWN_FUSED 的 Q4_K 融合 down 内核
    // (launch_ffn_down_fused_q4_k_q8_1) 使用 q8_1 *融合* 点积, 与命令式 down 走的
    // Q4_K GEMV 点积 (vec_dot_q4_K_q8_1) 不同, 会导致图路径与命令式分叉。GeGLU 模型
    // (spark2_5) 的 down 因此强制走分开的 down_proj + ADD, 与命令式逐位一致。
    bool use_ffn_down_fused =
        (!has_post_ffn && dev == DeviceType::CUDA && seq_len == 1 &&
         (lw.w2()->dtype() == DataType::Q4_0 || lw.w2()->dtype() == DataType::Q4_1 ||
          lw.w2()->dtype() == DataType::Q4_K || lw.w2()->dtype() == DataType::Q5_K ||
          lw.w2()->dtype() == DataType::Q6_K || lw.w2()->dtype() == DataType::Q8_0)) ||
        (!has_post_ffn && dev == DeviceType::CPU && seq_len == 1 &&
         (lw.w2()->dtype() == DataType::Q4_0 || lw.w2()->dtype() == DataType::Q4_1 ||
          lw.w2()->dtype() == DataType::Q4_K || lw.w2()->dtype() == DataType::Q5_K ||
          lw.w2()->dtype() == DataType::Q6_K || lw.w2()->dtype() == DataType::Q2_K ||
          lw.w2()->dtype() == DataType::Q3_K)) ||
        (has_post_ffn && dev == DeviceType::CUDA && seq_len == 1 &&
         lw.w2()->dtype() == DataType::Q6_K);
    if (gelu)
        use_ffn_down_fused = false;  // GeGLU: 见上方 NOTE, 强制分开 down+ADD 与命令式逐位一致
    if (!use_ffn_down_fused) {
        int w2_idx = graph.add_input(lw.w2());
        int down_idx = graph.add_node(L + "down_proj", OpType::MUL_MAT_TRANSB,
                                      {ref(ffn_mid_idx), w2_idx}, nullptr, dev);
        if (has_post_ffn) {
            // Sandwich: rms_norm(ffn_out, post_ffn_norm) before the residual add.
            int post_w_idx = graph.add_input(lw.post_ffn_norm());
            int32_t post_eps[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
            float post_eps_f = bctx.config.rms_norm_eps;
            std::memcpy(post_eps, &post_eps_f, sizeof(float));
            int normed_idx = graph.add_node(L + "post_ffn_norm", OpType::RMS_NORM,
                                            {ref(down_idx), post_w_idx}, post_eps, dev);
            return graph.add_node(L + "ffn_residual_add", OpType::ADD,
                                  {ref(after_attn_idx), ref(normed_idx)}, nullptr, dev);
        }
        return graph.add_node(L + "ffn_residual_add", OpType::ADD,
                              {ref(after_attn_idx), ref(down_idx)}, nullptr, dev);
    }

    if (dev == DeviceType::CUDA) {
        // Phase 11: typed FFN_DOWN_FUSED 节点。
        int w2_idx = graph.add_input(lw.w2());
        if (has_post_ffn && lw.w2()->dtype() == DataType::Q6_K) {
            // 单节点融合 down + post-FFN rms_norm + 残差（移除 2 节点）。
            int gamma_idx = graph.add_input(lw.post_ffn_norm());
            int32_t post_eps[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
            float post_eps_f = bctx.config.rms_norm_eps;
            std::memcpy(post_eps, &post_eps_f, sizeof(float));
            return graph.add_node(L + "ffn_down_fused", OpType::FFN_DOWN_FUSED,
                                  {ref(ffn_mid_idx), w2_idx, ref(after_attn_idx), gamma_idx},
                                  post_eps, dev);
        }
        return graph.add_node(L + "ffn_down_fused", OpType::FFN_DOWN_FUSED,
                              {ref(ffn_mid_idx), w2_idx, ref(after_attn_idx)}, nullptr, dev);
    }

    // CPU fused FFN down + residual
    return graph.add_node(
        L + "ffn_down_fused", L + "ffn_down_fused", {ref(ffn_mid_idx), ref(after_attn_idx)},
        [&lw](const std::vector<TensorPtr>& inputs) -> TensorPtr {
            auto w2_dtype = lw.w2()->dtype();
            if (w2_dtype == DataType::Q4_0) {
                return ops::matmul_transB_fused_ffn_down_residual_q4_0(inputs[0], lw.w2(),
                                                                       inputs[1]);
            } else if (w2_dtype == DataType::Q4_1) {
                return ops::matmul_transB_fused_ffn_down_residual_q4_1(inputs[0], lw.w2(),
                                                                       inputs[1]);
            } else if (w2_dtype == DataType::Q4_K) {
                return ops::matmul_transB_fused_ffn_down_residual_q4_k(inputs[0], lw.w2(),
                                                                       inputs[1]);
            } else if (w2_dtype == DataType::Q5_K) {
                return ops::matmul_transB_fused_ffn_down_residual_q5_k(inputs[0], lw.w2(),
                                                                       inputs[1]);
            } else if (w2_dtype == DataType::Q6_K) {
                return ops::matmul_transB_fused_ffn_down_residual_q6_k(inputs[0], lw.w2(),
                                                                       inputs[1]);
            } else if (w2_dtype == DataType::Q2_K) {
                return ops::matmul_transB_fused_ffn_down_residual_q2_k(inputs[0], lw.w2(),
                                                                       inputs[1]);
            } else if (w2_dtype == DataType::Q3_K) {
                return ops::matmul_transB_fused_ffn_down_residual_q3_k(inputs[0], lw.w2(),
                                                                       inputs[1]);
            }
            return ops::add(inputs[1], ops::matmul_transB(inputs[0], lw.w2()));
        },
        dev);
}

std::string capture_capability_reason(CaptureCapability c) {
    switch (c) {
    case CaptureCapability::Ok:
        return "ok";
    case CaptureCapability::NotCuda:
        return "layer not on CUDA";
    case CaptureCapability::MultiToken:
        return "multi-token (prefill): CPY_K supports single-row write only";
    case CaptureCapability::KvDtypeUnsupported:
        return "quantized KV cache dtype without dst injection";
    }
    return "unknown";
}

// Whether layer `layer_idx` can be captured into a CUDA graph. CUDA graphs only
// replay what was captured; any op that reads a host-patched value (rope pos, kv
// write row, kv_len) at replay time will silently use the captured value.
//
// The KV-dtype decision is now the SINGLE source of truth in the M5 capability
// table (graph_attention_capture_capable, attention_backend.cpp), shared with the
// command-side choose_attention_path(). It allows capture only when the graph
// attention node (OpType::FLASH_ATTN_GQA / flash_attn_gqa_kernel_dst) can serve
// the KV dtype capture-safely — FP32 / FP16 today; everything else routes to the
// legacy closure whose kv_len is a host param and freezes under replay.
CaptureCapability query_layer_capture_capability(const GraphBuildContext& bctx) {
    if (bctx.device != DeviceType::CUDA)
        return CaptureCapability::NotCuda;
    if (bctx.seq_len != 1)
        return CaptureCapability::MultiToken;
    AttnProblem p;
    p.device = bctx.device;
    p.kv_type_k = bctx.kv_cache.kv_dtype();
    p.kv_type_v = bctx.kv_cache.kv_dtype();
    p.head_dim = 0;  // not part of the capture gate today; extend
                     // graph_attention_capture_capable() when widened
    p.is_prefill = (bctx.seq_len != 1);
    p.paged = false;
    p.ring = bctx.kv_cache.use_ring_buffer(bctx.layer_idx);
    if (forge::graph_attention_capture_capable(p))
        return CaptureCapability::Ok;
    return CaptureCapability::KvDtypeUnsupported;
}

int emit_decode_layer(const GraphBuildContext& bctx, const DecodeKitConfig& kcfg,
                      const DecodeLayerHooks& h) {
    ComputeGraph& graph = bctx.graph;
    const auto& cfg = bctx.config;
    const auto& lw = bctx.weights;
    const int hidden_idx = bctx.hidden_idx;
    const DeviceType dev = bctx.device;
    const std::string L = "L" + std::to_string(bctx.layer_idx) + ":";

    // === Attention norm ===
    const TensorPtr qw = h.use_attn_qkv_accessors ? lw.attn_q() : lw.wq();
    const TensorPtr kw = h.use_attn_qkv_accessors ? lw.attn_k() : lw.wk();
    const TensorPtr vw = h.use_attn_qkv_accessors ? lw.attn_v() : lw.wv();
    int normed_idx = emit_fused_attn_norm(bctx, L + "attn_norm", hidden_idx, lw.attn_norm(),
                                          {qw, kw, vw}, /*uses=*/3);

    // === QKV projection ===

    const bool ptq_qk_pair = h.use_attn_qkv_accessors && dev == DeviceType::CUDA &&
                             bctx.seq_len == 1 && qw && kw && qw->dtype() == DataType::PTQ1_0 &&
                             kw->dtype() == DataType::PTQ1_0 && qw->shape()[1] % 1024 == 0 &&
                             std::getenv("FORGE_NO_FUSED_PTQ1_QKVZ") == nullptr;

    int q_full_idx;
    int k_idx;
    if (ptq_qk_pair) {
        const int n1 = static_cast<int>(qw->shape()[0]);
        const int n2 = static_cast<int>(kw->shape()[0]);
        int32_t pair_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
        pair_params[0] = n1;
        int pair_idx = graph.add_node(L + "qk_pair", OpType::GEMV_PAIR,
                                      {ref(normed_idx), graph.add_input(qw), graph.add_input(kw)},
                                      pair_params, dev);
        int32_t q_half[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
        q_half[0] = 0;
        q_half[1] = n1;
        q_full_idx =
            graph.add_node(L + "qk_pair_q", OpType::SPLIT_PAIR_HALF, {ref(pair_idx)}, q_half, dev);
        int32_t k_half[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
        k_half[0] = n1;
        k_half[1] = n2;
        k_idx =
            graph.add_node(L + "qk_pair_k", OpType::SPLIT_PAIR_HALF, {ref(pair_idx)}, k_half, dev);
    } else {
        {
            std::vector<int> q_inputs = {ref(normed_idx), graph.add_input(qw)};
            if (!h.use_attn_qkv_accessors && lw.bq())
                q_inputs.push_back(graph.add_input(lw.bq()));
            q_full_idx =
                graph.add_node(L + "q_proj", OpType::MUL_MAT_TRANSB, q_inputs, nullptr, dev);
        }
        {
            std::vector<int> k_inputs = {ref(normed_idx), graph.add_input(kw)};
            if (!h.use_attn_qkv_accessors && lw.bk())
                k_inputs.push_back(graph.add_input(lw.bk()));
            k_idx = graph.add_node(L + "k_proj", OpType::MUL_MAT_TRANSB, k_inputs, nullptr, dev);
        }
    }
    int v_idx;
    {
        std::vector<int> v_inputs = {ref(normed_idx), graph.add_input(vw)};
        if (!h.use_attn_qkv_accessors && lw.bv())
            v_inputs.push_back(graph.add_input(lw.bv()));
        v_idx = graph.add_node(L + "v_proj", OpType::MUL_MAT_TRANSB, v_inputs, nullptr, dev);
    }

    // qwen35: gate 由 Q 投影经 SPLIT_Q_GATE 切出（与 Q 同一次投影）。
    int gate_idx = -1;
    int q_idx = q_full_idx;
    if (h.attn_gate == DecodeLayerHooks::AttnGate::SigmoidMul && h.attn_gate_from_q_split) {
        int32_t split_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
        split_params[0] = cfg.num_heads;
        split_params[1] = cfg.head_dim;
        q_idx =
            graph.add_node(L + "split_q", OpType::SPLIT_Q, {ref(q_full_idx)}, split_params, dev);
        gate_idx = graph.add_node(L + "split_q_gate", OpType::SPLIT_Q_GATE, {ref(q_full_idx)},
                                  split_params, dev);
    }

    // 可选 per-head Q/K RMS-Norm（在 rope 之前、split 之后施加到 q/k）。
    if (h.use_qk_norm) {
        if (lw.attn_q_norm()) {
            int32_t qk_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
            qk_params[0] = cfg.num_heads;
            qk_params[1] = cfg.head_dim;
            std::memcpy(qk_params + 2, &cfg.rms_norm_eps, sizeof(float));
            q_idx = graph.add_node(L + "q_norm", OpType::QK_NORM,
                                   {ref(q_idx), graph.add_input(lw.attn_q_norm())}, qk_params, dev);
        }
        if (lw.attn_k_norm()) {
            int32_t qk_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
            qk_params[0] = cfg.num_kv_heads;
            qk_params[1] = cfg.head_dim;
            std::memcpy(qk_params + 2, &cfg.rms_norm_eps, sizeof(float));
            k_idx = graph.add_node(L + "k_norm", OpType::QK_NORM,
                                   {ref(k_idx), graph.add_input(lw.attn_k_norm())}, qk_params, dev);
        }
    }

    // === RoPE ===
    auto rope_for = [&](int src, int is_q, int num_h) -> int {
        if (h.rope)
            return h.rope(bctx, src, is_q, num_h);
        return emit_rope_node(bctx, src, is_q, num_h, kcfg);
    };
    int q_rope_idx = rope_for(q_idx, /*is_q=*/1, cfg.num_heads);
    int k_rope_idx = rope_for(k_idx, /*is_q=*/0, cfg.num_kv_heads);

    // === KV 写入 + 读取 + GQA 注意力 ===
    KVNodes kv = emit_kv_nodes(bctx, k_rope_idx, v_idx);
    int attn_idx = emit_flash_attn_node(bctx, q_rope_idx, kv, kcfg);

    // === Attention 输出门控 ===
    // 独立权重门（lfm3 / spark25）: gate = matmul(normed, attn_gate)。
    if (h.attn_gate != DecodeLayerHooks::AttnGate::None && !h.attn_gate_from_q_split) {
        int gate_w_idx = graph.add_input(lw.attn_gate());
        gate_idx = graph.add_node(L + "attn_gate_proj", OpType::MUL_MAT_TRANSB,
                                  {ref(normed_idx), gate_w_idx}, nullptr, dev);
    }
    int gated_idx = attn_idx;
    if (h.attn_gate == DecodeLayerHooks::AttnGate::HeadwiseMulHead) {
        gated_idx = graph.add_node(L + "attn_gate", OpType::SIGMOID_MUL_HEAD,
                                   {ref(gate_idx), ref(attn_idx)}, nullptr, dev);
    } else if (h.attn_gate == DecodeLayerHooks::AttnGate::SigmoidMul) {
        gated_idx = graph.add_node(L + "attn_gate", OpType::SIGMOID_MUL,
                                   {ref(gate_idx), ref(attn_idx)}, nullptr, dev);
    }

    // === 输出投影 + 残差 ===
    const TensorPtr ow = h.use_attn_qkv_accessors ? lw.attn_output() : lw.wo();
    int wo_idx = graph.add_input(ow);

    bool use_attn_proj_fused = h.allow_attn_proj_fused && dev == DeviceType::CPU &&
                               bctx.seq_len == 1 &&
                               (ow->dtype() == DataType::Q4_0 || ow->dtype() == DataType::Q4_K ||
                                ow->dtype() == DataType::Q5_K || ow->dtype() == DataType::Q6_K ||
                                ow->dtype() == DataType::Q2_K || ow->dtype() == DataType::Q3_K);

    int after_attn_idx;
    if (use_attn_proj_fused) {
        after_attn_idx = graph.add_node(
            L + "attn_proj_fused", "attn_proj_fused", {ref(gated_idx), hidden_idx},
            [ow](const std::vector<TensorPtr>& inputs) -> TensorPtr {
                auto wo_dtype = ow->dtype();
                if (wo_dtype == DataType::Q4_0) {
                    return ops::matmul_transB_fused_attn_proj_residual_q4_0(inputs[0], ow,
                                                                            inputs[1]);
                } else if (wo_dtype == DataType::Q4_K) {
                    return ops::matmul_transB_fused_attn_proj_residual_q4_k(inputs[0], ow,
                                                                            inputs[1]);
                } else if (wo_dtype == DataType::Q5_K) {
                    return ops::matmul_transB_fused_attn_proj_residual_q5_k(inputs[0], ow,
                                                                            inputs[1]);
                } else if (wo_dtype == DataType::Q6_K) {
                    return ops::matmul_transB_fused_attn_proj_residual_q6_k(inputs[0], ow,
                                                                            inputs[1]);
                } else if (wo_dtype == DataType::Q2_K) {
                    return ops::matmul_transB_fused_attn_proj_residual_q2_k(inputs[0], ow,
                                                                            inputs[1]);
                } else if (wo_dtype == DataType::Q3_K) {
                    return ops::matmul_transB_fused_attn_proj_residual_q3_k(inputs[0], ow,
                                                                            inputs[1]);
                }
                return ops::add(inputs[1], ops::matmul_transB(inputs[0], ow));
            },
            dev);
    } else {
        int proj_idx = graph.add_node(L + "out_proj", OpType::MUL_MAT_TRANSB,
                                      {ref(gated_idx), wo_idx}, nullptr, dev);
        int to_add = proj_idx;
        // lfm3: post-attention norm 施加在 out_proj 输出上、残差相加之前。
        if (h.post_attn_norm && lw.post_attention_norm()) {
            int pan_w_idx = graph.add_input(lw.post_attention_norm());
            int32_t pan_eps[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
            std::memcpy(pan_eps, &cfg.rms_norm_eps, sizeof(float));
            to_add = graph.add_node(L + "post_attn_norm", OpType::RMS_NORM,
                                    {ref(proj_idx), pan_w_idx}, pan_eps, dev);
        }
        after_attn_idx = graph.add_node(L + "residual_add", OpType::ADD, {hidden_idx, ref(to_add)},
                                        nullptr, dev);
    }

    // === FFN ===
    if (h.ffn)
        return h.ffn(bctx, after_attn_idx);
    // Skip FFN weights missing -> identity layer (matches Lfm2Engine::apply_ffn).
    if (!lw.w1() || !lw.w3() || !lw.w2())
        return after_attn_idx;
    return emit_ffn(bctx, after_attn_idx, h.ffn_gelu);
}

// qwen35 专属 FFN 尾段（两条层路径共用）: post_attention_norm -> gate/up -> silu*mul
// -> down + 残差, follows Qwen35Engine::apply_ffn。与 qwen35 命令式路径逐位一致。
int emit_ffn_qwen35_tail(const GraphBuildContext& bctx, int after_attn_idx) {
    ComputeGraph& graph = bctx.graph;
    const auto& lw = bctx.weights;
    const DeviceType dev = bctx.device;
    const int seq_len = bctx.seq_len;

    // Uses post_attention_norm (not ffn_norm) as the FFN input normalization。
    int ffn_in_idx = after_attn_idx;
    if (lw.post_attention_norm()) {
        int32_t eps_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
        std::memcpy(eps_params, &bctx.config.rms_norm_eps, sizeof(float));
        int post_norm_w_idx = graph.add_input(lw.post_attention_norm());
        ffn_in_idx = graph.add_node("post_attn_norm", OpType::RMS_NORM,
                                    {ref(after_attn_idx), post_norm_w_idx}, eps_params, dev);
    }

    // FFN 融合内核默认关闭（FORGE_FFN_FUSED=1 opt-in）。CPU IQ4_XS decode
    // 的 fused FFN up 已在 AVX2 内核里实现，默认启用，保留 opt-out。
    const bool ffn_fused_enabled = (std::getenv("FORGE_FFN_FUSED") != nullptr);
    const bool cpu_iq4xs_fused = dev == DeviceType::CPU && seq_len == 1 && lw.w1() && lw.w3() &&
                                 lw.w1()->dtype() == DataType::IQ4_XS &&
                                 lw.w3()->dtype() == DataType::IQ4_XS &&
                                 !std::getenv("FORGE_NO_IQ4XS_FUSED_FFN_UP");
    const bool ptq_ffn_up =
        ffn_fused_enabled && dev == DeviceType::CUDA && seq_len == 1 && lw.w1() && lw.w3() &&
        lw.w1()->dtype() == DataType::PTQ1_0 && lw.w3()->dtype() == DataType::PTQ1_0 &&
        lw.w1()->shape()[1] % 1024 == 0 && std::getenv("FORGE_NO_FUSED_PTQ1_FFN_UP") == nullptr;
    bool use_ffn_up_fused =
        cpu_iq4xs_fused || ptq_ffn_up ||
        (ffn_fused_enabled && dev == DeviceType::CUDA && seq_len == 1 && lw.w1() && lw.w3() &&
         ((lw.w1()->dtype() == DataType::Q4_0 && lw.w3()->dtype() == DataType::Q4_0) ||
          (lw.w1()->dtype() == DataType::Q4_K && lw.w3()->dtype() == DataType::Q4_K) ||
          (lw.w1()->dtype() == DataType::Q5_K && lw.w3()->dtype() == DataType::Q5_K) ||
          (lw.w1()->dtype() == DataType::Q8_0 && lw.w3()->dtype() == DataType::Q8_0)));
    int ffn_mid_idx;
    if (use_ffn_up_fused) {
        int w1_idx = graph.add_input(lw.w1());
        int w3_idx = graph.add_input(lw.w3());
        ffn_mid_idx = graph.add_node("ffn_up_fused", OpType::FFN_UP_FUSED,
                                     {ref(ffn_in_idx), w1_idx, w3_idx}, nullptr, dev);
    } else {
        int w1_idx = graph.add_input(lw.w1());
        int gate_idx = graph.add_node("gate_proj", OpType::MUL_MAT_TRANSB,
                                      {ref(ffn_in_idx), w1_idx}, nullptr, dev);
        int w3_idx = graph.add_input(lw.w3());
        int up_idx = graph.add_node("up_proj", OpType::MUL_MAT_TRANSB, {ref(ffn_in_idx), w3_idx},
                                    nullptr, dev);
        int silu_idx = graph.add_node("gate_silu", OpType::SILU, {ref(gate_idx)}, nullptr, dev);
        ffn_mid_idx = graph.add_node("silu_multiply", OpType::MUL, {ref(silu_idx), ref(up_idx)},
                                     nullptr, dev);
    }

    bool use_ffn_down_fused =
        (ffn_fused_enabled && dev == DeviceType::CUDA && seq_len == 1 && !lw.post_ffn_norm() &&
         lw.w2() &&
         (lw.w2()->dtype() == DataType::Q4_0 || lw.w2()->dtype() == DataType::Q4_K ||
          lw.w2()->dtype() == DataType::Q5_K || lw.w2()->dtype() == DataType::Q6_K ||
          lw.w2()->dtype() == DataType::Q8_0 ||
          (lw.w2()->dtype() == DataType::PTQ1_0 && lw.w2()->shape()[1] % 1024 == 0 &&
           std::getenv("FORGE_NO_FUSED_PTQ1_FFN_DOWN") == nullptr)));
    int w2_idx = graph.add_input(lw.w2());
    if (use_ffn_down_fused) {
        return graph.add_node("ffn_down_fused", OpType::FFN_DOWN_FUSED,
                              {ref(ffn_mid_idx), w2_idx, ref(after_attn_idx)}, nullptr, dev);
    }
    int down_idx = graph.add_node("down_proj", OpType::MUL_MAT_TRANSB, {ref(ffn_mid_idx), w2_idx},
                                  nullptr, dev);
    return graph.add_node("ffn_residual_add", OpType::ADD, {ref(after_attn_idx), ref(down_idx)},
                          nullptr, dev);
}

}  // namespace forge
