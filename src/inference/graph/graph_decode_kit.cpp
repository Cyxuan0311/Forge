#include "forge/inference/graph/graph_decode_kit.h"

#include <cstring>
#include <cstdlib>
#include <memory>

#include "forge/cuda_kernels.h"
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
                      bool use_neox, DeviceType dev, int n_rot) {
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
}

int emit_rope_node(const GraphBuildContext& bctx, int src_idx, int is_q, int num_h,
                   const DecodeKitConfig& kcfg) {
    int32_t rope_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
    pack_rope_params(rope_params, is_q, num_h, kcfg.head_dim, bctx.seq_len, kcfg.rope_theta,
                     kcfg.use_neox_rope, bctx.device, kcfg.rope_rot_dim);
    int idx = bctx.graph.add_node(is_q ? "q_rope" : "k_rope", OpType::ROPE, {ref(src_idx)},
                                  rope_params, bctx.device);
    bctx.record_start_pos_slot(idx, kRopeStartPosOffset);
    return idx;
}

KVNodes emit_kv_nodes(const GraphBuildContext& bctx, int k_rope_idx, int v_idx, bool full_view) {
    ComputeGraph& graph = bctx.graph;
    KVCache& kv_cache = bctx.kv_cache;
    const int layer_idx = bctx.layer_idx;
    const int seq_len = bctx.seq_len;
    const DeviceType dev = bctx.device;
    auto runtime = bctx.runtime;
    // 读取侧返回整块 store, 可见长度由注意力节点的 kv_len 参数给出。
    // ring buffer 层除外: 物理行序被旋转, 必须走 get_key_filled 的重排。
    if (kv_cache.use_ring_buffer(layer_idx))
        full_view = false;

    KVNodes out;

    // Dst 模式（捕获路径）: CUDA + 整块 store 视图 + 非量化 KV + 单 token。
    // CPY_K dst 内核把 k_rope/v 就地写进 store —— store 作为图输入, 指针跨 step
    // 恒定, 因此可被 CUDA Graph 捕获。注意力直接读 store 输入, 不再经过 get_k/get_v
    // 闭包（闭包被 is_compatible 拒绝, 整个 decode 图无法捕获）。写入节点 build 顺序
    // 早于注意力, 同流内核 FIFO, 故 cpy_k 先于注意力完成（无需显式依赖边）。
    // 多 token 写入（prefill）需要按区间写 store, 内核只支持单行, 退回闭包。
    bool can_dst = (dev == DeviceType::CUDA && full_view && seq_len == 1);
    if (can_dst) {
        const KVCacheDType kdt = kv_cache.kv_dtype();
        if (kdt == KVCacheDType::FP32) {
            // FP32: store tensor 既写也读, 无 mirror。dtype_code=0。
            auto k_store = kv_cache.get_key(layer_idx);
            auto v_store = kv_cache.get_value(layer_idx);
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
                cpy_params[11] = static_cast<int>(k_store->shape()[0]);  // max_rows
                cpy_params[12] = 0;  // KVCacheDType::FP32
                int64_t host_row0 = 0;
                std::memcpy(cpy_params + 13, &host_row0, sizeof(int64_t));

                out.write_idx = graph.add_node("cache_cpy", OpType::CPY_K,
                                               {ref(k_rope_idx), ref(v_idx)}, cpy_params, dev);
                bctx.record_start_pos_slot(out.write_idx, 13);
                if (bctx.kv_write_layers) bctx.kv_write_layers->push_back(layer_idx);
                out.full_view = true;
                out.stores_as_inputs = true;
                out.k_idx = graph.add_input(k_store);
                out.v_idx = graph.add_input(v_store);
                return out;
            }
            can_dst = false;
        } else if (kdt == KVCacheDType::F16) {
            // F16: 量化数据在 store.bytes（无 Tensor）, 注意力读的是 dequantize_layer
            // 维护的 FP32 mirror（get_key 返回它）。捕获路径必须双写: 内核把行量化成
            // F16 写 store.bytes, 同时把 dequant(F16) 写 mirror —— 与闭包路径
            // （update + dequantize_layer）的数值逐位一致。mirror 为空时在 build 期
            // 物化一次（host 侧, 捕获外, 指针此后恒定）。
            void* k_bytes = kv_cache.d_q_key_cache(layer_idx);
            void* v_bytes = kv_cache.d_q_value_cache(layer_idx);
            auto k_mirror = kv_cache.get_key(layer_idx);
            auto v_mirror = kv_cache.get_value(layer_idx);
            if ((!k_mirror || !v_mirror) && k_bytes && v_bytes) {
                kv_cache.dequantize_layer(layer_idx);
                k_mirror = kv_cache.get_key(layer_idx);
                v_mirror = kv_cache.get_value(layer_idx);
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
                cpy_params[11] = static_cast<int>(k_mirror->shape()[0]);  // max_rows
                cpy_params[12] = 1;  // KVCacheDType::F16
                int64_t host_row0 = 0;
                std::memcpy(cpy_params + 13, &host_row0, sizeof(int64_t));

                out.write_idx = graph.add_node("cache_cpy", OpType::CPY_K,
                                               {ref(k_rope_idx), ref(v_idx)}, cpy_params, dev);
                bctx.record_start_pos_slot(out.write_idx, 13);
                if (bctx.kv_write_layers) bctx.kv_write_layers->push_back(layer_idx);
                out.full_view = true;
                out.stores_as_inputs = true;
                // 注意力输入 = FP32 mirror（指针恒定, 与闭包路径读的是同一块缓冲）
                out.k_idx = graph.add_input(k_mirror);
                out.v_idx = graph.add_input(v_mirror);
                return out;
            }
            can_dst = false;
        } else {
            can_dst = false;  // 量化 KV: 退回闭包
        }
    }

    // 写入节点没有有意义的输出, 但图节点必须返回一个 Tensor。构建时分配一次并
    // 捕获进闭包: 否则每个 decode step 每层都要 cudaMalloc(4B) + free 一次
    // (28 层 = 56 次分配/token, 全部是纯开销)。
    auto placeholder = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{1}, dev);

    // 写入: start_pos / seq_id 从 runtime 读取而非捕获, 使缓存图可跨位置复用。
    out.write_idx = graph.add_node(
        "cache_cpy", "cpy_k", {ref(k_rope_idx), ref(v_idx)},
        [&kv_cache, layer_idx, seq_len, dev, runtime, placeholder](
            const std::vector<TensorPtr>& inputs) -> TensorPtr {
            kv_cache.update(layer_idx, runtime->seq_id, runtime->start_pos, inputs[0], inputs[1],
                            seq_len);
            // dequantize for ANY non-FP32 KV cache dtype (FP16, Q8_0, Q4_0, ...),
            // not just Q4_0. dequantize_layer early-returns for FP32.
            kv_cache.dequantize_layer(layer_idx);
            return placeholder;
        },
        dev);

    // 读取: 返回整块 KV store（指针恒定）。注意力只读前 kv_len 行, 所以
    // store 中尚未写入的行不会被访问。整块视图消除了每步一次 slice 构造。
    auto read_k = [&kv_cache, layer_idx, dev,
                   full_view](const std::vector<TensorPtr>&) -> TensorPtr {
        TensorPtr k = full_view ? kv_cache.get_key(layer_idx) : kv_cache.get_key_filled(layer_idx);
        if (dev == DeviceType::CUDA && k && k->device() == DeviceType::CPU) {
            auto k_cuda = std::make_shared<Tensor>(DataType::FP32, k->shape(), DeviceType::CUDA);
            k_cuda->copy_from(*k);
            k = k_cuda;
        }
        return k;
    };
    auto read_v = [&kv_cache, layer_idx, dev,
                   full_view](const std::vector<TensorPtr>&) -> TensorPtr {
        TensorPtr v = full_view ? kv_cache.get_value(layer_idx) : kv_cache.get_value_filled(layer_idx);
        if (dev == DeviceType::CUDA && v && v->device() == DeviceType::CPU) {
            auto v_cuda = std::make_shared<Tensor>(DataType::FP32, v->shape(), DeviceType::CUDA);
            v_cuda->copy_from(*v);
            v = v_cuda;
        }
        return v;
    };

    out.full_view = full_view;
    out.k_idx = graph.add_node("get_k", "get_k", {ref(out.write_idx)}, read_k, dev);
    out.v_idx = graph.add_node("get_v", "get_v", {ref(out.write_idx)}, read_v, dev);
    return out;
}

// Phase 11-B4: 共享 x 量化节点。见头文件注释。
void maybe_emit_shared_x_quant(const GraphBuildContext& bctx, int normed_idx) {
#ifndef USE_CUDA
    (void)bctx;
    (void)normed_idx;
#else
    if (bctx.device != DeviceType::CUDA || bctx.seq_len != 1) return;

    const auto& lw = bctx.weights;
    const DataType dt = lw.wq()->dtype();
    if (lw.wk()->dtype() != dt || lw.wv()->dtype() != dt) return;
    // 只有这两个 launcher 接入了 gemv_take_x_q8(); 其它 dtype 的 GEMV 不会
    // 消费槽位, 留在原地反而可能污染后续 matmul。
    if (dt != DataType::Q4_0 && dt != DataType::Q4_K) return;
    // 分发被 env 改写时 kernel 变体不可预期, 不启用。
    if (std::getenv("FORGE_MATMUL_PATH") || std::getenv("FORGE_FORCE_TC") ||
        std::getenv("FORGE_FORCE_MMQ"))
        return;
    // A/B 开关。
    if (std::getenv("FORGE_NO_SHARED_X")) return;

    ComputeGraph& graph = bctx.graph;
    // SHARED_X_QUANT dst 节点: 无闭包, 可被 CUDA Graph 捕获。内核就地量化 x 到
    // 共享槽（uses=3 匹配 q/k/v 三个投影), 不分配输出（dst 缓冲被内核忽略）。
    int32_t sx_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
    sx_params[0] = 3;  // uses: q/k/v 共享这份量化
    graph.add_node("qkv_x_quant", OpType::SHARED_X_QUANT, {ref(normed_idx)}, sx_params,
                   DeviceType::CUDA);
#endif
}

int emit_flash_attn_node(const GraphBuildContext& bctx, int q_rope_idx, const KVNodes& kv,
                         const DecodeKitConfig& kcfg) {
    ComputeGraph& graph = bctx.graph;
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
    // 捕获时 kv_len 来自 dev_dyn[1]; host 回退时由 record_kv_len_slot 补丁 params[5..6]。
    std::memcpy(fa_params + 7, &bctx.dev_dyn_params, sizeof(void*));

    // K/V 引用: dst 模式下 kv.k_idx/v_idx 是 store 的图输入下标(>=0), 直接作为图输入;
    // 闭包模式下是 get_k/get_v 节点下标(也是正数!), 必须 ref() 引用 —— 用
    // stores_as_inputs 标志区分, 不能靠符号。
    std::vector<int> attn_inputs = {ref(q_rope_idx)};
    attn_inputs.push_back(kv.stores_as_inputs ? kv.k_idx : ref(kv.k_idx));
    attn_inputs.push_back(kv.stores_as_inputs ? kv.v_idx : ref(kv.v_idx));
    int idx = graph.add_node("attention", OpType::FLASH_ATTN_GQA, attn_inputs, fa_params, dev);
    // 只有整块视图模式才需要显式长度; 切片模式的形状已经隐含了正确长度,
    // 但仍然登记（值相同）以便两种模式共用一条代码路径。
    if (kv.full_view)
        bctx.record_kv_len_slot(idx, kAttnKvLenOffset);
    return idx;
}

int emit_ffn(const GraphBuildContext& bctx, int after_attn_idx) {
    ComputeGraph& graph = bctx.graph;
    const auto& lw = bctx.weights;
    const DeviceType dev = bctx.device;
    const int seq_len = bctx.seq_len;

    int ffn_w_idx = graph.add_input(lw.ffn_norm());
    int32_t eps_params[OP_PARAMS_MAX_SIZE / sizeof(int32_t)] = {};
    float ffn_eps = bctx.config.rms_norm_eps;
    std::memcpy(eps_params, &ffn_eps, sizeof(float));
    int ffn_normed_idx = graph.add_node("ffn_norm", OpType::RMS_NORM,
                                        {ref(after_attn_idx), ffn_w_idx}, eps_params, dev);

    int ffn_mid_idx;
    // 融合 up 内核只有 M == 1（decode）会就地写 dst; M > 1 走 separate_path
    // (分配+返回)。prefill 直接走等价的拆分路径（gate/up GEMV + SILU + MUL,
    // 全 typed dst）, 避免 compute+blit 的额外拷贝。
    bool use_ffn_up_fused =
        (dev == DeviceType::CUDA && seq_len == 1 &&
         ((lw.w1()->dtype() == DataType::Q4_0 && lw.w3()->dtype() == DataType::Q4_0) ||
          (lw.w1()->dtype() == DataType::Q4_K && lw.w3()->dtype() == DataType::Q4_K)));
    if (use_ffn_up_fused) {
        // Phase 11: typed FFN_UP_FUSED 节点（dst 内核 + planner 形状传播已接入）。
        int w1_idx = graph.add_input(lw.w1());
        int w3_idx = graph.add_input(lw.w3());
        ffn_mid_idx = graph.add_node("ffn_up_fused", OpType::FFN_UP_FUSED,
                                     {ref(ffn_normed_idx), w1_idx, w3_idx}, nullptr, dev);
    } else {
        int w1_idx = graph.add_input(lw.w1());
        int gate_idx = graph.add_node("gate_proj", OpType::MUL_MAT_TRANSB,
                                      {ref(ffn_normed_idx), w1_idx}, nullptr, dev);
        int w3_idx = graph.add_input(lw.w3());
        int up_idx = graph.add_node("up_proj", OpType::MUL_MAT_TRANSB,
                                    {ref(ffn_normed_idx), w3_idx}, nullptr, dev);
        // Phase 11: silu(gate) * up 拆成两个 typed 节点（都有 dst 内核）。
        // 闭包版每步分配一个 [M, inter] 张量再拷回 planner 缓冲; 拆开后全程
        // dst 注入, 零分配 —— 数值完全一致（逐元素, 无归约）。
        int silu_idx =
            graph.add_node("gate_silu", OpType::SILU, {ref(gate_idx)}, nullptr, dev);
        ffn_mid_idx = graph.add_node("silu_multiply", OpType::MUL,
                                     {ref(silu_idx), ref(up_idx)}, nullptr, dev);
    }

    // 融合 down 的 CUDA 内核只实现 M == 1（decode）: prefill 必须走
    // down_proj + 残差, 否则整段 prefill 只写第一行 -> 首个 token 起就乱码。
    bool use_ffn_down_fused =
        (dev == DeviceType::CUDA && seq_len == 1 &&
         (lw.w2()->dtype() == DataType::Q4_0 || lw.w2()->dtype() == DataType::Q4_K ||
          lw.w2()->dtype() == DataType::Q5_K || lw.w2()->dtype() == DataType::Q6_K)) ||
        (dev == DeviceType::CPU && seq_len == 1 &&
         (lw.w2()->dtype() == DataType::Q4_0 || lw.w2()->dtype() == DataType::Q4_1 ||
          lw.w2()->dtype() == DataType::Q4_K || lw.w2()->dtype() == DataType::Q5_K ||
          lw.w2()->dtype() == DataType::Q6_K || lw.w2()->dtype() == DataType::Q2_K ||
          lw.w2()->dtype() == DataType::Q3_K));
    if (!use_ffn_down_fused) {
        int w2_idx = graph.add_input(lw.w2());
        int down_idx = graph.add_node("down_proj", OpType::MUL_MAT_TRANSB,
                                      {ref(ffn_mid_idx), w2_idx}, nullptr, dev);
        return graph.add_node("ffn_residual_add", OpType::ADD,
                              {ref(after_attn_idx), ref(down_idx)}, nullptr, dev);
    }

    if (dev == DeviceType::CUDA) {
        // Phase 11: typed FFN_DOWN_FUSED 节点。
        int w2_idx = graph.add_input(lw.w2());
        return graph.add_node("ffn_down_fused", OpType::FFN_DOWN_FUSED,
                              {ref(ffn_mid_idx), w2_idx, ref(after_attn_idx)}, nullptr, dev);
    }

    // CPU fused FFN down + residual
    return graph.add_node(
        "ffn_down_fused", "ffn_down_fused", {ref(ffn_mid_idx), ref(after_attn_idx)},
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

}  // namespace forge
