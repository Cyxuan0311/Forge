# SenseNova-Loop-9B 接入计划

## 0. 模型与参考

- 文件：`/mnt/g/AI/SenseNova-Loop-9B/SenseNova-Loop-9B-Q4_K_M.gguf`（5.4GB, Q4_K_M）
- 架构：`sensenova_loop`，纯文本 LLM，走 `forge-cli`
- 权威参考：llama.cpp fork `GuideboardLabs/llama.cpp-sensenova-loop` 分支 `sensenova-loop`
  （已下载关键源码到 `/mnt/f/sensenova_ref/`）
  - `src/models/sensenova-loop.cpp`（794 行）：load_arch_tensors + build_arch_graph
  - `ggml/src/ggml-cpu/ops.cpp:12526`：mHC route/merge kernel（Sinkhorn）
  - `ggml/src/ggml.c:5757`：ggml_mhc_route/merge 定义

## 1. 架构要点

- **32 存储块 / 56 执行**：层 4-27 执行 2 次，权重别名共享（`layers[i] = layers[i-shift]`, shift=24）
- **混合注意力**：每 4 层 1 个全注意力（层 3,7,...），其余 GDN 线性注意力
  - `attention.recurrent_layers=[1,1,1,0,...]`（1=recurrent/GDN, 0=full）
- **mHC 2 流路由**（层 4-27）：route（RMS over 2 streams → 8 logits → 2 gates + 2×2 matrix via 20-iter Sinkhorn）→ 子层 → merge
- **融合张量切分**：
  - `attn_qkv_gate` [4096,12288] → wqkv [4096,8192] + gate [4096,4096]
  - `ssm_beta_alpha` [4096,64] → beta [4096,32] + alpha [4096,32]
- **GDN 参数**：d_state=128, n_group=16, dt_rank=32, inner=4096, conv_kernel=4
- **YaRN RoPE**：sections=[11,11,10,0], base=1e7, factor=2, orig=262144, ctx=524288
- **MTP**：nextn_predict_layers=1, blk.56.nextn.*
- **tokenizer**：pre=qwen35（落默认 GPT-2 路径，无需改）

## 2. 项目可复用设施

- `Qwen35Engine`（继承 TransformerEngine）：full-attn + GDN 混合层调度范式
- `Qwen35LinearAttention`：GDN recurrence + conv1d（数学与 SenseNova 一致）
- `Qwen35RecurrentMemory` + `HybridMemory`：SSM 状态管理
- `Qwen35FullAttention` + flash attention（GQA）
- `FfnExecutor`：SwiGLU FFN
- GDN 算子（cuda_gdn.cu, gdn.cpp）

## 3. 分阶段实施

### Phase 1 — 加载与注册（能 --info + 加载）
- 新增 `parse_sensenova_loop_config`（config parser）：读全部超参，`use_ssm=true`,
  `n_nextn_layers=1`, `num_layers=56`（扣 MTP）, YaRN, loop/mhc 参数
- `ModelConfig` 增字段：mhc_streams/iterations, loop_start/end/count,
  mhc_layer_kinds（vector）, recurrent_layers（vector）
- `arch_weight_init.cpp`：融合张量切分（qkv_gate, beta_alpha）
- `model.cpp`：blk.N → layers.N 规范化 + 融合张量拆分；MTP 加载
- `model_weights.cpp`：层型判定（full vs linear）+ 排除 wq/wk/wv 校验
- `arch_registrations.cpp`：注册 config/weight/capability/engine
- 验证：`forge-cli --info` 显示 56 层 + MTP 分离，无告警；能 load

### Phase 2 — mHC 路由算子（关键新算子，CPU+CUDA，逐位）
- CPU kernel `mhc_route`/`mhc_merge`（移植 ggml ops.cpp:12526）
  - route: RMS over 2 streams → 8 logits (matmul w/bias) → pre0/pre1/post0/post1
    sigmoid gates + 2×2 Sinkhorn 20 iter
  - merge: out_a = m00*a + m01*b + post0*x; out_b = m10*a + m11*b + post1*x
- CUDA kernel 对应版本
- 用参考 dump 验证逐位（关键算子）

### Phase 3 — SenseNova 引擎 ✅
- `SensenovaLoopEngine : Qwen35Engine`，复用其量化权重/KV cache/GDN memory/MTP
- 重写 `forward_request`：56 层执行循环，维护 mHC 双流（stream_b_）
  - kind==0：复用 Qwen35Engine::forward_layer（单流标准层）
  - kind==1/2：mHC 双流子层 route→norm→attn/ffn→merge，离开时平均双流
  - 子层是单流的（参考设计），复用 full_attention_/linear_attention_/SwiGLU
- loop 别名在 model.cpp 权重加载阶段完成（执行层 28-51 → 存储块 4-27）
- 融合张量切分（attn_qkv_gate→qkv+gate, ssm_beta_alpha→beta+alpha）在加载阶段
- **CPU 端到端跑通**：`forge-cli -m ... -ngl 0 -p "..." -n 6` 成功生成，无崩溃

### Phase 4 — CUDA 路径 ✅（量化 + offload）
- mHC route/merge 有 CUDA kernel（Phase 2），按 device 分派
- 修复 partial offload 的跨设备一致性（stream/router 权重随层设备移动）
- **CUDA offload 跑通**：`forge-cli -m ... -ngl 4 -p "..." -n 2` 成功生成，decode ~287ms/tok
- 注：6GB 显存放不下 5.81GB 全量权重，完整 GPU 需更大显存机器

### Phase 5 — forge-cli 集成 + 端到端验证 ✅（功能层面）
- engine 注册到 arch_registrations，`forge-cli` 标准流程驱动
- 端到端文本生成 CPU/CUDA 均跑通；全量构建 + 83/83 ctest 通过

### 已知限制（WIP）
- **输出文本尚不合理（乱码）**：关键 mHC 算子逐位对齐，但整体未与参考逐 token 对齐。
  可能原因：YaRN 表/MRoPE sections 细节、GDN gate/beta 语义、mHC norm 折入方式、
  loop 边界 KV 状态、MTP 未接入 draft。需对照参考 dump 逐阶段数值验证。
- 6GB 显存放不下全量权重（-ngl 全部会 OOM），仅 offload 可行
- 性能：纯 CPU prefill ~35s、decode ~43s/tok（朴素标量）；offload decode ~287ms/tok
- 优化空间：量化 matmul 已在用，但 GDN/mHC 仍有大量小算子开销

## 4. 风险
- mHC route/merge 的 Sinkhorn 数值必须与 ggml 逐位（exp/log 顺序）
- 融合张量切分偏移（qkv_gate: 8192+4096; beta_alpha: 32+32）
- loop 别名：KV cache 层索引与执行层索引的映射（重复层需独立 KV 状态）
- 56 层执行但只有 32 组权重，recurrent state / KV 需按执行层索引分配
- 6GB 显存：模型 Q4_K_M 5.4GB，CUDA 推理显存紧张，可能需要分层或仅 CPU 基线
