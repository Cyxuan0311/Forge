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

### Phase 3 — SenseNova 引擎（loop + mHC + GDN + full attn）
- `SensenovaLoopEngine : TransformerEngine`（或继承 Qwen35Engine）
- `forward_layer` 重写：mhc_kind==0 走标准残差（复用 Qwen35），
  mhc_kind==1/2 走 mHC 双流子层（route→norm→attn/ffn→merge）
- loop 别名由权重加载阶段保证（layers[i]=layers[i-shift]），执行时按 56 顺序遍历
- 复用 Qwen35FullAttention / Qwen35LinearAttention / FfnExecutor
- CPU 前向跑通，关键算子对比参考

### Phase 4 — CUDA 路径
- mHC CUDA kernel 接入（lctx.device==CUDA）
- 其余复用项目 CUDA 算子（flash attn, GDN CUDA, FfnExecutor CUDA）
- 验证 CUDA 前向

### Phase 5 — forge-cli 集成 + 端到端验证
- engine 注册到 arch_registrations（Phase 1 已做）
- 端到端文本生成，对比参考（关键算子逐位，整体文本合理）
- 全量构建 + ctest

## 4. 风险
- mHC route/merge 的 Sinkhorn 数值必须与 ggml 逐位（exp/log 顺序）
- 融合张量切分偏移（qkv_gate: 8192+4096; beta_alpha: 32+32）
- loop 别名：KV cache 层索引与执行层索引的映射（重复层需独立 KV 状态）
- 56 层执行但只有 32 组权重，recurrent state / KV 需按执行层索引分配
- 6GB 显存：模型 Q4_K_M 5.4GB，CUDA 推理显存紧张，可能需要分层或仅 CPU 基线
