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

### Phase 5 — forge-cli 集成 + 端到端验证 ✅
- engine 注册到 arch_registrations，`forge-cli` 标准流程驱动
- 端到端文本生成 CPU/CUDA 均跑通；全量构建 + 83/83 ctest 通过

### Phase 6 — 数值对齐完成 ✅（输出合理文本）
通过 golden fork 逐层对比定位并修复了乱码根因：

- **根因：mHC 子层的 `packed->slice(1,0,d)` 是非连续 stride view**。`Tensor::slice`
  对部分列切片会**错误地重算 stride**（packed 行宽 d+6=4102，但 slice 得到的
  stride 被算成 d=4096）。Forge 的所有 op（rms_norm/matmul）按 `data_ + r*cols`
  紧凑读取、忽略 stride，导致 mHC 分支的 norm/attn/ffn 输入错位。
  修复：新增 `extract_cols()`，按父张量行宽手动把 `[c0,c1)` 列物化为连续 FP32
  张量，替换 branch 与双流 a/b 的 slice。
- **逐层验证**（llama-debug REF_DUMP_DIR dump 参考 l_out）：层 0–54 全部
  corr≈0.9995+、rms ratio≈1.0；层 55 末 token corr=0.9988。整个 56 层 backbone
  与参考数值对齐。
- **端到端输出**：`forge-cli ... -p "The capital of France is"` →
  `" Paris. The Eiffel Tower is located in which city?"`（CPU 与 CUDA offload 均合理）。
- 之前排查中确认的环节（均正确，非主因）：tokenizer、output head（corr 0.9999）、
  NaN 修复、layer_kinds 派生、GDN 递推（0–3 层 corr 1.0）、mHC route/merge。

**Golden 工具链的关键坑**：转换脚本 `/tmp/convert_sn_gguf.py` 里
`gguf.dequantize(...).reshape(t.shape)` 是错的——dequantize 返回 [out,in]，reshape
成 [in,out] 会打乱数据，导致参考 fork 加载错误权重、输出乱码。正确做法是直接传
[out,in] 数组给 gguf writer（它写出的 GGUF shape 是 data.shape 的反转）。修复后
参考 fork 输出正常（"Okay, let me see."），golden 才可信。

### 已知限制 / 后续优化
- 6GB 显存放不下全量权重（-ngl 全部会 OOM），仅 offload 可行
- 性能：`extract_cols` 在 offload 下引入逐层 D2H 拷贝，decode ~1.4s/tok
  （修复前 ~0.29s/tok，但当时输出错误）；纯 CPU decode 仍较慢。后续可优化为
  修正 `Tensor::slice` 的 stride 计算，或让 mhc op 直接接受 stride 参数。

## 4. 风险
- mHC route/merge 的 Sinkhorn 数值必须与 ggml 逐位（exp/log 顺序）
- 融合张量切分偏移（qkv_gate: 8192+4096; beta_alpha: 32+32）
- loop 别名：KV cache 层索引与执行层索引的映射（重复层需独立 KV 状态）
- 56 层执行但只有 32 组权重，recurrent state / KV 需按执行层索引分配
- 6GB 显存：模型 Q4_K_M 5.4GB，CUDA 推理显存紧张，可能需要分层或仅 CPU 基线
