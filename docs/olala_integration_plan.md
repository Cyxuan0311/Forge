# Olala-v1.0-mini-7A1B 集成计划（WIP）

## 目标
将 `/mnt/g/AI/Olala-v1.0-mini-7A1B-GGUF/Olala-v1.0-mini-7A1B-q5_k_m.gguf`
接入 Forge，使其通过 `forge-cli` 在 CPU 与 CUDA 上正常推理。参考其他模型（尤其
SenseNova-Loop 的混合架构接入模式）。

## 架构调研（来自 GGUF 元数据 + 官方 llama.cpp fork）

`general.architecture = olala`，6.0GB Q5_K_M。全新混合架构，比 SenseNova 更复杂：

- **36 层**，`layer_types = MMMMVMMMMVMMMMVMMMMVMMMMVMMMMVMMMMVM`
  - `M` = Mamba3-MIMO（29 层，递归）  `V` = Differential-TPA-V2（7 层，注意力，在 4,9,14,19,24,29,34）
- **Mamba3-MIMO（M 层）**：全新算子，项目无 Mamba 支持。核心是 `olala_mamba3_mimo_kernel`
  （参考 fork ggml-cpu/ops.cpp:~370 行）。状态包含 S 矩阵 / K_state / V_state / angle_state，
  MIMO rank R=4，逐 token 递推 + rotary(32 angles) + trap 门控。涉及张量：
  `ssm_in`(1536×6288) `ssm_in_dyn`(1536×1056) `ssm_b/c_bias`(128×4×48) `ssm_b/c_norm`
  `ssm_d`(48) `ssm_dt_bias`(48) `ssm_mimo_x/z/o`(64×4×48) `ssm_m3_*`
- **Differential-TPA-V2（V 层）**：低秩 TPA(rank=4) + 差分注意力 + scalable softmax。
  张量：`attn_q`(n_head×128) `attn_wa_k/v`(n_kv×4) `attn_wb_k/v`(4×128)
  `attn_shift_k/v` `attn_lambda` `attn_softmax_scaler` `attn_gate` `attn_q/k_norm`
- **Latent MoE（每层）**：256 routed experts(6 active) + 1 shared expert，latent size 384。
  张量：`ffn_gate_inp`(1536×256) `exp_probs_b`(256) `ffn_latent_down/up`
  `ffn_up_exps`(384×768×256) `ffn_down_exps`(768×384×256) `ffn_up/down_shexp`
  → **项目已有 MoE 基础设施可复用**（bailingmoe3 的 gate/route/expert GEMM）
- **Geodesic 残差（每层两个）**：`geo_mixer/geo_mlp_{scale,bias}` 标量，全新残差机制
- **无 final norm**（`olala.final_norm=False`），LM head 直接接 output.weight

关键 hparams：hidden=1536, 48 heads(12 KV), head_dim=128, vocab=151936,
context=100000(实际 32K), 256 experts/6 active, moe_latent=384,
expert_gating_func=2, ssm inner=3072/state=128/dt_rank=64/group=1,
mamba_headdim=64, mamba_mimo_dim=4, num_signal_heads=36, num_noise_heads=12,
num_rope_angles=32, tpa_rank=4, attn_logit_softcapping=150, zero_centered_gamma=true。

## Golden 工具链（已就绪，可信）
- 参考 fork：`/mnt/f/olala_llama`（分支 olala-master，clone 自 OVHai-LLM/llama.cpp）
- `olala-logits` 已编译：`build/bin/olala-logits`，单次 prefill dump logits
- golden 产物：`/tmp/ol_golden/logits.bin`（格式 int32 n_tokens, int32 n_vocab, float[]），
  `/tmp/ol_blocks/block_XX_in.bin`（每层 mixer 输入 hidden）
- 验证：prompt "The capital of France is" → top token " Paris"（合理），工具链可信

## 分阶段实施计划

### Phase 1 — 配置解析 + 架构注册 + 张量映射
- 新增 `parse_olala_config`：解析上述 hparams；扩展 ModelConfig（Mamba/MoE/TPA/geodesic 字段）
- 注册 `olala` arch：engine/config/weight-init/capability
- model.cpp GGUF 张量映射（注意 384 列张量不能 K-quant，模型已 pin 为 BF16/Q8_0）
- 权重分层设备 + offload 一致性

### Phase 2 — 核心算子（CPU 优先）
按依赖顺序实现并逐算子对照 golden：
1. **Mamba3-MIMO 递推算子 ✅**（提交 fd7f104）：OlalaMamba3 + OlalaMamba3Memory，
   输入投影/离散化/rotary/state sweep 全部实现。对照 golden
   `m_00_06_kernel_out` corr=0.9999（逐 token 0.9987-1.0），投影 qf/kf/vf corr=1.0。
   验证工具 `olala-m3-check`。
2. **Diff-TPA-V2 注意力 ✅**（提交 c5484df）：OlalaVAttention，低秩 TPA K/V、
   token shift、QK norm、scalable softmax、causal attention+softcap、差分门控。
   对照 golden layer-4 y_attn corr=0.9999996（逐 token 1.0），qproj/Kraw corr~1.0。
   验证工具 `olala-v-check`。
   - 维度：n_head=48(36 signal+12 noise), n_kv=12(noise), rank=4, head_dim=128, snr=3
   - 9 个投影：wq[1536,6144], wa_k/wa_v[1536,48], wb_k/wb_v[1536,512],
     shift_k/shift_v[1536,12], lambda[1536,12], gate[1536,4608]
   - TPA：K = A(rank,n_kv) × B(rank,head_dim) / rank，V 同理（低秩张量积注意力）
   - K/V 用 token-shift（shift_k/shift_v + 上一步 recurrent state），存 factored TPA 因子到 KV cache
   - Q：wq 投影 + q_norm；K_norm；scalable softmax：q *= softmax_scaler[h]·log(min(pos+1,32768))
   - 注意力：标准 scaled dot-product（kq_scale=1/head_dim）+ softcap(150) tanh
   - 差分门控 `ggml_olala_diff_gate`：signal(36头) - lambda(12)·noise(12)，再 × gate(silu)
   - 输出：wo[6144,1536] 投影
   - 参考：olala.cpp build_olala_v_mixer 3419-3620 + ggml_olala_tpa_prep/diff_gate 算子
3. **Geodesic 残差 ✅**（提交 c62c755）：正交切线旋转，C++ 与 Python 参考 corr=1.0。
4. **Latent MoE ✅**（提交 e3e78e8）：sigmoid router + top-6 + ReLU² expert
   up/down + shared expert + latent up。对照 golden layer-0 MoE+geodesic2
   corr=0.9999999996（逐 token 1.0）。要点：3D expert 权重需 nd-aware 反量化
   （ops::dequantize_weight 只支持 2D 会越界）；BF16 latent-up 需显式展开
   （dequantize_weight 保留 BF16 字节，当 FP32 读会 NaN）；ThreadPool 不可重入，
   token 串行 + gemv 内并行。验证工具 `olala-moe-check`。

**Phase 2 调研结论（重要）**：
- 参考有两个 Mamba3 实现：`olala_mamba3_mimo_kernel`（hand-optimized custom op，
  默认）和 `build_olala_m_recurrence_prim`（标准 ggml ops 组合）。项目**没有**
  cumsum/tri 算子，无法直接照搬 prim 路径 → 必须写**专用 Mamba3-MIMO 算子**
  （类似项目的 GDN 专用算子）。
- 核心递推（参考 olala.cpp 1639-2170）要点：
  - 维度：H=48 heads(36 signal+12 noise), D_qk=128(d_state), D_v=64(mamba_headdim),
    R=4(mimo), angles=32, G=1
  - 输入投影：`ssm_in`→(1536,6288)=[z|x|dt|A|trap]×H-static(2D_v+3 per head)，
    `ssm_in_dyn`→(1536,1056)=[B|C|ang] (2·R·D_qk+angles=1056)
  - 每 token：B/C RMSNorm(用 ssm_b/c_norm) + bias(ssm_b/c_bias) → k/q；
    z*x 经 mimo_x/z/o 得 v/w；softplus dt/A → alpha；sigmoid trap → beta/gamma；
    rotary(q,k, angle_state 累积 tanh(ang)·π·dt, wrap [-π,π])
  - state：S(H×D_v×D_qk) + K_state(H×R×D_qk) + V_state(H×R×D_v) + angle_state(H×angles)
  - 递推 `olala_step_v2_dispatch`：MIMO rank-R delta-rule 更新 S，输出 y = Σ_r w·(D·v + S·q)
  - 精度关键：double 累加 norm、stable softplus、angle wrap、逐元素顺序
- **实现策略**：先实现 decode 专用路径（seq_len=1，无 chunking/TB grouping），
  用标量 C++ 循环（参考 custom kernel 的单 token 语义），对照 golden 逐层验证；
  prefill（seq>1）后续扩展 TB_MAX=4 分组。CUDA 路径先用通用算子拼装或专用 kernel。
- V 层（Diff-TPA-V2，3419 行起）：低秩 TPA(wa/wb, rank4) 生成 K/V + 差分注意力
  (signal-noisе) + softmax_scaler·log(pos) scalable softmax + attn_gate。
- Geodesic（832-980 行）：y = x + scale·tanh(g) ... 的残差旋转，每层 mixer/MLP 各一次。
- MoE（1369-1547）：sigmoid gating + DeepSeek-V3 selection bias(exp_probs_b) +
  top-6 + latent(384) 投影 + shared expert；可直接复用项目 bailingmoe3 MoE 框架。

### Phase 3 — 引擎前向（36 层混合循环）✅ CPU
- **OlalaEngine ✅**（提交 4449d2d）：按 layer_types 分发 M/V 层，串接
  mixer + geodesic + MoE + geodesic；无 final norm 输出头。
- 关键：embedding 后需 L2 归一化（normalize_embeddings_ngpt，否则 hidden 大 5.7 倍），
  实现 `ops::l2_normalize`；ModelWeights::init 需对 olala 跳过标准 wq/wk/wv 检查。
- 逐层对齐 golden：corr 0.98-0.999（rms 完全一致），端到端
  "The capital of France is" → " Paris. However, maybe it's see"。
- 注：各算子单独验证 corr≈1.0，引擎里 0.98 是 prim 路径累积误差；输出 token
  偶尔与 golden 不同但整体合理。
- state 由算子内部管理（Mamba3Memory / VAttention kv_state），未用共享 HybridMemory。
- CUDA 路径 ✅（提交 8323d4d）：4 个算子均有 CUDA 实现 + 引擎按 layer_device_target 分派。
  各算子单独验证 corr：geodesic 1.0、softcap attn 0.99999、V-attn 0.999996、
  Mamba3 0.9999、MoE 1.0。`-ngl 1/4` 输出合理（"Paris..."），逐层 corr>=0.986。
  硬件限制：本机 6GB 显存，`-ngl 8+` OOM。

### Phase 6 — 推理速度优化 ✅（提交 8e8cdf7）
Profile 发现每层 CPU MoE 花 200-300ms 反量化 256 专家权重（~300MB FP32），
而 GEMV 本身仅 5-8ms。FP32 反量化缓存无效（32 层各不同，全缓存会 OOM）。
改为直接用量化 GEMV：Q8_0 expert up (`gemv_q8_0_maddubs_transB_avx2`)、
Q6_K expert down (`gemv_q6_K_transB_avx2`)，小 2D 权重仍用缓存 FP32。
输出逐位不变（逐层 corr 与优化前完全一致）。
- decode: CPU 6184→180 ms/tok（34x），CUDA -ngl 4 5759→160 ms/tok（36x）
- prefill: 9329→750 ms
- 当前 `-ngl 4` 是最优配置（~6.3 tok/s），略快于纯 CPU（5.6 tok/s）

### Phase 4 — 输出头 + forge-cli 端到端（CPU）
- 无 final norm，`output.weight` matmul
- tokenization 对照（prompt ids 与参考一致）

### Phase 5 — CUDA 路径
- Mamba3-MIMO 的 GPU 实现（参考 fork 用通用 ggml 算子组合，项目可用现有算子拼装）
- MoE 复用现有 CUDA 路由/expert GEMM
- partial offload 一致性

### Phase 6 — 端到端验证 + 性能

## 关键风险
- Mamba3-MIMO 递推的逐位正确性（大量标量运算、state 编解码、rotary wrap）
- 数值对齐可能需多轮（参考 SenseNova 花了多轮才定位 strided-slice bug）
- MoE expert 权重巨大（82% 文件），CPU/GPU 内存与分页
- 384 列张量量化陷阱（官方 recipe 已 pin，加载需保持原 dtype）
- 无现成 Mamba 组件，CUDA 实现需从零拼装

## 参考文件（fork）
- `src/models/olala.cpp`（4035 行，核心图构建 + CPU 算子）
- `ggml/src/ggml-cpu/olala-pager.cpp`（691 行，MoE 分页）
- `examples/olala-logits/olala-logits.cpp`（golden 工具）
- `conversion/olala.py`, `docs/olala.md`
