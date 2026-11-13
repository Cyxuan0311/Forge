# 对标 SGLang 的差距分析与优化实施规划

> 状态：**M0、M1、M2、M3、M3b、M4、M5 已落地；既有 graph-vs-imperative 回归已修复（2026-11-06）；2026-11-07 补齐 kit 全架构默认化、图路径 FP16 KV 逐位一致、KV cache 默认全入口 f16；2026-11-08 补齐 M5 多后端验证层（549/549）、GPU CI 两层防回归网、WP3 优化项 3（MMA prefill 扩到 hd 96/128，opt-in）、以及 WP1 阶段 2b-1（批处理回退原因可观测，零行为改动）；**2026-11-09 修复 2b-2 并发多轮一致性根因（CPU 注意力 prefill 内核在「前缀跳过」形状下全掩码行泄漏 `-1e30` 进 `P·V`，产出 `1e30` 量级垃圾；新增 `gqa-prefill-prefix` 回归测试），2b-2 门控可放心保持放开**；**2026-11-09 完成 2b-3 全套：B.1 不重叠 seq 区间 + B.2 单树强统一（`ServerState` 持有唯一 radix，scheduler 持引用；`KVStorage` 统一 `SeqIdAllocator` 取消数值区间，根除 H2/H3）**；**2026-11-09 完成 2b-2 门控收尾：退役 `session_semantics` / `profiling_active`（B.2 统一 seq + R5 per-request profiler 接线），批处理回退门控由 7 条收敛为 5 条**；**2026-11-09 完成调度策略：LPM 优先共享前缀 + 单步 prefill token 预算（opt-in 默认关闭，B.2 单树使其生效）**；WP2（manifest 收编 + 加载侧 Q2_K/Q3_K/Q4_K/Q5_K/Q6_K requant 与三个 K-type 编码器布局修复均于 2026-11-12 完成，M6 已关闭，§9.2 用例 5 已落地；FP8 block-wise / FP4 待实施）、WP3 优化项 4（去 RING_GATHER）已于 2026-11-13 关闭为 blocked（架构阻挡 + 实测无收益，§7）；优化项 5（paged Q4_K 直索引）已于 2026-11-12 闭环（§9.15）；**WP4 方案 B 已于 2026-11-10 实施（按层降级 eager island + 拓扑缓存修复）**；**2026-11-10 完成决策点 7 上限解耦（`FORGE_SCHED_BACKLOG`：解耦 429 准入上限与 scheduler 活跃上限，LPM 现可在 server 路径从 waiting 积压挑最长前缀；spark25 A/B 显示小模型 prefill 主导负载下排序无可见吞吐收益，保持 opt-in）**　|　**2026-11-11 收口决策点 1/4/5/6/7**（1 contiguous 回退正式关闭、4 量化验收双重门槛固化、5 GPU CI 决策落地仅剩运维、6 MMA prefill hd>64 扩面端到端 A/B 无可见收益保持 opt-in、7 LPM/prefill 预算保持 opt-in 关闭）　|　**2026-11-11 补做 Q4_K 端到端闭环（§9.13）：修正 CUDA/CPU 两个 Q4_K 量化器产出标准 GGUF `block_q4_K`，补 `q4k-quant-abs` 独立 golden 绝对精度网，修 spark2_5 `--kv-cache-dtype` 失效（含默认 f16 对齐决策），真实 Spark2_5 A/B 确认 `FUSED_Q4_K_DECODE` 被选中且文本与物化基线逐字一致**；**2026-11-11 修 fp16 subnormal 既有失败（§9.14）：CPU 标量 FP32↔FP16 转换各差一位、令 `paged-kv-numerics` 的 f16 writer 字节不等；补 `f16-subnormal` 确定性回归网，全量 ctest 74/74**　|　**2026-11-12 收口 §11 决策点 3：不做 HF safetensors，定位 GGUF 生态引擎**（HF 模型走离线转换；§6 / §11.3 / §10.1 汇总行同步，7 个决策点至此全部关闭）；修正原汇总行把已完成的决策点 2 列为「仍开放」的矛盾措辞　|　**2026-11-12 收口 M6**：新增 `quant-format-gemv-parity`（host-only 219/219，独立 FP32 golden + decode GEMV / prefill GEMM / prefill 物化双路径 + 判别力自检），PR 白名单 24→25、ctest 76→77；WP2 加载侧格式转换里程碑关闭　|　基线：**2026-11-12 已收口并提交**（M5 Q4_K 接线、paged Q4_K、f16 subnormal、WP2 加载侧 requant 与编码器修复等累计改动，见 git log `6376c2a`）；M6 之后另有未提交增量　|　**2026-11-13 收口 2b-2 tools 接线**：退役 `tools_requested` 门控（枚举/metrics token 一并移除），`chat_completion_batched()` 补齐工具目录注入 + `AgentPipeline::finalize` 产出 `tool_calls` + 共享 `chat_finish_reason` 归一化 finish_reason + session 落盘 `last_reply_tool_calls`；新增 host-only `chat-tools-tail`（finish_reason 真值表 + 判别力自检）与 HTTP `test_tools_served_by_batch_path`（batched 上升、退役 token 消失、ON/OFF 文本与 tool_calls 逐字一致），全量 ctest 78/78、白名单 26 项；`has_vision` / `tiered_kv_active` 仍为设计上不放开　|　**2026-11-13 Q2_K FFN 融合 A/B**：加 `FORGE_NO_Q2K_FFN_FUSED=1` 否决开关，llama-8B-Instruct-Q2_K --cuda-graph 交替两轮确认 decode +21%（39–41 vs 47–49 ms/tok），输出连贯且 fused 确定，但因融合点积≠拆分 GEMV 与命令式 FFN 不一致 → 保持 opt-in 不翻默认（§0 原则 1）　|　语言：简体中文（暂无英文版）
>
> 本文所有路径相对仓库根目录；行号为 2026-11-10 代码状态（已全部提交落地）的快照，**改动时以函数名/符号名为准**。
> §4 的 M0、§5 的 WP1 阶段 0/1/2/3 已按本文实施并验证；§9.5 记录图路径回归的根因与修复，§9.6 记录 KV 默认值与 FP16 KV 图路径收尾，§9.7 记录 qwen3vl 图路径 -20% 开销的根因与修复（均为 2026-11-07）；**§9.8 记录 M5 验证层与 oracle 三个根因、§9.9 记录 GPU CI 两层落地、§9.10 记录 MMA prefill 扩面、§9.11 记录 WP1 2b-1 回退可观测（2026-11-08）**；**剩余待办清单见 §10.1**。

## 0. 如何使用本文

本文源于一次 Forge 与 SGLang 的代码级对比。两者定位不同——Forge 是零 PyTorch 依赖的本地 C++/CUDA 单卡引擎，SGLang 是面向大规模服务的框架——因此本文**不追求功能数量对齐**，只保留对 Forge 有实际收益的差距，并把它们拆成可独立验收的工作包（WP）。

实施必须遵守四条原则：

1. **默认行为逐位不变**：任何新路径都加 env 开关，未设置时走原路径，A/B 能证明数值等价后才切换默认值。
2. **先建防回归网，再改推理代码**：WP0（测试与 CI 固化）是所有 WP 的前置。
3. **每个阶段有独立 exit criteria**：不达标不进入下一阶段，避免"接线 + 优化 + 换内核"混在一次改动里。
4. **性能结论必须交替多轮**：本机运行间漂移可超过 5%，单次 A/B 不可信（见 §8.4）。

术语：WP = Work Package；dst 注入 = `ComputeGraph` 直接写 planner 预分配缓冲；eager island = 图中保持命令式执行的层段。

---

## 1. 摘要与优先级

| WP | 名称 | 性质 | 收益 | 风险 | 优先级 | 状态（2026-11-12） |
|---|---|---|---|---|---|---|
| WP0 | 测试与 CI 固化 | 工程保障 | 把手工验证变成防回归网 | 极低 | **P0，前置** | **基本完成**：本机 `FORGE_BUILD_CROSS_TESTS=OFF` 配置下 **78 个 ctest、78/78 全绿**（2026-11-12）；host-only 白名单 **26 项**（新增 `q2k-q3k-requant`、`q5k-q6k-quant-abs`；`q4k-quant-abs` 为 CUDA-only 归 GPU nightly 全量覆盖）+ 2 个 A/B 脚本 + HTTP 用例；**GPU CI 两层已落地（§9.9）**：PR 层 golden 自检已生效、nightly 层代码就位待 self-hosted GPU runner；全量 GPU ctest 尚待基础设施 |
| WP1 | `RequestScheduler` ↔ `forge-server` 接线 | 已有代码接线 | 吞吐随并发增长 | 中 | **P0** | **阶段 0–3 + 2b-1 完成**（2b-1 回退原因可观测，§9.11）；2b-2 已收口 session_id/delta/reset_session/--perf-detail，且 **tools 功能接线完成（2026-11-12，见 §10.1 [~]）**；**②-a 多模态（`has_vision`）已于 2026-11-13 接线放开**（§9.x / 见 §10.1 [x]）：`SubmitOptions::input_embeddings` + 调度器 per-chunk 切片 + 引擎 `from_embedding` 消费，原 `vision_active` 门控退役；**②-b 分层 KV（`tiered_kv_active`）已收口为设计互斥（2026-11-13）：`--kvmem` 单会话工作集与连续批处理根本冲突，不迁并发路径（见 §10.1 [x]）**；2b-3 已收口；调度策略（LPM + 单步 prefill 预算）已实现、opt-in 默认关闭（2026-11-09，见 §10.1 [x]）；**Spark25 批式 decode 已打通（A/B +25~40%）+ 连续批处理偶发挂死已修 + SWA 页池耗尽已修 + prefill 预算标定完成（保持 opt-in），见 §10.1 [x]** |
| WP2 | 量化格式扩展 | 新能力 | 扩大可加载模型面 | 中高 | P2 | **已完成（M6 于 2026-11-12 关闭）**：`kernel_manifest.yaml` 收编 + 加载侧 `requant_tensor` 覆盖 Q2_K/Q3_K/Q4_K/Q5_K/Q6_K 目标，并修掉三个 K-type CPU 编码器的布局错误（§10.1 WP2）；§9.2 用例 5 已补齐；剩余 FP8/FP4（高投入，Sm90 限定，本机 sm_89 无法验收，见 §10.1） |
| WP3 | Attention 后端抽象与优化 | 新抽象 + 优化 | 可维护性 + prefill 提速 | 中 | P1 | **M5 主体 + 优化项 3 已完成**（caps 表统一、命令/图侧接线、多后端验证层、MMA prefill 扩到 hd 96/128，env opt-in）；**优化项 5 的 contiguous Q4_K 已于 2026-11-11 打通**（§9.13：标准编码修复 + `q4k-quant-abs` 独立 golden 网 + 真实 Spark2_5 A/B `FUSED_Q4_K_DECODE` 逐字一致）；**paged Q4_K 直索引也于 2026-11-12 打通**（§9.15：专用 paged decode 内核 + 物化 fallback 双路，head_dim==256 对齐约束）；剩余为新后端扩面（优化项 4 已于 2026-11-13 关闭为 blocked，§7） |
| WP4 | CUDA Graph 门控稳健化 | 健壮性 | 捕获覆盖率、可诊断性 | 中高 | P1 | **低成本项完成**（M4）；**方案 B（按层降级 eager island）已实施**（2026-11-10）：`ComputeGraph::execute_range()` + `compute_capture_segments` 分区，闭包走 eager、可捕获 island 单独 capture/replay，并补拓扑规划惰性缓存消除多段重算开销；默认 OFF 字节级不变，spark25 q4_0 无回归 |

一句话结论（原基线）：**最痛的短板不是缺内核，而是已经写好的连续批处理调度器没有接进服务端**；其次是这些手工验证没有固化进 CI。

> **2026-11-08 更新**：上述两项最痛短板均已解决 —— 调度器已由 M2 接入 `forge-server`（`FORGE_SERVER_BATCH=1` + `--paged-kv`，默认关闭），验证已由 M0 固化进 CI；WP3 的 M5 主体（后端抽象 + 能力表）也已接线并补上多后端验证层（`attention-backends` CPU FP32 扫测 + `attention-oracle` FlashInfer 外部 oracle，549/549 通过）。GPU CI 防回归网亦已按 §9.9 落地两层：PR 层版本化 golden + 纯 numpy 自检（无需 GPU、已生效），nightly 层全量 GPU ctest + 显式 oracle replay（代码就位，待 self-hosted GPU runner 与 `FORGE_GPU_NIGHTLY_ENABLED=1` 启用）—— §9.8 实测证实「hd96 坏 golden」「量化 host 指针非法访问」两个 bug 完全不在原有 CI 覆盖内、会静默回归，这正是该防回归网要堵的。**当时最痛的短板曾变为**：WP1 阶段 2b-2（session/radix/tools/多模态逐项放开）与 2b-3（双份 `PrefixCache` / PerfProfiler 分片）、WP2 整体未启动、WP3 优化项 4/5 与新后端扩面，以及 GPU CI 的**一次性运维启用**（由「代码缺失」降级为「基础设施待定」）。**2026-11-09 更新**：2b-2 首个切片（session+delta）与 2b-3 全套（B.1 不重叠 seq 区间 + B.2 单树强统一）已收口，双份 `PrefixCache` / PerfProfiler 分片不再是短板；**当前剩余短板**为 2b-2 的 tools / 多模态（两者已于 2026-11-12 / 2026-11-13 接线放开）；KVMem tiered 已收口为**设计互斥**（②-b，不与连续批处理同开），不再列为待放开项、WP2 整体、WP3 优化项 4/5 与新后端扩面，以及 GPU CI 运维启用。**2026-11-09 再更新**：2b-2 的 `reset_session` / `--perf-detail` 门控已退役（回退门控 7 → 5 条）；调度策略（LPM + 单步 prefill 预算）已实现但 opt-in 默认关闭，切默认需按原则 4 补真实负载交替多轮 A/B。WP3 优化项 3（MMA prefill 扩面，§9.10）与 WP1 阶段 2b-1（回退原因可观测，§9.11）已于本日完成 —— 后者让「批处理到底覆盖了多少请求」第一次成为可查询事实，也是 2b-2 逐项放开时判断覆盖率是否真上升的依据。完整清单见 §10.1。

---

## 2. 现状校正（实施前必读）

以下四点与较早期实现/旧笔记的描述不同，按旧描述实施会直接走错文件。

### 2.1 CUDA Graph 门控已重构

当前树中 `supports_device_path()`、`device_write_supported()`、`set_capture_safe` 等旧门控接口与 `device_scalars_active_` 成员**均已不存在**（仅 `transformer_engine.cpp:1634` 有一行注释沿用旧名，不是接口）。实际门控是：

- `src/inference/graph/graph_cuda_runner.cpp:175-197` `CudaGraphRunner::is_compatible()`：遍历全图节点，任一节点非 CUDA / 带 `compute_fn`（闭包）/ op 不在白名单（`:17-146`）即整体拒绝。
- `src/inference/graph/graph_runtime.cpp:383-385`：`try_cuda_graph = is_decode && !FORGE_NO_CAPTURE && !force_legacy_stream && runner && runner->enabled()`。
- `src/inference/graph/graph_decode_kit.cpp:128`：`can_dst = (dev == CUDA && seq_len == 1 && (full_view || ring))`，不满足就退回 `kv_cache.update` 闭包，进而被 `is_compatible` 拒绝。
- 仍是 **all-or-nothing**，但失败原因是"某个节点有闭包"，不再是 builder 的虚函数开关。

### 2.2 批量 decode 的 CUDA Graph 基础设施已经存在

`src/inference/engines/transformer_engine.cpp:748-752` `forward_batch_decode()` → `try_batch_graph()` → `src/inference/graph/batch_graph_runner.cpp`。`BatchGraphRunner` 已实现按 bs 分档捕获（`:43-50` `tier_for`，bs≤16 精确、更大按 ~1.25× 阶梯）、exec 缓存、`kMaxCachedTiers` 上限（`:52-90`；**M3b 已由软上限硬化为 LRU 硬上限**，满档淘汰最久未用档而非无界增长，并新增最大档预捕获消除首次命中尖峰）。env：`FORGE_BATCH_GRAPH=1` 开启、`=flat` 为无图对照基线（**M3 起只认 `1/on/true`，变量存在即开启的旧语义已废弃**）。WP1 完成（M2）后已可用于加速。

### 2.3 两条图路径互斥

单请求 ComputeGraph 路径明确排除 paged KV：**`transformer_engine.cpp:1637-1638`（2026-11-07 已加回 `!req.is_prefill`）**：`use_graph = use_graph_ && !req.is_prefill && !captures_layer_hiddens() && !paged_kv && (all_layers_cuda || !graph_requires_full_offload())` —— prefill 强制走命令式（chunked prefill 每块 seq_len 不同会反复重建图，且无捕获收益），仅 decode 走图；而 `BatchGraphRunner` 反向要求 paged（`transformer_engine.cpp:706-725` `batched_decode_gate`）。接线时必须选定一条，**不要试图让同一个请求同时享受两条图路径**。

### 2.4 env 开关名称校正

| 旧笔记名称 | 当前树实际名称 | 位置 |
|---|---|---|
| `FORGE_LOGITS_DEBUG` | `FORGE_LOGITS_DUMP` | `src/inference/generator.cpp:316`、`transformer_engine.cpp:1111/1901` |
| `FORGE_RUNTIME_PROFILE` | `FORGE_SYNC_PROF` / `FORGE_DUMP_GRAPH` / `FORGE_STEP_GPU_TIME` | `include/forge/perf_profiler.h:599`、`graph_runtime.cpp:201/395` |
| ~~`FORGE_ATTN_*` 不存在~~ | **已过时**：`FORGE_ATTN_BACKEND` 已随 M5 落地（取值为 `fused_q8_0` 等后端名，非原计划的 `auto/scalar/mma`），另 `FORGE_NO_ATTN_DST` 仍有效 | `src/inference/layers/attention_backend.cpp:133`、`src/core/compute_graph.cpp:446` |
| `FORGE_KIT_LAYER`（M4 早期 opt-in，已删） | **`FORGE_NO_KIT_LAYER=1`**（全局回退，kit 默认 ON） | `llama_graph_builder.cpp:43`、`lfm_graph_builder.cpp:71`、`qwen35_graph_builder.cpp:72`、`spark25_graph_builder.cpp:25` |

完整开关清单见附录 B。

### 2.5 已有测试基座（别重复造）

`tests/test_prefix_cache.py:166-192` 已有双请求并发交错 + `prefix_cache_hits>=2`；`tests/test_advanced_features.py:230-286` 有 submit/step/abort/reset；`tests/test_chunked_prefill.py` 有分块 prefill；`tests/test_attention_backend_parity.cpp:133` 有后端一致性门限（maxabs≤1e-4）。

> **2026-11-07 校正**：原文所称「缺服务层 HTTP 并发测试与 CI 里的 ctest」已由 M0/M1/M2/M3 补齐 —— `tests/test_server_http.py`（M2，3/3）、`tests/test_scheduler_m1.py`（M1，8 例）、`tests/test_scheduler_context.cpp`、`tests/test_batch_graph_tiers.cpp`、`tests/test_ab_greedy_text_diff.py`、`tests/test_graph_gate_no_capture_bitwise.py`，以及 `build.yml` 的 host-only ctest 白名单（现 18 项）。
>
> **2026-11-08 再校正**：当时仍缺的两项已变化 —— §9.2 用例 6 已随 M5 完成（用例 5 仍随 M6）；GPU CI 已按 §9.9 落地两层（PR 层 golden 自检生效、nightly workflow 代码就位），**仅剩 self-hosted GPU runner 注册与 `FORGE_GPU_NIGHTLY_ENABLED=1` 启用这一运维动作**。原 `nightly-gpu-batch-graph` 死占位已删除、迁入 `.github/workflows/gpu-nightly.yml`。

---

## 3. 差距总览（对标 SGLang）

| 维度 | Forge | SGLang | 本文处理 |
|---|---|---|---|
| 连续批处理 | 库层 `RequestScheduler` 完整，服务端未接 | `Scheduler.event_loop_normal/overlap` 即服务主循环 | WP1 |
| KV / 前缀缓存 | paged KV + radix 已有，服务端与调度器各维护一份 | `RadixCache` + HiCache 统一 | WP1 阶段 0 |
| 优先级/抢占、PD 分离 | 无 | `schedule_policy.py`、`disaggregation/` | 本文不列入（工作量与定位不匹配） |
| 量化 | GGUF Q*/IQ* + 单一 per-tensor W8A8 FP8 | 30+ 方法（AWQ/GPTQ/Marlin/NVFP4…） | WP2，先走加载侧转换 |
| Attention | 单一自研分发点，MMA kernel 已有但未接通 | FlashInfer/Triton/FA3/MLA 可插拔 | WP3 |
| CUDA Graph | decode-only、全图 all-or-nothing、逐 builder 适配 | decode/prefill 分离 runner + piecewise + torch.compile | WP4 |
| 多卡/多硬件 | 仅 `-ngl N:M` 层切分、CPU+CUDA | TP/PP/EP/DP + 7 种平台 | 本文不列入 |
| 测试/CI | 本机 `FORGE_BUILD_CROSS_TESTS=OFF` 下 78 个 ctest（M0 前 62；M5 新增 `attn-backend-selector` / `attention-backends` / `attention-oracle`，M8 新增 `mma-prefill-ref`，2b-1 新增 `batch-fallback`，2b-3 新增 `prefix-cache-seq-collision`，2026-11-10 新增 `batch-request-lifecycle`；WP2 新增 `q2k-q3k-requant` / `q5k-q6k-quant-abs` / `q4k-quant-abs` / `q4k-decode-poc` / `f16-subnormal`）；CI 已跑 26 项 host-only 白名单 + PR 层 golden 自检；GPU nightly workflow 已就位、待 self-hosted runner 启用（§9.9） | 113 workflows + 2613 测试文件 | WP0（部分） |
| 文档/可观测性 | 14 篇文档、仅 dashboard `/api/metrics` | 348 篇 mdx + Prometheus `/metrics` + tracing | 仅 WP0 覆盖测试面 |

---

## 4. WP0：测试与 CI 固化（所有 WP 的前置）

### 目标

把当前靠手工完成的「`--temp 0` 文本逐字一致」「`ctest 70/70`」「ON/OFF 交替测速」变成自动化回归。

### 现状

> 以下四条是 **WP0 实施前（2026-11-06 基线）的现状**，均已被 M0 修正，保留作为对照。当前状态见下方「实施状态（M0）」与 §10.1。

- `CMakeLists.txt:732` `option(FORGE_BUILD_TESTS ... OFF)`，`:733-736` 才 `enable_testing()` + `add_subdirectory(tests)`。
- `tests/CMakeLists.txt` 当时有 62 个 `add_test`，覆盖 graph/quant/attention/e2e/server-session/metrics（现为 73）。
- `.github/workflows/build.yml:130-160` 的 `build-linux` job 当时只跑 `pytest`（带 `--ignore`）与 `./build/forge-cli --help`，**从不跑 ctest**（现已加 `Run host-only CTest suite`）。
- 当时全仓 Python 测试中 `/health`、`/v1/chat/completions`、SSE、abort **零命中** → 无 HTTP 集成测试（现已由 M2 的 `test_server_http.py` 覆盖）。

### 实施步骤

1. `build.yml` 的 `build-linux` Configure 步骤增加 `-DFORGE_BUILD_TESTS=ON`。
2. Build 步骤之后增加 `ctest` 步骤。**GitHub-hosted runner 只装 CUDA toolkit 无驱动**，`CUDAToolkit_FOUND` 仍为真 → CUDA 用例全部注册，且其中若干（如 `tests/test_q8_roundtrip.cu:45`、`mixed-attn`、`paged-kv-numerics`）不会优雅跳过而是直接失败。实际采用**正向白名单 `-R`** 而非排除正则 `-E`：新加的 GPU 用例默认不进 PR 必跑，不会突然打红 CI。已验证的 16 个 host-only 目标为
   `args | scheduler-context | batch-graph-tiers | batch-fallback | batch-request-lifecycle | prefix-cache-seq-collision | server-session | metrics | f16-gemv | kvmem-working-set | kv-sizing | kv-offload | kv-defrag | qwen35-recurrent | gdn-reference | conv1d-reference | dequant-reference | generic-kernels | dtype-contract | tool-dialects | tool-registry | f16-subnormal`（M0 时 16 项，M1 加 `scheduler-context`、M3 加 `batch-graph-tiers`，2b-1 加 `batch-fallback`、2b-3 加 `prefix-cache-seq-collision`、2026-11-10 加 `batch-request-lifecycle` 后为 21 项，**2026-11-11 加 `f16-subnormal` 后为 22 项**）。
   - `ctest --test-dir build -N` 列出注册目标（诊断用）；
   - `ctest --test-dir build -R '<上述白名单>' --output-on-failure --no-tests=error` 为 PR 必跑；
   - GPU / 交叉架构用例另开 self-hosted GPU runner 或 nightly job，workflow 注释中已明确标注跳过原因。
3. 新增 `tests/test_ab_greedy_text_diff.py`：`--temp 0`、固定 prompt、`-n 64`，分别从两个二进制/两组 env 采集输出，**stdout 与 stderr 分开捕获**（`subprocess` 分路，绝不 `2>&1`）后逐 token diff；剥离 ANSI 与含运行期数字的统计行；交替 ≥3 轮取 min/median；给出 `DIFF at token N`。既是 pytest 用例也是独立 CLI，未配置 `FORGE_AB_MODEL` 时自动 skip。
4. 新增 `tests/test_graph_gate_no_capture_bitwise.py`（pytest 封装，非 shell）：两臂都带 `--cuda-graph`，B 臂额外 `FORGE_NO_CAPTURE=1`，断言逐 token 全等；可选 `FORGE_AB_REQUIRE_CAPTURE=1` 强制校验捕获日志。复用第 3 项的比对框架。

### Exit criteria

PR 上 host-only ctest 稳定通过；A/B 脚本能给出 `IDENTICAL` / `DIFF at token N` 的明确结论；GPU 用例有独立 job 或明确标注跳过原因。

### 实施状态（M0，2026-11-06）

- `.github/workflows/build.yml` 的 `build-linux` 已开启 `-DFORGE_BUILD_TESTS=ON` 并加入 `Run host-only CTest suite` 步骤；其余 job 不变。
- 两个脚本均为「pytest 用例 + 独立 CLI」双形态；环境变量经 dict 直接传给 `subprocess`，不经 shell 字符串，规避 §9.3 的插值陷阱。
- 验证结果：`py_compile` / `ruff` / YAML 解析通过；`pytest` 收集 2 项均 skip；host-only ctest **16/16 通过（7.78s）**；假 CLI 端到端验证 `IDENTICAL (3/3)` 与 `DIFF at token 5`，退出码 0/1 正确，stderr 噪声与变化的计时数字均未污染比对。
- 当时尚未做：self-hosted GPU runner / **启用的** nightly job（M3b 只有 `if: false` 占位，GPU ctest 全量回归无 CI 覆盖）。**已于 2026-11-08 由 §9.9 收口**：PR 层 golden 自检已生效，独立 `gpu-nightly.yml` 含真实 `schedule:` 与全量 GPU ctest，代码侧全部就位；仅剩运维层面的 runner 注册与变量启用。

---

## 5. WP1：`RequestScheduler` ↔ `forge-server` 接线（P0）

### 目标

让并发请求真正进入连续批处理，而不是排队；同时保留服务端现有的会话、前缀缓存、SSE、指标语义。

### 现状证据

- 库层：`src/inference/request_scheduler.cpp:192-219`（构造函数）、`:272-303`（submit）、`:306-601`（step）、`:604-634`（schedule）、`:680-744`（try_swap_out）、`:788-801`（abort）；接口在 `include/forge/request_scheduler.h:33-113`。
- 唯一生产消费者是 pybind11 封装：`src/bindings/common.h:679-799` `PyRequestScheduler`（薄封装）→ `src/bindings/scheduler.cpp:41-95`。C++ 侧全库检索不到其他消费者。
- 服务端：`src/server/server.h:9-11,315` 用一把 `inference_mutex_` 串行；`src/server/server_state.cpp:418-419` 加锁，`:1193-1197` 每请求 `Generator gen(*ctx_, sampler_cfg); gen.generate(...)` 独占整轮 prefill+decode。`max_inflight=4` 只是排队上限。
- 服务端有自己一份 `PrefixCache`（`server.h:326-330`，注释明确 "Mirrors the RequestScheduler's…"），所以**跨请求前缀复用已有，但没有并发批处理**，且 radix 逻辑重复两套。

### 实施阶段

| 阶段 | 改动 | 交付物 | Exit criteria |
|---|---|---|---|
| **0 共享 context** | `RequestScheduler` 构造函数自建 `ctx_` + engine + KV pool + `PrefixCache`（`request_scheduler.cpp:192-219`）。新增 `RequestScheduler(InferenceContext&, Model&)` 或 `attach_context()`，复用 `ServerState::ctx_` 与 `prefix_cache_` | 新构造路径 + 单请求适配测试 | 单请求经 scheduler 的输出与 `Generator::generate()` **逐 token 相同** |
| **1 per-request 契约** | `request_scheduler.h:33-60,66-68` 的 `GenerateRequest`/`submit` 只有 `eos_token_id`/`max_new_tokens`/`SamplerConfig`/callback。补 `stop_token_ids`、`abort_flag`、`logit_softcapping`、mm_embeddings；`request_scheduler.cpp:515` 共享 `sampler_` 在 `set_config` 后必须 `clear_history()`（否则 repeat_penalty 跨请求污染，对照 `generator.cpp:110-120`）；`:548-554` 补 stop/abort 判定与 finish_reason | 请求结构扩展 + 调度循环修正 | §8.3 新增用例 1/2/3 通过 |
| **2 服务层驱动模型** | 去掉 `server_state.cpp:418-419` 的整段串行锁；`:1193-1197` 改为 `submit()` + 后台调度线程 `while (has_pending()) step()`；token 由 `callback`（`request_scheduler.cpp:544-546`）推给现有 SSE 链路（`server_routes.cpp:600-613`）。**保留**：`:446-478` 容量截断、`:515-567` session/history、`:950-958` abort_flag、`:970-1049` UTF-8/stop/think、`:992-993` metrics scope、`:1104-1108/1230-1243` radix 注册与释放 | 后台调度线程 + 结果回填 `GenerationResult` | 4 并发请求各自 `[DONE]`，文本与单请求基线逐字一致 |
| **3 批量加速** | 阶段 2 稳定后启用 `FORGE_BATCH_GRAPH=1`，用 `=flat` 做基线 | 性能报告 | TPOT/P99 下降且数值不变 |

**最小闭环开关集**：paged KV、纯 dense transformer、`prefix_cache_supported()==true`、`max_num_seqs=1`、禁用 KVMem tiered / speculative / multimodal / agent / tools；先只验证 token 一致，再逐项放开。

### 实施状态（M1，2026-11-06）

**改动范围**：只动 `RequestScheduler` 与其 Python 绑定，**未触碰 `forge-server`**（阶段 2 才接线）。

- `include/forge/request_scheduler.h` / `src/inference/request_scheduler.cpp`：新增 `RequestScheduler(Model&, InferenceContext&, int)` 注入构造；`ctx_` 改为引用、自建 context 由 `owned_ctx_` 持有；抽出 `ensure_engine()` / `init_from_context()` 共用初始化；新增 `SubmitOptions` 与 `submit(prompt, options)` 重载（含 `stop_token_ids`、`abort_flag`、callback）；`GenerateRequest` 增 stop/abort 字段；per-request `Sampler` 表隔离 `token_history_` 与 RNG；`step()` 在边界处理 abort、按 eos → stop → length 判定 finish_reason；`abort()` / `reset()` / `get_finished()` 同步回收采样器。
- `src/bindings/common.h` / `src/bindings/scheduler.cpp`：暴露注入构造（强引用 `ctx_ref_` 防 GC）与 `submit(..., stop_token_ids=...)`，`GenerateRequest.stop_token_ids` 只读。
- 新增 `tests/test_scheduler_context.cpp`（ctest `scheduler-context`）与 `tests/test_scheduler_m1.py`（8 例）；CI ctest 白名单加入 `scheduler-context`。

**关键发现（真实既有 bug，已修）**：scheduler 自建 engine 时没有把 `ContextParams.kv_cache_dtype` 推给 `TransformerEngine`（`PyModel::create_context()` 会做），因此自建 ctx 静默使用 engine 默认 KV 精度，与 `Generator` 的 logits 相差约 3%，小模型上贪心 argmax 直接翻转（首步 top-2 仅差 0.3）。在 `ensure_engine()` 补 `set_kv_cache_dtype(ctx.kv_cache_dtype())` 后，单请求与 `Generator::generate()` **逐 token 相同**。期间曾试过让单请求改走 `forward_request()`，验证为多余后已完整回退。

**另一约束**：contiguous KV 只有单一序列槽位，多请求并发会串扰；并发用例必须 `FORGE_KV_STORAGE_MODE=paged`（与最小闭环开关集一致）。

**验证**：M1 pytest 8/8；现有 `test_prefix_cache.py` / `test_advanced_features.py` / `test_chunked_prefill.py` / `test_kv_offload.py` 43/43；完整 ctest **72/72**；CI host-only 白名单 17/17；M0 两个脚本 2 skipped；ruff / py_compile / YAML 通过。全量 pytest 454 passed / 2 skipped / 5 failed，5 个失败均为既有 `graph vs imperative` 用例（`test_cross_validation.py` 等，不引用 scheduler，工作树有未提交的 graph 改动），与 M1 无关。

**未做（留到阶段 2）**：`ServerState` 接线、复用服务端的 `PrefixCache` 实例（目前仍是两套 radix）、mm_embeddings、per-request `abort_flag` 与 SSE 断连联动、结果字段 `prefill_ms/decode_ms/text`。（以上已在 M2 的并发路径中部分落地，见下。）

### 实施状态（M2，2026-11-06）

**方案**：`FORGE_SERVER_BATCH=1` + `--paged-kv` 开启共享连续批处理；**默认关闭**，原 `chat_completion` 主体保持字节级不变。httplib `DataSink` 的 provider lambda 捕获 worker 栈对象，只能由该 HTTP worker 写；`sessions_` / 服务端 radix / `PerfProfiler` / 栈上 `abort_flag` 直接去锁也会立刻出错（见风险登记）。

- `src/server/server.h`：新增 `BatchRequest`（per-request 队列 + 堆上 abort_flag）、共享 `RequestScheduler` / 后台线程 / 条件变量 / 请求表，以及 `batch_enabled()`。
- `src/server/server_state.cpp`：新增 `start/stop_batch_driver()`、`batch_driver_loop()`、`batch_request_supported()`、`chat_completion_batched()`；`load()` 按开关启动、析构 join；`chat_completion()` 开头早退到新路径，其余逻辑不动。
- 后台**单一**调度线程持 `inference_mutex_` 调 `step()`（与 legacy 路径/预处理互斥，且每轮只一次 forward）；callback 只把 token 推入对应 `BatchRequest` 队列；HTTP worker 从自己的队列取出后调 `on_token` 写 SSE，**绝无跨线程 `sink.write`**。
- 客户端断开 → `on_token` 返回 false → 置 `BatchRequest::abort_flag` → M1 的 step 边界检查终止生成。
- `src/server/server_main.cpp`：`--help` 增补开关说明。
- 命名冲突修复：`forge::RequestStatus` 在 `metrics.h` 与 `request_scheduler.h` 同名异义（`server.h` 首次同时包含两者），调度器枚举改名为 `SchedulerRequestStatus`，**Python 绑定名 `RequestStatus` 保持不变**，现有测试无感。

**最小闭环限制**（不满足则自动回退原串行路径）：paged KV、无 KVMem tiered、无 `--mmproj`、无 tools、无 session/delta/reset、无 `--perf-detail` / dashboard 算子面板。并发路径暂不复用服务端 radix（由 scheduler 自带 `PrefixCache` 管理），不做 session / 多模态 / tool 语义，`prefill_ms` 为 0、`decode_ms` 用墙钟。

**验证**（真实模型 `qwen2-0_5b-instruct-fp16.gguf`，CPU，`-c 256 --paged-kv`）：
- 新增 `tests/test_server_http.py` **3/3 通过**：4 并发 SSE 全部 `[DONE]` 且与单请求基线逐字一致；batch ON/OFF 文本一致；提前断开后服务仍能正常响应。
- M0/M1 回归 51 passed / 2 skipped；完整 ctest **72/72**；ruff / py_compile / YAML 通过。CI 上该测试因未配置 `FORGE_SERVER_MODEL` 自动 skip。

**当时未做（阶段 2b）**：把 session/radix/tools/多模态/KVMem 迁进并发路径、统一两套 `PrefixCache`、按请求分片的 `PerfProfiler`、结果里的 `prefill_ms` 与 `spec_stats`。**2026-11-08 更新**：2b-1（回退原因可观测）已先落地，见 §9.11；当时功能迁移仍未做，拆为 2b-2 / 2b-3（§10.1）。**2026-11-09 更新**：2b-2 首个切片（session+delta）与 2b-3 全套（单树统一 + 统一 seq 分配器）均已完成，见 §10.1。

### 实施状态（M3，2026-11-06）

**目标**：`FORGE_BATCH_GRAPH` 批量 decode CUDA Graph 的档位稳定化与可观测性，**默认仍关闭**。

- `include/forge/inference/graph/batch_graph_runner.h`：抽出三个与 CUDA 无关的 helper（`batch_graph_env_enabled` / `batch_graph_tier_for` / `batch_graph_rows_reserve`），可在无 GPU 的 CI 上单测；`BatchGraphRunner` 构造新增 `rows_reserve`，暴露 `capture_count` / `replay_count` / `over_cap_count` / `cached_tiers`。
- **抖动根因与修复**：稳定缓冲地址烤进捕获图，旧实现在 bs 超过 `rows_buf_` 时 `destroy_graphs() + free_buffers() + release_capture()` 销毁全部档位再逐个重捕获。现在 `RequestScheduler::init_from_context()` 把 `max_num_seqs_` 注入 `TransformerEngine`，`try_batch_graph()` 一次性按 `tier_for(max_num_seqs)` 预留缓冲；超出声明并发上限时**回退 flat** 而非重建。未预留的场景保留历史行为，默认逐位不变。
- **env 语义硬化**：`FORGE_BATCH_GRAPH` 原先「变量存在即开启」（`=0` 也开），现在只认 `1/on/true`，`flat` 为无图 A/B 基线；`try_batch_graph()` 在构造 hooks/runner 之前短路。新增 `FORGE_BATCH_GRAPH_ROWS_CAP=N` 显式覆盖预留上界。
- **观测**：捕获成功 / 预留 / 析构汇总输出 `LOG_INFO`（`FORGE_LOG_LEVEL=info`），便于 A/B 时确认 `over_cap=0` 且无重捕获。
- **档位计算修正**：`bs>16` 会按 ~1.25x 阶梯放大（32→38），预留值必须是 `tier_for(并发上限)` 而非并发数本身；host 单测固化了这一约束。

**架构门控的既有边界**：`GenericEngine::batch_decode_supported()`（`generic_engine.cpp:165-190`）只放行 `RopeType::NeoX/Proportional`。**qwen2 解析为 `RopeType::Standard`**（`arch_config_parser.cpp:204-209` 不设 rope_type，用默认值），因此批量 decode 图对它正确降级为逐序列路径。这不是 bug —— 放宽门控会改变批式 RoPE 内核的配对数学。GPU 验收需 llama / phi3 / gemma 系模型（`parse_llama_config` 显式设 NeoX）。

**验证**：
- 新增 `tests/test_batch_graph_tiers.cpp`（host-only ctest `batch-graph-tiers`，已加入 CI 白名单）：env 三态、档位阶梯单调性与补行比例、`tier_for(并发上限)` 覆盖关系、预留优先级。
- 新增 `tests/test_batch_graph_gpu.py`（需 `FORGE_M3_MODEL` + GPU，CI skip）：`FORGE_BATCH_GRAPH=flat` vs `=1` 的 4 并发 SSE 文本逐字一致；图臂出现 `captured batch-decode graph` 与 `reserved rows_buf=`、`over_cap=0`、无重捕获。实测 RTX 4050 + `Meta-Llama-3.1-8B-Instruct-Q2_K`（`rope=4` NeoX）：`captured=1 replayed=1 over_cap=0`。
- 完整 ctest **73/73**、CI host 白名单 **18/18**、全量 pytest **459 passed / 7 skipped / 0 failed**、M2 HTTP 3/3；临时诊断探针全库 0 残留。

**M3b（性能收尾，已完成，2026-11-06）**—— 把门控抖动从「档位级」收口到「调度器级」，并硬化资源上限：

- **预留最大档预捕获（消除大 tier 首次命中尖峰）**：`do_capture()` 成功且 `rows_reserve_ > 0 && tier < rows_reserve_` 时，复用已分配的**稳定缓冲**顺带捕获 `rows_reserve` 档（`batch_graph_runner.cpp`）。`run()` 里任意 `tier ≤ rows_reserve` 且精确档未命中时直接 `replay` 该最大档——`stage()` 对补行复制 row0、`run()` 只拷出前 `bs` 行，数值与精确档逐位等价（这是既有补行机制的泛化，已实测同文本）。于是除了首个真实 batch 触发 1–2 次捕获外，后续所有 batch 都是 replay，**不再随 bs 变化逐档捕获**。
- **`kMaxCachedTiers` 硬化为硬上限（LRU）**：满 24 档且无 ≥bs 缓存档时，不再「忽略上限照常捕获」（旧软上限会让 exec 数量无界增长），而是 LRU 淘汰最久未用档再捕获；缓冲区**不缩容**（其他图的地址烤死在私有池块里），故 `rows_buf_` 单调不降、图地址安全。新增 `touch_tier_()` / `evict_lru_()` 与 `lru_order_` / `lru_pos_` 记账。档位选择抽成纯函数 `batch_graph_plan_tier()`（host-only 单测 `batch-graph-tiers` 已覆盖：精确档 / 预留最大档 / 超预留 over_cap / 满档复用最小 ≥bs 档 / 满档无 ≥bs 档回退捕获）。
- **性能报告**（RTX 4050 + `Meta-Llama-3.1-8B-Instruct-Q2_K`（`rope=4` NeoX），4 并发贪心 160 token/请求 × 多轮交替）：`FORGE_BATCH_GRAPH=flat` 中位 **39.5 tok/s** vs `=1` 中位 **47.7 tok/s（≈1.21x）**，`captures=2 / over_cap=0 / evict=0`（稳态单图、无重捕获抖动）。本机同二进制运行间漂移 ±25%，该加速在噪声带内；M3b 的**确定性收益是稳定性**（有界 exec 数 + 一次性预留 + 无 over_cap），而非吞吐飞跃。
- **nightly GPU job 占位**：当时在 `build.yml` 新增 `nightly-gpu-batch-graph`（默认 `if: false`，self-hosted GPU runner + `FORGE_M3_MODEL` secret 启用）。**2026-11-08 校正**：该占位无 `schedule:` 触发器、从不运行，已删除并迁入 `.github/workflows/gpu-nightly.yml`（M3b A/B 作为其中一个可选步骤，复用同一次 CUDA 构建），见 §9.9。

批量能力约束（`transformer_engine.cpp:706-725`）：`batch.is_decode() && size>1 && !all_logits && paged KV && 全层同 CUDA 设备 && batch_decode_supported`；`generic_engine.cpp:165-190` 另排除 SWA / MoE / sinks / qk-norm / 非 RMSNorm / embed-scale。基类 `engine_factory.cpp:109-150` 是逐序列 fallback，返回 `[n_seq, vocab]` CPU logits。

### 优化项（接线后按序）

1. **消除双份 radix / 双份 KV pool**（**部分完成，状态需更正**）：M1 的注入构造已让 scheduler 复用 `InferenceContext`/engine/KV pool，**单份 KV pool 达成**；但服务端 `PrefixCache` 与 scheduler 自带的仍是两套 radix（`server_state.cpp:320` 注释明示），M2 并发路径也未复用服务端 radix。**原标注「阶段 0 顺带完成」过于乐观**，统一两套 radix 仍属阶段 2b（见 M2「未做」）。
2. **动态 bs 与图档位（M3 已完成）**：`batch_graph_runner.cpp` 原在 `tier > rows_buf_` 时销毁全部 exec 重建。现由 scheduler 注入 `max_num_seqs`，一次性按 `tier_for(max_num_seqs)` 预留稳定缓冲；详见下方「实施状态（M3）」。
3. **调度策略**（**已实现，2026-11-09，默认 opt-in 关闭**）：`FORGE_SCHED_LPM` 用 `PrefixCache::match_len()` 零副作用纯查询给 waiting 请求按最长共享前缀打分（严格 `>` 保平局 FIFO），`FORGE_SCHED_PREFILL_BUDGET` 给单步全体 Prefilling 的 forward token 总数设软上限（Decoding 不受限、每请求至少 1 token 防饥饿）。默认 OFF 使历史 FIFO / 无限额行为逐位不变。`try_swap_out()` 仍是整序列换出（未改）。详见 §10.1。
4. **采样器隔离**（**M1 已完成**）：`request_scheduler.cpp:279-282` 的 `sampler_for()` + `request_samplers_` 为每请求持有独立 `Sampler`（`:345-347` 注释明确旧共享 `sampler_` 会跨请求泄漏 repeat_penalty 历史），`:590-595` 用 request-local sampler 采样；M1 parity 用例固化。

### 风险登记

| # | 风险 | 缓解 |
|---|---|---|
| R1 | seq_id 冲突：server 按 session 固定 seq_id，scheduler 用 `req_id` 当 seq_id 且 `get_finished()` 才 erase | 统一 session→seq 映射与 radix 归属；阶段 2 前写映射表 |
| R2 | hybrid/recurrent 架构状态在 paged KV 之外（`prefix_cache_supported()=false`） | 接线期只放行返回 true 的架构，其余保持原 `Generator` 路径 |
| R3 | `abort(rid)` 只置 Failed、不通知 SSE | 把 `server_state.cpp:957` 的 `abort_flag` 与 `server_routes.cpp:600` 的 `sink.is_writable()` 接到 `abort(rid)` |
| R4 | KVMem tiered 是单会话 policy（`server_state.cpp:1077-1095`） | 接线期强制 cap=1 |
| R5 | `PerfProfiler` 单窗口 reset 与并发 step 冲突 | 指标改按 request_id 聚合，或接线初期禁用 perf_detail |
| R6 | 动态 bs 触发图重捕获、显存膨胀 | 先 `FORGE_BATCH_GRAPH=flat`，阶段 3 才开图 |
| R7 | 结果契约缺口：scheduler 无 `prefill_ms/decode_ms/spec_stats/text` | 从 `output_tokens` 回填 `GenerationResult`，逐步补齐字段 |
| R8 | 中间 prefill chunk 不产生 logits（`sample_flags`，`request_scheduler.cpp:486-489`） | 保持现状：仅末块采样，不要为了"每步有输出"改语义 |
| R9 | scheduler 自建 engine 未透传 KV dtype，与 `Generator` 数值分叉 | **已修**：`ensure_engine()` 补 `set_kv_cache_dtype(ctx.kv_cache_dtype())`；M1 parity 用例固化 |
| R10 | contiguous KV 只有单一序列槽位，多请求并发串扰 | 并发必须 paged；阶段 2 对 contiguous 请求回退到原 `Generator` 路径 |
| R11 | `forge::RequestStatus` 在 `metrics.h` / `request_scheduler.h` 同名异义，`server.h` 同时包含即编译失败 | **已修**：调度器枚举改名 `SchedulerRequestStatus`，Python 绑定名不变 |
| R12 | 开启并发后 session / 服务端 radix / tools / KVMem / PerfProfiler 仍非线程安全 | **已缓解 + 可诊断**：`batch_request_supported()` 把这些请求回退到原串行路径；2b-1 起每次回退都有稳定原因 token（INFO 日志 + `/api/metrics` 计数，§9.11）；KVMem 已收口为**设计互斥**（②-b，不与连续批处理同开，单会话工作集根本冲突），session/radix/tools/PerfProfiler 已迁移或退役 |
| R13 | legacy `FLASH_ATTN_GQA` 忽略 `params[5..6]` 的 kv_len 槽（kit 头文件已规定该布局），CPU/非 fast 路径把整块 KV store 未写入行当有效 KV | **已修**：kernel 读取并夹紧 kv_len，<=0 回退张量形状；见 §9.5 |
| R14 | `tensor_to_numpy` 零拷贝 + 图 planner 缓冲复用 → 调用方持有的 numpy 数组被后续 `forward()` 静默覆写 | **已修**：新增 `tensor_to_numpy_owned()`，`forward` / `forward_from_hidden` 返回拥有数据的快照；见 §9.5 |
| R15 | qwen2 解析为 `RopeType::Standard`，被 `batch_decode_supported()` 正确挡在批量 decode 之外；误判为「图没生效」会把排查引向错误方向 | 不是缺陷，**勿放宽门控**（会改 RoPE 数学）；GPU 图验收用 `FORGE_M3_MODEL` 指定 NeoX / Proportional 模型，见「实施状态（M3）」 |

### 测试与验收

- 已有：`tests/test_prefix_cache.py:166-192`、`test_advanced_features.py:230-286`、`test_chunked_prefill.py`、`benchmarks/bench_chunked_prefill_tpot.py:52`。
- 新增用例见 §8.3 的 1–4。
- 性能：`FORGE_BATCH_GRAPH=flat` vs `=1` 交替 ≥3 轮。

---

## 6. WP2：量化格式扩展（P2）

### 关键结论：不要直接加 AWQ/GPTQ 内核

`src/model/model_loader.cpp:5-44` 的注册表只有 gguf/ninf，**不支持 safetensors/pt**。支持 HF 格式要先写 loader + config 元数据（group-size / zero-point / act-order），成本远高于内核本身。**（2026-11-12 决策：不做，见 §11 决策点 3）** Forge 明确定位为 **GGUF 生态引擎**：需要 HF 模型时走离线转换为 GGUF（`tools/convert.py`），不在引擎内引入第二套 loader；「扩大可加载模型面」由加载侧 `requant_tensor` 在 GGUF 生态内完成（M6，2026-11-12 关闭）。

而新增一个 `DataType` 需要同步约 10+ 处编译期硬编码表：

| 位置 | 内容 |
|---|---|
| `include/forge/types.h:7-37` | 枚举（当前 0..25） |
| `include/forge/quant_traits.h:17-137` | `QuantTraits<DT>` 特化（block_elements / block_size / name） |
| `src/operators/cpu/quant_traits.cpp:43-70` | `DataTypeTraits` 表，**行序 = 枚举值，错位会串味** |
| `include/forge/dtype_contract.h:36-65` | 白名单（新 dtype 默认抛错） |
| `kernel_manifest.yaml:40-89` → `tools/generate_gemv_instances.py` → `cuda_gemv_instances.cu:62/91` | GEMV 分发表 |
| `src/operators/cuda/kernel_selector.cpp:67-111` | `lookup_mmq`（`idx>=20` 已截断）、`:311-344` TC 预算 |
| `cuda_mmq.cu:1915`、`cuda_quant.cu:1409/1444/1704` | MMQ / dequant / TC 反量化 |
| `src/model/gguf_model.cpp:61-119` | `ggml_dtype_to_dtype` 映射 |

### 实施路线（按 ROI 排序）

1. **加载侧格式转换（首发）**：3–6 文件、零 CUDA。走 `src/model/quant_policy.cpp:346-358` 的 `select_quant_type` / `requant_tensor`（加载时 dequant→requant），或离线转 GGUF（参考 `tools/convert.py`、`tools/dequant.py`）。局限：只能表达现有 block 布局能描述的格式。**先扩大可加载模型面，不碰内核**。
2. **前置重构（强烈建议在做任何新格式前）**：把 `cuda_mmq.cu` 的 `mmq_dispatch[20]` 与 `kernel_selector.cpp` 的硬编码 `idx>=20` 一并收编进 `kernel_manifest.yaml` 单一真相源（CI 已有 `kernel-manifest-check` job）。能把后续每种格式的改动面砍掉约一半。
3. **FP8 block-wise（次选）**：现有 `src/operators/cuda/cuda_fp8_quant.cu:1-17` 只有 per-tensor amax/240，`Fp8W8A8Scales`（`include/forge/fp8_gemm.h:30-39`）是 4 个设备标量；FP8 KV 是 per-(row, kv_head) 标量（`kv_cache.cpp:926-942`）。缺 128×128 tile / E8M0 scale 数组布局，`third_party` 中 sm90 blockwise CUTLASS 尚未接线。8–12 文件、Sm90 限定、风险中高。
4. **FP4 KV / NVFP4（最后）**：需贯穿 `include/forge/kv_cache.h:13-21`、`kv_cache.cpp`（含 `move_kv_row` 的 scale 搬运）、`attention_selector.cpp` 的 4 组 switch、`attention_executor.cpp:374-458`、`cuda_tiled_prefill.cu:93-174` 的 `DqFp8` 宏体系，12–18 文件且无 FP4 数值基线。

### 测试与验收

- ctest：`dtype-contract`、`dequant-reference`、`q4-0-encoding`、`q8-roundtrip`、`mmq-ref`、`fp8-gemm`、`fp8-w8a8-e2e`、`q3k-dequant-fp16`、`tiled-attn-formats`、`kv-quant-segment`。
- 主 harness：`tests/bench_prefill_gemm.cpp:362-372`（mmq/tc/auto 三 pass + fp64 golden，per-M 双臂交错 best-of-N）。
- 自检：`FORGE_MATMUL_PATH=tc|mmq|dp4a`、`FORGE_TC_CHECK`（`matmul_cuda.cpp:330-410`）、`FORGE_QTILED_CHECK`。
- 新增 `test_quant_format_gemv_parity`：新 dtype 反量化 vs FP32 golden，decode GEMV 与 prefill dequant 各过余弦门限；端到端用 `e2e-fp16` / `e2e-bf16` 与 `benchmarks/verify_kv_cache_accuracy.py`。

---

## 7. WP3：Attention 后端抽象与优化（P1）

### 现状

- 分发点只有**一处**：`src/inference/layers/attention_executor.cpp:661-720` 构造 `AttentionProblem` → `choose_attention_path()`（`attention_selector.cpp:12-226`）→ switch 到 launcher。图侧另有 `src/core/op_kernels.cpp:1181 flash_attn_gqa_kernel_dst` → `:906 flash_attn_gqa_kernel`。
- `AttentionBackend::TensorCore` 曾是 `include/forge/attention_selector.h` 里的**死占位**，已于 2026-11-13 从 `AttentionBackend` 枚举 + `attention_backend_name()` 分支删除（真正的 TensorCore 杠杆在量化 prefill 的 `QuantMatmulPolicy::TensorCore`，与此 attention 抽象无关）；但 `flash_attn_gqa_kernel_mma_fp16`（`cuda_flash_attn.cu:1515`）**已实现**，只在 `hd=64 && causal && !mask` 的 FP16 prefill 走（`:1706-1715`），decode M=1 明确是 SIMT（`:653` 注释 "no TensorCore"）。因此"补 TensorCore"主要是接通已有 MMA 通路并扩 head_dim，不是从零写 kernel。
- `fa_params` 布局（`graph_decode_kit.cpp:355-372`）：`[0]nh [1]nkv [2]hd [3]causal [4]is_cuda [5..6]kv_len [7..8]dev_dyn [9]槽号`。图里 K/V 是占位输入，真实 store 由 `CPY_K` 把指针烤进 params 写入（`graph_decode_kit.cpp:137-157`），ring 层靠 `RING_GATHER`（`:104-118`）整窗拷成连续缓冲。

> **2026-11-08 状态更新（M5 主体 + 验证层均已完成）**：`choose_attention_path()` 的 GQA-FP32-q KV 选择块已委托给新建的 `include/forge/attention_backend.h` + `src/inference/layers/attention_backend.cpp`（`CudaAttnBackend` 枚举 + `choose_attention_backend()` + `backend_capable()` + `FORGE_ATTN_BACKEND` 覆盖 + `backend_to_path()` + `graph_attention_capture_capable()`）；`query_layer_capture_capability()`（`graph_decode_kit.cpp`）也已委托后者，命令侧选择与图侧捕获门控共享同一份 caps 真相源，消除第二份硬编码（FP32‖F16）判断。sinks/CPU/non-GQA/FP16/BF16-q 的结构判断仍留在 `attention_selector.cpp`。`AttentionBackend::TensorCore` 死占位已于 2026-11-13 从 `AttentionBackend` 枚举 + `attention_backend_name()` 移除（真正的 TensorCore 杠杆在 `QuantMatmulPolicy::TensorCore`，与此抽象无关）；ring 路径已纳入能力表：`query_layer_capture_capability()` 填充 `AttnProblem.ring`，门控对 ring 正交（RING_GATHER 捕获安全）。
>
> 验证层（本轮补齐，见 §9.8）：`tests/test_attention_backend_selector.cpp`（能力表回归 + `choose_attention_path` 逐枚举等价性护栏 + 图侧门控守卫）、`tests/test_attention_backends.cpp`（按 KV dtype × head_dim × GQA 几何扫测每个能力表允许的后端，对 CPU FP32 参考）、`tests/test_attention_oracle.cpp` + `tests/oracle/gen_oracle.py`（FlashInfer 外部 oracle 交叉验证）。ctest `attn-backend-selector` / `attention-backends` / `attention-oracle` 全绿（oracle 549/549）。下表优化项 1/2 均已完成，详见表后校正。

### 实施：最小抽象（**以下为原计划，实际落地形态见上方状态更新**）

1. 原计划：在 `attention_selector.h/.cpp` 增 `AttnLauncher{DecodeFn, PrefillFn, Caps}` 表 + `choose_attention_backend()` + `backend_capable()`，env `FORGE_ATTN_BACKEND=auto|scalar|vectorized|mma|paged`。**实际**：拆成独立的 `attention_backend.{h,cpp}`（不动 `attention_selector.h` 的枚举），能力表以 `CudaAttnBackend` 枚举 + `backend_capable()` 表达，没有 `DecodeFn/PrefillFn` 函数指针表（仍由 `backend_to_path()` 映射到既有 `AttentionPath`）；`FORGE_ATTN_BACKEND` 取值是**后端名**（`fp32_materialize` / `fused_fp16` / `fused_q4_0` / `fused_q8_0` / `fused_mixed` / `paged_*` 等），不是 `auto|scalar|mma`，且能力表拒绝或未知 token 时**忽略覆盖**回退自动选择（`attention_backend.cpp:133`）。
2. **只在两处插入**：`attention_executor.cpp:715` 之后、`op_kernels.cpp:1181/906`。`fa_params` 布局、`dev_dyn` 槽位、builder 全部不动（`op_kernels.cpp:1173-1180` 是 legacy 的超集，兼容）。
3. 图路径硬约束：新后端须列入 `graph_cuda_runner.cpp:17 is_graph_safe_op` 白名单；无 cudaMalloc / host 同步 / 闭包；kv_len、pos 只能从 `dev_dyn + params[9]` 读（`graph_runtime.cpp:157-184`，host 补丁对已捕获图无效）；认 K/V stub + `CPY_K` / `RING_GATHER`；写 prealloc dst，能力不足回落 legacy。
4. 未设 env / 非法值 / 能力表拒绝 → 原 path + 原 launcher，保证 A/B 基线逐位不变。

### 优化项（按收益/风险，**以下为基线时的原始描述，实际进度看表后校正**）

| 序 | 优化 | 收益 | 风险 |
|---|---|---|---|
| 1 | 统一 head_dim caps 表：`src/operators/cpu/attention.cpp:760` 缺 16/32 而 launcher `cuda_flash_attn.cu:562-568` 支持；`attention_selector.cpp:241-310` 名表漏 7 项返回 UNKNOWN | 正确性 + 可观测 | 低，**先做** |
| 2 | 给 FP16/BF16/paged decode launcher 补 `const int64_t* dev_kvlen`（现仅 `cuda_flash_attn.cu:578/611` 三个 FP32 重载支持） | 解锁图路径下非 FP32 后端 | 中 |
| 3 | 接通 MMA prefill 到 >64 head_dim | prefill 提速 | 中，需数值对齐 |
| 4 | 去掉 `RING_GATHER` 整窗 D2D（`cuda_quant.cu:2843`），改 kernel 按 `pos%window` 直索 store | 每步每 ring 层省 `window*kv_dim*4B` | 中高，须保逻辑序与窗口夹紧 |
| 5 | paged 直索引：**核心已落地**（f16/q4_0/q8_0 对称 + 非对称 `PagedMixed`，由 M5 完成并接线）；**contiguous `Q4_K` 已于 2026-11-11 打通**（§9.13，标准编码修复 + 真实模型 A/B）；**paged `Q4_K` 也已于 2026-11-12 打通**（§9.15：专用 paged decode 内核 + `read_window_device` 物化 fallback 双路，head_dim==256 对齐约束） | 省 FP32 物化 | 低（contiguous + paged 均已完成） |

**优化项进度校正（2026-11-08 代码核实）**：

| 序 | 当前状态 |
|---|---|
| 1 | **已完成**：`attention.cpp:760` 的 CUDA decode caps 已从 `64/96/128` 扩到 `16/32/64/96/128/256/512`（与 `cuda_flash_attn.cu` 对齐）；`attention_path_name()` 名表补全（含 `CUDA_FUSED_MIXED_DECODE` / `CUDA_PAGED_MIXED_DECODE` / `CUDA_PAGED_MIXED_PREFILL`），不再返回 UNKNOWN。M5 的「统一 caps 表」已由 `attention_backend.cpp` 实现并接线进 `choose_attention_path()`，图侧门控也已委托 `graph_attention_capture_capable()`，能力表回归 + 逐枚举等价性护栏由 `attn-backend-selector` 固化。 |
| 2 | **已滞后完成（快照滞后）**：paged decode launcher（`launch_paged_flash_attention_gqa_decode_*`）已有 `d_kv_len` 设备参数；FP32/FP16 fused decode 已有 `_dyn` 重载（dev_kvlen）；BF16 KV decode 走 FP32 authoritative store → FP32 decode（已有 dev_kvlen）。真正阻止非 FP32/F16 KV 捕获的是图侧门控 `query_layer_capture_capability()`（`graph_decode_kit.cpp:656`）→ `graph_attention_capture_capable()`（`attention_backend.cpp:116`）：当前只放行 CUDA + decode + 对称 KV + FP32/F16；其余落到 kv_len 为 host 参数的 legacy 闭包，捕获后冻结会发散。**放开需逐类型验证 decode 内核捕获安全性，并同步扩展该表**（表本身已是单一真相源，无需再改第二处硬编码）。 |
| 3 | **已完成（2026-11-08，§9.10）**：先建 `mma-prefill-ref` prefill 参考扫测，再把生产入口扩到 head_dim 96/128（`FORGE_MMA_PREFILL_HD=1` opt-in，默认逐位不变）。内核本体 `HEAD_DIM` 泛型，改动集中在 launcher 的 HD 分派、动态共享内存与 env 门控；分发层 selector/executor 无需改。实测 hd=96 1.31–2.60x、hd=128 1.57–2.86x。过程中定位并修复两个既有内核 bug（online softmax max 未缩放、dyn-smem opt-in 失败静默吞掉）。 |
| 4 | **已关闭为 blocked（2026-11-13，不实施）**：理由两层 —— ① **架构无法小改去掉**：图路径 K/V 是占位 stub，真实 store 指针只烤进 `CPY_K`/`RING_GATHER` 的 op_params，注意力节点读的是 `RING_GATHER` 的连续 `dst`，拿不到真实 store 指针与每步 ring cursor；去掉它需先把真实 store 指针 + ring-cursor 设备标量透传给注意力内核并加旋转读逻辑，属 KV 输入绑定重构（非 kernel 小改）。`RING_GATHER` 仍在 `graph_decode_kit.cpp` / `op_kernels.cpp`。② **实测无收益**：LFM3（5 个 ring 层）图路径捕获打通后与命令式持平（Q8_0 64~65 / Q6_K ~42 t/s），capture 相对 eager 还快 ~3%；每步 ring gather 虽冗余但非瓶颈，去掉无可测提速。 |
| 5 | **已闭环（2026-11-12，§9.15）**：paged 直索引覆盖 f16/q4_0/q8_0 对称与 `PagedMixed` 非对称（decode 单一 kernel + prefill 6 种 K/V 组合，M5），`Q4_K` 的 contiguous 侧（`FUSED_Q4_K_DECODE`，§9.13）与 **paged 侧**（`PagedQ4_K` 专用内核 + `read_window_device` 物化 fallback，§9.15）均已打通。`PagedQ4_K` / `FusedQ4_K` 均门控到 `head_dim==256`（Q4_K 256 元素超级块对齐约束）。paged Q4_K 内核与 contiguous fused 在 hd256 下 bit-identical（`attention-backends` 627/627 含该断言），写入侧逐字节一致（hd256 与 hd160 双几何）。Spark-X2.6（hd160）正确回落物化、A/B 发散为 1-ulp 噪声，非 feature bug。 |

### 测试与验收

- ctest：`attn-backend-parity`（maxabs≤1e-4）、`attn-fp16`（`tests/test_attention_fp16.cpp:350-362` eager/capture/replay 逐位）、`attn-bf16`、`attn-fp8-prefill`、`mixed-attn`、`paged-kv-numerics`、`kv-paged-mirror`。
- **M5 新增（均全绿）**：`attn-backend-selector`（能力表 + `choose_attention_path` 逐枚举等价 + 图侧门控守卫）、`attention-backends`（KV dtype × head_dim × GQA 几何扫测，CPU FP32 参考）、`attention-oracle`（FlashInfer 外部 oracle，549/549）。详见 §9.8。
- 关：`FORGE_NO_ATTN_DST`（`compute_graph.cpp:446`）、`FORGE_NO_DYN_PARAMS`（`graph_runtime.cpp:69`）、`FORGE_NO_DST` / `FORGE_NO_MATMUL_DST`、`FORGE_ATTN_BACKEND`。
- §9.2 用例 6 `test_attention_backend_selector_parity` **已随 M5 完成**（host-only，驱动真实 `choose_attention_path` 跑 legacy KV 矩阵断言逐枚举一致 + 能力表回归）。
- 性能：`tests/bench_tiled_attn.cpp`、`report/runner.py` 的 decode 指标。

---

## 8. WP4：CUDA Graph 门控稳健化（P1）

### 精确判定链

`ensure_dyn_params()`（`graph_runtime.cpp:65-92`）→ `dev_dyn` 指针烤入 ROPE / CPY_K / ATTN → `can_dst`（`graph_decode_kit.cpp:128`）→ `is_compatible` 全图遍历（`graph_cuda_runner.cpp:175-197`）→ `try_cuda_graph`（`graph_runtime.cpp:383-385`）→ warmup 首步真执行、次步才捕获（`:439-448`）→ 捕获链 `BeginCapture → execute_fn → EndCapture → Instantiate → launch`（`graph_cuda_runner.cpp:327-400`）。

逐 builder 现状：

| builder | 可捕获 | 主要拒因 |
|---|---|---|
| `llama` / `lfm2` / `lfm3` / `spark25` / `qwen35` | 是 | — |
| `qwen3vl` / `gemma4` / `phimoe` / `bailingmoe3` | 条件 | 各自注意力或 MoE 闭包 |
| `deepseek` | 否 | 6 处 MLA / KV 闭包 |
| `mellum` / `dflash` | 否 | `create_graph_builder()` 返回 nullptr，直接 eager |

> **2026-11-07 复核**（`layer_graph_builder.cpp`）：`gemma4` / `bailingmoe3` 目前仍是 **whole-layer closure，明确标注"No CUDA Graph capture yet"**（闭包持有 host KV 写入与动态位置），严格说应归为「否」而非「条件」；`spark25` 已由 M4 kit 全节点化（SWA ring 层走 `RING_GATHER` + `CPY_K` 环绕写），可捕获；`phimoe` 的 builder 已节点化注意力，MoE 分组路径决定能否捕获。`create_graph_builder()` 中确实没有 `mellum` / `dflash` 分支（返回 nullptr），本行准确。

`graph_decode_kit` 已被多数 builder 复用（`pack_rope_params` / `emit_rope_node` / `emit_kv_nodes` / `emit_flash_attn_node` / `emit_ffn`，`include/forge/inference/graph/graph_decode_kit.h:82-123`）；未复用主要是 deepseek（约 5–8 人日）、bailingmoe3（约 6–10）。

### 实施：两个层级

**低成本（先做）**

1. （**M4 已完成，2026-11-07 收口**）kit 已新增 `emit_decode_layer(bctx, kcfg)` 全层模板 + `CaptureCapability` / `query_layer_capture_capability()` 显式捕获能力声明；`DecodeLayerHooks` 注入架构差异（`use_attn_qkv_accessors` / `use_qk_norm` / `attn_gate` / `attn_gate_from_q_split` / `post_attn_norm` / `ffn_gelu` / rope 与 ffn 覆盖）。**`FORGE_KIT_LAYER` opt-in 门控已删除，改为 `FORGE_NO_KIT_LAYER=1` 全局回退开关，kit 默认 ON**；llama / lfm2 / lfm3 / spark25 / qwen35 全架构默认接入，逐架构 A/B（`-n 96 --temp 0`）默认 vs 回退文本逐位一致。刻意保留手写边界：qwen35 linear-attn（GDN）、lfm shortconv（结构非 GQA）。方案 B 按层降级（eager island）在 M4 时**仍未实施**，`query_layer_capture_capability()` 仅作为其基础原语就位（**2026-11-10 方案 B 已实施，实际落点为 `ComputeGraph::execute_range()` + `compute_capture_segments()` + `CudaGraphRunner::try_replay_or_capture_segments`，而非此处设想的 `GraphKey.capture_ranges` 位图；见 §10.1 WP4 / §11 决策点 2**）。
2. （**M4 已完成**）`is_compatible`（`graph_cuda_runner.cpp`）已从 bool 改为返回结构化 `GraphCompatResult`（首个坏节点索引 + 拒因 + 节点名）；节点名统一带层号 `L{layer}:`，日志直接指出哪层/哪个节点导致降级，且删除了原 `try_replay_or_capture` 里重复的诊断循环；新增 `reject_count()` / `last_reject_reason()` 统计。

**根治 all-or-nothing（二选一，推荐 B）**

- **方案 A 分片 graph**：按层切段，每段独立 Runner + `graphExec` + boundary buffer；`GraphKey`（`include/forge/inference/graph/graph_key.h:20-33`）加 `layer_begin/end/segment_id`，`CudaGraphKey` 加段范围，slot patch 按段过滤，KV store 烤入指针与 `note_graph_write` 按段记账，`decode_input_buf_` 泛化为每段入口。代价：exec×N、段间 event 同步、warmup×N、显存与捕获耗时上升。
- **方案 B 按层降级（推荐，2026-11-10 已实施）**：不兼容层作为 eager island，兼容的连续层合成一个捕获段。**实际实现**用 `ComputeGraph::execute_range()`（子图区间执行）+ `compute_capture_segments()`（`GraphSegment{start,end,is_island}` 分区，替代原设想的 `GraphKey.capture_ranges` 位图）+ `CudaGraphRunner::try_replay_or_capture_segments`（per-island capture/replay、gap eager）；per-layer `query_layer_capture_capability()` 已由 M4 就位作为基础原语。host 调度与边界同步仍在，但 graphExec 少、能直接复用现有闭包 builder，改动面小于 A。

**prefill 图化不建议做**：`try_cuda_graph` 的 `is_decode` 门控、`can_dst` 限 `seq_len==1`、`CPY_K` 只支持单行写、`OUTPUT_PROJ` 仅 M==1。要支持就得按 seq 长度 bucket 多份图 + 批量 KV 写 + ring 环绕 + per-row 动态标量数组；显存×bucket、收益低（prefill 计算密集、launch 占比小）、数值一致性风险高。

### 测试与验收

- 捕获成功串：`CudaGraphRunner: captured and instantiated graph with N nodes (capture #k)`（`graph_cuda_runner.cpp:409-411`）。
- 拒因串：`capture rejected at node ...`（`:311-313`）；GPU 时间 `FORGE_STEP_GPU_TIME=1`（注释明确 per-step drain，**仅诊断，不可用于实测**）。
- 已有 ctest：`graph-fp16`、`graph-bf16`；Python：`tests/test_cross_validation.py:21-74`、`test_compute_graph.py:80-104`、`test_memory_planner.py:37`。
- 新增 `test_graph_gate_no_capture_bitwise`：`FORGE_NO_CAPTURE=1` 与默认各跑 N token，逐 token 全等；捕获失败回退时无悬垂指针。

---

## 9. 横切：验证矩阵与 A/B 规程

### 9.1 改动 → 验证映射

| 改动 | 单元测试 | 端到端正确性 | 性能 A/B |
|---|---|---|---|
| WP1 | `test_prefix_cache.py:166`、`test_advanced_features.py:270` + 新增 1–4 | `/v1/chat/completions` 与单请求逐 token 对齐 | `bench_chunked_prefill_tpot.py` + `FORGE_BATCH_GRAPH=flat/1` |
| WP2 | `dtype-contract` / `dequant-reference` / `q8-roundtrip` 扩格式 | `e2e-fp16/bf16`、`verify_kv_cache_accuracy.py` 余弦 | `bench_prefill_gemm.cpp` 交错 best-of-N |
| WP3 | `attn-backend-parity`、`paged-kv-numerics` | `e2e-fp16/bf16`、`spec-verify` | `bench_tiled_attn.cpp` |
| WP4 | `graph-fp16/bf16`、`NO_CAPTURE` 双跑 | 两模式逐 token 全等 | `FORGE_NO_CAPTURE` 双跑 |
| 全部 | host-only ctest（PR） | `test_ab_greedy_text_diff.py` | `report/runner.py` |

### 9.2 建议新增用例

| # | 用例名 | 断言 | 状态（2026-11-08） |
|---|---|---|---|
| 1 | `test_scheduler_interleaved_two_sessions` | A/B 交替 submit，各自输出与单独跑逐 token 相同（防串扰） | **已落地** `tests/test_scheduler_m1.py:130`（M1 8/8） |
| 2 | `test_prefix_hit_under_concurrent_batch` | 4 请求共享前缀同批，`prefix_cache_hits>=3` 且 4 份 `output_tokens` 全等 | **已落地** `tests/test_scheduler_m1.py:176` |
| 3 | `test_abort_mid_decode_releases_kv` | step 2 次后 `abort(rid)`，`num_active` 递减、KV 页归还、其余请求仍 `Finished` | **已落地** `tests/test_scheduler_m1.py:150` |
| 4 | `test_server_http_concurrent_sse_abort`（新 `tests/test_server_http.py`） | subprocess 起 server，4 并发请求断言 4 个 `[DONE]`、TTFT 有界；提前断连后 metrics `Aborted`+1 | **已落地** M2 3/3 |
| 5 | `test_quant_format_gemv_parity` | 新 dtype 反量化 vs FP32 golden，GEMV / prefill 余弦过门限 | **已落地**（`tests/test_quant_format_gemv_parity.cpp`，ctest `quant-format-gemv-parity`，host-only，219/219）：生产 `requant_tensor` 产出 Q2_K/Q3_K/Q4_K/Q5_K/Q6_K 权重 → `ops::matmul_transB`（decode M=1 / prefill M=4）与 `ops::dequantize_weight` 两条真实计算路径，对照独立 FP32 golden + double 累加参考的余弦 / 相对 L2 门；含 FP32 控制组、离群点分层门限、两类判别力自检（交替块 scale×4 必 cos 0.71、ql nibble swap 复现旧 qs 分组 bug 必 cos −0.39）。见 §10.1 WP2 |
| 6 | `test_attention_backend_selector_parity` | 新旧后端 max_abs / cosine 达标，非法 head_dim 显式报错 | **已落地**（`tests/test_attention_backend_selector.cpp`，ctest `attn-backend-selector`）：能力表回归 + `choose_attention_path` 逐枚举等价护栏 + `graph_attention_capture_capable` 守卫 |
| 7 | `test_graph_gate_no_capture_bitwise` | `FORGE_NO_CAPTURE=1` 与默认逐 token 全等 | **已落地** `tests/test_graph_gate_no_capture_bitwise.py`（M0） |
| 8 | `test_ab_greedy_text_diff` | `--temp 0` 两版逐 token diff；耗时 ≥3 轮交替取 min/median | **已落地** `tests/test_ab_greedy_text_diff.py`（M0） |

### 9.3 A/B 规程（照抄即可）

```
# 1) 固定贪心、分离 stdout/stderr（调试打印会污染文本比对）
./build/forge-cli -m "$MODEL" -p "$PROMPT" -n 64 --temp 0 -c 1024 > a.out 2> a.err
FORGE_NO_CAPTURE=1 ./build/forge-cli -m "$MODEL" -p "$PROMPT" -n 64 --temp 0 -c 1024 > b.out 2> b.err

# 2) 图路径 / 批量路径对照
FORGE_BATCH_GRAPH=flat ...   # 无图基线
FORGE_BATCH_GRAPH=1 ...      # 分档捕获

# 3) 计算路径对照
FORGE_MATMUL_PATH=mmq ... / FORGE_MATMUL_PATH=tc ... / FORGE_TC_CHECK=1 ...
```

**环境坑（务必遵守）**：`KEY=VALUE command` 必须**字面写**，不要经 `$VAR` 插值传字符串；否则命令包装器会写出坏的 `environment` 文件，env 实际不生效，测出的"A/B 差异"是假象。

### 9.4 噪声控制

- 同一二进制连续跑会单调漂移（项目内已有记录：27→30→33.8 ms/tok）；**必须 OFF/ON 交替 ≥3 轮**并看趋势。
- 只比较分离后的 stdout 文本；计时行、stderr 日志不参与 diff。
- `FORGE_STEP_GPU_TIME` 会强制每步 drain，**不能**用作真实吞吐数据；用 `report/runner.py` 的 wall-clock 或 `FORGE_PERF_CUDA_EVENTS`。
- 确认无其他 GPU 进程占用。

### 9.5 图路径回归修复记录（2026-11-06）

M2 之前全量 pytest 有 5 个既有失败（均为 `ctx.set_use_graph(True)` 后 `forward()` 与命令式相差 max_abs≈19.7、80% 元素不符），会挡住后续 WP4 / 图路径验证。已定位为**两个独立根因**，均非容差问题：

1. **legacy attention 未实现 kv_len 槽契约**。`include/forge/inference/graph/graph_decode_kit.h:73-76` 规定 `FLASH_ATTN_GQA` 的 `params[5..6]` 是可见 KV 长度（<=0 才从 K 形状推导），`emit_kv_nodes` 默认把整块 KV store（指针稳定、便于捕获）交给注意力；CUDA 的 `flash_attn_gqa_kernel_dst` 读了该槽，但 **CPU / 非 fast 回退唯一可用的 `flash_attn_gqa_kernel` 只读 `k->shape()[0]`**，于是把 4096 行里尚未写入的行当作有效 KV，整图输出全错。修法：legacy kernel 读取 `params[5..6]`，在 `0 < kv_len <= rows` 时用它，否则回退形状（兼容旧布局）。**命令式路径完全未改。**
2. **Python 返回零拷贝视图 + planner 缓冲复用**。`src/bindings/common.h` 的 `tensor_to_numpy` 用 `py::array_t(..., base=Tensor)` 直接暴露 C++ 数据指针；图执行的输出指向 planner 可复用 scratch。因此 `full_out = ctx.forward(ids)` 之后任何一次 `ctx.forward(...)` 都会覆写调用方仍持有的数组 —— 表现为 `test_graph_mode_incremental` 的「前 3 个 token 错、第 4 个对」，以及 `test_graph_mode_deterministic` 的假通过。修法：新增 `tensor_to_numpy_owned()` 先物化拥有数据的 FP32 快照，`forward()` / `forward_from_hidden()` 改用它；`Tensor.numpy()` 的零拷贝语义保持不变。

**诊断路径（可复用）**：`FORGE_DUMP_GRAPH=1` 看节点链 → 最小复现分离图/命令式 → 临时 env 门控打印 kv_len / Q / KV 前两行 / attention 输出 → 逐节点输出 dump 证明「所有节点计算都正确，错在返回值」→ 锁定零拷贝视图。所有临时探针已删除。

**验证**：5 个目标用例（连同同类共 6 个）全部通过；全量 pytest **459 passed / 5 skipped / 0 failed**（修复前 454 passed / 5 failed）；完整 ctest **72/72**；M2 HTTP 3/3；临时诊断字符串全库 0 命中。

### 9.6 KV 默认 f16 与图路径 FP16 KV 逐位一致（2026-11-07 收尾）

两项横切收尾，均不属于上述 WP，但影响 §11 决策点 4 与所有图路径 A/B 基线。

**1）KV cache 默认 dtype 全入口统一为 f16。** 此前默认值分散且不一致：CLI/server 由 `CommonArgs::kv_cache_types()` 给出 f16，但 `cli_args.cpp` 帮助文本写 `default: fp32`（文档错误）、Python `create_context()` / `ensure_default_context()` 默认 `"fp32"`、`parse_kv_dtype()` 兜底 `FP32`、`ContextConfig::kv_cache_dtype` 默认 `"q8_0"`、`Context::params_.kv_cache_dtype` 默认 `FP32`。后者经 `request_scheduler.cpp:211` 的 `set_kv_cache_dtype(ctx.kv_cache_dtype())` 推给引擎（该透传本身是 M1 的 R9 修复），因此 Python/服务端批量路径在用户未显式指定时与 CLI 默认不是同一精度，存在跨路径数值分歧风险。

改动只落在**真正决定模型默认值的入口**：`cli_args.cpp` 帮助文本、`src/bindings/common.h` 三处、`include/forge/context.h`、`include/forge/context_config.h`。`inspect` 工具本就默认 f16（`report.cpp:352`），未改。

**刻意回退的教训**：一度把 6 处内部 struct/成员默认（`KVCacheTypeConfig`、`KVCacheStorage::dtype`、`KVSizingParams`、`AttentionProblem`、`KVCache::kv_dtype_`、`TransformerEngine` 成员）也改成 F16，结果 `kv-offload` / `kv-paged-mirror` / `kv-quant-segment` / `attn-fp16` / `attn-bf16` 等测试失败 —— 它们默认构造 struct 并依赖旧默认（尤其 `test_kv_offload.cpp` 做 float 逐位比对，FP16 存储会 float→fp16→float 失真）。这些成员在生产路径均被 `set_kv_cache_type_config` / `init_quantized` 显式覆盖，**不影响模型默认**，故已回退。结论：改默认值只动入口常量，不动被覆盖的内部默认。

验证：`make` 干净；图/注意力/KV/MoE/fused/sizing ctest 子集 **22/22**；`forge-cli --help` 显示 `default: f16`；显式 `--kv-cache-dtype fp32` 仍可用。

**2）图路径在默认 FP16 KV 下与命令式逐位一致（B 方案）。** 此前 fp16 默认 KV 下两路径有 1-ulp 晚期分歧，根因是内联 decode 走 `CUDA_FUSED_F16_DECODE`（FP32 Q + 读 `d_q_key_cache` 原始 **FP16 store** + FP32 输出），而图路径注意力吃的是 FP32 mirror。

实现：`emit_kv_nodes` 的 F16 非 ring 分支改为直接喂 FP16 store 视图（`block_nbytes(F16,n)=n*2` 无 padding，指针恒定、捕获安全；ring 层仍走 mirror + `RING_GATHER`）；`flash_attn_gqa_kernel_dst` 新增 FP16 快通道（q=FP32, k/v=FP16, dst=FP32, `seq_len_q==1`, hd∈{64,96,128,256,512}）；`cuda_fused_attn.cu` 新增 `launch_fused_flash_attention_gqa_decode_f16_dyn`，两个 f16 decode 内核在 GPU 端读 `dev_kvlen`（否则捕获后 kv_len 被烤死，第 9 token 起发散）。公开 11 参签名保持不变，新增 `_dyn` 重载。

验证（phimoe，`-n 48 --temp 0 -c 1024`）：默认 f16 KV 下 `--cuda-graph` 与命令式文本**逐位 IDENTICAL**；显式 fp32 KV 仍可用；`make` 干净、图/注意力/KV ctest 子集 22/22。此项同时兑现了 §7 优化项 2 的 FP16 部分。

### 9.7 qwen3vl 图路径 -20% 开销的根因与修复（2026-11-07）

**症状**：Qwen3-VL-4B-Q3_K_M 上 `--cuda-graph` decode 稳定比命令式慢约 20%（交替 3 轮：OFF 42.0 vs ON 33.8 t/s）。HEAD 基线同样存在（41.6 → 31.7），属既有问题。

**排查路径**（可复用）：
1. `FORGE_NO_CAPTURE=1`（eager 图执行）与捕获版同样慢 → 开销不在 replay / host launch，而在**图节点构成的 GPU 工作量**。
2. `FORGE_DUMP_GRAPH=1` 对比节点链：qwen3vl 每层 18 节点（650 总），含 `ffn_norm → 2×mul_mat_transB → silu → mul → ffn_down_fused`；qwen25(Q4_0) 每层 14 节点（397 总），含 `ffn_up_fused` + `shared_x_quant`。
3. `FORGE_NODE_GPU_TIME=1`（逐 op CUDA event）确认 `mul_mat_transB` 是主要差异源；注意该插桩强制 sync、span 含 launch gap，只能做结构对比，不能当吞吐数据。
4. `forge-inspect --tensor` 查权重 dtype：`w1/w3 = Q3_K`、`w2 = Q5_K`、`wq/wk = Q3_K`。
5. 对照命令式 `FfnExecutor::apply`：Q3_K/Q3_K 走 `ops::ffn_up_fused` → `launch_ffn_up_fused_q3k_q3k`（一次 Q8_1 量化 x，单内核算 gate+up）；而 `emit_ffn` 的 `use_ffn_up_fused` 门控只放行 Q4_0/Q4_K/Q5_K/Q8_0，**漏了 Q3_K/Q3_K、Q3_K/Q4_K、Q2_K/Q2_K** → 图路径退化成 2 次 GEMV（各自重复量化 x）+ SILU + MUL。

**根因**：融合门控与 `cuda_ffn_up_fused` / `FfnExecutor` 的实际能力表不同步。Q3_K 融合内核、`OpType::FFN_UP_FUSED` 的 dst 内核、`is_graph_safe_op` 白名单、planner 形状传播**早已存在**，只差门控放行。

**修复**（`graph_decode_kit.cpp` 的 `emit_ffn`）：
- 默认放行 Q3_K/Q3_K、Q3_K/Q4_K（与命令式同一内核，实测拆分链与融合链文本逐位一致——两者用同一 Q8_1 点积，融合只省掉重复的 x 量化）。
- Q2_K/Q2_K **改为 `FORGE_Q2K_FFN_FUSED=1` opt-in**：其融合点积与两次独立 GEMV 不同，切换会改变贪心轨迹（虽然图/命令式本来就有既有 1-ulp 分歧），按 §0 原则 1 不默认改。
- 新增 `FORGE_NO_Q3K_FFN_FUSED=1` 作为 A/B 否决开关。

**验证**：
- 节点链：`ffn_up_fused` 取代 4 节点，每层 18 → 16。
- 交替 3 轮（OFF / ON 修复 / ON 否决）：OFF 42.9/39.6/40.5、ON **41.5/40.9/40.5**、否决 33.8/33.9/33.5 t/s → **-20% 回归消除，ON 与命令式持平**。
- 文本：qv、`llama31-Q2_K`、`phi4-Q2_K`、qwen25(Q4_0)、spark25(Q4_K) 五个模型上「修复版 vs 否决版」**全部 TEXT SAME**；`capture #1` 仍激活、`rej=0`。
- OFF/ON 在 `-n 64` 的晚期分歧是既有 1-ulp 现象（首步 logits 逐位相同，HEAD 基线同样），修复未改变它。
- 全套 `ctest` **73/73**，完整构建干净。

### 9.8 M5 多后端验证层与 attention-oracle 三个根因（2026-11-08）

M5 的后端抽象接线完成后，补上两层独立验证：

- `tests/test_attention_backends.cpp`（ctest `attention-backends`）：按 (KV dtype 配置 × head_dim{64,96,128} × GQA 几何) 矩阵，对能力表允许的每个后端设 `FORGE_ATTN_BACKEND` 隔离、断言 `choose_attention_backend` 命中、跑对应 CUDA 内核，与 CPU FP32 参考比对；含 AUTO 路由与 override 误用守卫。参考输入用「按引擎反量化后的 K/V」构造，因此量化误差不进入容差，能收紧到 2e-2。
- `tests/test_attention_oracle.cpp` + `tests/oracle/gen_oracle.py`（ctest `attention-oracle`）：外部引擎交叉验证 —— Python 侧用 FlashInfer `single_decode_with_kv_cache`（FP16 I/O）生成 72 个 golden（`q` / 去量化 K/V / `o_ref`），C++ 侧重放 Forge 各后端比对。无 golden 时测试 SKIP 以保持无 torch/flashinfer 的 CI 绿色。

**首轮实测 234/369 失败，定位出三个根因，全部是测试数据/判定方法问题，不是 Forge 内核 bug**（同期 `attention-backends` 内核自洽性测试全绿）：

1. **量化把 host 指针传给只读设备指针的内核**。`launch_quantize_f16/q8_0/q4_0_matrix` 直接 launch、内部无 H2D 拷贝（生产代码传的是 `d_k`/`d_v` 设备指针），测试却传 `kfp.data()`/`kq.data()` → 非法访问。异步错误是**黏性的**，会浮到后续无关内核上（表现为「错误全部归到 `fp32_materialize`，且仅 F16 文件触发」），一度被误判为 `FusedMixed` 内核越界。修法：改为**设备端量化**（上传 fp32 源到 `d_kfp_src`/`d_vfp_src`，逐行量化直写 `d_kq`/`d_vq`），FP32 跳过（其 CPU 量化是 `memcpy`，会解引用设备指针）。此前「`FusedMixed` 非对称 KV 非法访问」即由此误归因，撤销排除、重新纳入后干净通过。
2. **head_dim=96 的 golden 是垃圾**。FlashInfer 0.7.3 的 `single_decode_with_kv_cache` 只支持 head_dim∈{64,128,256}，hd96 静默按 128 读打包 K/V → 与独立 CPU FP32 参考差 0.7~1.7（8 个含 NaN）。修法：`gen_oracle.py` 加 CPU FP32 自检，偏差 >2e-2 自动回退 PyTorch FP16 SDPA（仍是独立引擎，hd96 差 4.2e-4）并二次校验，保证不会再写出坏 golden；重生成 24 个 hd96 文件，全套 72 个复核 maxdiff 9.3e-4、0 坏文件。顺带补了生成器缺失的 `import sys`。
3. **判定方法两处错**：(a) `rel = d/(|o_ref[i]|+1e-3)` 在近零输出分量上爆炸，把 3e-4~9e-4 的 FP16 舍入噪声放大成 0.15 → 约 66 项误报；改为按输出幅度归一化 `wrel = wabs/(omax+1e-3)`。(b) q4_0 容差 3e-2 远小于 4-bit 量化固有误差 —— 用 numpy 精确模拟引擎 q4_0 量化（32 元素块、fp16 scale、round+clamp）算出 0.137~0.145，与实测 0.117~0.203 吻合；按位宽分层容差：f16 1.5e-3 / fp32_materialize 2e-2 / q8_0 3e-2 / q4_0+mixed 3e-1。**内核级紧容差验证由 `attention-backends` 负责，两者分工**，oracle 侧只需保证「量化误差量级合理 + 无 O(1) 垃圾输出」。

**验证**：`attention-oracle` **549/549 checks passed、0 CUDA-ERR**（检查数由 369 → 549 因纳入 `FusedMixed`）；注意力相关 ctest 10/10；全量 76 项中仅 `bf16-matmul-bandwidth` 在 `-j8` 下偶发 flake（单独重跑通过，与改动无关）。

**可复用方法论**：① 用独立 CPU FP32 attention 校验外部引擎 golden，引擎不支持的维度会立刻暴露；② 用 numpy 复刻引擎量化约定算「量化诱导偏差」，可精确区分量化误差与内核 bug；③ CUDA 黏性错误必须在每次派发前 `cudaDeviceSynchronize()` + `cudaGetLastError()` 冲刷，否则错误归属全错；④ `build/` 与 `build/oracle/*.bin` 被 gitignore，`list_dir` 默认不显示，排查时用 `ls -a` / `find`。

**暴露的流程缺口（已并入 §10.1 / §11）**：这三类 bug 原有 CI **一个都抓不到** —— host-only 白名单 18 项不含任何 GPU 用例，且 `attention-oracle` 在无 golden 时直接 SKIP（返回 0 = 假绿）。GPU CI 由「基础设施缺失」升级为**会静默回归已修 bug**的 P0 缺口。

**该缺口已由 §9.9 的两层 GPU CI 方案收口**（2026-11-08）：PR 层用纯 numpy 校验版本化 golden（无需 GPU runner，立刻生效），nightly 层在 self-hosted GPU runner 上跑全量 ctest + 显式 oracle replay（默认由 repo variable 门控关闭，待基础设施）。

### 9.9 GPU CI 两层落地（2026-11-08，WP0 / P0）

§9.8 证明坏 golden 与量化非法访问这两类 bug 会静默回归，但仓库原有 GPU job 是个**从不运行**的死占位：`nightly-gpu-batch-graph` 带 `if: false`，且整个 `build.yml` **没有任何 `schedule:` 触发器**。按 §0 原则 2「先建防回归网，再改推理代码」，拆成两层，各自独立验收：

**层 1 — PR 必跑（hosted runner、无 GPU、无 torch/flashinfer/Forge 构建，立刻生效）**

- 72 个已验证 golden 从被 gitignore 的 `build/oracle/` **版本化到 `tests/oracle/golden/`**（16 MB）。理由：CI 内生成需要 torch + flashinfer，而 §9.8 已证明 FlashInfer 对 hd96 会静默产垃圾 —— 让 CI 现场生成等于把不可信来源放进防回归网。版本化 + 离线自检才能把「外部引擎产物」固定成可审计的基线。`gen_oracle.py` 保留为**重新生成入口**（含 CPU FP32 自检 + 不支持维度回退），不是 CI 依赖。
- 新增 `tests/oracle/verify_oracle_golden.py`（纯 numpy CLI）：逐个解析 header、断言文件长度、`q/k/v/o_ref` 有限值，用独立 FP64 累加 CPU FP32 attention 重算参考，断言 `max|o_ref - ref| ≤ 2e-2`；并校验 8 KV 配置 × 3 head_dim × 3 GQA 几何 = **72 个文件齐全**（防止有人删文件导致 C++ 测试静默 SKIP）。无文件 / 缺文件 / 坏 `o_ref` 一律 `exit 1`，**永不静默跳过**。
- `.github/workflows/build.yml` 新增 `attention-oracle-golden` job（Ubuntu + numpy），每个 PR 必跑。它复用 §9.8 方法论①，把「用独立 CPU 参考校验外部引擎 golden」固化成 CI 门禁。
- 负向验证：故意写坏一个 `o_ref` → `exit 1` 并点名文件；删掉一个文件 → `exit 1` 提示缺失；空目录 → `exit 1` 提示会导致 C++ 测试 SKIP。

**层 2 — nightly（self-hosted GPU runner，默认关闭，待基础设施）**

- 新增独立 `.github/workflows/gpu-nightly.yml`，**首次拥有真正的 `schedule:` 触发器**（03:23 UTC）+ `workflow_dispatch`；删除 `build.yml` 里那个无触发器、`if: false` 的死占位（避免两处重复定义）。
- `gpu-ctest` job 由 `FORGE_GPU_NIGHTLY_ENABLED == '1'` 门控：变量未设置时 job 是 **skipped 而非排队**，无 GPU runner 的仓库不会变红或挂起；`workflow_dispatch` 可绕过门控手动验收。runner label `[self-hosted, gpu]` 沿用原占位约定。
- 步骤：`nvidia-smi` 预检 → CMake（`FORGE_BUILD_TESTS=ON`、`FORGE_BUILD_CROSS_TESTS=OFF` 避免误纳 QEMU、`CMAKE_CUDA_ARCHITECTURES` 可由 `FORGE_GPU_CUDA_ARCH` 覆盖）→ 单次构建 → 把版本化 golden **stage 到 `build/oracle/`**（`add_test` 传的是 `${CMAKE_BINARY_DIR}/oracle`）→ 再校验一次 stage 结果 → **显式 replay `forge-attention-oracle-test` 并断言输出不含 `SKIP: no oracle files`**（C++ 测试无 golden 时返回 0，属假绿，这一步专门堵它）→ **全量 ctest**（不用白名单：新增 GPU 测试自动覆盖；需 sm_89+ 或外部模型的用例自跳过）→ 已知 flake `bf16-matmul-bandwidth` 用 `ctest --rerun-failed` 重试一次，真失败仍会红 → 可选 M3b batch-decode graph A/B（`FORGE_M3_MODEL`，复用同一次构建）→ 失败时上传日志。
- 全量 ctest 而非正向白名单的取舍：PR 侧必须用白名单（hosted runner 无驱动，多数 CUDA 测试会直接失败）；nightly 侧有真实 GPU，白名单只会让**新加的 GPU 测试默认漏测**，正是 §9.8 那类 bug 的成因。

**验证（本机 RTX 4050 / CUDA 12.8）**：自检 CLI 正向 72/72（maxdiff 9.3e-4）+ 三种负向场景全拦截；两个 workflow YAML 解析通过、结构断言通过；stage→validate→SKIP 断言正向/负向模拟通过；全量 `ctest -j8` **76/76**；`py_compile` + `ruff` 通过。

**仍待基础设施（§11 决策点 5）**：self-hosted GPU runner 的注册与 `FORGE_GPU_NIGHTLY_ENABLED=1` 的启用属一次性运维动作，代码侧已全部就位；`workflow_dispatch` 可在 runner 就绪后立即验收。层 1 不依赖它，已生效。

### 9.10 MMA prefill 扩到 >64 head_dim（2026-11-08，WP3 优化项 3）

按 §0 原则 2「先建防回归网，再改推理代码」分两步，各自独立验收。

**第 1 步：prefill 参考扫测（`mma-prefill-ref` ctest）**。两个 M5 扫测（`attention-backends` / `attention-oracle`）都是 **decode-only（单行 Q）**，MMA prefill 扩面没有 prefill 形状的回归网。新增 `tests/test_mma_prefill_ref.cpp`：hd∈{64,96,128} × (q,kv) 尾部形状（q/kv 非 BR=64/BC=16 整数倍、kv>q）× GQA 几何，共 33 个形状，每个检查：
- 独立 CPU FP32 causal GQA prefill 参考（`q_pos = kv_len - q_len + qi` 右对齐；输入用 **FP16 舍入后的字节**，只测内核数学；有 additive mask 时镜像 vectorized 的「忽略 causal」语义）；
- frozen vectorized baseline 与 production 入口各自 vs 参考；
- **路由逐位断言**：production 必须与它应选中的臂 BITWISE 一致（hd=64 causal 无 mask → 显式 `mma_cfg(64,16,4)`；其余 → vectorized）。门控静默放宽/收窄都会在这里失败，而不是悄悄改数值；
- stream A/B 逐位（捕获安全性代理）、CUDA 错误检查、输出缓冲先清零以保证「某臂拒绝启动」是确定性失败。
`FORGE_MMA_PREFILL_HD` 决定期望路由，因此「env 生效但内核没扩展」也会被抓到。扩展前：默认 arm 207/207 全绿，扩展 arm 18 个确定性失败（launcher 18 次 `head_dim=64 only`）——防回归网先于内核改动建立并验证有效。

**第 2 步：内核扩展**。核查结论：`flash_attn_gqa_kernel_mma_fp16` / `mma_prefill_body` 本体是 `HEAD_DIM` 模板，唯一约束 `HEAD_DIM % 16 == 0`（96=6×16、128=8×16 满足），`HD_CHUNKS`、`TPR_Q/TPR_K`、全部 wmma `ldm` 都按 HD 缩放 —— **不需要写新 kernel**。被 4 处挡住：`launch_flash_attention_gqa_prefill_fp16` 门控写死 `head_dim==64`、两个 launcher 的 `head_dim != 64` 硬拒绝、`FORGE_MMA_CFG` 宏模板首参写死 `<64,...>`，以及 hd>64 的共享内存超过 48KB 静态上限（winner(64,16,4) 在 hd=96/128 需 52.5/66.5KB，走动态 smem，sm_86/89 opt-in 上限 99KB）。分发层（`attention_selector.cpp` 的 `q_dtype==FP16` 分支、`attention_executor.cpp` 的 `CUDA_F16_PREFILL`、`op_kernels.cpp` 的图节点）**本来已放行 hd=96/128，无需改动**。

改动（`src/operators/cuda/cuda_flash_attn.cu` + 契约注释）：
1. 新增 `mma_prefill_hd_supported()`（64/96/128）与 `mma_prefill_hd_widening_enabled()`（`FORGE_MMA_PREFILL_HD=1/on/true`，static 一次读取）；`launch_mma_prefill_winner()` 用编译期 switch 分派 `<HD,64,16,4>`（模板实参不能是运行时值）。
2. 生产入口：`hd_ok && causal && mask == nullptr` 走 winner，其中 `hd_ok = 支持集 && (hd==64 || env 开启)`。**未设 env 时 hd=64 行为逐位不变、hd>64 仍逐位走 vectorized**。
3. 两个 test/bench-only launcher 放宽到 64/96/128，cfg scan 按 HD 分派 9 个 tile 配置；hd=128 & BC=64（108.5KB > 99KB）显式拒绝。
4. `launch_mma_prefill_cfg_impl` 改为返回 `bool`：原先把 `cudaFuncSetAttribute` 失败结果 `(void)` 静默丢弃后**仍启动内核**，会留下未写入的 O 并把黏性错误甩给后续无关内核；现在失败时打印 WARN 并回退 vectorized。
5. `test_attention_fp16.cpp` 原「hd=128 必须 fallback 逐位」反向断言改为 env 感知（扩展 arm 下与显式 winner cfg 逐位比对），避免 GPU CI 在 env 打开时误报。

**过程中定位并修复的两个既有内核 bug（都不是新引入，是扩面把它们暴露出来）**：
- **online softmax 的 running max 未缩放**（根因，§9.8 方法论的又一次应用）：`part_max` 取未缩放的 `s_row[col]`，而 `p = expf(sc - new_max)` 中 `sc = s_row[col] * scale` 已缩放 → `p ≈ exp(-M)`，`M ~ sqrt(HD)`。hd=64 时 `exp(-8)≈3e-4` 仍在 f16 正规范围，且公共因子在 softmax 归一化中抵消，**数学上侥幸正确**；hd=96/128 落入 f16 次正规/下溢区，P 精度崩塌，偏差达 **1.96e-2~1.99e-2**（q≥48 尤其明显）。修法：`HEAD_DIM > 64` 时把 running max 也乘 scale，统一到 scaled 域；用**编译期常量分支**隔离，hd=64 生产路径保持逐位不变。修复后 hd=96/128 偏差降到 **3.1e-4**，与 hd=64 的 3.66e-4 同量级。
- **warp 内/跨 warp 同步缺口**：初始化段 `sm.o`（跨 warp 协作写）与 `sm.rmax/rsum`（仅 `tid<BR` 即 warp 0/1 写，warp 2/3 要读 32..63）之后只有 `__syncwarp()` → 改为 `__syncthreads()`；PV 累加读 `sm.osc` 后、下一轮 `c/p2` 覆写 scratch 前补 `__syncwarp()`。这两处是防御性正确性修复（单独实测未改变数值，但消除了随 `HD_CHUNKS` 增长的真实竞态窗口）。
- 排查顺序记录：先误判为「wmma 累加精度固有退化」，加两处屏障后偏差不变（1.96e-2 原样），才回头核对量纲 —— **判断竞态 vs 确定性 bug 的最快方法是加屏障看偏差是否变化**（若不变则不是竞态）。

**验证**：
- `mma-prefill-ref`：默认 **207/207**、扩展 **225/225**（33 形状 × 各检查项），hd=64 数值在改动前后完全一致（prod/ref 3.660e-4、prod-vec 4.880e-4 逐位不变）；
- `attn-fp16`：默认与扩展 arm 均全绿（hd=128 路由断言随 env 切换）；
- 全量 ctest 串行 **77/77**（新增 `mma-prefill-ref`）；注意力 16 项子集在默认/扩展两个 arm 下均全绿；`-j8` 下 `bf16-matmul-bandwidth` 仍是已知偶发 flake，单独重跑通过；
- 端到端文本 A/B：**native FP16 prefill 要求 all-FP16 QKV**（`q_dtype==FP16`），CLI 常规模型（`ALL_F32` / 量化权重 + f16 KV）根本不触及该路径，因此**不拿文本 diff 冒充内核验证**；只用它确认新增 env 开关对常规路径无影响 —— `-n 48 --temp 0` 剥离计时行后 **TEXT IDENTICAL**。内核数值由上面的参考扫测直接把关；
- 性能（`tests/bench_mma_prefill_hd.cpp`，CUDA event + 交替 best-of-5 × 3 轮，nh=8/nkv=2、q=kv、causal）：hd=96 **2.60x / 2.11–2.33x / 1.31–1.46x**（q=64/256/1024），hd=128 **2.84x / 2.54–2.62x / 1.57–1.62x**；三轮趋势一致，数值偏差恒 4.88e-4。该 bench **刻意不注册 ctest**（时序噪声不应门禁 CI）。

**默认仍是 opt-in**：按 §0 原则 1，未设 `FORGE_MMA_PREFILL_HD` 时 hd>64 走原 vectorized 路径逐位不变。是否把 hd>64 设为默认，需按原则 4 在真实 FP16 端到端模型上再做交替多轮 A/B 后另行决策（§11 新增决策点 6）。

### 9.11 WP1 阶段 2b-1：批处理回退原因可观测（2026-11-08）

**问题**：`ServerState::batch_request_supported()`（原 `server_state.cpp:512-530`）返回裸 `bool`，七条静默回退条件中 `session_id` / `tools` / 多模态 / KVMem / `--perf-detail` 都是**真实线上请求的常态**。`chat_completion():771` 的 `if (batch_enabled_ && batch_request_supported(req))` 一旦为假就静默走串行路径 —— 没有日志、没有指标，运维无从得知 `FORGE_SERVER_BATCH=1` 实际覆盖了多少请求。M2 的 `test_server_http.py` 只测「ON/OFF 文本一致」，**没有任何用例覆盖回退条件**。按 §0 原则 2/3，先做「零行为改动」的可观测性第一步（2b-1），再逐项放开功能（2b-2/2b-3）。

**实现（仿 M4 `GraphCompatResult`，但用枚举而非裸字符串）**：
- 新建 `include/forge/batch_fallback.h`（**只依赖标准库**）：`BatchFallbackReason` 枚举（7 个原因 + `None` + `Count`）、稳定 token `batch_fallback_reason_name()`（同时用作 `/api/metrics` JSON 键与日志 token）、人类可读 `batch_fallback_reason_detail()`、`BatchSupportFlags` 状态快照、`BatchSupportResult`（`ok` + `reason` + `explicit operator bool()` + 工厂方法）、以及**纯函数** `evaluate_batch_support(flags)`。门控顺序与「首个失败即返回」严格对应原七个 `if`。
- `batch_request_supported()` 改为收集 flags → 调纯函数 → 返回结构化结果。**关键：`:771` 调用点一字未改** —— `explicit operator bool()` 让 `if (batch_enabled_ && ...)` 语义（含短路）完全不变，因此零行为改动是结构性保证，不是靠测试碰巧覆盖。
- **可观测性接线**：`MetricsRegistry::record_batch_decision(batched, reason)` 用 `std::array<std::atomic<uint64_t>, kBatchFallbackReasonCount>` 按原因计数（relaxed atomic，每请求一次）；`MetricsSnapshot::batch_decisions[]` → `snapshot()` 映射 → `reset()` 清零 → `dashboard_server.cpp` 的 `/api/metrics` 新增 `batch` 块（`batched` / `fallback` / `by_reason`，键即稳定 token）。`LOG_INFO` 输出 `[batch] fallback reason=<token> (<detail>) -> legacy serial path`。
- **刻意不复用 `record_rejected()`**：回退是路由决策，不是 429/400/500 —— 复用会污染 `n_rejected` 与 recent-requests 环。计数独立于 `enabled()`（廉价 per-request 诊断，不依赖重型 per-token 指标开关）。日志默认 WARN 级，参数在 `LOG_INFO` 宏内**不求值**（INFO 关闭时零开销），已单测固化。
- **短路语义保留**：batching 关闭时 `batch_request_supported()` 根本不被调用，因此不在 legacy 路径引入任何新副作用；「为何批处理未启用」由 `load()` 既有的 `LOG_WARN` 说明。

**验证**：
- `batch-fallback`（host-only ctest，**66/66**）：穷举 7 类原因 + eligible、门控顺序（逐层剥离验证首因）、`operator bool` 路由真值表、稳定 token、per-reason 计数 / 不一致组合防御 / `reset()`、`snapshot_to_json()` 的 `batch` 键、`LOG_INFO` 默认不求值与 INFO 开启后内容。已加入 PR 必跑白名单（**19 项**）。
- `test_batch_fallback_http.py`（opt-in 端到端，`FORGE_SERVER_MODEL`）：真实 server + `FORGE_LOG_LEVEL=info` 捕获 stderr + dashboard `/api/metrics`，4/4 通过（请求级原因日志与计数、eligible 计入 `batched`、`--perf-detail` 原因、**ON/OFF 文本逐字一致**）。
- **诚实的覆盖边界**：`scheduler_not_ready` / `kv_not_paged` / `tiered_kv_active` 三态在 `load()` 就被挡在启用批处理之前（`FORGE_SERVER_BATCH=1` 要求 paged KV + 无 KVMem + prefix-cache-capable engine），经 HTTP 不可达 —— 由无模型单测穷举，端到端只断言**可触发**的请求级/进程级原因。把不可达原因写进 HTTP 断言会是假测试。
- 全量串行 ctest **78/78**、CI 白名单 **19/19**、既有 `test_server_http.py` 3/3、`metrics` ctest 通过；较广 pytest（排除 2 个既有失败文件）426 passed / 0 failed。
- 既有失败归因（与本次改动无关）：`test_gpu.py` 5 例 CPU/GPU 数值不一致（`fused_attn_f16_decode: unsupported head_dim=16`，CI 本就 `--ignore`）、`test_stage1_api.py::test_default_construction` 断言 `kv_cache_dtype == "q8_0"` 已被 §9.6 的 f16 默认改动过时化。

**2b-1 不改变任何功能**，只把「为什么没走批处理」变成可查询、可计数、可回归的事实。后续 2b-2（逐项放开 session/tools/多模态/KVMem + R1 seq_id 映射）、2b-3（统一两套 `PrefixCache`、按请求分片 `PerfProfiler`、`prefill_ms`/`spec_stats`）仍按 §10.1 逐项独立验收。**2026-11-09 更新**：2b-3 已全部完成；2b-2 的 `session_semantics` / `profiling_active` 两条门控已退役，回退门控 7 → 5 条，本 ctest 由 66/66 收敛为 53/53；tools / 多模态 已于 2026-11-12 / 2026-11-13 接线放开；KVMem tiered 已收口为**设计互斥**（②-b，不与连续批处理同开），见 §10.1。

### 9.12 WP1 阶段 2b-2：session_id + delta_messages 迁进并发路径（2026-11-09，首个切片）

**做了什么（R1 seq_id 映射的「会话装配」部分）**：把 `ServerState::chat_completion_batched()` 改造成能处理 `session_id` / `delta_messages`（与 §9.11 之前的串行路径完全一致的语义）：
- 装配：短 `inference_mutex_` 锁内，按 `reset_session` → `delta_messages` → 全量 `messages` 三分支组装「完整对话」。delta 分支先 `sessions_.find(req.session_id)`，把已存历史回填、在末尾不是 assistant 时插回上轮 assistant 回复（`last_reply`），再追加 delta；并 `it->second.messages = history` 暂存。full 分支 `history = req.messages`。reset 分支只清存储（**不**调 `mem->release`——scheduler 按 `request_id` 持有自己的 KV 序列，session seq_id 与 scheduler 分配器会撞车、会破坏共享 radix 缓存）。
- 落盘：请求结束、仍在 `inference_mutex_` 下，把 `assembled_history` 与 `result.text` 写回 `sessions_[req.session_id]`；附 LRU 上限保护（只删 map 条目、不释放 KV，理由同上），避免无界增长。
- 门控收窄：`batch_request_supported()` 的 `f.session_semantics` 现在只对 `req.reset_session` 为真；`session_id` / `delta_messages` 不再触发回退（此前三条都触发）。

**跨轮前缀复用**：不传入任何 seq_id 给 scheduler——scheduler 的 radix `PrefixCache` 是内容寻址的，多轮请求的完整 prompt 会在上一轮已注册的节点上命中，自动复用前缀 KV。所以「会话映射」在 2b-2 里只做历史装配 + 落盘，R1 的「session→seq_id」命名空间隔离在内容寻址 radix 下并不需要。

**验证**：`batch-fallback` host-only ctest 66/66（门控字段语义未变，纯分类器测试不受影响）；`tests/test_batch_fallback_http.py` 的 `test_fallback_reasons_in_log_and_metrics`（bare `session_id` 现计入 `batched` 而非 `session_semantics` 回退）+ 新增 `test_session_delta_routed_to_batch_path`（delta 确由并发路径服务、`session_semantics==0`、非空响应）。debug 实测确认 delta 分支装配出的历史含全部三轮消息（role/content 打印核对），即装配正确。

**2026-11-09 2b-2 门控收尾更新**：B.2 的统一 `SeqIdAllocator` + 单树已消除上文 :585-586「session seq_id 与 scheduler 分配器会撞车、会破坏共享 radix 缓存」的前提——真实原因是 scheduler 按 `request_id` 管理 KV，并发路径本就没有 session 工作集可释放，故 `mem->release` 不需要。:587 的 `session_semantics` 门控连同 `profiling_active` 已整体退役，`reset_session` / `--perf-detail` 现在都走并发路径；`batch-fallback` 由 66/66 收敛为 53/53，HTTP 用例 4 改 1 增共 9/9。详见 §10.1。

**关键阻塞 —— 已定位并修复（2026-11-09）**：并发多轮（≥3 消息）与串行 `generate` 结果不一致、同 prompt 缓存命中 vs 全新计算不等价、`session_id`/`delta_messages` 走并发后多轮质量反不及串行回退。

- **根因（不在 scheduler，而在 CPU 注意力内核）**：逐位核对证明 radix 前缀复用本身正确——共享前缀页经 `seq_share` 后 KV 与全新计算**逐位一致**，注意力读取路径也正确。真正的缺陷在 `src/operators/cpu/attention.cpp` 的 `flash_attn_prefill_head`（及其 split-KV 兄弟 `flash_attn_prefill_head_partial`）在线 softmax：**一个 KV tile 会同时处理多行 query；当该 tile 内出现「全掩码行 + 有效行」混合时（前缀跳过形状 `q_len < kv_len` 且 `kv_len > BLOCK_KV(64)` 时必然出现——早期 query 位置在最后一个 KV tile 内全被因果掩码），全掩码行的 `KQ` 分数停留在 `-1e30`，而 `P·V` 累加循环只要该 tile 存在任意有效行就照常对**所有**行执行，于是 `-1e30 × V` 被累进这些行的输出累加器，用 `1/(S+1e-30)` 归一化后产出 `±1e30` 量级垃圾，污染了前序 tile 已正确累加的状态。**CUDA 内核不受影响**——它每线程处理单个 query、对整个 KV 做在线 softmax，结构上不存在「tile 内混合全掩码行」，**GPU 多轮路径本来就是对的**。batch 路径在 CPU（`-ngl 0`）下才命中，这正是当初只在 `-ngl 0` 复现的原因。
- **修复**：在线 softmax 中，当某行在该 tile 全掩码（`tile_max == -1e30`）时，在跳过前**将其分数清零**（而非保持 `-1e30`），使 `P·V` 对该行贡献为零；`S`/`M` 不变，归一化不变，全掩码行（无有效 key）仍得 0。两处内核已同步修复。
- **验证**：Llama-3.1-8B-Q2_K 三轮对话，batch + `--paged-kv` 前缀缓存命中，turn 2/3 均稳定输出「Your name is Bob.」，与关闭前缀缓存（全新计算）逐字一致；`q_len < kv_len` 的所有形状现在与串行 `generate` 等价。**新增宿主端回归测试 `gqa-prefill-prefix`（`tests/test_gqa_prefill_prefix.cpp`）**：以 `ops::scaled_dot_product_attention_2d_gqa` 对「前缀跳过」形状（含精确复现的生产形状 `q=35,kv=67,nh=32,nkv=8,hd=128` 及 40 组随机 `q_len<kv_len, kv_len>64` 形状）对拍朴素 FP32 因果参考，`max_abs ≈ 1e-7`（修复前为 `1e27` 量级垃圾）。已纳入 ctest 白名单。

该缺陷影响**所有** CPU 并发多轮请求（session 与否都一样），但此前 `test_batch_on_off_text_identical` 只测单消息 prefill、从未覆盖多轮，因而漏网。修复后 `session_id`/`delta_messages` 多轮路径可放心保持放开，**2b-2 门控无需回退**。

### 9.13 Q4_K KV 量化编码根因与 `fused_q4_k` 端到端闭环（2026-11-11）

**起因**：M5（§9.8）接线的 `FusedQ4_K` 后端要求 **KV 缓存本身为 Q4_K**（不是权重 Q4_K_M）。按用户原始命令「默认 vs `FORGE_ATTN_BACKEND=fused_q4_k`」做真实 Spark2_5 A/B，文本逐字一致、decode 持平（~29 t/s），但插桩证明 **decode 走 `FP32_DECODE`，fused 一次都没被选中** —— 默认 KV 为 f16，能力守卫按设计静默忽略不 capable 的 override → **假绿**。

**为让 fused 生效而逐层暴露的三个既有缺陷**：

1. **量化器与解码器编码不配对（根因）**：`launch_quantize_q4_k_matrix`（`cuda_quant.cu`）与 `quantize_q4_k_cpu`（`kv_cache.cpp`）写的是简化编码 —— `+8.5` 零点、`sc=1/m=0/dmin=0`、`qs` 按 `i/i+128` 交织；而**所有** Q4_K 解码器（`dequantize_q4_k_row` 供 GGUF 权重、CUDA `dequant_q4_k_matrix`、CPU `dequantize_q4_k_cpu`、fused 内核）都按标准 GGUF `block_q4_K` 读 `d*sc*q - dmin*m` + 64 组交织 → 解出 `x + 8.5d` 的巨大直流偏移。真实模型输出乱码 `vero yor yor...`，且 AUTO / forced fused / forced `fp32_materialize` 三路**一致乱码**（ring 层物化与非 ring 层 fused 是两条独立解码路径，共同点只有写入侧字节）。**不能改解码器**（GGUF 权重共用，改了会炸 Q4_K 模型本身），只能修量化器。
2. **旧测试为何全绿**：`q4k-decode-poc` / `attention-backends` 都用**同一份量化字节的反量化结果**当参考，只验证「fused == materialize」；量化器与解码器一起错也能自洽。缺一个**独立 FP32 golden**。
3. **spark2_5 `--kv-cache-dtype` 完全失效**：`Spark25Engine::init_kv_cache` 重写基类且调 `init_per_layer` 不传 `kv_cache_type_config`，默认 `{}`=FP32，显式 flag 被忽略；而 paged 分支委托基类却生效 —— 两条路径不一致。另非 FP32 KV 下 SWA ring 层物化前缺 `dequantize_layer()`，`get_key_filled()` 返回空指针直接 SIGSEGV。

**修复**：
- 两个量化器改为产出严格标准 `block_q4_K`（`d=(max+offset)/15`、`dmin=offset=max(0,-min)`、`q=clamp(round((x+offset)/d),0,15)`、`sc=m=1` 标准 6-bit 打包、qs 按 64 组交织、用 fp16 舍入后的 `d/dmin` 量化以与解码器逐位对齐）。**解码器一行未动**。这是「整块单 scale」的合法标准编码，不做 llama.cpp `make_qkx2_quants` 的逐子块 RMSE 优化（见 §10.1 后续项）。
- spark2_5 `init_per_layer` 传 `kv_cache_type_config_`、ring 层物化前补 `dequantize_layer()`。**默认行为决策：对齐全局默认 f16** —— 隐式 FP32 是该 bug 的意外产物而非设计、f16 省一半 KV 显存、单一路径与基类一致；`--kv-cache-dtype fp32` 是现成的旧行为回退。实测默认(f16) 与 `--cuda-graph` 图路径**逐字一致**，与显式 fp32 是既有的 1-ulp 贪心分叉（两条均为合理文本，非乱码）。
- 新增 env 门控诊断 `FORGE_ATTN_DEBUG`（打印实际选中的 path / KV dtype，默认零开销），作为长期防「forced override 假绿」的可观测性。

**验证**：
- 新增 ctest `q4k-quant-abs`（34/34）：**独立实现**的 GGUF `block_q4_K` 解码器（不复用 Forge 任何解码器）+ 独立 FP32 golden，6 组数据（混合/全正/全负/outlier/全零/小量级）覆盖 CUDA/CPU 编码器、生产反量化、`dequantize_row`、端到端 fused attention；含**判别力自检**（喂旧 `+8.5` 编码必须被拒绝）。修复后 DC 偏移 ~1e-3（旧编码 +2.28）、端到端加权偏差 6.8%（4-bit 固有误差）、CUDA/CPU 字节完全一致。
- 真实 Spark-X2.6-4B-Q4_K_M `-n 96 --temp 0` 交替 2 轮：AUTO 与 forced `fused_q4_k` 均 `CUDA_FUSED_Q4_K_DECODE`、forced `fp32_materialize` 为 `CUDA_FP32_DECODE`；三者文本逐字一致（fused 与物化数值等价），4 次运行全一致，decode 28.4–29.4 t/s（噪声内）。默认 f16 KV 下 override 仍被守卫忽略走 `CUDA_FUSED_F16_DECODE`，无回归。
- 注意 spark2_5 仅 5/36 个非 ring 层走能力表，31 个 SWA ring 层必须物化（fused 内核不旋转），故 fused 的 decode 提速在噪声内 —— 架构约束，非回归。

**方法论沉淀**：量化/编码类验收必须区分「**自洽**」与「**绝对正确**」—— 同字节往返、fused==materialize 都属前者；只有独立 golden 能抓到「编码器和解码器一起错」。此结论补强 §11 决策点 4 的双重门槛。

### 9.14 fp16 subnormal 既有失败修复（2026-11-11）

**症状**：全量 ctest 长期有 1 项 `paged-kv-numerics` 失败（228/232，4 个 `f16 writer: device bytes == CPU bytes for a head-sized row`）。经 `git stash` 精确还原到接手前状态复现同样失败，确认与当时的 Q4_K 改动无关。

**根因**：`kv_cache.cpp` 的 CPU **标量** `fp32_to_fp16()` / `fp16_to_fp32()` 各有 subnormal 分支 off-by-one —— 编码 `shift = 28+e`（正确 `-e-1`）使每个 `|x| < 2^-14` 编码成 **2 倍**，解码指数 `127+e-14`（正确 `113-shift`）使每个 subnormal 解出 **一半**。两者互为镜像，CPU 内部「写→读」自洽掩盖了 bug；device writer 用 `__float2half`（正确）于是字节不等。`USE_AVX2` 只挂部分 target，`forge_infer`（拥有 `KVCache`）未定义 → 走标量路径；F16C SIMD 路径由硬件保证正确（独立 `-mavx2 -mf16c` 验证 0 mismatch）。仅当 RNG 数据恰好落进 subnormal 区间才暴露，故 3 组几何里只有 `hd=128 nkv=16` 触发。

**修复**：两处对称修正（编码 `m = mant24 >> (-e-1)` RNE、边界扩到 `e=-25` 让半个最小 subnormal 正确舍入、`m==0x400` 天然是最小正规数编码无需特判；解码归一化后指数 `113-shift`）。

**验证**：`paged-kv-numerics` 228/232 → **232/232**；新增 ctest `f16-subnormal`（42/42，纯 CPU 无 GPU）：20 个边界 case 的独立 IEEE-754 golden（Python `struct.pack('<e')` 校准）、独立 `golden_decode()` 精确比对、**全部 1023 个 subnormal 编码逐位往返**、有符号反对称性；判别力自检（临时还原旧算法）下 13 项失败 + 1023/1023 全错。全量 ctest **72/73 → 74/74**。已加入 PR host-only 白名单（21→22）。

### 9.15 paged `Q4_K` 直索引 decode 闭环（2026-11-12）

**目标**：把 §9.13 已打通的 contiguous `FUSED_Q4_K_DECODE` 的对称能力补到 **paged** 路径——让 paged Q4_K KV 缓存不再经 `read_window_device` 物化成 FP32 窗口，而是由专用 paged Q4_K decode 内核直索引页表解码。

**实现（与 `FusedQ4_K` 严格对称）**：
- `cuda_paged_kv.cu` 新增 `launch_paged_flash_attention_gqa_decode_q4_k`（单序列）与 `launch_paged_flash_attention_gqa_decode_rows_q4_k`（行批），门控 `head_dim==256`；新增设备 `quantize_row_q4_k`（必须逐字节匹配 `quantize_q4_k_matrix_kernel`，头部注释明示同编码约束）+ `RowFnQ4_K`，并在两处 scatter 分发补 `type_k==type_v==Q4_K` 分支。
- `kv_storage.cpp` `read_window_device` 扩 Q4_K：`k_q4k/v_q4k` 命中时调 `launch_dequant_q4_k_matrix` 直解（这条是 paged Q4_K 在**非 256 对齐 head_dim** 时的物化 fallback，保证逐位正确）。
- `attention_backend.cpp`：`PagedQ4_K` 加入能力表（gate = `paged && K/V 均 Q4_K && head_dim==256`，与 `FusedQ4_K` 同一 256-对齐约束）；`choose_attention_backend` 在 paged 分支加 `PagedQ4_K`；`backend_to_path` 映射 decode→`CUDA_PAGED_Q4_K_DECODE`、prefill→`CUDA_FP32_PREFILL`（无 paged Q4_K prefill 内核，回退物化）。
- `attention_executor.cpp` 加 `CUDA_PAGED_Q4_K_DECODE` case（调 `launch_paged_flash_attention_gqa_decode_q4_k`，非 CUDA 构建回退物化）；`paged_decode_batch.cpp` 加 Q4_K 白名单 + `FORGE_PAGED_DECODE_ROWS` 行批分发。

**对齐约束（关键，决定验证模型选型）**：Q4_K 的 256 元素超级块只在 `head_dim` 为 256 倍数时与每个 kv-head 边界对齐；`head_dim<256` 时连续 store 把两个 kv-head 塞进一个超级块，fused/paged 内核会错位。`FusedQ4_K` 与 `PagedQ4_K` 因此都**门控到 `head_dim==256`**。

**端到端选型教训（重要）**：此前 Spark-X2.6-4B（`forge-inspect` 实测 `hidden_size=2560 / heads=16` → **`head_dim=160`**、kv_dim=640）的真实模型 A/B 走 paged Q4_K 时，**内核根本没被选中**——`PagedQ4_K` 因 `head_dim!=256` 被守卫拒绝，A（连续）与 B（paged）都回落到 `CUDA_FP32_DECODE`（均经 `launch_dequant_q4_k_matrix`，字节与内核同）；观察到的 A≠B 发散是 1-ulp 布局噪声 / 测量假象，**不是 feature bug**。要真验证 paged Q4_K 内核，必须用 **head_dim==256** 的模型（Spark-X2.5：`head_dim=256`、`num_kv_heads=4` → kv_dim=1024=4×256，对齐），而 Spark-X2.6（hd160）只能验证「paged 物化 fallback」路径。

**验证（全部绿）**：
- `test_paged_q4_k_decode`：paged 内核 == contiguous `FUSED_Q4_K_DECODE`，**0.00e+00**（bit-identical），几何 `{4,8,64}/{1,8,64}/{4,4,128}`，hd256。
- `test_paged_q4_k_write_matches_contig`：paged `launch_kv_scatter`（→ `quantize_row_q4_k`）== contiguous `launch_quantize_q4_k_matrix`，**字节 diffs=0**，覆盖 **hd256（6912B）与 hd160（6912B，kv_dim=640 含尾部非整超级块）**——证明非 256 对齐 dim 下写入也逐字节一致。
- `test_attention_backend_selector`：PagedQ4_K 能力守卫（hd256 capable、hd128 不 capable、连续不 capable）回归通过。
- 关联 ctest 11/11 全过（`attention-backends` 627/627、`attn-backend-selector` 87、`attn-backend-parity`、`paged-kv-numerics`、`mixed-attn`、`q4-0-encoding`、`kv-quant-segment`、`kv-sizing`、`kv-offload`、`attn-rot`、`dequant-reference`）。

**端到端真实模型 A/B（2026-11-12，已闭环）**：`Sharp-Spark-X2.5-4B-Q6_K_XL.gguf`（arch=spark2_5，**`head_dim=256` 经引擎源码 `cfg.head_dim` 证实**，kv_dim=1024=4×256 对齐）跑 `The capital of France is` / `-n 64 --temp 0 -c 512 --kv-cache-dtype q4_k -ngl 99`（**不加 `--cuda-graph`**，走命令式 `AttentionExecutor` 路径，正是 `PagedQ4_K` 所在）。
- **A（连续，无 `--paged-kv`）**：非 ring 层 → `CUDA_FUSED_Q4_K_DECODE`（debug 打印 layer 3/7/11/15/19/23/27/31），ring(SWA) 层 → 物化（连续路径 ring buffer 旋转，fused 内核不旋转，故必须物化，与 §0 既有结论一致）。
- **B（paged，`--paged-kv`）**：**全部 36 层 → `CUDA_PAGED_Q4_K_DECODE`**（debug 前 8 层全为 paged_q4_k；paged 存储的 SWA 由页驱逐而非物理旋转处理，故 ring 层也能直索引 paged Q4_K 内核，与连续路径的 ring 物化不同）。
- **结果**：两路 `EXIT=0`，抽取生成区段（Startup total 行之后、计时行之前）`diff` **为空 → 78 字节逐字一致**（`\n Paris.\nující` + 相同后缀换行）。证明 paged Q4_K 解码内核端到端正确：既与连续 fused Q4_K 内核逐位等价（非 ring 层），又与 ring 层物化路径产出一致（paged 存储经页驱逐 + `launch_dequant_q4_k_matrix` 与连续物化同一反量化内核）。`FORGE_ATTN_DEBUG` 路由打印（attn_executor.cpp:723，仅前 8 层、seq_len==1）是验收该路由的可靠观测点。

---

## 10. 执行顺序与里程碑

| 里程碑 | 内容 | 预估 | Exit criteria |
|---|---|---|---|
| M0（已完成） | WP0：CI 开 host-only ctest + 两个 A/B 脚本 | 0.5–1 人日 | PR 上 ctest 稳定通过；A/B 脚本能判定 IDENTICAL |
| M1（已完成） | WP1 阶段 0/1：共享 context + per-request 契约（`max_num_seqs=1`） | 2–3 人日 | 已达成：单请求逐 token 一致、用例 1/2/3 通过、完整 ctest 72/72 |
| M2（已完成） | WP1 阶段 2：共享调度线程 + per-request 队列 + SSE/abort | 4–6 人日 | 已达成：4 并发 SSE 与基线逐字一致、ON/OFF 文本一致、断开可恢复；HTTP 用例 3/3 |
| M3（已完成） | WP1 阶段 3 + 优化 1/2：批量图档位稳定化与可观测 | 2–3 人日 | 已达成：host 单测 + GPU `flat`/`1` 逐字一致、一次性预留、`over_cap=0`、ctest 73/73；M3b 完成 LRU 硬上限与 nightly 占位 |
| M4（**已完成**） | WP4 低成本项：拒因可诊断 + kit 模板化 | 3–5 人日 | **已达成**（2026-11-07）：`is_compatible` 改返回结构化 `GraphCompatResult`（首个坏节点 + 拒因 + 带层号 `L{layer}:` 节点名）；kit 新增 `CaptureCapability` / `query_layer_capture_capability()` / `emit_decode_layer()` 全层模板 + `DecodeLayerHooks`；**旧 `FORGE_KIT_LAYER=1` opt-in 门控已删，改为 `FORGE_NO_KIT_LAYER=1` 全局回退、kit 默认 ON，llama/lfm2/lfm3/spark25/qwen35 全架构默认接入**，逐架构 A/B 文本逐位一致。`graph-fp16/bf16/attn/e2e` 全过；`FORGE_GRAPH_DEBUG` 下每层未捕获原因可诊断 |
| M5（**已完成**） | WP3：caps 表统一 + `FORGE_ATTN_BACKEND` 抽象 + 多后端验证层 | 3–5 人日 | **已达成（2026-11-08）**：`attention_backend.{h,cpp}` 实现 `CudaAttnBackend` 枚举 + 能力表 + `choose_attention_backend()` + `FORGE_ATTN_BACKEND` 覆盖 + `backend_to_path()` + `graph_attention_capture_capable()`；`choose_attention_path()` 的 GQA-FP32-q KV 选择块已委托给该表（sinks/CPU/non-GQA/FP16/BF16-q 结构判断保留），`query_layer_capture_capability()` 也已委托 —— 图侧捕获门控与命令侧选择共享同一份 caps 真相源。**验证层补齐**：`attn-backend-selector`（能力表 + 逐枚举等价护栏 + 图侧门控守卫）、`attention-backends`（CPU FP32 参考扫测）、`attention-oracle`（FlashInfer 外部 oracle + `gen_oracle.py` 自检回退，549/549、0 CUDA-ERR）。attn/graph ctest 全过、全量 76 项仅 1 个已知 flake。详见 §9.8。**剩余不属于 M5**：`Q4_K`（K-quant）直索引扩面（paged 非对称 f16/q4_0/q8_0 已由 `PagedMixed` 顺带完成）、ring 路径入表、新后端扩面（见 §10.1 WP3）；MMA prefill 扩面已由 M8 单独完成（§9.10） |
| M6（**已完成**） | WP2：manifest 收编 + 加载侧格式转换 | 3–5 人日 | **已达成（2026-11-12）**：前置重构完成（`kernel_selector.cpp:69` 现为 `mmq_dispatch_size`，`idx >= 20` 截断已消除）；加载侧 `requant_tensor` 覆盖 Q2_K/Q3_K/Q4_K/Q5_K/Q6_K 目标、`dtype-contract` 通过、三个 K-type 编码器布局 bug 已修；**§9.2 用例 5 `quant-format-gemv-parity` 已落地**（host-only，219/219，独立 FP32 golden + GEMV/prefill 双路径 + 判别力自检）。新格式可加载且计算路径数值对齐，M6 关闭（FP8/FP4 属 M7 可选项，不在此里程碑） |
| M8（**已完成**） | WP3 优化项 3：MMA prefill 扩到 hd 96/128 | 1–2 人日 | **已达成（2026-11-08，§9.10）**：先建 `mma-prefill-ref` prefill 参考网（默认 207/207、扩展 225/225），再 env opt-in 扩面并修复两个既有内核 bug；默认逐位不变、全量 ctest 77/77、文本 IDENTICAL、性能 hd=96 1.31–2.60x / hd=128 1.57–2.86x（3 轮交替）。**默认开关是否切换见 §11 决策点 6** |
| M9（**已完成**） | WP1 阶段 2b-1：批处理回退原因可观测 | 0.5–1 人日 | **已达成（2026-11-08，§9.11）**：七条门控结构化（枚举 + 稳定 token + 原因串）、`/api/metrics` 按原因计数、INFO 日志；零行为改动（唯一调用点一字未改）。`batch-fallback` 66/66 + 端到端 HTTP 4/4（ON/OFF 文本逐字一致）；全量 ctest 78/78、CI 白名单 19/19 |
| M7（可选，**部分完成**） | WP4 方案 B 按层降级 / WP2 FP8 block-wise / 新后端扩面（MMA/FP8/FP4） | 各 5–10 人日 | WP4 方案 B 已实施（2026-11-10，`execute_range` + `compute_capture_segments` + 拓扑缓存修复），默认 OFF、spark25 q4_0 无回归；其余（WP2 FP8 block-wise / 新后端扩面）未启动，单独立项逐项 A/B。注意 MMA prefill 扩面已由 M8 完成，不再属于 M7 |

依赖关系：`M0 → M1 → M2 → M3`；`M4/M5/M6` 可在 M0 之后并行（**M4、M5、M6、M8 均已完成**）；M7 各自独立评估。M8 的前置是 M5 验证层（但新建了独立的 prefill 参考网，见 §9.10）；M9 紧接 M2，是 2b-2/2b-3 的可观测性前置。

### 10.1 未完成清单（2026-11-11 代码核实）

按 WP 分组，`[ ]` = 未启动 / 未完成，`[~]` = 部分完成，`[x]` = 已达成（或已决策不做）；§9.2 用例 5/6 在多个 WP 下重复出现是因其分别服务不同工作包：

**WP0（测试与 CI）—— GPU CI 防回归网已按 §9.9 落地两层**
- `[x]` **PR 层（已生效、无需 GPU runner）**：72 个 golden 版本化到 `tests/oracle/golden/`；`tests/oracle/verify_oracle_golden.py` 纯 numpy 校验 `o_ref` 与独立 CPU FP32 参考一致 + 文件齐全；`.github/workflows/build.yml` 新增 `attention-oracle-golden` job 每 PR 必跑。堵死 §9.8 的坏 golden 静默回归。
- `[x]` **nightly 层（代码就位）**：独立 `.github/workflows/gpu-nightly.yml` 带真正的 `schedule:` + `workflow_dispatch`；删除 `build.yml` 里无触发器、`if: false` 的死占位 `nightly-gpu-batch-graph`。`gpu-ctest` job 含 GPU 预检、单次 CUDA 构建、golden stage + 二次校验、**显式 oracle replay 并断言不出现 `SKIP`**（C++ 测试无 golden 时返回 0 属假绿）、全量 ctest（新 GPU 测试自动覆盖）、`--rerun-failed` 处理已知 flake、可选 M3b A/B、失败日志上传。
- `[ ]` **仅剩一次性运维**：注册 `[self-hosted, gpu]` runner + 设 `FORGE_GPU_NIGHTLY_ENABLED=1`（默认关闭时 job skipped 而非排队，无 GPU runner 的仓库不会变红/挂起）；`workflow_dispatch` 可在 runner 就绪后立即验收。可用 `FORGE_GPU_CUDA_ARCH` / `FORGE_M3_MODEL` 覆盖架构与 M3b 模型。启用步骤写在 `gpu-nightly.yml` 文件头。
- `[x]` §9.2 用例 5 `test_quant_format_gemv_parity` **已随 M6 完成（2026-11-12）**：ctest `quant-format-gemv-parity`，host-only 219/219，已加入 PR host-only 白名单（24→25 项）；`[x]` 用例 6 `test_attention_backend_selector_parity` 已随 M5 完成（host-only，驱动真实 `choose_attention_path` 跑 legacy KV 矩阵断言逐枚举一致 + 能力表回归）。
- `[x]` 已达成：本机 `FORGE_BUILD_CROSS_TESTS=OFF` 下 78 个 ctest / 78 全绿（host-only 白名单 26 项，M8 新增 `mma-prefill-ref`、2b-1 新增 `batch-fallback`、2b-3 新增 `prefix-cache-seq-collision`、WP2 新增 `q2k-q3k-requant` 与 `q5k-q6k-quant-abs`）、两个 A/B 脚本、HTTP 并发 SSE 用例、M5 三个后端验证测试、GPU CI 两层、2b-1 端到端回退可观测用例。
- `[x]` **2026-11-11 新增两张绝对精度防回归网（§9.13 / §9.14）**：`q4k-quant-abs`（CUDA-only，独立 GGUF 解码器 + 独立 FP32 golden + 判别力自检，34/34，归 GPU nightly 全量覆盖）、`f16-subnormal`（纯 CPU 无模型、1023 个 subnormal 编码逐位往返、42/42，**已加入 PR host-only 白名单，21→22 项**）。两者都针对「测试自洽但全错」的假绿：前者抓量化器/解码器一起错，后者抓 CPU 标量 fp16 subnormal 的编解码互为镜像错误。`paged-kv-numerics` 由 228/232 既有失败转 232/232；本机全量 ctest **74/74**。

**WP1（连续批处理）**
- `[x]` **阶段 2b-1（已完成，§9.11）**：批处理回退原因可观测。七条门控改为结构化结果（枚举 + 稳定 token + 原因串），接入 `/api/metrics` 按原因计数与 `FORGE_LOG_LEVEL=info` 日志；`batch-fallback` host-only ctest 66/66（穷举 7 类；**2026-11-09 2b-2 退役两条门控后收敛为 53/53 / 穷举 5 类**）+ 端到端 HTTP 4/4（含 ON/OFF 文本逐字一致）。**零行为改动**：唯一调用点靠 `explicit operator bool` 保持一字未改。
- `[~]` 阶段 2b-2（首个切片 + 门控收尾完成，2026-11-09）：**① 首个切片**——`session_id` + `delta_messages` 已迁进并发路径（R1 seq_id 映射的「历史装配 + 落盘」部分）：`chat_completion_batched()` 按与串行路径一致的语义装配多轮历史并在请求结束时落盘；**多轮一致性缺陷**（CPU 注意力 prefill 内核在「前缀跳过」形状下把 `-1e30` 漏进 `P·V`、产出 `1e30` 量级垃圾）已定位并修复（§9.12），回归测试 `gqa-prefill-prefix` 纳入 ctest。**② 门控收尾（本轮）**——退役两条已失去前提的 gate：`session_semantics`（`reset_session`）与 `profiling_active`（`--perf-detail` / `--dashboard-ops`）。前者当初的理由「session seq_id 与 scheduler 分配器会撞车、会破坏共享 radix 缓存」已被 **B.2 的统一 `SeqIdAllocator` + 单树**彻底消除，且并发路径本就只清 history（scheduler 按 request_id 管理 KV，没有 session 工作集要释放）；后者经核实：批量 forward 的 layer 循环已用 `SET_PERF_CONTEXT(item.seq_id, ...)` 打上 **R5** per-request 标签（`transformer_engine.cpp:960`，prefill/decode 均覆盖），本轮给 `chat_completion_batched()` 补上 `reset_for_request()` / `request_summary()` / `scope->set_operators()` / `--perf-detail` top-operators 报告后即可安全放开。`BatchFallbackReason` 由 7 条收敛为 **3 条**可触发回退（`scheduler_not_ready` / `kv_not_paged` / `tiered_kv_active`，加 `None`）；`vision_active` 在 ②-a（2026-11-13）随多模态批处理路径接线而退役——`/api/metrics` 的 `by_reason` 遍历枚举动态生成、前端 0 硬编码依赖，故退役 token 直接移除而非留恒 0 key。**③ 功能接线（部分完成，2026-11-12）**：`tools_requested` 已接线——退役该门控（枚举 / metrics token 一并移除，与 2b-1 退役 `session_semantics` / `profiling_active` 同一处理），`chat_completion_batched()` 补齐工具目录注入（`inject_tools` / jinja `tools_json`）、`AgentPipeline::finalize` 产出 `tool_calls`、`finish_reason` 由串行与并发共用的 `chat_finish_reason`（`include/forge/chat_tools_tail.h`，tool_calls 优先于 stop/length）归一化、session 落盘 `last_reply_tool_calls`；SSE 层在 `tools_stream` 已丢弃 raw delta、只在最终 chunk 输出 `tool_calls`，故不重复。`test_batch_fallback_http.py` 新增 `test_tools_served_by_batch_path`（batched 上升、退役 token 消失、ON/OFF 文本与 tool_calls 逐字一致，host-only `chat-tools-tail` 穷举 finish_reason 真值表 + 判别力自检），`batch-fallback` 由 **53/53** 同步收敛（首因顺序去掉 tools 档）。`has_vision` 已于 **②-a（2026-11-13）接线放开**（多模态 batch 路径：`SubmitOptions::input_embeddings` + 调度器 per-chunk 切片 + 引擎 `from_embedding` 消费，原 `vision_active` 门控退役，见上方 2b-1 行）；`tiered_kv_active` 已收口为**设计互斥（②-b，2026-11-13）**：KVMem working set 是单会话 policy 对象，与连续批处理根本冲突，明确写「设计上互斥」而非待放开——`start_batch_driver()` 仍要求 `!tiered_kv_active()`（KVMem 下批驱动不启动）、`try_acquire_slot()` 在 KVMem 下把 `cap` 钉为 1、回退原因 `TieredKvActive` 保留为活跃 gate（仍计入 `by_reason` 与 INFO 日志，用于可观测）；`--kvmem` 与 `FORGE_SERVER_BATCH=1` 同设时 `load()` 明确 WARN「互斥设计、批驱动不启动、请求走串行」，CLI help 亦标注。两者均不再列为待放开项。**验证**：`batch-fallback` 穷举单测 66/66 → **48/48**（首因顺序同步收敛）；`tests/test_batch_fallback_http.py` 更新为「无请求级门控」断言 + 新增 `test_tools_served_by_batch_path`，HTTP **7/7**（batched 上升、退役 token 消失、ON/OFF 文本与 tool_calls 逐字一致）；全量 ctest **78/78**。
- `[x]` **②-b（已收口，2026-11-13）：分层 KV（`--kvmem` tiered）与连续批处理互斥——设计决策，非待办**。KVMem working set 是单会话 policy 对象（`logical_hist_` / 段表 / `archived_chunks_` 非 per-seq、类自身标注「一次一个会话」），与并发根本冲突，无法靠摘门控解除。三道闸门保留并明确语义：`start_batch_driver()` 要求 `!tiered_kv_active()`（KVMem 下批驱动不启动）、`try_acquire_slot()` 在 KVMem 下把准入 `cap` 钉为 1、`BatchFallbackReason::TieredKvActive` 作为活跃回退原因保留（仍计入 `/api/metrics` 的 `by_reason` 与 INFO 日志，用于可观测）。`--kvmem` 与 `FORGE_SERVER_BATCH=1` 同设时 `load()` 明确 WARN「互斥设计、批驱动不启动、请求走串行」（修复了此前「paged KV without KVMem」的误导文案），CLI help 亦标注。这与决策点 1（contiguous 与批处理互斥、回退串行）同一处置哲学：`--kvmem` 走原串行 `Generator` 路径，批处理仅服务 paged 路径。代码层面零行为变化（只是把「待放开」明确为「设计互斥」+ 修正误导日志/help），无新增回归风险。
- `[x]` 阶段 2b-3（R7 + R5 + 单树统一全部完成，2026-11-09）：R7 把 `prefill_ms` / `decode_ms` / `spec_stats` 从调度器真实回填进并发结果（此前 `prefill_ms=0`、`decode_ms=整请求墙钟`）；R5 在 `PerfProfiler` 按 `PerfContext.request_id` 分桶（`record()` / `flush_deferred()` 路由 + `reset_for_request()` / `request_summary()`），串行 `generator.cpp` 既有 `SET_PERF_CONTEXT(request_id)` 自动受益。双份 `PrefixCache` 的统一见下条 `[x]`。
- `[x]` 统一服务端与 scheduler 的两套 `PrefixCache`（**B.1 最小修复 + B.2 单树强统一均已完成，2026-11-09**）：**根因**——服务端与 scheduler 各持一个 `forge::PrefixCache`，二者共享同一个 `KVStorage`（M1 让 scheduler 复用 server 的 `ctx_/engine/kv_memory()`）。B.1 前二者都从 `1e6` 起分配 cache seq（H1 跨实例 KV 串扰）；session 工作集 seq（默认 0、命名 `1+next_session_seq_++` 无界）与 scheduler `request_id`（从 0 起无界）同喂一个 storage seq 空间（H4 双占）。B.1 修法：`PrefixCache` 加 `cache_seq_base` 构造参数 + `SERVER_/SCHEDULER_CACHE_SEQ_BASE=1e9/2e9`、`RequestScheduler::kRequestIdBase=1000`；新增 host-only 撞车测试先红后绿证明 H1/H4 存在并修复。**B.2 强统一**：① **单树**——`ServerState` 持有唯一的 `PrefixCache`，`start_batch_driver()` 经新增构造参数把引用注入 `RequestScheduler`（`nullptr` 时 scheduler 自建私有树，保持 Python/独立用法兼容）；serial 与 batched 请求共享前缀，统计口径统一。② **统一 seq 分配器**——`KVStorage` 新增 `SeqIdAllocator`（单调 `int64_t` 计数 + live free-list，id 0 保留给 CLI / 默认会话），cache-node owner / session / request seq 全部从它取号，**彻底取消「数值区间」假设**：同时活跃的任意两个 seq 永不相等 → H2（`seq_matched_` 以 dst_seq 为键，旧的无界 session 计数器约 1000 个会话后撞上 request_id，`release_prefix` 误删对方 ref_count）与 H3（request_id 长尾漂进 cache seq 区间）从根上消失；溢出时显式抛错而非静默串扰。③ 顺带修掉 `PrefixCache::clear()` 把计数器硬编码重置回 1e6 的隐患（scheduler `reset()` 可达）、共享树时 `reset()` 不再清空 server 前缀、共享树时跳过 scheduler 的 env 默认配置（避免覆盖 server 的 CLI flags）、`drop_session`/`reset_session` 补 `release_prefix` 销账。④ **修复 B.1 引入的 contiguous 回归**：`kRequestIdBase=1000` 会触发 `ContiguousKVStorage::seq_share` 的 `seq_id < max_seqs()` 硬上界、使 `preserve_prefix_cache` 被拒；现恢复 contiguous 从 0 起的小 id 计数器，仅 paged 走统一分配器。**验证**：`tests/test_prefix_cache_seq_collision.cpp` 重写为 B.2 验收（分配器唯一性/H3 3000 次交替、单树双向前缀共享、H2 dst_seq 账本隔离、`clear()` 不重置 id）30/30；全量串行 ctest **80/80**；Python `test_prefix_cache`/`test_scheduler_m1`/`test_multilevel_kv` 25/25；HTTP `test_batch_fallback_http`+`test_server_http` 8/8（ON/OFF 文本逐字一致、session 路由并发路径）；全量构建 0 error。测试已加入 PR host-only 白名单（**20 项**）。
- `[x]` 按请求分片的 `PerfProfiler`（R5）+ 结果字段 `prefill_ms` / `spec_stats`（R7）：均已完成（2026-11-09，见上条 2b-3）。
- `[x]` **调度策略（已完成，2026-11-09；默认 opt-in 关闭）**：① **LPM**——`PrefixCache::match_len()` 新增零副作用纯查询（复用 `lookup_deepest`，不 `seq_share`、不动 `hits_/misses_/ref_count/clock_/seq_matched_`、不阻塞），`waiting_queue_` 由 `std::queue` 改 `std::deque` 以便 `schedule()` 扫描候选并按最长共享前缀选优；严格 `>` 保平局 FIFO、跳过非 `Waiting`/stale id。B.2 的单树让 serial 与 batched 路径注册的前缀在同一棵树里可见，LPM 才真正吃得到收益。② **单步 prefill token 预算**——`step()` 对全体 Prefilling 累计截断 `len`，Decoding 每步 1 token 不受限；每个 Prefilling 请求仍至少推进 1 token（保 `batch.items`/`sample_flags` 索引对齐、防饥饿），故为软上限 `≤ budget + 并发 Prefilling 数`。③ **开关**——`FORGE_SCHED_LPM` / `FORGE_SCHED_PREFILL_BUDGET` env 在 `init_from_context()` 播种，另有实例级 setter 与 Python `lpm_enabled` / `prefill_step_budget` 属性。**默认全 OFF**，这是关键安全网：`test_chunked_prefill.py` 的 `prefill_chunks_issued == 13/0/1`、`test_scheduler_m1.py` 的 step×2 同批 prefill、`test_prefix_cache.py` 的 `hits == 0` 等精确数值/时序断言在默认下逐位不变，按 §0 原则 1/4 待真实负载交替多轮 A/B 后再议切默认。④ **顺带修既有 bug**——缓存命中 + 多 chunk 时 `prefill_done += tokens.size()` 会把下一步 `begin` 拉回 `prefix_len` 重复 forward；改为绝对进度 `item.start_pos + tokens.size()`（无缓存命中时与旧累加逐位等价）。**验证**：`tests/test_prefix_cache_seq_collision.cpp` 新增 `[E]` 段（`match_len` 页对齐匹配 + 零副作用 11 项）；新增 `tests/test_scheduler_policy.py` 6/6（默认 OFF、env 种子、LPM 改序、预算上限、不饥饿/解码持续推进）；全量构建 0 error、全量串行 ctest **80/80**、较广 pytest **432 passed / 13 skipped / 0 failed**、HTTP **9/9**。`try_swap_out()` 整序列换出仍保留（未改，非本项范围）。⑤ **接入上限解耦（2026-11-10）**——实测发现 `forge-server` 的 429 准入上限（`try_acquire_slot` 的 `cap=max_inflight`）原本与 scheduler 活跃上限 `max_num_seqs`（同样 `=max_inflight`）**耦合**，系统内并发总数被卡死在 `max_num_seqs`，slot 释放时 waiting 积压最多剩 1 个，**LPM「从等待队列挑最长前缀」的排序选择实际无法触发（server 路径下中性化）**。现解耦：`admission_cap = max_num_seqs + backlog`，`backlog` 默认 0（历史「溢出即 429」行为逐位不变，零默认影响）；`FORGE_SCHED_LPM=1` 时默认 `=max_num_seqs`（积压深达活跃窗口）使 LPM 有候选可挑；`FORGE_SCHED_BACKLOG` 可显式覆盖（新增 env，见 §B）。**spark25 实测**（`max_inflight=4`）：LPM=OFF 溢 4 拒、LPM=ON 0 拒（积压形成，LPM 现在能从积压挑最长前缀）；但在「4 冷全 prefill 主导」的小模型负载下，同一准入（cap=8）LPM vs FIFO 积压墙时基本持平（≈4% 噪声内，~14.8s vs ~15.4s），排序对吞吐/TTFT 无可见收益——翻 LPM 默认**仍不具吞吐依据**，保持 opt-in。另注：并发 greedy 因批处理浮点归约顺序不可逐位复现，决策点 7 验收须用「N-token / 文本一致性容忍」而非字节级一致。⑥ **prefill 预算 A/B（2026-11-10，未达可校准结论）**——长 prefill+decode 混合负载（3×~660tok + 3×短，6 并发，`max_inflight=6`）：测 OFF / B=512 / B=256 的 TTFT。结果**无法干净校准**，主因有二：① **batch 路径并发吞吐塌陷**——短请求 24-token 解码 TTFT 高达 ~12s（4B 本应 <1s），并发下 ≈1 tok/s/请求的量级，预算的边际收益被该主导项完全淹没；② **预存偶发挂起/丢请求**——B=256 那次墙时 166s（卡死）、多个配置出现 200-OK 但无内容 delta 的丢请求，污染测量。次因：单请求 prefill 已被 `prefill_chunk_size` 默认分块到 256 tok/步（`request_scheduler.cpp:494-500`），预算只是进一步压低「跨请求聚合」上限，二级旋钮效应本就小。**结论**：prefill 预算翻默认仍不具依据，**保持 opt-in**；且其收益须在「batch 并发吞吐塌陷 + 偶发挂起」修复后才能被干净测量——该修复优先级高于预算标定本身。
- `[x]` **Spark25 批式 decode 已打通并验证（2026-11-10，实现 + 实测）**：根因（见本 WP 调度策略⑥「吞吐塌陷 ≈1 tok/s/请求」）确认为 `Spark25Engine::init_kv_cache` 重写基类且从不调用基类、只建逐层 `kv_cache_`，导致 `kv_memory_->is_paged()` 为假，而 `batched_decode_gate`（`transformer_engine.cpp:706-730`）强制要求 paged KV → 所有请求回退逐序列、并发互相串行。**改动（3 文件，`include/forge/engines/spark25_engine.h` / `src/inference/engines/spark25_engine.cpp` / 本 roadmap）**：① `init_kv_cache` 的 paged 分支委托 `TransformerEngine::init_kv_cache(cfg)`（基类建 paged 存储并按 `cfg.swa_layers` 设 27/36 层 `SlidingWindow` 策略），非 paged 保留原 per-layer `init_per_layer`；**并加防重入守卫**——`reset_kv_cache()` 只清内容不释放页池，但会清 `initialized` 标志，若此时重跑基类 `init_kv_cache` 会调 `set_layer_policies()` 把 `layer_pools_[].max_pages` 清零，使 `PagedKVStorage::init()` 判定 geometry 变化 → `cudaFree` + 重分配全部层 slab，把并发序列正在用的 KV 页抽走（实测症状：4 个不同 prompt 并发必崩 `RemoteDisconnected` 或挂死）。守卫 = 池已存在（`kv_memory_->nbytes() > 0`）时只恢复 `initialized` 标志、不重建。② `graph_attention_block` 加 `lctx.request.batch && is_decode()` 批式分支：QKV `matmul_transB`（前导 `[bs,dim]` 天然支持）、**部分旋转 RoPE 逐行循环**调现有 `launch_rope_partial_gqa`（`seq_len=1`/逐行位置，无新 CUDA kernel）、`paged_kv_write_and_attend_rows(...)` 写+读一体、**SWA 层传 `BatchKvWindow.host_starts = max(0, pos-n_swa+1)`**（与 Gemma4 批式的 `total-n_swa` 等价；Spark 无 sinks）、per-head sigmoid 门（`launch_headwise_sigmoid_gate_mul` 直接吃 `[bs, n_head]`）、wo + GeGLU FFN（`FfnExecutor::apply` 的 GeGLU 分支始终非融合、按行独立，前导 batch 安全）。**非批 paged 回退分支也必须走 `kv_memory_`**（`write_kv` + `AttnExecutor::attend` 经 `set_storage` 读 paged），不能留 per-layer，否则同一序列在 bs=1↔bs>1 间把 KV 写到两套后端。③ `batch_decode_supported()` 返回 `true`（RMSNorm 护栏 + `FORGE_NO_SPARK25_BATCH=1` 全局回退开关）；`batch_graph_extra_gates()` 返回 `false` 强制走 flat paged（批式 CUDA Graph 捕获未实现）。**验证**（Spark-X2.6-4B-Q4_K_M，RTX 4050 6GB，`--paged-kv -ngl 99 -c 512 --max-inflight 8`，`FORGE_SERVER_BATCH=1`，`--temp 0`）：单请求答案正确（"Paris"，31.9 t/s ≈ CLI 基线 31.4）；paged 存储正确初始化（271 MB / max_seq=512，不再是 0 MB）；**A/B 4 个不同 prompt 并发聚合吞吐：`FORGE_NO_SPARK25_BATCH=1`（逐序列，等价修复前）31.4/36.5/35.9 t/s vs 批式 40.4/49.4/50.5/55.6/61.6 t/s（+25~40%）**；并发扩展曲线（3 轮交替，n=1→4）n=1 ~30 t/s → n=2 ~40 → n=3 ~37-54 → n=4 ~34-46（受页池容量与本机 >5% 噪声影响，非严格线性）；**全量 ctest 80/80**。正确性按决策点 7 用「前缀一致 + 答案正确」验收：4 个 prompt 中 2 个在 ~28 token 后出现 1-ulp 贪心分叉（如 "But thinking_effort high?" vs "But system says thinking_effort"），属已知并发浮点归约不可逐位复现，非数值 bug。**遗留**：① 连续 ~4–9 轮固定 4 并发后偶发挂死（HTTP 请求永不 finish、无 ERROR 日志、进程忙循环），OFF 组（逐序列、等价修复前）同样复现 → 与 Spark25 批式路径无关，**已于 2026-11-10 定位并修复**（见下一条「连续批处理偶发挂死已定位并修复」：`batch_requests_` 的 rid 复用竞态），110 轮长时验证全过；② SWA 层页池 `max_pages = min(swa_pages+1, page_cap)` 不按并发序列数放大（33 页/层），长生成并发会耗尽并静默截断输出 —— **已于 2026-11-10 定位并修复**（见下两条「SWA 层页池耗尽已定位并修复」），4 组配置 × 3 轮 + 256 档 + 40 轮长时验证全部 0 告警；③ 正确性差异决定了**暂不翻批式默认 ON 之外的进一步旋钮**；prefill 预算标定（策略⑥）已完成，结论为「保持 opt-in、不建议翻默认」（见决策点 7 与 §10.1 对应条目）。
- `[x]` **连续批处理偶发挂死已定位并修复（2026-11-10，WP1 长时稳定性）**：症状见本 WP 调度策略⑥与 Spark25 条目的遗留①——固定 4 并发连续 2–9 轮后 HTTP 请求永不返回、无 ERROR 日志、`/health` 正常、所有 worker 卡在 `br->cv.wait()`（futex）；`FORGE_NO_SPARK25_BATCH=1` 逐序列组同样复现，说明与 Spark25 批式引擎路径无关。**根因（已用诊断 WARN 实证）**：`request_id` 来自可回收的 `SeqIdAllocator`，且在 `RequestScheduler::step()` 内经 `release_seq_kv()` → `reclaim_live_seq(rid)` **立即归还**；而旧 HTTP worker 要等 driver 投递完成通知、`drain` token、组装结果后才在 `chat_completion_batched()` 尾部执行 `batch_requests_.erase(rid)`。这个窗口里新请求可 `acquire_live_seq()` **复用同一 rid** 写入自己的 br，旧 worker 的无条件 `erase(rid)` 就删掉新请求的条目 → driver 的 `get_finished()` 找不到 br、完成通知被 `if (!br) continue;` 静默丢弃 → 新 worker 永久挂在 `br->cv.wait()`。复现时抓到 `[batch] finished request has no BatchRequest entry rid=2 reason=length` 恰好与挂死同轮出现。**修复**（`include/forge/batch_request_lifecycle.h` + `src/server/server_state.cpp` + `tests/test_batch_request_lifecycle.cpp`）：抽出两条零依赖模板原语并让 server 与单测共用——① `batch_claim_finished()`：driver 在 `batch_mutex_` 下投递完成通知时**立即解绑**条目（driver 的 `step()+get_finished()` 与 `submit()` 都持 `inference_mutex_`，故 rid 复用只能发生在解绑之后）；② `batch_release_if_owner()`：HTTP worker 尾部清理改为**身份校验**，rid 已被复用时拒绝删除，仅清理仍是自身 br 的残留（异常/中断路径）；③ 保留 `!br` 的 `LOG_WARN` 可观测性，不再静默吞掉完成通知。**回归网**：新增无模型 host-only ctest `batch-request-lifecycle`（21 项，含完整竞态序列 [A 完成→解绑→B 复用 rid→A 尾部清理→B 完成通知仍可投递]、反向断言「旧的无条件 erase 确实会删掉 B」、200 轮交错复用），并加入 PR host-only 白名单。**验证**：修复前 `FORGE_LOG_LEVEL=debug` 下第 4 轮必挂且出现 dropped WARN；修复后 **OFF 组 40/40、ON 组 40/40、全量重建后再 30/30**（合计 110 轮 × 4 = 440 请求）全部返回，`completion notification dropped` 计数 0；全量 ctest **81/81**。**结论**：本 WP 调度策略⑥ 记录的「偶发挂起/丢请求」是这一竞态，现已消除；prefill 预算标定的主导干扰项只剩「页池 SWA sizing」（见 Spark25 条目遗留②）。
- `[x]` **SWA 层页池耗尽已定位并修复（2026-11-10，遗留②）**：先用零构建实验钉死根因——4 个不同 prompt 并发 × `max_tokens=128/256`，`-c 512/1024` × `f16/q8_0` 四组配置**全部**出现 `PagedKVStorage: page pool exhausted for layer 0` + `forward_batch failed: paged batch decode: KV write failed at layer 0`，输出被静默截断成 37 token（应为 128）——这正是策略⑥ 记录的「200-OK 但无内容 delta」。改 `-c` / dtype **无法规避**。**根因**：GGUF `spark2_5.attention.sliding_window_pattern=[1,1,1,0,...]`（27/36 层 SWA，窗口 512），`PagedKVStorage::init()` 给 SWA 层 `max_pages=min(swa_pages+1, page_cap)=33` 页；但页表按**绝对位置** `page_ids[abs_pos/page_size]` 索引、不 wrap，SWA 语义仅由注意力读取侧 `kv_start` 体现，因此 SWA 层与 Full 层一样需要为每个并发序列备满页；且该页池由所有序列共享，33 页只够「单序列一个窗口」。4×`max_tokens=48` 能过正是因为 `72+48=120 → 8 页 × 4 = 32 ≤ 33`，阈值精确对上。**修复**（`include/forge/kv_sizing.h` / `src/inference/kv_sizing.cpp` / `src/inference/kv_storage.cpp` / `tests/test_kv_sizing.cpp`）：新增零依赖纯函数 `swa_layer_page_cap(effective_len, page_size, max_num_seqs, page_cap)` = `min(page_cap, (ceil(effective_len/page_size)+1) × max(num_seqs,1))`，`init()` 与 `resize_to_budget()` 两处公式统一改调它（此前各有一份 `min(swa_pages+1, cap)`）。按 §0 原则先建参考网：`kv-sizing` 新增 `[7]` 13 项，含**反向断言**「旧 `min(swa_pages+1,page_cap)` 不足以容纳 4 序列」、单调性、`page_cap` 夹紧、单序列退化为旧行为 `swa_pages+1`、零输入防御。**验证**：修复后同样 4 组配置 × 3 轮 `max_tokens=128` 全部 `page_pool_exhausted=0 / forward_batch_failed=0`，48/48 请求满额生成 128 token；另跑 `max_tokens=256` 3 轮（4×256 满额）与 40 轮 × 4 并发长时，均 0 告警；单请求 31.3 t/s ≈ CLI 基线 30.9，无性能退化；全量 ctest **81/81**（`bf16-matmul-bandwidth` 已知 flake 单独重跑通过）。**权衡（需留意）**：SWA 层页数 33→384，paged 池显存 271 MB→864 MB，6GB 卡上 `vram_free` 1316→776 MB、`headroom=470 MB > safety=256 MB` 仍安全但明显吃紧；根治省显存需让 paged 页表按窗口 wrap（内核级重构，风险高，本次不做）。**已解决 Spark25 条目遗留②**，决策点 7 的两个主导干扰项至此全部消除。
- `[x]` **决策点 7 prefill 预算 A/B 已完成标定（2026-11-10，结论：保持 opt-in 且不建议翻默认）**：两个主导干扰项（并发吞吐塌陷、偶发挂起）与页池耗尽均修复后，用「3×~643 token 长 + 3×短，6 并发，`-c 1024 --paged-kv`，`--temp 0`，streaming SSE 首 delta 计时」负载，OFF / `FORGE_SCHED_PREFILL_BUDGET=512` / `=256` 三档**两轮交替、每档 3 轮**（共 18 轮 × 6 请求）。每轮用唯一 salt 置于 prompt 首位保证 prefix cache miss（否则命中会把长请求 TTFT 从 13.7s 压到 0.4s，污染测量）；负载规模经探测收敛到 ~643 token（`repeat=24` 的 1560 token 超 `-c 1024` 会触发容量失败）。**结果**：OFF 墙钟 10.49±2.32s / 短请求 TTFT 5.19±2.00s；B=512 墙钟 **+24%**、短 TTFT **+68%**；B=256 墙钟 **+54%**、短 TTFT **+76%**——**预算越紧越慢，与「保护短请求」的设计预期相反**。机制：预算把长 prefill 拆成更多 step，而每个 step 都要跑整个 batch 的 decode，总 step 数增加且 chunk 越小越多；单请求 prefill 又已被 `prefill_chunk_size` 默认分块，预算成了纯二级放大开销。**结论**：prefill 预算在本机型/本负载下**无可测收益且有害**，翻默认无依据，保持 opt-in；同时不再需要「等修复后重测」——该重测已完成。LPM 结论不变（§10.1 策略⑤：可生效但无吞吐收益，保持 opt-in）。
- `[x]` **SWA 页池修复跨架构验证 + 显存边界（2026-11-10，零构建实验）**：修复改的是通用 `PagedKVStorage::init()` / `resize_to_budget()`，需确认没把别的架构或大 context 推爆。① **跨架构**：`LFM3-1.7B-Q6_K`（5/24 SWA，窗口 256）、`Gemma-4-E2B-Q4_K_M`（28/35 SWA）、`Nemotron-3.5-Bolt-E4B-Q4_K_M`（35/42 SWA，5.9 GB 最重）各跑 4 并发 × `max_tokens=128` × 3 轮，**全部 0 告警**（`page pool exhausted` / `forward_batch failed` / OOM / 完成通知丢弃皆 0），48/48 请求满额生成。② **显存边界**：Spark25 扫 `-c 512/1024/2048` × 并发 4/8（修正探测脚本后确认 8 并发真的发 8 个不同 prompt），池 864 / 725 / 614 MB，`headroom` 470 / 542 / 650 MB 均 > `safety=256 MB`，**未找到 OOM 边界**；`-c` 增大反而池变小（`max_num_seqs` 随 `per_seq_bytes` 下降）。③ **正确性受控对照**：LFM3 server 输出空串、Gemma4 输出 `<turn|>` 重复，在 `--paged-kv` 与 contiguous **两版完全一致**（答案 "Paris" 正确）→ 属既有 chat template / 特殊 token 问题，与页池修复无关。④ **修复前后 A/B**：新增 `FORGE_NO_SWA_PAGE_SCALING=1` 否决开关（回到旧 `min(swa_pages+1,page_cap)`），供 A/B 与显存吃紧时紧急回退；`init()` 与 `resize_to_budget()` 的两处公式收敛到文件内 `swa_pool_pages()` helper 避免漂移。实测 LFM3 旧 1707 MB / headroom 1064 → 新 1970 MB / headroom 786（+15%，两版都 0 告警、4×128 满额，因 Full 层池本就很大）；Spark25 旧 271 MB / `exhausted=4` + 输出截断成 17–65 tok → 新 864 MB / `exhausted=0` + 4×128 满额。⑤ **过度分配（已量化，暂不修）**：`swa_layer_page_cap` 用的 `max_num_seqs_` 由 `auto_size_kv` 按 `budget/per_seq_bytes` 推导（LFM3 为 `2154/21=100`），**与 `--max-inflight` 无关**（实测 2 与 8 得到同样的 1970 MB 池），而实际并发上限只有 8；按真实并发 8 计算可省 ~244 MB。根因是页表按绝对位置不 wrap、而 `per_seq_bytes` 按窗口算的固有不一致；根治需让 paged 页表按窗口 wrap（内核级重构，风险高）。当前所有架构 `headroom > safety` 均安全，故不擅自改并发上限。⑥ A/B 脚本曾出现一次 `sp_NEW` 请求失败，经单独重跑（新进程 PID + listening 双重就绪检测）确认是**测试脚本就绪检测竞态**（旧 server 未完全退出）而非回归：3 轮 × 4×128 满额、0 告警、进程存活。全量 ctest **81/81** + PR host-only 白名单 **21/21**。
- `[x]` 已达成：阶段 0/1/2/3、采样器隔离、动态 bs 图档位、`FORGE_BATCH_GRAPH` 三态与 LRU 硬上限。

**WP2（量化格式扩展；前置重构、加载侧 Q2_K/Q3_K 转换、Q4_K/Q5_K/Q6_K 编码器修复、§9.2 用例 5 均于 2026-11-12 完成，M6 关闭）**
- `[x]` **加载侧格式转换（已完成，2026-11-12）**：`select_quant_type` / `requant_tensor` 已接入 Q2_K / Q3_K 作为 requant 目标；`QuantPolicy::q3_k_m()` 预设（ffn_down→Q2_K、output→Q4_K、其余→Q3_K）经 `model.cpp:488-491` 的加载路径生效——Q4_K 模型加载时按 tensor 名模式 requant 成 Q2_K/Q3_K。**推理侧早已具备**：Q2_K/Q3_K 的 GEMV decode（`launch_gemv_q2_k_q8_1` / `launch_gemv_q3_k_smem`）、MMQ prefill（`launch_mmq_q2_k` / `launch_mmq_q3_k`）、整矩阵反量化（`launch_dequant_q2_k_matrix` / `launch_dequant_q3_k_matrix`，见 `kernel_manifest.yaml` / `cuda_quant.cu` / `matmul_cuda.cpp`）均已存在，故 requant 后的模型可真正跑通，无需新增 CUDA 内核。验收网：`tests/test_q2k_q3k_requant.cpp`（`q2k-q3k-requant`，host-only）覆盖 (a) 独立 GGUF block 规范解码器往返、(b) Forge 解码器与规范解码器逐位一致护栏、(c) `select_quant_type` 路由 + `QuantPolicy::enabled()` 单测、(d) **加载路径镜像**：按 `model.cpp` 同样的 `select_quant_type→requant_tensor` 两行，对 Q4_K 源张量按各 tensor 名 requant 到目标 dtype 并断言字节可解码且满足有界误差、(e) 检测器幂自检（scale 损坏块必被拒）。**剩余**：FP8 block-wise、FP4 KV / NVFP4（高投入高风险，见 §10.1 下方 `[ ]`）、§9.2 用例 5。
- `[x]` **requant 目标 Q4_K/Q5_K/Q6_K 全量乱码已修复（2026-11-12）**：`q4_k_m` 预设（attn_v/ffn_down→Q5_K、output→Q6_K、其余→Q4_K）在真实 Q4_K_M 模型上输出乱码；上一轮已修 `requant_tensor` 的逐行 dst 偏移 bug，但 `q4_k_m` 仍旧乱码，说明另有独立根因。**定位方法**：新增 `tests/test_q5k_q6k_quant_abs.cpp`（`q5k-q6k-quant-abs`，host-only）——用独立 GGUF block 规范解码器对生产 `requant_tensor` 产出的**字节**做有界误差往返，并以「已可信的 `KVCache::quantize_row(Q4_K)` 编码器 + 同一规范解码器」作解码器自检（否则自洽但布局错的编解码器会假绿）。FP32 源用例隔离编码器（避开 `src->dtype()==target` 直接返回的空操作），Q4_K 源用例镜像真实加载路径，两类均含**多行**张量。**三个真实根因（都在 `src/model/quant_policy.cpp` 的 CPU 编码器，非 CUDA 内核）**：① `quantize_q4_k_cpu` 用 q4_0 式的 `qs[j*16+l]` 分组（低/高 nibble 是 `j*32+l`/`j*32+16+l`），与 K-quant 的 64 元素分组（低 nibble=`g*64+l`、高 nibble=`g*64+32+l`）不符 → 误差≈满量程；该编码器在 `q4_k_m` 上被 `q8_0/q5_k/q6_k → q4_k` 命中 **97 次**，`q3_k_m` 只命中 1 次（故此前只是退化、仍连贯）。② `quantize_q5_k_cpu` 的 `m_arr[j]=round(-sub_min[j]/dm)` 在全正子块为负、`uint8_t` 转换溢出；且 `d=max_sc/63` 使小权重落入 fp16 次正规/零。③ `quantize_q6_k_cpu` 的 `k=0..16` 内层把 16 个不同元素 OR 进同一个 `ql/qh` 字节，并把 `sc_g[is+{0,2,4,6}]` 每组重算 32 次 → 纯噪声。**修复**：三个编码器统一改成与 `kv_cache.cpp` 已验证 Q4_K 编码器相同的「单一超块 scale」方案（`sc_j=m_j=1`、`d=(max+offset)/(2^b-1)`、`dmin=offset`、`q=clamp(round((v+offset)/d))`，并用 fp16 舍入后的 `d/dmin` 量化），Q5_K 的第 5 bit 写入 `qh[l]` 的 `2*g / 2*g+1` 位、Q6_K 全 16 个 int8 子块 scale=1 且 `q-32` 有符号；二者布局逐位对齐 `dequantize_q5_k_row` / `dequantize_q6_k_row` 及 CUDA GEMV `dot_block`。**验证**：新测试 230/230（含 Q4_K 编码器自检、6 类输入 × 单/多行 × FP32/Q4_K 源、Forge 解码器一致性、scale 损坏检测器幂）；`none/q3_k_m/q4_k_m` 两个 prompt 贪心 A/B 均输出连贯文本且首 token 均为 " Paris."（量化版与基线晚期分叉属有损 requant 预期）；全量 ctest **76/76**；PR host-only 白名单补 `q5k-q6k-quant-abs`（24 项）。**权衡**：单一 256 元素 scale 比 llama.cpp 逐子块拟合精度略低，但换来与全部解码器的字节级确定性一致；如需提升精度应移植 `make_qkx2_quants` 并配套扩展本测试。
- `[x]` **前置重构（已完成，2026-11-12）**：`cuda_mmq.cu` 的 `mmq_dispatch[20]` + `kernel_selector.cpp:69` 的 `idx >= 20` 已收编进 `kernel_manifest.yaml` 单一真相源。manifest 每个 `dispatch` 条目新增 `mmq` 字段（对齐旧 `mmq_dispatch[20]` 的 0–19；20–25 填 null），`tools/generate_gemv_instances.py` 一并产出 `mmq_dispatch[26]` 与导出的 `mmq_dispatch_size` 常量；`cuda_kernels.h` 的 `mmq_dispatch` 改无尺寸 `extern` 声明、补 `launch_mmq_q8_0` 声明；`lookup_mmq` 改用 `mmq_dispatch_size` 上界；`cuda_mmq.cu` 删除手写数组（仅保留 `launch_mmq_*` 内核定义）。**零行为变化**（0–19 函数指针逐位不变，20–25 原就返回 null）；构建 `forge_ops` 通过、`--check` 通过。
- `[x]` **§9.2 用例 5 / M6 收口（2026-11-12）**：新增 `tests/test_quant_format_gemv_parity.cpp`（ctest `quant-format-gemv-parity`，host-only **219/219**，PR 白名单 24→25）。与前两条只验证「字节能被规范解码器读回」不同，本用例驱动**真实计算路径**：生产 `requant_tensor` 把独立 FP32 golden 权重量化成 Q2_K/Q3_K/Q4_K/Q5_K/Q6_K，再经 `ops::matmul_transB`（decode M=1 与 prefill M=4）与 `ops::dequantize_weight`（prefill 物化）两条 CPU 算子，对照 double 累加的独立参考做余弦 / 相对 L2 门。按位宽分层门限（Q2_K cos≥0.93/relL2≤0.60 … Q6_K cos≥0.99/relL2≤0.14），单离群点 case 因「单一 256 元素 scale」的已知精度权衡单独放宽 L2 而余弦门保持严格。**判别力自检**：交替块 fp16 scale×4 → cos 0.706 被拒；ql nibble swap 复现 2026-11-12 修掉的旧 `qs` 分组 bug → cos −0.388 被拒；另有 FP32 控制组（cos=1.000000 / relL2=4e−7）证明门限确实在校准计算路径而非放宽到「任何输出都算过」。**M6 至此关闭**（exit criteria：新格式可加载、`dtype-contract` 通过、§9.2 用例 5 完成）。
- `[ ]` FP8 block-wise（128×128 tile / E8M0）、FP4 KV / NVFP4（属 M7 可选项；Sm90 限定，本机 sm_89 无法验收）。
- 备注：`kernel_manifest.yaml:87` 已含 IQ3_XXS 条目，其 tensor-core prefill 已单独验证，但**不属于**本 WP 的「新增格式 / manifest 收编」，不计为 M6 进度。

**WP3（Attention 后端抽象，M5 主体已完成；优化项 1/2/3/5 已完成，优化项 4 已关闭为 blocked，剩余为新后端扩面）**
- `[x]` `CudaAttnBackend` 枚举 / 能力表 / `choose_attention_backend()` / `backend_capable()` / `FORGE_ATTN_BACKEND` 覆盖 / `backend_to_path()` / `graph_attention_capture_capable()`：均在 `attention_backend.{h,cpp}`，命令侧与图侧已接线，双份 caps 真相源消除（**原文「全库 0 命中」已过时**）。
- `[x]` 优化项 1 caps 表统一：CUDA decode caps 已扩到 `16/32/64/96/128/256/512`，`attention_path_name()` 不再返回 UNKNOWN；能力表回归 + 逐枚举等价护栏由 `attn-backend-selector` 固化。
- `[x]` 优化项 2 `dev_kvlen`：paged decode / FP32 / FP16 fused decode 均有设备 kv_len 参数或 `_dyn` 重载；BF16 走 FP32 authoritative store。**剩余门控**是 `graph_attention_capture_capable()` 只放行对称 FP32/F16 KV，放开需逐类型验证捕获安全性（表已是单一真相源，只改这一处）。
- `[x]` §9.2 用例 6（见 WP0）；`[x]` M5 验证层（`attention-backends` + `attention-oracle`，§9.8）。
- `[x]` **优化项 3（已完成，§9.10 / M8）**：MMA prefill 扩到 hd 96/128。先建 `mma-prefill-ref` prefill 参考扫测（两个 M5 扫测均 decode-only 的缺口），再 env opt-in 扩面；修复两个既有内核 bug（softmax running max 未缩放、dyn-smem opt-in 失败静默吞掉）。默认逐位不变，77/77 ctest，1.31–2.86x（内核级）。**`FORGE_MMA_PREFILL_HD` 保持默认关闭（opt-in）**：2026-11-11 真实 FP16 端到端 A/B（LFM3-1.7B-F16，hd=128，4 轮交替）显示 ON/OFF 无统计显著差异，按 §0 原则 4 不翻默认，决策点 6 已收口。
- `[x]` 优化项 4 去掉 `RING_GATHER`：**2026-11-13 关闭为 blocked（不实施）**。两层理由：① **架构无法小改去掉**——图路径 K/V 是占位 stub，真实 store 指针只烤进 `CPY_K`/`RING_GATHER` 的 op_params，注意力节点读的是 `RING_GATHER` 的连续 `dst`，拿不到真实 store 指针与每步 ring cursor；去掉它需先把真实 store 指针 + ring-cursor 设备标量透传给注意力内核并加旋转读逻辑，属 KV 输入绑定重构（详见 §7 进度校正），不是 kernel 小改。② **实测无收益**——LFM3（5 个 ring 层）图路径捕获打通后与命令式已持平（Q8_0 64~65 / Q6_K ~42 t/s），capture 本身相对 eager 还快 ~3%；每步 ring gather（5 层 × 256×512）虽冗余但非瓶颈，去掉无可测提速。
- `[x]` 优化项 5 paged 直索引：**已闭环（2026-11-12，§9.15）**——paged 路径覆盖 f16/q4_0/q8_0 对称 + `PagedMixed` 非对称（M5），加上 **`Q4_K` 的 paged 专用 decode 内核**（与 `FusedQ4_K` 对称，head_dim==256 对齐约束）+ `read_window_device` 物化 fallback（非 256 对齐 dim 也逐位正确）。paged Q4_K 内核与 contiguous fused 在 hd256 下 bit-identical（`attention-backends` 627/627 含该断言），写入侧逐字节一致（hd256 与 hd160 双几何）。Spark-X2.6（hd160）正确回落物化、A/B 发散为 1-ulp 噪声，**非 feature bug**。**端到端真实模型 A/B 已于 2026-11-12 跑通**（Sharp-Spark-X2.5-4B-Q6_K_XL，hd256）：A（连续）→ 非 ring 层 `CUDA_FUSED_Q4_K_DECODE` + ring 层物化；B（paged）→ 全 36 层 `CUDA_PAGED_Q4_K_DECODE`（paged 存储 SWA 由页驱逐处理）；两路生成区段 `diff` 为空（78 字节逐字一致）。`FORGE_ATTN_DEBUG` 路由打印为验收点。防回归网：`test_paged_q4_k_decode` / `test_paged_q4_k_write_matches_contig`（已扩 hd160）/ `attn-backend-selector` 守卫。
- `[x]` **Q4_K 端到端闭环 + spark2_5 `--kv-cache-dtype` 修复（2026-11-11，§9.13）**：`fused_q4_k` 后端此前虽已接线，但真实模型 A/B 是**假绿**（默认 f16 KV → 能力守卫忽略 override）。逐层定位并修复：① CUDA/CPU 两个 Q4_K 量化器改为产出标准 GGUF `block_q4_K`（解码器一字未动，因 GGUF 权重共用）；② 补 `q4k-quant-abs` 独立 golden 绝对精度网（34/34，含旧编码判别力自检）；③ `Spark25Engine::init_kv_cache` 传 `kv_cache_type_config_` + ring 层补 `dequantize_layer()`，修掉 `--kv-cache-dtype` 完全失效与非 FP32 KV 的 SIGSEGV，**默认行为决策：对齐全局 f16**（`--kv-cache-dtype fp32` 回退，实测图路径逐字一致）。真实 Spark2_5 `-n 96` 交替 2 轮：AUTO 与 forced 均 `FUSED_Q4_K_DECODE`、forced `fp32_materialize` 为 `CUDA_FP32_DECODE`，三者文本逐字一致、4 次运行全一致。新增 `FORGE_ATTN_DEBUG` 防 override 假绿。**遗留**：spark2_5 31/36 个 SWA ring 层必须物化，故 decode 提速在噪声内。量化器逐子块 RMSE 优化已于 2026-11-13 落地（见 §9.13 末注 + 下方 WP1 末条），整块单 scale 的 6.8% 加权偏差已显著下降，字节布局不变。
- `[x]` **fp16 subnormal 既有失败修复（2026-11-11，§9.14）**：`paged-kv-numerics` 长期 228/232（4 个 f16 writer FAIL），经 stash 还原确认为接手前既有。根因是 `kv_cache.cpp` CPU 标量 FP32↔FP16 的 subnormal 分支各差一位（编码 2 倍、解码一半，互为镜像而自洽），device `__float2half` 正确 → 字节不等。两处对称修正 + `f16-subnormal` 确定性回归网（42/42、1023 编码逐位往返、PR 白名单 21→22）。全量 ctest 74/74。
- `[ ]` 新后端扩面（FP8 block-wise / FP4）仍为后续；MMA prefill 扩面已完成，**不在此项**。`ring` 路径**已纳入能力表**（2026-11-13，`query_layer_capture_capability()` 填充 `AttnProblem.ring`，门控对 ring 正交、RING_GATHER 捕获安全）、`AttentionBackend::TensorCore` 死占位**已清理**（枚举值 + `attention_backend_name()` 分支移除）。

**WP4（CUDA Graph 稳健化）**
- `[x]` 根治 all-or-nothing：方案 B 按层降级（推荐）**已实施**（2026-11-10）。**§11 决策点 2 已用 `FORGE_ISLAND_PROFILE` 实测解决**：island 边界同步**不会**吃掉收益——实测（LFM3-1.7B，量化 KV 触发闭包）33 个闭包**全部 sync-free**；方案 B 边际 host 开销 = N_island × cudaGraphLaunch（~5–26µs/次）≈ 数十 µs，对 ~10–20ms 的 decode 步可忽略，**sync 开销 = 0**。当前树里 f16/FP32 KV + 全 GPU 的架构（含 phimoe，已走 typed MoE 节点）本就 0 闭包、整图可捕获；all-or-nothing 只在**量化 KV / CPU 层卸载**时触发，且那些闭包 sync-free，方案 B 纯收益。实现：`ComputeGraph::execute_range()`（子图区间执行）+ `compute_capture_segments()`（island/gap 分区）+ `CudaGraphRunner::try_replay_or_capture_segments`（per-island capture/replay、gap eager）；`FORGE_CUDA_GRAPH_ISLANDS` 默认 OFF（字节级不变），单 island 退化为整图捕获。**拓扑缓存修复**：`compute_exec_plan`（forward-ref + Kahn 拓扑排序 + ref_count）改为惰性缓存、按节点数失效，使每个 decode 步的多段 `execute_range` 不再重复重算完整拓扑（消除 q4_0 实测的 ≈19% 回归）。落地细节：dev_dyn_/ple 每步刷新已移出捕获窗做 eager H2D；ring+量化 KV 层的旋转视图已留 eager（不烤死偏移）。验证：构建 0 error；graph/attn 8 项 ctest 通过；spark25 q4_0 6 轮交替 islands=ON（32.0）≈ 默认整图捕获（31.7）t/s，无回归；文本与命令式逐位一致。**多段路径闭环验证**（2026-11-10）：以 `FORGE_FORCE_ISLAND_GAP=100` 在 0 闭包的 spark25 上强制构造 8 island + 7 eager gap 多段重放（日志确认 `plan-B captured 8 islands + 7 eager gaps for 740 nodes`），5 轮交替文本与默认/单 island 均**逐位一致**、性能 ≈30.5 t/s（≈ 单 island 31.1、默认 30.5）无回归——多段 `execute_range` + gap eager 的正确性与「不下滑」约束已真正闭环。
- `[x]` §11 决策点 2（A/B 选型）与「每层 island 边界同步 host 开销」测量：方案 B 已选并落地（见上条 + §11 决策点 2）。
- `[x]` prefill 图化：**本文已决策不做**（理由见 §8），维持 decode-only —— 不计为待办。
- `[x]` qwen3vl 图路径 -20% 开销：**已修复**，根因是 `emit_ffn` 的 Q3_K 融合门控缺失（§9.7）；修复后 ON 与命令式持平，文本逐位不变。
- `[x]` Q2_K/Q2_K FFN up 融合 **A/B 已完成（2026-11-13），保持 `FORGE_Q2K_FFN_FUSED=1` opt-in、不翻默认**：llama-8B-Instruct-Q2_K（--cuda-graph，`FORGE_Q2K_FFN_FUSED=1` vs `FORGE_Q2K_FFN_FUSED=1 FORGE_NO_Q2K_FFN_FUSED=1` 同前缀只差否决标志，隔离单一变量，交替两轮）decode **+21%**（39–41 ms/tok vs 47–49 ms/tok，25.6/24.5 vs 21.1/20.3 t/s，远超本机 >5% 漂移噪声）；输出两路均连贯且 fused 两路文本几乎逐字相同（确定性 OK），但 fused 点积与拆分 GEMV 不同 → 与命令式（同样走拆分 GEMV）的 FFN 计算不一致，按 §0 原则 1「默认须逐位一致」保持 opt-in。新增 `FORGE_NO_Q2K_FFN_FUSED=1` 否决开关（与 `FORGE_NO_Q3K_FFN_FUSED` 对称，env 表已登记）。
- `[x]` 已达成：拒因可诊断 + kit 全架构模板化（M4）。

**§11 未决决策点**：**7 个决策点已全部收口，无开放项**（原汇总行曾把「2 已选定 B 并实施完成」误列入「仍开放」，属措辞矛盾，2026-11-12 一并修正）。1 / 4 / 5 / 6 / 7 于 2026-11-11 收口——1（contiguous 回退已由 M2 落地，正式关闭）、4（量化验收双重门槛固化，**2026-11-11 再补第三道独立 golden 门槛，见 §9.13 / §9.14**）、5（GPU CI 决策已做、代码全部落地，仅剩 self-hosted runner 一次性运维）、6（MMA prefill hd>64 扩面端到端 A/B 无可见收益，保持 opt-in）、7（LPM + prefill 预算实测结论为保持 opt-in）；2 于 2026-11-10 选定方案 B 并实施完成；**3 于 2026-11-12 决议「不做 HF safetensors，定位 GGUF 生态引擎」**（依据 §6 loader 成本，WP2 已由加载侧 requant 覆盖扩大模型面的目标）。

---

## 11. 决策点（已全部收口）

1. **WP1 是否要保持 `--paged-kv` 之外的 contiguous 路径**？`BatchGraphRunner` 与 `batched_decode_gate` 都要求 paged；若保留 contiguous 请求，需要两条互斥执行路径，建议接线期对 contiguous 回退到原 `Generator`。（**2026-11-07**：M2 的 `batch_request_supported()` 已按此建议对不满足 paged 的请求自动回退原串行路径，行为已落地；**2026-11-11 正式签字关闭**——contiguous 请求走原串行 `Generator`，批处理仅服务 paged 路径，决策点 1 收口。）
2. **WP4 选方案 A 还是 B**？已选 **B** 并**实施完成**（2026-11-10）。倾向 B（改动面小、复用闭包 builder）；`FORGE_ISLAND_PROFILE` 实测确认"每层 island 边界同步"**不吃掉收益**：受阻架构的闭包（量化 KV 触发的 get_k/get_v/cache_cpy）全部 sync-free，方案 B 边际 host ≈ N_island×launch（数十 µs），sync 开销 = 0；f16/FP32 KV + 全 GPU 的架构本就整图可捕获，all-or-nothing 无触发，方案 B 对量化 KV / CPU 卸载场景纯收益。实现：`ComputeGraph::execute_range()` + `compute_capture_segments()` + `CudaGraphRunner::try_replay_or_capture_segments`（per-island capture/replay、gap eager），`FORGE_CUDA_GRAPH_ISLANDS` 默认 OFF；**补拓扑规划惰性缓存**消除多段 `execute_range` 重算开销（修复 q4_0 实测 ≈19% 回归）。spark25 q4_0 6 轮交替 islands=ON（32.0）≈ 默认整图捕获（31.7）t/s，无回归。见 §10.1 WP4 行。
3. **WP2 是否值得支持 HF safetensors**？（**已决议并收口，2026-11-12：不做**）明确将 Forge 定位为 **GGUF 生态引擎**，不引入 HF safetensors loader。依据 §6：`src/model/model_loader.cpp` 的注册表只有 gguf / ninf，支持 safetensors 需先做新 loader + config 元数据（group-size / zero-point / act-order），以及 §6 表格所列的 10+ 处编译期硬编码表联动，成本远高于内核本身，且不在本文任何工作包内；WP2 已由「加载侧格式转换（M6，2026-11-12 关闭）」覆盖「扩大可加载模型面」这一目标——在 GGUF 生态内把现有张量 requant 到目标格式，比新增一种容器格式 ROI 高得多。**结论**：不做 safetensors / `.pt`；若未来确需 HF 模型，走离线转换为 GGUF（参考 `tools/convert.py`），而不是在引擎内加第二套 loader。此决策关闭 §11 最后一个开放决策点。
4. **量化数值分歧的验收基线**：量化模型在图路径/命令式之间已有 1-ulp 级晚期分歧（贪心下会分叉）。新格式验收应统一采用首步 logits 逐位一致 + N token 文本一致的双重门槛，避免把良性分歧误判为 bug。（**2026-11-07 更新**：默认 **FP16 KV** 的分歧已由 §9.6 的 FP16 store 直读彻底消除，图/命令式逐位 IDENTICAL；**量化权重模型**（Q8_0/Q6_K/Q5_K_M、Q4_K 等）的晚期分歧仍存在，双重门槛依然必要。**2026-11-11 决议收口**：新格式 / 量化模型验收统一采用「首步 logits 逐位一致 + N-token 文本一致」双重门槛，避免把良性 1-ulp 晚期分歧误判为 bug；fp16 路径已无需该门槛（已 IDENTICAL），量化路径强制双重门槛。**2026-11-11 再补强（§9.13 / §9.14）**：上述双重门槛只验证「两条路径彼此一致」，仍挡不住「编码器与解码器一起错」—— 实测 Q4_K 量化器与所有解码器不配对、CPU fp16 编解码互为镜像错误，两者都让既有测试全绿却产出乱码/错误字节。故量化/编码类验收**追加第三道独立门槛**：必须有一个不复用被测实现的独立 golden（外部标准格式解码器 / IEEE-754 位模式），并含判别力自检（旧错误编码必须被拒绝）。）
5. **GPU CI runner**：host-only ctest 只能覆盖 CPU 与纯逻辑路径；捕获/量化/attention 的 GPU 回归需要 self-hosted runner 或 nightly，需确定基础设施。（**2026-11-07**：M3b 已加 `nightly-gpu-batch-graph` 占位但 `if: false`，基础设施仍未定。**2026-11-08 升级为 P0**：§9.8 实测证实两个已修 bug（hd96 坏 golden、量化 host 指针非法访问）完全不在原有 CI 覆盖内、会静默回归。**代码侧已按 §9.9 全部落地**：PR 层 golden 自检已生效；nightly workflow 带真实 `schedule:`、默认由 `FORGE_GPU_NIGHTLY_ENABLED` 门控关闭、含全量 GPU ctest 与防静默 SKIP 断言。**决策已从「要不要做 GPU CI」收窄为「何时注册 self-hosted GPU runner 并启用变量」**，属一次性运维动作，不再阻塞后续工作；`workflow_dispatch` 可随时验收。**2026-11-11 决议收口**：GPU CI 的「做不做」决策早已做出且代码全部落地（§9.9 两层），本决策点关闭；仅剩的一次性运维（注册 `[self-hosted, gpu]` runner + 设 `FORGE_GPU_NIGHTLY_ENABLED=1`）保留为 §10.1 WP0 的 `[ ]` 工单，不阻塞任何后续工作。）
6. **MMA prefill 的 hd>64 扩面是否切换为默认**？`FORGE_MMA_PREFILL_HD=1` 已 opt-in 实现，数值对齐（3.1e-4，与 hd=64 同量级）、默认逐位不变、性能 1.31–2.86x（§9.10，内核级 CUDA event 基准）。但 native FP16 prefill 要求 all-FP16 QKV，而 CLI 常规模化模型（Q 反量化为 FP32）不触及该路径，故此前缺真实 FP16 端到端 A/B。**2026-11-11 实测补齐**：用 `LFM3-1.7B-F16.gguf`（hd=128，权重 FP16 → Q/K/V 全 FP16，走 `CUDA_F16_PREFILL`）经 `forge-cli --bench` 做 `FORGE_MMA_PREFILL_HD=0/1` 交替 4 轮（prefill 32/128/512 + decode 128）；**ON 与 OFF 的 tok/s 在 ±3% 噪声带内无系统性差异**（prefill 512 均值 OFF 2976 / ON 3027 tok/s，+1.7%；prefill 128 / decode 128 同样噪声内）。内核级 1.5–2.8x 在端到端被 embedding/FFN 稀释，且 wmma 优势随序列增长衰减（§9.10：q=64→2.44x、q=1024→1.45x），长 prompt 下更不显著。**结论**：按 §0 原则 4，翻默认无端到端依据，**保持 opt-in（不翻默认）**；候选的「按 hd 自动启用 / 并入 `CudaAttnBackend` 能力表」暂无收益驱动，均不采。（**已决议并收口，2026-11-11**：端到端 A/B 已补齐，结论为保持 opt-in。）
7. **调度策略（LPM + 单步 prefill 预算）是否切换为默认**？两者已 opt-in 实现（`FORGE_SCHED_LPM` / `FORGE_SCHED_PREFILL_BUDGET`），默认全 OFF 使历史 FIFO / 无限额行为逐位不变——这是保住 `test_chunked_prefill.py` 精确 chunk 数与 `test_scheduler_m1.py` 同批 prefill 时序的安全网（§10.1）。收益来自 B.2 单树后的跨路径前缀共享与长 prompt 不饿死 decode，但当前只有 CPU 小模型 fixture 的功能测试（`test_scheduler_policy.py` 6/6），缺真实并发负载的交替多轮吞吐/TTFT A/B 与预算取值标定。**2026-11-10 实测补充**：`forge-server` 原 429 准入上限与 scheduler 活跃上限耦合（`=max_inflight`），导致 LPM 在 server 路径下中性化（waiting 积压最多 1 个、无可挑候选）；已做**上限解耦**（`FORGE_SCHED_BACKLOG`，见 §B），LPM=1 时 `admission_cap=2×max_num_seqs`，spark25 实测积压形成、LPM 可挑最长前缀，但「4 冷全 prefill 主导」小模型负载下排序对墙时/尾延迟无可见收益（LPM vs FIFO 积压 ≈14.8s vs 15.4s，噪声内）。**结论**：LPM 现可生效但翻默认仍不具吞吐依据，保持 opt-in；prefill 预算 A/B（2026-11-10，3×长+3×短 6 并发）**未达可校准结论**——batch 路径并发吞吐塌陷（≈1 tok/s/请求，短请求 24-tok 解码 TTFT ~12s）与偶发挂起/丢请求是主导干扰项，且单请求 prefill 已被 `prefill_chunk_size` 默认分块 256 使预算成二级旋钮；其收益须在「batch 并发塌陷 + 偶发挂起」修复后才能干净测量（该修复优先级高于预算标定）。**按 §0 原则 1 + 原则 4，补齐端到端 A/B 之前保持默认关闭**；候选决策：保持 opt-in / LPM 默认 ON 而预算保持 opt-in / 两者默认 ON 并按 `max_inflight` 自动推导预算。（**已决议并收口，2026-11-11**：实测结论为 LPM 与 prefill 预算均保持 opt-in、不翻默认，不再列为待办；2026-11-09 新增，2026-11-10 补实测。）**2026-11-10 阻塞项进展**：上文两个主导干扰项现已都消除——「batch 并发吞吐量塌陷」由 Spark25 批式 decode 打通解决（§10.1 [x]，A/B +25~40%），「偶发挂起/丢请求」已定位为 `batch_requests_` 的 rid 复用竞态并修复（§10.1 [x]，110 轮长时验证 + host-only 回归网）。因此 prefill 预算标定已具备重测条件；SWA 层页池 sizing 随后也修复。**2026-11-10 重测已完成并有结论**（详见 §10.1 对应条目）：3×~643 token 长 + 3×短 6 并发，OFF / B=512 / B=256 两轮交替共 18 轮，每轮唯一 salt 保证 prefix cache miss —— OFF 墙钟 10.49±2.32s / 短 TTFT 5.19±2.00s，B=512 墙钟 +24% / 短 TTFT +68%，B=256 +54% / +76%，**预算越紧越慢，与保护短请求的预期相反**（拆成更多 step、每步仍要跑整个 batch）。**本决策点结论：prefill 预算保持 opt-in、不建议翻默认；LPM 保持 opt-in**；两者均不具收益依据，不再列为待办。剩余中长期可选项：paged SWA 页表按窗口 wrap 以省回显存（内核级重构）。

---

## 附录 A：关键代码索引

**调度与服务**
- `include/forge/request_scheduler.h:33-113` — `GenerateRequest` / `RequestScheduler` 接口与分块 prefill 指标
- `src/inference/request_scheduler.cpp:192-219` — 自建 ctx（接线最大障碍）、`:306-601` step、`:604-634` schedule、`:680-744` swap、`:788-801` abort
- `include/forge/inference_batch.h:10-63` — batch item / `is_decode()`
- `src/inference/engine_factory.cpp:109-150` — 基类逐序列 fallback
- `src/inference/engines/transformer_engine.cpp:706-725` — `batched_decode_gate`、`:732-769` 批量 decode 与 `try_batch_graph`、`:1626-1627` `use_graph`
- `src/inference/graph/batch_graph_runner.cpp:43-90` — bs 分档 / exec 缓存 / 重建
- `src/server/server.h:9-11,315,326-330` — 串行模型、`inference_mutex_`、单实例 `PrefixCache`（B.2：scheduler 持引用，见 §10.1）
- `src/server/server_state.cpp:418-419,446-478,515-567,950-958,970-1049,1050-1108,1193-1197,1218-1249` — 服务端全流程
- **§9.11 回退可观测**：`include/forge/batch_fallback.h`（只依赖标准库：`BatchFallbackReason` / 稳定 token / `BatchSupportFlags` / `BatchSupportResult` / 纯 `evaluate_batch_support()`）、`src/server/server_state.cpp` 的 `batch_request_supported()`（薄封装 + metrics + INFO 日志）、`include/forge/metrics.h` 与 `src/inference/metrics.cpp`（`record_batch_decision()` / `MetricsSnapshot::batch_decisions[]` / `snapshot()` / `reset()`）、`src/dashboard/dashboard_server.cpp` 的 `snapshot_to_json()`（`batch` JSON 块）。测试：`tests/test_batch_fallback.cpp`（ctest `batch-fallback`）、`tests/test_batch_fallback_http.py`（opt-in，`FORGE_SERVER_MODEL`）。
- `src/server/server_routes.cpp:565-674,600-613,1348-1385` — SSE 回调与路由表
- `src/bindings/common.h:679-799` / `src/bindings/scheduler.cpp:41-95` — `PyRequestScheduler` 薄封装

**图路径**
- `src/inference/graph/graph_runtime.cpp:65-92,157-184,383-385,439-448` — dyn params / slot patch / try_cuda_graph / warmup
- `src/inference/graph/graph_cuda_runner.cpp:17-146,175-197,297-317,327-400,409-411` — 白名单 / is_compatible / 拒因诊断 / 捕获链 / 成功串
- `src/inference/graph/graph_decode_kit.cpp:104-118,128,137-167,350-384` — ring gather / can_dst / CPY_K / flash attn 节点
- `include/forge/inference/graph/graph_decode_kit.h:76,82-123` — 常量与 kit 接口
- `include/forge/inference/graph/layer_graph_builder.h:103-125` — builder 接口（**无** `supports_device_path`）
- `src/core/op_kernels.cpp:906,1181-1250,1287,1317` — attn / ring gather / cpy dst 内核
- `src/core/compute_graph.cpp:443-446` — dst 内核否决开关

**量化与 attention**
- `include/forge/types.h:7-37`、`include/forge/quant_traits.h:17-137`、`src/operators/cpu/quant_traits.cpp:43-70`
- `kernel_manifest.yaml` + `tools/generate_gemv_instances.py` → `cuda_gemv_instances.cu:62/91`
- `src/operators/cuda/kernel_selector.cpp:67-111,294-344,350-407`、`cuda_mmq.cu:1915`、`cuda_quant.cu:1409/1444/1704`
- `src/model/model_loader.cpp:5-44`、`gguf_model.cpp:61-119`、`quant_policy.cpp:346-358`
- `include/forge/attention_selector.h:22-148`、`src/inference/layers/attention_selector.cpp:12-226,241-310`
- `src/inference/layers/attention_executor.cpp:661-720`、`src/operators/cpu/attention.cpp:715-771`
- `src/operators/cuda/cuda_flash_attn.cu:544,578,611,653,1515,1706-1720`
- **M5 新增**：`include/forge/attention_backend.h`（`CudaAttnBackend` / `choose_attention_backend` / `backend_capable` / `attn_backend_name` / `graph_attention_capture_capable`）、`src/inference/layers/attention_backend.cpp:116`（图侧门控单一真相源）、`:133`（`FORGE_ATTN_BACKEND` 覆盖与能力表拒绝回退）；`src/inference/graph/graph_decode_kit.cpp:656` `query_layer_capture_capability()` 委托前者。
- **M5 验证层**：`tests/test_attention_backend_selector.cpp`（ctest `attn-backend-selector`）、`tests/test_attention_backends.cpp`（`attention-backends`）、`tests/test_attention_oracle.cpp`（`attention-oracle`）、`tests/oracle/gen_oracle.py`（golden 生成 + CPU FP32 自检 + FlashInfer 不支持维度回退 torch FP16 SDPA）。详见 §9.8。
- **§9.9 GPU CI**：`tests/oracle/golden/attn_oracle_*.bin`（72 个**版本化** golden，16 MB；`build/` 被 gitignore，故不落在 `build/oracle/`）、`tests/oracle/verify_oracle_golden.py`（纯 numpy 自检 CLI）、`.github/workflows/build.yml` 的 `attention-oracle-golden` job（PR 必跑）、`.github/workflows/gpu-nightly.yml`（独立 `schedule:` + `workflow_dispatch`，`gpu-ctest` job 默认由 `FORGE_GPU_NIGHTLY_ENABLED` 门控）。ctest 消费的仍是 `${CMAKE_BINARY_DIR}/oracle`，nightly 里 stage 过去。
- **§9.10 MMA prefill 扩面**：`tests/test_mma_prefill_ref.cpp`（ctest `mma-prefill-ref`，prefill CPU FP32 参考 + 路由逐位断言 + stream A/B）、`tests/bench_mma_prefill_hd.cpp`（性能 A/B bench，**不注册 ctest**）、`src/operators/cuda/cuda_flash_attn.cu` 的 `mma_prefill_hd_supported()` / `mma_prefill_hd_widening_enabled()` / `launch_mma_prefill_winner()` 与 `launch_flash_attention_gqa_prefill_fp16()` 生产门控；`mma_prefill_body` 是 `HEAD_DIM` 泛型模板（要求 `%16==0`）。契约声明在 `include/forge/cuda_kernels.h:488-538`。
- **§9.13 Q4_K 标准编码**：`src/operators/cuda/cuda_quant.cu` 的 `quantize_q4_k_matrix_kernel`（标准 `block_q4_K` 编码，`sc=m=1` 6-bit 打包 + 64 组 qs 交织）、`src/inference/kv_cache.cpp` 的 `quantize_q4_k_cpu`（CPU 同算法镜像）；**解码器全部未改**（`dequantize_q4_k_row` 供 GGUF 权重、`dequant_q4_k_matrix`、`dequantize_q4_k_cpu`、`cuda_fused_attn.cu` 的 `fused_attn_q4_k_decode_kernel`）。`src/inference/engines/spark25_engine.cpp` 的 `init_kv_cache`（传 `kv_cache_type_config_`）与 `graph_attention_block`（ring 层 `dequantize_layer`、非 ring 层走 `AttnExecutor::attend`）；`src/inference/layers/attention_executor.cpp` 的 `FORGE_ATTN_DEBUG` 诊断。测试：`tests/test_q4k_quant_abs.cpp`（ctest `q4k-quant-abs`，独立 GGUF 解码器 + FP32 golden + 判别力自检）、`tests/test_q4k_decode_poc.cpp`（`q4k-decode-poc`）。
- **§9.14 fp16 subnormal**：`src/inference/kv_cache.cpp` 的 `fp32_to_fp16()` / `fp16_to_fp32()` 标量 subnormal 分支（SIMD/F16C 路径未改）；测试 `tests/test_f16_subnormal.cpp`（ctest `f16-subnormal`，独立 IEEE-754 golden + 1023 编码逐位往返）。

## 附录 B：env 开关（当前树实际名称）

| 开关 | 位置 | 用途 |
|---|---|---|
| `FORGE_NO_CAPTURE=1` | `graph_runtime.cpp:379` | 建图但不捕获/重放（图路径 A/B 基线） |
| `FORGE_NO_DYN_PARAMS` | `graph_runtime.cpp:69` | 关闭设备动态标量 |
| `FORGE_DUMP_GRAPH` | `graph_runtime.cpp:201` | 图结构转储 |
| `FORGE_ISLAND_PROFILE` | `graph_cuda_runner.cpp`（`analyze_decode_graph_islands`） | WP4 方案 B 测量：decode 图重建时打印 island 结构（可捕获 island 数/大小、闭包节点 sync-free 判定）+ cudaGraphLaunch/cudaStreamSynchronize 微基准 + 方案 B 边际 host 成本模型。默认关闭，无副作用（不捕获、不改行为） |
| `FORGE_FORCE_ISLAND_GAP=N` | `graph_cuda_runner.cpp`（`compute_capture_segments`） | WP4 方案 B 验证诊断：在 `FORGE_CUDA_GRAPH_ISLANDS` 开启时，每 N 个捕获安全节点强制插入一个 eager gap，人为构造「多 island + 多 gap」重放路径，用来在 0 闭包（单 island 退化）的模型上闭环验证多段 `execute_range` + gap eager 的正确性/性能。默认关闭（N≤0 或不设）；纯诊断、零行为改变。仅与 islands 路径同生效 |
| `FORGE_STEP_GPU_TIME` | `graph_runtime.cpp:395` | 单步 GPU 时间（**仅诊断，per-step drain**） |
| `FORGE_SYNC_PROF` | `include/forge/perf_profiler.h:599` | 同步计时（会破坏捕获） |
| `FORGE_NO_KIT_LAYER=1` | `llama_graph_builder.cpp:43` 等 | 回退到手写 `build_layer`；kit 全层模板默认 ON（**取代已删的 `FORGE_KIT_LAYER`**） |
| `FORGE_GRAPH_DEBUG` | `graph_decode_kit.cpp:95` | 打印逐层捕获能力 / 未捕获原因 |
| `--kv-cache-dtype`（CLI 参数，非 env） | `cli_args.cpp:41` | 默认 **f16**（2026-11-07 全入口统一，见 §9.6） |
| `FORGE_LOGITS_DUMP` | `generator.cpp:316` | top-8 logits 转储 |
| `FORGE_LOG_LEVEL` | `src/server/server_main.cpp:272` | 日志级别 |
| `FORGE_BATCH_GRAPH=1 / =flat` | `batch_graph_runner.cpp:36`、`transformer_engine.cpp:757` | 批量 decode 图 / 无图基线 |
| `FORGE_ATTN_BACKEND=<name>` | `attention_backend.cpp:133` | **M5**：强制后端（`fp32_materialize` / `fused_fp16` / `fused_q4_0` / `fused_q8_0` / `fused_q4_k` / `fused_mixed` / `paged_*`）；能力表拒绝或未知 token 时**忽略**回退自动选择（**A/B 假绿源头**：不 capable 的 override 被静默忽略，两条命令走同一路径，见 §9.13）。非原计划的 `auto/scalar/mma`。`fused_q4_k` 要求 **KV 缓存为 Q4_K**（`--kv-cache-dtype q4_k`）+ `head_dim==256` + 非 paged |
| `FORGE_ATTN_DEBUG=1` | `attention_executor.cpp`（`attend`，decode 步前 8 条） | **§9.13**：打印实际选中的 `AttentionPath` / KV dtype / quantized / paged，用于证明 forced override 是否真生效、防假绿。默认关闭（热路径仅一次 `getenv` 分支），不改行为 |
| `FORGE_MMA_PREFILL_HD=1` | `cuda_flash_attn.cu`（`mma_prefill_hd_widening_enabled`） | **M8 / §9.10**：让 FP16 prefill 的 head_dim 96/128 也走 wmma winner(64,16,4)；默认关闭（hd=64 始终走 MMA，hd>64 逐位走 vectorized）。仅对 native FP16 QKV 路径生效 |
| `FORGE_NO_ATTN_DST` | `compute_graph.cpp:446` | 关闭注意力 dst 内核 |
| `FORGE_ORACLE_DIR` | `tests/test_attention_oracle.cpp`（`main`） | 指定 `attn_oracle_*.bin` 目录；默认 `${CMAKE_BINARY_DIR}/oracle`（见 §9.8） |
| `FORGE_NO_DST` / `FORGE_NO_MATMUL_DST` | `compute_graph.cpp:443-445` | 关闭 dst 注入 |
| `FORGE_NO_SHARED_X` | `graph_decode_kit.cpp:323` | 关闭共享 x 量化 |
| `FORGE_NO_Q3K_FFN_FUSED=1` | `graph_decode_kit.cpp`（`emit_ffn`） | 否决 Q3_K/Q3_K、Q3_K/Q4_K 的 FFN up 融合（A/B 基线，见 §9.7） |
| `FORGE_Q2K_FFN_FUSED=1` | `graph_decode_kit.cpp`（`emit_ffn`） | Q2_K/Q2_K FFN up 融合 opt-in（会改变贪心轨迹，默认关闭） |
| `FORGE_NO_Q2K_FFN_FUSED=1` | `graph_decode_kit.cpp`（`emit_ffn`） | 否决 Q2_K/Q2_K FFN up 融合（A/B 基线：与 `FORGE_Q2K_FFN_FUSED=1` 同前缀只差此标志，隔离单一变量） |
| `FORGE_NODE_GPU_TIME=1` | `compute_graph.cpp:321` | 逐 op CUDA event 计时（仅非捕获路径，span 含 launch gap） |
| `FORGE_MATMUL_PATH=mmq/tc/dp4a` | `kernel_selector.cpp:319` | 强制计算路径 |
| `FORCE_TC` / `FORCE_MMQ` / `FORGE_TC_CHECK` | `kernel_selector.cpp:327-330`、`matmul_cuda.cpp:409` | TC 强制与数值自检 |
| `FORGE_AUTOTUNE` | `kernel_selector.cpp:309` | 自动调优 |
| `FORGE_QTILED_CHECK` | `cuda_tiled_prefill.cu:621` | tiled prefill 自检 |
| `FORGE_KV_STORAGE_MODE=paged` | `request_scheduler.cpp:200` | 调度器 KV 模式 |
| `FORGE_SCHED_LPM=1` | `request_scheduler.cpp`（`sched_lpm_from_env`） | **WP1 / §10.1**：`schedule()` 按最长共享 radix 前缀优先（默认 OFF = FIFO）；实例级 `set_lpm_enabled()` / Python `lpm_enabled` 覆盖 |
| `FORGE_SCHED_PREFILL_BUDGET=N` | `request_scheduler.cpp`（`sched_prefill_budget_from_env`） | **WP1 / §10.1**：单步全体 Prefilling 的 forward token 软上限，0/默认 = 不限；实例级 `set_prefill_step_budget()` / Python `prefill_step_budget` 覆盖 |
| `FORGE_SCHED_BACKLOG=N` | `server_state.cpp`（`start_batch_driver`） | **WP1 / §10.1 / 决策点 7**：解耦 429 准入上限与 scheduler 活跃上限 `max_num_seqs`——`admission_cap = max_num_seqs + backlog`，使 LPM 开启时溢出请求进入**有界 waiting 积压**（而非 429），LPM 才有候选可挑最长前缀。`backlog` 默认 0（历史「溢出即 429」行为不变，零默认影响）；`FORGE_SCHED_LPM=1` 时默认 `=max_num_seqs`（积压深达活跃窗口）；`FORGE_SCHED_BACKLOG` 可显式覆盖。仅 batch 路径生效 |
| `FORGE_NO_SPARK25_BATCH=1` | `spark25_engine.cpp`（`batch_decode_supported`） | **WP1 / §10.1**：强制 Spark25 回退逐序列 decode（批式 A/B 基线 / 紧急回退）；默认批式 ON |
| `FORGE_NO_SWA_PAGE_SCALING=1` | `kv_storage.cpp`（`swa_pool_pages`） | **WP1 / §10.1**：SWA 层页池回到旧 `min(swa_pages+1,page_cap)` 单序列公式（修复前后 A/B / 显存吃紧时紧急回退）；默认用并发感知的 `swa_layer_page_cap()` |
| `FORGE_DUMP_REQ` | `server_routes.cpp:445` | 请求转储 |

**不存在**：`FORGE_LOGITS_DEBUG`、`FORGE_RUNTIME_PROFILE`、`FORGE_KIT_LAYER`（M4 已删，由 `FORGE_NO_KIT_LAYER` 取代）、`supports_device_path` 系列接口，以及 `FORGE_ATTN_BACKEND=auto|scalar|vectorized|mma|paged` 这类原计划取值（M5 实际用后端名，见上表）。`FORGE_ATTN_BACKEND` 与 `FORGE_NO_ATTN_DST` 均**存在**。

**GitHub Actions 变量 / secrets（非 env，见 §9.9）**：`vars.FORGE_GPU_NIGHTLY_ENABLED=1` 启用 GPU nightly（未设置时 job skipped）、`vars.FORGE_GPU_CUDA_ARCH` 覆盖 `CMAKE_CUDA_ARCHITECTURES`（默认 `86;89`）、`vars.FORGE_M3_MODEL` 或 `secrets.FORGE_M3_MODEL_PATH` 启用 M3b batch-decode A/B。runner label `[self-hosted, gpu]`。

**`/api/metrics` 新增键（§9.11，非 env）**：`batch.batched`（走批处理的请求数）、`batch.fallback`（回退到串行路径的总数）、`batch.by_reason.<token>`（按 `batch_fallback_reason_name()` 稳定 token 分类，含 `none` = eligible）。原因同时出现在 `FORGE_LOG_LEVEL=info` 的 `[batch] fallback reason=<token> (<detail>)` 日志中。这些是**路由诊断**，刻意不计入 `totals.rejected`（那是 429/400/500）。

## 附录 C：验证命令速查

```
# WP0（与 CI 的 build-linux job 一致）
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DFORGE_BUILD_TESTS=ON
cmake --build build -j
ctest --test-dir build -N
ctest --test-dir build \
  -R '^(args|scheduler-context|batch-graph-tiers|batch-fallback|batch-request-lifecycle|prefix-cache-seq-collision|server-session|metrics|f16-gemv|kvmem-working-set|kv-sizing|kv-offload|kv-defrag|qwen35-recurrent|gdn-reference|conv1d-reference|dequant-reference|generic-kernels|dtype-contract|tool-dialects|tool-registry|f16-subnormal)$' \
  --output-on-failure --no-tests=error
python -m pytest tests/ -v -k "not tinyllama and not gpu"

# M0 的 A/B 脚本（需模型；未设置 FORGE_AB_MODEL 时 pytest 自动 skip）
FORGE_AB_MODEL=/path/model.gguf python tests/test_ab_greedy_text_diff.py --rounds 3
FORGE_AB_MODEL=/path/model.gguf python tests/test_graph_gate_no_capture_bitwise.py --rounds 3
FORGE_AB_MODEL=/path/model.gguf python tests/test_ab_greedy_text_diff.py \
  --env-b FORGE_NO_CAPTURE=1 --extra-arg --cuda-graph

# M2：HTTP 并发 SSE（需模型；未设置 FORGE_SERVER_MODEL 时 pytest 自动 skip）
FORGE_SERVER_MODEL=/path/model.gguf python -m pytest tests/test_server_http.py -v

# §9.11：批处理回退可观测（host-only 单测无需模型；端到端需模型）
ctest --test-dir build -R '^batch-fallback$' --output-on-failure
FORGE_SERVER_MODEL=/path/model.gguf python3 -m pytest tests/test_batch_fallback_http.py -v
# 手工看诊断：启服务时带 --dashboard + FORGE_LOG_LEVEL=info，然后
curl --noproxy '*' -s http://127.0.0.1:9090/api/metrics | python3 -m json.tool | grep -A12 '"batch"'
# 手工开启服务端连续批处理（须同时 --paged-kv）
FORGE_SERVER_BATCH=1 ./build/forge-server -m /path/model.gguf --paged-kv -c 256 --port 8080

# M3：批量 decode 图 A/B（需 GPU + RopeType::NeoX 模型；未设置 FORGE_M3_MODEL 时 skip）
FORGE_M3_MODEL=/path/llama-q2_k.gguf python -m pytest tests/test_batch_graph_gpu.py -v
# 手工对照（FORGE_LOG_LEVEL=info 会输出 captured / reserved / over_cap 汇总）
FORGE_LOG_LEVEL=info FORGE_BATCH_GRAPH=flat ./build/forge-server -m /path/neox.gguf --paged-kv -ngl 99 -c 256
FORGE_LOG_LEVEL=info FORGE_BATCH_GRAPH=1   ./build/forge-server -m /path/neox.gguf --paged-kv -ngl 99 -c 256

# WP1 / WP4：图与批量 A/B
FORGE_NO_CAPTURE=1 ... / FORGE_BATCH_GRAPH=flat ... / FORGE_BATCH_GRAPH=1 ...

# WP2：计算路径与数值
FORGE_MATMUL_PATH=mmq ... / FORGE_MATMUL_PATH=tc ... / FORGE_TC_CHECK=1 ...
python tools/generate_gemv_instances.py --check    # manifest 漂移检查（CI 已在跑）

# WP3：后端一致性
ctest --test-dir build -R 'attn-|mixed-attn|paged-kv|mma-prefill' --output-on-failure

# §9.13：Q4_K 绝对精度网（独立 GGUF 解码器 + 独立 FP32 golden；CUDA）
ctest --test-dir build -R '^(q4k-quant-abs|q4k-decode-poc|attention-backends)$' --output-on-failure
# 真实 Spark2_5 A/B：默认(AUTO) vs forced fused，必须有 q4_k KV 才 capable；
# 用 FORGE_ATTN_DEBUG=1 取证实际选中的 path（不设则看不到，易假绿）
M=/path/Spark-X2.6-4B-Q4_K_M.gguf; P="The capital of France is"
FORGE_ATTN_DEBUG=1 ./build/forge-cli -m "$M" --kv-cache-dtype q4_k -p "$P" -n 96 --temp 0 -c 2048
FORGE_ATTN_DEBUG=1 FORGE_ATTN_BACKEND=fused_q4_k ./build/forge-cli -m "$M" --kv-cache-dtype q4_k -p "$P" -n 96 --temp 0 -c 2048
FORGE_ATTN_DEBUG=1 FORGE_ATTN_BACKEND=fp32_materialize ./build/forge-cli -m "$M" --kv-cache-dtype q4_k -p "$P" -n 96 --temp 0 -c 2048
# 文本比对：提取 "Startup total:" 之后、计时行 "[" 之前；计时行取 decode t/s

# §9.14：fp16 subnormal 回归网（纯 CPU、无模型、无 GPU）
ctest --test-dir build -R '^(f16-subnormal|paged-kv-numerics)$' --output-on-failure

# M8 / §9.10：MMA prefill 扩面两臂 A/B（默认 arm 必须逐位不变）
ctest --test-dir build -R '^(mma-prefill-ref|attn-fp16)$' --output-on-failure
FORGE_MMA_PREFILL_HD=1 ctest --test-dir build -R '^(mma-prefill-ref|attn-fp16)$' --output-on-failure
# 内核级性能 A/B（CUDA event、交替 best-of-5；不进 ctest）
./build/tests/forge-bench-mma-prefill-hd 5

# M5：三个后端验证测试（attention-oracle 需 GPU + golden；无 golden 时 SKIP）
ctest --test-dir build -R 'attn-backend-selector|attention-backends|attention-oracle' --output-on-failure

# §9.9 层 1：PR 必跑的 golden 自检（纯 numpy，无 GPU / torch / flashinfer / Forge 构建）
python3 tests/oracle/verify_oracle_golden.py                 # 默认 tests/oracle/golden/
python3 tests/oracle/verify_oracle_golden.py build/oracle    # 校验 ctest 实际消费的目录
# 生成 / 重生成 golden（需 torch + flashinfer；生成器内置 CPU FP32 自检，
# FlashInfer 不支持的 head_dim 自动回退 torch FP16 SDPA，见 §9.8）。
# 重生成后必须 cp 回 tests/oracle/golden/ 并跑上面的自检，否则版本化资产会漂移。
python3 tests/oracle/gen_oracle.py --out build/oracle
python3 tests/oracle/gen_oracle.py --out build/oracle --only hd96
FORGE_ORACLE_DIR=/path/to/oracle ./build/tests/forge-attention-oracle-test /path/to/oracle

# §9.9 层 2：GPU nightly（需 self-hosted GPU runner + 变量；也可 workflow_dispatch）
# 本地等价流程：stage golden -> 自检 -> 显式 replay 断言不 SKIP -> 全量 ctest
mkdir -p build/oracle && cp tests/oracle/golden/attn_oracle_*.bin build/oracle/
python3 tests/oracle/verify_oracle_golden.py build/oracle
./build/tests/forge-attention-oracle-test build/oracle 2>&1 | tee oracle_run.log
! grep -q 'SKIP: no oracle files' oracle_run.log
ctest --test-dir build -j8 --output-on-failure || ctest --test-dir build --rerun-failed --output-on-failure

# 性能报告（wall-clock，多轮）
python -m report.runner
```
