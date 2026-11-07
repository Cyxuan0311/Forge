# 对标 SGLang 的差距分析与优化实施规划

> 状态：**M0、M1、M2、M3、M3b、M4 已落地；既有 graph-vs-imperative 回归已修复（2026-11-06）；2026-11-07 补齐 kit 全架构默认化、图路径 FP16 KV 逐位一致、KV cache 默认全入口 f16；WP2（整体）、WP3（主体）、WP4 方案 B、WP1 阶段 2b 仍待实施**　|　基线：当前工作树，2026-11-07　|　语言：简体中文（暂无英文版）
>
> 本文所有路径相对仓库根目录；行号为上述基线的快照，**改动时以函数名/符号名为准**。
> §4 的 M0、§5 的 WP1 阶段 0/1/2/3 已按本文实施并验证；§9.5 记录图路径回归的根因与修复，§9.6 记录 KV 默认值与 FP16 KV 图路径收尾，§9.7 记录 qwen3vl 图路径 -20% 开销的根因与修复（均为 2026-11-07）；**剩余待办清单见 §10.1**。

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

| WP | 名称 | 性质 | 收益 | 风险 | 优先级 | 状态（2026-11-07） |
|---|---|---|---|---|---|---|
| WP0 | 测试与 CI 固化 | 工程保障 | 把手工验证变成防回归网 | 极低 | **P0，前置** | **基本完成**：host-only ctest 18 项 + 2 个 A/B 脚本 + HTTP 用例；缺 GPU CI |
| WP1 | `RequestScheduler` ↔ `forge-server` 接线 | 已有代码接线 | 吞吐随并发增长 | 中 | **P0** | **阶段 0–3 完成**（M1/M2/M3/M3b）；阶段 2b 待做 |
| WP2 | 量化格式扩展 | 新能力 | 扩大可加载模型面 | 中高 | P2 | **未启动**（M6） |
| WP3 | Attention 后端抽象与优化 | 新抽象 + 优化 | 可维护性 + prefill 提速 | 中 | P1 | **主体未启动**（M5）；优化项 1/2 部分完成 |
| WP4 | CUDA Graph 门控稳健化 | 健壮性 | 捕获覆盖率、可诊断性 | 中高 | P1 | **低成本项完成**（M4）；根治 all-or-nothing 未做 |

一句话结论（原基线）：**最痛的短板不是缺内核，而是已经写好的连续批处理调度器没有接进服务端**；其次是这些手工验证没有固化进 CI。

> **2026-11-07 更新**：上述两项最痛短板均已解决 —— 调度器已由 M2 接入 `forge-server`（`FORGE_SERVER_BATCH=1` + `--paged-kv`，默认关闭），验证已由 M0 固化进 CI。**当前最痛的短板已变为**：WP1 阶段 2b（并发路径仍不支持 session/radix/tools/多模态）、WP2/WP3 两个未启动的工作包，以及 GPU CI 基础设施缺失。完整清单见 §10.1。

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
| `FORGE_ATTN_*` | **不存在**（只有 `FORGE_NO_ATTN_DST`） | `src/core/compute_graph.cpp:446` |
| `FORGE_KIT_LAYER`（M4 早期 opt-in，已删） | **`FORGE_NO_KIT_LAYER=1`**（全局回退，kit 默认 ON） | `llama_graph_builder.cpp:43`、`lfm_graph_builder.cpp:71`、`qwen35_graph_builder.cpp:72`、`spark25_graph_builder.cpp:25` |

完整开关清单见附录 B。

### 2.5 已有测试基座（别重复造）

`tests/test_prefix_cache.py:166-192` 已有双请求并发交错 + `prefix_cache_hits>=2`；`tests/test_advanced_features.py:230-286` 有 submit/step/abort/reset；`tests/test_chunked_prefill.py` 有分块 prefill；`tests/test_attention_backend_parity.cpp:133` 有后端一致性门限（maxabs≤1e-4）。

> **2026-11-07 校正**：原文所称「缺服务层 HTTP 并发测试与 CI 里的 ctest」已由 M0/M1/M2/M3 补齐 —— `tests/test_server_http.py`（M2，3/3）、`tests/test_scheduler_m1.py`（M1，8 例）、`tests/test_scheduler_context.cpp`、`tests/test_batch_graph_tiers.cpp`、`tests/test_ab_greedy_text_diff.py`、`tests/test_graph_gate_no_capture_bitwise.py`，以及 `build.yml` 的 host-only ctest 白名单（现 18 项）。**当前仍缺**：self-hosted GPU runner / nightly GPU job 启用（占位已加但 `if: false`）、§9.2 用例 5/6。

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
| 测试/CI | 73 个 ctest（M0 前 62）；CI 已跑 18 项 host-only 白名单，GPU/nightly 仍缺 | 113 workflows + 2613 测试文件 | WP0（部分） |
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
   `args | scheduler-context | batch-graph-tiers | server-session | metrics | f16-gemv | kvmem-working-set | kv-sizing | kv-offload | kv-defrag | qwen35-recurrent | gdn-reference | conv1d-reference | dequant-reference | generic-kernels | dtype-contract | tool-dialects | tool-registry`（M0 时 16 项，M1 加 `scheduler-context`、M3 加 `batch-graph-tiers` 后为 **18 项**）。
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
- 尚未做：self-hosted GPU runner / **启用的** nightly job。M3b 已加入 `nightly-gpu-batch-graph` 占位（`build.yml:452`，`if: false`，需 self-hosted runner + `FORGE_M3_MODEL` secret 才启用），但 GPU **ctest 全量回归仍无 CI 覆盖**（§11 决策点 5 仍未决）。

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

**未做（阶段 2b）**：把 session/radix/tools/多模态/KVMem 迁进并发路径、统一两套 `PrefixCache`、按请求分片的 `PerfProfiler`、结果里的 `prefill_ms` 与 `spec_stats`。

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
- **nightly GPU job 占位**：`build.yml` 新增 `nightly-gpu-batch-graph`（默认 `if: false`，self-hosted GPU runner + `FORGE_M3_MODEL` secret 启用），固化 M3/M3b 的 flat/1 A/B 到 CI。

批量能力约束（`transformer_engine.cpp:706-725`）：`batch.is_decode() && size>1 && !all_logits && paged KV && 全层同 CUDA 设备 && batch_decode_supported`；`generic_engine.cpp:165-190` 另排除 SWA / MoE / sinks / qk-norm / 非 RMSNorm / embed-scale。基类 `engine_factory.cpp:109-150` 是逐序列 fallback，返回 `[n_seq, vocab]` CPU logits。

### 优化项（接线后按序）

1. **消除双份 radix / 双份 KV pool**（**部分完成，状态需更正**）：M1 的注入构造已让 scheduler 复用 `InferenceContext`/engine/KV pool，**单份 KV pool 达成**；但服务端 `PrefixCache` 与 scheduler 自带的仍是两套 radix（`server_state.cpp:320` 注释明示），M2 并发路径也未复用服务端 radix。**原标注「阶段 0 顺带完成」过于乐观**，统一两套 radix 仍属阶段 2b（见 M2「未做」）。
2. **动态 bs 与图档位（M3 已完成）**：`batch_graph_runner.cpp` 原在 `tier > rows_buf_` 时销毁全部 exec 重建。现由 scheduler 注入 `max_num_seqs`，一次性按 `tier_for(max_num_seqs)` 预留稳定缓冲；详见下方「实施状态（M3）」。
3. **调度策略**（**未完成**）：`schedule():604-634` 仍是 FIFO + 固定 `max_num_seqs_`，`try_swap_out()` 仍是整序列换出；未见单步 prefill token 预算 / LPM 优先共享前缀请求的实现。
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
| R12 | 开启并发后 session / 服务端 radix / tools / KVMem / PerfProfiler 仍非线程安全 | **已缓解**：`batch_request_supported()` 把这些请求回退到原串行路径；阶段 2b 逐个迁移 |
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

`src/model/model_loader.cpp:5-44` 的注册表只有 gguf/ninf，**不支持 safetensors/pt**。支持 HF 格式要先写 loader + config 元数据（group-size / zero-point / act-order），成本远高于内核本身。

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
- `AttentionBackend::TensorCore` 在 `include/forge/attention_selector.h:104-110` 是**死占位**；但 `flash_attn_gqa_kernel_mma_fp16`（`cuda_flash_attn.cu:1515`）**已实现**，只在 `hd=64 && causal && !mask` 的 FP16 prefill 走（`:1706-1715`），decode M=1 明确是 SIMT（`:653` 注释 "no TensorCore"）。因此"补 TensorCore"主要是接通已有 MMA 通路并扩 head_dim，不是从零写 kernel。
- `fa_params` 布局（`graph_decode_kit.cpp:355-372`）：`[0]nh [1]nkv [2]hd [3]causal [4]is_cuda [5..6]kv_len [7..8]dev_dyn [9]槽号`。图里 K/V 是占位输入，真实 store 由 `CPY_K` 把指针烤进 params 写入（`graph_decode_kit.cpp:137-157`），ring 层靠 `RING_GATHER`（`:104-118`）整窗拷成连续缓冲。

> **2026-11-07 状态：本节 WP3 主体（对应 M5）尚未启动。** `FORGE_ATTN_BACKEND` / `AttnLauncher` / `choose_attention_backend()` / `backend_capable()` 全库 0 命中（仅本文提及）；`AttentionBackend` 枚举仍是占位。下表优化项 2 因 §9.6 的 FP16 KV 工作而**部分完成**，详见表后校正。

### 实施：最小抽象（默认行为逐位不变）

1. `attention_selector.h/.cpp` 增 `AttnLauncher{DecodeFn, PrefillFn, Caps}` 表、`choose_attention_backend()`、`backend_capable()`（hd 集 / sinks / paged / capture-safe）；env `FORGE_ATTN_BACKEND=auto|scalar|vectorized|mma|paged`，仿 `kernel_selector.cpp:294-296` 一次 static 读取。
2. **只在两处插入**：`attention_executor.cpp:715` 之后、`op_kernels.cpp:1181/906`。`fa_params` 布局、`dev_dyn` 槽位、builder 全部不动（`op_kernels.cpp:1173-1180` 是 legacy 的超集，兼容）。
3. 图路径硬约束：新后端须列入 `graph_cuda_runner.cpp:17 is_graph_safe_op` 白名单；无 cudaMalloc / host 同步 / 闭包；kv_len、pos 只能从 `dev_dyn + params[9]` 读（`graph_runtime.cpp:157-184`，host 补丁对已捕获图无效）；认 K/V stub + `CPY_K` / `RING_GATHER`；写 prealloc dst，能力不足回落 legacy。
4. 未设 env / 非法值 → 原 path + 原 launcher，保证 A/B 基线逐位不变。

### 优化项（按收益/风险）

| 序 | 优化 | 收益 | 风险 |
|---|---|---|---|
| 1 | 统一 head_dim caps 表：`src/operators/cpu/attention.cpp:760` 缺 16/32 而 launcher `cuda_flash_attn.cu:562-568` 支持；`attention_selector.cpp:241-310` 名表漏 7 项返回 UNKNOWN | 正确性 + 可观测 | 低，**先做** |
| 2 | 给 FP16/BF16/paged decode launcher 补 `const int64_t* dev_kvlen`（现仅 `cuda_flash_attn.cu:578/611` 三个 FP32 重载支持） | 解锁图路径下非 FP32 后端 | 中 |
| 3 | 接通 MMA prefill 到 >64 head_dim | prefill 提速 | 中，需数值对齐 |
| 4 | 去掉 `RING_GATHER` 整窗 D2D（`cuda_quant.cu:2843`），改 kernel 按 `pos%window` 直索 store | 每步每 ring 层省 `window*kv_dim*4B` | 中高，须保逻辑序与窗口夹紧 |
| 5 | paged 直索引扩面（`attention_selector.cpp:160-171` 非对称 KV 仍在物化并 warn） | 省 FP32 物化 | 高 |

**优化项进度校正（2026-11-07 代码核实）**：

| 序 | 当前状态 |
|---|---|
| 1 | **部分完成**：`attention.cpp:760` 的 CUDA decode caps 已从 `64/96/128` 扩到 `64/96/128/256/512`（但 16/32 仍缺，与 `cuda_flash_attn.cu` 不一致）；`attention_path_name()`（`attention_selector.cpp:241-310`）名表已大幅补全 —— 上表（基线描述）称「漏 7 项」，当前实测只漏 **3 项**（`CUDA_FUSED_MIXED_DECODE` / `CUDA_PAGED_MIXED_DECODE` / `CUDA_PAGED_MIXED_PREFILL` → 返回 UNKNOWN）。M5 的「统一 caps 表」尚未做。 |
| 2 | **FP16 部分完成，其余未做**：§9.6 已为 `launch_fused_flash_attention_gqa_decode_f16` 新增 `_dyn` 重载（内核读 `dev_kvlen`），并让 `flash_attn_gqa_kernel_dst` 按 K/V dtype 派发 FP16 快通道 → 图路径默认 FP16 KV 与命令式逐位一致。BF16 / paged decode launcher 的 `dev_kvlen` 仍缺。 |
| 3 | **未做**：MMA prefill 仍限 `hd=64 && causal && !mask`。 |
| 4 | **未做，且已确认架构阻挡**：图路径 K/V 是占位 stub，真实 store 指针只烤进 `CPY_K` 的 op_params；注意力节点拿不到真实 store。去掉 `RING_GATHER` 需先把真实 store 指针透传给注意力节点（类 `dev_dyn` 机制），属 KV 输入绑定重构，不是 kernel 小改。`RING_GATHER` 仍在 `graph_decode_kit.cpp` / `op_kernels.cpp`。 |
| 5 | **未做**：`attention_selector.cpp:165-170` 非对称 KV 仍物化并 warn。 |

### 测试与验收

- ctest：`attn-backend-parity`（maxabs≤1e-4）、`attn-fp16`（`tests/test_attention_fp16.cpp:350-362` eager/capture/replay 逐位）、`attn-bf16`、`attn-fp8-prefill`、`mixed-attn`、`paged-kv-numerics`、`kv-paged-mirror`。
- 关：`FORGE_NO_ATTN_DST`（`compute_graph.cpp:446`）、`FORGE_NO_DYN_PARAMS`（`graph_runtime.cpp:69`）、`FORGE_NO_DST` / `FORGE_NO_MATMUL_DST`。
- 新增 `test_attention_backend_selector_parity`：强制新旧后端同输入，max_abs / cosine 达标，非法 head_dim **显式报错**而非静默走错路径。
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

1. （**M4 已完成，2026-11-07 收口**）kit 已新增 `emit_decode_layer(bctx, kcfg)` 全层模板 + `CaptureCapability` / `query_layer_capture_capability()` 显式捕获能力声明；`DecodeLayerHooks` 注入架构差异（`use_attn_qkv_accessors` / `use_qk_norm` / `attn_gate` / `attn_gate_from_q_split` / `post_attn_norm` / `ffn_gelu` / rope 与 ffn 覆盖）。**`FORGE_KIT_LAYER` opt-in 门控已删除，改为 `FORGE_NO_KIT_LAYER=1` 全局回退开关，kit 默认 ON**；llama / lfm2 / lfm3 / spark25 / qwen35 全架构默认接入，逐架构 A/B（`-n 96 --temp 0`）默认 vs 回退文本逐位一致。刻意保留手写边界：qwen35 linear-attn（GDN）、lfm shortconv（结构非 GQA）。方案 B 按层降级（eager island）**仍未实施**，`query_layer_capture_capability()` 仅作为其基础原语就位。
2. （**M4 已完成**）`is_compatible`（`graph_cuda_runner.cpp`）已从 bool 改为返回结构化 `GraphCompatResult`（首个坏节点索引 + 拒因 + 节点名）；节点名统一带层号 `L{layer}:`，日志直接指出哪层/哪个节点导致降级，且删除了原 `try_replay_or_capture` 里重复的诊断循环；新增 `reject_count()` / `last_reject_reason()` 统计。

**根治 all-or-nothing（二选一，推荐 B）**

- **方案 A 分片 graph**：按层切段，每段独立 Runner + `graphExec` + boundary buffer；`GraphKey`（`include/forge/inference/graph/graph_key.h:20-33`）加 `layer_begin/end/segment_id`，`CudaGraphKey` 加段范围，slot patch 按段过滤，KV store 烤入指针与 `note_graph_write` 按段记账，`decode_input_buf_` 泛化为每段入口。代价：exec×N、段间 event 同步、warmup×N、显存与捕获耗时上升。
- **方案 B 按层降级（推荐）**：不兼容层作为 eager island，兼容的连续层合成一个捕获段。需要 `ComputeGraph::execute_range()`、`GraphKey.capture_ranges` 位图、per-layer `capture_capability`。host 调度与边界同步仍在，但 graphExec 少、能直接复用现有闭包 builder，改动面小于 A。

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

| # | 用例名 | 断言 | 状态（2026-11-07） |
|---|---|---|---|
| 1 | `test_scheduler_interleaved_two_sessions` | A/B 交替 submit，各自输出与单独跑逐 token 相同（防串扰） | **已落地** `tests/test_scheduler_m1.py:130`（M1 8/8） |
| 2 | `test_prefix_hit_under_concurrent_batch` | 4 请求共享前缀同批，`prefix_cache_hits>=3` 且 4 份 `output_tokens` 全等 | **已落地** `tests/test_scheduler_m1.py:176` |
| 3 | `test_abort_mid_decode_releases_kv` | step 2 次后 `abort(rid)`，`num_active` 递减、KV 页归还、其余请求仍 `Finished` | **已落地** `tests/test_scheduler_m1.py:150` |
| 4 | `test_server_http_concurrent_sse_abort`（新 `tests/test_server_http.py`） | subprocess 起 server，4 并发请求断言 4 个 `[DONE]`、TTFT 有界；提前断连后 metrics `Aborted`+1 | **已落地** M2 3/3 |
| 5 | `test_quant_format_gemv_parity` | 新 dtype 反量化 vs FP32 golden，GEMV / prefill 余弦过门限 | **未做**（全库 0 命中，随 WP2/M6） |
| 6 | `test_attention_backend_selector_parity` | 新旧后端 max_abs / cosine 达标，非法 head_dim 显式报错 | **未做**（全库 0 命中，随 WP3/M5） |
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

---

## 10. 执行顺序与里程碑

| 里程碑 | 内容 | 预估 | Exit criteria |
|---|---|---|---|
| M0（已完成） | WP0：CI 开 host-only ctest + 两个 A/B 脚本 | 0.5–1 人日 | PR 上 ctest 稳定通过；A/B 脚本能判定 IDENTICAL |
| M1（已完成） | WP1 阶段 0/1：共享 context + per-request 契约（`max_num_seqs=1`） | 2–3 人日 | 已达成：单请求逐 token 一致、用例 1/2/3 通过、完整 ctest 72/72 |
| M2（已完成） | WP1 阶段 2：共享调度线程 + per-request 队列 + SSE/abort | 4–6 人日 | 已达成：4 并发 SSE 与基线逐字一致、ON/OFF 文本一致、断开可恢复；HTTP 用例 3/3 |
| M3（已完成） | WP1 阶段 3 + 优化 1/2：批量图档位稳定化与可观测 | 2–3 人日 | 已达成：host 单测 + GPU `flat`/`1` 逐字一致、一次性预留、`over_cap=0`、ctest 73/73；正式 TPOT/P99 报告留给 M3b |
| M0（已完成） | WP0：CI 开 host-only ctest + 两个 A/B 脚本 | 0.5–1 人日 | PR 上 ctest 稳定通过；A/B 脚本能判定 IDENTICAL |
| M1（已完成） | WP1 阶段 0/1：共享 context + per-request 契约（`max_num_seqs=1`） | 2–3 人日 | 已达成：单请求逐 token 一致、用例 1/2/3 通过、完整 ctest 72/72 |
| M2（已完成） | WP1 阶段 2：共享调度线程 + per-request 队列 + SSE/abort | 4–6 人日 | 已达成：4 并发 SSE 与基线逐字一致、ON/OFF 文本一致、断开可恢复；HTTP 用例 3/3 |
| M3（已完成） | WP1 阶段 3 + 优化 1/2：批量图档位稳定化与可观测 | 2–3 人日 | 已达成：host 单测 + GPU `flat`/`1` 逐字一致、一次性预留、`over_cap=0`、ctest 73/73；M3b 完成 LRU 硬上限与 nightly 占位 |
| M4（**已完成**） | WP4 低成本项：拒因可诊断 + kit 模板化 | 3–5 人日 | **已达成**（2026-11-07）：`is_compatible` 改返回结构化 `GraphCompatResult`（首个坏节点 + 拒因 + 带层号 `L{layer}:` 节点名）；kit 新增 `CaptureCapability` / `query_layer_capture_capability()` / `emit_decode_layer()` 全层模板 + `DecodeLayerHooks`；**旧 `FORGE_KIT_LAYER=1` opt-in 门控已删，改为 `FORGE_NO_KIT_LAYER=1` 全局回退、kit 默认 ON，llama/lfm2/lfm3/spark25/qwen35 全架构默认接入**，逐架构 A/B 文本逐位一致。`graph-fp16/bf16/attn/e2e` 全过；`FORGE_GRAPH_DEBUG` 下每层未捕获原因可诊断 |
| M5（**未启动**） | WP3：caps 表统一 + `FORGE_ATTN_BACKEND` 抽象 | 3–5 人日 | 默认逐位不变；`attn-backend-parity` 通过。当前 `FORGE_ATTN_BACKEND` / `AttnLauncher` 全库 0 命中；§7 优化项 1 仅部分完成（caps 已扩 256/512、名表仍漏 3 项） |
| M6（**未启动**） | WP2：manifest 收编 + 加载侧格式转换 | 3–5 人日 | 新格式可加载且 `dtype-contract` 通过。当前 `kernel_selector.cpp:69` 仍有 `idx >= 20` 硬编码截断；§9.2 用例 5 未做 |
| M7（可选，**未启动**） | WP4 方案 B 按层降级 / WP2 FP8 block-wise / WP3 MMA 扩面 | 各 5–10 人日 | 单独立项，逐项 A/B。`execute_range` / `capture_ranges` 全库 0 命中 |

依赖关系：`M0 → M1 → M2 → M3`；`M4/M5/M6` 可在 M0 之后并行（M4 已完成）；M7 各自独立评估。

### 10.1 未完成清单（2026-11-07 代码核实）

按 WP 分组，`[ ]` = 未启动 / 未完成，`[~]` = 部分完成，`[x]` = 已达成（或已决策不做）；§9.2 用例 5/6 在多个 WP 下重复出现是因其分别服务不同工作包：

**WP0（测试与 CI）**
- `[ ]` self-hosted GPU runner / **启用的** nightly GPU ctest。`nightly-gpu-batch-graph` 占位已加（`build.yml:452`）但 `if: false`；GPU 用例全量回归仍无 CI 覆盖。
- `[ ]` §9.2 用例 5 `test_quant_format_gemv_parity`、用例 6 `test_attention_backend_selector_parity`（分别随 M6 / M5）。
- `[x]` 已达成：host-only 白名单 18 项、两个 A/B 脚本、HTTP 并发 SSE 用例。

**WP1（连续批处理）**
- `[ ]` 阶段 2b：session / radix / tools / 多模态 / KVMem tiered 迁进并发路径；`batch_request_supported()` 目前把这些请求回退原串行路径（M2 已缓解，未根治）。
- `[ ]` 统一服务端与 scheduler 的两套 `PrefixCache`（双份 radix + ref_count 隐患），并解决 R1 seq_id 映射。
- `[ ]` 按请求分片的 `PerfProfiler`（R5）；结果字段 `prefill_ms` / `spec_stats`（R7，当前并发路径 `prefill_ms` 为 0、`decode_ms` 用墙钟）。
- `[ ]` 调度策略：单步 prefill token 预算 + LPM 优先共享前缀；`schedule()` 仍 FIFO、整序列 swap。
- `[x]` 已达成：阶段 0/1/2/3、采样器隔离、动态 bs 图档位、`FORGE_BATCH_GRAPH` 三态与 LRU 硬上限。

**WP2（量化格式扩展，整体未启动）**
- `[ ]` 加载侧格式转换（`select_quant_type` / `requant_tensor` 已存在，但未接入任何新格式）。
- `[ ]` 前置重构：`cuda_mmq.cu` 的 `mmq_dispatch[20]` + `kernel_selector.cpp:69` 的 `idx >= 20` 收编进 `kernel_manifest.yaml` 单一真相源。
- `[ ]` FP8 block-wise（128×128 tile / E8M0）、FP4 KV / NVFP4。
- `[ ]` §9.2 用例 5。
- 备注：`kernel_manifest.yaml:87` 已含 IQ3_XXS 条目，其 tensor-core prefill 已单独验证，但**不属于**本 WP 的「新增格式 / manifest 收编」，不计为 M6 进度。

**WP3（Attention 后端抽象，主体未启动）**
- `[ ]` `AttnLauncher` 表 / `choose_attention_backend()` / `backend_capable()` / `FORGE_ATTN_BACKEND`（全库 0 命中）。
- `[~]` 优化项 1 caps 表统一：`attention.cpp:760` 已扩 256/512，16/32 仍缺；`attention_path_name()` 仍漏 3 项（`CUDA_FUSED_MIXED_DECODE` / `CUDA_PAGED_MIXED_DECODE` / `CUDA_PAGED_MIXED_PREFILL`）。
- `[~]` 优化项 2 `dev_kvlen`：FP16 fused decode 已补齐（§9.6）；**BF16 / paged decode 仍缺**。
- `[ ]` 优化项 3 MMA prefill 扩到 >64 head_dim。
- `[ ]` 优化项 4 去掉 `RING_GATHER`：**已确认架构阻挡**（K/V 是占位 stub，真实 store 指针只烤进 `CPY_K` 参数），需先重构 KV 输入绑定，不宜按「kernel 小改」立项。
- `[ ]` 优化项 5 paged 非对称 KV 直索引（仍在 FP32 物化并 warn）。
- `[ ]` §9.2 用例 6。

**WP4（CUDA Graph 稳健化）**
- `[ ]` 根治 all-or-nothing：方案 B 按层降级（推荐）或方案 A 分片 graph；`ComputeGraph::execute_range()` / `GraphKey.capture_ranges` / island 边界同步全库 0 命中。`query_layer_capture_capability()` 基础原语已就位。
- `[ ]` §11 决策点 2（A/B 选型）与「每层 island 边界同步 host 开销」测量。
- `[x]` prefill 图化：**本文已决策不做**（理由见 §8），维持 decode-only —— 不计为待办。
- `[x]` qwen3vl 图路径 -20% 开销：**已修复**，根因是 `emit_ffn` 的 Q3_K 融合门控缺失（§9.7）；修复后 ON 与命令式持平，文本逐位不变。
- `[ ]` Q2_K/Q2_K FFN up 融合仍为 `FORGE_Q2K_FFN_FUSED=1` opt-in：需先做数值 A/B 确认能否默认开启（其融合点积与拆分 GEMV 不同）。
- `[x]` 已达成：拒因可诊断 + kit 全架构模板化（M4）。

**§11 未决决策点**：1（contiguous 路径，M2 已按建议回退，待正式关闭）、2（WP4 A/B）、3（HF safetensors）、4（量化分歧验收基线，fp16 已由 §9.6 消除、量化模型仍存在）、5（GPU CI runner）均**仍未正式决策**。

---

## 11. 未决决策点

1. **WP1 是否要保持 `--paged-kv` 之外的 contiguous 路径**？`BatchGraphRunner` 与 `batched_decode_gate` 都要求 paged；若保留 contiguous 请求，需要两条互斥执行路径，建议接线期对 contiguous 回退到原 `Generator`。（**2026-11-07**：M2 的 `batch_request_supported()` 已按此建议对不满足 paged 的请求自动回退原串行路径，行为已落地，但决策未正式签字关闭。）
2. **WP4 选方案 A 还是 B**？倾向 B（改动面小、复用闭包 builder），但需要先量一下"每层 island 边界同步"的 host 开销是否吃掉收益。（**仍未决**；`query_layer_capture_capability()` 已作为 B 的基础原语就位。）
3. **WP2 是否值得支持 HF safetensors**？若要，需先立项新 loader（不在本文工作包内）；若否，明确定位为"GGUF 生态引擎"并把文档写清楚。（**仍未决**。）
4. **量化数值分歧的验收基线**：量化模型在图路径/命令式之间已有 1-ulp 级晚期分歧（贪心下会分叉）。新格式验收应统一采用首步 logits 逐位一致 + N token 文本一致的双重门槛，避免把良性分歧误判为 bug。（**2026-11-07 更新**：默认 **FP16 KV** 的分歧已由 §9.6 的 FP16 store 直读彻底消除，图/命令式逐位 IDENTICAL；**量化权重模型**（Q8_0/Q6_K/Q5_K_M、Q4_K 等）的晚期分歧仍存在，双重门槛依然必要。）
5. **GPU CI runner**：host-only ctest 只能覆盖 CPU 与纯逻辑路径；捕获/量化/attention 的 GPU 回归需要 self-hosted runner 或 nightly，需确定基础设施。（**2026-11-07**：M3b 已加 `nightly-gpu-batch-graph` 占位但 `if: false`，基础设施仍未定，决策仍未决。）

---

## 附录 A：关键代码索引

**调度与服务**
- `include/forge/request_scheduler.h:33-113` — `GenerateRequest` / `RequestScheduler` 接口与分块 prefill 指标
- `src/inference/request_scheduler.cpp:192-219` — 自建 ctx（接线最大障碍）、`:306-601` step、`:604-634` schedule、`:680-744` swap、`:788-801` abort
- `include/forge/inference_batch.h:10-63` — batch item / `is_decode()`
- `src/inference/engine_factory.cpp:109-150` — 基类逐序列 fallback
- `src/inference/engines/transformer_engine.cpp:706-725` — `batched_decode_gate`、`:732-769` 批量 decode 与 `try_batch_graph`、`:1626-1627` `use_graph`
- `src/inference/graph/batch_graph_runner.cpp:43-90` — bs 分档 / exec 缓存 / 重建
- `src/server/server.h:9-11,315,326-330` — 串行模型、`inference_mutex_`、独立 `PrefixCache`
- `src/server/server_state.cpp:418-419,446-478,515-567,950-958,970-1049,1050-1108,1193-1197,1218-1249` — 服务端全流程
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

## 附录 B：env 开关（当前树实际名称）

| 开关 | 位置 | 用途 |
|---|---|---|
| `FORGE_NO_CAPTURE=1` | `graph_runtime.cpp:379` | 建图但不捕获/重放（图路径 A/B 基线） |
| `FORGE_NO_DYN_PARAMS` | `graph_runtime.cpp:69` | 关闭设备动态标量 |
| `FORGE_DUMP_GRAPH` | `graph_runtime.cpp:201` | 图结构转储 |
| `FORGE_STEP_GPU_TIME` | `graph_runtime.cpp:395` | 单步 GPU 时间（**仅诊断，per-step drain**） |
| `FORGE_SYNC_PROF` | `include/forge/perf_profiler.h:599` | 同步计时（会破坏捕获） |
| `FORGE_NO_KIT_LAYER=1` | `llama_graph_builder.cpp:43` 等 | 回退到手写 `build_layer`；kit 全层模板默认 ON（**取代已删的 `FORGE_KIT_LAYER`**） |
| `FORGE_GRAPH_DEBUG` | `graph_decode_kit.cpp:95` | 打印逐层捕获能力 / 未捕获原因 |
| `--kv-cache-dtype`（CLI 参数，非 env） | `cli_args.cpp:41` | 默认 **f16**（2026-11-07 全入口统一，见 §9.6） |
| `FORGE_LOGITS_DUMP` | `generator.cpp:316` | top-8 logits 转储 |
| `FORGE_LOG_LEVEL` | `src/server/server_main.cpp:272` | 日志级别 |
| `FORGE_BATCH_GRAPH=1 / =flat` | `batch_graph_runner.cpp:36`、`transformer_engine.cpp:757` | 批量 decode 图 / 无图基线 |
| `FORGE_NO_ATTN_DST` | `compute_graph.cpp:446` | 关闭注意力 dst 内核 |
| `FORGE_NO_DST` / `FORGE_NO_MATMUL_DST` | `compute_graph.cpp:443-445` | 关闭 dst 注入 |
| `FORGE_NO_SHARED_X` | `graph_decode_kit.cpp:323` | 关闭共享 x 量化 |
| `FORGE_NO_Q3K_FFN_FUSED=1` | `graph_decode_kit.cpp`（`emit_ffn`） | 否决 Q3_K/Q3_K、Q3_K/Q4_K 的 FFN up 融合（A/B 基线，见 §9.7） |
| `FORGE_Q2K_FFN_FUSED=1` | `graph_decode_kit.cpp`（`emit_ffn`） | Q2_K/Q2_K FFN up 融合 opt-in（会改变贪心轨迹，默认关闭） |
| `FORGE_NODE_GPU_TIME=1` | `compute_graph.cpp:321` | 逐 op CUDA event 计时（仅非捕获路径，span 含 launch gap） |
| `FORGE_MATMUL_PATH=mmq/tc/dp4a` | `kernel_selector.cpp:319` | 强制计算路径 |
| `FORCE_TC` / `FORCE_MMQ` / `FORGE_TC_CHECK` | `kernel_selector.cpp:327-330`、`matmul_cuda.cpp:409` | TC 强制与数值自检 |
| `FORGE_AUTOTUNE` | `kernel_selector.cpp:309` | 自动调优 |
| `FORGE_QTILED_CHECK` | `cuda_tiled_prefill.cu:621` | tiled prefill 自检 |
| `FORGE_KV_STORAGE_MODE=paged` | `request_scheduler.cpp:200` | 调度器 KV 模式 |
| `FORGE_DUMP_REQ` | `server_routes.cpp:445` | 请求转储 |

**不存在**：`FORGE_LOGITS_DEBUG`、`FORGE_RUNTIME_PROFILE`、`FORGE_ATTN_*`（除 `FORGE_NO_ATTN_DST`）、**`FORGE_KIT_LAYER`**（M4 已删，由 `FORGE_NO_KIT_LAYER` 取代）、**`FORGE_ATTN_BACKEND`**（WP3/M5 仍待实施）、`supports_device_path` 系列接口。

## 附录 C：验证命令速查

```
# WP0（与 CI 的 build-linux job 一致）
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DFORGE_BUILD_TESTS=ON
cmake --build build -j
ctest --test-dir build -N
ctest --test-dir build \
  -R '^(args|scheduler-context|batch-graph-tiers|server-session|metrics|f16-gemv|kvmem-working-set|kv-sizing|kv-offload|kv-defrag|qwen35-recurrent|gdn-reference|conv1d-reference|dequant-reference|generic-kernels|dtype-contract|tool-dialects|tool-registry)$' \
  --output-on-failure --no-tests=error
python -m pytest tests/ -v -k "not tinyllama and not gpu"

# M0 的 A/B 脚本（需模型；未设置 FORGE_AB_MODEL 时 pytest 自动 skip）
FORGE_AB_MODEL=/path/model.gguf python tests/test_ab_greedy_text_diff.py --rounds 3
FORGE_AB_MODEL=/path/model.gguf python tests/test_graph_gate_no_capture_bitwise.py --rounds 3
FORGE_AB_MODEL=/path/model.gguf python tests/test_ab_greedy_text_diff.py \
  --env-b FORGE_NO_CAPTURE=1 --extra-arg --cuda-graph

# M2：HTTP 并发 SSE（需模型；未设置 FORGE_SERVER_MODEL 时 pytest 自动 skip）
FORGE_SERVER_MODEL=/path/model.gguf python -m pytest tests/test_server_http.py -v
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
ctest --test-dir build -R 'attn-|mixed-attn|paged-kv' --output-on-failure

# 性能报告（wall-clock，多轮）
python -m report.runner
```
