# Fish Speech S2 Pro (dual-AR) 接入计划

> **状态（2026-11-19）**：Phase 1-7 全部落地。RVQ codec 解码逐位精确
> （corr 0.9999997），端到端文本→音频已能出声（WIP，backbone 用 FP16 反量化
> 权重 + FP32 朴素计算，不与 ggml 量化 matmul 逐位对齐）。CLI 用法：
> `forge-tts -m s2-pro-q2_k.gguf --engine s2pro --tokenizer tokenizer.json -p "..." -o out.wav`

## 1. 模型身份

- 文件：`/mnt/g/AI/s2-pro-gguf/s2-pro-q2_k.gguf`（2.6 GB，813 张量，71 个元数据字段）
- 来源：`rodrigomt/s2-pro-gguf` 的 `s2-pro-q2_k.gguf`，配套外部 `tokenizer.json`（Qwen3 BPE，12 MB）
- 架构：`fish-speech` / `fish_speech.model_type = dual_ar`
- **GGUF 内不含 tokenizer 元数据** —— 文本编码必须加载外部 `tokenizer.json`

### 架构参数

| 部件 | 参数 |
|---|---|
| Slow-AR（主） | 36 层，dim 2560，FFN 9728，GQA 32/8 heads，RoPE base 1e6，qk-norm，vocab 155776 |
| Fast-AR | 4 层，dim 2560，GQA 32/8，head_dim 128，RoPE base 1e6，无 qk-norm |
| Codebook | 10 books × 4096（semantic_begin 151678 / end 155773 / pad 151677） |
| Codec quantizer | 8 层 RVQ transformer（dim 1024 / 16 heads / window 128）+ 2× downsample/upsample |
| Codec decoder | 4 级 conv-transpose（rates 8,8,4,2）+ transformer 4 层（仅 stage 0）|
| 音频 | 44.1 kHz，hop 512，2048 samples/frame，latent dim 1024 |

### 量化

- 主体 transformer：Q2_K / Q3_K / Q4_K（`load_weight_f32` 已支持反量化）
- Codec（c.*）：**全 F16**（逐位对齐相对容易，无量化 matmul 痛点）

## 2. Golden 验证方法

参考实现 `rodrigomatta/s2.cpp`（纯 C++/GGML，~5000 行），已克隆到 `/tmp/s2ref` 并编译为 golden：
- `/tmp/s2ref/build/golden_codec`：固定 codes → 波形（本地新增，绕开随机采样）
- 已加 dump hook（`ZREF_DUMP=1`），产出：
  - `/tmp/zr_s2_stage.bin`：VQ 解码输出 `[1024, n_frames]`（8×1024）
  - `/tmp/zr_s2_latent.bin`：quantizer decode 输出 `[1024, 4*n_frames]`（32×1024）
  - `/tmp/zr_s2_audio.bin`：最终波形 `[2048*n_frames]`（16384）
- 固定测试 codes：`/tmp/s2_codes.bin`（10×8，codebook-major，seed 1234）

命令：
```bash
cd /tmp/s2ref && ZREF_DUMP=1 ./build/golden_codec \
  /mnt/g/AI/s2-pro-gguf/s2-pro-q2_k.gguf /tmp/s2_codes.bin 8 /tmp/s2_golden_audio_f32.bin
```

## 3. 分阶段实施（每阶段 build + 对齐验证）

### Phase 1 — GGUF 加载 + config
- `s2pro_config.h/.cpp`：解析 `fish-speech.*` / `fish_speech.*` 元数据
- `GgufModel` 加载，验证所有张量可读、反量化 shape 正确
- 验证：`load_weight_f32(embeddings.weight)` shape == [2560, 155776]

### Phase 2 — Codec VQ 解码（stage）逐位对齐 ★
- 10 个 codebook：`ggml_get_rows` → `out_proj` → 累加
- semantic book 4096 类，residual books 1024 类，codebook_dim 8
- 验证：我的 stage vs `/tmp/zr_s2_stage.bin` 逐位一致

### Phase 3 — Codec quantizer decode（latent）逐位对齐 ★
- `quantizer.post_module` 8 层 transformer（RMSNorm/attn/FFN + layer scale + RoPE）
- 2× upsample（conv-transpose + ConvNeXt block）
- 验证：我的 latent vs `/tmp/zr_s2_latent.bin` 逐位一致

### Phase 4 — Codec decoder（audio）逐位对齐 ★
- 初始 conv → 4 级 decoder block（snake + conv-transpose stride + 3 residual units）→ snake + conv + tanh
- 验证：我的 audio vs `/tmp/zr_s2_audio.bin` 逐位一致（corr 1.0000）

### Phase 5 — Slow-AR backbone ✅
- 36 层 Qwen3-style transformer，prefill / step，KV cache（GQA 8 KV heads）
- 权重 FP16 驻留（避免 FP32 全量反量化爆内存），matmul 时转回 FP32
- 不对齐 ref 的量化 matmul（尽力，不要求逐位）

### Phase 6 — Fast-AR backbone ✅
- 4 层 transformer，fast_decode(hidden, prefix_codes) → 9 个声学 codebook logits

### Phase 7 — tokenizer + prompt + 端到端接线 ✅
- 外部 `tokenizer.json`（Qwen3 BPE）加载（移植自参考实现，encode 与参考逐位一致）
- build_prompt（无参考音频分支）、双 AR 生成循环、top-k/top-p/temperature 采样
- 引擎注册（`tts_engine.cpp`，name=s2pro）、CMake、CLI 帮助文本
- tokenizer 路径经 `--tokenizer` 传入（不写死）；backbone 延迟加载（codes 模式省内存）
- 验证：端到端出声（如 "Hi" → 4 帧 / 0.19s 音频，波形正常）；不强求逐位

### 已知限制
- 端到端 backbone 非逐位：Q2_K/Q3_K/Q4_K 量化 matmul 未按 ggml 语义复刻，
  采样结果与参考可能不同；听感为 WIP
- 无参考音频（voice cloning）路径未接入（仅零参考文本→语音）
- 峰值内存约 14 GB（FP16 权重 + codec FP32 + KV cache），低内存机器可能无法运行

## 4. 关键算子对齐清单（codec）

- RMSNorm（ggml 精确 reduction）、LayerNorm（含 mean 扣除）
- snake：`x + sin(alpha*x)^2 / alpha`（ggml sin 近似）
- causal conv1d / conv-transpose1d（padding / crop 语义）
- conv1d_dw（depthwise）、 ConvNeXt block（gelu_erf）
- transformer：RoPE_ext、GQA repeat_interleave、KQ scale、softmax、layer scale
- SiLU / GELU-er f / tanh（ggml 近似）

## 5. 约束

- 子系统隔离：`src/tts/s2pro/` + `include/forge/tts/s2pro/`
- 全程保留用户的 `vec_dot.h` / `report/tts_demo/` 改动，不 stage / 不提交
- 每阶段 build + ctest（82/82 基线）
- codec 逐位精确优先；端到端尽力，不重蹈 ZONOS3 ulp 级对齐的无底洞
- 头文件 / 算子尽量复用 `common/nn_utils.h` 与 forge ops
