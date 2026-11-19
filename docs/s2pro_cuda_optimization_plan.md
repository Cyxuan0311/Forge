# S2 Pro CUDA 推理加速方案

## 1. 实测瓶颈（baseline，CPU，RTX 4050 6GB 机器）

| 阶段 | 耗时 |
|---|---|
| prefill (21 tok) | 105 s |
| 生成 4 帧 | 145 s（36 s/帧）|
| codec decode | 4.8 s |

根因：`s2pro_backbone.cpp` 的 `gemmM` 是标量、单线程、逐元素软件 FP16 展开的三重循环；
每帧 ~180 次大 GEMV（36 层 slow + 9×4 层 fast × 各 5 个矩阵）。

## 2. 硬件约束与决策

- GPU: RTX 4050 Laptop, sm_89, **6 GB 显存**
- 权重原始量化大小 2.58 GB（Q2_K 0.82 + Q3_K 0.61 + Q4_K 0.35 + F16 0.78 + ...）
- FP16 全量反量化 ≈ 8 GB → **超显存**
- 决策：**保留 GGUF 原始量化格式直接上 GPU**，用项目 `matmul_transB` 的
  CUDA 量化路径（dp4a GEMV / Tensor Core dequant-FP16）。已验证：
  Q4_K 权重 `matmul_transB` GPU vs CPU-dequant 误差 0.0018（可接受）。

## 3. 可复用的项目设施（已验证存在）

- `ops::matmul_transB`（`matmul.cpp:625-682`）：量化权重 + CUDA 自动分派
- `GgufModel::get_tensor(name, DeviceType::CUDA)`（`gguf_model.cpp:627-644`）：量化张量零中转上传
- GPU kernels（`cuda_kernels.h`）：rms_norm / rope_gqa / silu / add /
  `launch_flash_attention_gqa_decode`（GQA 32/8 + HD128 支持）
- `CudaGraphRunner`（`cuda_graph_runner.h:88+`）：decode 步图捕获

## 4. 分阶段实施

### Phase A — GPU 权重加载 + 数值验证 ✅（已完成验证）
- [x] 验证量化 matmul 在 GPU 上可用（cuda-matmul-verify）

### Phase B — GPU Backbone（核心，最大收益）
- 新增 `s2pro_backbone_gpu.{h,cpp}`（或在同一类内加 CUDA 分支）
- 权重：`get_tensor(name, CUDA)` 保留量化格式常驻显存
- 激活：FP32 CUDA Tensor
- 每层：matmul_transB(wqkv) → RMSNorm → RoPE → GQA flash-attn decode →
  matmul_transB(wo) → SwiGLU FFN → 残差
- KV cache 常驻 GPU
- Fast-AR 同理（4 层，prefix 最大 10 token）
- 接口保持 `prefill/step/fast_decode` 不变，engine 无感切换

### Phase C — GPU Codec ✅
- `s2pro_codec_gpu`: 全 F16 权重驻留 GPU，激活 FP32；VQ embedding / post_module
  transformer / 2x upsample / decoder 全走 GPU（conv 用 im2col + matmul_transB）
- 自写 GPU kernel: NORMAL RoPE / depthwise conv / convT weight slice + scatter /
  snake / bias broadcast / tanh
- 验证：8 帧 codes 解码 corr=0.9999995, maxdiff=0.00048（与参考 golden 一致）
- 实测 codec decode 10 帧 134ms（CPU ~9s，~70×）

### Phase D — CUDA Graph（未实施，profiling 显示收益有限）
- nsys profiling 结果：cudaLaunchKernel 仅占 2.0% CUDA API 时间（14µs/次中位）；
  **cudaMemcpy 占 95.2%**（大量 D2D 小拷贝：qkv split / scatter / convT 权重切片），
  cudaMalloc 2.3%（~840 次，matmul_transB 每次分配输出）
- 结论：瓶颈是内存操作而非 kernel launch，CUDA Graph 主要省 launch 开销，
  收益有限。更高价值的后续优化：
  1. 用自定义 kernel 合并 qkv split 的 3 次 D2D memcpy（每步每层）
  2. tensor buffer 池复用，减少 matmul_transB 的 cudaMalloc
  3. 若要上 Graph，需先做 1+2 固定地址
- 当前 70ms/帧已接近实时（S2 Pro ~21Hz → 47ms/帧目标）

### Phase E — 集成与验证
- engine 根据 `cfg.backbone.device` / 编译期 `USE_CUDA` 选择 CPU/GPU 路径
- CPU 路径保留（回退 + 数值基线）
- 端到端出声对比，性能实测

## 5. 实测收益（RTX 4050 6GB, sm_89, "Hi" + 短文本）

| 阶段 | CPU 原版 | GPU 完整版 | 加速 |
|---|---|---|---|
| prefill (21 tok) | 106,245 ms | 1,332 ms | 80× |
| 生成 | 36,715 ms/帧 | 70 ms/帧 | 524× |
| codec decode | ~9,200 ms/8帧 | 134 ms/10帧 | ~70× |

- 显存占用：权重 2.58 GB + KV cache ~0.3 GB + 激活 <1 GB，约 4 GB，留有余量
- 端到端（GPU backbone + GPU codec）已达约 14 帧/秒，接近实时

## 6. 风险
- 量化 matmul 数值与 CPU FP16 路径不同，端到端本就 WIP 不强求逐位，可接受
- 6GB 显存紧张：需在 load 后立即释放 CPU 侧反量化副本
- 自写 GPU kernel 需要 sm_89 编译验证
