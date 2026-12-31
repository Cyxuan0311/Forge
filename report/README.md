# Forge 性能报告模块

## 目录结构

```
report/
├── base.py          # BenchmarkBase 抽象基类（模板）
├── tinyllama.py     # TinyLlama-1.1B  benchmark
├── qwen.py          # Qwen2.5-7B-Instruct benchmark
├── runner.py        # 统一运行器（自动发现所有模型）
├── chart.py         # 图表生成模块
└── README.md        # 本文档

resource/reports/    # 输出目录（结果 JSON + 图表 PNG）
├── tinyllama/
│   ├── results.json
│   ├── performance_report.png
│   └── prefill_*.png
└── qwen/
    ├── results.json
    ├── performance_report.png
    └── prefill_*.png
```

## 快速运行

```bash
# 运行所有模型 benchmark
python -m report.runner

# 只跑 TinyLlama
python -m report.runner --models tinyllama

# 只跑 Qwen
python -m report.runner --models qwen

# 跳过 llama.cpp 对比（只需 Forge 数据）
python -m report.runner --skip-llama-cpp

# 跳过 CPU benchmark（省时间）
python -m report.runner --skip-cpu
```

## 单模型运行

```bash
python -m report.tinyllama --skip-llama-cpp
python -m report.qwen --skip-cpu --num-runs 5
```

## 输出

所有结果和图表保存在 `resource/reports/<model_name>/` 下：

- `results.json` — benchmark 原始数据
- `performance_report.png` — 多面板性能报告图
- `prefill_*.png` — 各模型 prefill 速度图

## 添加新模型

1. 在 `report/` 下创建新文件，例如 `deepseek.py`：

```python
from base import BenchmarkBase


class DeepSeekBenchmark(BenchmarkBase):
    MODEL_NAME = "DeepSeek-R1-Distill-Qwen-7B Q4_K_M"
    MODEL_PATH = "/path/to/model.gguf"
    BENCH_TOKENS = 100
```

2. `python -m report.runner` 会自动发现并运行。

## 公平性约定

报告模块同时调用两个同协议基准程序：

- `build/forge-bench`（Forge 自带，命令行与 JSON 输出兼容 `llama-bench`）
- llama.cpp 的 `llama-bench`

两边传入**完全相同的参数**（`-ngl`、`-p`、`-n`、`-r`、`-b 2048`、`-ub 512`、
`-dev none` 等），令牌数、默认 KV 精度（f16）、预热（完整 prompt + 1 token 生成）、
每次重复前清空 KV、逐 token 同步以及随机合成 token 负载的规则均与 `llama-bench`
一致；因此差异只来自被测二进制本身，而不来自参数或计时口径。

构建 `forge-bench`：

```bash
cmake --build build --target forge-bench
```

单独使用（参数风格与 `llama-bench` 一致）：

```bash
./build/forge-bench -m models/model.gguf -p 512 -n 128 -r 5
./build/forge-bench -m models/model.gguf -p 1,4,16,64,128,256 -n 0 -o json
./build/forge-bench -m models/model.gguf -ngl 0 -dev none -p 0 -n 100 -o json
```

## 依赖

- `build/forge-bench`（Forge 构建产物；可用 `FORGE_BENCH_BIN` 覆盖路径）
- `numpy`
- `matplotlib`
- `llama.cpp` 的 `llama-bench` 工具（仅对比 llama.cpp 时需要；默认使用
  `/mnt/f/My__StudyStack/From_Github/llama.cpp/build/bin/llama-bench`，
  可通过环境变量 `LLAMA_CPP_DIR` 或 `LLAMA_BENCH_BIN` 覆盖）
