"""
BenchmarkBase: 所有模型 benchmark 的抽象基类。

子类只需设置类常量并调用 run() + save() 即可完成完整的 benchmark 流程。
"""

import sys
import os
import json
import subprocess
from abc import ABC

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD_DIR = os.path.join(PROJECT_DIR, "build")
if os.path.exists(BUILD_DIR):
    sys.path.insert(0, BUILD_DIR)

import numpy as np


def get_gpu_info():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            parts = result.stdout.strip().split(",")
            return parts[0].strip(), int(parts[1].strip().split()[0])
    except Exception:
        pass
    return "Unknown GPU", 0


def resolve_path(path):
    """相对路径相对于项目根目录解析。"""
    if os.path.isabs(path):
        return path
    return os.path.join(PROJECT_DIR, path)


class BenchmarkBase(ABC):
    """Benchmark 基类。继承并覆写类常量即可定义新模型 benchmark。"""

    MODEL_NAME = ""
    MODEL_PATH = ""
    BENCH_TOKENS = 100
    PREFILL_LENGTHS = [1, 4, 16, 64, 128, 256]
    NUM_RUNS = 3
    WARMUP_TOKENS = 10
    GPU_LAYERS = -1  # -1 = all layers on GPU

    # Fairness: both forge-bench and llama-bench are invoked with the exact
    # same workload/runtime flags (only the binary differs). These defaults
    # match llama-bench's defaults (b=2048, ub=512, f16 KV, physical cores).
    BATCH_SIZE = 2048
    UBATCH_SIZE = 512
    THREADS = None  # None = each tool's default (physical cores); set int for explicit -t

    # Forge benchmark binary (可用环境变量 FORGE_BENCH_BIN 覆盖)
    FORGE_BENCH_BIN = ""

    # llama.cpp 工具路径（可用环境变量 LLAMA_CPP_DIR / LLAMA_BENCH_BIN 覆盖）
    LLAMA_CPP_DIR = "/mnt/f/My__StudyStack/From_Github/llama.cpp"
    LLAMA_BENCH_BIN = ""

    def __init__(self, output_dir=None, skip_llama_cpp=False, skip_cpu=False):
        self.output_dir = output_dir or self._default_output_dir()
        self.skip_llama_cpp = skip_llama_cpp
        self.skip_cpu = skip_cpu
        self.results = {}

    # ── 子类可覆写 ──────────────────────────────

    @property
    def model_path(self):
        return resolve_path(self.MODEL_PATH)

    def _default_output_dir(self):
        safe = (
            self.MODEL_NAME.replace(" ", "_")
            .replace("/", "_")
            .replace("Q4_0", "")
            .strip("_")
            .lower()
        )
        return os.path.join(PROJECT_DIR, "resource", "reports", safe)

    # ── Benchmark 方法 ───────────────────────────

    @classmethod
    def find_forge_bench(cls):
        """定位 Forge 基准测试可执行文件 forge-bench。"""
        candidates = []
        env_bin = os.environ.get("FORGE_BENCH_BIN")
        if env_bin:
            candidates.append(env_bin)
        if cls.FORGE_BENCH_BIN:
            candidates.append(cls.FORGE_BENCH_BIN)
        candidates.extend(
            [
                os.path.join(PROJECT_DIR, "build", "forge-bench"),
                os.path.join(PROJECT_DIR, "build", "bin", "forge-bench"),
                os.path.join(BUILD_DIR, "forge-bench"),
                os.path.join(PROJECT_DIR, "forge-bench"),
            ]
        )
        for path in candidates:
            path = os.path.abspath(os.path.expanduser(path))
            if os.path.isfile(path) and os.access(path, os.X_OK):
                return path
        raise FileNotFoundError(
            "forge-bench not found. Build it (cmake --build build --target forge-bench) "
            "or set FORGE_BENCH_BIN"
        )

    @classmethod
    def _common_bench_args(cls, n_gpu_layers):
        """Both benchmarks receive identical arguments; only the binary differs."""
        args = [
            "-ngl",
            str(n_gpu_layers),
            "-b",
            str(cls.BATCH_SIZE),
            "-ub",
            str(cls.UBATCH_SIZE),
        ]
        if cls.THREADS is not None:
            args.extend(["-t", str(int(cls.THREADS))])
        if n_gpu_layers == 0:
            # llama-bench and forge-bench both interpret -dev none as CPU-only.
            args.extend(["-dev", "none"])
        return args

    @classmethod
    def _run_bench_binary(cls, bench_bin, model_path, extra_args):
        """Run forge-bench / llama-bench with identical flags and parse JSON rows."""
        cmd = [bench_bin, "-m", model_path, "-o", "json", *extra_args]
        env = os.environ.copy()
        bin_dir = os.path.dirname(bench_bin)
        ld_path = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = bin_dir + (os.pathsep + ld_path if ld_path else "")
        env["PATH"] = bin_dir + os.pathsep + env.get("PATH", "")
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=bin_dir)
        if proc.returncode != 0:
            stderr = proc.stderr.strip() or proc.stdout.strip()
            raise RuntimeError(
                f"{os.path.basename(bench_bin)} failed (exit {proc.returncode}): {stderr[-500:]}"
            )
        return cls._parse_bench_json(proc.stdout)

    @classmethod
    def _run_forge_bench(cls, model_path, extra_args):
        return cls._run_bench_binary(cls.find_forge_bench(), model_path, extra_args)

    @classmethod
    def bench_forge_decode(cls, model_path, device, gpu_layers, num_tokens, num_runs):
        gl = 0 if device == "cpu" else gpu_layers
        extra_args = cls._common_bench_args(gl) + [
            "-p",
            "0",
            "-n",
            str(num_tokens),
            "-r",
            str(num_runs),
        ]
        rows = cls._run_forge_bench(model_path, extra_args)
        return cls._extract_bench_speeds(rows, n_prompt=0, n_gen=num_tokens)

    @classmethod
    def bench_forge_cpu_decode(cls, model_path, num_tokens, num_runs):
        return cls.bench_forge_decode(model_path, "cpu", 0, num_tokens, num_runs)

    @classmethod
    def bench_forge_prefill(cls, model_path, device, gpu_layers, prompt_lengths, num_runs):
        prompt_lengths = [int(p) for p in prompt_lengths]
        gl = 0 if device == "cpu" else gpu_layers
        extra_args = cls._common_bench_args(gl) + [
            "-p",
            ",".join(str(p) for p in prompt_lengths),
            "-n",
            "0",
            "-r",
            str(num_runs),
        ]
        rows = cls._run_forge_bench(model_path, extra_args)
        return {
            plen: cls._extract_bench_speeds(rows, n_prompt=plen, n_gen=0) for plen in prompt_lengths
        }

    @classmethod
    def find_llama_bench(cls):
        """定位 llama.cpp 构建目录中的 llama-bench 可执行文件。"""
        candidates = []
        env_bin = os.environ.get("LLAMA_BENCH_BIN")
        if env_bin:
            candidates.append(env_bin)
        if cls.LLAMA_BENCH_BIN:
            candidates.append(cls.LLAMA_BENCH_BIN)

        root = os.path.expanduser(os.environ.get("LLAMA_CPP_DIR", cls.LLAMA_CPP_DIR))
        candidates.extend(
            [
                os.path.join(root, "build", "bin", "llama-bench"),
                os.path.join(root, "build", "bin", "Release", "llama-bench"),
                os.path.join(root, "bin", "llama-bench"),
                os.path.join(root, "llama-bench"),
            ]
        )

        for path in candidates:
            path = os.path.abspath(os.path.expanduser(path))
            if os.path.isfile(path) and os.access(path, os.X_OK):
                return path

        raise FileNotFoundError(
            "llama-bench not found. Build llama.cpp (e.g. build/bin/llama-bench) "
            f"or set LLAMA_CPP_DIR / LLAMA_BENCH_BIN (searched under: {root})"
        )

    @staticmethod
    def _parse_bench_json(stdout):
        """解析 forge-bench / llama-bench 的 JSON 输出，容忍 stdout 前缀日志。"""
        text = stdout.strip()
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            start = text.find("[")
            end = text.rfind("]")
            if start == -1 or end == -1 or end < start:
                raise RuntimeError(f"Failed to parse benchmark JSON output: {text[:300]}")
            try:
                data = json.loads(text[start : end + 1])
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"Failed to parse benchmark JSON output: {text[:300]}") from exc

        if isinstance(data, dict):
            data = [data]
        return data

    # Backwards-compatible alias
    _parse_llama_bench_json = _parse_bench_json

    @classmethod
    def _run_llama_bench(cls, model_path, extra_args):
        """调用 llama-bench 并返回解析后的测试结果列表。"""
        return cls._run_bench_binary(cls.find_llama_bench(), model_path, extra_args)

    @staticmethod
    def _extract_bench_speeds(rows, n_prompt, n_gen):
        """从 bench JSON 结果中提取指定 pp/tg 测试的各次 tok/s。"""
        for row in rows:
            try:
                row_prompt = int(row.get("n_prompt", -1))
                row_gen = int(row.get("n_gen", -1))
            except (TypeError, ValueError):
                continue
            if row_prompt != n_prompt or row_gen != n_gen:
                continue

            samples = row.get("samples_ts")
            if samples:
                return [float(s) for s in samples]
            if row.get("avg_ts") is not None:
                return [float(row["avg_ts"])]
            return []

        raise RuntimeError(f"benchmark result missing for n_prompt={n_prompt}, n_gen={n_gen}")

    # Backwards-compatible alias
    _extract_llama_bench_speeds = _extract_bench_speeds

    @classmethod
    def bench_llama_cpp_decode(cls, model_path, n_gpu_layers, num_tokens, num_runs):
        extra_args = cls._common_bench_args(n_gpu_layers) + [
            "-p",
            "0",
            "-n",
            str(num_tokens),
            "-r",
            str(num_runs),
        ]
        rows = cls._run_llama_bench(model_path, extra_args)
        return cls._extract_bench_speeds(rows, n_prompt=0, n_gen=num_tokens)

    @classmethod
    def bench_llama_cpp_cpu_decode(cls, model_path, num_tokens, num_runs):
        return cls.bench_llama_cpp_decode(model_path, 0, num_tokens, num_runs)

    @classmethod
    def bench_llama_cpp_prefill(cls, model_path, n_gpu_layers, prompt_lengths, num_runs):
        prompt_lengths = [int(p) for p in prompt_lengths]
        extra_args = cls._common_bench_args(n_gpu_layers) + [
            "-p",
            ",".join(str(p) for p in prompt_lengths),
            "-n",
            "0",
            "-r",
            str(num_runs),
        ]
        rows = cls._run_llama_bench(model_path, extra_args)
        return {
            plen: cls._extract_bench_speeds(rows, n_prompt=plen, n_gen=0) for plen in prompt_lengths
        }

    # ── 运行全部 benchmark ──────────────────────

    def run(self):
        """运行所有 benchmark，返回 self.results dict。"""
        model_path = self.model_path
        model_name = self.MODEL_NAME
        skip_cpu = self.skip_cpu
        skip_llama_cpp = self.skip_llama_cpp
        num_runs = self.NUM_RUNS
        num_tokens = self.BENCH_TOKENS
        plens = self.PREFILL_LENGTHS
        gl = self.GPU_LAYERS

        print(f"\n{'=' * 60}")
        print(f"  {model_name}")
        print(f"  {model_path}")
        print(f"{'=' * 60}")

        if not os.path.exists(model_path):
            print(f"  Model not found: {model_path}")
            return self.results

        self.results = {"model_name": model_name, "model_path": model_path}

        gpu_name, gpu_mem = get_gpu_info()
        self.results["gpu_name"] = gpu_name
        self.results["gpu_mem_mb"] = gpu_mem

        # Forge GPU Decode
        print(f"\n  [Forge GPU Decode] {num_tokens} tokens x {num_runs} runs...")
        try:
            speeds = self.bench_forge_decode(model_path, "cuda", gl, num_tokens, num_runs)
            self.results["forge_gpu_decode"] = {
                "speeds": speeds,
                "mean": float(np.mean(speeds)),
                "std": float(np.std(speeds)),
                "median": float(np.median(speeds)),
            }
            print(f"    Mean: {np.mean(speeds):.1f} ± {np.std(speeds):.1f} tok/s")
        except Exception as e:
            print(f"    Failed: {e}")
            self.results["forge_gpu_decode"] = None

        # Forge CPU Decode
        if not skip_cpu:
            print(f"\n  [Forge CPU Decode] {num_tokens} tokens x {num_runs} runs...")
            try:
                speeds = self.bench_forge_cpu_decode(model_path, num_tokens, num_runs)
                self.results["forge_cpu_decode"] = {
                    "speeds": speeds,
                    "mean": float(np.mean(speeds)),
                    "std": float(np.std(speeds)),
                    "median": float(np.median(speeds)),
                }
                print(f"    Mean: {np.mean(speeds):.1f} ± {np.std(speeds):.1f} tok/s")
            except Exception as e:
                print(f"    Failed: {e}")
                self.results["forge_cpu_decode"] = None

        # Forge GPU Prefill
        print(f"\n  [Forge GPU Prefill] lengths={plens}...")
        try:
            prefill = self.bench_forge_prefill(model_path, "cuda", gl, plens, num_runs)
            self.results["forge_gpu_prefill"] = {}
            for plen, speeds in prefill.items():
                self.results["forge_gpu_prefill"][plen] = {
                    "speeds": speeds,
                    "mean": float(np.mean(speeds)),
                    "std": float(np.std(speeds)),
                }
                print(f"    len={plen}: {np.mean(speeds):.1f} tok/s")
        except Exception as e:
            print(f"    Failed: {e}")
            self.results["forge_gpu_prefill"] = None

        # llama.cpp GPU Decode
        if not skip_llama_cpp:
            print(f"\n  [llama.cpp GPU Decode] {num_tokens} tokens x {num_runs} runs...")
            try:
                speeds = self.bench_llama_cpp_decode(model_path, gl, num_tokens, num_runs)
                self.results["llama_cpp_gpu_decode"] = {
                    "speeds": speeds,
                    "mean": float(np.mean(speeds)),
                    "std": float(np.std(speeds)),
                    "median": float(np.median(speeds)),
                }
                print(f"    Mean: {np.mean(speeds):.1f} ± {np.std(speeds):.1f} tok/s")
            except Exception as e:
                print(f"    Failed: {e}")
                self.results["llama_cpp_gpu_decode"] = None

            # llama.cpp CPU Decode
            if not skip_cpu:
                print(f"\n  [llama.cpp CPU Decode] {num_tokens} tokens x {num_runs} runs...")
                try:
                    speeds = self.bench_llama_cpp_cpu_decode(model_path, num_tokens, num_runs)
                    self.results["llama_cpp_cpu_decode"] = {
                        "speeds": speeds,
                        "mean": float(np.mean(speeds)),
                        "std": float(np.std(speeds)),
                        "median": float(np.median(speeds)),
                    }
                    print(f"    Mean: {np.mean(speeds):.1f} ± {np.std(speeds):.1f} tok/s")
                except Exception as e:
                    print(f"    Failed: {e}")
                    self.results["llama_cpp_cpu_decode"] = None

            # llama.cpp GPU Prefill
            print(f"\n  [llama.cpp GPU Prefill] lengths={plens}...")
            try:
                prefill = self.bench_llama_cpp_prefill(model_path, gl, plens, num_runs)
                self.results["llama_cpp_gpu_prefill"] = {}
                for plen, speeds in prefill.items():
                    self.results["llama_cpp_gpu_prefill"][plen] = {
                        "speeds": speeds,
                        "mean": float(np.mean(speeds)),
                        "std": float(np.std(speeds)),
                    }
                    print(f"    len={plen}: {np.mean(speeds):.1f} tok/s")
            except Exception as e:
                print(f"    Failed: {e}")
                self.results["llama_cpp_gpu_prefill"] = None

        return self.results

    # ── 保存 ────────────────────────────────────

    def save_results_json(self):
        """保存 results.json 到 output_dir。"""
        os.makedirs(self.output_dir, exist_ok=True)
        path = os.path.join(self.output_dir, "results.json")
        with open(path, "w") as f:
            json.dump([self.results], f, indent=2, default=str)
        print(f"\nResults saved to {path}")

    def save_report(self):
        """生成图表并保存到 output_dir。"""
        from chart import generate_report

        generate_report([self.results], self.output_dir)

    def save(self):
        """保存 JSON + 图表。"""
        self.save_results_json()
        self.save_report()
