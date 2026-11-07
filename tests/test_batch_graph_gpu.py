"""M3 acceptance: batch-decode CUDA Graph A/B against forge-server on a GPU.

Opt-in because it needs a real GGUF model, a CUDA build and a running GPU:

    FORGE_M3_MODEL=/path/llama-3.1-q2_k.gguf \
        python3 -m pytest tests/test_batch_graph_gpu.py -v

IMPORTANT: the model must parse with RopeType::NeoX or Proportional (e.g.
llama / phi3 / gemma). GenericEngine::batch_decode_supported deliberately
excludes RopeType::Standard -- qwen2 falls into that category, so on such a
model the batch-decode graph is correctly gated off and this suite cannot
validate capture. Use a separate variable from FORGE_SERVER_MODEL (M2's CPU
qwen2 fixture) to avoid that confusion.

Skips on PR CI (hosted runners have no GPU / model). Both arms run the M2
shared continuous-batching path with --paged-kv; the only difference is
FORGE_BATCH_GRAPH=flat (no-graph baseline) vs =1 (captured batch decode).
See docs/optimization-roadmap_zh.md section 10 (M3).

Environment traps handled here:
* local http_proxy would hijack 127.0.0.1 -> opener with empty ProxyHandler;
* start forge-server directly (no `timeout` wrapper) so terminate() kills the
  real process;
* stdout/stderr go to a log file (LOG_INFO diagnostics), never a pipe that can
  deadlock the child.
"""

import json
import os
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SERVER_BIN = ROOT / "build" / "forge-server"
MODEL = os.environ.get("FORGE_M3_MODEL", "")
PROMPT = "The capital of France is"
MAX_TOKENS = 16
CONCURRENCY = 4


def _gpu_available():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
        return out.returncode == 0 and bool(out.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return False


pytestmark = pytest.mark.skipif(
    not MODEL or not Path(MODEL).is_file() or not SERVER_BIN.is_file() or not _gpu_available(),
    reason="set FORGE_M3_MODEL to a NeoX-rope GGUF and use a CUDA build with a GPU",
)


def _opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class GpuServer:
    def __init__(self, graph_mode):
        self.port = _free_port()
        self.log_path = tempfile.mktemp(prefix="forge_m3_", suffix=".log")
        self.log_file = open(self.log_path, "w+", encoding="utf-8", errors="replace")
        env = os.environ.copy()
        env["FORGE_SERVER_BATCH"] = "1"          # M2 shared scheduler
        env["FORGE_BATCH_GRAPH"] = graph_mode     # M3: "flat" or "1"
        env["FORGE_LOG_LEVEL"] = "info"          # expose LOG_INFO capture stats
        cmd = [
            str(SERVER_BIN), "-m", MODEL,
            "--port", str(self.port),
            "-ngl", "99",                        # all layers on GPU
            "-c", "256",
            "--paged-kv",
            "--max-inflight", str(CONCURRENCY),
        ]
        self.proc = subprocess.Popen(cmd, env=env, stdout=self.log_file,
                                     stderr=subprocess.STDOUT)

    def wait_ready(self, timeout_s=120):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError("forge-server exited during startup; see " + self.log_path)
            try:
                with _opener().open("http://127.0.0.1:{}/health".format(self.port),
                                    timeout=1) as resp:
                    if resp.status == 200:
                        return
            except (urllib.error.URLError, OSError):
                time.sleep(0.2)
        raise RuntimeError("forge-server did not become ready; see " + self.log_path)

    def log(self):
        # close() deletes the temp file, so serve the cached snapshot afterwards.
        if getattr(self, "_log_text", None) is not None:
            return self._log_text
        if not self.log_file.closed:
            self.log_file.flush()
        return Path(self.log_path).read_text(encoding="utf-8", errors="replace")

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        if not self.log_file.closed:
            self.log_file.flush()
            self._log_text = Path(self.log_path).read_text(
                encoding="utf-8", errors="replace")
            self.log_file.close()
        try:
            os.unlink(self.log_path)
        except OSError:
            pass

    def __enter__(self):
        self.wait_ready()
        return self

    def __exit__(self, *exc):
        self.close()


def _chat(server, max_tokens=MAX_TOKENS):
    body = {
        "model": "forge",
        "messages": [{"role": "user", "content": PROMPT}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": True,
    }
    req = urllib.request.Request(
        "http://127.0.0.1:{}/v1/chat/completions".format(server.port),
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    text = []
    done = False
    with _opener().open(req, timeout=240) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                done = True
                break
            try:
                chunk = json.loads(payload)
            except json.JSONDecodeError:
                continue
            choices = chunk.get("choices") or []
            if choices:
                text.append(choices[0].get("delta", {}).get("content", ""))
    return "".join(text), done


def _concurrent(server, n=CONCURRENCY):
    results = [None] * n
    errors = []

    def worker(i):
        try:
            results[i] = _chat(server)
        except Exception as exc:  # noqa: BLE001 - surface every worker failure
            errors.append((i, repr(exc)))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=240)
    assert not errors, "concurrent request failures: {}".format(errors)
    return results


def test_batch_graph_text_matches_flat_baseline():
    """M3 exit criterion: captured batch decode must be numerically identical."""
    with GpuServer("flat") as flat:
        flat_results = _concurrent(flat)
    assert "captured batch-decode graph" not in flat.log(), "flat arm must not capture"

    with GpuServer("1") as graph:
        graph_results = _concurrent(graph)

    for i, ((text, done), (flat_text, flat_done)) in enumerate(
            zip(graph_results, flat_results)):
        assert done and flat_done, "request {} never emitted [DONE]".format(i)
        assert text, "request {} produced no text".format(i)
        assert text == flat_text, (
            "request {} diverged from flat baseline: {!r} vs {!r}".format(
                i, text, flat_text)
        )


def test_batch_graph_reserves_rows_once():
    """M3: the runner reserves stable buffers once and never re-captures all tiers."""
    with GpuServer("1") as server:
        results = _concurrent(server)
        assert all(done for _, done in results)

    log = server.log()
    assert "captured batch-decode graph" in log, (
        "batch-decode graph was never captured; check batched_decode_gate / "
        "batch_kv_dtype_supported / FORGE_BATCH_GRAPH"
    )
    assert "reserved rows_buf=" in log, "stable buffers were not pre-reserved"
    assert "exceeds reserved rows_cap" not in log, (
        "bs exceeded the scheduler-declared max_num_seqs; the graph path fell "
        "back to flat instead of replaying"
    )
    assert "capture failed" not in log
    # Each distinct bs tier is captured at most once; no full-graph teardown
    # between tiers (the old thrashing behaviour emitted repeated captures).
    captures = log.count("captured batch-decode graph")
    assert captures <= CONCURRENCY, (
        "unexpected {} captures for {} concurrent requests (tier thrashing?)".format(
            captures, CONCURRENCY)
    )
