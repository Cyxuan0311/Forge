"""End-to-end observability for continuous-batching fallbacks (WP1 2b-1).

Companion to the model-free ``batch-fallback`` ctest, which exhaustively covers
all seven gates. This file proves the wiring on a REAL server: the reason token
shows up in FORGE_LOG_LEVEL=info stderr, per-reason counts show up in the
dashboard's /api/metrics, and enabling batching does not change generated text.

Opt-in like test_server_http.py: skipped unless FORGE_SERVER_MODEL points at a
readable GGUF and build/forge-server exists. CPU-only (-ngl 0); no GPU needed.

Reasons reachable over HTTP with FORGE_SERVER_BATCH=1 are the request-level and
process-level ones below. ``scheduler_not_ready``, ``kv_not_paged`` and
``tiered_kv_active`` are guarded earlier in ServerState::load() (the batch
driver never starts in those states), so they are covered by the pure-function
ctest instead -- asserting them here would be a false test.
"""
import json
import os
import re
import socket
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SERVER_BIN = ROOT / "build" / "forge-server"
MODEL = os.environ.get("FORGE_SERVER_MODEL", "")
PROMPT = "The capital of France is"
MAX_TOKENS = 8

pytestmark = pytest.mark.skipif(
    not MODEL or not Path(MODEL).is_file() or not SERVER_BIN.is_file(),
    reason="set FORGE_SERVER_MODEL to a readable GGUF and build forge-server",
)


def _opener():
    # Never let http_proxy hijack loopback requests.
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class Server:
    """forge-server with INFO logging captured and a dashboard for /api/metrics."""

    def __init__(self, batch=True, extra_args=()):
        self.port = _free_port()
        self.dashboard_port = _free_port()
        env = os.environ.copy()
        if batch:
            env["FORGE_SERVER_BATCH"] = "1"
        else:
            env.pop("FORGE_SERVER_BATCH", None)
        env["FORGE_LOG_LEVEL"] = "info"
        # stdout is block-buffered when redirected; INFO goes to stderr anyway.
        cmd = [
            str(SERVER_BIN), "-m", MODEL,
            "--port", str(self.port),
            "-ngl", "0",
            "-c", "256",
            "--paged-kv",
            "--dashboard",
            "--dashboard-port", str(self.dashboard_port),
            *extra_args,
        ]
        self.logfile = tempfile.NamedTemporaryFile(
            mode="w+", prefix="forge-batch-fallback-", suffix=".log", delete=False
        )
        self.proc = subprocess.Popen(
            cmd, env=env, stdout=subprocess.DEVNULL, stderr=self.logfile,
        )

    def logs(self):
        self.logfile.flush()
        return Path(self.logfile.name).read_text(errors="replace")

    def wait_ready(self, timeout_s=120):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError("forge-server exited during startup: " + self.logs()[-2000:])
            try:
                with _opener().open(
                    "http://127.0.0.1:{}/health".format(self.port), timeout=1
                ) as resp:
                    if resp.status == 200:
                        return
            except (urllib.error.URLError, OSError):
                time.sleep(0.2)
        raise RuntimeError("forge-server did not become ready: " + self.logs()[-2000:])

    def metrics(self):
        # --dashboard-port is a preference: if busy the server probes the next
        # free port, so scan a small window instead of assuming the exact one.
        for port in range(self.dashboard_port, self.dashboard_port + 10):
            try:
                with _opener().open(
                    "http://127.0.0.1:{}/api/metrics".format(port), timeout=2
                ) as resp:
                    if resp.status == 200:
                        return json.loads(resp.read().decode("utf-8"))
            except (urllib.error.URLError, OSError, ValueError):
                continue
        raise RuntimeError("dashboard /api/metrics unreachable")

    def chat(self, extra=None, stream=False):
        body = {
            "model": "forge",
            "messages": [{"role": "user", "content": PROMPT}],
            "temperature": 0,
            "max_tokens": MAX_TOKENS,
            "stream": stream,
        }
        if extra:
            body.update(extra)
        # delta_messages requests must not also carry 'messages' (the route
        # rejects the combination); drop the default message array in that case.
        if "delta_messages" in body and "messages" in body:
            del body["messages"]
        req = urllib.request.Request(
            "http://127.0.0.1:{}/v1/chat/completions".format(self.port),
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with _opener().open(req, timeout=180) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        self.logfile.close()
        Path(self.logfile.name).unlink(missing_ok=True)

    def __enter__(self):
        self.wait_ready()
        return self

    def __exit__(self, *exc):
        self.close()


def _text(payload):
    return payload["choices"][0]["message"]["content"]


def test_fallback_reasons_in_log_and_metrics():
    """Every reachable gate reports a stable token in INFO logs + /api/metrics."""
    with Server(batch=True) as srv:
        # Elicitable request-level reasons. Each pair is (label, request extra).
        # session_id / delta_messages are now served by the batch path (WP1 2b-2),
        # so the only session_semantics fallback left is reset_session.
        cases = [
            ("session_semantics", {"reset_session": True, "session_id": "obs-reset"}),
            ("tools_requested", {"tool_choice": "none"}),
            ("tools_requested", {"tools": [{
                "type": "function",
                "function": {"name": "dummy", "description": "x",
                             "parameters": {"type": "object", "properties": {}}},
            }]}),
        ]
        for label, extra in cases:
            srv.chat(extra=extra)

        logs = srv.logs()
        j = srv.metrics()
        by_reason = j["batch"]["by_reason"]

        assert "by_reason" in j["batch"]
        assert "batched" in j["batch"] and "fallback" in j["batch"]
        for label in ("session_semantics", "tools_requested"):
            assert label in by_reason, "missing stable token in /api/metrics: " + label
            assert by_reason[label] >= 1, "no count for " + label
            assert re.search(r"\[batch\] fallback reason=" + label, logs), (
                "INFO log missing reason=" + label + "; logs:\n" + logs[-3000:]
            )
        assert j["batch"]["fallback"] >= len(cases), "fallback total too small"
        assert j["totals"]["rejected"] == 0, "fallbacks must not count as rejections"
        # Untouched reasons stay explicit zeros (dashboard can render all keys).
        assert by_reason["kv_not_paged"] == 0
        assert by_reason["vision_active"] == 0

        # session_id without reset/delta must be served by the batch path (no
        # session_semantics fallback), proving 2b-2 opened the gate.
        before = j["batch"]["batched"]
        srv.chat(extra={"session_id": "obs-batched-session"})
        j2 = srv.metrics()
        assert j2["batch"]["batched"] >= before + 1, "session_id request not batched"
        assert (j2["batch"]["by_reason"]["session_semantics"]
                == j["batch"]["by_reason"]["session_semantics"]), \
            "session_id request tripped session_semantics fallback"


def test_session_delta_routed_to_batch_path():
    """WP1 2b-2: session_id + delta_messages are accepted by the batch path
    (previously they tripped the session_semantics fallback and ran serially).

    Acceptance for this slice:
      * the conversation is assembled in the batch path (history + re-inserted
        assistant reply + delta), mirroring the serial assembly exactly;
      * the delta turn is routed through the batch path, never the serial
        fallback (metrics: batched, session_semantics == 0);
      * the delta turn produces a non-empty response.

    Note: end-to-end multi-turn *correctness* on the batch path is NOT asserted
    here. A pre-existing batch-scheduler defect -- the radix prefix cache reuses
    KV inconsistently across turns (the same prompt yields different output on a
    cache hit vs a fresh compute) -- makes the batch path unreliable for any
    multi-turn request (session or not). That is tracked separately; 2b-2 only
    opens the gate and keeps the assembly 1:1 with the serial path. Do not rely
    on batch multi-turn until that defect is fixed.
    """
    sid = "mt-batch-2b2"
    with Server(batch=True) as srv:
        srv.chat(extra={
            "session_id": sid,
            "messages": [{"role": "user", "content": "My name is Bob."}],
        })
        turn2 = srv.chat(extra={
            "session_id": sid,
            "delta_messages": [{"role": "user", "content": "What is my name?"}],
        })
        t2 = _text(turn2)

        assert t2, "delta turn produced no text"

        j = srv.metrics()
        assert j["batch"]["batched"] >= 2, "turn1 + delta must be batched"
        assert j["batch"]["by_reason"]["session_semantics"] == 0, \
            "delta turn tripped session_semantics fallback (gate not opened)"


def test_eligible_request_is_counted_as_batched():
    """A plain request with batching on must be recorded as batched, not fallback."""
    with Server(batch=True) as srv:
        srv.chat()
        j = srv.metrics()
        assert j["batch"]["batched"] >= 1
        assert j["batch"]["by_reason"]["none"] >= 1
        assert "[batch] fallback reason=none" not in srv.logs()


def test_profiling_active_reason():
    """--perf-detail (process-wide profiler) is reported, not silently serial."""
    with Server(batch=True, extra_args=("--perf-detail",)) as srv:
        srv.chat()
        j = srv.metrics()
        assert j["batch"]["by_reason"]["profiling_active"] >= 1
        assert re.search(r"\[batch\] fallback reason=profiling_active", srv.logs())


def test_batch_on_off_text_identical():
    """Zero behaviour change: greedy text with batching ON == batching OFF."""
    with Server(batch=False) as off:
        text_off = _text(off.chat())
    with Server(batch=True) as on:
        text_on = _text(on.chat())
    assert text_on == text_off
