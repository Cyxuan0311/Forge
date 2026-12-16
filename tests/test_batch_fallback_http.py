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
        # Both streams share one log: INFO / [batch] reasons go to stderr, the
        # --perf-detail operator report goes to stdout (flushed explicitly).
        cmd = [
            str(SERVER_BIN),
            "-m",
            MODEL,
            "--port",
            str(self.port),
            "-ngl",
            "0",
            "-c",
            "256",
            "--paged-kv",
            "--dashboard",
            "--dashboard-port",
            str(self.dashboard_port),
            *extra_args,
        ]
        self.logfile = tempfile.NamedTemporaryFile(
            mode="w+", prefix="forge-batch-fallback-", suffix=".log", delete=False
        )
        self.proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=self.logfile,
            stderr=self.logfile,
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
    """No reachable request-level gate remains; every request is batched.

    WP1 2b-2 follow-ups retired ALL request-level gates:
      * reset_session and --perf-detail (2026-11-09) -- B.2 unified seq ids +
        R5 per-request profiling;
      * tools[] / tool_choice (2026-11-12) -- chat_completion_batched() now
        renders the tool catalogue and runs the same AgentPipeline::finalize
        (see include/forge/chat_tools_tail.h for the shared tail semantics).

    The process-level gates (scheduler_not_ready / kv_not_paged /
    tiered_kv_active) are guarded earlier in ServerState::load(), so none of
    them can fire over HTTP; they stay covered by the model-free ctest.
    """
    with Server(batch=True) as srv:
        cases = [
            {"tool_choice": "none"},
            {
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "dummy",
                            "description": "x",
                            "parameters": {"type": "object", "properties": {}},
                        },
                    }
                ]
            },
            TOOLS_PAYLOAD,
        ]
        before = srv.metrics()["batch"]["batched"]
        for extra in cases:
            srv.chat(extra=extra)

        logs = srv.logs()
        j = srv.metrics()
        by_reason = j["batch"]["by_reason"]

        assert "by_reason" in j["batch"]
        assert "batched" in j["batch"] and "fallback" in j["batch"]
        assert j["batch"]["batched"] >= before + len(cases), "tools requests were not batched"
        assert j["batch"]["fallback"] == 0, "a request-level gate fired over HTTP"
        assert j["totals"]["rejected"] == 0, "fallbacks must not count as rejections"
        # Untouched reasons stay explicit zeros (dashboard can render all keys).
        assert by_reason["kv_not_paged"] == 0
        assert by_reason["tiered_kv_active"] == 0
        # Retired gates are gone from the metrics schema (2b-2 follow-ups + ②-a).
        assert "session_semantics" not in by_reason
        assert "profiling_active" not in by_reason
        assert "tools_requested" not in by_reason
        # WP1 ②-a (2026-11-13): vision_active retired -- the multimodal batch
        # path is now wired, so a request carrying images is eligible.
        assert "vision_active" not in by_reason
        assert "[batch] fallback reason=" not in logs, "unexpected fallback: " + logs[-1500:]

        # reset_session now reaches the batch path: batched rises, no fallback.
        before2 = j["batch"]["batched"]
        srv.chat(extra={"reset_session": True, "session_id": "obs-reset"})
        j2 = srv.metrics()
        assert j2["batch"]["batched"] >= before2 + 1, "reset_session request not batched"
        assert j2["batch"]["fallback"] == j["batch"]["fallback"], "reset_session tripped a fallback"

        # Plain session_id must also be served by the batch path.
        before3 = j2["batch"]["batched"]
        srv.chat(extra={"session_id": "obs-batched-session"})
        j3 = srv.metrics()
        assert j3["batch"]["batched"] >= before3 + 1, "session_id request not batched"


def test_session_delta_routed_to_batch_path():
    """WP1 2b-2: session_id + delta_messages are accepted by the batch path.

    Acceptance for this slice:
      * the conversation is assembled in the batch path (history + re-inserted
        assistant reply + delta), mirroring the serial assembly exactly;
      * both turns are routed through batching (metrics: batched >= 2, no fallback);
      * the delta turn produces a non-empty response.

    2026-11-09: the CPU attention prefill defect that made batch multi-turn
    unreliable was fixed (roadmap section 9.12), and B.2 unified the radix tree
    and seq-id allocator, so the earlier "do not rely on batch multi-turn"
    caveat no longer applies.
    """
    sid = "mt-batch-2b2"
    with Server(batch=True) as srv:
        srv.chat(
            extra={
                "session_id": sid,
                "messages": [{"role": "user", "content": "My name is Bob."}],
            }
        )
        turn2 = srv.chat(
            extra={
                "session_id": sid,
                "delta_messages": [{"role": "user", "content": "What is my name?"}],
            }
        )
        t2 = _text(turn2)

        assert t2, "delta turn produced no text"

        j = srv.metrics()
        assert j["batch"]["batched"] >= 2, "turn1 + delta must be batched"
        assert "session_semantics" not in j["batch"]["by_reason"], (
            "retired gate still present in /api/metrics"
        )
        assert j["batch"]["fallback"] == 0, "delta turn tripped a fallback"


def test_eligible_request_is_counted_as_batched():
    """A plain request with batching on must be recorded as batched, not fallback."""
    with Server(batch=True) as srv:
        srv.chat()
        j = srv.metrics()
        assert j["batch"]["batched"] >= 1
        assert j["batch"]["by_reason"]["none"] >= 1
        assert "[batch] fallback reason=none" not in srv.logs()


def test_perf_detail_served_by_batch_path():
    """--perf-detail no longer forces the serial path (R5 per-request sharding
    is now read by chat_completion_batched(); B.2 retired this gate)."""
    with Server(batch=True, extra_args=("--perf-detail",)) as srv:
        srv.chat()
        j = srv.metrics()
        assert j["batch"]["batched"] >= 1, "--perf-detail request not batched"
        assert "profiling_active" not in j["batch"]["by_reason"], (
            "retired gate still present in /api/metrics"
        )
        assert "[batch] fallback reason=profiling_active" not in srv.logs()
        assert "[perf] top operators (this request):" in srv.logs(), (
            "--perf-detail operator report lost on the batch path"
        )


def test_reset_session_routed_to_batch_path():
    """WP1 2b-2 follow-up: reset_session reaches batching. B.2's unified
    SeqIdAllocator removed the session/scheduler seq-id collision that kept it
    on the serial path; the batch path already cleared the stored history."""
    with Server(batch=True) as srv:
        srv.chat(extra={"session_id": "reset-first"})
        before = srv.metrics()["batch"]["batched"]
        reply = srv.chat(extra={"reset_session": True, "session_id": "reset-first"})
        assert _text(reply), "reset_session turn produced no text"
        j = srv.metrics()
        assert j["batch"]["batched"] >= before + 1, "reset_session not batched"
        assert "session_semantics" not in j["batch"]["by_reason"]
        assert j["batch"]["fallback"] == 0, "reset_session tripped a fallback"


def test_batch_on_off_text_identical():
    """Zero behaviour change: greedy text with batching ON == batching OFF."""
    with Server(batch=False) as off:
        text_off = _text(off.chat())
    with Server(batch=True) as on:
        text_on = _text(on.chat())
    assert text_on == text_off


TOOLS_PAYLOAD = {
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Return the weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ],
    "tool_choice": "auto",
}


def _message(payload):
    """Full assistant message (content / tool_calls), not just text."""
    return payload["choices"][0]["message"]


def _finish(payload):
    return payload["choices"][0]["finish_reason"]


def test_tools_served_by_batch_path():
    """WP1 2b-2 tools wiring: tools[] no longer forces the serial path.

    Acceptance:
      * a tools request reaches continuous batching (batched rises, no
        tools_requested fallback, token retired from /api/metrics);
      * the assistant message and finish_reason are IDENTICAL to the serial
        path under --temp 0 (§0 principle 1). The batch tail must run the
        same AgentPipeline::finalize + finish_reason normalization.
    """
    with Server(batch=False) as off:
        r_off = off.chat(extra=TOOLS_PAYLOAD)
    with Server(batch=True) as on:
        r_on = on.chat(extra=TOOLS_PAYLOAD)
        j = on.metrics()
        logs = on.logs()

    assert j["batch"]["batched"] >= 1, "tools request fell back to serial instead of using batching"
    assert "tools_requested" not in j["batch"]["by_reason"], (
        "retired tools_requested gate still present in /api/metrics"
    )
    assert "[batch] fallback reason=tools_requested" not in logs, (
        "tools request logged a fallback: " + logs[-1500:]
    )

    assert _message(r_on) == _message(r_off), (
        "assistant message differs between batch and serial tool paths"
    )
    assert _finish(r_on) == _finish(r_off), (
        "finish_reason differs between batch and serial tool paths"
    )
    # OpenAI contract: a parsed tool call must override stop/length.
    if _message(r_on).get("tool_calls"):
        assert _finish(r_on) == "tool_calls"
