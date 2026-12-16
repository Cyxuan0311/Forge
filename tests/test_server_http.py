"""M2 acceptance: concurrent SSE requests against forge-server.

Opt-in because it needs a real GGUF model and spawns a server subprocess:

    FORGE_SERVER_MODEL=/path/model.gguf \
        python3 -m pytest tests/test_server_http.py -v

Skips in PR CI (no model). Both arms run with --paged-kv; the batch arm adds
FORGE_SERVER_BATCH=1. See docs/optimization-roadmap_zh.md section 5 (M2).

Environment traps handled here:
* a local http_proxy would route 127.0.0.1 through a dead proxy -> use an
  opener with an empty ProxyHandler;
* start forge-server directly (no `timeout` wrapper) so terminate() kills the
  real process;
* server stdout/stderr go to DEVNULL so a full pipe cannot deadlock the child.
"""

import json
import os
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SERVER_BIN = ROOT / "build" / "forge-server"
MODEL = os.environ.get("FORGE_SERVER_MODEL", "")
PROMPT = "The capital of France is"
MAX_TOKENS = 16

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
    def __init__(self, batch):
        self.port = _free_port()
        env = os.environ.copy()
        if batch:
            env["FORGE_SERVER_BATCH"] = "1"
        else:
            env.pop("FORGE_SERVER_BATCH", None)
        cmd = [
            str(SERVER_BIN),
            "-m",
            MODEL,
            "--port",
            str(self.port),
            "-ngl",
            "0",  # CPU-only: no GPU required in CI
            "-c",
            "256",
            "--paged-kv",  # continuous batching needs per-seq KV slots
        ]
        self.proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def wait_ready(self, timeout_s=90):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError("forge-server exited during startup")
            try:
                with _opener().open(
                    "http://127.0.0.1:{}/health".format(self.port), timeout=1
                ) as resp:
                    if resp.status == 200:
                        return
            except (urllib.error.URLError, OSError):
                time.sleep(0.2)
        raise RuntimeError("forge-server did not become ready")

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)

    def __enter__(self):
        self.wait_ready()
        return self

    def __exit__(self, *exc):
        self.close()


def _chat(server, stream=True, max_tokens=MAX_TOKENS, read_chunks=None):
    """Return (text, saw_done). read_chunks stops early to simulate a hangup."""
    body = {
        "model": "forge",
        "messages": [{"role": "user", "content": PROMPT}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": stream,
    }
    req = urllib.request.Request(
        "http://127.0.0.1:{}/v1/chat/completions".format(server.port),
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with _opener().open(req, timeout=180) as resp:
        if not stream:
            payload = json.loads(resp.read().decode("utf-8"))
            return payload["choices"][0]["message"]["content"], True

        text = []
        done = False
        seen = 0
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
            seen += 1
            if read_chunks is not None and seen >= read_chunks:
                break  # closing the response simulates a client disconnect
    return "".join(text), done


def _concurrent(server, n=4):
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
        t.join(timeout=180)
    assert not errors, "concurrent request failures: {}".format(errors)
    return results


def test_concurrent_sse_matches_single_request_baseline():
    """Document M2 exit criterion: 4 concurrent streams, all [DONE], same text."""
    with Server(batch=True) as server:
        baseline, base_done = _chat(server)
        assert base_done and baseline, "single-request baseline produced nothing"

        results = _concurrent(server, 4)
        for i, (text, done) in enumerate(results):
            assert done, "request {} never emitted [DONE]".format(i)
            assert text == baseline, "request {} diverged: {!r} vs baseline {!r}".format(
                i, text, baseline
            )


def test_batch_matches_legacy_serial_path():
    """Greedy text must be unchanged when the batching driver is enabled."""
    with Server(batch=False) as legacy:
        legacy_text, legacy_done = _chat(legacy)
    assert legacy_done and legacy_text

    with Server(batch=True) as batched:
        batch_text, batch_done = _chat(batched)
    assert batch_done
    assert batch_text == legacy_text


def test_client_disconnect_does_not_break_server():
    """An early hangup must not wedge the shared scheduler for later requests."""
    with Server(batch=True) as server:
        _chat(server, max_tokens=64, read_chunks=2)
        time.sleep(0.2)
        text, done = _chat(server)
        assert done and text, "server stopped serving after a client disconnect"


def _request(server, path, body):
    req = urllib.request.Request(
        "http://127.0.0.1:{}{}".format(server.port, path),
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    return _opener().open(req, timeout=180)


def _anthropic(server, stream):
    body = {
        "model": "forge",
        "system": "Answer briefly.",
        "messages": [{"role": "user", "content": PROMPT}],
        "temperature": 0,
        "max_tokens": MAX_TOKENS,
        "stream": stream,
    }
    with _request(server, "/v1/messages", body) as resp:
        if not stream:
            return json.loads(resp.read().decode("utf-8"))

        events, text, stop_reason, event = [], [], None, None
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if line.startswith("event:"):
                event = line[6:].strip()
                events.append(event)
            elif line.startswith("data:"):
                payload = json.loads(line[5:].strip())
                delta = payload.get("delta", {})
                if delta.get("type") == "text_delta":
                    text.append(delta.get("text", ""))
                if event == "message_delta":
                    stop_reason = delta.get("stop_reason")
        return {"events": events, "text": "".join(text), "stop_reason": stop_reason}


def test_anthropic_messages_non_stream_and_stream():
    """Claude-compatible payloads must work in both response modes."""
    with Server(batch=True) as server:
        obj = _anthropic(server, stream=False)
        assert obj["type"] == "message" and obj["role"] == "assistant"
        assert obj["stop_reason"] in ("end_turn", "max_tokens", "tool_use")
        assert any(b.get("type") == "text" and b.get("text") for b in obj["content"])
        assert obj["usage"]["output_tokens"] > 0

        streamed = _anthropic(server, stream=True)
        for expected in (
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop",
        ):
            assert expected in streamed["events"], "missing SSE event: " + expected
        assert streamed["text"], "no text_delta in Anthropic stream"
        assert streamed["stop_reason"] == obj["stop_reason"] or streamed["stop_reason"]


def test_openai_stream_announces_reasoning_content_delta():
    """The reasoning_content extension must be visible from the first chunk."""
    body = {
        "messages": [{"role": "user", "content": PROMPT}],
        "temperature": 0,
        "max_tokens": 4,
        "stream": True,
        "include_reasoning": True,
    }
    with Server(batch=True) as server, _request(server, "/v1/chat/completions", body) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if line.startswith("data:") and line[5:].strip() != "[DONE]":
                chunk = json.loads(line[5:].strip())
                delta = chunk["choices"][0]["delta"]
                assert "reasoning_content" in delta, "first chunk must announce the delta key"
                break
