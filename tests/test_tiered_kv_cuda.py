#!/usr/bin/env python3
"""Three-tier KV cache end-to-end test on CUDA.

Scenario (arXiv:2609.04852 KVMem working set):
  * L1 = GPU paged KV, capped to --kvmem-budget tokens
  * L2 = host blob pool reached over PCIe (D2H/H2D) when the window clips
  * L3 = optional file-backed LRU store for prefix-cache blobs

This test drives a real CUDA server at the model's MAX context with a tiny
GPU budget, sends two turns sharing a session so the resident window must
clip and then recall archived pages. It asserts:
  1. server accepts max context with a 512-token GPU pool (logical > physical)
  2. the clip forced L1 -> L2 archival (KVMem restore logs)
  3. archived pages were recalled on turn 2 (PCIe H2D) and generation succeeded
  4. output is non-empty and deterministic across identical reruns

Model: Llama-3.1-8B-Instruct-Q2_K (131072 native context, 3.0 GB, fits 6 GB
GPU with all 32 layers offloaded).

Run manually:
    python3 tests/test_tiered_kv_cuda.py
"""

import json
import os
import subprocess
import sys
import time
import urllib.request
import urllib.error

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = "/mnt/g/AI/Meta-Llama-3.1-8B-Instruct/Meta-Llama-3.1-8B-Instruct-Q2_K.gguf"
PORT = 18081
URL = "http://127.0.0.1:{}/v1/chat/completions".format(PORT)
LOG = "/tmp/forge_tiered_kv_test.log"
L3DIR = "/tmp/forge_kv_l3_test"
PARA = "The quick brown fox jumps over the lazy dog near the river bank. "
TURN = PARA * 28  # ~400 tokens/turn; two turns ~827 tokens > 512 budget

fails = []


def check(cond, msg):
    print(("  [PASS] " if cond else "  [FAIL] ") + msg, flush=True)
    if not cond:
        fails.append(msg)


def run_server(budget, extra_env=None):
    env = os.environ.copy()
    env.update(
        {
            "FORGE_LOG_LEVEL": "info",
            "FORGE_KVMEM_RECALL": "8",
            "FORGE_KVMEM_RECALL_DEBUG": "1",
            "FORGE_KVMEM_RESTORE_DEBUG": "1",
        }
    )
    if extra_env:
        env.update(extra_env)
    cmd = [
        os.path.join(ROOT, "build/forge-server"),
        "-m",
        MODEL,
        "-ngl",
        "32",
        "-c",
        "131072",
        "--kvmem",
        "--kvmem-budget",
        str(budget),
        "--kvmem-sink",
        "16",
        "--kvmem-gen-reserve",
        "8",
        "--kvmem-retrieval",
        "recent",
        "--kv-l3-backend",
        "file",
        "--kv-l3-dir",
        L3DIR,
        "--kv-l3-bytes",
        "104857600",
        "--kv-l3-segment-bytes",
        "4194304",
        "--kv-host-pool-bytes",
        "33554432",
        "--port",
        str(PORT),
        "--host",
        "127.0.0.1",
    ]
    lf = open(LOG, "w")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
    for i in range(120):
        if proc.poll() is not None:
            lf.close()
            raise RuntimeError("server exited early: " + str(proc.returncode))
        try:
            with urllib.request.urlopen(
                "http://127.0.0.1:{}/v1/models".format(PORT), timeout=2
            ) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(1)
    else:
        proc.terminate()
        lf.close()
        raise RuntimeError("server not ready")
    return proc, lf


def chat(text, sid, delta=False):
    key = "delta_messages" if delta else "messages"
    body = {
        "model": "forge",
        key: [{"role": "user", "content": text}],
        "temperature": 0,
        "max_tokens": 6,
        "stream": False,
        "session_id": sid,
    }
    req = urllib.request.Request(
        URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read().decode())["choices"][0]["message"]["content"]


def main():
    if not os.path.exists(MODEL):
        print("SKIP: model not found", MODEL)
        return 0
    subprocess.run(["pkill", "-9", "-x", "forge-server"], check=False)
    time.sleep(2)
    subprocess.run(["rm", "-rf", L3DIR], check=False)

    print("== Tiered run: max ctx 131072, GPU budget 512 ==", flush=True)

    def tiered_sequence():
        proc, lf = run_server(512)
        try:
            o1 = chat(TURN, "kv-test")
            o2 = chat(TURN, "kv-test", delta=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
            lf.close()
        return o1, o2, open(LOG, errors="replace").read()

    out1, out2, log = tiered_sequence()
    print("turn1:", repr(out1[:80]), flush=True)
    print("turn2:", repr(out2[:80]), flush=True)
    # Repeat the identical sequence in a fresh server for determinism.
    _, out2b, _ = tiered_sequence()
    print("turn2 rerun:", repr(out2b[:80]), flush=True)

    check(
        "logical ctx=131072" in log and "gpu pool=512" in log,
        "max context enabled with tiny GPU pool (logical 131072 > 512)",
    )
    check(
        "KVMem restore:" in log,
        "L1->L2 archival/restore happened (GPU pages offloaded to host via PCIe)",
    )
    check(
        "recalled" in log and "archived page" in log,
        "archived pages recalled from host on a later turn",
    )
    check(bool(out1 and out2 and out2b), "all turns generated non-empty output")
    check(out2 == out2b, "identical 2-turn sessions produce identical text (deterministic)")

    # Baseline: no clipping (budget >> prompt), must still produce text. This
    # proves the tiered machinery does not break normal generation.
    print("== Baseline run: budget 2048 (no clip) ==", flush=True)
    subprocess.run(["pkill", "-9", "-x", "forge-server"], check=False)
    time.sleep(2)
    proc, lf = run_server(2048)
    try:
        b1 = chat(TURN, "kv-base")
        b2 = chat(TURN, "kv-base", delta=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
        lf.close()
    base_log = open(LOG, errors="replace").read()
    check(
        "exceeds the window budget" not in base_log,
        "baseline (2048) did not clip an 827-token conversation",
    )
    check(bool(b1 and b2), "baseline produced non-empty output")
    print(
        "\n{}: {} passed, {} failed".format(
            "FAILED" if fails else "PASSED", 8 - len(fails), len(fails)
        ),
        flush=True,
    )
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
