#!/usr/bin/env python3
r"""End-to-end test for ``FORGE_SWA_RING`` on paged KV (CUDA, SWA model).

Why this test exists
--------------------
``FORGE_SWA_RING`` gives each CUDA SWA layer a fixed-size ring page table of
``ring_pages = ceil(window/page_size)`` entries, so a logical KV position ``j``
maps to slot ``(j/page_size) % ring_pages`` and physical pages are reused in
place. The kernel-level net in ``tests/test_tiled_prefill_formats.cpp`` proves
the read side wraps, but it cannot prove the host actually *passes*
``ring_pages`` down every launcher, that the device page-table mirror is kept
in sync, or that a real inference run stays in bounds.

Building this test found three real defects that short prompts could not see:

* the seven single-sequence paged decode launchers accepted ``ring_pages`` in
  their kernels but never forwarded it -> ``page_ids[j/page_size]`` walked off
  the ring-sized table once ``j >= window`` (``illegal memory access`` ->
  sticky CUDA error -> failed ``cudaMalloc`` -> ``terminate``, ``exit=-6``);
* ``ensure_seq_capacity``'s ring branch fills a previously ``-1`` slot in
  place, but the incremental device-mirror upload only appends
  ``[d_synced, n)`` and ``n`` is fixed -> the mirror kept stale ``-1`` entries
  and decode silently read the wrong pages;
* there was no way to observe whether the ring was enabled at all, so an A/B
  could be a false green. ``PagedKVStorage::init()`` now logs
  ``PagedKVStorage SWA: window=..., ring=enabled|disabled, ...`` at INFO.

Two scenarios
-------------
``parity`` (short context, below the SWA window)
    Strict OFF/ON text identity over alternating A/B rounds. This exercises
    the full ring machinery (fixed table, slot allocation, mirror upload,
    launcher forwarding) without the physical pages being reused yet.
    It is what caught the stale-mirror bug.

``survival`` (long context, beyond the SWA window)
    ON arm runs twice with a prompt longer than the window, so the wrap
    boundary is actually crossed in prefill and decode. Guards require
    ``exit=0``, no CUDA/STL fatal error, non-empty text, and ON-arm
    determinism. This is what caught the OOB crash.

Why ``survival`` does NOT assert OFF/ON identity
------------------------------------------------
Some architectures (currently LFM3) do not apply a SWA band mask on their
paged CUDA path: ``AttentionExecutor`` is called with ``mask=nullptr`` and
``kv_start=0``, so the OFF arm attends the *entire* history from its absolute
page table. With the ring enabled, physical pages past the window are reused,
so the OFF and ON arms are no longer looking at the same logical rows. The
difference is a pre-existing SWA-mask gap in that engine, not a ring bug; it
shows up as soon as the context crosses the window. Architectures that do
apply the band mask (e.g. Gemma4's ``swa_band_mask``) are expected to be
token-identical here too. ``FORGE_SWA_RING_REQUIRE_PARITY=1`` opts into that
stricter comparison for such models.

Both arms share ``--paged-kv -v``; ``--cuda-graph`` is deliberately excluded
(paged KV forces the imperative path). ``FORGE_SWA_RING`` is a presence check
read once per process via a function-local static, so the arms must be
separate processes and arm A must never inherit it -- the harness passes a
dict env straight to ``subprocess`` (never a shell) and this script removes
the variable from the parent environment before running.

Standalone
----------
::

    FORGE_SWA_RING_MODEL=/mnt/g/AI/LFM3-1.7B-GGUF/LFM3-1.7B-Q8_0.gguf \
        python3 tests/test_swa_ring_e2e.py --rounds 3

    python3 tests/test_swa_ring_e2e.py \
        --model /path/model.gguf --bin-a build/forge-cli --rounds 3

pytest
------
::

    FORGE_SWA_RING_MODEL=/mnt/g/AI/LFM3-1.7B-GGUF/LFM3-1.7B-Q8_0.gguf \
        pytest tests/test_swa_ring_e2e.py -v

Skips without a model, so it is safe in PR CI. Requires a CUDA build and a
model with SWA layers plus GGUF ``attention.sliding_window`` metadata
(e.g. LFM3-1.7B: 24 layers, 5 SWA layers, window=256, head_dim=128).

Exit code: 0 = all guards and all scenarios passed, 1 = divergence / fatal
error / guard failure, 2 = bad configuration.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_ab_greedy_text_diff import (  # noqa: E402
    AbConfig,
    FATAL_RE,
    apply_cli_overrides,
    build_parser,
    config_from_env,
    extract_generated_text,
    run_ab,
)

try:
    import pytest
except ImportError:  # standalone use does not require pytest
    pytest = None

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BIN = str(ROOT / "build" / "forge-cli")

# Environment variable whose PRESENCE enables the ring (value is ignored).
RING_ENV = "FORGE_SWA_RING"
# Both arms get this so FORGE_ATTN_DEBUG proves the paged CUDA path ran.
DEBUG_ENV = {"FORGE_ATTN_DEBUG": "1"}
# -v makes LOG_INFO visible on stderr (where the SWA state is reported).
# --cuda-graph is deliberately absent: paged KV forces the imperative path.
SHARED_ARGS = ["--paged-kv", "-v"]

SWA_STATE_RE = re.compile(
    r"PagedKVStorage SWA: window=(\d+), swa_layers=(\d+), "
    r"ring=(enabled|disabled), ring_pages=(\d+), ring_layers=(\d+)"
)
PROMPT_TOKENS_RE = re.compile(r"\[\s*(\d+)\s+prompt")
PAGED_DECODE_RE = re.compile(r"paged=1")

# ~30 tokens per repetition. 2 reps -> 61 tokens (below LFM3's 256 window),
# 20 reps -> 601 tokens (well beyond it). The index keeps the sentences varied
# so the tokenizer does not collapse them into one repeated token.
LONG_SENTENCE = (
    "The numbered item {i} describes a small village near a wide river, "
    "with a stone bridge, two mills, and a market that opens at dawn. "
)
SHORT_REPS = 2
LONG_REPS = 20
LONG_TOKENS = 48
DEFAULT_ROUNDS = 3
DEFAULT_TIMEOUT = 600.0


def prompt_for(reps: int) -> str:
    return "".join(LONG_SENTENCE.format(i=i) for i in range(1, reps + 1))


@dataclass
class SwaTestConfig:
    model: str
    bin_a: str
    bin_b: str
    ctx: int
    rounds: int
    timeout: float
    require_parity: bool
    extra_args: List[str] = field(default_factory=list)
    env_a: Dict[str, str] = field(default_factory=dict)
    env_b: Dict[str, str] = field(default_factory=dict)


def swa_config(args: Optional[argparse.Namespace] = None) -> SwaTestConfig:
    """Env-derived config plus the SWA-ring-specific env/flags for both arms."""
    base = config_from_env()
    if args is not None:
        base = apply_cli_overrides(base, args)
    cfg = SwaTestConfig(
        model=os.environ.get("FORGE_SWA_RING_MODEL", base.model),
        bin_a=base.bin_a,
        bin_b=base.bin_b,
        ctx=base.ctx,
        rounds=base.rounds,
        timeout=base.timeout,
        require_parity=os.environ.get("FORGE_SWA_RING_REQUIRE_PARITY") == "1",
        extra_args=list(base.extra_args) + SHARED_ARGS,
        env_a=dict(DEBUG_ENV),
        env_b=dict(DEBUG_ENV),
    )
    cfg.env_b[RING_ENV] = "1"
    return cfg


def config_errors(cfg: SwaTestConfig) -> List[str]:
    out = []
    if not cfg.model:
        out.append("model path is not set (FORGE_SWA_RING_MODEL / --model)")
    elif not Path(cfg.model).is_file():
        out.append("model not found: " + cfg.model)
    for label, binary in (("A", cfg.bin_a), ("B", cfg.bin_b)):
        if not Path(binary).is_file():
            out.append("binary {} not found: {}".format(label, binary))
    if "--cuda-graph" in cfg.extra_args:
        out.append("--cuda-graph cannot be used here (paged KV forces imperative)")
    if cfg.rounds < 1:
        out.append("rounds must be >= 1")
    if cfg.ctx < 1:
        out.append("ctx must be >= 1")
    return out


def parse_swa_state(stderr: str):
    """Return (window, swa_layers, ring_enabled, ring_pages, ring_layers) or None."""
    matches = list(SWA_STATE_RE.finditer(stderr))
    if not matches:
        return None
    m = matches[-1]
    return (
        int(m.group(1)),
        int(m.group(2)),
        m.group(3) == "enabled",
        int(m.group(4)),
        int(m.group(5)),
    )


def parse_prompt_tokens(stdout: str) -> Optional[int]:
    m = PROMPT_TOKENS_RE.search(stdout)
    return int(m.group(1)) if m else None


def run_cli(cfg: SwaTestConfig, prompt: str, n: int, ring_on: bool):
    """One CLI process. Returns (extracted_text, stdout, stderr, returncode)."""
    cmd = [
        cfg.bin_b if ring_on else cfg.bin_a,
        "-m",
        cfg.model,
        "-p",
        prompt,
        "-n",
        str(n),
        "--temp",
        "0",
        "-c",
        str(cfg.ctx),
    ] + list(cfg.extra_args)
    env = os.environ.copy()
    # A clean OFF arm is essential: a leaked FORGE_SWA_RING in the parent would
    # enable the ring on both arms and make the comparison a false green.
    env.pop(RING_ENV, None)
    env.update(cfg.env_b if ring_on else cfg.env_a)
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=cfg.timeout,
        check=False,
    )
    return extract_generated_text(proc.stdout), proc.stdout, proc.stderr, proc.returncode


def state_guards(stderr: str, want_ring: bool, tag: str) -> List[str]:
    """Assert the ring state log exists and matches the arm."""
    state = parse_swa_state(stderr)
    if state is None:
        return [
            "{}: missing 'PagedKVStorage SWA:' INFO log (needs -v and a paged SWA model)".format(
                tag
            )
        ]
    win, swa_layers, ring_on, rp, rl = state
    errs = []
    if ring_on != want_ring:
        errs.append(
            "{}: ring={} but expected {}".format(
                tag, "enabled" if ring_on else "disabled", "enabled" if want_ring else "disabled"
            )
        )
    if win <= 0 or swa_layers <= 0:
        errs.append(
            "{}: model has no SWA geometry (window={}, swa_layers={})".format(tag, win, swa_layers)
        )
    if want_ring and (rp <= 0 or rl <= 0):
        errs.append(
            "{}: ring geometry degenerate (ring_pages={}, ring_layers={})".format(tag, rp, rl)
        )
    return errs


def runtime_guards(
    stdout: str,
    stderr: str,
    rc: int,
    text: str,
    tag: str,
    need_window_cross: bool,
    cfg: SwaTestConfig,
) -> List[str]:
    errs = []
    if rc != 0:
        errs.append("{}: exited {}".format(tag, rc))
    if FATAL_RE.search(stderr):
        errs.append("{}: fatal CUDA/STL error in stderr".format(tag))
    if not text:
        errs.append("{}: produced no generated text".format(tag))
    if not PAGED_DECODE_RE.search(stderr):
        errs.append("{}: no paged decode backend logged (FORGE_ATTN_DEBUG)".format(tag))
    state = parse_swa_state(stderr)
    ntok = parse_prompt_tokens(stdout)
    if need_window_cross:
        if ntok is None:
            errs.append("{}: cannot parse '[N prompt, ...]'".format(tag))
        elif state and ntok <= state[0]:
            errs.append(
                "{}: prompt tokens {} <= SWA window {} -- wrap never "
                "exercised (false green)".format(tag, ntok, state[0])
            )
        if state and cfg.ctx <= state[0]:
            errs.append(
                "{}: ctx {} <= window {} -- cannot cross the wrap".format(tag, cfg.ctx, state[0])
            )
    return errs


def parity_ab_config(cfg: SwaTestConfig, n: int) -> AbConfig:
    """Harness config for the short-context OFF/ON text comparison."""
    return AbConfig(
        model=cfg.model,
        bin_a=cfg.bin_a,
        bin_b=cfg.bin_b,
        prompt=prompt_for(SHORT_REPS),
        tokens=n,
        ctx=cfg.ctx,
        rounds=cfg.rounds,
        timeout=cfg.timeout,
        env_a=dict(cfg.env_a),
        env_b=dict(cfg.env_b),
        extra_args=list(cfg.extra_args),
    )


def check_parity_guards(report, cfg: SwaTestConfig) -> List[str]:
    """Per-round guards on the harness' A/B results."""
    errs = []
    for row in report.rounds:
        if not row.get("A") or not row.get("B"):
            continue
        a, b = row["A"], row["B"]
        n = row["round"]
        errs += ["round {} A: {}".format(n, e) for e in state_guards(a.stderr, False, "parity OFF")]
        errs += ["round {} B: {}".format(n, e) for e in state_guards(b.stderr, True, "parity ON")]
        errs += [
            "round {} A: {}".format(n, e)
            for e in runtime_guards(
                a.stdout, a.stderr, a.returncode, a.text, "parity OFF", False, cfg
            )
        ]
        errs += [
            "round {} B: {}".format(n, e)
            for e in runtime_guards(
                b.stdout, b.stderr, b.returncode, b.text, "parity ON", False, cfg
            )
        ]
    return errs


def check_survival(cfg: SwaTestConfig, n: int) -> List[str]:
    """Long-context ON arm: no OOB, wraps, deterministic, optionally parity."""
    prompt = prompt_for(LONG_REPS)
    errs = []
    texts = []
    for i in (1, 2):
        text, out, err, rc = run_cli(cfg, prompt, n, True)
        tag = "survival ON#{}".format(i)
        errs += state_guards(err, True, tag)
        errs += runtime_guards(out, err, rc, text, tag, True, cfg)
        texts.append(text)
    if texts[0] != texts[1]:
        errs.append("survival: ON arm is not deterministic across two runs")

    if cfg.require_parity:
        off_text, off_out, off_err, off_rc = run_cli(cfg, prompt, n, False)
        errs += state_guards(off_err, False, "survival OFF")
        errs += runtime_guards(off_out, off_err, off_rc, off_text, "survival OFF", True, cfg)
        if off_text != texts[0]:
            errs.append("survival: OFF/ON text differs (FORGE_SWA_RING_REQUIRE_PARITY=1)")
    return errs


def run_e2e(args: Optional[argparse.Namespace] = None):
    """Return (list of printable summary lines, all errors)."""
    cfg = swa_config(args)
    problems = config_errors(cfg)
    if problems:
        return [], problems

    lines: List[str] = []
    errs: List[str] = []

    # 1. Short-context strict OFF/ON text identity (alternating rounds).
    leaked = os.environ.pop(RING_ENV, None)
    try:
        report = run_ab(parity_ab_config(cfg, LONG_TOKENS))
    finally:
        if leaked is not None:
            os.environ[RING_ENV] = leaked
    lines.append(
        "[swa-ring] parity ({} reps, {} rounds): {}".format(
            SHORT_REPS, cfg.rounds, "IDENTICAL" if report.all_identical else "DIFF"
        )
    )
    lines.append("[swa-ring] " + report.summary.splitlines()[0])
    for row in report.rounds:
        if not row.get("diff") or row["diff"].identical:
            continue
        lines.append("[swa-ring]   round {}: {}".format(row["round"], row["diff"].describe()))
    if not report.all_identical:
        errs.append("parity: OFF/ON generated text diverged")
    errs += check_parity_guards(report, cfg)

    # 2. Long-context ON-arm survival + determinism (real wrap boundary).
    started = time.monotonic()
    survival = check_survival(cfg, LONG_TOKENS)
    lines.append(
        "[swa-ring] survival ({} reps, {} tokens, {:.0f}s): {}".format(
            LONG_REPS, LONG_TOKENS, time.monotonic() - started, "PASS" if not survival else "FAIL"
        )
    )
    errs += survival

    if cfg.require_parity:
        lines.append("[swa-ring] long-context OFF/ON parity: REQUIRED")
    return lines, errs


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    lines, errs = run_e2e(args)
    if not lines:
        for q in errs:
            print("[swa-ring] config error: " + q, file=sys.stderr)
        print("[swa-ring] set FORGE_SWA_RING_MODEL=/path/model.gguf", file=sys.stderr)
        return 2
    for line in lines:
        print(line)
    if errs:
        for q in errs:
            print("[swa-ring] FAILURE: " + q, file=sys.stderr)
        print("[swa-ring] RESULT: FAIL")
        return 1
    print("[swa-ring] RESULT: PASS")
    return 0


def test_swa_ring_e2e():
    """pytest entry: skipped without a model, otherwise all gates enforced."""
    problems = config_errors(swa_config())
    if problems:
        if pytest is None:
            return
        pytest.skip("SWA ring model/bin unavailable: " + "; ".join(problems))
    lines, errs = run_e2e()
    assert not errs, "\n".join(lines) + "\n" + "\n".join(errs)


if __name__ == "__main__":
    sys.exit(main())
