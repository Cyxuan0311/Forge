#!/usr/bin/env python3
r"""Greedy A/B text-diff harness for ``forge-cli``.

Why this exists
---------------
Most Forge work (CUDA Graph gate, quantisation dispatch, graph builders) is
validated by running the same greedy prompt twice and diffing the generated
text. Doing that by hand is error-prone:

* debug prints on stderr pollute the comparison when ``2>&1`` is used;
* the statistics line contains timing numbers that differ on every run;
* a single timing sample can drift by >5% on this machine.

The harness therefore:

* captures stdout and stderr **separately** (never ``2>&1``);
* strips ANSI colour and trailing statistics lines before diffing, so only the
  generated text is compared;
* alternates A/B order over ``--rounds`` (default 3) and reports min/median of
  the decode time instead of trusting one sample;
* reports ``DIFF at token N`` rather than just "different";
* merges extra env vars into a dict passed straight to ``subprocess`` -- never
  through a shell string (see docs/optimization-roadmap_zh.md section 9.3).

Standalone
----------
::

    FORGE_AB_MODEL=/path/model.gguf python tests/test_ab_greedy_text_diff.py \
        --env-b FORGE_NO_CAPTURE=1 --rounds 3

    python tests/test_ab_greedy_text_diff.py \
        --model /path/model.gguf \
        --bin-a build/forge-cli --bin-b build/forge-cli \
        --env-b FORGE_NO_CAPTURE=1

Exit code: 0 = all rounds identical, 1 = divergence / runtime error,
2 = bad configuration.

pytest
------
::

    FORGE_AB_MODEL=/path/model.gguf pytest tests/test_ab_greedy_text_diff.py -v

Skips when no model/binary is configured, so it is safe in PR CI (which has no
model files). Configuration comes from ``FORGE_AB_*`` env vars or the CLI flags;
the pytest case always uses the env-var form so pytest's own argv is untouched.
"""

from __future__ import annotations

import argparse
import os
import re
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

try:
    import pytest
except ImportError:  # standalone use does not require pytest
    pytest = None

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BIN = ROOT / "build" / "forge-cli"
DEFAULT_PROMPT = "The capital of France is"

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
DECODE_MS_RE = re.compile(r"\bdecode\s+(\d+)\s+ms\b", re.I)
# One-shot mode unconditionally prints a startup banner whose last line is
# "Startup total: 10658.6 ms (...)" -- every timing in it differs between two
# launches, so it must be dropped before diffing. Interactive mode instead ends
# its chrome at "Commands:", handled below.
STARTUP_BANNER_END_RE = re.compile(r"^\s*Startup total:")
FATAL_RE = re.compile(
    r"illegal memory access|CUDA malloc failed|terminate called|"
    r"cudaStream(?:Begin|End)Capture failed|std::bad_alloc",
    re.I,
)
CAPTURE_RE = re.compile(r"captured and instantiated graph", re.I)

# forge_print_stats_line() emits one coloured line shaped like:
#   [123 prompt, prefill 456 ms (270.1 t/s) | 64 gen, decode 1234 ms (...)]
# plus optional spec rows and --perf summaries. All of them contain run-specific
# numbers, so they must be removed before diffing. Only *trailing* lines are
# stripped, which keeps generated prose that happens to mention "t/s" intact.
TRAILER_RES = [
    re.compile(r"^\s*\[\s*\d+\s+prompt\b"),
    re.compile(r"\bgen,\s*decode\b"),
    re.compile(r"\bms/tok\b"),
    re.compile(r"\b(?:t/s|tok/s)\)"),
    re.compile(r"^\s*(?:Prefill|Decode)\s+\d+\s+tokens?:"),
    re.compile(r"^\s*(?:Acceptance rate|Tokens/step):"),
    re.compile(r"^\s*\[Forge\b"),
    re.compile(r"^\s*\[prof\]"),
]


@dataclass
class AbConfig:
    model: str
    bin_a: str
    bin_b: str
    prompt: str = DEFAULT_PROMPT
    tokens: int = 64
    ctx: int = 1024
    rounds: int = 3
    timeout: float = 600.0
    env_a: Dict[str, str] = field(default_factory=dict)
    env_b: Dict[str, str] = field(default_factory=dict)
    extra_args: List[str] = field(default_factory=list)


@dataclass
class RunResult:
    label: str
    text: str
    wall_ms: float
    decode_ms: Optional[float]
    returncode: int
    stdout: str
    stderr: str
    capture_seen: bool

    @property
    def metric_ms(self) -> float:
        """Decode time when parseable, otherwise host wall (both A/B use the same rule)."""
        return self.decode_ms if self.decode_ms is not None else self.wall_ms


@dataclass
class DiffResult:
    identical: bool
    first_diff_token: Optional[int]
    a_token: str
    b_token: str

    def describe(self) -> str:
        if self.identical:
            return "IDENTICAL"
        if self.first_diff_token is None:
            return "DIFF (whitespace/punctuation only)"
        return "DIFF at token {}: A={!r} B={!r}".format(
            self.first_diff_token, self.a_token, self.b_token
        )


@dataclass
class AbReport:
    rounds: List[dict]
    all_identical: bool
    errors: List[str]
    summary: str


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def is_trailer_line(line: str) -> bool:
    return any(pattern.search(line) for pattern in TRAILER_RES)


def extract_generated_text(stdout: str) -> str:
    """Isolate generated prose from one-shot CLI stdout.

    One-shot mode prints a leading blank line, then the streamed text, then two
    blank lines and the statistics line. Interactive mode additionally prints a
    banner containing a ``Commands:`` line; everything up to it is chrome.
    """
    lines = strip_ansi(stdout).replace("\r\n", "\n").split("\n")

    for i, line in enumerate(lines):
        if "Commands:" in line:
            lines = lines[i + 1 :]
            break
    else:
        # One-shot mode: drop everything through the "Startup total:" line.
        # Those lines carry per-run timings (model/tokenizer load, warmup) and
        # would otherwise make every A/B comparison a false DIFF.
        for i, line in enumerate(lines):
            if STARTUP_BANNER_END_RE.match(line):
                lines = lines[i + 1 :]
                break

    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and (not lines[-1].strip() or is_trailer_line(lines[-1])):
        lines.pop()

    return "\n".join(lines).strip()


def parse_decode_ms(stdout: str) -> Optional[float]:
    match = DECODE_MS_RE.search(strip_ansi(stdout))
    return float(match.group(1)) if match else None


def compare_texts(a: str, b: str) -> DiffResult:
    """Byte-exact equality, plus the first differing whitespace-delimited token."""
    if a == b:
        return DiffResult(True, None, "", "")

    tokens_a, tokens_b = a.split(), b.split()
    for i in range(max(len(tokens_a), len(tokens_b))):
        token_a = tokens_a[i] if i < len(tokens_a) else "<EOS>"
        token_b = tokens_b[i] if i < len(tokens_b) else "<EOS>"
        if token_a != token_b:
            return DiffResult(False, i, token_a, token_b)
    return DiffResult(False, None, "", "")


def run_once(cfg: AbConfig, label: str, binary: str, extra_env: Dict[str, str]) -> RunResult:
    cmd = [
        binary,
        "-m",
        cfg.model,
        "-p",
        cfg.prompt,
        "-n",
        str(cfg.tokens),
        "--temp",
        "0",
        "-c",
        str(cfg.ctx),
    ] + list(cfg.extra_args)

    # Dict-based env: the KEY=VALUE strings never pass through a shell, so the
    # shell-interpolation trap documented in section 9.3 cannot fire here.
    env = os.environ.copy()
    env.update(extra_env)

    started = time.monotonic()
    proc = subprocess.run(
        cmd,
        capture_output=True,  # stdout/stderr stay separate
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=cfg.timeout,
        check=False,
    )
    wall_ms = (time.monotonic() - started) * 1000.0

    return RunResult(
        label=label,
        text=extract_generated_text(proc.stdout),
        wall_ms=wall_ms,
        decode_ms=parse_decode_ms(proc.stdout),
        returncode=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
        capture_seen=bool(CAPTURE_RE.search(proc.stderr)),
    )


def run_ab(cfg: AbConfig, verbose: bool = True) -> AbReport:
    rows: List[dict] = []
    errors: List[str] = []
    all_identical = True

    for round_no in range(1, cfg.rounds + 1):
        # Alternate the order so a warming clock cannot favour one arm.
        order = ("A", "B") if round_no % 2 == 1 else ("B", "A")
        try:
            results = {
                "A": None,
                "B": None,
            }
            for label in order:
                binary = cfg.bin_a if label == "A" else cfg.bin_b
                extra_env = cfg.env_a if label == "A" else cfg.env_b
                results[label] = run_once(cfg, label, binary, extra_env)
        except subprocess.TimeoutExpired as exc:
            message = "round {}: timeout after {}s ({})".format(round_no, cfg.timeout, exc)
            errors.append(message)
            all_identical = False
            if verbose:
                print("[ab] " + message)
            continue
        except OSError as exc:
            message = "round {}: failed to launch binary ({})".format(round_no, exc)
            errors.append(message)
            all_identical = False
            if verbose:
                print("[ab] " + message)
            continue

        a: RunResult = results["A"]
        b: RunResult = results["B"]
        diff = compare_texts(a.text, b.text)

        round_errors = []
        for res in (a, b):
            if res.returncode != 0:
                round_errors.append("{} exit={}".format(res.label, res.returncode))
            if FATAL_RE.search(res.stderr):
                round_errors.append("{} fatal CUDA/STL error in stderr".format(res.label))
            if not res.text:
                round_errors.append("{} extracted no generated text".format(res.label))

        ok = diff.identical and not round_errors
        all_identical = all_identical and ok
        errors.extend("round {}: {}".format(round_no, e) for e in round_errors)

        row = {
            "round": round_no,
            "order": "".join(order),
            "ok": ok,
            "diff": diff,
            "A": a,
            "B": b,
            "errors": round_errors,
        }
        rows.append(row)

        if verbose:
            print(
                "[ab] round {}/{} ({}): A={:.0f}ms B={:.0f}ms  {}".format(
                    round_no,
                    cfg.rounds,
                    "".join(order),
                    a.metric_ms,
                    b.metric_ms,
                    diff.describe(),
                )
            )
            for problem in round_errors:
                print("[ab]   ERROR: " + problem)

    lines: List[str] = []
    identical_rounds = sum(1 for row in rows if row["ok"])
    lines.append(
        "[ab] RESULT: {} ({}/{} rounds identical)".format(
            "IDENTICAL" if all_identical else "DIFF", identical_rounds, cfg.rounds
        )
    )
    for row in rows:
        if not row["diff"].identical:
            lines.append("[ab]   round {}: {}".format(row["round"], row["diff"].describe()))
    if errors:
        lines.extend("[ab]   ERROR: " + e for e in errors)

    valid = [row for row in rows if row["A"] and row["B"]]
    if valid:
        for label in ("A", "B"):
            times = [row[label].metric_ms for row in valid]
            lines.append(
                "[ab] {} decode ms: min={:.0f} median={:.0f} ({} rounds)".format(
                    label, min(times), statistics.median(times), len(times)
                )
            )
        median_a = statistics.median([row["A"].metric_ms for row in valid])
        median_b = statistics.median([row["B"].metric_ms for row in valid])
        if median_a > 0:
            lines.append("[ab] median ratio B/A: {:.3f}".format(median_b / median_a))
    lines.append("[ab] note: timing is wall/decode ms, not a throughput measurement.")

    summary = "\n".join(lines)
    if verbose:
        print(summary)
    return AbReport(rows, all_identical, errors, summary)


def parse_env_spec(specs: Sequence[str]) -> Dict[str, str]:
    """Parse a list of ``KEY=VALUE`` strings into a dict."""
    out: Dict[str, str] = {}
    for spec in specs:
        if not spec.strip():
            continue
        if "=" not in spec:
            raise ValueError("env spec must be KEY=VALUE, got {!r}".format(spec))
        key, value = spec.split("=", 1)
        out[key.strip()] = value
    return out


def parse_env_var(name: str) -> Dict[str, str]:
    raw = os.environ.get(name, "")
    return parse_env_spec([part for part in raw.split(",") if part.strip()])


def config_from_env() -> AbConfig:
    default_bin = os.environ.get("FORGE_AB_BIN", str(DEFAULT_BIN))
    return AbConfig(
        model=os.environ.get("FORGE_AB_MODEL", ""),
        bin_a=os.environ.get("FORGE_AB_BIN_A", default_bin),
        bin_b=os.environ.get("FORGE_AB_BIN_B", default_bin),
        prompt=os.environ.get("FORGE_AB_PROMPT", DEFAULT_PROMPT),
        tokens=int(os.environ.get("FORGE_AB_N", "64")),
        ctx=int(os.environ.get("FORGE_AB_CTX", "1024")),
        rounds=int(os.environ.get("FORGE_AB_ROUNDS", "3")),
        timeout=float(os.environ.get("FORGE_AB_TIMEOUT", "600")),
        env_a=parse_env_var("FORGE_AB_ENV_A"),
        env_b=parse_env_var("FORGE_AB_ENV_B"),
    )


def validate_config(cfg: AbConfig) -> List[str]:
    problems: List[str] = []
    if not cfg.model:
        problems.append("FORGE_AB_MODEL is not set")
    elif not Path(cfg.model).is_file():
        problems.append("model not found: {}".format(cfg.model))
    for label, binary in (("A", cfg.bin_a), ("B", cfg.bin_b)):
        if not Path(binary).is_file():
            problems.append("binary {} not found: {}".format(label, binary))
    if cfg.rounds < 1:
        problems.append("rounds must be >= 1")
    if cfg.tokens < 1:
        problems.append("tokens must be >= 1")
    return problems


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default="", help="GGUF model path (or FORGE_AB_MODEL)")
    parser.add_argument("--bin-a", default="", help="binary for arm A")
    parser.add_argument("--bin-b", default="", help="binary for arm B")
    parser.add_argument("--prompt", default="", help="greedy prompt")
    parser.add_argument("-n", "--tokens", type=int, default=0, help="tokens to generate")
    parser.add_argument("-c", "--ctx", type=int, default=0, help="context size")
    parser.add_argument("--rounds", type=int, default=0, help="alternating A/B rounds (>=3)")
    parser.add_argument("--timeout", type=float, default=0.0, help="per-run timeout in seconds")
    parser.add_argument(
        "--env-a",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="extra env for arm A (repeatable)",
    )
    parser.add_argument(
        "--env-b",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="extra env for arm B (repeatable)",
    )
    parser.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        metavar="FLAG",
        help="extra forge-cli flag for BOTH arms (e.g. --cuda-graph; repeatable)",
    )
    return parser


def apply_cli_overrides(cfg: AbConfig, args: argparse.Namespace) -> AbConfig:
    """Overlay parsed CLI flags on an env-derived config (shared by both scripts)."""
    if args.model:
        cfg.model = args.model
    if args.bin_a:
        cfg.bin_a = args.bin_a
    if args.bin_b:
        cfg.bin_b = args.bin_b
    if args.prompt:
        cfg.prompt = args.prompt
    if args.tokens:
        cfg.tokens = args.tokens
    if args.ctx:
        cfg.ctx = args.ctx
    if args.rounds:
        cfg.rounds = args.rounds
    if args.timeout:
        cfg.timeout = args.timeout
    cfg.env_a.update(parse_env_spec(args.env_a))
    cfg.env_b.update(parse_env_spec(args.env_b))
    cfg.extra_args = list(args.extra_arg)
    return cfg


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = apply_cli_overrides(config_from_env(), args)

    problems = validate_config(cfg)
    if problems:
        for problem in problems:
            print("[ab] config error: " + problem, file=sys.stderr)
        print("[ab] set FORGE_AB_MODEL=/path/model.gguf (see module docstring)", file=sys.stderr)
        return 2

    try:
        report = run_ab(cfg)
    except ValueError as exc:
        print("[ab] config error: " + str(exc), file=sys.stderr)
        return 2
    return 0 if report.all_identical else 1


def test_ab_greedy_text_diff():
    """pytest entry: skipped in CI (no model), runnable with FORGE_AB_MODEL set."""
    cfg = config_from_env()
    problems = validate_config(cfg)
    if problems:
        if pytest is None:
            return
        pytest.skip("A/B model fixture unavailable: " + "; ".join(problems))
    report = run_ab(cfg)
    assert report.all_identical, report.summary


if __name__ == "__main__":
    sys.exit(main())
