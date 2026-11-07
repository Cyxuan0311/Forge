#!/usr/bin/env python3
r"""CUDA Graph gate A/B: default vs ``FORGE_NO_CAPTURE=1`` must be token-identical.

This is the M0/WP4 regression for the decode CUDA Graph path. Both arms run the
same greedy prompt with ``--cuda-graph``; only arm B additionally sets
``FORGE_NO_CAPTURE=1``, which builds the graph but never captures/replays it.
If the captured graph freezes a host-side value (RoPE position, KV write row,
kv_len) or a builder falls back to a closure, the two outputs diverge.

The comparison machinery (separate stdout/stderr, ANSI + statistics stripping,
alternating rounds, ``DIFF at token N``) lives in
``tests/test_ab_greedy_text_diff.py``.

Standalone
----------
::

    FORGE_AB_MODEL=/path/model.gguf \
        python tests/test_graph_gate_no_capture_bitwise.py --rounds 3

pytest
------
::

    FORGE_AB_MODEL=/path/model.gguf \
        pytest tests/test_graph_gate_no_capture_bitwise.py -v

Optional strictness:
``FORGE_AB_REQUIRE_CAPTURE=1`` additionally asserts that arm A really logged a
captured graph. It is off by default because not every model/architecture takes
the CUDA Graph path (e.g. builders that still contain closure nodes).

Exit code: 0 = identical, 1 = divergence / runtime error, 2 = bad config.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_ab_greedy_text_diff import (  # noqa: E402
    AbConfig,
    apply_cli_overrides,
    build_parser,
    config_from_env,
    run_ab,
    validate_config,
)

try:
    import pytest
except ImportError:  # standalone use does not require pytest
    pytest = None

GRAPH_ENV = {"FORGE_NO_CAPTURE": "1"}
GRAPH_ARGS = ["--cuda-graph"]


def graph_config(args=None) -> AbConfig:
    """Env-derived config plus the graph-gate specific env/flags for both arms."""
    cfg = config_from_env()
    if args is not None:
        cfg = apply_cli_overrides(cfg, args)
    # FORCE these so a stray FORGE_AB_ENV_B cannot silently disable the gate.
    cfg.env_b.update(GRAPH_ENV)
    cfg.extra_args = list(cfg.extra_args) + GRAPH_ARGS
    return cfg


def capture_notes(report) -> list:
    """Informational checks on the capture logs (not failures by default)."""
    notes = []
    arm_a = [row["A"] for row in report.rounds if row["A"]]
    arm_b = [row["B"] for row in report.rounds if row["B"]]
    if arm_a and not any(res.capture_seen for res in arm_a):
        notes.append(
            "NOTE: arm A logged no 'captured and instantiated graph'; this "
            "model/config may not take the CUDA Graph path"
        )
    if arm_b and any(res.capture_seen for res in arm_b):
        notes.append(
            "NOTE: arm B (FORGE_NO_CAPTURE=1) still logged a capture; check "
            "that the flag is still honoured"
        )
    return notes


def require_capture(report) -> Optional[str]:
    """Return an error message when FORGE_AB_REQUIRE_CAPTURE=1 is not satisfied."""
    if os.environ.get("FORGE_AB_REQUIRE_CAPTURE") != "1":
        return None
    if any(row["A"].capture_seen for row in report.rounds if row["A"]):
        return None
    return (
        "FORGE_AB_REQUIRE_CAPTURE=1 but arm A never logged a captured graph; "
        "the test did not exercise the CUDA Graph path"
    )


def run_graph_ab(args=None):
    """Return ``(report_or_None, config_problems)``."""
    cfg = graph_config(args)
    problems = validate_config(cfg)
    if problems:
        return None, problems
    return run_ab(cfg), []


def test_graph_gate_no_capture_bitwise():
    """pytest entry: skipped in CI (no model), runnable with FORGE_AB_MODEL set."""
    report, problems = run_graph_ab()
    if problems:
        if pytest is None:
            return
        pytest.skip("A/B model fixture unavailable: " + "; ".join(problems))

    notes = capture_notes(report)
    extra = "\n".join(notes)
    assert report.all_identical, "\n".join(filter(None, [report.summary, extra]))

    capture_error = require_capture(report)
    assert capture_error is None, "\n".join(filter(None, [capture_error, report.summary]))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    parser.description = "CUDA Graph gate A/B: default vs FORGE_NO_CAPTURE=1"
    args = parser.parse_args(argv)

    report, problems = run_graph_ab(args)
    if problems:
        for problem in problems:
            print("[graph-ab] config error: " + problem, file=sys.stderr)
        print(
            "[graph-ab] set FORGE_AB_MODEL=/path/model.gguf (see module docstring)",
            file=sys.stderr,
        )
        return 2

    for note in capture_notes(report):
        print("[graph-ab] " + note)

    capture_error = require_capture(report)
    if capture_error:
        print("[graph-ab] ERROR: " + capture_error, file=sys.stderr)
        return 1
    return 0 if report.all_identical else 1


if __name__ == "__main__":
    sys.exit(main())
