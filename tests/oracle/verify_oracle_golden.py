#!/usr/bin/env python3
"""Validate the versioned attention-oracle golden files.

This is the regression net for the failure documented in
docs/optimization-roadmap_zh.md section 9.8: FlashInfer 0.7.3 silently emits
garbage for head_dim=96, so 24 of the 72 golden files once held a corrupt
``o_ref``. The C++ oracle test SKIPs when no golden files are present and has no
independent way to tell a good reference from a bad one, so those bad goldens
would silently pass (or, worse, silently stop being exercised).

This script needs only NumPy -- no torch, no flashinfer, no CUDA, no Forge
build -- so it runs on every hosted PR runner. It recomputes an independent
CPU FP64-accumulated FP32 attention result for every golden and asserts the
stored ``o_ref`` agrees within the FP16 reference tolerance.

Usage:
    python3 tests/oracle/verify_oracle_golden.py [golden_dir]

Golden directory defaults to ``tests/oracle/golden`` next to this file; a
positional argument or ``FORGE_ORACLE_DIR`` overrides it. The GPU nightly
workflow points it at the copied ``build/oracle`` directory so the exact bytes
the C++ test consumes are checked too.

Exit code: 0 = all golden files valid, 1 = any failure (never silently skips).
"""

import math
import os
import struct
import sys

import numpy as np

MAGIC = 0x4F52434C  # 'ORCL'
VERSION = 1
# Same tolerance as gen_oracle.py's ORACLE_MAX_DIFF: an FP16 engine may differ
# from an FP32 reference by ~1e-3; anything beyond 2e-2 is a broken engine.
MAX_DIFF = 2e-2

# Mirror gen_oracle.py: 8 KV configs x 3 head_dims x 3 GQA geometries.
DT_NAMES = ("fp32", "f16", "q8_0", "q4_0")
CONFIGS = [
    ("fp32", "fp32"),
    ("f16", "f16"),
    ("q8_0", "q8_0"),
    ("q4_0", "q4_0"),
    ("q8_0", "f16"),
    ("f16", "q8_0"),
    ("q4_0", "f16"),
    ("f16", "q4_0"),
]
HEAD_DIMS = (64, 96, 128)
GEOMS = ((2, 16), (16, 16), (4, 16))  # (kv_heads, heads)
KV_LEN = 37


def expected_names():
    names = set()
    for tk, tv in CONFIGS:
        for hd in HEAD_DIMS:
            for nkv, nh in GEOMS:
                names.add(f"attn_oracle_{tk}_{tv}_hd{hd}_kv{nkv}_h{nh}_s{KV_LEN}.bin")
    return names


def cpu_fp32_attention(q, k, v, nh, nkv, hd, sm):
    """Independent FP64-accumulated FP32 reference (same math as gen_oracle.py)."""
    groups = nh // nkv
    if groups <= 0 or nh % nkv != 0:
        raise ValueError(f"invalid GQA geometry nh={nh} nkv={nkv}")
    out = np.zeros((nh, hd), dtype=np.float32)
    for h in range(nh):
        kvh = h // groups
        logits = (k[:, kvh, :].astype(np.float64) @ q[h].astype(np.float64)) * sm
        w = np.exp(logits - logits.max())
        w /= w.sum()
        out[h] = (w @ v[:, kvh, :].astype(np.float64)).astype(np.float32)
    return out


def check_file(path):
    """Return (ok, message). Never raises on bad data."""
    name = os.path.basename(path)
    raw = open(path, "rb").read()
    if len(raw) < 32:
        return False, f"{name}: too short ({len(raw)} bytes)"
    magic, ver, tk, tv, hd, nkv, nh, kvlen = struct.unpack_from("<8I", raw, 0)
    if magic != MAGIC:
        return False, f"{name}: bad magic 0x{magic:08X}"
    if ver != VERSION:
        return False, f"{name}: unsupported version {ver}"
    if tk >= len(DT_NAMES) or tv >= len(DT_NAMES):
        return False, f"{name}: bad dtype codes tk={tk} tv={tv}"
    if hd not in HEAD_DIMS or nkv <= 0 or nh <= 0 or kvlen <= 0 or nh % nkv != 0:
        return False, f"{name}: bad geometry hd={hd} nkv={nkv} nh={nh} kvlen={kvlen}"

    n_floats = nh * hd + 2 * (kvlen * nkv * hd) + nh * hd
    want = 32 + n_floats * 4
    if len(raw) != want:
        return False, f"{name}: size {len(raw)} != expected {want}"

    arr = np.frombuffer(raw, dtype="<f4", count=n_floats, offset=32)
    pos = 0

    def take(n):
        nonlocal pos
        a = arr[pos : pos + n]
        pos += n
        return a

    q = take(nh * hd).reshape(nh, hd)
    k = take(kvlen * nkv * hd).reshape(kvlen, nkv, hd)
    v = take(kvlen * nkv * hd).reshape(kvlen, nkv, hd)
    o_ref = take(nh * hd)
    if not (
        np.isfinite(q).all()
        and np.isfinite(k).all()
        and np.isfinite(v).all()
        and np.isfinite(o_ref).all()
    ):
        return False, f"{name}: NaN/Inf in q/k/v/o_ref"

    ref = cpu_fp32_attention(q, k, v, nh, nkv, hd, 1.0 / math.sqrt(hd))
    diff = float(np.abs(ref.ravel() - o_ref).max())
    if not np.isfinite(diff) or diff > MAX_DIFF:
        return False, (
            f"{name}: o_ref disagrees with CPU FP32 reference by {diff:.3e} (tol {MAX_DIFF:.1e})"
        )
    return True, diff


def main(argv):
    here = os.path.dirname(os.path.abspath(__file__))
    default = os.path.join(here, "golden")
    d = argv[1] if len(argv) > 1 else os.environ.get("FORGE_ORACLE_DIR", default)
    if not os.path.isdir(d):
        print(f"FAIL golden directory not found: {d}", file=sys.stderr)
        return 1
    print(f"=== forge attention-oracle golden validation: {d} ===")

    files = sorted(f for f in os.listdir(d) if f.startswith("attn_oracle_") and f.endswith(".bin"))
    if not files:
        print(
            f"FAIL no attn_oracle_*.bin files in {d} -- the C++ oracle test "
            f"would SKIP and regressions would go unnoticed",
            file=sys.stderr,
        )
        return 1

    missing = expected_names() - set(files)
    extra = set(files) - expected_names()
    if missing:
        print(
            f"FAIL missing {len(missing)} expected golden file(s): "
            f"{', '.join(sorted(missing)[:5])} ...",
            file=sys.stderr,
        )
        return 1
    if extra:
        print(f"NOTE {len(extra)} extra golden file(s) present: {', '.join(sorted(extra)[:5])}")

    worst = 0.0
    bad = []
    for f in files:
        ok, msg = check_file(os.path.join(d, f))
        if ok:
            worst = max(worst, msg)
        else:
            bad.append(msg)
    print(
        f"checked {len(files)} golden files; max |o_ref - CPU FP32 ref| = "
        f"{worst:.3e} (tol {MAX_DIFF:.1e})"
    )
    if bad:
        for m in bad:
            print("FAIL " + m, file=sys.stderr)
        print(
            f"\n{len(bad)} bad golden file(s) -- regenerate with "
            f"tests/oracle/gen_oracle.py (see roadmap section 9.8)",
            file=sys.stderr,
        )
        return 1
    print(
        f"OK   all {len(files)} golden files valid "
        f"({len(CONFIGS)} KV configs x {len(HEAD_DIMS)} head_dims x "
        f"{len(GEOMS)} GQA geometries)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
