#!/usr/bin/env python3
"""Generate FlashInfer external-oracle golden files for Forge attention backends.

For each (KV-dtype config, head_dim, GQA geometry) this writes attn_oracle_*.bin
containing:
    q            [nh, head_dim]            float32
    K/V cache    [kv_len, nkv, head_dim]   float32  (the DEQUANTIZED baseline)
    o_ref        [nh, head_dim]            float32  (FlashInfer FP16 single-decode)

The C++ test test_attention_oracle.cpp replays Forge's backends on the same
dequantized K/V (re-quantizing for the quantized backends) and asserts the
output matches o_ref within a precision-appropriate tolerance. FlashInfer is an
INDEPENDENT engine, so agreement cross-validates Forge's kernels.

FlashInfer only supports FP16 I/O, so the reference is FP16-precision. That is
the right yardstick for Forge's FP16 kernel (match ~1e-3), and the quantized
backends' deviation is then dominated by their own quantization error (covered
by the looser tolerance). Forge's FP32-materialize kernel is checked tightly
elsewhere (test_attention_backends.cpp, CPU FP32 reference); here it is a loose
sanity net against the FP16 oracle.

The K/V layout written here ([kv_len][nkv][head_dim] contiguous) is exactly the
per-block contiguous [nkv*head_dim] layout Forge's decode kernels expect, so the
golden inputs feed both engines identically.

IMPORTANT: FlashInfer's single_decode_with_kv_cache only supports head_dim in
{64, 128, 256}. On head_dim=96 it silently returns garbage (it pads/reads as if
the head were 128, so the packed K/V layout is misinterpreted). We therefore
validate EVERY generated o_ref against a plain NumPy FP32 attention result; when
FlashInfer disagrees by more than ORACLE_MAX_DIFF we fall back to PyTorch's FP16
scaled_dot_product_attention (also an independent engine) and re-validate. This
guarantees no bad golden file can ever be written again.

Usage:
    python3 tests/oracle/gen_oracle.py --out <dir> [--only <substr>]
"""

import argparse
import math
import os
import struct
import sys

import numpy as np
import torch
import flashinfer

MAGIC = 0x4F52434C  # 'ORCL'
VERSION = 1
# dtype name -> stable code (must match code_to_dt in test_attention_oracle.cpp)
DT = {"fp32": 0, "f16": 1, "q8_0": 2, "q4_0": 3, "q4_k": 4, "fp8_e4m3": 5}
# stable name code for deterministic seeds (no hash())
NAME_CODE = {"fp32": 0, "f16": 1, "q8_0": 2, "q4_0": 3, "q4_k": 4, "fp8_e4m3": 5}

# Mirror tests/test_attention_backends.cpp main() matrix.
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
HEAD_DIMS = [64, 96, 128]
GEOMS = [(2, 16), (16, 16), (4, 16)]  # (kv_heads, heads)
KV_LEN = 37
ORACLE_MAX_DIFF = 2e-2  # FP16 reference may differ from FP32 by ~1e-3; >2e-2 = broken engine


def make_configs():
    out = []
    for tk, tv in CONFIGS:
        for hd in HEAD_DIMS:
            for nkv, nh in GEOMS:
                out.append((tk, tv, hd, nkv, nh, KV_LEN))
    return out


def cpu_fp32_attention(q, k, v, nh, nkv, hd, sm):
    """Independent FP64-accumulated FP32 reference, mirroring the C++ test's math."""
    groups = nh // nkv
    out = np.zeros((nh, hd), dtype=np.float32)
    for h in range(nh):
        kvh = h // groups
        logits = (k[:, kvh, :].astype(np.float64) @ q[h].astype(np.float64)) * sm
        w = np.exp(logits - logits.max())
        w /= w.sum()
        out[h] = (w @ v[:, kvh, :].astype(np.float64)).astype(np.float32)
    return out


def torch_fp16_sdpa(q, k, v, nh, nkv, hd, kv_len, sm):
    """Fallback independent engine for head_dims FlashInfer cannot serve."""
    groups = nh // nkv
    qt = torch.tensor(q, device="cuda").half().view(nh, 1, hd)
    kt = torch.tensor(k, device="cuda").half().view(kv_len, nkv, hd).permute(1, 0, 2)
    vt = torch.tensor(v, device="cuda").half().view(kv_len, nkv, hd).permute(1, 0, 2)
    kt = kt.repeat_interleave(groups, 0)  # expand GQA -> MHA
    vt = vt.repeat_interleave(groups, 0)
    with torch.no_grad():
        o = torch.nn.functional.scaled_dot_product_attention(qt, kt, vt, is_causal=False, scale=sm)
    return o.view(nh, hd).float().cpu().numpy().astype("<f4")


def gen_one(out_dir, tk, tv, hd, nkv, nh, kv_len):
    seed = (
        (hd * 73856093)
        ^ (nkv * 19349663)
        ^ (nh * 83492791)
        ^ (kv_len * 2654435761)
        ^ (NAME_CODE[tk])
        ^ (NAME_CODE[tv] << 8)
    ) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((nh, hd)).astype(np.float32)
    k = rng.standard_normal((kv_len, nkv, hd)).astype(np.float32)
    v = rng.standard_normal((kv_len, nkv, hd)).astype(np.float32)
    sm = 1.0 / math.sqrt(hd)
    qt = torch.tensor(q, device="cuda").half()
    kt = torch.tensor(k, device="cuda").half()
    vt = torch.tensor(v, device="cuda").half()
    o = flashinfer.single_decode_with_kv_cache(qt, kt, vt, kv_layout="NHD", sm_scale=sm)
    o_ref = o.float().cpu().numpy().astype("<f4")

    # Validate against an independent CPU reference. FlashInfer 0.7.x silently
    # produces garbage for head_dim=96 (it pads the head to 128), so check and
    # fall back to PyTorch's FP16 SDPA -- still an independent engine.
    ref = cpu_fp32_attention(q, k, v, nh, nkv, hd, sm)
    diff = float(np.abs(o_ref - ref).max())
    if not np.isfinite(diff) or diff > ORACLE_MAX_DIFF:
        print(
            f"  [oracle] FlashInfer off by {diff:.3e} at hd={hd}; using torch FP16 SDPA instead",
            file=sys.stderr,
        )
        o_ref = torch_fp16_sdpa(q, k, v, nh, nkv, hd, kv_len, sm)
        diff = float(np.abs(o_ref - ref).max())
        if not np.isfinite(diff) or diff > ORACLE_MAX_DIFF:
            raise RuntimeError(
                f"both oracle engines disagree with FP32 reference by {diff:.3e} "
                f"for {tk}/{tv} hd={hd} nkv={nkv}"
            )
    name = f"attn_oracle_{tk}_{tv}_hd{hd}_kv{nkv}_h{nh}_s{kv_len}.bin"
    path = os.path.join(out_dir, name)
    with open(path, "wb") as f:
        f.write(struct.pack("<IIIIIIII", MAGIC, VERSION, DT[tk], DT[tv], hd, nkv, nh, kv_len))
        f.write(q.astype("<f4").tobytes())
        f.write(k.astype("<f4").tobytes())
        f.write(v.astype("<f4").tobytes())
        f.write(o_ref.tobytes())
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="./oracle")
    ap.add_argument(
        "--only", default=None, help="only generate files whose name contains this substring"
    )
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cfgs = make_configs()
    if args.only:
        cfgs = [c for c in cfgs if args.only in f"{c[0]}_{c[1]}_hd{c[2]}_kv{c[3]}_h{c[4]}_s{c[5]}"]
    if not cfgs:
        print("no configs matched --only filter", file=sys.stderr)
        return 1
    n = 0
    for c in cfgs:
        p = gen_one(args.out, *c)
        n += 1
        if n % 8 == 0 or n == len(cfgs):
            print(f"  wrote {n}/{len(cfgs)}: {os.path.basename(p)}")
    print(f"done: {n} oracle files in {args.out}")


if __name__ == "__main__":
    main()
