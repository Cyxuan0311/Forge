#!/usr/bin/env python3
"""Convert the SNAC 24 kHz decoder (hubertsiuzdak/snac_24khz) to Forge's
flat tensor blob.

Orpheus TTS ships only the Llama backbone as GGUF; the neural vocoder that turns
its 7-token-per-frame SNAC codes into audio lives in a separate PyTorch
checkpoint. Forge needs the decoder weights in a dependency-free layout, so we
write:

    magic  "FORGSNAC"   (8 bytes)
    u32    version = 1
    u32    n_tensors
    per tensor:
        u16  name_len, name bytes
        u32  ndim, u32 dims[ndim]
        f32  data (row-major)

Convolutions are normalised to [out_channels, in_channels, kernel] regardless of
whether PyTorch stores them as Conv1d or ConvTranspose1d (the latter is
transposed here), so the C++ side has one reader for all of them. weight_norm is
folded into plain weights (accessing `module.weight` recomputes it).

Usage:
    python tools/convert_snac.py <snac_dir> <out.forge> [--ref-codes N OUT.wav]

<snac_dir> holds config.json + pytorch_model.bin. With --ref-codes the script
also decodes a deterministic random code sequence through the PyTorch model and
writes a reference wav plus a codes .txt (for the C++ decoder's parity check).
"""

import argparse
import os
import struct
import sys

import numpy as np
import torch


def load_model(snac_dir):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from snac import SNAC  # noqa: E402  (imported lazily: optional dependency)

    cfg_path = os.path.join(snac_dir, "config.json")
    model = SNAC.from_config(cfg_path)
    state = torch.load(
        os.path.join(snac_dir, "pytorch_model.bin"), map_location="cpu", weights_only=False
    )
    model.load_state_dict(state)
    model.eval()
    # weight_norm here is a parametrization: reading `module.weight` recomputes
    # g * v / ||v||, so no explicit removal is needed.
    return model


def collect_tensors(model):
    """Flatten the decoder + quantizer modules into (name, ndarray) pairs."""
    out = []

    def conv_weight(mod):
        w = mod.weight.detach().float().numpy()
        if isinstance(mod, torch.nn.ConvTranspose1d):
            # (IC, OC, K) -> (OC, IC, K)
            w = np.transpose(w, (1, 0, 2))
        return np.ascontiguousarray(w)

    def add_conv(prefix, mod):
        if mod is None:
            return
        out.append((prefix + ".w", conv_weight(mod)))
        if mod.bias is not None:
            out.append((prefix + ".b", mod.bias.detach().float().numpy().copy()))
        else:
            out.append((prefix + ".b", np.zeros(mod.out_channels, dtype=np.float32)))

    def add_snake(prefix, mod):
        out.append((prefix + ".alpha", mod.alpha.detach().float().numpy().reshape(-1).copy()))

    # --- quantizer: only the decode path (codebook + out_proj) ---
    for i, q in enumerate(model.quantizer.quantizers):
        cb = q.codebook.weight if isinstance(q.codebook, torch.nn.Module) else q.codebook
        cb = cb.detach().float().numpy()
        out.append((f"vq{i}.codebook", np.ascontiguousarray(cb.reshape(-1, cb.shape[-1]))))
        add_conv(f"vq{i}.out_proj", q.out_proj)

    # --- decoder ---
    dec = model.decoder.model
    add_conv("dec0", dec[0])
    add_conv("dec1", dec[1])
    for bi in range(2, 6):  # DecoderBlock x4 (its inner stack lives in .block)
        block = dec[bi].block
        add_snake(f"dec{bi}.snake", block[0])
        add_conv(f"dec{bi}.upsample", block[1])  # ConvTranspose1d, kernel 2*stride
        if block[2].__class__.__name__ == "NoiseBlock":
            add_conv(f"dec{bi}.noise", block[2].linear)
            res_start = 3
        else:
            res_start = 2
        for ri in range(3):  # ResidualUnit(dilation 1, 3, 9)
            unit = block[res_start + ri].block
            add_snake(f"dec{bi}.res{ri}.snake0", unit[0])
            add_conv(f"dec{bi}.res{ri}.conv0", unit[1])
            add_snake(f"dec{bi}.res{ri}.snake1", unit[2])
            add_conv(f"dec{bi}.res{ri}.conv1", unit[3])
    add_snake("dec6.snake", dec[6])
    add_conv("dec7", dec[7])
    return out


def write_blob(path, tensors):
    with open(path, "wb") as f:
        f.write(b"FORGSNAC")
        f.write(struct.pack("<II", 1, len(tensors)))
        for name, arr in tensors:
            arr = np.asarray(arr, dtype=np.float32)
            nb = name.encode()
            f.write(struct.pack("<H", len(nb)))
            f.write(nb)
            f.write(struct.pack("<I", arr.ndim))
            for d in arr.shape:
                f.write(struct.pack("<I", d))
            f.write(arr.tobytes(order="C"))


def reference_decode(model, out_dir, n_frames):
    """Deterministic codes -> PyTorch audio, written as wav + codes txt."""
    rng = np.random.default_rng(1234)
    # level0: n_frames, level1: 2*n_frames, level2: 4*n_frames (per-frame lanes
    # 0 / 1,4 / 2,3,5,6 of the Orpheus token stream).
    codes0 = rng.integers(0, 4096, n_frames, dtype=np.int32)
    codes1 = rng.integers(0, 4096, 2 * n_frames, dtype=np.int32)
    codes2 = rng.integers(0, 4096, 4 * n_frames, dtype=np.int32)
    codes = [torch.from_numpy(c).unsqueeze(0).long() for c in (codes0, codes1, codes2)]
    with torch.no_grad():
        audio = model.decode(codes).reshape(-1).numpy()
    audio = np.clip(audio, -1.0, 1.0)
    pcm = (audio * 32767.0).astype(np.int16)

    txt = os.path.join(out_dir, "snac_ref_codes.txt")
    with open(txt, "w") as f:
        f.write(f"{n_frames}\n")
        for c in (codes0, codes1, codes2):
            f.write(" ".join(str(int(v)) for v in c) + "\n")
    wav = os.path.join(out_dir, "snac_ref.wav")
    with wave_open(wav) as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(pcm.tobytes())
    print(f"reference: {len(pcm)} samples ({len(pcm) / 24000.0:.3f}s) -> {wav}, codes -> {txt}")
    return codes


def wave_open(path):
    import wave

    return wave.open(path, "wb")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("snac_dir")
    ap.add_argument("out")
    ap.add_argument(
        "--ref-codes",
        type=int,
        default=0,
        help="also emit a reference wav for N frames of random codes",
    )
    args = ap.parse_args()

    model = load_model(args.snac_dir)
    tensors = collect_tensors(model)
    total = sum(int(np.prod(a.shape)) for _, a in tensors)
    write_blob(args.out, tensors)
    print(
        f"wrote {len(tensors)} tensors, {total} floats "
        f"({total * 4 / (1 << 20):.1f} MiB) -> {args.out}"
    )
    if args.ref_codes:
        reference_decode(model, os.path.dirname(os.path.abspath(args.out)), args.ref_codes)


if __name__ == "__main__":
    main()
