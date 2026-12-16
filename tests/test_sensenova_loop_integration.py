"""SenseNova-Loop-9B integration: stateful mHC/GDN loop engine + graph builder.

The engine now drives its layer loop through TransformerEngine::forward_layers
so the whole-layer graph builder (sensenova_loop) is reachable. Under mixed
CPU/GPU offload graph decode is gated off (graph_requires_full_offload), so
--cuda-graph must not change the generated tokens.

Requires the real 5.5 GB GGUF; skipped when absent.
"""

import ctypes
import os
import sys

import numpy as np
import pytest

build_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "build")
if os.path.exists(build_dir):
    sys.path.insert(0, build_dir)

import forge

MODEL_PATH = os.environ.get(
    "FORGE_SENSENOVA_PATH",
    "/mnt/g/AI/SenseNova-Loop-9B/SenseNova-Loop-9B-Q4_K_M.gguf",
)

CUDA_AVAILABLE = False
try:
    cuda_rt = ctypes.CDLL("libcudart.so")
    count = ctypes.c_int(0)
    if cuda_rt.cudaGetDeviceCount(ctypes.byref(count)) == 0 and count.value > 0:
        CUDA_AVAILABLE = True
except Exception:
    pass

skip_no_model = pytest.mark.skipif(
    not os.path.exists(MODEL_PATH), reason="SenseNova GGUF not found"
)
skip_no_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA not available")

PROMPT = "The capital of France is"


def greedy(model, gpu_layers, n_steps):
    tok = forge.Tokenizer()
    tok.load_from_gguf(MODEL_PATH)
    ids = tok.encode(PROMPT, False, False, False, False)
    ctx = model.create_context(kv_cache_dtype="fp32", gpu_layers=gpu_layers)
    ctx.reset_kv()
    logits = ctx.forward(np.array(ids, dtype=np.int32), start_pos=0)
    out = []
    pos = len(ids)
    for _ in range(n_steps):
        nxt = int(np.argmax(logits[-1]))
        out.append(nxt)
        logits = ctx.forward(np.array([nxt], dtype=np.int32), start_pos=pos)
        pos += 1
    return out


@skip_no_model
def test_config_and_tokenizer():
    tok = forge.Tokenizer()
    tok.load_from_gguf(MODEL_PATH)
    assert tok.is_loaded
    assert tok.vocab_size == 248320
    assert tok.eos_token_id == 248046

    model = forge.Model()
    model.load_auto(MODEL_PATH, device="cpu")
    cfg = model.config
    assert cfg.arch_type == "sensenova_loop"
    assert cfg.num_layers == 56
    assert cfg.hidden_dim == 4096
    assert cfg.num_heads == 16
    assert cfg.num_kv_heads == 4


@skip_no_model
def test_greedy_deterministic_cpu():
    model = forge.Model()
    model.load_auto(MODEL_PATH, device="cpu")
    a = greedy(model, 0, 8)
    b = greedy(model, 0, 8)
    assert a == b
    assert len(a) == 8


@skip_no_model
@skip_no_cuda
def test_cpu_cuda_greedy_parity_partial_offload():
    cpu = forge.Model()
    cpu.load_auto(MODEL_PATH, device="cpu")
    cpu_out = greedy(cpu, 0, 8)

    gpu = forge.Model()
    gpu.load_auto(MODEL_PATH, device="cuda")
    gpu_out = greedy(gpu, 32, 8)
    assert cpu_out == gpu_out
