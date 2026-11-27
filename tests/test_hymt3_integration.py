"""Tests for Tencent Hy-MT3-1.8B (hunyuan-dense) support.

Hy-MT3 reuses the existing ``hunyuan-dense`` registration (first added for
Hy-MT2-7B): a plain GQA decoder with SiLU-gated FFN, tied embeddings, and
per-head Q/K RMSNorm applied AFTER RoPE. Unlike Hy-MT2 its GGUF declares
``tokenizer.ggml.pre = "hunyuan-dense"`` (llama.cpp's DEEPSEEK3/HUNYUAN_DENSE
regex family), which Forge routes to the same rule set as spark2_5.

These tests require the real GGUF checkpoints (~1.3 GB / 1.8 GB). Set
FORGE_HYMT3_PATH / FORGE_HYMT3_Q8_PATH to point at them; they are skipped when
the files are absent (e.g. CI).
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

HYMT3_PATH = os.environ.get(
    "FORGE_HYMT3_PATH",
    "/mnt/g/AI/Hy-MT3-1.8B-Q4_K_M/Hy-MT3-1.8B-Q4_K_M.gguf",
)
HYMT3_Q8_PATH = os.environ.get(
    "FORGE_HYMT3_Q8_PATH",
    "/mnt/g/AI/Hy-MT3-1.8B-Q4_K_M/Hy-MT3-1.8B-Q8_0.gguf",
)

CUDA_AVAILABLE = False
try:
    cuda_rt = ctypes.CDLL("libcudart.so")
    device_count = ctypes.c_int(0)
    if cuda_rt.cudaGetDeviceCount(ctypes.byref(device_count)) == 0 and device_count.value > 0:
        CUDA_AVAILABLE = True
except Exception:
    pass

skip_no_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA device not available")


def hymt3_available():
    return os.path.exists(HYMT3_PATH)


# Pinned against the released checkpoint (greedy, --temp 0).
PROMPT = "The capital of France is"
PROMPT_IDS = [628, 6801, 279, 9391, 316]
GREEDY_IDS = [13847, 13, 286, 628, 6801, 279, 252, 4052]


def greedy_ids(model, prompt_ids, n_steps, gpu_layers):
    ctx = model.create_context(kv_cache_dtype="fp32", gpu_layers=gpu_layers)
    ctx.reset_kv()
    logits = ctx.forward(np.array(prompt_ids, dtype=np.int32), start_pos=0)
    out = []
    pos = len(prompt_ids)
    for _ in range(n_steps):
        nxt = int(np.argmax(logits[-1]))
        out.append(nxt)
        logits = ctx.forward(np.array([nxt], dtype=np.int32), start_pos=pos)
        pos += 1
    return out


@pytest.mark.skipif(not hymt3_available(), reason="Hy-MT3 GGUF not found")
class TestHymt3Tokenizer:
    @pytest.fixture(autouse=True)
    def setup_tokenizer(self):
        self.tok = forge.Tokenizer()
        self.tok.load_from_gguf(HYMT3_PATH)

    def test_is_loaded(self):
        assert self.tok.is_loaded

    def test_vocab_and_specials(self):
        assert self.tok.vocab_size == 120818
        assert self.tok.bos_token_id == 120000   # <｜hy_begin▁of▁sentence｜>
        assert self.tok.eos_token_id == 120020
        assert self.tok.pad_token_id == 120002

    def test_encode_decode_roundtrip(self):
        text = "Translate: 今天天气很好，我们一起去公园散步吧。"
        ids = self.tok.encode(text, False, False, False, False)
        assert self.tok.decode(ids, False, False) == text

    def test_special_tokens_parsed(self):
        text = "<｜hy_begin▁of▁sentence｜><｜hy_User｜>Hello<｜hy_Assistant｜>"
        ids = self.tok.encode(text, False, False, False, True)
        assert ids == [120000, 120006, 16883, 120007]
        assert self.tok.decode(ids, False, False) == text

    def test_prompt_ids(self):
        assert self.tok.encode(PROMPT, False, False, False, False) == PROMPT_IDS


@pytest.mark.skipif(not hymt3_available(), reason="Hy-MT3 GGUF not found")
class TestHymt3Loading:
    def test_load_gguf_model(self):
        model = forge.Model()
        model.load_auto(HYMT3_PATH, device="cpu")
        cfg = model.config
        assert cfg.vocab_size == 120818
        assert cfg.hidden_dim == 2048
        assert cfg.intermediate_dim == 6144
        assert cfg.num_layers == 32
        assert cfg.num_heads == 16
        assert cfg.num_kv_heads == 4
        assert cfg.head_dim == 128
        assert cfg.tie_embeddings is True
        assert cfg.use_qk_norm is True
        assert cfg.qk_norm_after_rope is True   # Hunyuan: QK-norm AFTER RoPE
        assert cfg.use_neox_rope is False
        assert abs(cfg.rope_theta - 11158840.0) < 1.0
        assert cfg.arch_type == "hunyuan-dense"

    def test_single_token_forward(self):
        model = forge.Model()
        model.load_auto(HYMT3_PATH, device="cpu")
        ctx = model.create_context(kv_cache_dtype="fp32", gpu_layers=0)
        ctx.reset_kv()
        logits = ctx.forward(np.array([120000], dtype=np.int32), start_pos=0)
        assert logits.shape[1] == 120818
        assert np.isfinite(logits).all()

    def test_greedy_deterministic(self):
        model = forge.Model()
        model.load_auto(HYMT3_PATH, device="cpu")
        assert greedy_ids(model, PROMPT_IDS, 8, 0) == GREEDY_IDS
        assert greedy_ids(model, PROMPT_IDS, 8, 0) == GREEDY_IDS

    @skip_no_cuda
    def test_cpu_cuda_greedy_parity(self):
        cpu_model = forge.Model()
        cpu_model.load_auto(HYMT3_PATH, device="cpu")
        cpu_out = greedy_ids(cpu_model, PROMPT_IDS, 8, 0)

        gpu_model = forge.Model()
        gpu_model.load_auto(HYMT3_PATH, device="cuda")
        gpu_out = greedy_ids(gpu_model, PROMPT_IDS, 8, 99)
        assert cpu_out == gpu_out == GREEDY_IDS


@pytest.mark.skipif(
    not CUDA_AVAILABLE or not os.path.exists(HYMT3_Q8_PATH),
    reason="Hy-MT3 Q8_0 GGUF or CUDA not available",
)
def test_q8_cpu_cuda_parity():
    cpu_model = forge.Model()
    cpu_model.load_auto(HYMT3_Q8_PATH, device="cpu")
    cpu_out = greedy_ids(cpu_model, PROMPT_IDS, 8, 0)

    gpu_model = forge.Model()
    gpu_model.load_auto(HYMT3_Q8_PATH, device="cuda")
    gpu_out = greedy_ids(gpu_model, PROMPT_IDS, 8, 99)
    assert cpu_out == gpu_out == GREEDY_IDS
