"""Tests for the Tencent Hy-MT2-7B (HunYuanDenseV1) support.

Architecture "hunyuan-dense": plain GQA decoder (SiLU-gated FFN, RMSNorm,
tied embeddings) with per-head Q/K RMSNorm applied AFTER RoPE — the reverse
of the Qwen3 order. The GGUF stores Q/K in the HF rotate-half layout, so no
load-time weight permute is applied.

These tests require the real GGUF checkpoint (3.5 GB). Set FORGE_HYMT2_PATH
to point at it; the test is skipped when the file is absent (e.g. CI).
"""

import os
import sys

import numpy as np
import pytest

build_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "build")
if os.path.exists(build_dir):
    sys.path.insert(0, build_dir)

import forge

HYMT2_PATH = os.environ.get("FORGE_HYMT2_PATH", "/mnt/g/AI/Hy-MT2-7B-GGUF/Hy-MT2-7B-Q3_K_M.gguf")


def hymt2_available():
    return os.path.exists(HYMT2_PATH)


# Pinned token ids, verified against the reference HuggingFace tokenizer
# (tencent/Hy-MT2-7B tokenizer.json). Treat these as properties of the
# released checkpoint, not of any parser implementation.
TRANSLATE_PROMPT = "Translate the following text into English: 今天天气很好，我们一起去公园散步吧。"
TRANSLATE_IDS = [
    28573,
    279,
    2768,
    1495,
    1139,
    6498,
    25,
    220,
    104944,
    105242,
    102722,
    3922,
    98739,
    113784,
    104111,
    113800,
    101940,
    1811,
]
DIGITS_IDS = [9906, 11, 1917, 0, 220, 16, 17, 18, 19, 20, 1296]  # "Hello, world! 12345 test"


@pytest.mark.skipif(not hymt2_available(), reason="Hy-MT2-7B GGUF not found")
class TestHymt2Tokenizer:
    @pytest.fixture(autouse=True)
    def setup_tokenizer(self):
        self.tok = forge.Tokenizer()
        self.tok.load_from_gguf(HYMT2_PATH)

    def test_is_loaded(self):
        assert self.tok.is_loaded

    def test_vocab_size(self):
        assert self.tok.vocab_size == 128167

    def test_special_token_ids(self):
        assert self.tok.bos_token_id == 127958  # <|startoftext|>
        assert self.tok.eos_token_id == 127960  # <|eos|>
        assert self.tok.pad_token_id == 127961  # <|pad|>

    def test_pre_tokenize_matches_reference(self):
        # The whole point of the "hunyuan" pre-tokenizer: digit runs are split
        # into single digits (not {1,3} groups), and multi-space runs follow
        # the llama.cpp LLAMA_VOCAB_PRE_TYPE_HUNYUAN rule set.
        assert self.tok.encode(TRANSLATE_PROMPT, False, False, False, False) == TRANSLATE_IDS
        assert self.tok.encode("Hello, world! 12345 test", False, False, False, False) == DIGITS_IDS

    def test_mixed_script_roundtrip(self):
        text = "多语言混合：日本語のテキストと 中文 mixed with English words and 123.45 number"
        ids = self.tok.encode(text, False, False, False, False)
        assert self.tok.decode(ids, False, False) == text


@pytest.mark.skipif(not hymt2_available(), reason="Hy-MT2-7B GGUF not found")
class TestHymt2Loading:
    def test_load_gguf_model(self):
        model = forge.Model()
        model.load_auto(HYMT2_PATH, device="cpu")
        cfg = model.config
        assert cfg.vocab_size == 128167
        assert cfg.hidden_dim == 4096
        assert cfg.intermediate_dim == 14336
        assert cfg.num_layers == 32
        assert cfg.num_heads == 32
        assert cfg.num_kv_heads == 8
        assert cfg.head_dim == 128
        assert cfg.tie_embeddings is True
        assert cfg.use_qk_norm is True
        # Tencent HunYuanDenseV1 applies QK-norm AFTER RoPE; Qwen3 does it before.
        assert cfg.qk_norm_after_rope is True
        assert cfg.use_neox_rope is False
        assert abs(cfg.rope_theta - 11158840.0) < 1.0
        assert cfg.arch_type == "hunyuan-dense"

    def test_single_token_forward(self):
        model = forge.Model()
        model.load_auto(HYMT2_PATH, device="cpu")
        ctx = model.create_context(kv_cache_dtype="fp32", gpu_layers=0)
        ctx.reset_kv()
        ids = np.array([1], dtype=np.int32)
        logits = ctx.forward(ids, start_pos=0)
        assert logits.shape[1] == 128167
        assert np.isfinite(logits).all()

    def test_greedy_generation_deterministic(self):
        model = forge.Model()
        model.load_auto(HYMT2_PATH, device="cpu")
        ctx = model.create_context(kv_cache_dtype="fp32", gpu_layers=0)

        def greedy(n_steps):
            ctx.reset_kv()
            prompt_ids = np.array([TRANSLATE_IDS[0]], dtype=np.int32)
            logits = ctx.forward(prompt_ids, start_pos=0)
            out = []
            pos = 1
            for _ in range(n_steps):
                nxt = int(np.argmax(logits[-1 if logits.ndim > 1 else 0]))
                out.append(nxt)
                logits = ctx.forward(np.array([nxt], dtype=np.int32), start_pos=pos)
                pos += 1
            return out

        a = greedy(4)
        b = greedy(4)
        assert a == b
