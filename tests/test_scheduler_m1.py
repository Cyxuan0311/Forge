"""WP1 phase 0/1 acceptance: RequestScheduler ↔ server wiring groundwork.

M1 does not touch forge-server yet (that is phase 2). What must hold here:

* a scheduler attached to a caller-owned InferenceContext reuses that exact
  context (no second engine / KV pool);
* one greedy request through the scheduler is token-for-token identical to
  ``Generator::generate()`` on the same model;
* concurrent requests do not cross-contaminate sampler state;
* abort / stop_token_ids / finish_reason behave like GenerationConfig;
* a shared prefix is reused under a concurrent batch (paged mode).

All tests are CPU-only and use the tiny .ninf fixture, so they are safe in PR
CI. See docs/optimization-roadmap_zh.md section 5 (WP1) for the design.
"""

import os

import numpy as np
import pytest

import forge

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "test_model_small.ninf")

# Matches tests/conftest.py's model_config so the tiny .ninf fixture loads.
MODEL_CONFIG = {
    "vocab_size": 100,
    "hidden_dim": 32,
    "intermediate_dim": 64,
    "num_layers": 1,
    "num_heads": 2,
    "num_kv_heads": 1,
    "head_dim": 16,
    "device": "cpu",
}

# Shorter than MIN_CACHE_PROMPT_LEN (16) so prefix caching cannot interfere
# with the numerical-parity assertions below.
PROMPT_A = [1, 2, 3, 4, 5, 6, 7, 8]
PROMPT_B = [20, 21, 22, 23, 24, 25, 26, 27]
N_TOKENS = 6


@pytest.fixture(scope="module")
def model():
    if not os.path.exists(FIXTURE):
        pytest.skip("fixture test_model_small.ninf not found")
    m = forge.Model()
    m.load(FIXTURE, arch_type="llama", **MODEL_CONFIG)
    return m


def _greedy():
    return forge.SamplerConfig(do_sample=False)


def _run(scheduler, max_steps=400):
    for _ in range(max_steps):
        if not scheduler.has_pending():
            break
        scheduler.step()
    return scheduler.get_finished()


def _solo(model, prompt, max_new_tokens=N_TOKENS, **submit_kwargs):
    sched = forge.RequestScheduler(model, block_size=4, max_num_seqs=1)
    sched.submit(
        prompt,
        max_new_tokens=max_new_tokens,
        eos_token_id=-1,
        sampler_config=_greedy(),
        **submit_kwargs,
    )
    finished = _run(sched)
    assert len(finished) == 1
    return finished[0]


def _generator_tokens(model, prompt, max_new_tokens=N_TOKENS):
    """Reference path: PyModel.generate() -> Generator::generate()."""
    result = model.generate(
        np.asarray(prompt, dtype=np.int32),
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        do_sample=False,
        seed=0,
        eos_token_id=-1,
        kv_cache_dtype="fp32",
        gpu_layers=0,
    )
    return list(result["token_ids"])


class TestInjectedContext:
    def test_external_context_is_reused_verbatim(self, model):
        ctx = model.create_context("fp32", 0)
        ctx.n_batch = 321

        sched = forge.RequestScheduler(model, ctx, 1)

        # n_batch is read from scheduler_.context().params(), so a match proves
        # the scheduler bound to the caller's context instead of making a new one.
        assert sched.n_batch == 321
        assert ctx.n_batch == 321, "scheduler must not mutate caller params"

        req = sched.submit(PROMPT_A, max_new_tokens=N_TOKENS, sampler_config=_greedy())
        finished = {r.request_id: r for r in _run(sched)}
        assert req in finished
        assert len(finished[req].output_tokens) == N_TOKENS

    def test_two_schedulers_can_share_one_context(self, model):
        ctx = model.create_context("fp32", 0)
        ctx.n_batch = 77
        first = forge.RequestScheduler(model, ctx, 1)
        second = forge.RequestScheduler(model, ctx, 1)
        assert first.n_batch == 77
        assert second.n_batch == 77


class TestSingleRequestParity:
    def test_matches_generator_token_for_token(self, model):
        reference = _generator_tokens(model, PROMPT_A)
        request = _solo(model, PROMPT_A)
        assert list(request.output_tokens) == reference
        assert request.finish_reason == "length"

    def test_matches_generator_on_a_second_prompt(self, model):
        reference = _generator_tokens(model, PROMPT_B)
        request = _solo(model, PROMPT_B)
        assert list(request.output_tokens) == reference


class TestPerRequestContract:
    def test_interleaved_two_sessions_no_crosstalk(self, model, monkeypatch):
        """Document use case 1: A/B interleaving must not leak sampler state.

        Continuous batching needs paged KV: contiguous storage has a single
        shared sequence slot, so two concurrent seq_ids would clobber each
        other's KV rows. This mirrors WP1's minimal-closure requirement.
        """
        monkeypatch.setenv("FORGE_KV_STORAGE_MODE", "paged")
        ref_a = list(_solo(model, PROMPT_A).output_tokens)
        ref_b = list(_solo(model, PROMPT_B).output_tokens)

        sched = forge.RequestScheduler(model, block_size=4, max_num_seqs=2)
        id_a = sched.submit(PROMPT_A, max_new_tokens=N_TOKENS, sampler_config=_greedy())
        id_b = sched.submit(PROMPT_B, max_new_tokens=N_TOKENS, sampler_config=_greedy())

        finished = {r.request_id: list(r.output_tokens) for r in _run(sched)}
        assert len(finished) == 2
        assert finished[id_a] == ref_a
        assert finished[id_b] == ref_b

    def test_abort_mid_decode_releases_kv(self, model):
        """Document use case 3: abort one request, the other still completes."""
        sched = forge.RequestScheduler(model, block_size=4, max_num_seqs=2)
        id_a = sched.submit(PROMPT_A, max_new_tokens=30, sampler_config=_greedy())
        id_b = sched.submit(PROMPT_B, max_new_tokens=N_TOKENS, sampler_config=_greedy())

        sched.step()  # prefill both
        sched.step()  # one decode token
        sched.abort(id_a)

        finished = {r.request_id: r for r in _run(sched)}
        assert finished[id_a].finish_reason == "aborted"
        assert finished[id_b].status == forge.RequestStatus.Finished
        assert len(finished[id_b].output_tokens) == N_TOKENS

    def test_stop_token_ids_and_finish_reason(self, model):
        baseline = list(_solo(model, PROMPT_A).output_tokens)
        assert len(baseline) >= 3
        stop_id = baseline[2]
        expected_len = baseline.index(stop_id) + 1

        request = _solo(model, PROMPT_A, stop_token_ids=[stop_id])
        assert request.finish_reason == "stop"
        assert len(request.output_tokens) == expected_len
        assert list(request.output_tokens)[-1] == stop_id

    def test_prefix_hit_under_concurrent_batch(self, model, monkeypatch):
        """Document use case 2: four shared-prefix requests reuse the radix cache."""
        monkeypatch.setenv("FORGE_KV_STORAGE_MODE", "paged")
        prompt = list(range(1, 33))  # 32 tokens = 2 complete pages

        sched = forge.RequestScheduler(model, block_size=4, max_num_seqs=4)
        # Prime the cache: registration happens when a request finishes.
        sched.submit(prompt, max_new_tokens=N_TOKENS, sampler_config=_greedy())
        _run(sched)

        ids = [
            sched.submit(prompt, max_new_tokens=N_TOKENS, sampler_config=_greedy())
            for _ in range(4)
        ]
        finished = {r.request_id: list(r.output_tokens) for r in _run(sched)}

        assert len(finished) == 4
        assert all(tokens == finished[ids[0]] for tokens in finished.values())
        assert sched.prefix_cache_hits >= 3
