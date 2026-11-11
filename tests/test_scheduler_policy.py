"""WP1 scheduling policy acceptance: LPM ordering + single-step prefill budget.

Both features are OPT-IN (``FORGE_SCHED_LPM`` / ``FORGE_SCHED_PREFILL_BUDGET``
env vars, or the per-instance ``lpm_enabled`` / ``prefill_step_budget``
properties). Default OFF preserves the historical FIFO / unlimited-prefill
behaviour byte-for-byte -- that is what every pre-existing scheduler test
(in particular test_chunked_prefill.py's exact chunk/step counts) relies on.

CPU-only, uses the tiny .ninf fixture (same pattern as test_scheduler_m1.py).
"""
import os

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

# >= MIN_CACHE_PROMPT_LEN (16) and a whole number of KV pages (8 or 16), so a
# finished seed request really registers a page-aligned radix node.
PROMPT_LEN = 32
BUDGET = 8


def _prompt(base, n=PROMPT_LEN):
    return [(base + i) % 100 for i in range(n)]


def _greedy():
    return forge.SamplerConfig(do_sample=False)


@pytest.fixture(scope="module")
def model():
    if not os.path.exists(FIXTURE):
        pytest.skip("fixture test_model_small.ninf not found")
    m = forge.Model()
    m.load(FIXTURE, arch_type="llama", **MODEL_CONFIG)
    return m


def _scheduler(monkeypatch, model, max_num_seqs=2):
    # The legacy constructor reads FORGE_KV_STORAGE_MODE before it creates the
    # engine; LPM needs the paged radix tree. monkeypatch restores env at test
    # teardown so this module cannot leak paged mode into other test modules.
    monkeypatch.setenv("FORGE_KV_STORAGE_MODE", "paged")
    monkeypatch.delenv("FORGE_SCHED_LPM", raising=False)
    monkeypatch.delenv("FORGE_SCHED_PREFILL_BUDGET", raising=False)
    return forge.RequestScheduler(model, block_size=4, max_num_seqs=max_num_seqs)


def _submit(sched, prompt, n=1):
    return sched.submit(prompt, max_new_tokens=n, eos_token_id=-1,
                        sampler_config=_greedy())


def _run(sched, max_steps=800):
    for _ in range(max_steps):
        if not sched.has_pending():
            break
        sched.step()
    return sched.get_finished()


def test_policy_defaults_off(model, monkeypatch):
    """Both knobs must be OFF unless explicitly requested."""
    s = _scheduler(monkeypatch, model)
    assert s.lpm_enabled is False
    assert s.prefill_step_budget == 0


def test_default_off_keeps_single_chunk(model, monkeypatch):
    """Default behaviour is unchanged: a short prompt is one prefill chunk."""
    s = _scheduler(monkeypatch, model, max_num_seqs=1)
    _submit(s, _prompt(10))
    _run(s)
    assert s.prefill_chunks_issued == 1


def test_env_seeds_the_policy(model, monkeypatch):
    """env vars are the process-wide opt-in (CLI/instance setters override)."""
    monkeypatch.setenv("FORGE_KV_STORAGE_MODE", "paged")
    monkeypatch.setenv("FORGE_SCHED_LPM", "1")
    monkeypatch.setenv("FORGE_SCHED_PREFILL_BUDGET", "24")
    s = forge.RequestScheduler(model, block_size=4, max_num_seqs=2)
    assert s.lpm_enabled is True
    assert s.prefill_step_budget == 24


def _first_scheduled(model, monkeypatch, lpm):
    """Return (picked_rid, unrelated_rid, shared_rid) for one admission step."""
    s = _scheduler(monkeypatch, model, max_num_seqs=1)
    prefix = _prompt(10)

    # Seed the radix tree: a completed, non-cached request registers its whole
    # prompt (finish_request_paged). B.2's single tree is what makes this prefix
    # visible to later scheduling decisions.
    _submit(s, prefix)
    _run(s)
    s.get_finished()

    # FIFO would pick `unrelated` (submitted first); LPM should pick `shared`.
    rid_unrelated = _submit(s, _prompt(60))
    rid_shared = _submit(s, prefix)
    s.lpm_enabled = lpm
    s.step()

    states = {r.request_id: r.status for r in s.get_all_requests()}
    picked = [rid for rid in (rid_unrelated, rid_shared)
              if states.get(rid) != forge.RequestStatus.Waiting]
    assert len(picked) == 1, "max_num_seqs=1 must admit exactly one request"
    return picked[0], rid_unrelated, rid_shared


def test_lpm_prefers_cached_prefix(model, monkeypatch):
    """LPM reorders waiting requests; the default stays FIFO."""
    fifo, rid_unrelated, _ = _first_scheduled(model, monkeypatch, False)
    assert fifo == rid_unrelated, "default scheduling must remain FIFO"

    chosen, _, rid_shared = _first_scheduled(model, monkeypatch, True)
    assert chosen == rid_shared, "LPM must prefer the request with a cached prefix"


def test_prefill_step_budget_caps_one_step(model, monkeypatch):
    """A step's TOTAL prefill tokens are capped, decoding is not throttled."""
    baseline = _scheduler(monkeypatch, model, max_num_seqs=2)
    _submit(baseline, _prompt(10))
    _submit(baseline, _prompt(40))
    baseline.step()
    uncapped = baseline.last_step_prefill_tokens
    assert uncapped >= 2 * PROMPT_LEN, "baseline must forward both prompts in one step"

    capped = _scheduler(monkeypatch, model, max_num_seqs=2)
    capped.prefill_step_budget = BUDGET
    _submit(capped, _prompt(10))
    _submit(capped, _prompt(40))
    capped.step()
    # Soft cap: each prefilling request still advances >= 1 token, so the
    # absolute bound is budget + number of prefilling requests.
    assert capped.last_step_prefill_tokens <= BUDGET + 2
    assert capped.last_step_prefill_tokens < uncapped


def test_budget_does_not_starve(model, monkeypatch):
    """A tiny budget must still let every request finish."""
    s = _scheduler(monkeypatch, model, max_num_seqs=2)
    s.prefill_step_budget = 4
    a = _submit(s, _prompt(10), n=2)
    b = _submit(s, _prompt(40), n=2)
    finished = _run(s)
    ids = {r.request_id for r in finished}
    assert a in ids and b in ids, "no request may starve under the budget"
    assert all(r.num_generated >= 1 for r in finished), "decode must keep progressing"
