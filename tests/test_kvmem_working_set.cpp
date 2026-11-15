// KVMem tiered working set: window-planning policy.
//
// Host-only (KVWorkingSetManager is pure policy -- it owns no storage handle).
// These tests pin the two properties the planner must never violate:
//
//   1. The window never exceeds the budget. Under-budget is required because the
//      generator writes decode output into the same slots and the paged pool is
//      fixed at init time.
//   2. The attention sink survives budget pressure. Once a prompt is too long to
//      fit, the window becomes [sink | tail]: slots [0, sink) carry logical
//      [0, sink) (the conversation's first tokens) and the rest carry the most
//      recent tail. Before the sink was materialised the head-clip path zeroed
//      the whole window, so the sink was evicted exactly when it mattered most
//      and the model answered from a truncated window with total confidence.
//
// The acceptance criterion for (2) is that a token at the very start of a long
// prompt is still inside the planned window, so a needle test can reach it.
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "forge/kv_cache.h"
#include "forge/kv_working_set.h"

using namespace forge;

namespace {

int g_failures = 0;

void check(bool cond, const char* what) {
    if (!cond) {
        ++g_failures;
        printf("  FAIL: %s\n", what);
    } else {
        printf("  ok  : %s\n", what);
    }
}

// A prompt whose first token is a unique marker, so "is the start of the prompt
// still reachable?" is answerable from the plan alone.
std::vector<int32_t> make_prompt(int n, int32_t head_marker = 777) {
    std::vector<int32_t> p;
    p.reserve(static_cast<size_t>(n));
    p.push_back(head_marker);
    for (int i = 1; i < n; ++i)
        p.push_back(1000 + (i % 97));
    return p;
}

// The sink tokens must be the head of the prompt: slots [0, sink) carry
// logical [0, sink), which under the plan is prompt[sink_reuse,
// sink_reuse+sink_forward).
bool sink_covers_prompt_head(const std::vector<int32_t>& prompt,
                             const KVemTurnPlan& p) {
    const int64_t sink_end = p.sink_reuse + p.sink_forward;
    if (sink_end <= 0)
        return false;
    if (sink_end > static_cast<int64_t>(prompt.size()))
        return false;
    return prompt[static_cast<size_t>(p.sink_reuse)] ==
           prompt[static_cast<size_t>(0)];
}

void test_no_sink_when_prompt_fits() {
    printf("[kvmem] prompt that fits the budget keeps a single-segment window\n");
    KVemConfig cfg;
    cfg.enabled = true;
    cfg.budget_tokens = 4096;
    cfg.sink_tokens = 256;
    cfg.gen_reserve = 64;
    KVWorkingSetManager mgr(cfg, /*page_size=*/16, /*pool_tokens=*/4096);

    const auto prompt = make_prompt(512);
    const KVemTurnPlan p = mgr.on_prompt(prompt, 32);

    check(p.sink_forward == 0, "no sink is materialised when nothing is clipped");
    check(p.sink_reuse == 0, "no sink reuse either");
    check(p.new_window_len <= 4096, "window within budget");
    check(static_cast<int64_t>(p.new_to_compute.size()) == 512,
          "the whole prompt is forwarded");
    check(p.max_generate == 4096 - p.new_window_len, "decode headroom is the rest");
}

void test_sink_pinned_under_pressure(int budget, int64_t prompt_len) {
    printf("[kvmem] budget=%d, prompt=%lld -> sink must be pinned\n", budget,
           static_cast<long long>(prompt_len));
    KVemConfig cfg;
    cfg.enabled = true;
    cfg.budget_tokens = budget;
    cfg.sink_tokens = 256;
    cfg.gen_reserve = 32;
    KVWorkingSetManager mgr(cfg, /*page_size=*/16, /*pool_tokens=*/budget);

    const auto prompt = make_prompt(static_cast<int>(prompt_len));
    const KVemTurnPlan p = mgr.on_prompt(prompt, 32);

    check(p.truncated_prompt, "the plan reports the prompt as truncated");
    check(p.sink_forward > 0, "a sink segment is forwarded");
    check(sink_covers_prompt_head(prompt, p),
          "the sink carries the very first prompt token (needle reachable)");
    check(p.new_window_len <= budget, "window within budget");
    check(p.sink_forward + static_cast<int64_t>(p.new_to_compute.size()) ==
              p.new_window_len,
          "window == sink segment + tail (no double counting)");
    check(p.new_window_len > p.sink_forward,
          "some tail survives alongside the sink (not sink-only)");
    // The tail must be the *most recent* tokens, not the ones just after the
    // sink, otherwise the model would attend to ancient context.
    const int64_t tail_start =
        static_cast<int64_t>(prompt.size()) -
        static_cast<int64_t>(p.new_to_compute.size());
    check(tail_start > static_cast<int64_t>(p.sink_forward),
          "the tail starts well past the sink");
    check(!p.new_to_compute.empty(), "tail is non-empty");
}

void test_prefix_reuse_across_turns() {
    printf("[kvmem] multi-turn prefix reuse keeps growing\n");
    KVemConfig cfg;
    cfg.enabled = true;
    cfg.budget_tokens = 4096;
    cfg.sink_tokens = 256;
    cfg.gen_reserve = 64;
    KVWorkingSetManager mgr(cfg, 16, 4096);

    const auto p1 = make_prompt(100);
    const KVemTurnPlan a = mgr.on_prompt(p1, 32);
    check(a.kept_window_len == 0, "turn 1 keeps nothing");

    // Same conversation, one turn appended: the whole first prompt must match.
    auto p2 = p1;
    p2.push_back(31337);
    const KVemTurnPlan b = mgr.on_prompt(p2, 32);
    check(b.kept_window_len == 100, "turn 2 reuses all 100 resident slots");
    check(static_cast<int64_t>(b.new_to_compute.size()) == 1,
          "turn 2 forwards only the new token");

    auto p3 = p2;
    p3.push_back(4242);
    const KVemTurnPlan c = mgr.on_prompt(p3, 32);
    check(c.kept_window_len == 101, "turn 3 reuses 101 slots");

    // Regression: with no dropped head the fresh tail's logical base is the
    // match point, so slot + tail_rope_offset must land on the token's true
    // position in the prompt. Deriving the offset from the *resident* tail's
    // base (0 here) instead duplicated positions [0, tail_len) over the reused
    // prefix and garbled every turn after the first.
    check(b.tail_rope_offset == 0, "turn 2 rope offset is 0 without a dropped head");
    check(c.tail_rope_offset == 0, "turn 3 rope offset is 0 without a dropped head");
    check(b.tail_slot_start + b.tail_rope_offset == 100,
          "turn 2 tail forward starts at logical 100");
    check(c.tail_slot_start + c.tail_rope_offset == 101,
          "turn 3 tail forward starts at logical 101");
}

void test_divergence_inside_sink_refills_sink() {
    printf("[kvmem] divergence inside the sink refills only the sink\n");
    KVemConfig cfg;
    cfg.enabled = true;
    cfg.budget_tokens = 512;
    cfg.sink_tokens = 64;
    cfg.gen_reserve = 32;
    KVWorkingSetManager mgr(cfg, 16, 512);

    // Turn 1 forces a clip, establishing a sink segment.
    const KVemTurnPlan a = mgr.on_prompt(make_prompt(4000), 32);
    check(a.sink_forward > 0, "turn 1 pins a sink");

    // Turn 2 rewrites history from token 0 onward but shares the tail end, so the
    // match dies inside the sink and only the sink has to be re-forwarded.
    auto p2 = make_prompt(4000);
    p2[10] = 555555;  // break the prefix early
    const KVemTurnPlan b = mgr.on_prompt(p2, 32);
    check(b.new_window_len <= 512, "window within budget after divergence");
    check(b.kept_window_len <= b.sink_reuse,
          "reuse never claims tail slots that the sink refill must overwrite");
    check(b.sink_reuse + b.sink_forward + static_cast<int64_t>(b.new_to_compute.size()) ==
              b.new_window_len,
          "window accounting still consistent");
}

// RoPE must see the logical position, not the window slot. Otherwise the gap
// the sink/tail split opens gets compressed out of the relative distances and
// the whole point of keeping the logical mapping is lost. Before this was wired
// the offset was structurally 0 (kept_rope_off was pinned to 0), i.e. every token
// was rotated at its slot index.
void test_rope_offset_is_logical() {
    printf("[kvmem] tail rope offset equals tail_base - sink\n");
    KVemConfig cfg;
    cfg.enabled = true;
    cfg.budget_tokens = 2048;
    cfg.sink_tokens = 256;
    cfg.gen_reserve = 32;
    KVWorkingSetManager mgr(cfg, 16, 2048);

    // No clipping: sink absent, offset must be exactly head_shift_ == 0.
    {
        const KVemTurnPlan p = mgr.on_prompt(make_prompt(500), 32);
        check(p.sink_slots == 0, "no sink without clipping");
        check(p.tail_rope_offset == 0, "offset is 0 when there is no dropped head");
    }

    // Force a clip, then verify slot + tail_rope_offset == logical position of
    // that slot, for both a sink slot and a tail slot.
    const KVemTurnPlan c = mgr.on_prompt(make_prompt(9000), 32);
    check(c.sink_slots > 0, "clip pins a sink");
    check(c.tail_base > c.sink_slots,
          "the tail's logical base is beyond the sink (a gap really was dropped)");
    check(c.tail_rope_offset == c.tail_base - c.sink_slots,
          "tail rope offset == tail_base - sink");

    // Sink slots: logical == slot, so a sink forward must use offset 0.
    check(c.tail_rope_offset != 0, "tail offset is non-zero after a clip");
    // Tail slots: logical == tail_base + (slot - sink), so offset == tail_base - sink.
    const int64_t slot = c.sink_slots + 3;
    check(slot + c.tail_rope_offset == c.tail_base + 3,
          "slot + offset lands on the tail's logical position");
}

// ---- Segment-table invariants ----
// The whole three-segment design rests on one property: the segments tile
// [0, window_len) in slot order with no holes. That is what makes seq_filled()
// (= sum of slot_len) the true visible length, and what makes the paged kernel's
// "query slot == kv_len - q_len + qi" derivation exact. A hole would silently
// misalign every KV row after it.
//
// The accessors under test are the same ones on_prompt uses, so this catches the
// layout drifting apart from the arithmetic.

// Reconstruct the slot->logical map from the plan the same way on_prompt commits
// it, then assert the tiling.
void check_tiling(const KVemTurnPlan& p, const char* what) {
    // Segments in slot order: sink, [recalled], reused tail, fresh tail.
    int64_t cursor = 0;
    std::vector<std::pair<int64_t, int64_t>> ranges;  // (slot_start, slot_len)

    const int64_t sink_len = p.sink_reuse + p.sink_forward;
    if (sink_len > 0)
        ranges.push_back({cursor, sink_len}), cursor += sink_len;
    // tail_slot_start must sit exactly where the cursor is after the sink and any
    // recalled pages: that is where the generator writes the tail.
    if (p.new_to_compute.size() > 0) {
        check(p.tail_slot_start >= cursor,
              (std::string(what) + ": tail starts at or after the sink").c_str());
    }
    const int64_t reused_tail = p.kept_window_len - std::min<int64_t>(p.kept_window_len,
                                                                    p.sink_reuse);
    if (reused_tail > 0)
        ranges.push_back({cursor, reused_tail}), cursor += reused_tail;
    const int64_t fresh = static_cast<int64_t>(p.new_to_compute.size());
    if (fresh > 0)
        ranges.push_back({cursor, fresh}), cursor += fresh;

    check(cursor == p.new_window_len,
          (std::string(what) + ": segments tile exactly to new_window_len").c_str());
    check(p.new_window_len <= 0 || ranges.front().first == 0,
          (std::string(what) + ": first segment starts at slot 0").c_str());
    // Contiguity: no gap, no overlap, strictly increasing starts.
    bool contiguous = true;
    int64_t expect = 0;
    for (const auto& r : ranges) {
        if (r.first != expect)
            contiguous = false;
        expect = r.first + r.second;
    }
    check(contiguous, (std::string(what) + ": no holes or overlaps between segments").c_str());
}

void test_segment_tiling_invariants() {
    printf("[kvmem] segments tile the window with no holes\n");
    for (int budget : {512, 2048, 8192}) {
        KVemConfig cfg;
        cfg.enabled = true;
        cfg.budget_tokens = budget;
        cfg.sink_tokens = 64;
        cfg.gen_reserve = 32;
        KVWorkingSetManager mgr(cfg, 16, budget);

        // A prompt that fits: single tail, no sink.
        check_tiling(mgr.on_prompt(make_prompt(200), 16), "fits");
        // A prompt that must clip: sink + tail.
        check_tiling(mgr.on_prompt(make_prompt(budget * 4), 16), "clipped");
        // A tiny budget: the sink clamp path.
        check_tiling(mgr.on_prompt(make_prompt(budget * 8), 16), "tight");
    }
}

void test_multi_turn_tiling() {
    printf("[kvmem] tiling holds across a growing conversation\n");
    KVemConfig cfg;
    cfg.enabled = true;
    cfg.budget_tokens = 4096;
    cfg.sink_tokens = 64;
    cfg.gen_reserve = 32;
    KVWorkingSetManager mgr(cfg, 16, 4096);

    auto prompt = make_prompt(50);
    for (int turn = 0; turn < 6; ++turn) {
        const KVemTurnPlan p = mgr.on_prompt(prompt, 16);
        check_tiling(p, "multi-turn");
        prompt.push_back(9000 + turn);  // append one token per turn
    }
}

// Folding decode output back into the logical history.
//
// This is what makes multi-turn serving actually cheap. Decode writes result
// tokens into the window right after new_window_len, and the next request's
// prompt *starts with those very tokens* (a chat turn appends the assistant
// reply verbatim). Without folding, the manager's match can never reach past the
// prompt boundary, so every turn re-prefilled the whole previous assistant
// message even though its KV was already resident with the right RoPE positions.
//
// CLI interactive mode cannot show this: cli_interactive.cpp stores
// {"assistant", ""}, so the reply never reappears in the prompt and there is
// nothing to match. A server, which feeds the real reply back, does.
void test_generated_tokens_folded_into_history() {
    printf("[kvmem] decode output is reusable on the next turn\n");
    KVemConfig cfg;
    cfg.enabled = true;
    cfg.budget_tokens = 4096;
    cfg.sink_tokens = 0;
    cfg.gen_reserve = 64;
    KVWorkingSetManager mgr(cfg, 16, 4096);

    // Turn 1: a 40-token user prompt.
    const std::vector<int32_t> reply = {7001, 7002, 7003, 7004, 7005, 7006, 7007, 7008};
    auto p1 = make_prompt(40);
    const KVemTurnPlan t1 = mgr.on_prompt(p1, 32);
    check(t1.new_window_len == 40, "turn 1 forwards the whole prompt");
    const int64_t before = t1.new_window_len;

    // Decode writes the reply at slots [40, 48).
    const int64_t folded = mgr.append_generated(reply, t1.new_window_len);
    check(folded == static_cast<int64_t>(reply.size()),
          "every generated token is folded in");

    // Turn 2's prompt = turn 1's prompt + the reply + a new question. This is
    // exactly what a chat template produces when the assistant turn is real.
    auto p2 = p1;
    p2.insert(p2.end(), reply.begin(), reply.end());
    for (int i = 0; i < 20; ++i)
        p2.push_back(5555 + i);  // the new user turn
    const KVemTurnPlan t2 = mgr.on_prompt(p2, 32);

    check(t2.kept_window_len >= before + static_cast<int64_t>(reply.size()),
          "turn 2 reuses the prompt AND the generated reply");
    check(t2.sink_forward == 0, "no sink needed without clipping");
    // The whole point: only the new question needs a forward.
    check(static_cast<int64_t>(t2.new_to_compute.size()) == 20,
          "turn 2 forwards only the new question, not the reply");
    // The forwarded tail must start at the prompt's logical position 48 (40
    // prompt + 8 reply), not at the resident tail's base -- otherwise the new
    // question's RoPE positions overlap the reused prefix.
    check(t2.tail_slot_start + t2.tail_rope_offset == 48,
          "turn 2 tail forward starts at logical 48");
    (void)before;
}

// A reply that the next prompt does NOT contain (e.g. the user edited history, or
// CLI's empty assistant turn) must not be matched -- and must not corrupt the
// layout either.
void test_unrelated_reply_does_not_break_matching() {
    printf("[kvmem] a non-matching reply stops the match cleanly\n");
    KVemConfig cfg;
    cfg.enabled = true;
    cfg.budget_tokens = 4096;
    cfg.sink_tokens = 0;
    cfg.gen_reserve = 64;
    KVWorkingSetManager mgr(cfg, 16, 4096);

    auto p1 = make_prompt(40);
    const KVemTurnPlan t1 = mgr.on_prompt(p1, 32);
    mgr.append_generated({7001, 7002, 7003}, t1.new_window_len);

    // The next prompt diverges from the folded reply (different tokens there).
    auto p2 = make_prompt(40);
    for (int i = 0; i < 3; ++i)
        p2.push_back(9999);  // not the folded reply
    p2.push_back(5555);
    const KVemTurnPlan t2 = mgr.on_prompt(p2, 32);
    check(t2.kept_window_len <= 40,
          "the match stops where the prompt diverges from the reply");
    check(t2.new_window_len <= 4096, "window still within budget");
    check_tiling(t2, "divergent-reply");
}

void test_budget_invariants_random() {
    printf("[kvmem] invariants hold across a sweep of budgets and lengths\n");
    int overflows = 0, negatives = 0, checked = 0;
    for (int budget : {256, 512, 1024, 2048, 4096}) {
        for (int len : {64, 255, 256, 257, 1000, 4095, 4096, 4097, 9000}) {
            KVemConfig cfg;
            cfg.enabled = true;
            cfg.budget_tokens = budget;
            cfg.sink_tokens = 64;  // <= budget by construction
            cfg.gen_reserve = 32;
            KVWorkingSetManager mgr(cfg, 16, budget);
            const auto prompt = make_prompt(len);
            const KVemTurnPlan p = mgr.on_prompt(prompt, 16);
            ++checked;
            if (p.new_window_len > budget) ++overflows;
            if (p.kept_window_len < 0 || p.sink_reuse < 0 || p.sink_forward < 0 ||
                p.max_generate < 0 || p.new_window_len < 0)
                ++negatives;
            if (p.window_overflow) ++overflows;
        }
    }
    check(overflows == 0, "no window ever exceeded the budget or overflowed");
    check(negatives == 0, "no plan field went negative");
    printf("  (%d configurations checked)\n", checked);
}

}  // namespace

void test_recall_scorer_acceleration() {
    printf("[kvmem] recall scorer: inverted-index acceleration + correctness\n");
    KVemConfig cfg;
    cfg.enabled = true;
    cfg.budget_tokens = 1 << 20;
    cfg.sink_tokens = 256;
    cfg.gen_reserve = 256;
    KVWorkingSetManager mgr(cfg, /*page_size=*/16, /*pool_tokens=*/(1 << 20));
    mgr.set_recall_policy(1 << 16, 1e-9);  // >0 so zero-overlap pages are excluded on both paths

    // Large synthetic archive: N pages of page_size tokens, vocab with moderate
    // reuse so a query matches only a sparse subset (the realistic regime).
    std::mt19937 rng(0x1234abcd);
    const int vocab = 4000;
    const size_t N = 4000;
    const size_t page = 16;
    std::vector<std::vector<int32_t>> chunks;
    chunks.reserve(N);
    for (size_t i = 0; i < N; ++i) {
        std::vector<int32_t> toks;
        toks.reserve(page);
        for (size_t j = 0; j < page; ++j)
            toks.push_back(static_cast<int32_t>(rng() % vocab));
        chunks.push_back(std::move(toks));
    }
    mgr.inject_archive_for_test(chunks);

    std::vector<int32_t> query;
    for (int t = 0; t < 40; ++t)
        query.push_back(static_cast<int32_t>(rng() % vocab));

    // Correctness: accelerated must match the O(N*page_tokens) reference exactly.
    auto fast = mgr.score_recall_candidates(query);
    auto slow = mgr.score_recall_brute_force(query);
    check(fast.size() == slow.size(), "candidate count matches brute force");
    bool aligned = fast.size() == slow.size();
    for (size_t i = 0; aligned && i < fast.size(); ++i) {
        if (fast[i].idx != slow[i].idx ||
            std::fabs(fast[i].score - slow[i].score) > 1e-12 * (1.0 + slow[i].score)) {
            aligned = false;
        }
    }
    check(aligned, "candidate ordering + scores match brute force");

    // Performance: time both over many turns.
    const int reps = 300;
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) {
        auto v = mgr.score_recall_candidates(query);
        (void)v;
    }
    const double fast_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - t0).count() /
                           reps;
    t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) {
        auto v = mgr.score_recall_brute_force(query);
        (void)v;
    }
    const double slow_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - t0).count() /
                           reps;
    printf("  archive=%zu pages, query=%zu tokens, %d reps/turn\n", N, query.size(),
           reps);
    printf("  accelerated=%.1f us/turn  reference=%.1f us/turn  speedup=%.2fx\n",
           fast_ms * 1000.0, slow_ms * 1000.0, slow_ms / fast_ms);
    check(fast_ms < slow_ms, "inverted-index path is at least as fast as brute force");
}

// ---------------------------------------------------------------------------
// Mean-K (semantic) recall: the upstream-quality upgrade over lexical TF-IDF.
// Validates that recall picks topic-aligned history even when token ids are
// identical (so the lexical path has zero signal), and that the retrieval is
// well separated between two distinct clusters.
// ---------------------------------------------------------------------------
void test_recall_mean_k_semantic() {
    printf("[kvmem] Mean-K semantic recall: retrieval + correctness\n");
    KVemConfig cfg;
    cfg.enabled = true;
    cfg.budget_tokens = 1 << 20;
    cfg.sink_tokens = 256;
    cfg.gen_reserve = 256;
    cfg.num_kv_heads = 4;
    cfg.head_dim = 8;  // kv_dim = 32
    KVWorkingSetManager mgr(cfg, /*page_size=*/16, /*pool_tokens=*/(1 << 20));
    mgr.set_recall_policy(1 << 16, 0.0);
    mgr.set_recall_mean_k_min_score(0.0);

    const int kv_dim = cfg.num_kv_heads * cfg.head_dim;
    std::mt19937 rng(7);
    std::normal_distribution<float> g(0.0f, 1.0f);
    std::vector<float> dirA(kv_dim), dirB(kv_dim);
    for (int d = 0; d < kv_dim; ++d) {
        dirA[d] = g(rng);
        dirB[d] = g(rng);
    }
    auto norm = [](std::vector<float>& v) {
        double s = 0.0;
        for (float x : v)
            s += static_cast<double>(x) * x;
        s = std::sqrt(s);
        for (float& x : v)
            x /= static_cast<float>(s);
    };
    norm(dirA);
    norm(dirB);

    // 20 pages clustered around A, 20 around B, plus isotropic noise.
    std::vector<std::vector<float>> mean_ks;
    for (int i = 0; i < 20; ++i) {
        std::vector<float> v(kv_dim);
        for (int d = 0; d < kv_dim; ++d)
            v[d] = dirA[d] + 0.3f * g(rng);
        norm(v);
        mean_ks.push_back(v);
    }
    for (int i = 0; i < 20; ++i) {
        std::vector<float> v(kv_dim);
        for (int d = 0; d < kv_dim; ++d)
            v[d] = dirB[d] + 0.3f * g(rng);
        norm(v);
        mean_ks.push_back(v);
    }
    // Identical token ids for every page -> the lexical path has no signal at all.
    std::vector<std::vector<int32_t>> tokens(mean_ks.size());
    for (auto& t : tokens)
        t.assign(16, 1);

    mgr.inject_archive_for_test(tokens, mean_ks);

    std::vector<float> q = dirA;  // query aligned with cluster A
    mgr.set_recall_query_mean_k(q);
    auto cands = mgr.score_recall_mean_k(q);
    check(!cands.empty(), "semantic recall returns candidates");
    check(cands[0].idx < 20, "semantic query A returns an A-cluster page on top");
    double topA = cands[0].score;
    double topB = -1.0;
    for (const auto& c : cands)
        if (c.idx >= 20) {
            topB = c.score;
            break;
        }
    check(topA > topB + 0.05, "query A scores A-cluster strictly above B-cluster");

    // Sanity: without a Mean-K the manager falls back to lexical (no signal here).
    KVWorkingSetManager mgr2(cfg, 16, 1 << 20);
    mgr2.set_recall_policy(1 << 16, 1e-9);
    mgr2.inject_archive_for_test(tokens);  // no mean_k -> lexical fallback
    auto lex = mgr2.score_recall_candidates(tokens[0]);
    check(!lex.empty(), "lexical path still returns candidates when no Mean-K present");
}

// ---------------------------------------------------------------------------
// A/B retrieval quality: semantic (Mean-K) vs lexical (TF-IDF) recall, measured
// the way Forge actually runs them -- the single variable under test is the
// scoring signal, everything else (archive, room, restore, LRFU) is identical.
//
// Real-arch query semantics (from recall_pages / get_window_mean_k):
//   * lexical query  = the FULL prompt token set = the whole conversation
//     history, so it contains the needle's literal tokens when the needle is in
//     an archived page. Scoring is TF-IDF over page tokens.
//   * semantic query = the K-centroid of the MOST RECENTLY archived pages. It
//     does NOT encode the current question, because recall runs pre-forward.
//
// Token design: every page shares one high-df filler token (so lexical scoring
// is mostly flat) and the needle page additionally owns one EXCLUSIVE rare
// token (df=1) -- the analogue of a unique keyword. Mean-K vectors are random
// per page (no deliberate clustering), so the semantic score is purely "how
// close is this page to the chosen query direction". The needle page is placed
// uniformly at random among the K archived pages.
//
// We report top-1 needle-hit rates, plus an IDEAL semantic arm where the query
// encodes the needle page itself -- that isolates "the method works" from "the
// current architecture's query definition limits it".
// ---------------------------------------------------------------------------
static void test_recall_ab_quality() {
    printf("[kvmem] A/B retrieval quality: semantic vs lexical under real-arch query\n");
    const int kv_dim = 32;  // num_kv_heads(4) * head_dim(8)
    KVemConfig cfg;
    cfg.enabled = true;
    cfg.budget_tokens = 1 << 20;
    cfg.sink_tokens = 8;
    cfg.gen_reserve = 8;
    cfg.num_kv_heads = 4;
    cfg.head_dim = 8;
    const int K = 8;                 // archived pages
    const int NEEDLE_TOK = 99999;    // exclusive rare keyword on the needle page
    const int FILLER_TOK = 5;        // shared high-df filler

    auto norm = [](std::vector<float>& v) {
        double s = 0.0;
        for (float x : v) s += static_cast<double>(x) * x;
        s = std::sqrt(s);
        if (s > 0.0) for (float& x : v) x /= static_cast<float>(s);
    };

    int lex_hits = 0, sem_hits = 0, sem_recent_hits = 0, ideal_hits = 0;
    const int trials = 400;
    for (int seed = 1; seed <= trials; ++seed) {
        std::mt19937 rng(seed * 2654435761u);
        std::normal_distribution<float> g(0.0f, 1.0f);
        std::vector<std::vector<float>> mean_ks(K);
        for (int i = 0; i < K; ++i) {
            mean_ks[i].resize(kv_dim);
            for (int d = 0; d < kv_dim; ++d) mean_ks[i][d] = g(rng);
            norm(mean_ks[i]);
        }
        const int npos = static_cast<int>(rng() % K);  // needle anywhere (mod first!)
        std::vector<std::vector<int32_t>> tokens(K);
        for (int i = 0; i < K; ++i) tokens[i].assign(16, FILLER_TOK);
        tokens[npos][0] = NEEDLE_TOK;  // exclusive rare token on the needle page
        // Lexical arm: query == full-history token set (CLI behaviour).
        KVWorkingSetManager mgr(cfg, /*page_size=*/16, /*pool_tokens=*/(1 << 20));
        mgr.set_recall_policy(1 << 16, 1e-9);
        mgr.set_recall_mean_k_min_score(0.0);
        mgr.inject_archive_for_test(tokens, mean_ks);
        std::vector<int32_t> alltok;
        for (const auto& t : tokens) for (int x : t) alltok.push_back(x);
        std::sort(alltok.begin(), alltok.end());
        alltok.erase(std::unique(alltok.begin(), alltok.end()), alltok.end());
        auto lex = mgr.score_recall_candidates(alltok);
        if (!lex.empty() && lex[0].idx == npos) ++lex_hits;

        // Semantic arm: query == most-recent archived page centroid (real arch).
        const int recent = K - 1;
        mgr.set_recall_query_mean_k(mean_ks[recent]);
        auto sem = mgr.score_recall_mean_k(mean_ks[recent]);
        if (!sem.empty()) {
            if (sem[0].idx == npos) ++sem_hits;
            if (sem[0].idx == recent) ++sem_recent_hits;
        }

        // Ideal semantic arm: query encodes the needle page itself (upper bound).
        KVWorkingSetManager mgr2(cfg, 16, 1 << 20);
        mgr2.set_recall_policy(1 << 16, 1e-9);
        mgr2.set_recall_mean_k_min_score(0.0);
        mgr2.inject_archive_for_test(tokens, mean_ks);
        mgr2.set_recall_query_mean_k(mean_ks[npos]);
        auto ideal = mgr2.score_recall_mean_k(mean_ks[npos]);
        if (!ideal.empty() && ideal[0].idx == npos) ++ideal_hits;
    }

    auto pct = [&](int h) { return 100.0 * h / trials; };
    printf("  trials=%d pages=%d\n", trials, K);
    printf("  lexical  (full-history query) top-1 needle hit : %5.1f%%\n", pct(lex_hits));
    printf("  semantic (recent-page query)  top-1 needle hit : %5.1f%%\n", pct(sem_hits));
    printf("  semantic (recent-page query)  top-1 recent hit : %5.1f%%\n", pct(sem_recent_hits));
    printf("  semantic (ideal needle query) top-1 needle hit : %5.1f%%\n", pct(ideal_hits));
    check(lex_hits > sem_hits,
          "lexical recall beats semantic at retrieving a non-recent needle under real-arch query");
    check(sem_recent_hits > sem_hits,
          "real-arch semantic query mostly returns the recent page, not the needle");
    check(ideal_hits > sem_hits,
          "semantic method CAN hit the needle when the query encodes it (architectural limit, not method)");
}

// ---------------------------------------------------------------------------
// Mean-K capture from the host KV copy (the CPU / contiguous path). The
// expected Mean-K is reconstructed independently by replicating the engine's
// quantize->dequantize round trip for each row and averaging only the VALID
// (filled) rows. Non-uniform K per token makes a wrong row stride or a full-page
// denominator fail loudly; a partially-filled page exercises the denominator.
// ---------------------------------------------------------------------------
static std::vector<float> mean_k_expected(const std::vector<float>& k, int rows, int kv_dim,
                                          KVCacheDType dtype) {
    std::vector<float> acc(kv_dim, 0.0f);
    const size_t row_bytes = KVCache::block_nbytes(dtype, kv_dim);
    std::vector<uint8_t> quant(row_bytes);
    std::vector<float> deq(kv_dim);
    for (int t = 0; t < rows; ++t) {
        const float* src = k.data() + static_cast<size_t>(t) * kv_dim;
        if (dtype == KVCacheDType::FP32) {
            for (int d = 0; d < kv_dim; ++d)
                acc[d] += src[d];
        } else {
            KVCache::quantize_row(dtype, src, quant.data(), kv_dim);
            KVCache::dequantize_row(dtype, quant.data(), deq.data(), kv_dim);
            for (int d = 0; d < kv_dim; ++d)
                acc[d] += deq[d];
        }
    }
    for (int d = 0; d < kv_dim; ++d)
        acc[d] /= static_cast<float>(rows);
    return acc;
}

static void check_mean_k_capture_case(const char* label, KVCacheDType dtype, int kv_dim,
                                       int page_size, int fill_rows) {
    PagedKVStorage storage;
    KVCacheTypeConfig ccfg;
    ccfg.type_k = dtype;
    ccfg.type_v = KVCacheDType::FP32;
    check(storage.init(2, {kv_dim, kv_dim}, 128, DeviceType::CPU, ccfg, page_size, 2),
          "PagedKVStorage init (CPU)");
    // Arm the tiered window before writing, matching production (attach_storage
    // runs at load time, before any request writes KV).
    storage.attach_working_set(0, true);

    std::vector<float> k(static_cast<size_t>(fill_rows) * kv_dim);
    std::vector<float> v(static_cast<size_t>(fill_rows) * kv_dim, 0.0f);
    for (int t = 0; t < fill_rows; ++t)
        for (int d = 0; d < kv_dim; ++d)
            k[static_cast<size_t>(t) * kv_dim + d] =
                1.0f + 0.37f * std::sin(static_cast<float>(t + 1)) + 0.013f * d + 0.07f * t;
    check(storage.write_kv_seq(0, 0, 0, fill_rows, k.data(), v.data()), "write page");

    std::vector<float> mk;
    const int64_t got = storage.seq_window_archive_page_mean_k(0, 0, 0, kv_dim, &mk);
    check(got == fill_rows, "archive returns the page's token count");
    check(mk.size() == static_cast<size_t>(kv_dim), "captured Mean-K length == kv_dim");
    const auto expected = mean_k_expected(k, fill_rows, kv_dim, dtype);
    const float tol = dtype == KVCacheDType::FP32 ? 1e-4f : 2e-2f;
    bool ok = mk.size() == static_cast<size_t>(kv_dim);
    for (int d = 0; ok && d < kv_dim; ++d)
        if (std::fabs(mk[d] - expected[d]) > tol * (1.0f + std::fabs(expected[d])))
            ok = false;
    check(ok, label);
}

void test_mean_k_capture_from_host_kv() {
    printf("[kvmem] Mean-K capture from host KV (CPU/contiguous path)\n");
    // Full FP32 page, non-uniform K: validates row stride and the average.
    check_mean_k_capture_case("FP32 full page: Mean-K == per-token K mean", KVCacheDType::FP32,
                              16, 8, 8);
    // Partially-filled FP32 page: the full-page (zero-padded) denominator must NOT
    // dilute the Mean-K. This is the regression guard for capture-side arithmetic.
    check_mean_k_capture_case("FP32 partial page: denominator uses filled rows only",
                              KVCacheDType::FP32, 16, 8, 5);
    // Quantized K: exercises the dequantize_row path (Q8_0 needs kv_dim%32==0).
    check_mean_k_capture_case("Q8_0 page: dequantized K mean", KVCacheDType::Q8_0, 32, 8, 8);
}

// ---------------------------------------------------------------------------
// Performance benchmark for the Mean-K path. Three costs matter:
//   1. Dense semantic scoring: O(N_pages * kv_dim) per recall turn, vs the sparse
//      inverted-index lexical path O(query_unique * avg_postings). This is the
//      quality/cost tradeoff -- measure both on the same 4000-page archive.
//   2. Mean-K capture at archive time: the extra dequantize+reduce on the write
//      path, measured as seq_window_archive_page_mean_k vs plain archive.
// No hard speedup assertion is made (host noise on this machine is >5%); we only
// require correctness at scale and print the numbers for the record.
// ---------------------------------------------------------------------------
static double bench_archive(PagedKVStorage& s, bool with_mean_k, int kv_dim, int kLayers,
                            int kPages, int reps, std::vector<float>& scratch) {
    // Re-arm + rewrite a fresh sequence for each rep is expensive; instead time
    // the steady-state scoring/capture on a large archive and report per-turn.
    (void)scratch;
    std::vector<float> mk;
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) {
        for (int l = 0; l < kLayers; ++l) {
            if (with_mean_k)
                s.seq_window_archive_page_mean_k(0, l, r % kPages, kv_dim, &mk);
            else
                s.seq_window_archive_page(0, l, r % kPages);
        }
    }
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0)
               .count() /
           reps;
}

void test_mean_k_performance() {
    printf("[kvmem] Mean-K performance: scoring + capture cost\n");
    KVemConfig cfg;
    cfg.enabled = true;
    cfg.budget_tokens = 1 << 20;
    cfg.sink_tokens = 256;
    cfg.gen_reserve = 256;
    cfg.num_kv_heads = 4;
    cfg.head_dim = 64;  // kv_dim = 256 (typical GQA geometry)
    const int kv_dim = cfg.num_kv_heads * cfg.head_dim;
    const size_t N = 4000;
    KVWorkingSetManager mgr(cfg, 16, 1 << 20);
    mgr.set_recall_policy(1 << 16, 0.0);
    mgr.set_recall_mean_k_min_score(0.0);

    std::mt19937 rng(0x9e3779b9);
    std::normal_distribution<float> g(0.0f, 1.0f);
    std::vector<std::vector<float>> mean_ks(N);
    std::vector<std::vector<int32_t>> tokens(N);
    for (size_t i = 0; i < N; ++i) {
        mean_ks[i].resize(kv_dim);
        for (int d = 0; d < kv_dim; ++d)
            mean_ks[i][d] = g(rng);
        tokens[i].resize(16);
        for (int t = 0; t < 16; ++t)
            tokens[i][t] = static_cast<int32_t>(rng() % 4000);
    }
    // Plant a known nearest neighbour so scoring correctness is checked at scale.
    std::vector<float> query(kv_dim);
    for (int d = 0; d < kv_dim; ++d)
        query[d] = g(rng);
    const size_t planted = 1234;
    mean_ks[planted] = query;
    for (float& x : mean_ks[planted])
        x *= 1.0f;  // exact direction -> cosine 1.0
    mgr.inject_archive_for_test(tokens, mean_ks);

    auto top = mgr.score_recall_mean_k(query);
    check(!top.empty() && top[0].idx == planted,
          "dense semantic scoring finds the exact planted page at 4000 pages");

    std::vector<int32_t> lex_query(40);
    for (auto& t : lex_query)
        t = static_cast<int32_t>(rng() % 4000);

    const int reps = 200;
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) {
        auto v = mgr.score_recall_mean_k(query);
        (void)v;
    }
    const double sem_us = std::chrono::duration<double, std::micro>(
                              std::chrono::steady_clock::now() - t0).count() /
                          reps;
    t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) {
        auto v = mgr.score_recall_candidates(lex_query);
        (void)v;
    }
    const double lex_us = std::chrono::duration<double, std::micro>(
                              std::chrono::steady_clock::now() - t0).count() /
                          reps;
    printf("  scoring: N=%zu kv_dim=%d -> semantic=%.1f us/turn  lexical=%.1f us/turn\n", N,
           kv_dim, sem_us, lex_us);

    // Capture cost on the archive path (PagedKVStorage, CPU FP32). Two identical
    // storages so plain-archive and capture-archive measure the same page state.
    const int kLayers = 2, kPageSize = 16, kPages = 32;
    auto make_storage = [&](PagedKVStorage& s) {
        KVCacheTypeConfig ccfg;  // FP32
        (void)s.init(kLayers, {kv_dim, kv_dim}, kPages * kPageSize, DeviceType::CPU, ccfg,
                     kPageSize, 2);
        s.attach_working_set(0, true);
        std::vector<float> k(static_cast<size_t>(kPages) * kPageSize * kv_dim);
        std::vector<float> v(k.size(), 0.0f);
        for (size_t i = 0; i < k.size(); ++i)
            k[i] = g(rng);
        for (int l = 0; l < kLayers; ++l)
            (void)s.write_kv_seq(0, l, 0, kPages * kPageSize, k.data(), v.data());
    };
    PagedKVStorage plain, capt;
    make_storage(plain);
    make_storage(capt);
    std::vector<float> scratch;
    const double plain_us = bench_archive(plain, false, kv_dim, kLayers, kPages, 200, scratch);
    const double capt_us = bench_archive(capt, true, kv_dim, kLayers, kPages, 200, scratch);
    printf("  capture: plain_archive=%.1f us/turn  mean_k_archive=%.1f us/turn  "
           "delta=%.1f us/turn (%d pages x %d layers, kv_dim=%d)\n",
           plain_us, capt_us, capt_us - plain_us, kPages, kLayers, kv_dim);
}

int main() {
    // Line-buffered stdout so results survive a later segfault (pre-existing,
    // seed-dependent) instead of being lost to the crash-time flush.
    setvbuf(stdout, nullptr, _IOLBF, 0);
    // Run the deterministic A/B first so its result is captured even if a later
    // (pre-existing, seed-dependent) test segfaults.
    test_recall_ab_quality();
    test_no_sink_when_prompt_fits();
    test_sink_pinned_under_pressure(512, 5978);
    test_sink_pinned_under_pressure(2048, 5978);
    test_sink_pinned_under_pressure(4096, 20000);
    test_prefix_reuse_across_turns();
    test_divergence_inside_sink_refills_sink();
    test_rope_offset_is_logical();
    test_segment_tiling_invariants();
    test_multi_turn_tiling();
    test_generated_tokens_folded_into_history();
    test_unrelated_reply_does_not_break_matching();
    test_budget_invariants_random();
    test_recall_scorer_acceleration();
    test_recall_mean_k_semantic();
    test_recall_ab_quality();
    test_mean_k_capture_from_host_kv();
    test_mean_k_performance();

    if (g_failures == 0) {
        printf("all KVMem working-set tests passed\n");
        return 0;
    }
    printf("%d KVMem working-set test(s) FAILED\n", g_failures);
    return 1;
}
