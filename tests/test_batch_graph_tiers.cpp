// M3: host-only checks for the batch-decode CUDA Graph tier / env / reserve
// helpers. These are pure functions in batch_graph_runner.h, so PR CI can
// verify the gate semantics without a GPU or a model. The actual capture path
// is exercised by tests/test_batch_graph_gpu.py on a GPU runner.

#include <cstdio>
#include <initializer_list>
#include <vector>

#include "forge/inference/graph/batch_graph_runner.h"

using namespace forge;

namespace {
int failures = 0;
#define CHECK(cond)                                                                    \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
            ++failures;                                                               \
        }                                                                           \
    } while (0)
}  // namespace

int main() {
    // ---- env gate: only explicit opt-in values enable the graph path ----
    // (the old check was "getenv() != nullptr", so =0 / empty enabled it).
    CHECK(!batch_graph_env_enabled(nullptr));
    CHECK(!batch_graph_env_enabled(""));
    CHECK(!batch_graph_env_enabled("0"));
    CHECK(!batch_graph_env_enabled("false"));
    CHECK(!batch_graph_env_enabled("flat"));  // A/B baseline: no graph
    CHECK(!batch_graph_env_enabled("garbage"));
    CHECK(batch_graph_env_enabled("1"));
    CHECK(batch_graph_env_enabled("on"));
    CHECK(batch_graph_env_enabled("true"));

    // ---- tier ladder: exact for bs<=16, ~1.25x afterwards ----
    for (int bs = 2; bs <= 16; ++bs)
        CHECK(batch_graph_tier_for(bs) == bs);
    CHECK(batch_graph_tier_for(17) == 20);
    CHECK(batch_graph_tier_for(20) == 20);
    CHECK(batch_graph_tier_for(21) == 25);
    CHECK(batch_graph_tier_for(64) == 72);

    int prev = 0;
    for (int bs = 2; bs <= 256; ++bs) {
        const int t = batch_graph_tier_for(bs);
        CHECK(t >= bs);      // never truncates real rows
        CHECK(t >= prev);    // monotone, so cached tiers stay ordered
        CHECK(t - bs <= t / 4 + 1);  // padding ratio stays near 25%
        prev = t;
    }

    // ---- reserve priority: explicit env > scheduler ceiling > KV pool ----
    CHECK(batch_graph_rows_reserve(4, 32, nullptr) == 4);
    CHECK(batch_graph_rows_reserve(4, 32, "8") == 8);   // explicit override wins
    CHECK(batch_graph_rows_reserve(0, 32, "") == batch_graph_tier_for(32));
    CHECK(batch_graph_rows_reserve(0, 0, "0") == 0);    // 0 = legacy behaviour
    CHECK(batch_graph_rows_reserve(0, 0, "bad") == 0);
    CHECK(batch_graph_rows_reserve(-1, -1, nullptr) == 0);
    // bs > 16 rounds up to a ladder tier; the reserve must cover that too.
    CHECK(batch_graph_rows_reserve(32, 0, nullptr) == batch_graph_tier_for(32));

    // ---- a reserved runner never needs to rebuild its stable buffers ----
    for (int declared : {2, 4, 8, 16, 32, 64}) {
        const int buf_rows = batch_graph_rows_reserve(declared, 0, nullptr);
        for (int bs = 2; bs <= declared; ++bs)
            CHECK(batch_graph_tier_for(bs) <= buf_rows);
    }

    // ---- per-step tier planner (M3b) ----
    const size_t kCap = 24;
    auto cached = [](std::initializer_list<int> l) { return std::vector<int>(l); };

    // exact tier cached -> replay, zero padding
    {
        auto p = batch_graph_plan_tier(4, 0, 4, cached({4}), kCap);
        CHECK(p.replay && p.tier == 4 && !p.over_cap);
    }
    // reserved mode: any smaller tier replays the max-tier graph (padded)
    {
        auto p = batch_graph_plan_tier(5, 20, 20, cached({20}), kCap);
        CHECK(p.replay && p.tier == 20 && !p.over_cap);
        auto p2 = batch_graph_plan_tier(5, 20, 20, cached({8, 20}), kCap);
        CHECK(p2.replay && p2.tier == 20);
    }
    // bs beyond the reserved ceiling -> over_cap (caller falls back to flat)
    {
        auto p = batch_graph_plan_tier(38, 20, 20, cached({20}), kCap);
        CHECK(p.over_cap && !p.replay);
    }
    // at hard cap: reuse smallest cached tier >= bs (minimises padding)
    {
        auto p = batch_graph_plan_tier(15, 0, 30, cached({10, 20, 30}), 3);
        CHECK(p.replay && p.tier == 20 && !p.over_cap);
    }
    // at hard cap with no cached tier >= bs: caller evicts LRU then captures
    {
        auto p = batch_graph_plan_tier(15, 0, 10, cached({5, 10}), 2);
        CHECK(!p.replay && !p.over_cap && p.tier == 15);
    }
    // not at cap, tier uncached -> fresh capture
    {
        auto p = batch_graph_plan_tier(5, 0, 0, cached({}), kCap);
        CHECK(!p.replay && !p.over_cap && p.tier == 5);
    }
    // reserved mode, nothing cached yet -> capture exact tier this step
    {
        auto p = batch_graph_plan_tier(5, 20, 0, cached({}), kCap);
        CHECK(!p.replay && p.tier == 5);
    }

    if (failures) {
        std::fprintf(stderr, "batch-graph-tiers: %d checks failed\n", failures);
        return 1;
    }
    std::printf("batch-graph-tiers: OK (env gate, tier ladder, reserve priority)\n");
    return 0;
}
