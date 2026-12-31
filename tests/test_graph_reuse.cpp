// Host-only checks for GraphReuse (llama.cpp llm_graph_params::allow_reuse /
// llm_graph_input_i::can_reuse / llm_graph_result::can_reuse port).
// Covers the layered reuse decision, per-input checks, statistics, and the
// FORGE_GRAPH_REUSE_DISABLE / FORGE_GRAPH_REUSE_DEBUG gates without a GPU.

#include <cstdio>
#include <cstdlib>

#include "forge/inference/graph/graph_reuse.h"

using namespace forge;

namespace {
int failures = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                          \
        }                                                                        \
    } while (0)

GraphReuseParams base_params() {
    GraphReuseParams p;
    p.key.seq_len = 1;
    p.key.gpu_layers = 99;
    p.key.plan_id = "llama";
    p.key.input_device = DeviceType::CUDA;
    p.key.is_prefill = false;
    p.input_shape = {1, 2048};
    p.input_dtype = DataType::FP32;
    p.input_device = DeviceType::CUDA;
    p.kv_cache = reinterpret_cast<const KVCache*>(0x1000);
    p.kv_store_base = reinterpret_cast<const void*>(0x2000);
    p.kv_window = 512;
    p.dev_dyn = reinterpret_cast<const void*>(0x3000);
    p.ple_dev_buf = nullptr;
    p.ssm_baked_seq = -1;
    return p;
}
}  // namespace

int main() {
    // ---- allow_reuse: identical params always reuse ----
    const GraphReuseParams p = base_params();
    std::string reason;
    CHECK(p.allow_reuse(base_params(), &reason));
    CHECK(reason.empty());

    // Every single dimension is a reuse invariant; perturbing it must miss
    // with an identifying reason.
    auto expect_miss = [&](GraphReuseParams q, const char* tag) {
        std::string r;
        CHECK(!p.allow_reuse(q, &r));
        if (r.empty())
            std::fprintf(stderr, "  (no reason for %s)\n", tag);
    };
    {
        GraphReuseParams q = p; q.key.plan_id = "qwen2"; expect_miss(q, "plan_id");
    }
    {
        GraphReuseParams q = p; q.key.is_prefill = true; expect_miss(q, "is_prefill");
    }
    {
        GraphReuseParams q = p; q.key.batch_size = 2; expect_miss(q, "batch_size");
    }
    {
        GraphReuseParams q = p; q.input_shape = {2, 2048}; expect_miss(q, "input_shape");
    }
    {
        GraphReuseParams q = p; q.input_dtype = DataType::FP16; expect_miss(q, "input_dtype");
    }
    {
        GraphReuseParams q = p;
        q.kv_cache = reinterpret_cast<const KVCache*>(0x1111);
        expect_miss(q, "kv_cache");
    }
    {
        GraphReuseParams q = p;
        q.kv_store_base = reinterpret_cast<const void*>(0x2222);
        expect_miss(q, "kv_store_base");
    }
    {
        GraphReuseParams q = p; q.kv_window = 1024; expect_miss(q, "kv_window");
    }
    {
        GraphReuseParams q = p;
        q.dev_dyn = reinterpret_cast<const void*>(0x3333);
        expect_miss(q, "dev_dyn");
    }
    {
        GraphReuseParams q = p; q.ssm_baked_seq = 3; expect_miss(q, "ssm_baked_seq");
    }
    {
        GraphReuseParams q = p; q.return_all_logits = true; expect_miss(q, "return_all_logits");
    }

    // ---- can_reuse: no graph -> miss, then build + hits ----
    GraphReuseState st;
    CHECK(!st.has_graph());
    CHECK(!st.can_reuse(p));
    CHECK(st.num_built() == 1 && st.num_reused() == 0);

    st.set_params(p);
    st.set_has_graph(true);
    int hidden_checks = 0;
    st.add_input({"hidden", [&](const GraphReuseParams& q) {
                     ++hidden_checks;
                     return q.input_shape == p.input_shape;
                 }});
    CHECK(st.can_reuse(p));
    CHECK(st.num_reused() == 1 && st.num_built() == 1);
    CHECK(hidden_checks == 1);

    // Input check failure blocks reuse even when allow_reuse passes.
    GraphReuseParams bad = p;
    bad.input_shape = {1, 4096};
    // allow_reuse already catches this; test an input-only failure by using a
    // check that rejects on a field allow_reuse ignores (start_pos changes).
    st.add_input({"pos_dummy", [](const GraphReuseParams&) { return false; }});
    CHECK(!st.can_reuse(p));
    // llama.cpp evaluates all input checks even after a failure.
    CHECK(hidden_checks == 2);
    CHECK(st.num_built() == 2);

    // ---- reset clears persisted state ----
    st.reset();
    CHECK(!st.has_graph());
    CHECK(!st.can_reuse(p));

    // ---- env gates ----
    CHECK(!GraphReuseState::disabled());
    CHECK(GraphReuseState::debug_level() == 0);

    std::printf("graph-reuse: %d failures\n", failures);
    return failures ? 1 : 0;
}
