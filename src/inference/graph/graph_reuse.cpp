#include "forge/inference/graph/graph_reuse.h"

#include <cstdio>
#include <cstdlib>

namespace forge {

bool GraphReuseParams::allow_reuse(const GraphReuseParams& other, std::string* reason) const {
    auto fail = [&](const char* what) {
        if (reason)
            *reason = what;
        return false;
    };

    if (!(key == other.key))
        return fail("graph_key");
    if (input_shape != other.input_shape)
        return fail("input_shape");
    if (input_dtype != other.input_dtype)
        return fail("input_dtype");
    if (input_device != other.input_device)
        return fail("input_device");
    if (kv_cache != other.kv_cache)
        return fail("kv_cache");
    if (kv_store_base != other.kv_store_base)
        return fail("kv_store_base");
    if (kv_window != other.kv_window)
        return fail("kv_window");
    if (dev_dyn != other.dev_dyn)
        return fail("dev_dyn");
    if (ple_dev_buf != other.ple_dev_buf)
        return fail("ple_dev_buf");
    if (ssm_baked_seq != other.ssm_baked_seq)
        return fail("ssm_baked_seq");
    if (return_all_logits != other.return_all_logits)
        return fail("return_all_logits");
    if (batch != other.batch)
        return fail("batch");
    if (batch_graph != other.batch_graph)
        return fail("batch_graph");
    return true;
}

bool GraphReuseState::disabled() {
    static const bool v = std::getenv("FORGE_GRAPH_REUSE_DISABLE") != nullptr;
    return v;
}

int GraphReuseState::debug_level() {
    static const int v = [] {
        const char* e = std::getenv("FORGE_GRAPH_REUSE_DEBUG");
        return e ? std::atoi(e) : 0;
    }();
    return v;
}

bool GraphReuseState::can_reuse(const GraphReuseParams& params) {
    const int dbg = debug_level();
    if (!has_graph_ || disabled()) {
        last_reason_ = disabled() ? "disabled" : "no_graph";
        if (dbg > 0)
            std::fprintf(stderr, "[graph-reuse] miss: %s\n", last_reason_.c_str());
        ++num_built_;
        return false;
    }

    std::string reason;
    bool res = params_.allow_reuse(params, &reason);
    if (!res)
        last_reason_ = "allow_reuse:" + reason;
    if (dbg > 1)
        std::fprintf(stderr, "[graph-reuse] allow_reuse=%d (%s)\n", res ? 1 : 0,
                     res ? "ok" : reason.c_str());

    // Evaluate every registered input check even after a failure, mirroring
    // llm_graph_result::can_reuse (checks may rebind runtime context).
    for (const auto& input : inputs_) {
        const bool cur = input.check(params);
        if (dbg > 1)
            std::fprintf(stderr, "[graph-reuse] input %s can_reuse=%d\n", input.name.c_str(),
                         cur ? 1 : 0);
        if (!cur) {
            res = false;
            if (last_reason_.empty())
                last_reason_ = "input:" + input.name;
        }
    }

    if (res)
        ++num_reused_;
    else
        ++num_built_;
    if (dbg > 0)
        std::fprintf(stderr, "[graph-reuse] %s: reused=%llu built=%llu%s%s\n",
                     res ? "HIT " : "MISS", (unsigned long long)num_reused_,
                     (unsigned long long)num_built_, last_reason_.empty() ? "" : " reason=",
                     last_reason_.c_str());
    return res;
}

}  // namespace forge
