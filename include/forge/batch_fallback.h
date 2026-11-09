#pragma once

// Why a request did not use the server's continuous-batching path.
//
// WP1 phase 2b-1: the original ServerState::batch_request_supported() returned
// a bare bool, so a request silently falling back to the serial path gave the
// operator no way to tell which of the seven gates rejected it. This header is
// the single source of truth for both the classification and its diagnostics:
//   * ServerState collects a BatchSupportFlags snapshot and calls the PURE
//     evaluate_batch_support() (no engine / model / ServerState dependency),
//     which makes all seven reasons unit-testable without a model.
//   * MetricsRegistry counts decisions per reason (keyed by the stable
//     reason_name() token, also used in /api/metrics JSON).
//   * LOG_INFO emits the same token + a human-readable message.
//
// Deliberately dependency-free (standard headers only) so it can be included
// by metrics.h, server_state.cpp and model-free host tests alike.

#include <cstddef>
#include <cstdint>

namespace forge {

// The order mirrors the seven `if` checks in batch_request_supported(); the
// first failing gate wins, exactly as the short-circuiting bool version did.
enum class BatchFallbackReason : int {
    None = 0,        // eligible -> continuous batching
    SchedulerNotReady,
    KvNotPaged,
    TieredKvActive,
    VisionActive,
    ToolsRequested,
    SessionSemantics,
    ProfilingActive,
    Count,
};

constexpr std::size_t kBatchFallbackReasonCount =
    static_cast<std::size_t>(BatchFallbackReason::Count);

// Stable, machine-readable token. Used as the /api/metrics JSON key and in the
// LOG_INFO line; do not reword without updating the dashboard/tests.
inline const char* batch_fallback_reason_name(BatchFallbackReason r) {
    switch (r) {
        case BatchFallbackReason::None:              return "none";
        case BatchFallbackReason::SchedulerNotReady: return "scheduler_not_ready";
        case BatchFallbackReason::KvNotPaged:        return "kv_not_paged";
        case BatchFallbackReason::TieredKvActive:    return "tiered_kv_active";
        case BatchFallbackReason::VisionActive:      return "vision_active";
        case BatchFallbackReason::ToolsRequested:    return "tools_requested";
        case BatchFallbackReason::SessionSemantics:  return "session_semantics";
        case BatchFallbackReason::ProfilingActive:   return "profiling_active";
        case BatchFallbackReason::Count:             return "count";
    }
    return "unknown";
}

// Human-readable explanation shown in LOG_INFO.
inline const char* batch_fallback_reason_detail(BatchFallbackReason r) {
    switch (r) {
        case BatchFallbackReason::None:
            return "request eligible for continuous batching";
        case BatchFallbackReason::SchedulerNotReady:
            return "batch scheduler / context / engine not ready";
        case BatchFallbackReason::KvNotPaged:
            return "KV storage mode is not paged (contiguous has a single sequence slot)";
        case BatchFallbackReason::TieredKvActive:
            return "KVMem tiered working set active (single-conversation policy)";
        case BatchFallbackReason::VisionActive:
            return "multimodal embedding injection is not wired into the batch path";
        case BatchFallbackReason::ToolsRequested:
            return "tools[] or a non-auto tool_choice requires the serial agent pipeline";
        case BatchFallbackReason::SessionSemantics:
            return "reset_session still releases KV serially; session_id / "
                   "delta_messages are now served by the batch path";
        case BatchFallbackReason::ProfilingActive:
            return "--perf-detail or dashboard operator capture uses a process-wide profiler";
        case BatchFallbackReason::Count:
            return "sentinel";
    }
    return "unknown";
}

// A snapshot of the state the seven gates inspect. Kept as plain flags so the
// pure classifier below has no dependency on ServerState / InferenceContext.
struct BatchSupportFlags {
    bool scheduler_ready = false;
    bool kv_paged = false;
    bool tiered_kv_active = false;
    bool has_vision = false;
    bool tools_requested = false;
    bool session_semantics = false;
    bool profiling_active = false;

    static BatchSupportFlags eligible() {
        BatchSupportFlags f;
        f.scheduler_ready = true;
        f.kv_paged = true;
        return f;
    }
};

// Structured replacement for the bare bool. `explicit operator bool` keeps the
// one existing call site (`if (batch_enabled_ && batch_request_supported(req))`)
// byte-for-byte unchanged, including its short-circuit semantics.
struct BatchSupportResult {
    bool ok = true;
    BatchFallbackReason reason = BatchFallbackReason::None;

    static BatchSupportResult eligible() { return {}; }
    static BatchSupportResult reject(BatchFallbackReason r) {
        BatchSupportResult res;
        res.ok = false;
        res.reason = r;
        return res;
    }

    explicit operator bool() const { return ok; }
    const char* name() const { return batch_fallback_reason_name(reason); }
    const char* detail() const { return batch_fallback_reason_detail(reason); }
};

// PURE classifier: same gate order / same first-failure-wins semantics as the
// original seven early returns. No side effects -- metrics and logging happen
// in the ServerState wrapper so this can be exhaustively unit-tested.
inline BatchSupportResult evaluate_batch_support(const BatchSupportFlags& f) {
    if (!f.scheduler_ready) return BatchSupportResult::reject(BatchFallbackReason::SchedulerNotReady);
    if (!f.kv_paged)        return BatchSupportResult::reject(BatchFallbackReason::KvNotPaged);
    if (f.tiered_kv_active) return BatchSupportResult::reject(BatchFallbackReason::TieredKvActive);
    if (f.has_vision)       return BatchSupportResult::reject(BatchFallbackReason::VisionActive);
    if (f.tools_requested)  return BatchSupportResult::reject(BatchFallbackReason::ToolsRequested);
    if (f.session_semantics)
        return BatchSupportResult::reject(BatchFallbackReason::SessionSemantics);
    if (f.profiling_active) return BatchSupportResult::reject(BatchFallbackReason::ProfilingActive);
    return BatchSupportResult::eligible();
}

}  // namespace forge
