// WP1 phase 2b-1: continuous-batching fallback observability.
//
// Host-only, model-free. The seven gates that reject the batch path used to
// return a bare bool, so an operator could not tell why FORGE_SERVER_BATCH=1
// was silently falling back to the serial path. This test pins:
//   1. every reason is classified by the PURE classifier (no ServerState),
//   2. gate order / first-failure-wins matches the original seven early returns,
//   3. BatchSupportResult's operator bool keeps the routing truth table intact,
//   4. reason tokens are stable and non-empty (they are /api/metrics keys),
//   5. MetricsRegistry counts decisions per reason, reset() clears them, and
//      DashboardServer::snapshot_to_json() exposes them under "batch".
//
// The one production call site (`if (batch_enabled_ && batch_request_supported(req))`)
// is deliberately unchanged, so this test is the guard that the structured
// result did not alter the routing decision.

#include <cstdio>
#include <cstring>
#include <string>

#include <nlohmann/json.hpp>

#include "forge/batch_fallback.h"
#include "forge/dashboard.h"
#include "forge/logger.h"
#include "forge/metrics.h"

using namespace forge;

static int g_fail = 0;
static int g_checks = 0;

// Accept either a C string or a std::string (several messages are built with
// std::to_string), so normalize once here instead of sprinkling .c_str().
#define CHECK(cond, msg)                                                         \
    do {                                                                         \
        const std::string check_msg_(msg);                                        \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, check_msg_.c_str()); \
            ++g_fail;                                                            \
        } else {                                                                 \
            std::printf("ok   %s\n", check_msg_.c_str());                         \
        }                                                                        \
    } while (0)

// Build a request-state snapshot that trips exactly one gate.
static BatchSupportFlags trip(BatchFallbackReason r) {
    BatchSupportFlags f = BatchSupportFlags::eligible();
    switch (r) {
        case BatchFallbackReason::SchedulerNotReady: f.scheduler_ready = false; break;
        case BatchFallbackReason::KvNotPaged:        f.kv_paged = false;        break;
        case BatchFallbackReason::TieredKvActive:    f.tiered_kv_active = true; break;
        case BatchFallbackReason::VisionActive:      f.has_vision = true;       break;
        case BatchFallbackReason::ToolsRequested:    f.tools_requested = true;  break;
        case BatchFallbackReason::SessionSemantics:  f.session_semantics = true; break;
        case BatchFallbackReason::ProfilingActive:   f.profiling_active = true; break;
        case BatchFallbackReason::None:
        case BatchFallbackReason::Count: break;
    }
    return f;
}

static void test_classifier() {
    std::printf("\n--- seven fallback reasons ---\n");
    const BatchFallbackReason reasons[] = {
        BatchFallbackReason::SchedulerNotReady, BatchFallbackReason::KvNotPaged,
        BatchFallbackReason::TieredKvActive,    BatchFallbackReason::VisionActive,
        BatchFallbackReason::ToolsRequested,    BatchFallbackReason::SessionSemantics,
        BatchFallbackReason::ProfilingActive,
    };
    for (auto r : reasons) {
        const BatchSupportResult res = evaluate_batch_support(trip(r));
        char msg[256];
        std::snprintf(msg, sizeof(msg), "gate %-22s -> reason=%-22s detail non-empty",
                      batch_fallback_reason_name(r), res.name());
        CHECK(!res.ok && res.reason == r, msg);
        CHECK(std::strlen(res.name()) > 0 && std::strlen(res.detail()) > 0, msg);
        CHECK(!static_cast<bool>(res), msg);  // routing truth table: reject == false
    }

    std::printf("\n--- eligible request ---\n");
    const BatchSupportResult ok = evaluate_batch_support(BatchSupportFlags::eligible());
    CHECK(ok.ok && ok.reason == BatchFallbackReason::None, "eligible -> None/ok");
    CHECK(static_cast<bool>(ok), "eligible -> operator bool true (routing unchanged)");
    CHECK(std::strcmp(ok.name(), "none") == 0, "eligible token is 'none'");

    std::printf("\n--- first-failure-wins / gate order ---\n");
    // Everything trips at once: the ORIGINAL bool version returned on the first
    // `if`, i.e. scheduler-not-ready. The classifier must preserve that order.
    BatchSupportFlags all = BatchSupportFlags::eligible();
    all.scheduler_ready = false;
    all.kv_paged = false;
    all.tiered_kv_active = true;
    all.has_vision = true;
    all.tools_requested = true;
    all.session_semantics = true;
    all.profiling_active = true;
    CHECK(evaluate_batch_support(all).reason == BatchFallbackReason::SchedulerNotReady,
          "all gates trip -> scheduler_not_ready (first gate wins)");
    // Remove the first gate, the next one must win, and so on.
    all.scheduler_ready = true;
    CHECK(evaluate_batch_support(all).reason == BatchFallbackReason::KvNotPaged,
          "next gate -> kv_not_paged");
    all.kv_paged = true;
    CHECK(evaluate_batch_support(all).reason == BatchFallbackReason::TieredKvActive,
          "next gate -> tiered_kv_active");
    all.tiered_kv_active = false;
    CHECK(evaluate_batch_support(all).reason == BatchFallbackReason::VisionActive,
          "next gate -> vision_active");
    all.has_vision = false;
    CHECK(evaluate_batch_support(all).reason == BatchFallbackReason::ToolsRequested,
          "next gate -> tools_requested");
    all.tools_requested = false;
    CHECK(evaluate_batch_support(all).reason == BatchFallbackReason::SessionSemantics,
          "next gate -> session_semantics");
    all.session_semantics = false;
    CHECK(evaluate_batch_support(all).reason == BatchFallbackReason::ProfilingActive,
          "next gate -> profiling_active");
    all.profiling_active = false;
    CHECK(evaluate_batch_support(all).ok, "all gates cleared -> eligible");

    std::printf("\n--- stable reason tokens (JSON keys) ---\n");
    for (int i = 0; i < static_cast<int>(kBatchFallbackReasonCount); ++i) {
        const auto r = static_cast<BatchFallbackReason>(i);
        const char* n = batch_fallback_reason_name(r);
        CHECK(n && std::strlen(n) > 0 && std::string(n) != "unknown",
              std::string("token for index ") + std::to_string(i) + " = " + n);
    }
}

static void test_metrics_and_json() {
    std::printf("\n--- MetricsRegistry per-reason counts ---\n");
    MetricsRegistry& reg = MetricsRegistry::instance();
    reg.set_enabled(true);  // unrelated to batch decisions, but exercise both
    reg.reset();

    reg.record_batch_decision(true, BatchFallbackReason::None);
    reg.record_batch_decision(true, BatchFallbackReason::None);
    reg.record_batch_decision(false, BatchFallbackReason::KvNotPaged);
    reg.record_batch_decision(false, BatchFallbackReason::ToolsRequested);
    reg.record_batch_decision(false, BatchFallbackReason::ToolsRequested);
    reg.record_batch_decision(false, BatchFallbackReason::SessionSemantics);

    MetricsSnapshot s = reg.snapshot();
    CHECK(s.batch_decisions[static_cast<int>(BatchFallbackReason::None)] == 2,
          "2 batched decisions counted");
    CHECK(s.batch_decisions[static_cast<int>(BatchFallbackReason::KvNotPaged)] == 1,
          "1 kv_not_paged counted");
    CHECK(s.batch_decisions[static_cast<int>(BatchFallbackReason::ToolsRequested)] == 2,
          "2 tools_requested counted");
    CHECK(s.batch_decisions[static_cast<int>(BatchFallbackReason::SessionSemantics)] == 1,
          "1 session_semantics counted");
    CHECK(s.batch_decisions[static_cast<int>(BatchFallbackReason::VisionActive)] == 0,
          "untouched reason stays 0");
    CHECK(s.n_rejected == 0 && s.requests.empty(),
          "batch decisions do NOT pollute n_rejected or the requests ring");

    // Defensive guard: a batched decision with a non-None reason is impossible
    // and must not inflate a fallback bucket.
    reg.record_batch_decision(true, BatchFallbackReason::ToolsRequested);
    s = reg.snapshot();
    CHECK(s.batch_decisions[static_cast<int>(BatchFallbackReason::ToolsRequested)] == 2,
          "inconsistent (batched, reason=X) is ignored");

    std::printf("\n--- /api/metrics JSON ---\n");
    nlohmann::json j = nlohmann::json::parse(DashboardServer::snapshot_to_json(s));
    CHECK(j.contains("batch"), "JSON has 'batch' block");
    CHECK(j["batch"]["batched"] == 2, "batch.batched == 2");
    CHECK(j["batch"]["fallback"] == 4, "batch.fallback == 4 (sum of fallback reasons)");
    CHECK(j["batch"]["by_reason"].contains("kv_not_paged"), "by_reason has stable token");
    CHECK(j["batch"]["by_reason"]["tools_requested"] == 2, "by_reason.tools_requested == 2");
    CHECK(j["batch"]["by_reason"]["none"] == 2, "by_reason.none == 2");
    CHECK(j["totals"]["rejected"] == 0, "totals.rejected still 0");

    std::printf("\n--- reset() clears decisions ---\n");
    reg.reset();
    s = reg.snapshot();
    for (std::size_t i = 0; i < kBatchFallbackReasonCount; ++i)
        CHECK(s.batch_decisions[i] == 0, std::string("bucket ") + std::to_string(i) + " cleared");
    reg.set_enabled(false);
}

static void test_info_logging() {
    std::printf("\n--- LOG_INFO token / short-circuit ---\n");
    // The production LOG_INFO line is built from the same stable token + detail.
    // Assert the assembled message carries both, and that no side effect occurs
    // at the default WARN level (the macro does not evaluate its argument).
    const BatchSupportResult res =
        evaluate_batch_support(trip(BatchFallbackReason::SessionSemantics));
    int evaluated = 0;
    auto build = [&]() {
        ++evaluated;
        return std::string("[batch] fallback reason=") + res.name() + " (" + res.detail() +
               ") -> legacy serial path";
    };
    LOG_INFO(build());
    CHECK(evaluated == 0, "LOG_INFO argument NOT evaluated at default WARN level");
    // With INFO enabled it must be evaluated and contain the stable token.
    Logger::instance().set_level(LogLevel::INFO);
    std::string captured;
    Logger::instance().set_sink([&](LogLevel, const std::string& m) { captured = m; });
    LOG_INFO(build());
    Logger::instance().reset_sink();
    Logger::instance().set_level(LogLevel::WARN);
    CHECK(evaluated == 1, "LOG_INFO argument evaluated at INFO level");
    CHECK(captured.find("session_semantics") != std::string::npos,
          "INFO log contains stable reason token");
    CHECK(captured.find("session_id") != std::string::npos,
          "INFO log contains human-readable detail");
}

int main() {
    std::printf("=== WP1 2b-1: batch fallback observability ===\n");
    test_classifier();
    test_metrics_and_json();
    test_info_logging();
    std::printf("\n=== %d/%d checks passed ===\n", g_checks - g_fail, g_checks);
    return g_fail == 0 ? 0 : 1;
}
