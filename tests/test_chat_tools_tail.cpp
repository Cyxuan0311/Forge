// WP1 2b-2: exhaustive truth table for the shared finish_reason helper.
//
// Host-only, model-free. Guards the invariant that serial and batched chat
// completion normalize finish_reason identically once tool calls are parsed.
// Includes a detector-power self-check: the OLD batch-path logic (which never
// emitted "tool_calls") must be rejected by the same table.

#include <cstdio>
#include <cstring>
#include <string>

#include "forge/chat_tools_tail.h"

using namespace forge;

static int g_fail = 0;
static int g_checks = 0;

#define CHECK(cond, msg)                                                     \
    do {                                                                     \
        ++g_checks;                                                          \
        if (!(cond)) {                                                       \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, (msg));      \
            ++g_fail;                                                        \
        } else {                                                             \
            std::printf("ok   %s\n", (msg));                                  \
        }                                                                     \
    } while (0)

// The pre-wiring batch tail: no tool_calls concept at all.
static const char* legacy_batch_finish(bool stop_hit, const char* gen_reason) {
    return (stop_hit || (gen_reason && std::strcmp(gen_reason, "length") != 0)) ? "stop"
                                                                                : "length";
}

int main() {
    std::printf("== WP1 2b-2: shared chat finish_reason truth table ==\n");

    const char* gen_cases[] = {"length", "stop", "aborted", "eos", nullptr};
    for (const char* gen : gen_cases) {
        for (int stop = 0; stop < 2; ++stop) {
            for (int calls = 0; calls < 2; ++calls) {
                const char* got = chat_finish_reason(calls != 0, stop != 0, gen);
                const char* want = "stop";
                if (calls) want = "tool_calls";
                else if (stop) want = "stop";
                else if (gen && std::strcmp(gen, "length") == 0) want = "length";
                char msg[220];
                std::snprintf(msg, sizeof(msg),
                              "gen=%-8s stop=%d calls=%d -> %-11s (want %-11s)",
                              gen ? gen : "(null)", stop, calls, got, want);
                CHECK(std::strcmp(got, want) == 0, msg);
            }
        }
    }

    // Explicit invariants, so a future "simplification" cannot silently change
    // the OpenAI contract.
    CHECK(std::strcmp(chat_finish_reason(true, true, "length"), "tool_calls") == 0,
          "parsed tool calls win over stop_hit + length");
    CHECK(std::strcmp(chat_finish_reason(true, false, "stop"), "tool_calls") == 0,
          "parsed tool calls win over eos");
    CHECK(std::strcmp(chat_finish_reason(false, true, "length"), "stop") == 0,
          "stop_hit wins over length when no calls parsed");
    CHECK(std::strcmp(chat_finish_reason(false, false, "length"), "length") == 0,
          "length preserved when no calls parsed and no stop hit");
    CHECK(std::strcmp(chat_finish_reason(false, false, "aborted"), "stop") == 0,
          "aborted maps to stop (matches serial path)");
    CHECK(std::strcmp(chat_finish_reason(false, false, nullptr), "stop") == 0,
          "null generation reason is defensive -> stop");

    // Detector power: the old batch tail must be rejected whenever tool calls
    // were parsed (it could only ever return stop/length).
    int rejected = 0;
    for (const char* gen : gen_cases)
        for (int stop = 0; stop < 2; ++stop) {
            const char* legacy = legacy_batch_finish(stop != 0, gen);
            const char* shared = chat_finish_reason(true, stop != 0, gen);
            if (std::strcmp(legacy, shared) != 0)
                ++rejected;
        }
    char msg[160];
    std::snprintf(msg, sizeof(msg),
                  "detector power: legacy batch tail rejected in %d/10 tool-call cases", rejected);
    CHECK(rejected == 10, msg);

    std::printf("\n%s (%d checks, %d failures)\n", g_fail == 0 ? "PASSED" : "FAILED",
                g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
