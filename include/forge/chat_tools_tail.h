#pragma once

// Shared tail semantics for OpenAI-style tool calling (WP1 phase 2b-2).
//
// Both the serial `chat_completion()` and the batched
// `chat_completion_batched()` must normalize finish_reason identically once
// tool calls have been parsed. Before the tools wiring, the batch path had its
// own inline stop/length logic and never emitted "tool_calls"; keeping two
// copies would let that divergence silently regress again. This is a zero-
// dependency pure function (standard headers only) so it can be exhaustively
// unit-tested without a model, exactly like batch_fallback.h.
//
// Truth table (mirrors the serial path byte-for-byte):
//   parsed tool calls present -> "tool_calls"   (wins over stop / length)
//   else stop_hit             -> "stop"
//   else generation "length"  -> "length"
//   else (eos / aborted)      -> "stop"

#include <cstring>

namespace forge {

inline const char* chat_finish_reason(bool tool_calls_present, bool stop_hit,
                                      const char* generation_reason) {
    if (tool_calls_present)
        return "tool_calls";
    if (stop_hit)
        return "stop";
    if (generation_reason && std::strcmp(generation_reason, "length") == 0)
        return "length";
    return "stop";
}

}  // namespace forge
