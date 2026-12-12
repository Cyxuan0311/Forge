/**
 * Agent module — streaming-safe thinking separator.
 *
 * Thinking models open their reply with a reasoning block. Two dialects are
 * recognized and moved into the OpenAI-compatible `reasoning_content` channel
 * instead of the client-visible content:
 *   <think>...</think>   Qwen3.x, MiniCPM5, ...
 *   [THINK]...[/THINK]   Mistral / Ministral 3 Reasoning
 *
 * The filter is a small byte-oriented state machine so a tag split across
 * streaming chunks ("<th", "ink>", ...) is still recognized; bytes that only
 * *look* like the start of a tag (e.g. a literal "a < b" in prose) are held
 * back briefly and flushed on mismatch.
 */

#pragma once

#include <string>

namespace forge {

class ReasoningFilter {
public:
    /// Feed one decoded delta. Splits it into client-visible content and
    /// reasoning bytes. Either out-param may be null.
    void feed(const std::string& delta, std::string* visible, std::string* reasoning);

    /// End of stream: classify held-back bytes. An unclosed `<think>` block
    /// yields everything after the open tag as reasoning.
    void flush(std::string* visible, std::string* reasoning);

    /// Start the stream already inside a think block. For templates that
    /// pre-fill `<think>` in the generation prompt (the model output begins
    /// mid-thinking and only ever emits `</think>`); must be called before
    /// the first feed().
    void begin_in_think();

    /// One-shot pass over a complete text (non-streaming / final authority).
    /// Every balanced `<think>...</think>` block is moved to `reasoning`; an
    /// unclosed `<think>` moves the whole tail. Text outside blocks is kept
    /// verbatim in `visible`. With `start_in_think` the text begins inside an
    /// already-open block (template pre-filled `<think>`): everything before
    /// the first `</think>` is reasoning.
    static void strip(const std::string& text, std::string* visible, std::string* reasoning,
                      bool start_in_think = false);

private:
    enum class State { Passthrough, InThink };
    // Some thinking templates (LFM3, ...) pre-fill `<think>` in the prompt so
    // the model output starts *inside* the block and the first tag it can
    // emit is `</think>`. Until the stream proves otherwise we assume this
    // implicit open: leading whitespace followed by a leading `</think>` is
    // reasoning, any other byte reverts to normal passthrough.
    void feed_byte(char c, std::string* visible, std::string* reasoning);
    bool implicit_open_matches(const std::string& hold) const;
    // Flush `hold_` to the current state's output after removing the longest
    // suffix that is still a prefix of the state's candidate tag.
    void flush_hold(std::string* visible, std::string* reasoning);

    State state_ = State::Passthrough;
    int tag_pair_ = 0;           // dialect that opened the current block
    bool implicit_open_ = true;  // only until the first definitive byte
    std::string hold_;           // bytes that may belong to a tag; resolved ASAP
};

}  // namespace forge
