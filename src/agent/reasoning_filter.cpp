/**
 * ReasoningFilter implementation — byte-oriented thinking-tag state machine.
 *
 * Two tag dialects are recognized:
 *   <think> ... </think>   Qwen3.x, MiniCPM5, ...
 *   [THINK] ... [/THINK]   Mistral / Ministral 3 Reasoning
 *
 * Tags are pure ASCII, so matching byte-by-byte is safe even when chunks cut
 * mid-UTF-8-sequence: those bytes simply pass through the matching state into
 * whichever output the current state targets, exactly as they arrived.
 *
 * Mismatch handling: while `hold_` is a strict prefix of the current state's
 * candidate tag we keep holding; on the first mismatching byte we emit the
 * longest suffix of `hold_` that is *still* a prefix of a tag back into
 * hold_ (a "<" can itself open a tag) and flush the rest as literal content.
 */

#include "forge/agent/reasoning_filter.h"

#include <cstring>

namespace forge {

namespace {

struct TagPair {
    const char* open;
    const char* close;
};

// First entry is the implicit-open dialect (templates that pre-fill `<think>`).
constexpr TagPair kPairs[] = {
    {"<think>", "</think>"},
    {"[THINK]", "[/THINK]"},
};
constexpr int kNumPairs = static_cast<int>(sizeof(kPairs) / sizeof(kPairs[0]));

size_t tag_len(const char* tag) {
    return std::strlen(tag);
}

/// True when `hold` is a prefix of (or equal to) `tag`.
bool is_tag_prefix(const std::string& hold, const char* tag) {
    const size_t len = tag_len(tag);
    if (hold.size() >= len)
        return false;  // longer than the tag cannot be a prefix
    return std::char_traits<char>::compare(tag, hold.data(), hold.size()) == 0;
}

/// Length of the longest suffix of `hold` that is a non-empty prefix of `tag`.
size_t longest_tag_suffix(const std::string& hold, const char* tag) {
    const size_t len = tag_len(tag);
    if (len == 0)
        return 0;
    const size_t max = std::min(hold.size(), len - 1);
    for (size_t n = max; n >= 1; --n) {
        if (hold.compare(hold.size() - n, n, tag, 0, n) == 0)
            return n;
    }
    return 0;
}

/// Longest suffix of `hold` that is still a prefix of ANY open tag. The two
/// dialects start with different bytes ('<' vs '['), so at most one can match.
size_t longest_open_suffix(const std::string& hold) {
    size_t keep = 0;
    for (int i = 0; i < kNumPairs; ++i)
        keep = std::max(keep, longest_tag_suffix(hold, kPairs[i].open));
    return keep;
}

/// Length of the whitespace prefix of `hold`.
size_t leading_ws(const std::string& hold) {
    size_t ws = 0;
    while (ws < hold.size() &&
           (hold[ws] == ' ' || hold[ws] == '\t' || hold[ws] == '\r' || hold[ws] == '\n'))
        ++ws;
    return ws;
}

}  // namespace

void ReasoningFilter::flush_hold(std::string* visible, std::string* reasoning) {
    if (hold_.empty())
        return;
    // In a block only the opening dialect's close tag can extend it; outside a
    // block either dialect's open tag may still turn out to start one.
    const size_t keep = (state_ == State::InThink)
                            ? longest_tag_suffix(hold_, kPairs[tag_pair_].close)
                            : longest_open_suffix(hold_);
    std::string literal = hold_.substr(0, hold_.size() - keep);
    hold_ = hold_.substr(hold_.size() - keep);
    if (state_ == State::InThink) {
        if (reasoning)
            *reasoning += literal;
    } else {
        if (visible)
            *visible += literal;
    }
}

/// True when `hold` is leading whitespace followed by a *strict* prefix of
/// the implicit dialect's close tag (`</think>`). While that can still turn
/// out to close an implicitly-opened think block, keep holding.
bool ReasoningFilter::implicit_open_matches(const std::string& hold) const {
    const char* close = kPairs[0].close;
    const size_t close_len = tag_len(close);
    const size_t ws = leading_ws(hold);
    return hold.size() - ws < close_len &&
           std::char_traits<char>::compare(close, hold.data() + ws, hold.size() - ws) == 0;
}

void ReasoningFilter::feed_byte(char c, std::string* visible, std::string* reasoning) {
    hold_ += c;
    if (implicit_open_ && state_ == State::Passthrough) {
        // Implicit think block (template pre-filled `<think>`): a leading
        // (whitespace-permitted) `</think>` closes it; anything else proves
        // the stream did not start inside a block.
        const char* close = kPairs[0].close;
        const size_t close_len = tag_len(close);
        const size_t ws = leading_ws(hold_);
        const bool is_close =
            hold_.size() - ws == close_len &&
            std::char_traits<char>::compare(close, hold_.data() + ws, close_len) == 0;
        if (is_close) {
            if (reasoning && ws > 0)
                reasoning->append(hold_, 0, ws);  // block-leading whitespace
            hold_.clear();
            implicit_open_ = false;
            return;  // block closed; nothing before it was visible
        }
        if (implicit_open_matches(hold_))
            return;  // still ambiguous: keep holding
        implicit_open_ = false;
        // fall through to normal passthrough handling
    }
    if (state_ == State::InThink) {
        const char* close = kPairs[tag_pair_].close;
        if (hold_ == close) {
            hold_.clear();
            state_ = State::Passthrough;
            return;
        }
        if (is_tag_prefix(hold_, close))
            return;  // still ambiguous: keep holding
        flush_hold(nullptr, reasoning);
        return;
    }
    // Passthrough: either dialect may open a block.
    for (int i = 0; i < kNumPairs; ++i) {
        if (hold_ == kPairs[i].open) {
            hold_.clear();
            state_ = State::InThink;
            tag_pair_ = i;
            return;
        }
        if (is_tag_prefix(hold_, kPairs[i].open))
            return;  // still ambiguous: keep holding
    }
    flush_hold(visible, reasoning);
}

void ReasoningFilter::feed(const std::string& delta, std::string* visible, std::string* reasoning) {
    for (char c : delta)
        feed_byte(c, visible, reasoning);
}

void ReasoningFilter::begin_in_think() {
    state_ = State::InThink;
    tag_pair_ = 0;  // implicit open is the `<think>` dialect
    implicit_open_ = false;
    hold_.clear();
}

void ReasoningFilter::flush(std::string* visible, std::string* reasoning) {
    if (hold_.empty())
        return;
    if (state_ == State::InThink) {
        // Unclosed think block: the held bytes are reasoning (the tag never
        // completed, so nothing is ambiguous anymore).
        if (reasoning)
            *reasoning += hold_;
    } else {
        if (visible)
            *visible += hold_;
    }
    hold_.clear();
}

void ReasoningFilter::strip(const std::string& text, std::string* visible, std::string* reasoning,
                            bool start_in_think) {
    const std::string& implicit_open = kPairs[0].open;
    const std::string& implicit_close = kPairs[0].close;
    std::string vis;
    std::string rea;
    size_t pos = 0;
    if (start_in_think) {
        // The text begins inside an already-open think block (template
        // pre-filled `<think>`): the first `</think>` is the boundary.
        const size_t e = text.find(implicit_close);
        if (e == std::string::npos) {
            if (reasoning)
                *reasoning = text;
            if (visible)
                visible->clear();
            return;
        }
        rea += text.substr(0, e);
        pos = e + implicit_close.size();
    } else if (const size_t ws = leading_ws(text);
               text.compare(ws, implicit_close.size(), implicit_close) == 0) {
        // Implicit close at the very start (nothing emitted before it).
        rea += text.substr(0, ws);
        pos = ws + implicit_close.size();
    }
    while (true) {
        size_t best = std::string::npos;
        int best_pair = -1;
        for (int i = 0; i < kNumPairs; ++i) {
            const size_t t = text.find(kPairs[i].open, pos);
            if (t != std::string::npos && t < best) {
                best = t;
                best_pair = i;
            }
        }
        if (best_pair < 0) {
            vis += text.substr(pos);
            break;
        }
        const std::string& open = kPairs[best_pair].open;
        const std::string& close = kPairs[best_pair].close;
        vis += text.substr(pos, best - pos);
        const size_t e = text.find(close, best + open.size());
        if (e == std::string::npos) {
            // Unclosed block: the whole tail is reasoning.
            rea += text.substr(best + open.size());
            pos = text.size();
            break;
        }
        rea += text.substr(best + open.size(), e - (best + open.size()));
        pos = e + close.size();
    }
    if (visible)
        *visible = std::move(vis);
    if (reasoning)
        *reasoning = std::move(rea);
}

}  // namespace forge
