#pragma once

// ============================================================================
// IndexTTS 2.5 text tokenizer (§TTS).
//
// Mirrors indextts/utils/tokenizer.py::get_tokenizer(multilingual=True):
//   - vocabulary: `multilingual_zh_ja_yue_char_del.tiktoken`, a tiktoken rank
//     file (one `<base64-token> <rank>` pair per line);
//   - special tokens registered after the mergeable ranks in exactly the
//     official order: <|endoftext|>, <|startoftranscript|>, the first 99
//     language tags, audio events, emotions, task tokens, 30 SPECIAL_TOKENs,
//     the TTS vocal tokens, then 1501 timestamp tokens.
//
// encode() reproduces `tokenizer.encode("<|lang|> " + text, allowed_special=
// "all")`: special tags are matched literally, the remainder is pre-tokenized
// with the GPT-2 pattern and byte-pair encoded against the rank table.
//
// Unicode note: `\p{L}`/`\p{N}` are approximated by ASCII classes plus "any
// non-ASCII codepoint is a letter". That is exact for the zh/ja/yue character
// tokenizer this model ships (CJK/kana are letters); emoji would be grouped
// as letters instead of symbols.
// ============================================================================

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace forge {
namespace tts {
namespace indextts {

class IndexTtsTokenizer {
public:
    // Loads a tiktoken rank file. Returns false on I/O or parse errors.
    bool load(const std::string& path, std::string* err = nullptr);

    bool loaded() const { return loaded_; }

    // Encodes "<|lang|> " + text (official lang_prefix + segment text).
    bool encode(const std::string& text, const std::string& lang,
                std::vector<int64_t>& out, std::string* err = nullptr) const;

    // Raw encode without the language prefix / special parsing (test aid).
    void encode_plain(const std::string& text, std::vector<int64_t>& out) const;

    int64_t special_id(const std::string& token) const;
    size_t vocab_size() const { return tokens_.size(); }

private:
    void encode_segment(const std::string& s, std::vector<int64_t>& out) const;
    void bpe(const std::string& piece, std::vector<int64_t>& out) const;
    void build_specials();

    std::unordered_map<std::string, int32_t> rank_;  // token bytes -> id
    std::vector<std::string> tokens_;                // id -> token bytes
    std::unordered_map<std::string, int64_t> specials_;
    bool loaded_ = false;
};

}  // namespace indextts
}  // namespace tts
}  // namespace forge
