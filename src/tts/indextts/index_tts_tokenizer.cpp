#include "forge/tts/indextts/index_tts_tokenizer.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <fstream>
#include <limits>

namespace forge {
namespace tts {
namespace indextts {

namespace {

const char* kLangOrder[] = {
    "en", "zh", "de", "es",  "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar", "sv",
    "it", "id", "hi", "fi",  "vi", "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no",
    "th", "ur", "hr", "bg",  "lt", "la", "mi", "ml", "cy", "sk", "te", "fa", "lv", "bn", "sr",
    "az", "sl", "kn", "et",  "mk", "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw",
    "gl", "mr", "pa", "si",  "km", "sn", "yo", "so", "af", "oc", "ka", "be", "tg", "sd", "gu",
    "am", "yi", "lo", "uz",  "fo", "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl",
    "mg", "as", "tt", "haw", "ln", "ha", "ba", "jw", "su"};

const char* kAudioEvents[] = {"ASR",  "AED",      "SER",       "Speech",   "/Speech",  "BGM",
                              "/BGM", "Laughter", "/Laughter", "Applause", "/Applause"};
const char* kEmotions[] = {"HAPPY", "SAD", "ANGRY", "NEUTRAL"};
const char* kTaskTokens[] = {"translate",   "transcribe", "startoflm",
                             "startofprev", "nospeech",   "notimestamps"};
const char* kTtsVocal[] = {"TTS/B", "TTS/O", "TTS/Q", "TTS/A", "TTS/CO", "TTS/CL", "TTS/H"};

int b64_value(char c) {
    if (c >= 'A' && c <= 'Z')
        return c - 'A';
    if (c >= 'a' && c <= 'z')
        return c - 'a' + 26;
    if (c >= '0' && c <= '9')
        return c - '0' + 52;
    if (c == '+')
        return 62;
    if (c == '/')
        return 63;
    return -1;
}

bool b64_decode(const std::string& in, std::string& out) {
    out.clear();
    uint32_t acc = 0;
    int bits = 0;
    for (char c : in) {
        if (c == '=' || c == '\r' || c == '\n')
            continue;
        const int v = b64_value(c);
        if (v < 0)
            return false;
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<char>((acc >> bits) & 0xFF));
        }
    }
    return true;
}

// ---- GPT-2-style pre-tokenization (approximate \p{L}/\p{N}) --------------

bool utf8_next(const std::string& s, size_t& i, uint32_t& cp) {
    if (i >= s.size())
        return false;
    const unsigned char c = static_cast<unsigned char>(s[i]);
    int n = 0;
    if (c < 0x80) {
        cp = c;
        n = 1;
    } else if ((c >> 5) == 0x6) {
        cp = c & 0x1F;
        n = 2;
    } else if ((c >> 4) == 0xE) {
        cp = c & 0x0F;
        n = 3;
    } else if ((c >> 3) == 0x1E) {
        cp = c & 0x07;
        n = 4;
    } else {
        cp = c;
        n = 1;
    }
    if (i + n > s.size())
        n = 1, cp = c;
    for (int k = 1; k < n; ++k)
        cp = (cp << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3F);
    i += n;
    return true;
}

bool cp_is_space(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v' ||
           cp == 0x00A0 || cp == 0x3000;
}
bool cp_is_digit(uint32_t cp) {
    return cp < 128 && std::isdigit(static_cast<int>(cp));
}
bool cp_is_letter(uint32_t cp) {
    if (cp < 128)
        return std::isalpha(static_cast<int>(cp)) != 0;
    return true;  // CJK/kana/... are \p{L}; symbols approximated as letters
}

size_t cp_len(const std::string& s, size_t i) {
    size_t j = i;
    uint32_t cp;
    utf8_next(s, j, cp);
    return j - i;
}

uint32_t cp_at(const std::string& s, size_t i) {
    size_t j = i;
    uint32_t cp = 0;
    utf8_next(s, j, cp);
    return cp;
}

bool contraction_at(const std::string& s, size_t i, size_t& len) {
    if (i >= s.size() || s[i] != '\'')
        return false;
    static const char* kSuffix[] = {"s", "t", "re", "ve", "m", "ll", "d"};
    for (const char* suf : kSuffix) {
        const size_t n = std::char_traits<char>::length(suf);
        if (s.compare(i + 1, n, suf) == 0) {
            len = 1 + n;
            return true;
        }
    }
    return false;
}

void pre_tokenize(const std::string& s, std::vector<std::string>& pieces) {
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        size_t len = 0;
        if (contraction_at(s, i, len)) {
            pieces.emplace_back(s.substr(i, len));
            i += len;
            continue;
        }
        // optional single leading space + classified run
        size_t p = i;
        size_t run = 0;
        bool has_space = false;
        if (p < n && cp_at(s, p) == ' ') {
            has_space = true;
            p += 1;
        }
        if (p < n) {
            const uint32_t c0 = cp_at(s, p);
            if (cp_is_letter(c0)) {
                run = p;
                while (run < n) {
                    const uint32_t c = cp_at(s, run);
                    if (!cp_is_letter(c))
                        break;
                    run += cp_len(s, run);
                }
            } else if (cp_is_digit(c0)) {
                run = p;
                while (run < n) {
                    const uint32_t c = cp_at(s, run);
                    if (!cp_is_digit(c))
                        break;
                    run += cp_len(s, run);
                }
            } else if (!cp_is_space(c0)) {
                run = p;
                while (run < n) {
                    const uint32_t c = cp_at(s, run);
                    if (cp_is_space(c) || cp_is_letter(c) || cp_is_digit(c))
                        break;
                    run += cp_len(s, run);
                }
            }
        }
        if (run > p) {
            const size_t start = has_space ? i : p;
            pieces.emplace_back(s.substr(start, run - start));
            i = run;
            continue;
        }
        // whitespace run (trailing): consume whole run
        if (cp_is_space(cp_at(s, i))) {
            size_t j = i;
            while (j < n && cp_is_space(cp_at(s, j)))
                j += cp_len(s, j);
            pieces.emplace_back(s.substr(i, j - i));
            i = j;
            continue;
        }
        // fallback: single codepoint
        const size_t l = cp_len(s, i);
        pieces.emplace_back(s.substr(i, l));
        i += l;
    }
}

}  // namespace

void IndexTtsTokenizer::build_specials() {
    specials_.clear();
    int64_t id = static_cast<int64_t>(tokens_.size());
    auto add = [&](const std::string& tok) { specials_[tok] = id++; };
    add("<|endoftext|>");
    add("<|startoftranscript|>");
    for (int i = 0; i < 99; ++i)
        add(std::string("<|") + kLangOrder[i] + "|>");
    for (const char* t : kAudioEvents)
        add(std::string("<|") + t + "|>");
    for (const char* t : kEmotions)
        add(std::string("<|") + t + "|>");
    for (const char* t : kTaskTokens)
        add(std::string("<|") + t + "|>");
    for (int i = 1; i <= 30; ++i)
        add("<|SPECIAL_TOKEN_" + std::to_string(i) + "|>");
    for (const char* t : kTtsVocal)
        add(std::string("<|") + t + "|>");
    for (int i = 1; i <= 13; ++i) {
        char buf[16];
        std::snprintf(buf, sizeof(buf), "TTS/SP%02d", i);
        add(std::string("<|") + buf + "|>");
    }
    for (int i = 0; i <= 1500; ++i) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "<|%.2f|>", i * 0.02);
        add(buf);
    }
}

bool IndexTtsTokenizer::load(const std::string& path, std::string* err) {
    std::ifstream f(path);
    if (!f) {
        if (err)
            *err = "tokenizer: cannot open " + path;
        return false;
    }
    rank_.clear();
    tokens_.clear();
    std::string line;
    int32_t max_id = -1;
    std::vector<std::pair<int32_t, std::string>> entries;
    while (std::getline(f, line)) {
        if (line.empty())
            continue;
        const size_t sp = line.find_last_of(' ');
        if (sp == std::string::npos || sp + 1 >= line.size())
            continue;
        const std::string b64 = line.substr(0, sp);
        const int32_t id = std::atoi(line.c_str() + sp + 1);
        std::string bytes;
        if (!b64_decode(b64, bytes))
            continue;
        entries.emplace_back(id, std::move(bytes));
        max_id = std::max(max_id, id);
    }
    if (entries.empty() || max_id < 0) {
        if (err)
            *err = "tokenizer: empty vocab " + path;
        return false;
    }
    tokens_.assign(static_cast<size_t>(max_id) + 1, std::string());
    for (auto& e : entries) {
        tokens_[static_cast<size_t>(e.first)] = std::move(e.second);
        rank_[tokens_[static_cast<size_t>(e.first)]] = e.first;
    }
    build_specials();
    loaded_ = true;
    return true;
}

int64_t IndexTtsTokenizer::special_id(const std::string& token) const {
    auto it = specials_.find(token);
    return it == specials_.end() ? -1 : it->second;
}

void IndexTtsTokenizer::bpe(const std::string& piece, std::vector<int64_t>& out) const {
    if (piece.empty())
        return;
    std::vector<std::string> parts;
    parts.reserve(piece.size());
    for (char c : piece)
        parts.emplace_back(1, c);
    while (parts.size() > 1) {
        int64_t best_rank = std::numeric_limits<int64_t>::max();
        size_t best_i = 0;
        bool found = false;
        for (size_t i = 0; i + 1 < parts.size(); ++i) {
            const std::string merged = parts[i] + parts[i + 1];
            auto it = rank_.find(merged);
            if (it != rank_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_i = i;
                found = true;
            }
        }
        if (!found)
            break;
        parts[best_i] += parts[best_i + 1];
        parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(best_i) + 1);
    }
    for (const auto& p : parts) {
        auto it = rank_.find(p);
        if (it != rank_.end())
            out.push_back(it->second);
    }
}

void IndexTtsTokenizer::encode_segment(const std::string& s, std::vector<int64_t>& out) const {
    std::vector<std::string> pieces;
    pre_tokenize(s, pieces);
    for (const auto& p : pieces)
        bpe(p, out);
}

void IndexTtsTokenizer::encode_plain(const std::string& text, std::vector<int64_t>& out) const {
    out.clear();
    encode_segment(text, out);
}

bool IndexTtsTokenizer::encode(const std::string& text, const std::string& lang,
                               std::vector<int64_t>& out, std::string* err) const {
    if (!loaded_) {
        if (err)
            *err = "tokenizer: not loaded";
        return false;
    }
    out.clear();
    const std::string full = "<|" + lang + "|> " + text;

    size_t i = 0;
    size_t seg_start = 0;
    auto flush = [&](size_t end) {
        if (end > seg_start)
            encode_segment(full.substr(seg_start, end - seg_start), out);
    };
    while (i < full.size()) {
        if (full[i] == '<') {
            const size_t gt = full.find("|>", i + 1);
            if (gt != std::string::npos) {
                const std::string cand = full.substr(i, gt + 2 - i);
                auto it = specials_.find(cand);
                if (it != specials_.end()) {
                    flush(i);
                    out.push_back(it->second);
                    i = gt + 2;
                    seg_start = i;
                    continue;
                }
            }
        }
        i += cp_len(full, i);
    }
    flush(full.size());
    return true;
}

}  // namespace indextts
}  // namespace tts
}  // namespace forge
