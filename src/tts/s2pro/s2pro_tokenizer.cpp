#include "forge/tts/s2pro/s2pro_tokenizer.h"

#include <algorithm>
#include <fstream>
#include <limits>

#include "nlohmann/json.hpp"

namespace forge {
namespace tts {
namespace s2pro {

using json = nlohmann::json;

namespace {

const uint32_t* byte_to_cp_table() {
    static uint32_t table[256] = {};
    static bool initialized = false;
    if (!initialized) {
        initialized = true;
        for (int b = 0x21; b <= 0x7E; ++b)
            table[b] = (uint32_t)b;
        for (int b = 0xA1; b <= 0xAC; ++b)
            table[b] = (uint32_t)b;
        for (int b = 0xAE; b <= 0xFF; ++b)
            table[b] = (uint32_t)b;
        uint32_t extra = 0x0100;
        for (int b = 0x00; b <= 0x20; ++b)
            table[b] = extra++;
        for (int b = 0x7F; b <= 0xA0; ++b)
            table[b] = extra++;
        table[0xAD] = extra;
    }
    return table;
}

std::string cp_to_utf8(uint32_t cp) {
    std::string s;
    if (cp < 0x80)
        s += (char)cp;
    else if (cp < 0x800) {
        s += (char)(0xC0 | (cp >> 6));
        s += (char)(0x80 | (cp & 0x3F));
    } else {
        s += (char)(0xE0 | (cp >> 12));
        s += (char)(0x80 | ((cp >> 6) & 0x3F));
        s += (char)(0x80 | (cp & 0x3F));
    }
    return s;
}

std::string to_byte_level(const std::string& raw) {
    const uint32_t* tbl = byte_to_cp_table();
    std::string result;
    for (unsigned char b : raw)
        result += cp_to_utf8(tbl[b]);
    return result;
}

std::vector<std::string> utf8_chars(const std::string& text) {
    std::vector<std::string> chars;
    size_t i = 0;
    while (i < text.size()) {
        size_t len = 1;
        unsigned char c = (unsigned char)text[i];
        if ((c & 0xF8) == 0xF0)
            len = 4;
        else if ((c & 0xF0) == 0xE0)
            len = 3;
        else if ((c & 0xE0) == 0xC0)
            len = 2;
        if (i + len > text.size())
            len = 1;
        chars.push_back(text.substr(i, len));
        i += len;
    }
    return chars;
}

std::vector<std::string> split_on_specials(
    const std::string& text, const std::vector<std::pair<std::string, int32_t>>& specials,
    std::vector<int32_t>& special_ids) {
    struct Match {
        size_t pos, len;
        int32_t id;
    };
    std::vector<Match> matches;
    for (const auto& sp : specials) {
        size_t pos = 0;
        while ((pos = text.find(sp.first, pos)) != std::string::npos) {
            matches.push_back({pos, sp.first.size(), sp.second});
            pos += sp.first.size();
        }
    }
    std::sort(matches.begin(), matches.end(), [](const Match& a, const Match& b) {
        return a.pos < b.pos || (a.pos == b.pos && a.len > b.len);
    });
    std::vector<Match> filtered;
    size_t last_end = 0;
    for (const auto& m : matches) {
        if (m.pos >= last_end) {
            filtered.push_back(m);
            last_end = m.pos + m.len;
        }
    }
    std::vector<std::string> segments;
    special_ids.clear();
    size_t pos = 0;
    for (const auto& m : filtered) {
        if (m.pos > pos) {
            segments.push_back(text.substr(pos, m.pos - pos));
            special_ids.push_back(-1);
        }
        segments.push_back(text.substr(m.pos, m.len));
        special_ids.push_back(m.id);
        pos = m.pos + m.len;
    }
    if (pos < text.size()) {
        segments.push_back(text.substr(pos));
        special_ids.push_back(-1);
    }
    return segments;
}

std::vector<std::string> pre_tokenize(const std::string& text) {
    std::vector<std::string> words;
    std::string current;
    for (const auto& ch : utf8_chars(text)) {
        if (ch.size() == 1 && (ch[0] == ' ' || ch[0] == '\t' || ch[0] == '\n' || ch[0] == '\r')) {
            if (!current.empty()) {
                words.push_back(current);
                current.clear();
            }
            current = ch;
        } else
            current += ch;
    }
    if (!current.empty())
        words.push_back(current);
    return words;
}

}  // namespace

std::vector<int32_t> S2ProTokenizer::bpe_encode_word(const std::string& word) const {
    if (word.empty())
        return {};
    const std::string bl = to_byte_level(word);
    auto it = vocab_.find(bl);
    if (it != vocab_.end())
        return {it->second};
    std::vector<std::string> symbols = utf8_chars(bl);
    while (symbols.size() > 1) {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        size_t best_pos = std::string::npos;
        for (size_t i = 0; i + 1 < symbols.size(); ++i) {
            auto it2 = merge_rank_.find(symbols[i] + symbols[i + 1]);
            if (it2 != merge_rank_.end() && it2->second < best_rank) {
                best_rank = it2->second;
                best_pos = i;
            }
        }
        if (best_pos == std::string::npos)
            break;
        symbols[best_pos] += symbols[best_pos + 1];
        symbols.erase(symbols.begin() + (long)best_pos + 1);
    }
    std::vector<int32_t> ids;
    for (const auto& sym : symbols) {
        auto it2 = vocab_.find(sym);
        if (it2 != vocab_.end())
            ids.push_back(it2->second);
    }
    return ids;
}

bool S2ProTokenizer::load(const std::string& path, std::string* err) {
    std::ifstream f(path);
    if (!f.is_open()) {
        if (err)
            *err = "s2pro tokenizer: cannot open " + path;
        return false;
    }
    json j;
    try {
        f >> j;
    } catch (const std::exception& e) {
        if (err)
            *err = std::string("s2pro tokenizer: JSON error: ") + e.what();
        return false;
    }

    if (j.contains("added_tokens") && j["added_tokens"].is_array()) {
        for (const auto& tok : j["added_tokens"]) {
            std::string content = tok.value("content", "");
            int32_t id = tok.value("id", -1);
            if (!content.empty() && id >= 0) {
                vocab_[content] = id;
                if (tok.value("special", false))
                    special_tokens_.push_back({content, id});
            }
        }
    }
    if (j.contains("model") && j["model"].contains("vocab")) {
        for (auto it2 = j["model"]["vocab"].begin(); it2 != j["model"]["vocab"].end(); ++it2) {
            if (vocab_.find(it2.key()) == vocab_.end())
                vocab_[it2.key()] = it2.value().get<int32_t>();
        }
    }
    if (j.contains("model") && j["model"].contains("merges")) {
        int32_t rank = 0;
        for (const auto& m : j["model"]["merges"]) {
            if (m.is_string()) {
                std::string s = m.get<std::string>();
                size_t sp = s.find(' ');
                if (sp != std::string::npos)
                    merge_rank_[s.substr(0, sp) + s.substr(sp + 1)] = rank++;
            } else if (m.is_array() && m.size() >= 2) {
                merge_rank_[m[0].get<std::string>() + m[1].get<std::string>()] = rank++;
            }
        }
    }
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    config_.im_start_id = token_to_id("<|im_start|>");
    config_.im_end_id = token_to_id("<|im_end|>");
    config_.voice_id = token_to_id("<|voice|>");
    loaded_ = true;
    return true;
}

std::vector<int32_t> S2ProTokenizer::encode(const std::string& text) const {
    std::vector<int32_t> special_ids;
    auto segments = split_on_specials(text, special_tokens_, special_ids);
    std::vector<int32_t> ids;
    for (size_t i = 0; i < segments.size(); ++i) {
        if (special_ids[i] != -1)
            ids.push_back(special_ids[i]);
        else if (!segments[i].empty())
            for (const auto& word : pre_tokenize(segments[i])) {
                auto wids = bpe_encode_word(word);
                ids.insert(ids.end(), wids.begin(), wids.end());
            }
    }
    return ids;
}

int32_t S2ProTokenizer::token_to_id(const std::string& token) const {
    auto it = vocab_.find(token);
    return it == vocab_.end() ? -1 : it->second;
}

}  // namespace s2pro
}  // namespace tts
}  // namespace forge
