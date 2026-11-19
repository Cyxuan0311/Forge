#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace forge {
namespace tts {
namespace s2pro {

// HuggingFace tokenizer.json (Qwen3 BPE, byte-level) loader used by Fish Speech
// S2 Pro. This model has no tokenizer metadata in its GGUF, so the vocabulary
// is provided as an external file (--tokenizer).
struct S2ProTokenizerConfig {
    int32_t im_start_id = -1;
    int32_t im_end_id = -1;
    int32_t voice_id = -1;
    int32_t semantic_begin_id = 0;
    int32_t semantic_end_id = 0;
    int32_t num_codebooks = 10;
    int32_t codebook_size = 4096;
    int32_t vocab_size = 0;
};

class S2ProTokenizer {
public:
    bool load(const std::string& path, std::string* err = nullptr);
    std::vector<int32_t> encode(const std::string& text) const;
    int32_t token_to_id(const std::string& token) const;
    bool is_loaded() const { return loaded_; }
    const S2ProTokenizerConfig& config() const { return config_; }
    S2ProTokenizerConfig& config() { return config_; }

private:
    std::vector<int32_t> bpe_encode_word(const std::string& word) const;

    bool loaded_ = false;
    S2ProTokenizerConfig config_;
    std::unordered_map<std::string, int32_t> vocab_;
    std::unordered_map<std::string, int32_t> merge_rank_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_;
};

}  // namespace s2pro
}  // namespace tts
}  // namespace forge
