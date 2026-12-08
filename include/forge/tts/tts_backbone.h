#pragma once

// ============================================================================
// Shared backbone runtime for the TTS families.
//
// Every family in forge::tts drives a decoder-only LM the same way:
//
//   * load a GGUF checkpoint (tokenizer + weights) and stand up the engine
//     stack (Model -> InferenceContext -> arch-specific Engine);
//   * configure the KV cache for short TTS sequences and optionally capture
//     the single-token decode step into a CUDA graph;
//   * forward either token ids, or raw embedding rows for families that fuse
//     two channels per position (qwen3tts sums text + codec embeddings);
//   * read back the logits / hidden rows the family-level sampler needs.
//
// The family engines own their prompt layout, token <-> code mapping and audio
// decoder; everything above lives here so a new family only writes that glue.
// ============================================================================

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "forge/tensor.h"
#include "forge/tts/tts_types.h"

namespace forge {

class Model;
class Tokenizer;
class InferenceContext;

// How to stand up the backbone; families derive this from TtsRunConfig.
struct BackboneLoadOptions {
    int n_gpu_layers = 0;         // 0 = CPU, >= num_layers = all on GPU
    int threads = 0;              // 0 = context default
    int kv_max_seq_len = 4096;    // TTS utterances are short; cap the pool
    bool use_cuda_graph = false;  // capture the one-token decode step
    // LM head row window (0 rows = full vocab). A family that can only ever
    // sample a contiguous vocab slice sets this so the head never touches the
    // remaining rows; logits come back relative to `lm_head_start`.
    int lm_head_start = 0;
    int lm_head_rows = 0;
};

// Fills a BackboneLoadOptions from a run config's backbone section.
BackboneLoadOptions backbone_options_from(const BackboneConfig& cfg);

class TtsBackbone {
public:
    TtsBackbone();
    ~TtsBackbone();
    TtsBackbone(TtsBackbone&&) noexcept;
    TtsBackbone& operator=(TtsBackbone&&) noexcept;

    bool load(const std::string& model_path, const BackboneLoadOptions& opt,
              std::string* err = nullptr);
    bool loaded() const;

    Model& model();
    Tokenizer& tokenizer();
    InferenceContext& context();

    int vocab() const;
    int hidden() const;

    // Forwards `ids` starting at `start_pos`; copies the last logits row into
    // `logits` (host FP32, resized to the model vocab).
    bool forward_ids(const std::vector<int32_t>& ids, int64_t start_pos, std::vector<float>* logits,
                     std::string* err);

    // Forwards `n_rows` host embedding rows (row-major [n_rows, hidden]).
    // `logits` and `hidden_out` receive the last row; either may be null.
    bool forward_embeddings(const float* rows, int n_rows, int64_t start_pos,
                            std::vector<float>* logits, std::vector<float>* hidden_out,
                            std::string* err);

    // Rewinds KV state so the next utterance starts from position 0.
    void reset();

    // Copies row `row` of a [rows, n] tensor (CPU or CUDA, FP32/F16/BF16) to a
    // host FP32 buffer, staging through pinned memory when it lives on device.
    static bool read_row(const TensorPtr& table, int64_t row, int n, float* dst);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace forge
