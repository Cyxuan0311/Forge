#pragma once

// ============================================================================
// IndexTTS GPT logits pipeline (sampling) — §TTS.
//
// Replicates the official generation stack exactly:
//   - processor order from the vendored transformers_generation_utils.py:
//     RepetitionPenalty -> InfNanRemove -> <custom list merged> -> do_sample
//     warpers appended after the merge. With typical_sampling enabled the
//     custom TypicalLogitsWarper therefore runs BEFORE temperature/top_k/top_p.
//     Final order: repetition_penalty -> typical -> /temperature -> top_k ->
//     top_p -> softmax -> multinomial | argmax.
//   - repetition penalty / temperature / top-k / top-p semantics are the
//     transformers==4.52.1 implementations (pinned upstream).
//   - typical filtering is the vendored indextts/utils/typical_sampling.py
//     (mass=0.9, min_tokens_to_keep=1).
//
// Single-sequence sampling; the multinomial draw uses an internal MT19937-64
// stream (deterministic for a given seed, but NOT bit-identical to
// torch.multinomial — golden validation therefore compares the probability
// distributions, not sampled ids).
// ============================================================================

#include <cstdint>
#include <vector>

namespace forge {
namespace tts {
namespace indextts {

struct IndexTtsSamplerParams {
    bool do_sample = true;
    float temperature = 0.8f;
    int top_k = 30;
    float top_p = 0.8f;
    float repetition_penalty = 10.0f;
    bool typical_sampling = false;
    float typical_mass = 0.9f;
    uint64_t seed = 1;
};

class IndexTtsSampler {
public:
    explicit IndexTtsSampler(const IndexTtsSamplerParams& params);

    // scores: logits of the last position, size vocab. history: all input ids
    // consumed so far (fake padding ids + start token + generated) — the ids
    // subject to repetition penalty.
    // Returns the selected token id. last_scores()/last_probs() are valid
    // after the call.
    int64_t sample(const float* scores, int64_t vocab,
                   const std::vector<int64_t>& history);

    // Applies the full logits pipeline in place (no selection); fills
    // last_scores()/last_probs(). Test hook.
    void apply_pipeline(std::vector<float>& scores,
                        const std::vector<int64_t>& history);

    const std::vector<float>& last_scores() const { return last_scores_; }
    const std::vector<float>& last_probs() const { return last_probs_; }

    // Individual stages (public for golden tests).
    static void repetition_penalty(std::vector<float>& scores,
                                   const std::vector<int64_t>& history, float p);
    static void typical_filter(std::vector<float>& scores, float mass);
    static void temperature_warp(std::vector<float>& scores, float t);
    static void top_k_filter(std::vector<float>& scores, int k);
    static void top_p_filter(std::vector<float>& scores, float p);
    static void softmax_inplace(std::vector<float>& scores);

private:
    float next_uniform();

    IndexTtsSamplerParams p_;
    std::vector<float> last_scores_;
    std::vector<float> last_probs_;
    uint64_t rng_state_;
};

}  // namespace indextts
}  // namespace tts
}  // namespace forge
