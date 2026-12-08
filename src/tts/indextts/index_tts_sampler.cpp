#include "forge/tts/indextts/index_tts_sampler.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <utility>

namespace forge {
namespace tts {
namespace indextts {

namespace {

constexpr float kNegInf = -std::numeric_limits<float>::infinity();

}  // namespace

IndexTtsSampler::IndexTtsSampler(const IndexTtsSamplerParams& params) : p_(params) {
    std::mt19937_64 rng(p_.seed);
    rng_state_ = rng();
}

float IndexTtsSampler::next_uniform() {
    // SplitMix64 finalizer on an LCG state — deterministic, uniform [0,1).
    rng_state_ += 0x9e3779b97f4a7c15ULL;
    uint64_t z = rng_state_;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return static_cast<float>(z >> 11) / (1ULL << 53);
}

void IndexTtsSampler::repetition_penalty(std::vector<float>& scores,
                                         const std::vector<int64_t>& history, float p) {
    if (p == 1.0f)
        return;
    // Dedupe: the reference gathers per-occurrence then scatters, so each
    // unique id is penalized exactly once even if it repeats in history.
    std::vector<char> seen(scores.size(), 0);
    for (int64_t id : history) {
        const size_t u = static_cast<size_t>(id);
        if (seen[u])
            continue;
        seen[u] = 1;
        float& s = scores[u];
        s = s < 0.0f ? s * p : s / p;
    }
}

void IndexTtsSampler::typical_filter(std::vector<float>& scores, float mass) {
    const int64_t n = static_cast<int64_t>(scores.size());
    // normalized log-probs + entropy
    float maxv = *std::max_element(scores.begin(), scores.end());
    float denom = 0.0f;
    std::vector<float> logp(n);
    for (int64_t i = 0; i < n; ++i) {
        logp[i] = scores[i] - maxv;
        denom += std::exp(logp[i]);
    }
    const float log_denom = std::log(denom);
    for (int64_t i = 0; i < n; ++i)
        logp[i] -= log_denom;
    float ent = 0.0f;
    std::vector<float> p(n);
    for (int64_t i = 0; i < n; ++i) {
        p[i] = std::exp(logp[i]);
        ent -= logp[i] * p[i];  // -sum(logp * p)
    }
    // shifted = |(-logp) - ent|; sort ascending by shifted
    std::vector<std::pair<float, int64_t>> shifted(n);
    for (int64_t i = 0; i < n; ++i)
        shifted[i] = {std::fabs(-logp[i] - ent), i};
    std::sort(shifted.begin(), shifted.end());
    // cumulative probs over the scores gathered in sorted order; the
    // threshold is sorted_scores[count] where count = #{cum < mass} — i.e.
    // the boundary token (first with cum >= mass) is KEPT, matching the
    // vendored TypicalLogitsWarper exactly.
    float cum = 0.0f;
    int64_t count = 0;
    for (int64_t j = 0; j < n; ++j) {
        cum += std::exp(scores[shifted[j].second] - maxv) / denom;
        if (cum < mass)
            ++count;
    }
    const float thr = shifted[static_cast<size_t>(std::min<int64_t>(count, n - 1))].first;
    for (int64_t i = 0; i < n; ++i) {
        const float sh = std::fabs(-logp[i] - ent);
        if (sh > thr)
            scores[i] = kNegInf;
    }
}

void IndexTtsSampler::temperature_warp(std::vector<float>& scores, float t) {
    if (t == 1.0f)
        return;
    for (auto& s : scores)
        s /= t;
}

void IndexTtsSampler::top_k_filter(std::vector<float>& scores, int k) {
    if (k <= 0)
        return;
    const int64_t n = static_cast<int64_t>(scores.size());
    k = std::min<int64_t>(k, n);
    // k-th largest value (ties kept: strict < comparison, matching
    // logits < topk(...)[..., -1, None])
    std::vector<float> copy(scores);
    std::nth_element(copy.begin(), copy.begin() + (k - 1), copy.end(), std::greater<float>());
    const float thr = copy[k - 1];
    for (auto& s : scores)
        if (s < thr)
            s = kNegInf;
}

void IndexTtsSampler::top_p_filter(std::vector<float>& scores, float p) {
    if (p >= 1.0f)
        return;
    const int64_t n = static_cast<int64_t>(scores.size());
    // softmax of the original scores
    float maxv = *std::max_element(scores.begin(), scores.end());
    float denom = 0.0f;
    for (auto s : scores)
        denom += std::exp(s - maxv);
    // ascending sort by value; remove tokens with cumulative prob <= 1-p,
    // keeping the last (highest-value) token
    std::vector<std::pair<float, int64_t>> sorted(n);
    for (int64_t i = 0; i < n; ++i)
        sorted[i] = {scores[i], i};
    std::sort(sorted.begin(), sorted.end());
    float cum = 0.0f;
    std::vector<char> remove(n, 0);
    for (int64_t j = 0; j < n; ++j) {
        cum += std::exp(sorted[j].first - maxv) / denom;
        remove[sorted[j].second] = cum <= (1.0f - p);
    }
    remove[sorted[n - 1].second] = 0;  // keep the last token
    for (int64_t i = 0; i < n; ++i)
        if (remove[i])
            scores[i] = kNegInf;
}

void IndexTtsSampler::softmax_inplace(std::vector<float>& scores) {
    float maxv = *std::max_element(scores.begin(), scores.end());
    float denom = 0.0f;
    for (auto& s : scores) {
        s = std::exp(s - maxv);
        denom += s;
    }
    for (auto& s : scores)
        s /= denom;
}

void IndexTtsSampler::apply_pipeline(std::vector<float>& scores,
                                     const std::vector<int64_t>& history) {
    repetition_penalty(scores, history, p_.repetition_penalty);
    if (p_.typical_sampling)
        typical_filter(scores, p_.typical_mass);
    if (p_.do_sample) {
        temperature_warp(scores, p_.temperature);
        top_k_filter(scores, p_.top_k);
        top_p_filter(scores, p_.top_p);
    }
    last_scores_ = scores;
    softmax_inplace(scores);
    last_probs_ = scores;
}

int64_t IndexTtsSampler::sample(const float* scores, int64_t vocab,
                                const std::vector<int64_t>& history) {
    std::vector<float> s(scores, scores + vocab);
    apply_pipeline(s, history);
    if (!p_.do_sample) {
        // greedy argmax, first maximal index
        int64_t best = 0;
        for (int64_t i = 1; i < vocab; ++i)
            if (s[i] > s[best])
                best = i;
        return best;
    }
    // multinomial over last_probs_: uniform -> CDF walk
    float u = next_uniform();
    float cum = 0.0f;
    for (int64_t i = 0; i < vocab; ++i) {
        cum += last_probs_[i];
        if (u <= cum)
            return i;
    }
    return vocab - 1;
}

}  // namespace indextts
}  // namespace tts
}  // namespace forge
