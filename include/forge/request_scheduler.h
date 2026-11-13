#pragma once

#include <atomic>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#include <chrono>

#include "context.h"
#include "model.h"
#include "prefix_cache.h"
#include "sampler.h"

namespace forge {

// Forward declaration: the scheduler path does not yet produce speculative
// decoding stats, but GenerateRequest carries a pointer so the batch result can
// forward them once the engine gains that capability (WP1 2b-3 / R7).
struct SpeculativeStats;

// Distinct from forge::RequestStatus in metrics.h (HTTP outcome): this is the
// scheduler's in-flight state. Both headers are included by forge-server, so
// the names must not collide. The Python binding keeps the name
// ``RequestStatus`` for API compatibility.
enum class SchedulerRequestStatus {
    Waiting,
    Prefilling,
    Decoding,
    Finished,
    Failed,
};

// Cached prompt entry for prefix caching via seq_cp zero-copy sharing.
struct CachedPrompt {
    std::vector<int32_t> tokens;  // the cached prompt tokens
    int seq_id = -1;              // seq_id owning the cached KV cells
    bool valid = false;
};

struct GenerateRequest {
    int request_id;
    std::vector<int32_t> prompt_tokens;
    int max_new_tokens = 256;
    int eos_token_id = -1;
    SamplerConfig sampler_config;

    // Per-request stop/abort contract (mirrors GenerationConfig). The abort
    // flag is owned by the caller and must outlive the request; the scheduler
    // checks it at step boundaries and never dereferences it outside step().
    std::vector<int32_t> stop_token_ids;
    const std::atomic<bool>* abort_flag = nullptr;

    // WP1 ②-a (multimodal / vision): precomputed [prompt_len, H] hidden states
    // that replace the token-embedding lookup during prefill (ForwardRequest::
    // from_embedding). Null = normal text path. chat_completion_batched() builds
    // this via the shared build_mm_embeddings() helper (text token embeddings
    // with the vision features spliced in). step() slices it per chunk into the
    // InferenceBatchItem fed to the engine. Only the prefill phase uses it; the
    // decode phase always runs from token ids, so this is ignored there.
    TensorPtr input_embeddings;

    SchedulerRequestStatus status = SchedulerRequestStatus::Waiting;
    std::vector<int32_t> output_tokens;
    int num_generated = 0;
    int current_pos = 0;
    std::string finish_reason;

    // Prefix cache fields
    int prefix_len = 0;       // number of tokens shared from cache (0 = no prefix hit)
    int prefix_seq_id = -1;   // seq_id of the cached prefix (-1 = no cache)
    bool from_cache = false;  // true if this request used a prefix cache hit

    // Roadmap 1.3 (chunked prefill): how many prompt tokens have already been
    // pushed through the model. Prefill advances in prefill_chunk_size slices so
    // a long prompt is interleaved with the decode steps of other requests
    // instead of monopolising one giant step.
    int prefill_done = 0;

    using Callback = std::function<void(int request_id, int32_t token_id, int step,
                                        SchedulerRequestStatus status)>;
    Callback callback;

    // Roadmap WP1 2b-3 (R7): per-request stage timing surfaced into the batched
    // ChatCompletionResult so prefill_ms / decode_ms are real. The batch path
    // previously reported prefill_ms = 0 and decode_ms = whole-request wall
    // clock. spec_stats is null: the scheduler path does no speculative decoding
    // yet, so it forwards whatever the engine provides (nothing today).
    double prefill_ms = 0.0;  // prompt forward + first-token sample
    double decode_ms = 0.0;   // decode loop, excludes prefill
    const SpeculativeStats* spec_stats = nullptr;
    std::chrono::steady_clock::time_point prefill_start_{};
    std::chrono::steady_clock::time_point decode_start_{};
    bool timing_started_ = false;  // entered the prefill window at least once
    bool decode_started_ = false;  // crossed into the decode window
};

// Everything a caller can configure for one submitted request. The legacy
// submit() overload stays source-compatible; the server (WP1 phase 2) can pass
// the full contract without another positional-argument explosion.
struct SubmitOptions {
    int max_new_tokens = 256;
    int eos_token_id = -1;
    SamplerConfig sampler_config;
    std::vector<int32_t> stop_token_ids;
    const std::atomic<bool>* abort_flag = nullptr;
    GenerateRequest::Callback callback;
    // WP1 ②-a: precomputed embeddings (see GenerateRequest::input_embeddings).
    // Null = normal text path; non-null engages the multimodal prefill path.
    TensorPtr input_embeddings;
};

class RequestScheduler {
public:
    // Legacy: owns its InferenceContext, engine and KV pool.
    explicit RequestScheduler(Model& model, int block_size = 16, int max_num_seqs = 4);

    // WP1 phase 0: attach to a caller-owned InferenceContext instead of
    // building a second engine / KV pool. The caller's params and engine are
    // never replaced; an engine is created only if the context has none yet.
    // `ctx` must outlive the scheduler.
    //
    // WP1 2b-3 / B.2: `shared_prefix_cache` lets the server hand us its single
    // radix tree, so prefixes registered on the serial path are visible to
    // batched requests and vice versa (both paths already share one KVStorage
    // and are serialized by ServerState::inference_mutex_). Pass nullptr for a
    // stand-alone scheduler (Python / tests), which then owns a private tree.
    // A non-null pointer must outlive the scheduler.
    RequestScheduler(Model& model, InferenceContext& ctx, int max_num_seqs = 4,
                     PrefixCache* shared_prefix_cache = nullptr);

    int submit(const std::vector<int32_t>& prompt_tokens, int max_new_tokens = 256,
               int eos_token_id = -1, const SamplerConfig& sampler_cfg = SamplerConfig{},
               GenerateRequest::Callback callback = nullptr);

    // Full per-request contract (stop tokens, abort flag, callback).
    int submit(const std::vector<int32_t>& prompt_tokens, const SubmitOptions& options);

    bool step();

    std::vector<GenerateRequest> get_finished();
    std::vector<GenerateRequest> get_all_requests() const;

    int num_active() const;
    int num_waiting() const;
    bool has_pending() const;

    void abort(int request_id);
    void reset();

    Model& model() { return model_; }
    InferenceContext& context() { return ctx_; }
    const InferenceContext& context() const { return ctx_; }

    // ---- Roadmap 1.3: chunked prefill / continuous batching ----
    //
    // A long prompt is split across several steps instead of being processed in
    // one step, so decode requests interleaved with it keep producing tokens at
    // a steady rate rather than waiting for the whole prompt.

    // Max prompt tokens one request may consume per step. 0 (default) follows
    // ContextParams::n_ubatch. Set to a negative value to disable chunking
    // (whole prompt per step — the pre-1.3 behaviour).
    void set_prefill_chunk_size(int n) { prefill_chunk_size_ = n; }
    int prefill_chunk_size() const { return prefill_chunk_size_; }

    // ---- WP1 scheduling policy (both OPT-IN, default OFF) ----
    // LPM: prefer the waiting request with the longest cached radix prefix, so
    // B.2's cross-path prefix sharing pays off. Ties keep FIFO order. Default
    // OFF preserves the historical FIFO behaviour bit-for-bit.
    void set_lpm_enabled(bool on) { lpm_enabled_ = on; }
    bool lpm_enabled() const { return lpm_enabled_; }

    // Max TOTAL prompt tokens forwarded by ONE step, summed over all prefilling
    // requests. Decoding requests (1 token each) are never throttled, and every
    // prefilling request still advances >= 1 token so no batch index is dropped
    // and nothing can starve. 0 (default) = unlimited / historical behaviour.
    void set_prefill_step_budget(int tokens) {
        prefill_step_budget_ = tokens > 0 ? tokens : 0;
    }
    int prefill_step_budget() const { return prefill_step_budget_; }

    // Per-step token accounting (last completed step).
    int last_step_prefill_tokens() const { return last_step_prefill_tokens_; }
    int last_step_decode_tokens() const { return last_step_decode_tokens_; }
    // Share of the last step's tokens that came from decode requests.
    double last_step_decode_ratio() const {
        const int total = last_step_prefill_tokens_ + last_step_decode_tokens_;
        return total > 0 ? static_cast<double>(last_step_decode_tokens_) / total : 0.0;
    }
    // Slowest step observed so far, in milliseconds. A long prompt that is
    // chunked keeps this flat; an unchunked one makes it spike.
    double max_step_latency_ms() const { return max_step_latency_ms_; }
    // Steps in which a decode token was produced while some other request was
    // still prefilling — the interleaving guarantee, counted directly.
    int interleaved_steps() const { return interleaved_steps_; }
    // Number of prefill chunks issued (grows >1 per request when chunking).
    int prefill_chunks_issued() const { return prefill_chunks_issued_; }

    // Prefix cache stats. In server wiring these read the SHARED radix tree, so
    // the dashboard sees one hit/miss stream for both serial and batched paths.
    int prefix_cache_hits() const {
        return paged_mode_ ? prefix_cache_->hits() : prefix_cache_hits_;
    }
    // Hits served by restoring pages from the host blob pool (paged mode only).
    int prefix_cache_host_hits() const {
        return paged_mode_ ? prefix_cache_->host_hits() : 0;
    }
    int prefix_cache_misses() const {
        return paged_mode_ ? prefix_cache_->misses() : prefix_cache_misses_;
    }
    // In-flight async backup/restore jobs (paged mode only). 0 means the worker
    // is idle; a non-zero value after operations settle indicates a leak.
    int prefix_cache_pending_jobs() const {
        return paged_mode_ ? prefix_cache_->pending_jobs() : 0;
    }
    // Block until the background backup/restore worker has drained all queued
    // jobs (async backup only; no-op for non-paged mode).
    void prefix_cache_flush();

    // ---- Roadmap 1.1: KV host offload (swap) ----
    //
    // When the paged KV pool is under pressure the scheduler evicts whole
    // sequences' pages to a pinned host pool (KVBlockSwapper) instead of
    // rejecting new work. Evicted sequences skip one step and are brought back
    // before their next forward pass. See PagedKVStorage::offload_seq.

    // Fraction of the total page capacity that must stay free before swap-out
    // triggers. 0 disables proactive swap-out (only exact exhaustion triggers);
    // the default 0.15 keeps headroom so evictions are rare and batched.
    void set_kv_swap_watermark(float w) { kv_swap_watermark_ = w; }
    float kv_swap_watermark() const { return kv_swap_watermark_; }

    // Swap activity (paged mode only).
    int swap_events() const { return swap_events_; }
    int num_offloaded_pages() const { return num_offloaded_pages_; }
    int num_brought_back_pages() const { return num_brought_back_pages_; }
    int num_free_pages() const;
    int num_total_pages() const;
    size_t host_pool_bytes() const;

private:
    // Shared tail of both constructors: read paged mode / engine capability and
    // apply the prefix-cache residency knobs. Never mutates ContextParams.
    void init_from_context();

    // Per-request sampler: token_history_ and RNG state must not be shared
    // between concurrent requests (repeat_penalty / seeded sampling).
    Sampler& sampler_for(int request_id, const SamplerConfig& cfg);

    void schedule();

    // Roadmap 1.1: evict low-value active sequences' pages to the host pool
    // when free pages fall below the watermark. Returns the rids whose pages
    // were evicted (they must skip this step's batch and be brought back later).
    std::vector<int> try_swap_out();
    void update_swap_stats();

    // Prefix cache helpers (contiguous mode: legacy prompt_cache_)
    static size_t hash_prompt(const std::vector<int32_t>& tokens);
    bool try_prefix_cache(GenerateRequest& req);
    void evict_prefix_cache(int seq_id);
    void preserve_prefix_cache(int seq_id, int prompt_len);

    // Prefix cache helpers (paged mode: page-level PrefixCache)
    bool try_prefix_cache_paged(GenerateRequest& req);
    void finish_request_paged(GenerateRequest& req);

    // Release a sequence's KV cache entries
    void release_seq_kv(int seq_id, int prompt_len = 0);

    Model& model_;
    // Owned by the legacy constructor only; the injected constructor leaves it
    // null and refers to the caller's context through ctx_.
    std::unique_ptr<InferenceContext> owned_ctx_;
    InferenceContext& ctx_;
    // One Sampler per request (never shared) so history/RNG cannot leak.
    std::unordered_map<int, std::unique_ptr<Sampler>> request_samplers_;

    // deque (was queue) so LPM can scan waiting candidates and erase the chosen
    // one; FIFO semantics are preserved when LPM is off (front/pop_front).
    std::deque<int> waiting_queue_;
    std::unordered_map<int, GenerateRequest> requests_;
    std::vector<int> active_ids_;
    // Contiguous-mode request ids double as KVCache sequence indices, so they
    // must stay below KVCache::max_seqs() (ContiguousKVStorage::seq_share
    // rejects larger ids). They also seed the legacy hash-map prefix cache's
    // persistent seqs. Paged mode does NOT use this counter: it draws request
    // ids from KVStorage::acquire_live_seq() (B.2), which is the only mode where
    // the server's serial path and this scheduler are active simultaneously.
    int next_request_id_ = 0;
    int max_num_seqs_ = 4;

    // Prefix cache: keyed by hash of prompt tokens (contiguous mode only)
    static constexpr int MIN_CACHE_PROMPT_LEN = 16;
    std::unordered_map<size_t, CachedPrompt> prompt_cache_;
    int prefix_cache_hits_ = 0;
    int prefix_cache_misses_ = 0;

    // Page-level radix prefix cache (paged mode only). B.2: in server wiring
    // this points at ServerState's single tree; a stand-alone scheduler owns a
    // private one. Both paths are serialized by ServerState::inference_mutex_.
    std::unique_ptr<PrefixCache> owned_prefix_cache_;
    PrefixCache* prefix_cache_ = nullptr;
    bool owns_prefix_cache_ = false;
    bool paged_mode_ = false;

    // False when the engine keeps per-sequence state outside the KV storage
    // (hybrid architectures): all prefix-cache lookup/register/prefetch paths
    // are gated off. See InferenceEngine::prefix_cache_supported().
    bool prefix_cache_enabled_ = true;

    // Roadmap 1.3: chunked prefill state and metrics.
    int prefill_chunk_size_ = 0;  // 0 => follow ContextParams::n_ubatch

    // WP1 scheduling policy. Both default OFF; FORGE_SCHED_LPM /
    // FORGE_SCHED_PREFILL_BUDGET seed them at construction (init_from_context).
    bool lpm_enabled_ = false;
    int prefill_step_budget_ = 0;  // 0 = unlimited

    int last_step_prefill_tokens_ = 0;
    int last_step_decode_tokens_ = 0;
    double max_step_latency_ms_ = 0.0;
    int interleaved_steps_ = 0;
    int prefill_chunks_issued_ = 0;

    // Roadmap 1.1: host offload (swap) state.
    float kv_swap_watermark_ = 0.15f;
    int swap_events_ = 0;
    int num_offloaded_pages_ = 0;
    int num_brought_back_pages_ = 0;

    mutable std::mutex mutex_;
};

}  // namespace forge
