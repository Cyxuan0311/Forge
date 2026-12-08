#include "forge/request_scheduler.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include "forge/engine.h"
#include "forge/engines/transformer_engine.h"
#include "forge/kv_cache.h"
#include "forge/kv_l3_backend.h"
#include "forge/kv_memory.h"
#include "forge/kv_policy.h"
#include "forge/logger.h"

#ifdef USE_CUDA
#    include <cuda_runtime.h>
#endif

namespace forge {

namespace {

// WP1 scheduling policy knobs. Both default OFF so the historical FIFO /
// unlimited-prefill behaviour stays byte-for-byte unchanged unless an operator
// explicitly opts in (roadmap section 0, principles 1/4). The public setters
// are the per-instance override; env is the process-wide default.
bool sched_lpm_from_env() {
    const char* v = std::getenv("FORGE_SCHED_LPM");
    if (!v || !*v)
        return false;
    const std::string s(v);
    return !(s == "0" || s == "off" || s == "false" || s == "no");
}

int sched_prefill_budget_from_env() {
    const char* v = std::getenv("FORGE_SCHED_PREFILL_BUDGET");
    if (!v || !*v)
        return 0;
    char* end = nullptr;
    const long long n = std::strtoll(v, &end, 10);
    if (end == v || n < 0 || n > INT_MAX)
        return 0;
    return static_cast<int>(n);
}

}  // namespace

// ---- Prompt hash (FNV-1a) ----

size_t RequestScheduler::hash_prompt(const std::vector<int32_t>& tokens) {
    // FNV-1a 64-bit hash
    size_t h = 14695981039346656037ULL;
    for (int32_t t : tokens) {
        h ^= static_cast<size_t>(t);
        h *= 1099511628211ULL;
    }
    return h;
}

// ---- Prefix cache: try to find a cached prompt ----

bool RequestScheduler::try_prefix_cache(GenerateRequest& req) {
    if (!prefix_cache_enabled_ || static_cast<int>(req.prompt_tokens.size()) < MIN_CACHE_PROMPT_LEN)
        return false;

    auto* engine = ctx_.engine();
    if (!engine)
        return false;

    KVMemory* memory = engine->kv_memory();
    if (!memory)
        return false;

    size_t h = hash_prompt(req.prompt_tokens);
    auto it = prompt_cache_.find(h);

    if (it != prompt_cache_.end() && it->second.valid) {
        auto& cached = it->second;

        // Verify the cached seq_id still has cells in the KV cache
        if (cached.seq_id >= 0 && memory->storage().seq_filled(0, cached.seq_id) >=
                                      static_cast<int>(cached.tokens.size())) {
            // Cache hit: zero-copy share prefix via seq_share
            memory->seq_share(cached.seq_id, req.request_id, 0,
                              static_cast<int64_t>(cached.tokens.size()));

            req.prefix_len = static_cast<int>(cached.tokens.size());
            req.prefix_seq_id = cached.seq_id;
            req.from_cache = true;
            req.current_pos = req.prefix_len;

            prefix_cache_hits_++;
            LOG_DEBUG("Prefix cache HIT: req=" + std::to_string(req.request_id) +
                      " prefix_len=" + std::to_string(req.prefix_len) +
                      " from seq=" + std::to_string(cached.seq_id));
            return true;
        } else {
            // Cached seq_id's KV has been evicted — invalidate
            cached.valid = false;
            LOG_DEBUG("Prefix cache EVICTED: seq=" + std::to_string(cached.seq_id));
        }
    }

    // Cache miss: register this prompt for future requests
    // The request will process the full prompt, and we'll register after forward completes
    req.prefix_len = 0;
    req.prefix_seq_id = -1;
    req.from_cache = false;

    prefix_cache_misses_++;
    return false;
}

// ---- Prefix cache: evict entry for a given seq_id ----

void RequestScheduler::evict_prefix_cache(int seq_id) {
    for (auto& [h, cached] : prompt_cache_) {
        if (cached.seq_id == seq_id) {
            cached.valid = false;
            LOG_DEBUG("Prefix cache evicted: seq=" + std::to_string(seq_id));
            break;
        }
    }
}

// ---- Prefix cache: preserve when the owning sequence finishes ----

void RequestScheduler::preserve_prefix_cache(int seq_id, int prompt_len) {
    auto* engine = ctx_.engine();
    if (!engine)
        return;

    KVMemory* memory = engine->kv_memory();
    if (!memory)
        return;

    // Find the cache entry owned by this seq_id
    for (auto& [h, cached] : prompt_cache_) {
        if (cached.seq_id == seq_id && cached.valid) {
            // Allocate a new persistent seq_id to hold the prefix KV cells
            int new_seq_id = next_request_id_++;
            memory->seq_share(seq_id, new_seq_id, 0, prompt_len);
            memory->seq_remove(seq_id, 0, prompt_len);

            // Update cache entry to point to the new persistent seq_id
            cached.seq_id = new_seq_id;
            LOG_DEBUG("Prefix cache PRESERVED: old_seq=" + std::to_string(seq_id) + " → new_seq=" +
                      std::to_string(new_seq_id) + " prefix_len=" + std::to_string(prompt_len));
            break;
        }
    }
}

// ---- Page-level prefix cache (paged mode) ----

bool RequestScheduler::try_prefix_cache_paged(GenerateRequest& req) {
    auto* engine = ctx_.engine();
    if (!engine || !prefix_cache_enabled_)
        return false;

    KVMemory* memory = engine->kv_memory();
    if (!memory || !memory->is_paged())
        return false;

    int prefix_len = 0;
    PrefixHitKind hit_kind = PrefixHitKind::Miss;
    prefix_len =
        prefix_cache_->try_lookup(req.prompt_tokens, req.request_id, memory->storage(), &hit_kind);
    if (prefix_len > 0 && hit_kind == PrefixHitKind::Host) {
        LOG_DEBUG("PrefixCache: HOST hit restored " + std::to_string(prefix_len) +
                  " tokens for req=" + std::to_string(req.request_id));
    }

    if (prefix_len > 0) {
        req.prefix_len = prefix_len;
        req.prefix_seq_id = -1;  // not used in paged mode; PrefixCache tracks internally
        req.from_cache = true;
        req.current_pos = prefix_len;
        memory->record_prefix_hit(prefix_len);
        return true;
    }

    req.prefix_len = 0;
    req.prefix_seq_id = -1;
    req.from_cache = false;
    return false;
}

void RequestScheduler::finish_request_paged(GenerateRequest& req) {
    auto* engine = ctx_.engine();
    if (!engine)
        return;

    KVMemory* memory = engine->kv_memory();
    if (!memory || !memory->is_paged())
        return;

    if (req.from_cache) {
        // Request used a cached prefix: release its prefix reference.
        // Suffix pages (beyond prefix) are released by release_seq_kv below.
        prefix_cache_->release_prefix(req.request_id, memory->storage());
    } else if (prefix_cache_enabled_ &&
               static_cast<int>(req.prompt_tokens.size()) >= MIN_CACHE_PROMPT_LEN) {
        // Request owns a new prefix: register it in the page-level cache.
        // register_prefix transfers prefix page ownership to a cache seq_id
        // and removes them from the request's page table.
        prefix_cache_->register_prefix(req.prompt_tokens, req.request_id, memory->storage());
    }

    // Evict LRU entries to keep cache bounded
    prefix_cache_->evict_lru(PrefixCache::DEFAULT_MAX_ENTRIES, memory->storage());
}

// ---- Constructor ----

namespace {
// Create the engine for a context that does not own one yet. Both constructors
// share this so the injected-context path never double-allocates a KV pool.
void ensure_engine(Model& model, InferenceContext& ctx) {
    if (ctx.engine())
        return;
    auto engine = EngineRegistry::instance().create(model.config().arch_type, model, ctx);
    if (!engine)
        return;
    // Match the engine's layer placement to the model's device. Without this
    // the engine's default gpu_layers_ = -1 maps every layer to CUDA while the
    // weights still live on CPU (CPU-loaded model), and the first forward hangs
    // on mixed-device ops (norm with a CPU weight pointer).
    if (auto* tfm_eng = dynamic_cast<TransformerEngine*>(engine.get())) {
        tfm_eng->set_gpu_layers(ctx.params().device == DeviceType::CUDA ? -1 : 0);
        // PyModel::create_context() pushes the context's KV dtype into the
        // engine explicitly. The scheduler's self-owned context used to skip
        // this, so it silently ran with the engine's default KV precision and
        // produced different logits than Generator on the same model.
        tfm_eng->set_kv_cache_dtype(ctx.kv_cache_dtype());
    }
    ctx.set_engine(std::move(engine));
}
}  // namespace

RequestScheduler::RequestScheduler(Model& model, int block_size, int max_num_seqs)
    : model_(model),
      owned_ctx_(std::make_unique<InferenceContext>(model)),
      ctx_(*owned_ctx_),
      max_num_seqs_(max_num_seqs),
      owned_prefix_cache_(std::make_unique<PrefixCache>()),
      prefix_cache_(owned_prefix_cache_.get()),
      owns_prefix_cache_(true) {
    (void)block_size;  // block_size no longer needed with engine KVCache

    // Honor FORGE_KV_STORAGE_MODE=paged (same env var as PyModel::create_context):
    // the scheduler builds its own InferenceContext, so the param cannot be set
    // through the Python create_context() path. Must happen before engine
    // creation, which sizes and allocates the KV storage. Only the OWNED context
    // may be mutated here; an injected context belongs to its caller.
    const char* storage_mode_env = std::getenv("FORGE_KV_STORAGE_MODE");
    if (storage_mode_env && std::string(storage_mode_env) == "paged") {
        ctx_.params_mut().kv_storage_mode = KVStorageMode::Paged;
    }

    ensure_engine(model_, ctx_);
    init_from_context();
}

RequestScheduler::RequestScheduler(Model& model, InferenceContext& ctx, int max_num_seqs,
                                   PrefixCache* shared_prefix_cache)
    : model_(model),
      owned_ctx_(nullptr),
      ctx_(ctx),
      max_num_seqs_(max_num_seqs),
      owned_prefix_cache_(shared_prefix_cache ? nullptr : std::make_unique<PrefixCache>()),
      prefix_cache_(shared_prefix_cache ? shared_prefix_cache : owned_prefix_cache_.get()),
      owns_prefix_cache_(shared_prefix_cache == nullptr) {
    // WP1 phase 0: reuse the caller's params / engine / KV pool verbatim. An
    // engine is created only when the caller handed us a bare context.
    // WP1 2b-3 / B.2: with a shared radix tree the serial and batched paths
    // share cached prefixes; ServerState owns it and outlives us.
    ensure_engine(model_, ctx_);
    init_from_context();
}

void RequestScheduler::init_from_context() {
    paged_mode_ = (ctx_.params().kv_storage_mode == KVStorageMode::Paged);

    // WP1 scheduling policy (opt-in, default OFF). Applied for BOTH a shared
    // and an owned radix tree -- unlike the KV residency knobs below, these are
    // scheduler-local and must not depend on who owns the tree.
    lpm_enabled_ = sched_lpm_from_env();
    prefill_step_budget_ = sched_prefill_budget_from_env();
    if (lpm_enabled_)
        LOG_INFO("RequestScheduler: LPM scheduling enabled (FORGE_SCHED_LPM)");
    if (prefill_step_budget_ > 0)
        LOG_INFO("RequestScheduler: prefill step budget = " + std::to_string(prefill_step_budget_) +
                 " tokens");

    // Hybrid architectures (lfm2 shortconv, qwen35/xing4/bailingmoe3 GDN/MLA
    // state) cannot answer prefix hits correctly: gate every cache path off.
    if (auto* engine = ctx_.engine()) {
        prefix_cache_enabled_ = engine->prefix_cache_supported();
        // M3: give the batch-decode CUDA Graph runner the scheduler's
        // concurrency ceiling so it can reserve all stable row buffers once.
        // Without this, every new bs destroys all cached graph execs and
        // re-captures them (continuous batching sweeps the whole bs range).
        if (auto* tfm = dynamic_cast<TransformerEngine*>(engine))
            tfm->set_batch_graph_rows_reserve(max_num_seqs_);
    }

    // Multi-level prefix residency knobs (paged mode only): the write policy
    // selects between write-back (backup on eviction), write-through (backup
    // at registration) and off (legacy hard eviction), and the host blob pool
    // budget bounds the swapper's prefix pool (0 = grow-only).
    //
    // B.2: when the radix tree is shared, ServerState has already applied all
    // of these from CommonArgs in load(); re-applying env defaults here would
    // silently override the server's CLI flags on the very same object (and on
    // the very same KVStorage for the L3 backend / pool budget).
    if (paged_mode_ && owns_prefix_cache_) {
        prefix_cache_->set_policy(kv_write_policy_from_env());
        prefix_cache_->set_async_backup(kv_async_backup_from_env());
        prefix_cache_->set_prefetch(kv_prefetch_from_env());
        prefix_cache_->set_restore_wait_ms(kv_restore_wait_ms_from_env());
        if (auto* engine = ctx_.engine()) {
            if (auto* memory = engine->kv_memory()) {
                memory->storage().set_prefix_pool_max_bytes(kv_host_pool_bytes_from_env());
                memory->storage().set_l3_backend(make_l3_backend_from_env());
            }
        }
    }
}

Sampler& RequestScheduler::sampler_for(int request_id, const SamplerConfig& cfg) {
    auto it = request_samplers_.find(request_id);
    if (it == request_samplers_.end())
        it = request_samplers_.emplace(request_id, std::make_unique<Sampler>(cfg)).first;
    return *it->second;
}

// ---- KV cache cleanup ----

void RequestScheduler::prefix_cache_flush() {
    if (!paged_mode_)
        return;
    if (auto* engine = ctx_.engine()) {
        if (auto* memory = engine->kv_memory())
            prefix_cache_->flush(memory->storage());
    }
}

void RequestScheduler::release_seq_kv(int seq_id, int prompt_len) {
    auto* engine = ctx_.engine();
    if (!engine)
        return;
    KVMemory* memory = engine->kv_memory();
    if (!memory)
        return;

    // Remove the sequence from all its KV cells
    if (prompt_len > 0) {
        memory->seq_remove(seq_id, 0, prompt_len);
    } else {
        // No position info: release all cells
        memory->release_sequence(seq_id);
    }

    // B.2: this is the single funnel for every request termination path
    // (finished / aborted / failed / reset()). Also drop the shared radix
    // node's reference: finish_request_paged() already did it for a normal
    // completion (so this is a no-op there), but the abort/error paths skip
    // it and would otherwise pin the node's ref_count forever, making its
    // pages unevictable for BOTH paths. release_prefix() is idempotent.
    // Then return the live seq id to the unified allocator. Contiguous ids
    // come from the local counter and are never registered with it.
    if (paged_mode_) {
        prefix_cache_->release_prefix(seq_id, memory->storage());
        memory->storage().reclaim_live_seq(seq_id);
    }
}

int RequestScheduler::submit(const std::vector<int32_t>& prompt_tokens, int max_new_tokens,
                             int eos_token_id, const SamplerConfig& sampler_cfg,
                             GenerateRequest::Callback callback) {
    SubmitOptions options;
    options.max_new_tokens = max_new_tokens;
    options.eos_token_id = eos_token_id;
    options.sampler_config = sampler_cfg;
    options.callback = std::move(callback);
    return submit(prompt_tokens, options);
}

int RequestScheduler::submit(const std::vector<int32_t>& prompt_tokens,
                             const SubmitOptions& options) {
    std::lock_guard<std::mutex> lock(mutex_);

    // B.2: paged request ids come from the KVStorage's unified seq allocator,
    // so they can never alias a server session seq or a radix cache-node seq.
    // Contiguous mode keeps its small local counter: its ids double as KVCache
    // sequence indices (ContiguousKVStorage rejects ids >= max_seqs()).
    int req_id;
    if (paged_mode_ && ctx_.engine() && ctx_.engine()->kv_memory()) {
        req_id = ctx_.engine()->kv_memory()->storage().acquire_live_seq();
    } else {
        req_id = next_request_id_++;
    }
    GenerateRequest req;
    req.request_id = req_id;
    req.prompt_tokens = prompt_tokens;
    req.max_new_tokens = options.max_new_tokens;
    req.eos_token_id = options.eos_token_id;
    req.sampler_config = options.sampler_config;
    req.stop_token_ids = options.stop_token_ids;
    req.abort_flag = options.abort_flag;
    req.callback = options.callback;
    req.input_embeddings = options.input_embeddings;
    req.status = SchedulerRequestStatus::Waiting;
    req.current_pos = 0;

    requests_[req_id] = std::move(req);
    waiting_queue_.push_back(req_id);

    // Each request owns its Sampler: token_history_ (repeat penalty) and the
    // RNG state must never be shared with another in-flight request.
    request_samplers_[req_id] = std::make_unique<Sampler>(options.sampler_config);

    // Multi-level KV: warm a host-resident prefix while this request waits for
    // its turn, so the lookup at prefill time is already a device hit.
    if (paged_mode_ && prefix_cache_enabled_) {
        if (auto* eng = ctx_.engine()) {
            if (auto* km = eng->kv_memory(); km && km->is_paged())
                prefix_cache_->prefetch_prefix(prompt_tokens, km->storage());
        }
    }

    LOG_DEBUG("RequestScheduler: submitted request " + std::to_string(req_id) + " with " +
              std::to_string(prompt_tokens.size()) + " prompt tokens");

    return req_id;
}

bool RequestScheduler::step() {
    std::lock_guard<std::mutex> lock(mutex_);

    // Roadmap 1.3: step latency is the metric a long prefill used to blow up.
    const auto step_start = std::chrono::steady_clock::now();

    schedule();

    // WP1 phase 1: honour per-request abort flags at the step boundary, before
    // any forward pass. Checking here (rather than after sampling) means an
    // aborted request never emits another token and never enters the batch.
    for (auto it = active_ids_.begin(); it != active_ids_.end();) {
        auto req_it = requests_.find(*it);
        if (req_it != requests_.end() && req_it->second.abort_flag &&
            req_it->second.abort_flag->load(std::memory_order_relaxed)) {
            const int rid = *it;
            req_it->second.status = SchedulerRequestStatus::Failed;
            req_it->second.finish_reason = "aborted";
            release_seq_kv(rid);
            request_samplers_.erase(rid);
            it = active_ids_.erase(it);
        } else {
            ++it;
        }
    }

    // Roadmap 1.1: under KV memory pressure, evict low-value active sequences'
    // pages to the host pool before building the batch. Evicted sequences sit
    // out this step; their pages are brought back before their next forward.
    const std::vector<int> suspended = try_swap_out();

    if (active_ids_.empty())
        return false;

    auto* engine = ctx_.engine();
    if (!engine)
        return false;

    KVMemory* memory = engine->kv_memory();

    // Build InferenceBatch from active requests
    InferenceBatch batch;
    std::vector<int> batch_rid;  // maps batch item index → request ID
    // Roadmap 1.3: per-item flag telling the sampling loop whether this item
    // produced logits. Intermediate prefill chunks do not, so they must not be
    // sampled (the engine zero-fills their logits row).
    std::vector<char> sample_flags;
    int step_prefill_tokens = 0;
    int step_decode_tokens = 0;

    // Effective prefill chunk size: <0 disables chunking (legacy whole-prompt
    // behaviour), 0 follows n_ubatch, >0 is an explicit override.
    const int configured_chunk = prefill_chunk_size_;
    const bool chunking_enabled = configured_chunk >= 0;
    int chunk = configured_chunk;
    if (chunk == 0)
        chunk = ctx_.params().n_ubatch;
    if (chunk <= 0)
        chunk = 256;

    for (int rid : active_ids_) {
        auto it = requests_.find(rid);
        if (it == requests_.end())
            continue;

        auto& req = it->second;
        if (req.status != SchedulerRequestStatus::Prefilling &&
            req.status != SchedulerRequestStatus::Decoding)
            continue;

        // Roadmap 1.1: sequences whose pages were just swapped out skip this
        // step — fetching them back would defeat the purpose of the eviction.
        if (std::find(suspended.begin(), suspended.end(), rid) != suspended.end())
            continue;

        // Bring any previously-evicted pages of this sequence back onto the
        // device before the forward pass reads them. Skipped under KVMem: the
        // pages the manager archived are marked evicted in the same pool, and
        // pulling them back here would silently un-archive them behind the
        // manager's back (its token index would still list them as archived, so a
        // later recall would double-restore).
        if (memory && memory->is_paged() && !memory->working_set())
            memory->storage().bring_back_seq(rid);

        InferenceBatchItem item;
        item.seq_id = rid;
        item.logits = true;

        if (req.status == SchedulerRequestStatus::Prefilling) {
            // WP1 2b-3 (R7): open the per-request prefill window on the first
            // prefill step. Using step_start (not the submit time) keeps the
            // queue wait out of prefill_ms, matching GenerationResult's
            // "prompt forward + first-token sample" semantic.
            if (!req.timing_started_) {
                req.prefill_start_ = step_start;
                req.timing_started_ = true;
            }

            // Prefix cache lookup happens once, on the first chunk.
            if (req.prefill_done == 0 && !req.from_cache) {
                if (paged_mode_)
                    try_prefix_cache_paged(req);
                else
                    try_prefix_cache(req);
            }

            const int prompt_len = static_cast<int>(req.prompt_tokens.size());
            if (prompt_len <= 0) {
                // Nothing to prefill; drop the request from this step.
                req.status = SchedulerRequestStatus::Failed;
                req.finish_reason = "empty_prompt";
                release_seq_kv(rid);
                continue;
            }

            // Tokens already covered by a prefix-cache hit need no forward pass.
            int begin = req.prefill_done;
            if (req.from_cache && req.prefix_len > begin)
                begin = req.prefix_len;
            if (begin > prompt_len)
                begin = prompt_len;
            // A fully-cached prompt (begin >= prompt_len) needs only a single
            // synthetic token to sample the first output below; it carries no
            // new embeddings to forward.
            const bool fully_cached = (begin >= prompt_len);

            int len = prompt_len - begin;
            if (chunking_enabled)
                len = std::min(len, chunk);

            if (len <= 0) {
                // Every token is already covered by the cached prefix — still
                // need one token to sample the first output.
                begin = prompt_len - 1;
                len = 1;
            }

            // WP1 scheduling: cap the TOTAL prompt tokens forwarded by this
            // step, summed over every prefilling request. Decoding requests
            // (one token each) are never throttled, so a running request keeps
            // producing tokens while a long prompt is admitted. Every prefilling
            // request still advances >= 1 token, which keeps the batch /
            // sample_flags indices aligned and prevents starvation. With the
            // default budget of 0 this branch is skipped entirely.
            if (prefill_step_budget_ > 0) {
                const int left = prefill_step_budget_ - step_prefill_tokens;
                len = std::max(1, std::min(len, left));
            }

            const bool last_chunk = (begin + len >= prompt_len);

            item.tokens.assign(req.prompt_tokens.begin() + begin,
                               req.prompt_tokens.begin() + begin + len);
            item.start_pos = begin;
            item.positions.resize(len);
            for (int j = 0; j < len; j++)
                item.positions[j] = static_cast<int64_t>(begin + j);

            // WP1 ②-a (multimodal / vision): if this request carries precomputed
            // embeddings, slice the [begin, begin+len) rows for THIS chunk. The
            // matrix is [prompt_len, H] and aligns 1:1 with prompt_tokens (the
            // server expanded the image placeholders into the same number of
            // rows in build_mm_embeddings), so chunked prefill advances through
            // both together. We attach it only when the chunk covers real prompt
            // tokens: a fully-cached prompt (fully_cached) samples from its
            // cached prefix with a synthetic token and carries no new embeddings,
            // and the decode phase never enters this branch.
            if (req.input_embeddings && !fully_cached && begin + len <= prompt_len) {
                item.embeddings =
                    std::make_shared<Tensor>(req.input_embeddings->slice(0, begin, begin + len));
            }

            // Only the final chunk yields a token; intermediate chunks just
            // advance the prompt cursor.
            item.logits = last_chunk;
            sample_flags.push_back(last_chunk ? 1 : 0);
            step_prefill_tokens += len;
            prefill_chunks_issued_++;
        } else {  // Decoding
            item.tokens = {req.output_tokens.back()};
            item.start_pos = req.current_pos;
            item.positions = {req.current_pos};
            item.logits = true;
            sample_flags.push_back(1);
            step_decode_tokens += 1;
        }

        batch.items.push_back(std::move(item));
        batch_rid.push_back(rid);
    }

    if (batch.empty())
        return false;

    // Batch forward pass
    TensorPtr logits_batch;
    try {
        logits_batch = engine->forward_batch(batch);
    } catch (const std::exception& e) {
        LOG_ERROR("forward_batch failed: " + std::string(e.what()));
        for (int rid : active_ids_) {
            auto it = requests_.find(rid);
            if (it != requests_.end()) {
                it->second.status = SchedulerRequestStatus::Failed;
                it->second.finish_reason = "error";
                release_seq_kv(rid);
            }
        }
        active_ids_.clear();
        return false;
    }

    // Sample per-sequence tokens and update state
    std::vector<int> still_active;

    // Bring logits to CPU if needed (already on CPU from forward_batch, but just in case)
    TensorPtr logits_cpu = logits_batch;
    if (logits_batch && logits_batch->device() == DeviceType::CUDA) {
        logits_cpu =
            std::make_shared<Tensor>(DataType::FP32, logits_batch->shape(), DeviceType::CPU);
        logits_cpu->copy_from(*logits_batch);
    }

    for (int i = 0; i < batch.size(); i++) {
        int rid = batch_rid[i];
        auto it = requests_.find(rid);
        if (it == requests_.end())
            continue;

        auto& req = it->second;

        // Roadmap 1.3: every chunk advanced the prompt cursor, including the
        // intermediate ones that carry no logits. Use the ABSOLUTE cursor
        // (start_pos + forwarded length), not a running sum: with a cached
        // prefix the first chunk starts at prefix_len, so a running sum would
        // drag `begin` back and re-forward the same tokens on the next chunk.
        // Without a cache hit start_pos == prefill_done, so this is identical
        // to the old += behaviour.
        if (req.status == SchedulerRequestStatus::Prefilling)
            req.prefill_done = static_cast<int>(batch.items[i].start_pos) +
                               static_cast<int>(batch.items[i].tokens.size());

        // Intermediate prefill chunks produced no logits (the engine zero-fills
        // their row), so they must not be sampled — they just stay active.
        if (!sample_flags[i]) {
            still_active.push_back(rid);
            continue;
        }

        // Extract this sequence's logits from batch result [n_seq, vocab_size]
        TensorPtr seq_logits;
        if (logits_cpu && logits_cpu->ndim() >= 2 &&
            static_cast<int>(logits_cpu->shape()[0]) == batch.size()) {
            int vocab_size = static_cast<int>(logits_cpu->shape()[1]);
            seq_logits = std::make_shared<Tensor>(
                DataType::FP32, std::vector<int64_t>{1, vocab_size}, DeviceType::CPU);
            const float* src = static_cast<const float*>(logits_cpu->data()) + i * vocab_size;
            std::memcpy(seq_logits->data(), src, vocab_size * sizeof(float));
        } else if (logits_cpu) {
            // Fallback: only last sequence's logits available
            if (i != batch.size() - 1) {
                still_active.push_back(rid);
                continue;
            }
            seq_logits = logits_cpu;
        } else {
            req.status = SchedulerRequestStatus::Failed;
            req.finish_reason = "error";
            release_seq_kv(rid);
            continue;
        }

        // Sample with a request-local Sampler (isolated history + RNG). The old
        // shared sampler_ leaked repeat_penalty token history across requests.
        Sampler& sampler = sampler_for(rid, req.sampler_config);
        int64_t sample_pos =
            batch.items[i].start_pos + static_cast<int64_t>(batch.items[i].tokens.size()) - 1;
        int token_id = sampler.sample(seq_logits, sample_pos);

        // Update request state
        req.output_tokens.push_back(token_id);
        req.num_generated++;

        if (req.status == SchedulerRequestStatus::Prefilling) {
            req.current_pos = static_cast<int>(req.prompt_tokens.size());
            req.status = SchedulerRequestStatus::Decoding;

            // WP1 2b-3 (R7): close the prefill window (it may span several
            // chunked steps) and open the decode window.
            const auto now = std::chrono::steady_clock::now();
            req.prefill_ms =
                std::chrono::duration<double, std::milli>(now - req.prefill_start_).count();
            req.decode_start_ = now;
            req.decode_started_ = true;

            // Register this prompt in the legacy prefix cache (contiguous mode only).
            // Paged mode registers on request finish via finish_request_paged().
            if (!paged_mode_ && prefix_cache_enabled_ && !req.from_cache &&
                static_cast<int>(req.prompt_tokens.size()) >= MIN_CACHE_PROMPT_LEN && memory) {
                size_t h = hash_prompt(req.prompt_tokens);
                // Only register if not already cached
                if (prompt_cache_.find(h) == prompt_cache_.end()) {
                    prompt_cache_[h] = {req.prompt_tokens, rid, true};
                    LOG_DEBUG("Prefix cache REGISTER: req=" + std::to_string(rid) +
                              " tokens=" + std::to_string(req.prompt_tokens.size()));
                }
            }
        } else {
            req.current_pos++;
        }

        if (req.callback) {
            req.callback(req.request_id, token_id, req.num_generated - 1, req.status);
        }

        // Same termination order as Generator::generate(): eos -> stop -> length.
        bool hit_stop = false;
        for (int stop_id : req.stop_token_ids) {
            if (token_id == stop_id) {
                hit_stop = true;
                break;
            }
        }

        if (req.eos_token_id >= 0 && token_id == req.eos_token_id) {
            req.status = SchedulerRequestStatus::Finished;
            req.finish_reason = "eos";
        } else if (hit_stop) {
            req.status = SchedulerRequestStatus::Finished;
            req.finish_reason = "stop";
        } else if (req.num_generated >= req.max_new_tokens) {
            req.status = SchedulerRequestStatus::Finished;
            req.finish_reason = "length";
        }

        if (req.status == SchedulerRequestStatus::Finished ||
            req.status == SchedulerRequestStatus::Failed) {
            // WP1 2b-3 (R7): close the decode window if it was ever opened.
            if (req.decode_started_) {
                const auto now = std::chrono::steady_clock::now();
                req.decode_ms =
                    std::chrono::duration<double, std::milli>(now - req.decode_start_).count();
            }

            // Handle prefix cache cleanup
            if (paged_mode_) {
                // Paged mode: page-level prefix cache handles register/release
                finish_request_paged(req);
            } else if (memory && req.from_cache && req.prefix_seq_id >= 0) {
                // Contiguous mode: request used a cached prefix — clean up its own cells
                // The prefix cells are still owned by prefix_seq_id (and possibly other sequences)
                // Remove only this request's cells beyond the prefix
                if (req.current_pos > req.prefix_len) {
                    memory->seq_remove(rid, req.prefix_len, req.current_pos);
                }
                // Remove this seq_id from prefix cells
                memory->seq_remove(rid, 0, req.prefix_len);
            } else if (memory) {
                // Contiguous mode: this request owns a prefix cache entry — preserve it
                preserve_prefix_cache(rid, static_cast<int>(req.prompt_tokens.size()));
            }

            release_seq_kv(rid);
            request_samplers_.erase(rid);
            continue;
        }

        still_active.push_back(rid);
    }

    active_ids_ = std::move(still_active);

    // Roadmap 1.3: publish this step's interleaving metrics. A step that ran
    // both prefill and decode work proves decode was not starved.
    last_step_prefill_tokens_ = step_prefill_tokens;
    last_step_decode_tokens_ = step_decode_tokens;
    if (step_prefill_tokens > 0 && step_decode_tokens > 0)
        interleaved_steps_++;

    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - step_start)
            .count();
    if (elapsed_ms > max_step_latency_ms_)
        max_step_latency_ms_ = elapsed_ms;

    // Roadmap 1.1: bring_back happens mid-step (before the forward pass), so
    // refresh the swap counters after the step completes.
    update_swap_stats();

    return true;
}

void RequestScheduler::schedule() {
    auto* engine = ctx_.engine();
    KVMemory* memory = engine ? engine->kv_memory() : nullptr;

    while (!waiting_queue_.empty() && static_cast<int>(active_ids_.size()) < max_num_seqs_) {
        // Check KV cache capacity: need at least some free slots.
        // If KV cache is not yet initialized (max_seq_len == 0), allow admission
        // since it will be initialized on first forward.
        bool has_capacity = true;
        if (memory && memory->max_seq_len() > 0) {
            int free_slots = memory->num_free_slots();
            if (free_slots <= 0)
                has_capacity = false;
        }

        if (!has_capacity)
            break;

        // WP1 LPM: pick the waiting request with the longest cached radix
        // prefix. B.2 made the tree SHARED across the serial and batched paths,
        // so prefixes registered by either path are visible here. Strict '>'
        // keeps FIFO for ties (and keeps requests that share no prefix from
        // starving each other). match_len() is a pure query: scheduling must
        // never perturb the tree's stats / refcounts / LRU order or create a
        // destination page table before the request is actually admitted.
        size_t pick = 0;
        if (lpm_enabled_ && paged_mode_ && prefix_cache_enabled_ && prefix_cache_ && memory) {
            const int page_size = memory->storage().page_size();
            if (page_size > 0) {
                int best = -1;
                for (size_t i = 0; i < waiting_queue_.size(); ++i) {
                    auto cand = requests_.find(waiting_queue_[i]);
                    if (cand == requests_.end() ||
                        cand->second.status != SchedulerRequestStatus::Waiting)
                        continue;
                    const int score =
                        prefix_cache_->match_len(cand->second.prompt_tokens, page_size);
                    if (score > best) {
                        best = score;
                        pick = i;
                    }
                }
            }
        }
        const int rid = waiting_queue_[pick];
        waiting_queue_.erase(waiting_queue_.begin() + static_cast<std::ptrdiff_t>(pick));

        auto it = requests_.find(rid);
        if (it == requests_.end())
            continue;

        it->second.status = SchedulerRequestStatus::Prefilling;
        active_ids_.push_back(rid);

        LOG_DEBUG("RequestScheduler: scheduled request " + std::to_string(rid));
    }
}

std::vector<GenerateRequest> RequestScheduler::get_finished() {
    std::lock_guard<std::mutex> lock(mutex_);

    std::vector<GenerateRequest> finished;
    std::vector<int> to_remove;

    for (auto& [rid, req] : requests_) {
        if (req.status == SchedulerRequestStatus::Finished ||
            req.status == SchedulerRequestStatus::Failed) {
            finished.push_back(std::move(req));
            to_remove.push_back(rid);
        }
    }

    for (int rid : to_remove) {
        requests_.erase(rid);
        request_samplers_.erase(rid);
    }

    return finished;
}

std::vector<GenerateRequest> RequestScheduler::get_all_requests() const {
    std::vector<GenerateRequest> result;
    for (const auto& [rid, req] : requests_) {
        result.push_back(req);
    }
    return result;
}

int RequestScheduler::num_active() const {
    return static_cast<int>(active_ids_.size());
}

int RequestScheduler::num_waiting() const {
    return static_cast<int>(waiting_queue_.size());
}

bool RequestScheduler::has_pending() const {
    return !active_ids_.empty() || !waiting_queue_.empty();
}

// =========================================================================
// Roadmap 1.1: KV host offload (swap)
// =========================================================================

std::vector<int> RequestScheduler::try_swap_out() {
    std::vector<int> suspended;

    auto* engine = ctx_.engine();
    if (!engine)
        return suspended;
    KVMemory* memory = engine->kv_memory();
    if (!memory || !memory->is_paged())
        return suspended;
    // KVMem owns seq 0's window: the working-set manager plans against that exact
    // slot layout and keeps its own token index, and its archive uses the *same*
    // KVBlockSwapper pool keyed by (layer, page_id). Swapping a tiered sequence
    // out would both invalidate the manager's view and collide in that pool. The
    // scheduler is not tier-aware, so refuse rather than corrupt. (Making the
    // scheduler tier-aware, or keying the archive pool separately, is the real
    // fix; this gate is the safe interim.)
    if (memory->working_set())
        return suspended;
    auto& storage = memory->storage();

    const int total_pages = storage.total_page_capacity();
    if (total_pages <= 0)
        return suspended;

    // Keep at least `kv_swap_watermark_` of the page capacity free on the
    // device. Watermark <= 0 disables proactive swap-out.
    const int min_free = static_cast<int>(kv_swap_watermark_ * total_pages);
    if (min_free <= 0)
        return suspended;

    // Evicting a page releases its device storage, so the "free" measure that
    // matters is the device footprint (referenced, non-evicted pages) against
    // total capacity.
    const int in_use = storage.num_device_pages_in_use();
    if (total_pages - in_use >= min_free)
        return suspended;

    // Victims are the active requests holding the fewest pages (cheapest to
    // move). They keep their KV state on the host pool and resume next step.
    std::vector<int> candidates;
    for (int rid : active_ids_) {
        auto it = requests_.find(rid);
        if (it == requests_.end())
            continue;
        const auto& req = it->second;
        if (req.status != SchedulerRequestStatus::Prefilling &&
            req.status != SchedulerRequestStatus::Decoding)
            continue;
        candidates.push_back(rid);
    }
    std::sort(candidates.begin(), candidates.end(),
              [&](int a, int b) { return storage.seq_num_pages(a) < storage.seq_num_pages(b); });

    for (int rid : candidates) {
        if (total_pages - storage.num_device_pages_in_use() >= min_free)
            break;
        if (storage.offload_seq(rid)) {
            suspended.push_back(rid);
            swap_events_++;
            LOG_DEBUG("RequestScheduler: swapped out request " + std::to_string(rid));
        }
    }

    update_swap_stats();
    return suspended;
}

void RequestScheduler::update_swap_stats() {
    auto* engine = ctx_.engine();
    if (!engine)
        return;
    KVMemory* memory = engine->kv_memory();
    if (!memory || !memory->is_paged())
        return;
    auto& storage = memory->storage();
    num_offloaded_pages_ = storage.num_offloaded_pages();
    num_brought_back_pages_ = storage.num_brought_back_pages();
}

int RequestScheduler::num_free_pages() const {
    const auto* engine = ctx_.engine();
    if (!engine)
        return 0;
    const KVMemory* memory = engine->kv_memory();
    if (!memory || !memory->is_paged())
        return 0;
    return memory->storage().num_free_pages();
}

int RequestScheduler::num_total_pages() const {
    const auto* engine = ctx_.engine();
    if (!engine)
        return 0;
    const KVMemory* memory = engine->kv_memory();
    if (!memory || !memory->is_paged())
        return 0;
    return memory->storage().total_page_capacity();
}

size_t RequestScheduler::host_pool_bytes() const {
    const auto* engine = ctx_.engine();
    if (!engine)
        return 0;
    const KVMemory* memory = engine->kv_memory();
    if (!memory || !memory->is_paged())
        return 0;
    return memory->storage().host_pool_bytes();
}

void RequestScheduler::abort(int request_id) {
    std::lock_guard<std::mutex> lock(mutex_);

    auto it = requests_.find(request_id);
    if (it == requests_.end())
        return;

    it->second.status = SchedulerRequestStatus::Failed;
    it->second.finish_reason = "aborted";
    release_seq_kv(request_id);
    request_samplers_.erase(request_id);

    active_ids_.erase(std::remove(active_ids_.begin(), active_ids_.end(), request_id),
                      active_ids_.end());
}

void RequestScheduler::reset() {
    std::lock_guard<std::mutex> lock(mutex_);

    for (auto& [rid, req] : requests_) {
        if (req.status != SchedulerRequestStatus::Finished &&
            req.status != SchedulerRequestStatus::Failed) {
            release_seq_kv(rid);
        }
    }

    requests_.clear();
    request_samplers_.clear();
    active_ids_.clear();
    waiting_queue_.clear();
    prompt_cache_.clear();
    // B.2: a shared radix tree belongs to ServerState. Clearing it here would
    // wipe the serial path's prefixes AND shut down its async worker (and the
    // old clear() also reset the cache-seq counter, reintroducing id aliasing).
    if (owns_prefix_cache_)
        prefix_cache_->clear();
    prefix_cache_hits_ = 0;
    prefix_cache_misses_ = 0;

    // Roadmap 1.3: clear the interleaving metrics too.
    last_step_prefill_tokens_ = 0;
    last_step_decode_tokens_ = 0;
    max_step_latency_ms_ = 0.0;
    interleaved_steps_ = 0;
    prefill_chunks_issued_ = 0;

    // Roadmap 1.1: clear the swap counters.
    swap_events_ = 0;
    num_offloaded_pages_ = 0;
    num_brought_back_pages_ = 0;
}

}  // namespace forge
