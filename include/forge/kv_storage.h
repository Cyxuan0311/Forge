#pragma once

// KVStorage: abstract interface for physical K/V data storage.
//
// Separates storage layout (contiguous vs paged) from the logical
// KVMemory layer (sequence management, slot allocation, prefix cache).
//
// Phase 2: ContiguousKVStorage (wraps existing KVCache).
// Phase 3: PagedKVStorage (dtype-aware page-based storage).

#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "kv_block_swapper.h"
#include "kv_cache.h"
#include "kv_l3_backend.h"
#include "tensor.h"

namespace forge {

// =========================================================================
// SeqIdAllocator — single source of truth for KVStorage sequence ids
// =========================================================================
//
// WP1 phase 2b-3 / B.2. Before this, four independent allocators each owned a
// hard-coded numeric range against the SAME KVStorage: server session working
// sets (0/1..), scheduler request ids (1000..), and the two radix trees'
// cache-node owners (1e9.. / 2e9..). PagedKVStorage keys its page tables by a
// plain int in an unordered_map with no upper bound, so after enough ids had
// been handed out those ranges silently overlapped (H2: dst_seq namespaces
// collide; H3: request_id / session ids eventually enter the cache range).
//
// This allocator has NO ranges. Every live consumer takes an id from one
// monotonic counter, so two simultaneously live sequences can never be equal.
// Live working-set ids are reclaimable (reused from a free list); radix
// cache-node ids are persistent and never reused while the storage lives.
class SeqIdAllocator {
public:
    // id 0 stays reserved for the legacy fixed working set (forge-cli and the
    // server's default session); the allocator never issues it.
    static constexpr int kReservedWorkingSetSeq = 0;

    // Reclaimable id for a live working set (session / in-flight request).
    int acquire_live() {
        std::lock_guard<std::mutex> lock(mu_);
        if (!free_live_.empty()) {
            int id = free_live_.back();
            free_live_.pop_back();
            live_.insert(id);
            return id;
        }
        int id = take_next_unlocked();
        live_.insert(id);
        return id;
    }

    // Non-reclaimable id for a radix cache-node owner (outlives the request
    // that registered it, so it must never be reused).
    int acquire_persistent() {
        std::lock_guard<std::mutex> lock(mu_);
        return take_next_unlocked();
    }

    // Return a live id so a later working set may reuse it. Persistent ids and
    // the reserved working set must never be passed here.
    void reclaim_live(int id) {
        if (id <= kReservedWorkingSetSeq)
            return;
        std::lock_guard<std::mutex> lock(mu_);
        if (live_.erase(id) == 0)
            return;  // not handed out (or already reclaimed)
        free_live_.push_back(id);
    }

    bool is_live(int id) const {
        std::lock_guard<std::mutex> lock(mu_);
        return live_.count(id) != 0;
    }
    int live_count() const {
        std::lock_guard<std::mutex> lock(mu_);
        return static_cast<int>(live_.size());
    }
    // Ids issued from the monotonic counter (diagnostics / H3 regression test).
    int64_t issued() const {
        std::lock_guard<std::mutex> lock(mu_);
        return next_ - 1;
    }

private:
    int take_next_unlocked() {
        if (next_ > kMaxId) {
            // Explicit failure beats silent aliasing: a stale id would corrupt
            // another sequence's KV pages with no error anywhere.
            throw std::runtime_error(
                "SeqIdAllocator: exhausted 32-bit sequence id space; restart "
                "the server to reclaim ids");
        }
        return static_cast<int>(next_++);
    }

    static constexpr int64_t kMaxId = 2147483646;  // INT32_MAX - 1
    mutable std::mutex mu_;
    int64_t next_ = 1;
    std::vector<int> free_live_;
    std::unordered_set<int> live_;
};

// =========================================================================
// KVStorage — abstract storage backend
// =========================================================================

class KVStorage {
public:
    virtual ~KVStorage() = default;

    // ---- Unified seq_id allocation (WP1 2b-3 / B.2) ----
    // Every sequence id used against this storage must be obtained here rather
    // than from a per-subsystem counter. `acquire_live_seq` is for short-lived
    // working sets (server sessions, in-flight scheduler requests) and must be
    // paired with `reclaim_live_seq`; `acquire_persistent_seq` is for radix
    // cache-node owners, which outlive the registering request and are never
    // reused. This removes the numeric-range assumption that H2/H3 relied on.
    int acquire_live_seq() { return seq_ids_.acquire_live(); }
    int acquire_persistent_seq() { return seq_ids_.acquire_persistent(); }
    void reclaim_live_seq(int id) { seq_ids_.reclaim_live(id); }
    bool is_live_seq(int id) const { return seq_ids_.is_live(id); }
    int live_seq_count() const { return seq_ids_.live_count(); }
    int64_t issued_seq_count() const { return seq_ids_.issued(); }

    // ---- Storage type ----
    virtual bool is_paged() const = 0;

    // ---- Initialization ----
    // Called by KVMemory during init_kv_cache(). For contiguous mode this is a no-op
    // (KVCache is already initialized by the engine). For paged mode, allocates pages.
    virtual bool init(int num_layers, const std::vector<int>& kv_dims, int max_seq_len,
                      DeviceType device, const KVCacheTypeConfig& kv_config, int page_size,
                      int max_num_seqs) = 0;

    // ---- Write ----
    // Legacy write (contiguous mode uses KVCache::update directly; this is a no-op).
    virtual bool write_kv(int layer, int64_t pos, int seq_len, const float* k_data,
                          const float* v_data) = 0;

    // Sequence-aware write (paged mode: writes into sequence's pages).
    virtual bool write_kv_seq(int layer, int seq_id, int64_t pos, int seq_len, const float* k_data,
                              const float* v_data) = 0;

    // ---- Read for attention ----
    // Returns FP32 key/value tensors for the given layer, covering all filled cells.
    virtual TensorPtr read_key(int layer) const = 0;
    virtual TensorPtr read_value(int layer) const = 0;
    virtual int filled(int layer) const = 0;

    // Per-sequence read (paged mode): gathers only the specified sequence's
    // KV data. Returns nullptr if not applicable (contiguous mode uses
    // read_key/read_value with masking instead).
    virtual TensorPtr read_key_seq(int layer, int seq_id) const {
        (void)layer;
        (void)seq_id;
        return nullptr;
    }
    virtual TensorPtr read_value_seq(int layer, int seq_id) const {
        (void)layer;
        (void)seq_id;
        return nullptr;
    }

    // ---- Sequence operations ----
    virtual int seq_filled(int layer, int seq_id) const = 0;
    // Force the sequence's logical length to `len` (shrinking only).
    //
    // write_kv_seq advances logical_len with max(), so it never shrinks on its
    // own. KVMem needs the opposite: its planner may decide this turn's window
    // is shorter than last turn's, and without a shrink the extra rows stay
    // visible to seq_filled() -- i.e. decode attends to stale, position-misaligned
    // KV left over from the previous turn's generation. KVMem cannot use
    // KVCache::rollback (contiguous-only), so it calls this instead.
    // Returns false if the sequence/layer is unknown or `len` exceeds the
    // current length (never grows).
    virtual bool seq_set_logical_len(int seq_id, int64_t len) { return false; }
    virtual bool seq_remove(int seq_id, int64_t p0, int64_t p1) = 0;
    virtual bool seq_share(int src_seq, int dst_seq, int64_t p0, int64_t p1) = 0;
    virtual bool seq_keep(int seq_id) = 0;
    virtual void release(int seq_id) = 0;

    // ---- Stats ----
    virtual int max_seq_len() const = 0;
    virtual int num_layers() const = 0;
    virtual size_t nbytes() const = 0;
    virtual size_t active_bytes() const = 0;
    virtual int num_free_slots() const = 0;
    virtual int page_size() const = 0;
    virtual int num_free_pages() const = 0;
    // SWA ring: number of slots in the layer's fixed-size ring page table, or 0
    // for the legacy absolute-indexed table. Contiguous storages have no page
    // table at all, so the default is 0. Overridden by PagedKVStorage.
    virtual int ring_pages(int layer) const {
        (void)layer;
        return 0;
    }

    // ---- Roadmap 1.1: host offload (swap) ----
    // Evict/bring back a single page between primary memory and the host swap
    // pool. Eviction releases the page's primary-memory storage; the page id
    // remains reserved and its data is restored by bring_back(). Both are
    // no-ops returning false on storages without swap support (contiguous).
    virtual bool offload_to_host(int layer, int page_id) {
        (void)layer;
        (void)page_id;
        return false;
    }
    virtual bool bring_back(int layer, int page_id) {
        (void)layer;
        (void)page_id;
        return false;
    }
    // Whole-sequence helpers used by the scheduler when it preempts a request.
    virtual bool offload_seq(int seq_id) {
        (void)seq_id;
        return false;
    }
    virtual bool bring_back_seq(int seq_id) {
        (void)seq_id;
        return false;
    }
    virtual int seq_num_pages(int seq_id) const {
        (void)seq_id;
        return 0;
    }
    virtual int num_offloaded_pages() const { return 0; }
    virtual int num_brought_back_pages() const { return 0; }
    virtual size_t host_pool_bytes() const { return 0; }
    virtual int total_page_capacity() const { return 0; }
    // Pages referenced by sequences and present in primary memory (evicted
    // pages are off the device and therefore not counted).
    virtual int num_device_pages_in_use() const { return 0; }

    // ---- Multi-level prefix cache: node-seg backup/restore blobs ----
    // The radix tree backs up a node's page-aligned seg [p0, p1) into a
    // dedicated prefix blob pool (separate from the request-swap pool), then
    // releases the device pages. blob_keys is indexed [layer][page-in-range];
    // on backup, entries < 0 allocate a fresh blob id and are written back,
    // entries >= 0 overwrite that blob in place (re-backup after restore).
    // blob keys are (layer, monotonic id) — never reused, so a stale id can
    // never alias a live blob.
    //
    // Both sides are all-or-nothing from the caller's perspective: on failure
    // the node stays device-resident (backup) or the destination sequence's
    // page table may be partially populated and must be released (restore).
    virtual bool backup_prefix_pages(int seq_id, int64_t p0, int64_t p1,
                                     std::vector<std::vector<int32_t>>* blob_keys) {
        (void)seq_id;
        (void)p0;
        (void)p1;
        (void)blob_keys;
        return false;
    }
    // Copy blobs back into the page range [p0, p0 + n) of `seq_id`, appending
    // freshly allocated device pages as needed (n = blob_keys[layer].size()).
    // Restored pages are marked fully filled; row mirrors below p0*page_size
    // are considered intact.
    virtual bool restore_prefix_pages(int seq_id, int64_t p0,
                                      const std::vector<std::vector<int32_t>>& blob_keys) {
        (void)seq_id;
        (void)p0;
        (void)blob_keys;
        return false;
    }
    // Drop one blob from the prefix pool (the tree drops a node's blobs when
    // the node leaves the host tier). False when the blob does not exist.
    virtual bool drop_prefix_blob(int layer, int32_t blob_id) {
        (void)layer;
        (void)blob_id;
        return false;
    }
    // Prefix pool usage / LRU head / budget (0 = grow-only).
    virtual size_t prefix_pool_bytes() const { return 0; }
    virtual bool prefix_pool_lru_oldest(int* layer, int32_t* blob_id) const {
        (void)layer;
        (void)blob_id;
        return false;
    }
    virtual void set_prefix_pool_max_bytes(size_t bytes) { (void)bytes; }
    // Current byte budget of the prefix pool (0 = grow-only, no cap).
    virtual size_t prefix_pool_max_bytes() const { return 0; }

    // ---- Phase 3: L3 tier behind the host pool ----
    //
    // The L3 backend is owned by the caller and shared; nullptr means "host
    // pool only" (a spilled blob is simply dropped, as in Phase 1/2).
    virtual void set_l3_backend(std::shared_ptr<KVStorageBackend> backend) { (void)backend; }
    virtual KVStorageBackend* l3_backend() const { return nullptr; }
    virtual bool l3_enabled() const { return false; }
    // Move the given blobs ([layer][page]) from the host pool down to L3,
    // dropping the pool copies. The blob ids stay valid, so a later restore
    // fetches them back up. False when L3 is off or the write fails.
    virtual bool spill_prefix_blobs(const std::vector<std::vector<int32_t>>& blob_keys) {
        (void)blob_keys;
        return false;
    }

    // ---- Underlying KVCache (nullptr for paged mode) ----
    virtual KVCache* cache() = 0;
    virtual const KVCache* cache() const = 0;

    // ---- KVMem tiered window (no-ops on storages without window support) ----
    // All layers Full-policy => windowing can archive pages uniformly.
    virtual bool kvmem_supported() const { return false; }
    // Cap the GPU page pool at `tokens` per sequence (0 = uncapped). Must be
    // called before init()/resize_to_budget() to take effect.
    virtual void set_pool_token_cap(int tokens) { (void)tokens; }
    // Tokens visible to attention for (seq, layer). Equals logical_len when the
    // window is inactive (kvmem disabled / not yet activated).
    virtual int64_t seq_window_len(int seq_id, int layer) const {
        (void)seq_id;
        (void)layer;
        return -1;
    }
    // Per-sequence window ops used by KVWorkingSetManager. Token counts are
    // the page's filled rows; -1 signals an invalid op.
    //
    // Every op below no-ops until windowing is armed for the sequence, because
    // they erase/insert in the middle of page_ids and would corrupt an ordinary
    // paged request. attach_working_set() is the only thing that arms it, and
    // only a manager that owns the slot layout should call it.
    virtual void attach_working_set(int seq_id, bool active) { (void)seq_id; (void)active; }
    virtual int64_t seq_window_archive_page(int seq_id, int layer, int idx) {
        (void)seq_id;
        (void)layer;
        (void)idx;
        return -1;
    }
    virtual int64_t seq_window_drop_page(int seq_id, int layer, int idx) {
        (void)seq_id;
        (void)layer;
        (void)idx;
        return -1;
    }
    virtual int64_t seq_window_restore_page(int seq_id, int layer, int archive_idx,
                                            int insert_idx) {
        (void)seq_id;
        (void)layer;
        (void)archive_idx;
        (void)insert_idx;
        return -1;
    }

    // ---- Mean-K (semantic) recall support ----
    // Archive a window page AND return its dequantized per-token Mean-K (length
    // kv_dim), averaged over the page's tokens. Returns the tokens moved, or <0 on
    // error. Default: unsupported (non-paged storage). PagedKVStorage overrides.
    virtual int64_t seq_window_archive_page_mean_k(int seq_id, int layer, int idx,
                                                  int kv_dim, std::vector<float>* mean_k) {
        (void)seq_id;
        (void)layer;
        (void)idx;
        (void)kv_dim;
        (void)mean_k;
        return -1;
    }
    // Compute a query Mean-K from the currently resident window KV (averaged over
    // tokens and layers). Returns false when unsupported. PagedKVStorage overrides.
    virtual bool get_window_mean_k(int seq_id, int kv_dim, std::vector<float>* out) {
        (void)seq_id;
        (void)kv_dim;
        (void)out;
        return false;
    }
    virtual int64_t seq_window_tokens(int seq_id, int layer) const {
        (void)seq_id;
        (void)layer;
        return -1;
    }
    virtual int64_t seq_archived_tokens(int seq_id, int layer) const {
        (void)seq_id;
        (void)layer;
        return -1;
    }
    virtual int seq_archived_count(int seq_id, int layer) const {
        (void)seq_id;
        (void)layer;
        return -1;
    }
    // Accessor for the archived page ids (chronological) — used by the manager
    // to drive retrieval. Returns false when windowing is inactive.
    virtual bool seq_archived_page_ids(int seq_id, int layer,
                                       std::vector<int32_t>* out) const {
        (void)seq_id;
        (void)layer;
        (void)out;
        return false;
    }

    // ---- Reset (clear all sequences, return pages to free list) ----
    virtual void reset() = 0;

    // ---- Roadmap 2.2: defragmentation (contiguous mode only) ----
    // No-op for paged storage (pages are recycled via free lists, no holes).
    virtual void defrag() {}
    virtual void defrag_if_needed() {}

    // ---- Paged CUDA accessors (Phase 4) ----
    // These default to nullptr/false for non-paged or CPU-backed storage.
    // PagedKVStorage on CUDA overrides them to expose the per-layer device
    // page pointer tables and a staging buffer for the per-sequence page table.
    virtual DeviceType device() const { return DeviceType::CPU; }
    virtual bool is_cuda() const { return false; }
    virtual void* const* d_key_page_ptrs(int layer) const { return nullptr; }
    virtual void* const* d_value_page_ptrs(int layer) const { return nullptr; }
    // Uploads the host page_ids for (layer, seq_id) to a device staging buffer
    // and returns the device pointer. Returns nullptr if not applicable.
    virtual const int32_t* upload_seq_page_table(int layer, int seq_id) { return nullptr; }
    // Device-side row mirror read (Phase 4-B): returns FP32 K/V views covering
    // rows [0, logical_len) of (layer, seq_id) directly on the CUDA device,
    // serving CPU-backed paged storage that feeds CUDA attention. Avoids the
    // per-call host materialization + full-window H2D copy in the caller.
    // Returns false when unsupported; callers fall back to read_key_seq /
    // read_value_seq plus an explicit device copy.
    virtual bool read_window_cuda(int /*layer*/, int /*seq_id*/, TensorPtr* /*k_out*/,
                                  TensorPtr* /*v_out*/) {
        return false;
    }
    // CUDA-backed pool window read: gathers rows [0, logical_len) of
    // (layer, seq_id) through the page table into fresh contiguous FP32
    // tensors (FP32 pages copy D2D; F16/Q8_0 pages dequantize on device). Serves
    // materialized attention paths (attention sinks / FP32 softmax) that a
    // CUDA paged storage otherwise cannot answer — read_key* return null by
    // design. Other dtype pools return false and the caller fails loud.
    virtual bool read_window_device(int /*layer*/, int /*seq_id*/, TensorPtr* /*k_out*/,
                                    TensorPtr* /*v_out*/) {
        return false;
    }
    // Host-side row mirror read (Phase 4-D): the CPU twin of read_window_cuda.
    // Returns persistent FP32 host views covering rows [0, logical_len) of
    // (layer, seq_id) for a CPU-backed pool that feeds CPU attention, so the
    // caller no longer re-materializes the whole window every step. Returns
    // false when unsupported; callers fall back to read_key_seq /
    // read_value_seq.
    virtual bool read_window_host(int /*layer*/, int /*seq_id*/, TensorPtr* /*k_out*/,
                                  TensorPtr* /*v_out*/) {
        return false;
    }
    // Phase 4-C: deferred device row writes for CPU-backed paged pools serving
    // CUDA decode. enqueue stashes one single-row K/V write: it advances the
    // sequence's logical_len (so attention sees the row this step, exactly as
    // the synchronous path would), records the device row as pending, and
    // kicks off an async D2H into pinned staging — the page write itself
    // happens at flush time. Until then read_window_cuda serves the row from
    // the pending device tensors, never from the unflushed page cell. Returns
    // false when unsupported (caller falls back to the synchronous write path).
    virtual bool enqueue_device_row_write(int /*layer*/, int /*seq_id*/, int64_t /*pos*/,
                                          const TensorPtr& /*k*/, const TensorPtr& /*v*/) {
        return false;
    }
    // Flush all pending device row writes into their pages (one device sync
    // for the whole step). Engines that enqueue MUST call this at the end of
    // every forward pass; sequence-structure ops (seq_remove/seq_share/
    // seq_keep/release/reset) are only legal once the queue is empty, which
    // the end-of-forward flush guarantees.
    virtual void flush_pending_writes() {}
    // Opt-in gate: only engines that guarantee a flush after every forward may
    // enable deferral (a queue that never drains silently loses rows).
    virtual void set_defer_device_writes(bool /*on*/) {}
    virtual KVCacheDType kv_type_k() const { return KVCacheDType::FP32; }
    virtual KVCacheDType kv_type_v() const { return KVCacheDType::FP32; }
    // Per-layer KV dim (num_kv_heads * head_dim). Empty for backends that do not
    // expose it. Used by KVMem to size the Mean-K embedding; PagedKVStorage
    // overrides with the geometry passed to init().
    virtual std::vector<int> kv_dims() const { return {}; }

    // Phase 6: per-layer page pool max sizes (for SWA pool isolation verification).
    // Returns empty vector for non-paged storage; PagedKVStorage overrides.
    virtual std::vector<int> layer_pool_max_pages() const { return {}; }

protected:
    // Owned by every storage backend; all KV-producing paths draw seq ids here.
    SeqIdAllocator seq_ids_;
};

// =========================================================================
// ContiguousKVStorage — wraps existing KVCache
// =========================================================================

class ContiguousKVStorage : public KVStorage {
public:
    explicit ContiguousKVStorage(KVCache& cache);

    bool is_paged() const override { return false; }

    bool init(int num_layers, const std::vector<int>& kv_dims, int max_seq_len, DeviceType device,
              const KVCacheTypeConfig& kv_config, int page_size, int max_num_seqs) override;

    bool write_kv(int layer, int64_t pos, int seq_len, const float* k_data,
                  const float* v_data) override;

    bool write_kv_seq(int layer, int seq_id, int64_t pos, int seq_len, const float* k_data,
                      const float* v_data) override;

    TensorPtr read_key(int layer) const override;
    TensorPtr read_value(int layer) const override;
    int filled(int layer) const override;

    int seq_filled(int layer, int seq_id) const override;
    bool seq_remove(int seq_id, int64_t p0, int64_t p1) override;
    bool seq_share(int src_seq, int dst_seq, int64_t p0, int64_t p1) override;
    bool seq_keep(int seq_id) override;
    void release(int seq_id) override;

    // Roadmap 2.2: defragmentation passthrough + automatic trigger.
    void defrag() override;
    void defrag_if_needed() override;

    int max_seq_len() const override;
    int num_layers() const override;
    size_t nbytes() const override;
    size_t active_bytes() const override;
    int num_free_slots() const override;
    int page_size() const override { return 0; }
    int num_free_pages() const override { return 0; }

    KVCache* cache() override { return &cache_; }
    const KVCache* cache() const override { return &cache_; }

    void reset() override { cache_.reset(); }

private:
    KVCache& cache_;
};

// =========================================================================
// PagedKVStorage — dtype-aware page-based storage (Phase 3)
// =========================================================================

struct KVPage {
    KVCacheStorage key;      // dtype-aware per-page K storage
    KVCacheStorage value;    // dtype-aware per-page V storage
    uint32_t filled = 0;     // how many tokens are filled in this page
    uint32_t ref_count = 0;  // number of sequences referencing this page
    // Roadmap 1.1: true while the page's data lives in the host swap pool
    // (KVBlockSwapper) instead of the device/primary memory. The page_id stays
    // reserved and the sequence page tables keep pointing at it; the data is
    // restored by bring_back() before any read.
    bool evicted = false;
};

struct SequencePageTable {
    std::vector<int32_t> page_ids;  // page IDs for this sequence (per-layer)
    int64_t logical_len = 0;        // total logical length
    int filled_in_last = 0;         // filled slots in the last page

    // ---- KVMem tiered window ----
    // When window_active is true, page_ids holds ONLY the resident window pages
    // (compact, chronological) and logical_len counts window tokens. Pages
    // evicted to the host swap pool (or dropped) are recorded in archived_pages
    // (chronological). Attention/write/table-upload paths need no changes: they
    // already index page_ids from position 0.
    // KVMem window archive record. An archived page's data lives ONLY in the
    // host swap pool under a stable negative `swap_key` -- never on device
    // (the physical page was released to the free list at archive time).
    // page_ids[slot] is -1 while the page is archived; recall allocates a
    // fresh physical page and copies the host blob into its slab slice.
    struct ArchivedPage {
        int32_t page_id;   // physical page that held the data at archive time
        int32_t swap_key;  // negative KVBlockSwapper key of the host copy
        int32_t tokens;    // filled rows at archive time
        int32_t row_bytes; // K row bytes at archive time (Mean-K dequant)
    };
    bool window_active = false;
    std::vector<ArchivedPage> archived_pages;

    // Phase 2-D: persistent per-(seq, layer) device mirror of page_ids.
    // upload_seq_page_table syncs only the appended pages on the hot path
    // (decode grows the table one page at a time), so per-token H2D traffic
    // is O(new pages) instead of O(total pages). A prefix-changing operation
    // (seq_remove/seq_share) sets d_dirty to force a full re-upload.
    // Memory is owned by PagedKVStorage and freed on release()/reset()/dtor.
    int32_t* d_mirror = nullptr;  // CUDA: persistent device page-id array
    int d_cap = 0;                // allocated capacity (in int32 elements)
    int d_synced = 0;             // number of elements already on the device
    bool d_dirty = true;          // true => next upload must rewrite [0, n)

    // Phase 4-B: persistent per-(seq, layer) device mirror of the sequence's
    // K/V rows (FP32 tensors on CUDA). Only populated for CPU-backed pools
    // serving CUDA attention (read_window_cuda). Holds rows
    // [0, cuda_mirror_synced); every write at position p truncates
    // cuda_mirror_synced to p, so a mirror read only ever uploads the appended
    // tail instead of materializing the whole window on the host. Purely an
    // accelerator: presence or absence never changes what attention computes.
    TensorPtr cuda_key_mirror = nullptr;  // [cuda_mirror_rows, kv_dim] FP32 CUDA
    TensorPtr cuda_value_mirror = nullptr;
    int64_t cuda_mirror_rows = 0;    // allocated rows (grow-only, amortized 2x)
    int64_t cuda_mirror_synced = 0;  // rows [0, synced) are valid on the device

    // Phase 4-D: the same mirror on the host, for CPU-backed pools serving CPU
    // attention (read_window_host). Without it every attention call on a
    // non-offloaded layer re-dequantizes the whole window into two freshly
    // allocated tensors -- O(context) host work per layer per decode step,
    // which is what kept paged decode ~20% behind the contiguous cache at long
    // context. Holds rows [0, host_mirror_synced); invalidated by exactly the
    // same write-side hooks as the CUDA mirror.
    TensorPtr host_key_mirror = nullptr;  // [host_mirror_rows, kv_dim] FP32 CPU
    TensorPtr host_value_mirror = nullptr;
    int64_t host_mirror_rows = 0;    // allocated rows (grow-only, amortized 2x)
    int64_t host_mirror_synced = 0;  // rows [0, synced) are valid on the host

    // Phase 4-C: the deferred decode row that is visible via logical_len but
    // has not landed in its page yet (page write happens at flush time).
    // read_window_cuda serves it from these kept-alive device tensors (D2D
    // into the mirror) — a page re-upload would read the unflushed cell. The
    // flush clears this once the row is in its page.
    int64_t pending_pos = -1;
    TensorPtr pending_k_dev = nullptr;
    TensorPtr pending_v_dev = nullptr;

    // Phase 4-B: host staging for dequantizing one page span of quantized rows
    // before its H2D upload (FP32 pages memcpy straight from the page buffer).
    std::vector<float> mirror_stage_;
};

// Phase 6: per-layer page pool metadata.
// Each layer has its own free list and max_pages, so SWA layers can have
// a smaller pool (window_size/page_size) than Full layers (max_seq_len/page_size).
struct LayerPoolInfo {
    std::vector<int> free_page_ids;
    std::unordered_set<int> free_page_set;
    int max_pages = 0;
    KVLayerPolicy policy = KVLayerPolicy::Full;
    int window_size = 0;  // for SlidingWindow policy
    // SWA ring: when >0 the layer's page table is a fixed-size ring of
    // `ring_pages` entries (slot = abs_page % ring_pages). Set only for CUDA
    // SWA layers when FORGE_SWA_RING is enabled; 0 = legacy absolute indexing.
    int ring_pages = 0;
};

class PagedKVStorage : public KVStorage {
public:
    PagedKVStorage();
    ~PagedKVStorage();

    // ---- KVStorage interface ----
    bool is_paged() const override { return true; }

    bool init(int num_layers, const std::vector<int>& kv_dims, int max_seq_len, DeviceType device,
              const KVCacheTypeConfig& kv_config, int page_size, int max_num_seqs) override;

    bool write_kv(int layer, int64_t pos, int seq_len, const float* k_data,
                  const float* v_data) override;
    bool write_kv_seq(int layer, int seq_id, int64_t pos, int seq_len, const float* k_data,
                      const float* v_data) override;

    TensorPtr read_key(int layer) const override;
    TensorPtr read_value(int layer) const override;
    int filled(int layer) const override;
    TensorPtr read_key_seq(int layer, int seq_id) const override;
    TensorPtr read_value_seq(int layer, int seq_id) const override;

    int seq_filled(int layer, int seq_id) const override;
    bool seq_set_logical_len(int seq_id, int64_t len) override;
    bool seq_remove(int seq_id, int64_t p0, int64_t p1) override;
    bool seq_share(int src_seq, int dst_seq, int64_t p0, int64_t p1) override;
    bool seq_keep(int seq_id) override;
    void release(int seq_id) override;

    int max_seq_len() const override { return max_seq_len_; }
    int num_layers() const override { return num_layers_; }
    size_t nbytes() const override;
    size_t active_bytes() const override;
    int num_free_slots() const override;
    int page_size() const override { return page_size_; }
    int num_free_pages() const override;

    // ---- Roadmap 1.1: host offload (swap) ----
    bool offload_to_host(int layer, int page_id) override;
    bool bring_back(int layer, int page_id) override;
    bool offload_seq(int seq_id) override;
    bool bring_back_seq(int seq_id) override;
    int seq_num_pages(int seq_id) const override;
    int num_device_pages_in_use() const override;

    // Swap statistics and host-pool usage (for the scheduler's metrics).
    int num_offloaded_pages() const { return offloaded_pages_; }
    int num_brought_back_pages() const { return brought_back_pages_; }
    size_t host_pool_bytes() const;
    // Total page capacity across all per-layer pools.
    int total_page_capacity() const;

    // ---- Multi-level prefix cache: node-seg backup/restore blobs ----
    bool backup_prefix_pages(int seq_id, int64_t p0, int64_t p1,
                             std::vector<std::vector<int32_t>>* blob_keys) override;
    bool restore_prefix_pages(int seq_id, int64_t p0,
                              const std::vector<std::vector<int32_t>>& blob_keys) override;
    bool drop_prefix_blob(int layer, int32_t blob_id) override;
    size_t prefix_pool_bytes() const override;
    bool prefix_pool_lru_oldest(int* layer, int32_t* blob_id) const override;
    void set_prefix_pool_max_bytes(size_t bytes) override;
    size_t prefix_pool_max_bytes() const override { return prefix_swapper_.max_bytes(); }

    // ---- Phase 3: L3 tier ----
    void set_l3_backend(std::shared_ptr<KVStorageBackend> backend) override {
        l3_ = std::move(backend);
    }
    KVStorageBackend* l3_backend() const override { return l3_.get(); }
    bool l3_enabled() const override { return l3_ != nullptr; }
    bool spill_prefix_blobs(const std::vector<std::vector<int32_t>>& blob_keys) override;

    // ---- KVMem tiered window ----
    bool kvmem_supported() const override;
    void set_pool_token_cap(int tokens) override { pool_cap_tokens_ = tokens; }
    int64_t seq_window_len(int seq_id, int layer) const override;
    void attach_working_set(int seq_id, bool active) override;
    int64_t seq_window_archive_page(int seq_id, int layer, int idx) override;
    int64_t seq_window_drop_page(int seq_id, int layer, int idx) override;
    int64_t seq_window_restore_page(int seq_id, int layer, int archive_idx,
                                    int insert_idx) override;
    int64_t seq_window_archive_page_mean_k(int seq_id, int layer, int idx, int kv_dim,
                                          std::vector<float>* mean_k) override;
    bool get_window_mean_k(int seq_id, int kv_dim, std::vector<float>* out) override;
    int64_t seq_window_tokens(int seq_id, int layer) const override;
    int64_t seq_archived_tokens(int seq_id, int layer) const override;
    int seq_archived_count(int seq_id, int layer) const override;
    bool seq_archived_page_ids(int seq_id, int layer, std::vector<int32_t>* out) const override;

    // Tokens the page pool can hold at most. The pool is fully allocated at
    // init time (NOT lazily), so max_pages_ * page_size_ is real reserved
    // capacity — used to reject over-long prompts up front with a clear error
    // instead of running the prefill and dying (partially) when the pool runs
    // dry — vLLM's `if prompt_len >= max_model_len: error` behaviour.
    int max_pool_tokens() const { return max_pages_ * page_size_; }

    // Free pages in the Full-attention pools (pools sized == max_pages_). Every
    // Full layer appends the same pages for a sequence, so the MIN free count
    // across those pools is the binding admission constraint; SWA pools recycle
    // a fixed window and never bind. 0 when no pools are initialized.
    int free_pages_full() const;

    // vLLM-style post-profile re-sizing. Re-queries the device memory budget
    // and grows the page pools to match (never shrinks). Safe to call after
    // warmup's reset: the pool is empty and no sequence tables are live.
    // No-op when the derived budget does not exceed the current capacity.
    bool resize_to_budget();

    // Lock-free internals (mutex_ must be held by the caller).
    bool offload_to_host_unlocked(int layer, int page_id);
    bool bring_back_unlocked(int layer, int page_id);
    // KVMem window archive internals (mutex_ held):
    // - alloc_archived_key_unlocked: hands out the next negative swap key.
    // - archive_page_to_host_unlocked: copies the page's KV bytes into the
    //   host swap pool under `swap_key` (re-keying an existing host copy when
    //   the page is already evicted) WITHOUT releasing the device slab slice.
    //   The caller frees the physical page afterwards.
    // - restore_archived_page_unlocked: allocates a fresh physical page and
    //   copies the archived host blob into its existing slab slice in place
    //   (never cudaMalloc), then drops the host copy.
    int32_t alloc_archived_key_unlocked() { return next_archived_key_--; }
    bool archive_page_to_host_unlocked(int layer, int page_id, int32_t swap_key);
    bool restore_archived_page_unlocked(int layer, int32_t swap_key, int* out_page_id);
    void refresh_cuda_ptr_tables_unlocked(int layer);
    bool backup_prefix_pages_unlocked(int seq_id, int64_t p0, int64_t p1,
                                      std::vector<std::vector<int32_t>>* blob_keys);
    bool restore_prefix_pages_unlocked(int seq_id, int64_t p0,
                                       const std::vector<std::vector<int32_t>>& blob_keys);
    // Make sure blob (layer, blob_id) is present in the prefix pool, pulling it
    // back up from L3 when the host copy was spilled. False when it is nowhere.
    bool ensure_prefix_blob_unlocked(int layer, int32_t blob_id, size_t k_bytes, size_t v_bytes);
    // Demote the coldest prefix blobs to L3 until `need` bytes fit in the pool.
    // False when L3 is off (or refuses) and the room cannot be made.
    bool spill_prefix_pool_unlocked(size_t need);

    KVCache* cache() override { return nullptr; }
    const KVCache* cache() const override { return nullptr; }

    void reset() override;

    // ---- Paged-specific accessors ----
    int max_num_seqs() const { return max_num_seqs_; }
    DeviceType device() const override { return device_; }
    bool is_cuda() const override { return device_ == DeviceType::CUDA; }
    const KVCacheTypeConfig& kv_config() const { return kv_config_; }
    KVCacheDType kv_type_k() const override { return kv_config_.type_k; }
    KVCacheDType kv_type_v() const override { return kv_config_.type_v; }
    std::vector<int> kv_dims() const override { return kv_dims_; }

    // Phase 6: per-layer page pool max sizes
    std::vector<int> layer_pool_max_pages() const override;

    // SWA ring: returns the ring size (in pages) for `layer`, or 0 when the
    // layer is not a ring/SWA layer (legacy absolute page table). Gated behind
    // FORGE_SWA_RING at init time; see kv_storage.cpp.
    int ring_pages(int layer) const override;

    // Phase 6: configure per-layer policies and pool sizes.
    // SWA layers get max_pages = window_size/page_size; Full layers get
    // max_pages = max_seq_len/page_size. Must be called BEFORE init() or
    // init() will auto-derive from kv_dims (all Full).
    void set_layer_policies(const std::vector<KVLayerPolicy>& policies, int swa_window);

    // ---- Paged CUDA accessors (Phase 4) ----
    // d_key_page_ptrs(layer) returns the device array of K page base pointers
    // for the given layer (max_pages_ entries). Only valid when is_cuda().
    void* const* d_key_page_ptrs(int layer) const override;
    void* const* d_value_page_ptrs(int layer) const override;
    const int32_t* upload_seq_page_table(int layer, int seq_id) override;
    bool read_window_cuda(int layer, int seq_id, TensorPtr* k_out, TensorPtr* v_out) override;
    bool read_window_device(int layer, int seq_id, TensorPtr* k_out, TensorPtr* v_out) override;
    bool read_window_host(int layer, int seq_id, TensorPtr* k_out, TensorPtr* v_out) override;
    bool enqueue_device_row_write(int layer, int seq_id, int64_t pos, const TensorPtr& k,
                                  const TensorPtr& v) override;
    void flush_pending_writes() override;
    void set_defer_device_writes(bool on) override { defer_device_writes_ = on; }

    // ---- CUDA Graph decode path: write_kv_seq split into bookkeeping phases.
    // A captured graph replays only the device scatter; the host bookkeeping
    // write_kv_seq normally runs alongside it must then be driven around
    // cudaGraphLaunch by the caller:
    //   prepare_decode_write: capacity, mirror invalidation, archived-page
    //       restore, page-table mirror upload. Call BEFORE the replay.
    //   commit_decode_write:  per-page filled cursor + logical_len advance.
    //       Call AFTER the replay (rows land when the graph executes).
    // Both are idempotent and together reproduce write_kv_seq's host effects.
    bool prepare_decode_write(int layer, int seq_id, int64_t pos, int n_tokens = 1);
    void commit_decode_write(int layer, int seq_id, int64_t pos, int n_tokens = 1);

private:
    int alloc_page(int layer);
    void free_page(int layer, int page_id);
    bool ensure_seq_capacity(int seq_id, int layer, int needed_slots);
    // Lock-free split of write_kv_seq's host bookkeeping (mutex_ held).
    bool prepare_decode_write_unlocked(int layer, int seq_id, int64_t pos, int n_tokens);
    void commit_decode_write_unlocked(int layer, int seq_id, int64_t pos, int n_tokens);
    void init_seq(int seq_id);
    // Lock-free inner implementation of upload_seq_page_table.
    // Caller must hold mutex_.
    const int32_t* upload_seq_page_table_unlocked(int layer, int seq_id);
    // Phase 6: max page count for a given layer's pool.
    int layer_max_pages(int layer) const;
    // Allocate every layer's page pool + free list + CUDA pointer tables from
    // the layer_pools_[l].max_pages values. Shared by init() and
    // resize_to_budget(); caller must hold mutex_.
    bool allocate_page_pools_locked();

    int num_layers_ = 0;
    std::vector<int> kv_dims_;  // per-layer kv_dim
    int max_seq_len_ = 0;
    int page_size_ = 16;  // tokens per page
    int max_num_seqs_ = 32;
    int max_pages_ = 0;  // max across layers (for log/CUDA sizing)
    // KVMem: cap on GPU-resident tokens per sequence (0 = uncapped). Applied in
    // init()/resize_to_budget() on top of the device-budget-derived page_cap.
    int pool_cap_tokens_ = 0;
    DeviceType device_ = DeviceType::CPU;
    KVCacheTypeConfig kv_config_;

    // ---- Roadmap 1.1: host swap pool and counters ----
    KVBlockSwapper swapper_;
    int offloaded_pages_ = 0;
    int brought_back_pages_ = 0;
    // KVMem archived-page swap keys: monotonically decreasing negative ids so
    // they never collide with physical page ids (>= 0). Deliberately NOT reset
    // by reset() — like next_prefix_blob_id_, a key that was handed out must
    // never be handed out again (stale host copies in the pool must stay
    // unreachable through fresh allocations).
    int32_t next_archived_key_ = -1;

    // ---- Multi-level prefix cache: dedicated prefix blob pool ----
    // Independent from swapper_ (request-swap pool) so the two LRU domains and
    // budgets never interfere. Blob keys are (layer, next_prefix_blob_id_++).
    // The counter is deliberately NOT reset by reset(): a tree that survives a
    // storage reset must not see its blob ids reallocated to other data.
    KVBlockSwapper prefix_swapper_;
    int32_t next_prefix_blob_id_ = 0;
    // Phase 3: optional third tier behind the prefix pool. Spilled blobs live
    // here under key (layer << 32) | blob_id while the pool copy is dropped.
    std::shared_ptr<KVStorageBackend> l3_;
    int l3_spills_ = 0;   // blobs moved down to L3
    int l3_fetches_ = 0;  // blobs pulled back up from L3

    // Pages: layer_pages_[layer][page_id] -> KVPage
    std::vector<std::vector<KVPage>> layer_pages_;
    // Phase 6: per-layer page pools (replaces global free_page_ids_/free_page_set_).
    // layer_pools_[l] holds layer l's free list, max_pages, and policy.
    std::vector<LayerPoolInfo> layer_pools_;

    // Per-sequence page tables: seq_tables_[seq_id][layer] -> SequencePageTable
    std::unordered_map<int, std::vector<SequencePageTable>> seq_tables_;

    // Sequences whose window tracking is armed (a KVWorkingSetManager is
    // attached). Arming is sticky across reset()/release(): those clear table
    // content, but the manager stays attached and re-plans every turn, so a
    // table lazily re-created by the next write must come back window-active --
    // otherwise seq_window_len() reports -1 and the generator's per-turn
    // logical-length shrink silently skips, leaving stale decode rows visible
    // to unmasked decode attention (observed as garbled multi-turn output on
    // CUDA, where warmup's reset_kv_cache() wipes the armed table after
    // server startup attached the working set).
    std::unordered_set<int> ws_armed_seqs_;

    // ---- CUDA page pointer tables (Phase 4) ----
    // Built once in init() when device_==CUDA. Pages themselves are allocated
    // by KVCacheStorage::alloc (which places them on CUDA); these tables just
    // collect the per-page device base pointers for kernel access.
    // Host staging is [layer][page]; device array is one void** per layer.
    // Slabs backing the per-page storage on CUDA: one per layer per side, owned
    // here so they outlive the KVCacheStorage views that point into them. Pages
    // do NOT cudaFree themselves (KVCacheStorage::owns_buffer() is false).
    void free_layer_slabs_();
    std::vector<void*> layer_slab_key_;
    std::vector<void*> layer_slab_value_;

    std::vector<std::vector<void*>> d_key_page_ptrs_host_;
    std::vector<std::vector<void*>> d_value_page_ptrs_host_;
    std::vector<void**> d_key_page_ptrs_;
    std::vector<void**> d_value_page_ptrs_;
    // Phase 2-D: the per-sequence page tables are mirrored persistently on the
    // device through SequencePageTable::{d_mirror,d_cap,d_synced,d_dirty} (one
    // mirror per (seq, layer)). No shared cross-sequence staging buffer exists
    // anymore, so concurrent sequences cannot overwrite each other.

    // ---- Phase 4-C: deferred device row writes ----
    // Decode rows computed on the GPU for a CPU-backed pool: the D2H is kicked
    // off asynchronously at enqueue time and the page write happens once per
    // step in flush_pending_writes() (after a single stream sync), instead of
    // one pipeline-draining synchronous D2H per layer.
    struct PendingRowWrite {
        int layer = 0;
        int seq_id = 0;
        int64_t pos = 0;
        float* k_host = nullptr;  // pinned staging (page-write source)
        float* v_host = nullptr;
    };
    bool defer_device_writes_ = false;
    std::vector<PendingRowWrite> pending_row_writes_;
    // Grow-only pinned staging pool; flush resets the bump offset so decode
    // reuses the same block(s) step after step. Single-threaded per forward:
    // enqueue and flush never interleave.
    std::vector<void*> pinned_blocks_;
    size_t pinned_block_cap_ = 0;  // capacity of pinned_blocks_.back()
    size_t pinned_off_ = 0;        // bump offset within the current block
    float* pinned_alloc_unlocked(size_t bytes);
    void free_pinned_blocks_();

    mutable std::mutex mutex_;
};

}  // namespace forge
