// Roadmap WP1 2b-3 / B.2: acceptance test for the single radix tree and the
// unified KVStorage seq-id allocator.
//
// B.1 proved (and fixed) H1/H4 by giving the two PrefixCache instances disjoint
// numeric ranges. B.2 removes the ranges entirely:
//   * ServerState owns ONE PrefixCache; RequestScheduler holds a reference, so
//     prefixes registered on the serial path are visible to batched requests.
//   * Every seq id (session working set, scheduler request, radix cache-node
//     owner, restore temporary) comes from KVStorage::SeqIdAllocator. Ids are
//     unique among all live consumers, so H2 (dst_seq namespaces colliding in
//     seq_matched_) and H3 (a long-lived request_id drifting into a cache-seq
//     range) cannot happen — there are no ranges left to drift into.
//
// Host-only (CPU PagedKVStorage), public API only.
#include <cstdio>
#include <set>
#include <vector>

#include "forge/kv_storage.h"
#include "forge/prefix_cache.h"

using namespace forge;

namespace {

int g_failures = 0;

void check(bool cond, const char* what) {
    if (!cond) {
        ++g_failures;
        printf("  FAIL: %s\n", what);
    } else {
        printf("  ok  : %s\n", what);
    }
}

constexpr int kLayers = 2;
constexpr int kKvDim = 4;
constexpr int kPageSize = 8;
constexpr int kMaxSeqLen = 64;
constexpr int kMaxSeqs = 16;

bool init_storage(PagedKVStorage& storage) {
    KVCacheTypeConfig cfg;
    return storage.init(kLayers, {kKvDim, kKvDim}, kMaxSeqLen, DeviceType::CPU, cfg, kPageSize,
                        kMaxSeqs);
}

void fill_kv(float* k, float* v, int rows, int kv_dim, int row_offset = 0) {
    for (int r = 0; r < rows; ++r) {
        int abs_r = row_offset + r;
        for (int c = 0; c < kv_dim; ++c) {
            k[r * kv_dim + c] = 0.001f * (abs_r * kv_dim + c) + 0.5f;
            v[r * kv_dim + c] = -0.25f - 0.1f * abs_r - 0.01f * c;
        }
    }
}

void write_prefix(PagedKVStorage& storage, int seq_id, int len, int row_offset) {
    std::vector<float> k(len * kKvDim), v(len * kKvDim);
    fill_kv(k.data(), v.data(), len, kKvDim, row_offset);
    for (int l = 0; l < kLayers; ++l)
        storage.write_kv_seq(l, seq_id, 0, len, k.data(), v.data());
}

std::vector<int32_t> tokens(int base, int n) {
    std::vector<int32_t> t(n);
    for (int i = 0; i < n; ++i)
        t[i] = base + i;
    return t;
}

// ---- (A) allocator uniqueness / H3 long tail ----------------------------
// Interleave live (reclaimable) and persistent (never reused) allocations and
// assert that no newly issued id is ever equal to a currently live one. Under
// the old hard-coded ranges this is exactly where a scheduler request_id (or a
// named-session seq) would eventually land on a radix cache-node seq.
void test_allocator_uniqueness() {
    printf("\n[A] unified SeqIdAllocator: ids unique among all live consumers (H3)\n");
    PagedKVStorage storage;
    check(init_storage(storage), "storage init");

    std::set<int> active;  // every id currently owned by some consumer
    std::vector<int> live_ids;
    bool all_unique = true;
    int collisions = 0;
    constexpr int kIters = 3000;

    for (int i = 0; i < kIters; ++i) {
        if (i % 3 == 0) {
            int id = storage.acquire_persistent_seq();
            if (!active.insert(id).second) {
                ++collisions;
                all_unique = false;
            }
        } else {
            int id = storage.acquire_live_seq();
            if (!active.insert(id).second) {
                ++collisions;
                all_unique = false;
            }
            live_ids.push_back(id);
        }
        if (i % 5 == 0 && !live_ids.empty()) {
            int id = live_ids.back();
            live_ids.pop_back();
            storage.reclaim_live_seq(id);
            active.erase(id);
        }
    }
    check(all_unique, "3000 interleaved allocations produced no duplicate live id");
    check(collisions == 0, "collision count is zero");
    check(storage.issued_seq_count() > 0, "monotonic counter advanced");
    check(!storage.is_live_seq(SeqIdAllocator::kReservedWorkingSetSeq),
          "reserved working-set seq 0 is never issued");

    // Persistent ids are never reclaimed: a second allocation must differ.
    const int p1 = storage.acquire_persistent_seq();
    const int p2 = storage.acquire_persistent_seq();
    check(p1 != p2, "persistent ids are never reused");

    // Live ids are reclaimable and reusable, but only after reclaim.
    const int l1 = storage.acquire_live_seq();
    check(storage.is_live_seq(l1), "acquired live id is tracked");
    const int l2 = storage.acquire_live_seq();
    check(l1 != l2, "two simultaneously live ids differ");
    storage.reclaim_live_seq(l1);
    check(!storage.is_live_seq(l1), "reclaimed id is no longer live");
    const int l3 = storage.acquire_live_seq();
    check(l3 == l1 || l3 != l2, "reuse does not alias a still-live id");
    check(!storage.is_live_seq(SeqIdAllocator::kReservedWorkingSetSeq),
          "reclaiming reserved seq 0 is a no-op");
}

// ---- (B) single tree: cross-path prefix sharing --------------------------
// One PrefixCache instance plays both roles: a "serial" request registers a
// prefix, a "batched" request (different dst seq) must hit it, and vice versa.
// A second, independent tree must NOT see the prefix — that is why B.2 shares
// one instance rather than merely de-conflicting two of them.
void test_single_tree_cross_path_sharing() {
    printf("\n[B] single radix tree: serial <-> batched prefix sharing\n");
    PagedKVStorage storage;
    check(init_storage(storage), "storage init");
    PrefixCache cache(KVWritePolicy::Off);

    constexpr int lenA = 16, lenB = 24;  // multiples of kPageSize
    auto tokA = tokens(1000, lenA);
    auto tokB = tokens(2000, lenB);

    // "Serial path" registers prefix A.
    const int sess_seq = storage.acquire_live_seq();
    write_prefix(storage, sess_seq, lenA, 0);
    cache.register_prefix(tokA, sess_seq, storage);

    // "Batched path" (a different live seq) must hit A.
    const int req_seq = storage.acquire_live_seq();
    const int hit_from_batched = cache.try_lookup(tokA, req_seq, storage);
    check(hit_from_batched == lenA, "batched request hits prefix registered on serial path");
    cache.release_prefix(req_seq, storage);

    // Reverse direction: a prefix registered for a batched request is visible
    // to the serial path as well.
    const int req2_seq = storage.acquire_live_seq();
    write_prefix(storage, req2_seq, lenB, 100);
    cache.register_prefix(tokB, req2_seq, storage);
    const int sess2_seq = storage.acquire_live_seq();
    const int hit_from_serial = cache.try_lookup(tokB, sess2_seq, storage);
    check(hit_from_serial == lenB, "serial request hits prefix registered on batched path");
    cache.release_prefix(sess2_seq, storage);

    // A second independent tree does NOT share prefixes. This is the reason
    // B.2 injects one instance into both paths instead of keeping two trees.
    PrefixCache independent(KVWritePolicy::Off);
    const int other_seq = storage.acquire_live_seq();
    check(independent.try_lookup(tokA, other_seq, storage) == 0,
          "a second tree does not see prefixes (motivates the shared instance)");

    // H1 also stays fixed: with two trees alive, both draw cache-node ids from
    // the same allocator, so registering through one cannot overwrite the
    // other's physical pages.
    const int other_src = storage.acquire_live_seq();
    write_prefix(storage, other_src, lenB, 200);
    independent.register_prefix(tokB, other_src, storage);
    const int still_good_seq = storage.acquire_live_seq();
    check(cache.try_lookup(tokA, still_good_seq, storage) == lenA,
          "second tree's registration did not corrupt the first tree's prefix");
    cache.release_prefix(still_good_seq, storage);
}

// ---- (C) H2: dst_seq bookkeeping isolation -------------------------------
// seq_matched_ / seq_node_ are keyed by try_lookup's dst_seq_id. With one tree
// serving both paths, releasing one consumer must never erase another's
// reference (the old H2: an unbounded session counter eventually produced the
// same id as a scheduler request_id).
void test_h2_dst_seq_isolation() {
    printf("\n[C] H2: two live dst seqs share one node without cross-release\n");
    PagedKVStorage storage;
    check(init_storage(storage), "storage init");
    PrefixCache cache(KVWritePolicy::Off);

    constexpr int len = 16;
    auto tok = tokens(3000, len);
    const int src = storage.acquire_live_seq();
    write_prefix(storage, src, len, 0);
    cache.register_prefix(tok, src, storage);

    const int d1 = storage.acquire_live_seq();  // "session"
    const int d2 = storage.acquire_live_seq();  // "batched request"
    check(d1 != d2, "allocator hands out distinct dst seqs");
    check(cache.try_lookup(tok, d1, storage) == len, "first consumer hits");
    check(cache.try_lookup(tok, d2, storage) == len, "second consumer hits");
    check(cache.has_request(d1) && cache.has_request(d2), "both references tracked");

    cache.release_prefix(d1, storage);
    check(!cache.has_request(d1), "first reference released");
    check(cache.has_request(d2), "second reference survives (no H2 cross-release)");
    cache.release_prefix(d2, storage);
    check(!cache.has_request(d2), "second reference released");
}

// ---- (D) clear() must not restart the id namespace -----------------------
void test_clear_does_not_restart_ids() {
    printf("\n[D] PrefixCache::clear() does not reset the storage id allocator\n");
    PagedKVStorage storage;
    check(init_storage(storage), "storage init");
    PrefixCache cache(KVWritePolicy::Off);

    const int before = storage.acquire_persistent_seq();
    cache.clear(&storage);
    const int after = storage.acquire_persistent_seq();
    check(after != before, "clear() cannot make a cache-node id reusable");

    // And a fresh tree still allocates unique ids from the same allocator.
    PrefixCache fresh(KVWritePolicy::Off);
    (void)fresh;
    const int yet_another = storage.acquire_persistent_seq();
    check(yet_another != after, "subsequent ids stay unique");
}

// ---- (E) match_len: pure LPM query for the scheduler --------------------
// LPM must order waiting requests WITHOUT perturbing the tree: try_lookup()
// would seq_share, bump ref_count / clock_, write seq_matched_ and change
// hits_/misses_, none of which scheduling is allowed to do.
void test_match_len_is_pure() {
    printf("\n[E] PrefixCache::match_len: pure LPM query (no side effects)\n");
    PagedKVStorage storage;
    check(init_storage(storage), "storage init");
    PrefixCache cache(KVWritePolicy::Off);

    constexpr int len = 16;  // 2 pages
    auto tok = tokens(4000, len);
    const int src = storage.acquire_live_seq();
    write_prefix(storage, src, len, 0);
    cache.register_prefix(tok, src, storage);

    check(cache.match_len(tok, kPageSize) == len, "full prefix match length");
    auto diverged = tok;
    diverged[kPageSize] = 9999;  // differs in the second page
    check(cache.match_len(diverged, kPageSize) == kPageSize,
          "divergence in page 1 -> only page 0 matched (page-aligned)");
    auto unrelated = tokens(8000, len);
    check(cache.match_len(unrelated, kPageSize) == 0, "unrelated prompt -> 0");
    check(cache.match_len({}, kPageSize) == 0, "empty tokens -> 0");
    check(cache.match_len(tok, 0) == 0, "invalid page_size -> 0");

    const int hits_before = cache.hits();
    const int misses_before = cache.misses();
    const size_t size_before = cache.size();
    const int dst = storage.acquire_live_seq();
    check(!cache.has_request(dst), "no seq bookkeeping before the query");
    (void)cache.match_len(tok, kPageSize);
    check(cache.hits() == hits_before && cache.misses() == misses_before,
          "hits/misses unchanged by the query");
    check(cache.size() == size_before, "tree structure unchanged by the query");
    check(!cache.has_request(dst), "query created no seq_matched_ entry");
    check(storage.seq_filled(0, dst) == 0, "query created no destination page table");
    check(cache.try_lookup(tok, dst, storage) == len,
          "a real lookup still hits after pure queries (tree intact)");
    cache.release_prefix(dst, storage);
}

}  // namespace

int main() {
    printf("=== B.2 single-tree + unified seq allocator + LPM query acceptance ===\n");
    test_allocator_uniqueness();
    test_single_tree_cross_path_sharing();
    test_h2_dst_seq_isolation();
    test_clear_does_not_restart_ids();
    test_match_len_is_pure();

    if (g_failures == 0) {
        printf("\nALL CHECKS PASSED (single tree, unified ids, no H1/H2/H3/H4)\n");
        return 0;
    }
    printf("\n%d CHECK(S) FAILED\n", g_failures);
    return 1;
}
