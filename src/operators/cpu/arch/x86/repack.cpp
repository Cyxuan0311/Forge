#include "repack.h"

#include <cstdint>
#include <cstring>
#include <mutex>
#include <new>
#include <unordered_map>

#include "cpu/common/thread_pool.h"
#include "forge/perf_profiler.h"
#include "gemm_microkernel.h"  // forge::cpu::repack_q4_0_weights

#ifdef USE_AVX2

namespace {

struct RepackEntry {
    uint8_t* data = nullptr;
    size_t size = 0;
    int64_t K = 0;
    int64_t N = 0;
    int kind = 0;  // 0 = Q4_0, 1 = Q4_K, 2 = Q6_K, 3 = Q4_0 8x8
    uint64_t fingerprint = 0;
};

static std::unordered_map<const void*, RepackEntry>& repack_cache() {
    static std::unordered_map<const void*, RepackEntry> cache;
    return cache;
}

// Separate cache for the 8x8 Q4_0 repack so it can coexist with the RM=4
// repack of the same tensor (fused QKV uses RM=4, fused FFN uses 8x8).
static std::unordered_map<const void*, RepackEntry>& repack_cache_8x8() {
    static std::unordered_map<const void*, RepackEntry> cache;
    return cache;
}

static std::mutex& repack_mutex() {
    static std::mutex mtx;
    return mtx;
}

// The cache is keyed by the source pointer, but a tensor freed after one call
// can have its address reused by a *different* tensor on the next call. A
// pointer-only match would then return the previous tensor's repacked bytes --
// exactly what happened in quant-format-gemv-parity (Q6_K M=1: all six cases
// shared one address, so cases 1..5 silently used case 0's weights).
//
// Fingerprint the source bytes so a reused address never aliases a stale
// entry. The old strided sampler walked ~8192 cache lines across a 28 MiB
// weight (step = bytes/8192), costing 100-400 ms per M==1 matmul. Sample two
// small CONTIGUOUS runs (head + tail) instead: a few sequential KB stay in
// cache (~1 us) while the length mix-in still separates different buffers.
static uint64_t repack_fingerprint(const void* data, size_t bytes) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = 1469598103934665603ull;  // FNV-1a 64 offset basis
    constexpr size_t kSample = 4096;
    const size_t head = bytes < kSample ? bytes : kSample;
    const size_t tail = bytes < kSample ? 0 : kSample;
    for (size_t i = 0; i < head; ++i)
        h = (h ^ p[i]) * 1099511628211ull;  // FNV-1a 64 prime
    if (tail)
        for (size_t i = bytes - tail; i < bytes; ++i)
            h = (h ^ p[i]) * 1099511628211ull;
    return h ^ (static_cast<uint64_t>(bytes) << 1);
}

static const RepackEntry* cache_lookup(const std::unordered_map<const void*, RepackEntry>& cache,
                                       const void* orig_data, int64_t K, int64_t N, int kind,
                                       uint64_t fp) {
    auto it = cache.find(orig_data);
    if (it == cache.end())
        return nullptr;
    const RepackEntry& e = it->second;
    return (e.K == K && e.N == N && e.kind == kind && e.fingerprint == fp) ? &e : nullptr;
}

static void cache_invalidate(std::unordered_map<const void*, RepackEntry>& cache,
                             const void* orig_data) {
    auto it = cache.find(orig_data);
    if (it != cache.end()) {
        delete[] it->second.data;
        cache.erase(it);
    }
}

static RepackEntry make_entry(uint8_t* data, size_t size, int64_t K, int64_t N, int kind,
                              uint64_t fp) {
    RepackEntry e;
    e.data = data;
    e.size = size;
    e.K = K;
    e.N = N;
    e.kind = kind;
    e.fingerprint = fp;
    return e;
}

// ---- TQ1_0 2-bit repack ----
// MoE weights are many small matrices repacked lazily per expert, so the
// lookup happens hundreds of times per token. The full 8 KB fingerprint below
// would cost more than the repack itself; 256 sampled bytes are enough to tell
// a reused address apart from the tensor it used to hold.
static std::unordered_map<const void*, RepackEntry>& repack_cache_tq1_0() {
    static std::unordered_map<const void*, RepackEntry> cache;
    return cache;
}

static uint64_t repack_fingerprint_small(const void* data, size_t bytes) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = 1469598103934665603ull;
    constexpr size_t kSample = 128;
    const size_t head = bytes < kSample ? bytes : kSample;
    for (size_t i = 0; i < head; ++i)
        h = (h ^ p[i]) * 1099511628211ull;
    if (bytes >= 2 * kSample)
        for (size_t i = bytes - kSample; i < bytes; ++i)
            h = (h ^ p[i]) * 1099511628211ull;
    return h ^ (static_cast<uint64_t>(bytes) << 1);
}

// One native 54-byte block -> 64 code bytes (4 trits/byte, element order) +
// fp16 scale. Decode follows dequantize_tq1_0_row (level-major, u8 wrap).
static void repack_tq1_0_block(const uint8_t* blk, uint8_t* out) {
    static const int kPow3[5] = {1, 3, 9, 27, 81};
    int8_t t[256];
    auto trit = [](uint8_t b, int level) -> int8_t {
        const uint8_t q = static_cast<uint8_t>(static_cast<int>(b) * kPow3[level]);
        return static_cast<int8_t>(static_cast<int>((static_cast<uint16_t>(q) * 3u) >> 8) - 1);
    };
    for (int n = 0; n < 5; ++n)
        for (int m = 0; m < 32; ++m)
            t[n * 32 + m] = trit(blk[m], n);
    for (int n = 0; n < 5; ++n)
        for (int m = 0; m < 16; ++m)
            t[160 + n * 16 + m] = trit(blk[32 + m], n);
    for (int n = 0; n < 4; ++n)
        for (int j = 0; j < 4; ++j)
            t[240 + n * 4 + j] = trit(blk[48 + j], n);
    for (int q = 0; q < 64; ++q) {
        const int b0 = t[4 * q] + 1, b1 = t[4 * q + 1] + 1;
        const int b2 = t[4 * q + 2] + 1, b3 = t[4 * q + 3] + 1;
        out[q] = static_cast<uint8_t>(b0 | (b1 << 2) | (b2 << 4) | (b3 << 6));
    }
    std::memcpy(out + 64, blk + 52, 2);
}

static uint8_t* repack_tq1_0_build(const uint8_t* src, int64_t K, int64_t N, size_t* out_bytes,
                                   bool parallel) {
    PERF_SCOPE("repack/tq1_0_build");
    constexpr int64_t BE = 256, BS = 54, RB = 66;
    const int64_t bpr = K / BE;
    const size_t bytes = static_cast<size_t>(N) * bpr * RB;
    uint8_t* dst = new (std::nothrow) uint8_t[bytes];
    if (!dst)
        return nullptr;
    auto row_range = [&](int n0, int n1) {
        for (int n = n0; n < n1; ++n) {
            const uint8_t* srow = src + static_cast<size_t>(n) * bpr * BS;
            uint8_t* drow = dst + static_cast<size_t>(n) * bpr * RB;
            for (int64_t bi = 0; bi < bpr; ++bi)
                repack_tq1_0_block(srow + bi * BS, drow + bi * RB);
        }
    };
    if (parallel)
        forge::cpu::parallel_for_chunks_dynamic(static_cast<int>(N), 16, row_range);
    else
        row_range(0, static_cast<int>(N));
    *out_bytes = bytes;
    return dst;
}

}  // namespace

namespace forge {
namespace ops {

const uint8_t* get_repacked_q4_0(const void* orig_data, int64_t K, int64_t N) {
    if (N < 4)
        return nullptr;  // too small for RM=4 tile
    constexpr int64_t BE = 32, BS = 18;
    const uint64_t fp =
        repack_fingerprint(orig_data, static_cast<size_t>(N) * ((K + BE - 1) / BE) * BS);

    std::lock_guard<std::mutex> lock(repack_mutex());
    auto& cache = repack_cache();
    if (const RepackEntry* e = cache_lookup(cache, orig_data, K, N, 0, fp))
        return e->data;
    cache_invalidate(cache, orig_data);

    // Repack — forge::cpu::repack_q4_0_weights is in gemm_microkernel.h
    auto result = forge::cpu::repack_q4_0_weights(static_cast<const uint8_t*>(orig_data), K, N);
    if (!result.first)
        return nullptr;

    cache[orig_data] = make_entry(result.first, result.second, K, N, 0, fp);
    return result.first;
}

const uint8_t* get_repacked_q4_K(const void* orig_data, int64_t K, int64_t N) {
    if (N % 8 != 0 || K % 256 != 0)
        return nullptr;  // must fit 8x8 tile
    constexpr int64_t BE = 256, BS = 144;
    // MoE decode hits this once per (expert, projection) per token -- ~1300
    // lookups/token for a top-16 MoE. The 8 KB head+tail hash alone costs
    // ~15-40 us per call there, so use the 256-byte variant (same trade-off
    // already taken for TQ1_0 above).
    const uint64_t fp =
        repack_fingerprint_small(orig_data, static_cast<size_t>(N) * ((K + BE - 1) / BE) * BS);

    std::lock_guard<std::mutex> lock(repack_mutex());
    auto& cache = repack_cache();
    if (const RepackEntry* e = cache_lookup(cache, orig_data, K, N, 1, fp))
        return e->data;
    cache_invalidate(cache, orig_data);

    // Repack — forge::cpu::repack_q4_K_weights is in gemm_microkernel.h
    auto result = forge::cpu::repack_q4_K_weights(static_cast<const uint8_t*>(orig_data), K, N);
    if (!result.first)
        return nullptr;

    cache[orig_data] = make_entry(result.first, result.second, K, N, 1, fp);
    return result.first;
}

const uint8_t* get_repacked_q6_K(const void* orig_data, int64_t K, int64_t N) {
    if (N % 8 != 0 || K % 256 != 0)
        return nullptr;  // must fit 8x8 tile
    constexpr int64_t BE = 256, BS = 210;
    // Same per-token lookup cost as Q4_K above.
    const uint64_t fp =
        repack_fingerprint_small(orig_data, static_cast<size_t>(N) * ((K + BE - 1) / BE) * BS);

    std::lock_guard<std::mutex> lock(repack_mutex());
    auto& cache = repack_cache();
    if (const RepackEntry* e = cache_lookup(cache, orig_data, K, N, 2, fp))
        return e->data;
    cache_invalidate(cache, orig_data);

    // Repack — forge::cpu::repack_q6_K_weights is in gemm_microkernel.h
    auto result = forge::cpu::repack_q6_K_weights(static_cast<const uint8_t*>(orig_data), K, N);
    if (!result.first)
        return nullptr;

    cache[orig_data] = make_entry(result.first, result.second, K, N, 2, fp);
    return result.first;
}

const uint8_t* get_repacked_q4_0_8x8(const void* orig_data, int64_t K, int64_t N) {
    if (N % 8 != 0 || K % 32 != 0)
        return nullptr;  // must fit 8x8 tile
    constexpr int64_t BE = 32, BS = 18;
    const uint64_t fp =
        repack_fingerprint(orig_data, static_cast<size_t>(N) * ((K + BE - 1) / BE) * BS);

    std::lock_guard<std::mutex> lock(repack_mutex());
    auto& cache = repack_cache_8x8();
    if (const RepackEntry* e = cache_lookup(cache, orig_data, K, N, 3, fp))
        return e->data;
    cache_invalidate(cache, orig_data);

    // Repack — forge::cpu::repack_q4_0_weights_8x8 is in gemm_microkernel.h
    auto result = forge::cpu::repack_q4_0_weights_8x8(static_cast<const uint8_t*>(orig_data), K, N);
    if (!result.first)
        return nullptr;

    cache[orig_data] = make_entry(result.first, result.second, K, N, 3, fp);
    return result.first;
}

static const uint8_t* get_repacked_tq1_0_impl(const void* orig_data, int64_t K, int64_t N,
                                              bool parallel) {
    if (K % 256 != 0 || N <= 0)
        return nullptr;
    constexpr int64_t BE = 256, BS = 54;
    const size_t src_bytes = static_cast<size_t>(N) * (K / BE) * BS;
    const uint64_t fp = repack_fingerprint_small(orig_data, src_bytes);

    {
        std::lock_guard<std::mutex> lock(repack_mutex());
        if (const RepackEntry* e = cache_lookup(repack_cache_tq1_0(), orig_data, K, N, 4, fp))
            return e->data;
    }
    // Build outside the lock so load-time prewarm can repack experts in parallel.
    size_t bytes = 0;
    uint8_t* data =
        repack_tq1_0_build(static_cast<const uint8_t*>(orig_data), K, N, &bytes, parallel);
    if (!data)
        return nullptr;

    std::lock_guard<std::mutex> lock(repack_mutex());
    auto& cache = repack_cache_tq1_0();
    if (const RepackEntry* e = cache_lookup(cache, orig_data, K, N, 4, fp)) {
        delete[] data;  // another thread repacked the same tensor first
        return e->data;
    }
    cache_invalidate(cache, orig_data);
    cache[orig_data] = make_entry(data, bytes, K, N, 4, fp);
    return data;
}

const uint8_t* get_repacked_tq1_0(const void* orig_data, int64_t K, int64_t N) {
    return get_repacked_tq1_0_impl(orig_data, K, N, /*parallel=*/true);
}

const uint8_t* get_repacked_tq1_0_serial(const void* orig_data, int64_t K, int64_t N) {
    return get_repacked_tq1_0_impl(orig_data, K, N, /*parallel=*/false);
}

}  // namespace ops
}  // namespace forge

#endif  // USE_AVX2
