#include <cstdint>
#include <mutex>
#include <unordered_map>

#include "repack.h"
#include "gemm_microkernel.h"  // forge::cpu::repack_q4_0_weights

#ifdef USE_AVX2

namespace {

struct RepackEntry {
    uint8_t* data = nullptr;
    size_t size = 0;
    int64_t K = 0;
    int64_t N = 0;
    int kind = 0;         // 0 = Q4_0, 1 = Q4_K, 2 = Q6_K, 3 = Q4_0 8x8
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
                                       const void* orig_data, int64_t K, int64_t N,
                                       int kind, uint64_t fp) {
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

static RepackEntry make_entry(uint8_t* data, size_t size, int64_t K, int64_t N,
                              int kind, uint64_t fp) {
    RepackEntry e;
    e.data = data;
    e.size = size;
    e.K = K;
    e.N = N;
    e.kind = kind;
    e.fingerprint = fp;
    return e;
}

}  // namespace

namespace forge {
namespace ops {

const uint8_t* get_repacked_q4_0(const void* orig_data, int64_t K, int64_t N) {
    if (N < 4) return nullptr;  // too small for RM=4 tile
    constexpr int64_t BE = 32, BS = 18;
    const uint64_t fp = repack_fingerprint(
        orig_data, static_cast<size_t>(N) * ((K + BE - 1) / BE) * BS);

    std::lock_guard<std::mutex> lock(repack_mutex());
    auto& cache = repack_cache();
    if (const RepackEntry* e = cache_lookup(cache, orig_data, K, N, 0, fp))
        return e->data;
    cache_invalidate(cache, orig_data);

    // Repack — forge::cpu::repack_q4_0_weights is in gemm_microkernel.h
    auto result = forge::cpu::repack_q4_0_weights(
        static_cast<const uint8_t*>(orig_data), K, N);
    if (!result.first) return nullptr;

    cache[orig_data] = make_entry(result.first, result.second, K, N, 0, fp);
    return result.first;
}

const uint8_t* get_repacked_q4_K(const void* orig_data, int64_t K, int64_t N) {
    if (N % 8 != 0 || K % 256 != 0) return nullptr;  // must fit 8x8 tile
    constexpr int64_t BE = 256, BS = 144;
    const uint64_t fp = repack_fingerprint(
        orig_data, static_cast<size_t>(N) * ((K + BE - 1) / BE) * BS);

    std::lock_guard<std::mutex> lock(repack_mutex());
    auto& cache = repack_cache();
    if (const RepackEntry* e = cache_lookup(cache, orig_data, K, N, 1, fp))
        return e->data;
    cache_invalidate(cache, orig_data);

    // Repack — forge::cpu::repack_q4_K_weights is in gemm_microkernel.h
    auto result = forge::cpu::repack_q4_K_weights(
        static_cast<const uint8_t*>(orig_data), K, N);
    if (!result.first) return nullptr;

    cache[orig_data] = make_entry(result.first, result.second, K, N, 1, fp);
    return result.first;
}

const uint8_t* get_repacked_q6_K(const void* orig_data, int64_t K, int64_t N) {
    if (N % 8 != 0 || K % 256 != 0) return nullptr;  // must fit 8x8 tile
    constexpr int64_t BE = 256, BS = 210;
    const uint64_t fp = repack_fingerprint(
        orig_data, static_cast<size_t>(N) * ((K + BE - 1) / BE) * BS);

    std::lock_guard<std::mutex> lock(repack_mutex());
    auto& cache = repack_cache();
    if (const RepackEntry* e = cache_lookup(cache, orig_data, K, N, 2, fp))
        return e->data;
    cache_invalidate(cache, orig_data);

    // Repack — forge::cpu::repack_q6_K_weights is in gemm_microkernel.h
    auto result = forge::cpu::repack_q6_K_weights(
        static_cast<const uint8_t*>(orig_data), K, N);
    if (!result.first) return nullptr;

    cache[orig_data] = make_entry(result.first, result.second, K, N, 2, fp);
    return result.first;
}

const uint8_t* get_repacked_q4_0_8x8(const void* orig_data, int64_t K, int64_t N) {
    if (N % 8 != 0 || K % 32 != 0) return nullptr;  // must fit 8x8 tile
    constexpr int64_t BE = 32, BS = 18;
    const uint64_t fp = repack_fingerprint(
        orig_data, static_cast<size_t>(N) * ((K + BE - 1) / BE) * BS);

    std::lock_guard<std::mutex> lock(repack_mutex());
    auto& cache = repack_cache_8x8();
    if (const RepackEntry* e = cache_lookup(cache, orig_data, K, N, 3, fp))
        return e->data;
    cache_invalidate(cache, orig_data);

    // Repack — forge::cpu::repack_q4_0_weights_8x8 is in gemm_microkernel.h
    auto result = forge::cpu::repack_q4_0_weights_8x8(
        static_cast<const uint8_t*>(orig_data), K, N);
    if (!result.first) return nullptr;

    cache[orig_data] = make_entry(result.first, result.second, K, N, 3, fp);
    return result.first;
}

}  // namespace ops
}  // namespace forge

#endif  // USE_AVX2
