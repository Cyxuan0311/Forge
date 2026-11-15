// =============================================================================
// CUDA paged Mean-K query side (stage 2 of KVMem semantic recall).
//
// Stage 1 (CPU/contiguous) established:
//   * capture: seq_window_archive_page_mean_k() reduces an archived page's
//     dequantized K rows into a Mean-K vector.
//   * query:  get_window_mean_k() reduces the resident window K into a query
//     vector; recall_pages() scores archive Mean-K by cosine to that query.
//
// Stage 2 (this test) verifies the SAME loop on a real CUDA-backed paged pool.
// The subtle part is timing: recall_pages() runs inside on_prompt(), AFTER the
// clip's archive pass and BEFORE the new prompt is forwarded. At that instant
// there is no resident device window K -- the old pages were just offloaded to
// the host swap pool (offload() is a synchronous D2H) and the new KV does not
// exist yet. So get_window_mean_k() reduces those host copies instead of the
// device window. This test drives the real CUDA scatter -> offload -> peek path
// and checks:
//
//   1. CUDA capture: seq_window_archive_page_mean_k() on a CUDA F16 pool
//      returns a Mean-K equal to an independent CPU quantize/dequantize ref.
//   2. CUDA query:  get_window_mean_k() on the archived pages returns the
//      per-component mean over the same (F16-round-tripped) K rows.
//   3. Same numeric space: query . archived Mean-K cosine is well-defined
//      (both built from identical bytes + dequantize_row).
//   4. End-to-end: with a CUDA storage attached, KVWorkingSetManager activates
//      the semantic (Mean-K) recall path rather than falling back to lexical.
//   5. Performance: query reduction + capture cost on CUDA.
//
// Skips gracefully with no CUDA device, so the host-only CI whitelist is safe.
// =============================================================================

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>

#include "forge/kv_cache.h"
#include "forge/kv_storage.h"
#include "forge/kv_working_set.h"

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

// Assert no sticky CUDA error is pending at `stage` (cudaGetLastError also
// clears it, so this must be an assertion rather than a passive probe).
void check_no_cuda_error(const char* stage) {
    const cudaError_t e = cudaGetLastError();
    check(e == cudaSuccess, stage);
    if (e != cudaSuccess)
        printf("       cudaError %d: %s\n", (int)e, cudaGetErrorString(e));
}

bool check_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        printf("  FAIL: %s (cudaError %d: %s)\n", what, (int)e, cudaGetErrorString(e));
        ++g_failures;
        return false;
    }
    return true;
}

bool cuda_available() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

constexpr int kLayers = 2;
constexpr int kKvDim = 32;     // Q8_0/F16 block-friendly
constexpr int kPageSize = 8;   // tokens per page
constexpr int kPages = 3;      // archived pages
constexpr int kMaxSeqLen = 64;
constexpr int kMaxSeqs = 2;

// Independent CPU reference: F16 round-trip of a K row (mirrors the CUDA
// scatter's RowFnF16 write + host dequantize_row read).
std::vector<float> f16_roundtrip(const std::vector<float>& src, int rows, int kv_dim) {
    const size_t row_bytes = KVCache::block_nbytes(KVCacheDType::F16, kv_dim);
    std::vector<uint8_t> quant(row_bytes);
    std::vector<float> out(static_cast<size_t>(rows) * kv_dim);
    for (int r = 0; r < rows; ++r) {
        KVCache::quantize_row(KVCacheDType::F16, src.data() + static_cast<size_t>(r) * kv_dim,
                              quant.data(), kv_dim);
        KVCache::dequantize_row(KVCacheDType::F16, quant.data(),
                                out.data() + static_cast<size_t>(r) * kv_dim, kv_dim);
    }
    return out;
}

// Write `len` FP32 K/V rows into a CUDA paged pool through the real device
// scatter path (H2D staging -> write_kv_seq -> quantize-in-place).
bool write_rows_cuda(PagedKVStorage& s, int layer, int seq, int pos, int len,
                     const std::vector<float>& k, const std::vector<float>& v) {
    float *d_k = nullptr, *d_v = nullptr;
    const size_t bytes = static_cast<size_t>(len) * kKvDim * sizeof(float);
    if (!check_cuda(cudaMalloc(&d_k, bytes), "cudaMalloc d_k"))
        return false;
    if (!check_cuda(cudaMalloc(&d_v, bytes), "cudaMalloc d_v")) {
        cudaFree(d_k);
        return false;
    }
    check_cuda(cudaMemcpy(d_k, k.data(), bytes, cudaMemcpyHostToDevice), "H2D k");
    check_cuda(cudaMemcpy(d_v, v.data(), bytes, cudaMemcpyHostToDevice), "H2D v");
    const bool ok = s.write_kv_seq(layer, seq, pos, len, d_k, d_v);
    // Scatter launches on stream 0; sync before the host frees staging buffers.
    check_cuda(cudaDeviceSynchronize(), "sync after scatter");
    cudaFree(d_k);
    cudaFree(d_v);
    return ok;
}

// ---------------------------------------------------------------------------
// 1-3. Capture + query numerical correctness on a CUDA F16 paged pool.
// ---------------------------------------------------------------------------
void test_cuda_capture_and_query() {
    printf("[kvmem-cuda] capture + query numerical correctness (F16)\n");
    PagedKVStorage storage;
    KVCacheTypeConfig cfg;
    cfg.type_k = KVCacheDType::F16;
    cfg.type_v = KVCacheDType::F16;
    check(storage.init(kLayers, {kKvDim, kKvDim}, kMaxSeqLen, DeviceType::CUDA, cfg, kPageSize,
                        kMaxSeqs),
          "PagedKVStorage init (CUDA, F16)");
    storage.attach_working_set(0, true);

    // Each page has a distinct K direction so a wrong row stride / page
    // selection / denominator shows up as a large numeric mismatch.
    std::vector<std::vector<float>> page_k(kPages);
    for (int p = 0; p < kPages; ++p) {
        page_k[p].resize(static_cast<size_t>(kPageSize) * kKvDim);
        for (int t = 0; t < kPageSize; ++t)
            for (int d = 0; d < kKvDim; ++d)
                page_k[p][static_cast<size_t>(t) * kKvDim + d] =
                    0.5f + 0.9f * p + 0.02f * t + 0.001f * d;
        std::vector<float> v(page_k[p].size(), 0.25f);
        for (int l = 0; l < kLayers; ++l)
            check(write_rows_cuda(storage, l, 0, p * kPageSize, kPageSize, page_k[p], v),
                  "CUDA scatter write page");
    }

    // Reference: F16 round-trip of every written K row, then the per-component
    // mean over all rows/layers (each layer holds identical K).
    std::vector<std::vector<float>> page_ref(kPages);
    for (int p = 0; p < kPages; ++p)
        page_ref[p] = f16_roundtrip(page_k[p], kPageSize, kKvDim);
    std::vector<float> ref_mean(kKvDim, 0.0f);
    for (int p = 0; p < kPages; ++p)
        for (int t = 0; t < kPageSize; ++t)
            for (int d = 0; d < kKvDim; ++d)
                ref_mean[d] += page_ref[p][static_cast<size_t>(t) * kKvDim + d];
    const float inv = 1.0f / static_cast<float>(kPages * kPageSize);
    for (int d = 0; d < kKvDim; ++d)
        ref_mean[d] *= inv;

    // Capture: archive each page on every layer; this forces offload_to_host
    // (synchronous D2H) and computes each page's Mean-K from the host copy.
    std::vector<std::vector<float>> captured(kPages * kLayers);
    bool all_archived = true;
    for (int p = kPages - 1; p >= 0; --p) {
        for (int l = 0; l < kLayers; ++l) {
            std::vector<float> mk;
            const int64_t got =
                storage.seq_window_archive_page_mean_k(0, l, p, kKvDim, &mk);
            if (got != kPageSize || mk.size() != static_cast<size_t>(kKvDim)) {
                all_archived = false;
            }
            captured[p * kLayers + l] = std::move(mk);
        }
    }
    check_no_cuda_error("no sticky CUDA error after CUDA offload (D2H)");
    check(all_archived, "CUDA archive returns tokens + full Mean-K length");

    // (1) capture mean-K == per-page F16 reference mean.
    bool cap_ok = all_archived;
    for (int p = 0; cap_ok && p < kPages; ++p) {
        std::vector<float> page_mean(kKvDim, 0.0f);
        for (int t = 0; t < kPageSize; ++t)
            for (int d = 0; d < kKvDim; ++d)
                page_mean[d] += page_ref[p][static_cast<size_t>(t) * kKvDim + d] /
                                static_cast<float>(kPageSize);
        for (int l = 0; l < kLayers; ++l)
            for (int d = 0; d < kKvDim; ++d)
                if (std::fabs(captured[p * kLayers + l][d] - page_mean[d]) > 1e-3f)
                    cap_ok = false;
    }
    check(cap_ok, "CUDA captured Mean-K == F16-round-tripped per-page K mean");

    // (2) query = mean over the same archived host copies.
    std::vector<float> query;
    const bool have_q = storage.get_window_mean_k(0, kKvDim, &query);
    check(have_q && query.size() == static_cast<size_t>(kKvDim),
          "CUDA get_window_mean_k returns a full-length query");

    bool q_ok = have_q && query.size() == static_cast<size_t>(kKvDim);
    for (int d = 0; q_ok && d < kKvDim; ++d)
        if (std::fabs(query[d] - ref_mean[d]) > 1e-3f)
            q_ok = false;
    check(q_ok, "CUDA query == F16-round-tripped window K mean");

    // (3) same numeric space: query vs an archived page's Mean-K cosine is a
    // finite number in [-1,1] (both derived from identical dequantized bytes).
    bool finite_cos = true;
    for (int p = 0; p < kPages; ++p) {
        const auto& mk = captured[p * kLayers];
        if (mk.size() != static_cast<size_t>(kKvDim)) {
            finite_cos = false;
            break;
        }
        double dot = 0.0, nq = 0.0, nm = 0.0;
        for (int d = 0; d < kKvDim; ++d) {
            dot += static_cast<double>(query[d]) * mk[d];
            nq += static_cast<double>(query[d]) * query[d];
            nm += static_cast<double>(mk[d]) * mk[d];
        }
        const double c = dot / (std::sqrt(nq) * std::sqrt(nm) + 1e-12);
        if (!std::isfinite(c) || c < -1.0001 || c > 1.0001)
            finite_cos = false;
    }
    check(finite_cos, "query vs archived Mean-K cosine is finite and in [-1,1]");
    check_no_cuda_error("no sticky CUDA error in query-side body");
}

// ---------------------------------------------------------------------------
// 4. End-to-end: semantic recall ACTIVATES on a CUDA paged storage.
// ---------------------------------------------------------------------------
void test_cuda_semantic_recall_activates() {
    printf("[kvmem-cuda] end-to-end semantic recall activation\n");
    PagedKVStorage storage;
    KVCacheTypeConfig cfg;
    cfg.type_k = KVCacheDType::F16;
    cfg.type_v = KVCacheDType::F16;
    check(storage.init(kLayers, {kKvDim, kKvDim}, kMaxSeqLen, DeviceType::CUDA, cfg, kPageSize,
                        kMaxSeqs),
          "PagedKVStorage init (CUDA, F16) for manager");
    // Attach BEFORE writing, matching production (attach_storage arms the
    // window at load time). FORGE_KVMEM_RECALL must be set before attach.
    // Recall exactly one page so the restored segment cannot push the clipped
    // tail over budget (which would only add noise to this activation test).
    setenv("FORGE_KVMEM_RECALL", "1", 1);

    KVemConfig kc;
    kc.enabled = true;
    // Force the clip branch (budget < prompt length) while leaving room for the
    // previous turn's kPages-wide window plus one recalled page. gen_reserve
    // shrinks the clip's tail so [sink | recalled | tail] stays within budget.
    kc.budget_tokens = (kPages + 3) * kPageSize;
    kc.sink_tokens = 0;
    kc.gen_reserve = 2 * kPageSize;
    kc.num_kv_heads = 4;
    kc.head_dim = kKvDim / 4;
    KVWorkingSetManager mgr(kc, kPageSize, kMaxSeqLen);
    mgr.attach_storage(&storage, kLayers, 0);

    // The manager's attach_storage derives kv_dim_ from kv_dims() on CUDA now
    // that the is_cuda guard is gone. Drive a clipped turn with real pages:
    // write enough tokens to fill the window, then a longer prompt that forces
    // a clip -> archive -> recall.
    std::vector<float> k(static_cast<size_t>(kPageSize) * kKvDim);
    std::vector<float> v(k.size(), 0.25f);
    for (int p = 0; p < kPages; ++p) {
        for (size_t i = 0; i < k.size(); ++i)
            k[i] = 0.5f + 0.9f * p + 0.001f * static_cast<float>(i);
        for (int l = 0; l < kLayers; ++l)
            (void)write_rows_cuda(storage, l, 0, p * kPageSize, kPageSize, k, v);
    }

    std::vector<int32_t> prompt1(static_cast<size_t>(kPages * kPageSize));
    for (size_t i = 0; i < prompt1.size(); ++i)
        prompt1[i] = static_cast<int32_t>(100 + i);
    (void)mgr.on_prompt(prompt1, 0);

    // A longer, diverging prompt forces a clip. Archive + recall should now
    // run through the Mean-K (semantic) path, not the lexical fallback.
    std::vector<int32_t> prompt2(static_cast<size_t>(kMaxSeqLen));
    for (size_t i = 0; i < prompt2.size(); ++i)
        prompt2[i] = static_cast<int32_t>(9000 + i);
    (void)mgr.on_prompt(prompt2, 0);

    check(mgr.stats().semantic_recall_turns > 0,
          "CUDA paged turn used Mean-K semantic recall (semantic_recall_turns > 0)");
    printf("  stats: turns=%lld archived=%lld recalled=%lld semantic_turns=%lld\n",
           (long long)mgr.stats().turns, (long long)mgr.stats().archived_pages,
           (long long)mgr.stats().recalled_pages,
           (long long)mgr.stats().semantic_recall_turns);
    unsetenv("FORGE_KVMEM_RECALL");
}

// ---------------------------------------------------------------------------
// 5. Performance: query reduction + capture on CUDA (report, no hard assert).
// ---------------------------------------------------------------------------
void test_cuda_query_perf() {
    printf("[kvmem-cuda] performance: capture + query cost on CUDA\n");
    PagedKVStorage storage;
    KVCacheTypeConfig cfg;
    cfg.type_k = KVCacheDType::F16;
    cfg.type_v = KVCacheDType::F16;
    (void)storage.init(kLayers, {kKvDim, kKvDim}, kMaxSeqLen, DeviceType::CUDA, cfg, kPageSize,
                        kMaxSeqs);
    storage.attach_working_set(0, true);
    std::vector<float> k(static_cast<size_t>(kPageSize) * kKvDim, 1.0f);
    std::vector<float> v(k.size(), 0.25f);
    for (int p = 0; p < kPages; ++p)
        for (int l = 0; l < kLayers; ++l)
            (void)write_rows_cuda(storage, l, 0, p * kPageSize, kPageSize, k, v);

    auto t0 = std::chrono::steady_clock::now();
    for (int p = kPages - 1; p >= 0; --p)
        for (int l = 0; l < kLayers; ++l) {
            std::vector<float> mk;
            (void)storage.seq_window_archive_page_mean_k(0, l, p, kKvDim, &mk);
        }
    const double cap_us = std::chrono::duration<double, std::micro>(
                              std::chrono::steady_clock::now() - t0).count();

    const int reps = 200;
    t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) {
        std::vector<float> q;
        (void)storage.get_window_mean_k(0, kKvDim, &q);
    }
    const double q_us = std::chrono::duration<double, std::micro>(
                            std::chrono::steady_clock::now() - t0).count() /
                        reps;
    printf("  CUDA capture(%d pages x %d layers)=%.1f us total  query=%.1f us/call "
           "(kv_dim=%d)\n",
           kPages, kLayers, cap_us, q_us, kKvDim);
}

}  // namespace

// Regression guard for a latent destructor bug: slab-adopted pages
// (owns_buffer_ == false) are freed by PagedKVStorage::free_layer_slabs_().
// A KVCacheStorage destructor that blindly cudaFree()s its interior pointer
// returns cudaErrorInvalidValue and leaves a sticky error poisoning all later
// CUDA calls. A bare init+destroy must therefore leave CUDA state clean.
void test_no_sticky_error_on_destroy() {
    printf("[kvmem-cuda] CUDA paged storage destroy leaves no sticky error\n");
    {
        PagedKVStorage s;
        KVCacheTypeConfig c;
        c.type_k = KVCacheDType::F16;
        c.type_v = KVCacheDType::F16;
        (void)s.init(kLayers, {kKvDim, kKvDim}, kMaxSeqLen, DeviceType::CUDA, c, kPageSize,
                     kMaxSeqs);
        check_no_cuda_error("CUDA paged init leaves no sticky error");
    }
    check_no_cuda_error("CUDA paged destroy leaves no sticky error (owns_buffer_)");
}

int main() {
    if (!cuda_available()) {
        printf("SKIP: no CUDA device available\n");
        return 0;
    }
    test_no_sticky_error_on_destroy();
    test_cuda_capture_and_query();
    test_cuda_semantic_recall_activates();
    test_cuda_query_perf();
    check_no_cuda_error("final CUDA error check");

    if (g_failures == 0) {
        printf("all KVMem CUDA query-side tests passed\n");
        return 0;
    }
    printf("%d KVMem CUDA query-side test(s) FAILED\n", g_failures);
    return 1;
}
