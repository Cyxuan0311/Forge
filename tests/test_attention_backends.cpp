// Multi-backend attention correctness sweep.
//
// Reuses the cache-build + CPU FP32 reference logic from test_mixed_attn.cpp, but
// instead of calling the fused launchers directly it drives the UNIFIED selector:
//
//   for each (KV-dtype config, head_dim, GQA geometry):
//     for each backend the capability table admits for that problem:
//       set FORGE_ATTN_BACKEND=<name>
//       assert choose_attention_backend(problem) == that backend   (override routing)
//       dispatch the chosen backend's kernel
//       assert output matches the CPU FP32 reference within tolerance
//     also run the AUTO pass (no override) and assert the default selection works
//
// This is the Forge analogue of flashinfer's test matrix: every concrete CUDA
// attention backend (fp32 materialize, fused fp16/q4_0/q8_0, fused mixed) is
// validated against one trusted reference, and additionally the FORGE_ATTN_BACKEND
// override is proven to (a) force the named backend when capable and (b) be
// ignored (not silently honoured) when the backend cannot serve the problem.
//
// Scope (skeleton): contiguous decode + paged Q4_K decode. Other Paged* backends
// and FP8 require page tables / scale buffers and are left as TODO. Prefill is
// not yet swept.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "forge/attention_backend.h"
#include "forge/kv_cache.h"
#include "forge/kv_cache_dtype.h"
#include "forge/types.h"

using namespace forge;

static int g_fail = 0;
static int g_checks = 0;

#define CHECK(cond, msg)                                              \
    do {                                                              \
        ++g_checks;                                                   \
        if (!(cond)) {                                                \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, msg); \
            ++g_fail;                                                 \
        } else {                                                      \
            std::printf("ok   %s\n", msg);                            \
        }                                                             \
    } while (0)

#ifdef USE_CUDA
#    include "forge/cuda_kernels.h"

// ---- borrowed verbatim from test_mixed_attn.cpp: dequant-convention-correct
//      cache build + CPU FP32 reference. See that file for the rationale (the
//      CUDA writer and reader for q4_0 disagree with the CPU pair, so the
//      reference MUST observe the engine's own dequant, never dequantize_row's
//      CPU convention).

static std::vector<float> reference_attend(const std::vector<float>& q,
                                           const std::vector<std::vector<float>>& k_rows,
                                           const std::vector<std::vector<float>>& v_rows,
                                           int num_kv_heads, int head_dim) {
    const int kv_len = static_cast<int>(k_rows.size());
    const int num_heads = static_cast<int>(q.size()) / head_dim;
    const int groups = num_heads / num_kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    std::vector<float> out(static_cast<size_t>(num_heads) * head_dim, 0.0f);
    for (int h = 0; h < num_heads; ++h) {
        const int kvh = h / groups;
        std::vector<float> logits(kv_len);
        float mx = -1e30f;
        for (int j = 0; j < kv_len; ++j) {
            const float* krow = k_rows[j].data() + static_cast<size_t>(kvh) * head_dim;
            float d = 0.0f;
            for (int i = 0; i < head_dim; ++i)
                d += q[h * head_dim + i] * krow[i];
            logits[j] = d * scale;
            mx = std::max(mx, logits[j]);
        }
        float sum = 0.0f;
        for (int j = 0; j < kv_len; ++j)
            logits[j] = std::exp(logits[j] - mx), sum += logits[j];
        for (int j = 0; j < kv_len; ++j)
            logits[j] /= sum;
        for (int j = 0; j < kv_len; ++j) {
            const float* vrow = v_rows[j].data() + static_cast<size_t>(kvh) * head_dim;
            const float p = logits[j];
            for (int i = 0; i < head_dim; ++i)
                out[h * head_dim + i] += p * vrow[i];
        }
    }
    return out;
}

struct Rng {
    uint32_t s;
    explicit Rng(uint32_t seed) : s(seed) {}
    float next() {
        s = s * 1664525u + 1013904223u;
        return (static_cast<float>((s >> 8) & 0xFFFF) / 32768.0f) - 1.0f;
    }
};

static void quantize_row_engine(KVCacheDType dt, const float* src, uint8_t* dst, int n) {
    switch (dt) {
    case KVCacheDType::F16:
        cuda::launch_quantize_f16_matrix(src, dst, 1, n, 0);
        return;
    case KVCacheDType::Q8_0:
        cuda::launch_quantize_q8_0_matrix(src, dst, 1, n, 0);
        return;
    case KVCacheDType::Q4_0:
        cuda::launch_quantize_q4_0_matrix(src, dst, 1, n, 0);
        return;
    case KVCacheDType::Q4_K:
        cuda::launch_quantize_q4_k_matrix(src, dst, 1, n, 0);
        return;
    default:
        break;
    }
    KVCache::quantize_row(dt, src, dst, n);
}

static float fp16_to_float_cpu(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t man = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            int e = -1;
            uint32_t m = man;
            do {
                ++e;
                m <<= 1;
            } while ((m & 0x400u) == 0);
            bits = sign | (static_cast<uint32_t>(127 - 15 - e) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

static void dequantize_as_engine_reads(KVCacheDType dt, const uint8_t* src, float* out, int n) {
    if (dt == KVCacheDType::Q4_0) {
        const int nb = (n + 31) / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* bp = src + b * 18;
            float d = fp16_to_float_cpu(*reinterpret_cast<const uint16_t*>(bp));
            const uint8_t* qs = bp + 2;
            const int start = b * 32, end = std::min(start + 32, n);
            for (int i = 0; i < 16; ++i) {
                const int i0 = start + i, i1 = start + i + 16;
                if (i0 < end)
                    out[i0] = static_cast<float>((qs[i] & 0x0F) - 8) * d;
                if (i1 < end)
                    out[i1] = static_cast<float>((qs[i] >> 4) - 8) * d;
            }
        }
        return;
    }
    KVCache::dequantize_row(dt, src, out, n);
}

static int fmt_code(KVCacheDType d) {
    switch (d) {
    case KVCacheDType::Q8_0:
        return 0;
    case KVCacheDType::Q4_0:
        return 1;
    case KVCacheDType::F16:
        return 2;
    default:
        return -1;
    }
}

static const char* dt_name(KVCacheDType d) {
    switch (d) {
    case KVCacheDType::FP32:
        return "fp32";
    case KVCacheDType::F16:
        return "f16";
    case KVCacheDType::Q8_0:
        return "q8_0";
    case KVCacheDType::Q4_0:
        return "q4_0";
    case KVCacheDType::Q4_K:
        return "q4_k";
    default:
        return "?";
    }
}

static float tol_for(CudaAttnBackend b) {
    switch (b) {
    case CudaAttnBackend::Fp32Materialize:
        return 5e-3f;  // fp32 kernel vs fp32 ref
    case CudaAttnBackend::FusedFp16:
        return 2e-2f;  // fp16 rounding
    case CudaAttnBackend::FusedQ4_0:
    case CudaAttnBackend::FusedQ8_0:
    case CudaAttnBackend::FusedQ4_K:
    case CudaAttnBackend::FusedMixed:
        return 2e-2f;  // coarse-format floor
    default:
        return 2e-2f;
    }
}

// Dispatch the concrete kernel for `backend`. Returns false if the kernel refuses
// the combination (e.g. mixed at an unsupported head_dim).
static bool dispatch_backend(CudaAttnBackend backend, const float* d_q, float* d_o,
                             const uint8_t* d_kq, const uint8_t* d_vq, const float* d_kf,
                             const float* d_vf, size_t kstride, size_t vstride, KVCacheDType tk,
                             KVCacheDType tv, int kv_len, int nh, int nkv, int head_dim) {
    switch (backend) {
    case CudaAttnBackend::Fp32Materialize:
        cuda::launch_flash_attention_gqa_decode(d_q, d_kf, d_vf, d_o, kv_len, nh, nkv, head_dim,
                                                nullptr);
        return true;
    case CudaAttnBackend::FusedFp16:
        cuda::launch_fused_flash_attention_gqa_decode_f16(d_q, d_kq, d_vq, d_o, kv_len, nh, nkv,
                                                          head_dim, kstride);
        return true;
    case CudaAttnBackend::FusedQ4_0:
        cuda::launch_fused_flash_attention_gqa_decode_q4_0(d_q, d_kq, d_vq, d_o, kv_len, nh, nkv,
                                                           head_dim, kstride);
        return true;
    case CudaAttnBackend::FusedQ8_0:
        cuda::launch_fused_flash_attention_gqa_decode_q8_0(d_q, d_kq, d_vq, d_o, kv_len, nh, nkv,
                                                           head_dim, kstride);
        return true;
    case CudaAttnBackend::FusedQ4_K:
        cuda::launch_fused_flash_attention_gqa_decode_q4_k(d_q, d_kq, d_vq, d_o, kv_len, nh, nkv,
                                                           head_dim, kstride);
        return true;
    case CudaAttnBackend::FusedMixed:
        return cuda::launch_fused_flash_attention_gqa_decode_mixed(d_q, d_kq, d_vq, d_o, kv_len, nh,
                                                                   nkv, head_dim, kstride, vstride,
                                                                   fmt_code(tk), fmt_code(tv));
    default:
        return false;
    }
}

// One (KV config, head_dim, geometry) cell. Sweeps every capable backend via the
// override, then the AUTO selection.
static void run_config(KVCacheDType tk, KVCacheDType tv, int head_dim, int nkv, int nh,
                       int kv_len) {
    const int kv_dim = nkv * head_dim;
    const int blocks = nkv * kv_len;
    Rng rng(0x5eed1234u ^ static_cast<uint32_t>(tk) ^ (static_cast<uint32_t>(tv) << 8) ^
            static_cast<uint32_t>(head_dim));

    std::vector<float> kf(static_cast<size_t>(blocks) * kv_dim);
    std::vector<float> vf(static_cast<size_t>(blocks) * kv_dim);
    for (auto& x : kf)
        x = rng.next();
    for (auto& x : vf)
        x = rng.next();

    const size_t kstride = KVCache::block_nbytes(tk, kv_dim);
    const size_t vstride = KVCache::block_nbytes(tv, kv_dim);
    std::vector<uint8_t> kq(blocks * kstride), vq(blocks * vstride);
    for (int r = 0; r < blocks; ++r) {
        quantize_row_engine(tk, kf.data() + static_cast<size_t>(r) * kv_dim,
                            kq.data() + static_cast<size_t>(r) * kstride, kv_dim);
        quantize_row_engine(tv, vf.data() + static_cast<size_t>(r) * kv_dim,
                            vq.data() + static_cast<size_t>(r) * vstride, kv_dim);
    }
    // fp32 dequantized view (for the materialize backend + the reference).
    std::vector<float> kfp(static_cast<size_t>(blocks) * kv_dim);
    std::vector<float> vfp(static_cast<size_t>(blocks) * kv_dim);
    std::vector<std::vector<float>> k_rows(kv_len), v_rows(kv_len);
    for (int j = 0; j < kv_len; ++j) {
        k_rows[j].resize(kv_dim);
        v_rows[j].resize(kv_dim);
        dequantize_as_engine_reads(tk, kq.data() + static_cast<size_t>(j) * kstride,
                                   k_rows[j].data(), kv_dim);
        dequantize_as_engine_reads(tv, vq.data() + static_cast<size_t>(j) * vstride,
                                   v_rows[j].data(), kv_dim);
        std::memcpy(kfp.data() + static_cast<size_t>(j) * kv_dim, k_rows[j].data(),
                    static_cast<size_t>(kv_dim) * sizeof(float));
        std::memcpy(vfp.data() + static_cast<size_t>(j) * kv_dim, v_rows[j].data(),
                    static_cast<size_t>(kv_dim) * sizeof(float));
    }

    std::vector<float> q(static_cast<size_t>(nh) * head_dim);
    for (auto& x : q)
        x = rng.next();

    uint8_t *d_kq = nullptr, *d_vq = nullptr;
    float *d_kf = nullptr, *d_vf = nullptr, *d_q = nullptr, *d_o = nullptr;
    cudaMalloc(&d_kq, kq.size());
    cudaMalloc(&d_vq, vq.size());
    cudaMalloc(&d_kf, kfp.size() * sizeof(float));
    cudaMalloc(&d_vf, vfp.size() * sizeof(float));
    cudaMalloc(&d_q, q.size() * sizeof(float));
    cudaMalloc(&d_o, static_cast<size_t>(nh) * head_dim * sizeof(float));
    cudaMemcpy(d_kq, kq.data(), kq.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_vq, vq.data(), vq.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_kf, kfp.data(), kfp.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_vf, vfp.data(), vfp.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_q, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_o, 0, static_cast<size_t>(nh) * head_dim * sizeof(float));

    const std::vector<float> ref = reference_attend(q, k_rows, v_rows, nkv, head_dim);

    const AttnProblem p{DeviceType::CUDA, DataType::FP32, tk, tv, head_dim, false, false, false};
    const CudaAttnBackend targets[] = {
        CudaAttnBackend::Fp32Materialize, CudaAttnBackend::FusedFp16, CudaAttnBackend::FusedQ4_0,
        CudaAttnBackend::FusedQ8_0,       CudaAttnBackend::FusedQ4_K, CudaAttnBackend::FusedMixed};
    char msg[192];
    for (auto backend : targets) {
        if (!backend_capable(backend, p))
            continue;  // skip what the table rejects
        setenv("FORGE_ATTN_BACKEND", attn_backend_name(backend), 1);
        const CudaAttnBackend chosen = choose_attention_backend(p);
        std::snprintf(msg, sizeof(msg), "override %s -> %s for %s/%s hd=%d heads=%d kv_heads=%d",
                      attn_backend_name(backend), attn_backend_name(chosen), dt_name(tk),
                      dt_name(tv), head_dim, nh, nkv);
        CHECK(chosen == backend, msg);  // override must force the named backend
        if (chosen != backend)
            continue;

        const bool launched = dispatch_backend(backend, d_q, d_o, d_kq, d_vq, d_kf, d_vf, kstride,
                                               vstride, tk, tv, kv_len, nh, nkv, head_dim);
        std::snprintf(msg, sizeof(msg), "%s launches for %s/%s hd=%d", attn_backend_name(backend),
                      dt_name(tk), dt_name(tv), head_dim);
        CHECK(launched, msg);
        if (!launched)
            continue;
        cudaDeviceSynchronize();

        std::vector<float> got(static_cast<size_t>(nh) * head_dim);
        cudaMemcpy(got.data(), d_o, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
        float worst = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i)
            worst = std::max(worst, std::fabs(got[i] - ref[i]));
        std::snprintf(
            msg, sizeof(msg), "%s matches CPU ref (%.2e) for %s/%s hd=%d heads=%d kv_heads=%d",
            attn_backend_name(backend), worst, dt_name(tk), dt_name(tv), head_dim, nh, nkv);
        CHECK(worst < tol_for(backend), msg);
        cudaMemset(d_o, 0, static_cast<size_t>(nh) * head_dim * sizeof(float));
    }

    // AUTO pass: no override. The natural selection must also produce correct output.
    unsetenv("FORGE_ATTN_BACKEND");
    const CudaAttnBackend auto_b = choose_attention_backend(p);
    if (auto_b == CudaAttnBackend::Unsupported) {
        std::snprintf(msg, sizeof(msg), "auto selects a backend for %s/%s hd=%d", dt_name(tk),
                      dt_name(tv), head_dim);
        CHECK(false, msg);
    } else {
        const bool launched = dispatch_backend(auto_b, d_q, d_o, d_kq, d_vq, d_kf, d_vf, kstride,
                                               vstride, tk, tv, kv_len, nh, nkv, head_dim);
        std::snprintf(msg, sizeof(msg), "auto %s launches for %s/%s hd=%d",
                      attn_backend_name(auto_b), dt_name(tk), dt_name(tv), head_dim);
        CHECK(launched, msg);
        if (launched) {
            cudaDeviceSynchronize();
            std::vector<float> got(static_cast<size_t>(nh) * head_dim);
            cudaMemcpy(got.data(), d_o, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
            float worst = 0.0f;
            for (size_t i = 0; i < ref.size(); ++i)
                worst = std::max(worst, std::fabs(got[i] - ref[i]));
            std::snprintf(msg, sizeof(msg),
                          "auto %s matches CPU ref (%.2e) for %s/%s hd=%d heads=%d kv_heads=%d",
                          attn_backend_name(auto_b), worst, dt_name(tk), dt_name(tv), head_dim, nh,
                          nkv);
            CHECK(worst < tol_for(auto_b), msg);
        }
    }

    cudaFree(d_kq);
    cudaFree(d_vq);
    cudaFree(d_kf);
    cudaFree(d_vf);
    cudaFree(d_q);
    cudaFree(d_o);
}

// Paged Q4_K decode: the paged kernel must read the same Q4_K bytes as the
// contiguous fused kernel (when the page table points at the same memory) and
// therefore produce a bit-identical result. This exercises the page-table
// traversal + Q4_K block dequant in launch_paged_flash_attention_gqa_decode_q4_k,
// which fills the contiguous-only gap left by the main matrix (TODO at file top).
static void test_paged_q4_k_decode() {
    const int head_dim = 256;  // PagedQ4_K requires HEAD_DIM a multiple of 256
    const KVCacheDType dt = KVCacheDType::Q4_K;
    struct Geo {
        int nkv, nh, kv_len;
    };
    const Geo geos[] = {{4, 8, 64}, {1, 8, 64}, {4, 4, 128}};
    char msg[256];
    for (auto& g : geos) {
        const int nkv = g.nkv, nh = g.nh, kv_len = g.kv_len;
        const int kv_dim = nkv * head_dim;
        Rng rng(0xa11ce ^ static_cast<uint32_t>(nkv) ^ (static_cast<uint32_t>(nh) << 8) ^
                (static_cast<uint32_t>(kv_len) << 16));

        std::vector<float> kf(static_cast<size_t>(kv_len) * kv_dim);
        std::vector<float> vf(static_cast<size_t>(kv_len) * kv_dim);
        for (auto& x : kf)
            x = rng.next();
        for (auto& x : vf)
            x = rng.next();

        const size_t kstride = KVCache::block_nbytes(dt, kv_dim);
        const size_t vstride = kstride;
        std::vector<uint8_t> kq(static_cast<size_t>(kv_len) * kstride);
        std::vector<uint8_t> vq(static_cast<size_t>(kv_len) * vstride);
        for (int r = 0; r < kv_len; ++r) {
            quantize_row_engine(dt, kf.data() + static_cast<size_t>(r) * kv_dim,
                                kq.data() + static_cast<size_t>(r) * kstride, kv_dim);
            quantize_row_engine(dt, vf.data() + static_cast<size_t>(r) * kv_dim,
                                vq.data() + static_cast<size_t>(r) * vstride, kv_dim);
        }

        std::vector<float> q(static_cast<size_t>(nh) * head_dim);
        for (auto& x : q)
            x = rng.next();

        uint8_t *d_kq = nullptr, *d_vq = nullptr;
        float *d_q = nullptr, *d_o_gold = nullptr, *d_o_paged = nullptr;
        cudaMalloc(&d_kq, kq.size());
        cudaMalloc(&d_vq, vq.size());
        cudaMalloc(&d_q, q.size() * sizeof(float));
        cudaMalloc(&d_o_gold, static_cast<size_t>(nh) * head_dim * sizeof(float));
        cudaMalloc(&d_o_paged, static_cast<size_t>(nh) * head_dim * sizeof(float));
        cudaMemcpy(d_kq, kq.data(), kq.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_vq, vq.data(), vq.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_q, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice);

        // Contiguous fused Q4_K gold (already validated against CPU ref by run_config).
        cudaMemset(d_o_gold, 0, static_cast<size_t>(nh) * head_dim * sizeof(float));
        cuda::launch_fused_flash_attention_gqa_decode_q4_k(d_q, d_kq, d_vq, d_o_gold, kv_len, nh,
                                                           nkv, head_dim, kstride);
        cudaDeviceSynchronize();

        // Paged layout: split the same contiguous buffer into 2 pages via a page
        // table (page_size = kv_len/2). No data copy -- only page base pointers,
        // so the bytes the paged kernel reads are identical to the contiguous one.
        const int num_pages = 2;
        const int page_size = kv_len / num_pages;
        std::vector<void*> h_kpages(num_pages), h_vpages(num_pages);
        for (int pi = 0; pi < num_pages; ++pi) {
            h_kpages[pi] = d_kq + static_cast<size_t>(pi) * page_size * kstride;
            h_vpages[pi] = d_vq + static_cast<size_t>(pi) * page_size * vstride;
        }
        void* d_kpages = nullptr;
        void* d_vpages = nullptr;
        cudaMalloc(&d_kpages, num_pages * sizeof(void*));
        cudaMalloc(&d_vpages, num_pages * sizeof(void*));
        cudaMemcpy(d_kpages, h_kpages.data(), num_pages * sizeof(void*), cudaMemcpyHostToDevice);
        cudaMemcpy(d_vpages, h_vpages.data(), num_pages * sizeof(void*), cudaMemcpyHostToDevice);
        std::vector<int32_t> h_page_ids(kv_len);
        for (int j = 0; j < kv_len; ++j)
            h_page_ids[j] = j / page_size;
        int32_t* d_page_ids = nullptr;
        cudaMalloc(&d_page_ids, kv_len * sizeof(int32_t));
        cudaMemcpy(d_page_ids, h_page_ids.data(), kv_len * sizeof(int32_t), cudaMemcpyHostToDevice);

        cudaMemset(d_o_paged, 0, static_cast<size_t>(nh) * head_dim * sizeof(float));
        cuda::launch_paged_flash_attention_gqa_decode_q4_k(
            d_q, (void* const*)d_kpages, (void* const*)d_vpages, d_page_ids, d_o_paged, kv_len, nh,
            nkv, head_dim, page_size, kstride, nullptr, 0, 0);
        cudaDeviceSynchronize();

        std::vector<float> gold(static_cast<size_t>(nh) * head_dim);
        std::vector<float> paged(static_cast<size_t>(nh) * head_dim);
        cudaMemcpy(gold.data(), d_o_gold, gold.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(paged.data(), d_o_paged, paged.size() * sizeof(float), cudaMemcpyDeviceToHost);

        float worst = 0.0f;
        for (size_t i = 0; i < gold.size(); ++i)
            worst = std::max(worst, std::fabs(gold[i] - paged[i]));
        std::snprintf(msg, sizeof(msg),
                      "paged q4_k == contiguous fused q4_k (%.2e) nkv=%d nh=%d kv_len=%d", worst,
                      nkv, nh, kv_len);
        CHECK(worst < 1e-5f, msg);

        cudaFree(d_kq);
        cudaFree(d_vq);
        cudaFree(d_q);
        cudaFree(d_o_gold);
        cudaFree(d_o_paged);
        cudaFree(d_kpages);
        cudaFree(d_vpages);
        cudaFree(d_page_ids);
    }
}

// Byte-exact comparison of the paged Q4_K write (launch_kv_scatter ->
// quantize_row_q4_k) against the contiguous Q4_K write (launch_quantize_q4_k_matrix).
// The decode kernel is validated bit-identically elsewhere; if the paged WRITE
// diverges from the contiguous write, the stored bytes differ and decode diverges.
// Covers both the aligned envelope (HEAD_DIM==256, where the fused/paged Q4_K
// decode kernels actually run) and an off-envelope dim (HEAD_DIM==160, where the
// store still packs a partial trailing super-block and the paged writer must
// match the contiguous writer byte-for-byte so the materialize fallback is exact).
static void test_paged_q4_k_write_matches_contig() {
    struct Geo {
        int head_dim, nkv;
    };
    const Geo geos[] = {{256, 4}, {160, 4}};
    const int rows = 16;
    const KVCacheDType dt = KVCacheDType::Q4_K;
    char msg[256];
    for (auto& g : geos) {
        const int head_dim = g.head_dim, nkv = g.nkv;
        const int kv_dim = nkv * head_dim;
        Rng rng(0xb1a5 ^ static_cast<uint32_t>(head_dim));
        std::vector<float> fp(static_cast<size_t>(rows) * kv_dim);
        for (auto& x : fp)
            x = rng.next();

        const size_t rb = KVCache::block_nbytes(dt, kv_dim);
        std::vector<uint8_t> contig(static_cast<size_t>(rows) * rb);
        std::vector<uint8_t> paged(static_cast<size_t>(rows) * rb);

        uint8_t *d_c = nullptr, *d_kp = nullptr, *d_vp = nullptr;
        float* d_fp = nullptr;
        cudaMalloc(&d_fp, fp.size() * sizeof(float));
        cudaMalloc(&d_c, contig.size());
        cudaMalloc(&d_kp, paged.size());
        cudaMalloc(&d_vp, paged.size());
        cudaMemcpy(d_fp, fp.data(), fp.size() * sizeof(float), cudaMemcpyHostToDevice);

        cuda::launch_quantize_q4_k_matrix(d_fp, d_c, rows, kv_dim, 0);

        std::vector<void*> h_kpages = {d_kp}, h_vpages = {d_vp};
        void *d_kpages = nullptr, *d_vpages = nullptr;
        cudaMalloc(&d_kpages, sizeof(void*));
        cudaMalloc(&d_vpages, sizeof(void*));
        cudaMemcpy(d_kpages, h_kpages.data(), sizeof(void*), cudaMemcpyHostToDevice);
        cudaMemcpy(d_vpages, h_vpages.data(), sizeof(void*), cudaMemcpyHostToDevice);
        std::vector<int32_t> page_ids(rows, 0);  // all tokens map to page 0
        int32_t* d_page_ids = nullptr;
        cudaMalloc(&d_page_ids, rows * sizeof(int32_t));
        cudaMemcpy(d_page_ids, page_ids.data(), rows * sizeof(int32_t), cudaMemcpyHostToDevice);
        cuda::launch_kv_scatter(d_fp, d_fp, reinterpret_cast<void* const*>(d_kpages),
                                reinterpret_cast<void* const*>(d_vpages), d_page_ids, rows, 0, rows,
                                kv_dim, rb, rb, dt, dt, 0);
        cudaDeviceSynchronize();

        std::vector<uint8_t> c2(contig.size()), p2(paged.size());
        cudaMemcpy(c2.data(), d_c, contig.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(p2.data(), d_kp, paged.size(), cudaMemcpyDeviceToHost);

        size_t ndiff = 0;
        for (size_t i = 0; i < contig.size(); ++i)
            if (c2[i] != p2[i])
                ++ndiff;
        std::snprintf(
            msg, sizeof(msg),
            "paged q4_k write == contiguous q4_k write (byte diffs=%zu of %zu) hd=%d nkv=%d", ndiff,
            contig.size(), head_dim, nkv);
        CHECK(ndiff == 0, msg);

        cudaFree(d_fp);
        cudaFree(d_c);
        cudaFree(d_kp);
        cudaFree(d_vp);
        cudaFree(d_kpages);
        cudaFree(d_vpages);
        cudaFree(d_page_ids);
    }
}

// The override must be IGNORED (not silently honoured) when the forced backend
// cannot serve the problem -- a typo must not pick an unsupported kernel.
static void test_override_guard() {
    // f16/f16 KV: forcing fused_q4_0 (incapable for f16) must NOT select it.
    const AttnProblem p{DeviceType::CUDA,
                        DataType::FP32,
                        KVCacheDType::F16,
                        KVCacheDType::F16,
                        128,
                        false,
                        false,
                        false};
    setenv("FORGE_ATTN_BACKEND", "fused_q4_0", 1);
    const CudaAttnBackend chosen = choose_attention_backend(p);
    CHECK(chosen != CudaAttnBackend::FusedQ4_0,
          "override fused_q4_0 on f16/f16 is ignored (incapable)");
    unsetenv("FORGE_ATTN_BACKEND");

    // Asymmetric q8_0/f16 at head_dim 256: fused_mixed is incapable (mixed caps
    // are {64,96,128}) -> override must be ignored, not forced.
    const AttnProblem p2{DeviceType::CUDA,
                         DataType::FP32,
                         KVCacheDType::Q8_0,
                         KVCacheDType::F16,
                         256,
                         false,
                         false,
                         false};
    setenv("FORGE_ATTN_BACKEND", "fused_mixed", 1);
    const CudaAttnBackend chosen2 = choose_attention_backend(p2);
    CHECK(chosen2 != CudaAttnBackend::FusedMixed,
          "override fused_mixed at hd=256 is ignored (incapable)");
    unsetenv("FORGE_ATTN_BACKEND");

    // Q4_K fused decode is HEAD_DIM==256 only; forcing fused_q4_k on Q4_K at
    // head_dim 128 must be ignored (incapable), proving the layout-fallback
    // decision is enforced through the override mechanism too.
    const AttnProblem p4{DeviceType::CUDA,
                         DataType::FP32,
                         KVCacheDType::Q4_K,
                         KVCacheDType::Q4_K,
                         128,
                         false,
                         false,
                         false};
    setenv("FORGE_ATTN_BACKEND", "fused_q4_k", 1);
    const CudaAttnBackend chosen4 = choose_attention_backend(p4);
    CHECK(chosen4 != CudaAttnBackend::FusedQ4_K,
          "override fused_q4_k on q4_k hd=128 is ignored (incapable @hd!=256)");
    unsetenv("FORGE_ATTN_BACKEND");

    // Unknown token must be ignored too.
    const AttnProblem p3{DeviceType::CUDA,
                         DataType::FP32,
                         KVCacheDType::F16,
                         KVCacheDType::F16,
                         128,
                         false,
                         false,
                         false};
    setenv("FORGE_ATTN_BACKEND", "not_a_real_backend", 1);
    const CudaAttnBackend chosen3 = choose_attention_backend(p3);
    CHECK(chosen3 == CudaAttnBackend::FusedFp16,
          "unknown override token ignored -> default fused_fp16 for f16/f16");
    unsetenv("FORGE_ATTN_BACKEND");
}
#endif  // USE_CUDA

int main() {
    std::printf("=== forge-attention-backends-test ===\n");
#ifdef USE_CUDA
    // KV dtype configs: symmetric {fp32,f16,q8_0,q4_0} + asymmetric mixed pairs.
    const KVCacheDType cfg_k[] = {KVCacheDType::FP32, KVCacheDType::F16,  KVCacheDType::Q8_0,
                                  KVCacheDType::Q4_0, KVCacheDType::Q8_0, KVCacheDType::F16,
                                  KVCacheDType::Q4_0, KVCacheDType::F16,  KVCacheDType::Q4_K};
    const KVCacheDType cfg_v[] = {KVCacheDType::FP32, KVCacheDType::F16,  KVCacheDType::Q8_0,
                                  KVCacheDType::Q4_0, KVCacheDType::F16,  KVCacheDType::Q8_0,
                                  KVCacheDType::F16,  KVCacheDType::Q4_0, KVCacheDType::Q4_K};
    const int ncfg = static_cast<int>(sizeof(cfg_k) / sizeof(cfg_k[0]));
    // Fused/mixed kernel head_dim set proven by test_mixed_attn: {64,96,128}.
    // 256 is intentionally excluded from the main matrix — the capability table
    // (backend_capable) admits 256 for the fused backends, but the fp16 fused
    // decode kernel's actual coverage is TODO(M5) to tighten; see the host-level
    // 256 gate exercised by test_override_guard. Fp32Materialize@256 is covered
    // there too.
    const int head_dims[] = {64, 96, 128};
    const int geoms[][2] = {{2, 16}, {16, 16}, {4, 16}};  // {kv_heads, heads}
    const int kv_len = 37;

    for (int c = 0; c < ncfg; ++c) {
        for (int hd : head_dims) {
            for (auto& g : geoms) {
                run_config(cfg_k[c], cfg_v[c], hd, g[0], g[1], kv_len);
            }
        }
    }

    // Q4_K fused decode is implemented for HEAD_DIM==256 only (the 256-element
    // Q4_K super-block aligns with per-kv-head boundaries exactly when HEAD_DIM is
    // a multiple of 256; HEAD_DIM<256 Q4_K keeps the FP32 materialize route, which
    // the matrix above already covers via the FusedQ4_K-skip / AUTO->Fp32Materialize
    // path). This dedicated loop exercises the fused decode kernel end-to-end.
    for (auto& g : geoms) {
        run_config(KVCacheDType::Q4_K, KVCacheDType::Q4_K, 256, g[0], g[1], kv_len);
    }

    test_paged_q4_k_decode();
    test_paged_q4_k_write_matches_contig();

    std::printf("\n--- FORGE_ATTN_BACKEND override guards ---\n");
    test_override_guard();
#else
    std::printf("NOTE: built without CUDA; nothing to check\n");
#endif
    std::printf("\n=== %d/%d checks passed ===\n", g_checks - g_fail, g_checks);
    return g_fail == 0 ? 0 : 1;
}
