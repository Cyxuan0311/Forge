// Q4_K quantization ABSOLUTE-accuracy regression net.
//
// Why this test exists:
//   The pre-existing Q4_K tests (q4k-decode-poc, attention-backends) build their
//   reference by DEQUANTIZING THE SAME BYTES the kernel produced. That only
//   proves "fused == materialize"; a quantizer whose byte format does not match
//   any decoder is still perfectly self-consistent and passes them all. It did:
//   the old encoder wrote a "+8.5 zero point" with a non-standard qs interleave,
//   while every Q4_K decoder (GGUF weights, KV materialize, fused attention)
//   reads the standard GGUF block_q4_K layout. Real models produced garbage.
//
// What this test does instead:
//   * Builds an independent FP32 golden on the host (known values, ±, spikes).
//   * Quantizes with the production encoders (CUDA + CPU).
//   * Decodes the resulting BYTES with a STANDALONE GGUF block_q4_K decoder
//     written from the format spec (no Forge dequant call anywhere).
//   * Compares against the independent FP32 golden, with a bounded-error
//     criterion AND a DC-offset criterion (the old bug injected ~8.5*d).
//   * Cross-checks the production decoders against the same golden, so a
//     decoder-side regression cannot hide behind the standalone decoder.
//   * End-to-end: feeds the quantized KV to the fused Q4_K decode attention
//     kernel and compares to an independent CPU FP32 attention reference.
//   * Includes a "detector power" self-check: a synthetic legacy-style
//     (+8.5 zero point) block MUST be rejected by this very criterion.
//
// CUDA-only (registered inside the CUDA test block in CMakeLists.txt).

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "forge/cuda_kernels.h"
#include "forge/kv_cache.h"
#include "forge/kv_cache_dtype.h"
#include "forge/types.h"

using namespace forge;

static int g_fail = 0;
static int g_checks = 0;

#define CHECK(cond, msg)                                                \
    do {                                                                \
        ++g_checks;                                                     \
        if (!(cond)) {                                                  \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, (msg)); \
            ++g_fail;                                                   \
        } else {                                                        \
            std::printf("ok   %s\n", (msg));                            \
        }                                                               \
    } while (0)

// ---------------------------------------------------------------------------
// Standalone GGUF block_q4_K decoder (format spec, independent of Forge).
//   block (144 B / 256 elems): d[fp16] dmin[fp16] scales[12] qs[128]
//   decode: y = (d*sc_j)*q - (dmin*m_j), q in [0,15]
// ---------------------------------------------------------------------------
static float fp16_bits_to_float(uint16_t h) {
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
                m <<= 1;
                ++e;
            } while ((m & 0x400u) == 0);
            bits = sign | static_cast<uint32_t>(127 - 14 - e) << 23 | (m & 0x3FFu) << 13;
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | static_cast<uint32_t>(exp - 15 + 127) << 23 | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

static void standalone_get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// Decode `n` elements (n may be a non-multiple of 256; trailing padding ignored).
static std::vector<float> standalone_decode_q4_k(const uint8_t* q_data, int n) {
    constexpr int QK_K = 256;
    const int nb = (n + QK_K - 1) / QK_K;
    std::vector<float> out(static_cast<size_t>(n), 0.0f);
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = q_data + static_cast<size_t>(b) * 144;
        uint16_t d_bits, dm_bits;
        std::memcpy(&d_bits, bp, 2);
        std::memcpy(&dm_bits, bp + 2, 2);
        const float d = fp16_bits_to_float(d_bits);
        const float dmin = fp16_bits_to_float(dm_bits);
        const uint8_t* scales = bp + 4;
        const uint8_t* qs = bp + 16;
        int is = 0;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            standalone_get_scale_min_k4(is, scales, &sc1, &m1);
            standalone_get_scale_min_k4(is + 1, scales, &sc2, &m2);
            const float d1 = d * static_cast<float>(sc1);
            const float o1 = dmin * static_cast<float>(m1);
            const float d2 = d * static_cast<float>(sc2);
            const float o2 = dmin * static_cast<float>(m2);
            const int qoff = (j / 64) * 32;
            for (int l = 0; l < 32; ++l) {
                const int idx = b * QK_K + j + l;
                if (idx < n)
                    out[idx] = d1 * static_cast<float>(qs[qoff + l] & 0xF) - o1;
            }
            for (int l = 0; l < 32; ++l) {
                const int idx = b * QK_K + j + 32 + l;
                if (idx < n)
                    out[idx] = d2 * static_cast<float>(qs[qoff + l] >> 4) - o2;
            }
            is += 2;
        }
    }
    return out;
}

struct Acc {
    float max_abs = 0.0f;
    float mean = 0.0f;   // signed DC bias: the old bug showed up here
    float range = 0.0f;  // max(golden) - min(golden)
};

static Acc accuracy(const std::vector<float>& golden, const std::vector<float>& got) {
    Acc a;
    float lo = golden.empty() ? 0.0f : golden[0];
    float hi = lo;
    double sum = 0.0;
    for (size_t i = 0; i < golden.size(); ++i) {
        lo = std::min(lo, golden[i]);
        hi = std::max(hi, golden[i]);
        const float e = got[i] - golden[i];
        a.max_abs = std::max(a.max_abs, std::fabs(e));
        sum += e;
    }
    a.mean = golden.empty() ? 0.0f : static_cast<float>(sum / golden.size());
    a.range = hi - lo;
    return a;
}

// A 4-bit uniform quantizer has step = range/15; half-step = range/30.
// Allow fp16 scale rounding slack plus a small absolute floor.
static bool bounded(const Acc& a) {
    const float tol = a.range / 30.0f * 1.5f + 2e-3f * a.range + 1e-3f;
    return a.max_abs <= tol && std::fabs(a.mean) <= tol * 0.5f;
}

struct Rng {
    uint32_t s;
    explicit Rng(uint32_t seed) : s(seed) {}
    float next() {
        s = s * 1664525u + 1013904223u;
        return (static_cast<float>((s >> 8) & 0xFFFF) / 32768.0f) - 1.0f;
    }
};

static void* dev_alloc(size_t bytes) {
    void* p = nullptr;
    cudaMalloc(&p, bytes);
    return p;
}

// Quantize `num_rows` FP32 rows (each `row_len` elems) with the CUDA encoder.
static std::vector<uint8_t> cuda_quantize_rows(const std::vector<float>& x, int num_rows,
                                               int row_len) {
    const int nb = (row_len + 255) / 256;
    const size_t bytes = static_cast<size_t>(num_rows) * nb * 144;
    std::vector<uint8_t> q(bytes, 0);
    float* d_x = static_cast<float*>(dev_alloc(x.size() * sizeof(float)));
    uint8_t* d_q = static_cast<uint8_t*>(dev_alloc(bytes));
    cudaMemcpy(d_x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice);
    cuda::launch_quantize_q4_k_matrix(d_x, d_q, num_rows, row_len, 0);
    cudaDeviceSynchronize();
    cudaMemcpy(q.data(), d_q, bytes, cudaMemcpyDeviceToHost);
    cudaFree(d_x);
    cudaFree(d_q);
    return q;
}

static std::vector<uint8_t> cuda_quantize(const std::vector<float>& x, int n) {
    return cuda_quantize_rows(x, 1, n);
}

// Quantize with the CPU production encoder.
static std::vector<uint8_t> cpu_quantize(const std::vector<float>& x, int n) {
    const int nb = (n + 255) / 256;
    std::vector<uint8_t> q(static_cast<size_t>(nb) * 144, 0);
    KVCache::quantize_row(KVCacheDType::Q4_K, x.data(), q.data(), n);
    return q;
}

static void report(const std::string& tag, const Acc& a) {
    std::printf("     %-34s max=%.4e mean=%+.4e range=%.3f\n", tag.c_str(), a.max_abs, a.mean,
                a.range);
}

// Independent CPU FP32 attention (single decode query, GQA).
static std::vector<float> reference_attend(const std::vector<float>& q, const std::vector<float>& K,
                                           const std::vector<float>& V, int kv_len, int num_heads,
                                           int num_kv_heads, int head_dim) {
    const int groups = num_heads / num_kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    std::vector<float> out(static_cast<size_t>(num_heads) * head_dim, 0.0f);
    for (int h = 0; h < num_heads; ++h) {
        const int kvh = h / groups;
        std::vector<float> logits(kv_len);
        float mx = -1e30f;
        for (int j = 0; j < kv_len; ++j) {
            const float* krow = K.data() + (static_cast<size_t>(j) * num_kv_heads + kvh) * head_dim;
            float dot = 0.0f;
            for (int i = 0; i < head_dim; ++i)
                dot += q[static_cast<size_t>(h) * head_dim + i] * krow[i];
            logits[j] = dot * scale;
            mx = std::max(mx, logits[j]);
        }
        float sum = 0.0f;
        for (int j = 0; j < kv_len; ++j) {
            logits[j] = std::exp(logits[j] - mx);
            sum += logits[j];
        }
        for (int j = 0; j < kv_len; ++j) {
            const float* vrow = V.data() + (static_cast<size_t>(j) * num_kv_heads + kvh) * head_dim;
            const float p = logits[j] / sum;
            for (int i = 0; i < head_dim; ++i)
                out[static_cast<size_t>(h) * head_dim + i] += p * vrow[i];
        }
    }
    return out;
}

struct Case {
    std::string name;
    std::vector<float> x;
};

static std::vector<Case> make_cases() {
    std::vector<Case> cs;
    {  // mixed signs, several super-blocks + unaligned tail
        Case c{"mixed_256x4_plus_tail", {}};
        Rng r(20261111u);
        for (int i = 0; i < 1024 + 37; ++i)
            c.x.push_back(r.next() * 2.5f);
        cs.push_back(c);
    }
    {  // all positive (offset = 0 path)
        Case c{"all_positive", {}};
        Rng r(7u);
        for (int i = 0; i < 256; ++i)
            c.x.push_back(0.01f + std::fabs(r.next()) * 3.0f);
        cs.push_back(c);
    }
    {  // all negative (offset > 0 path)
        Case c{"all_negative", {}};
        Rng r(19u);
        for (int i = 0; i < 256; ++i)
            c.x.push_back(-0.01f - std::fabs(r.next()) * 3.0f);
        cs.push_back(c);
    }
    {  // single outlier (stresses the 4-bit dynamic range)
        Case c{"spike", {}};
        Rng r(23u);
        for (int i = 0; i < 256; ++i)
            c.x.push_back(r.next() * 0.05f);
        c.x[137] = 8.0f;
        cs.push_back(c);
    }
    {  // all zeros (degenerate block)
        Case c{"zeros", {}};
        c.x.assign(256, 0.0f);
        cs.push_back(c);
    }
    {  // small magnitude (fp16 scale rounding)
        Case c{"tiny", {}};
        Rng r(31u);
        for (int i = 0; i < 512; ++i)
            c.x.push_back(r.next() * 1e-2f);
        cs.push_back(c);
    }
    return cs;
}

int main() {
    std::printf("== Q4_K absolute accuracy: standalone GGUF decoder vs independent FP32 ==\n");
    for (const auto& c : make_cases()) {
        const int n = static_cast<int>(c.x.size());
        const auto q_cuda = cuda_quantize(c.x, n);
        const auto q_cpu = cpu_quantize(c.x, n);

        const Acc a_cuda = accuracy(c.x, standalone_decode_q4_k(q_cuda.data(), n));
        const Acc a_cpu = accuracy(c.x, standalone_decode_q4_k(q_cpu.data(), n));

        std::printf("-- %s (n=%d) --\n", c.name.c_str(), n);
        report("CUDA encoder / standalone decode", a_cuda);
        report("CPU  encoder / standalone decode", a_cpu);
        char msg[160];
        std::snprintf(msg, sizeof(msg), "%s: CUDA encoder bounded by 4-bit error", c.name.c_str());
        CHECK(bounded(a_cuda), msg);
        std::snprintf(msg, sizeof(msg), "%s: CPU encoder bounded by 4-bit error", c.name.c_str());
        CHECK(bounded(a_cpu), msg);

        // CPU and CUDA encoders must agree byte-for-byte (same format).
        bool identical = q_cuda.size() == q_cpu.size();
        for (size_t i = 0; identical && i < q_cuda.size(); ++i)
            identical = q_cuda[i] == q_cpu[i];
        std::snprintf(msg, sizeof(msg), "%s: CUDA/CPU encoders emit identical bytes",
                      c.name.c_str());
        CHECK(identical, msg);

        // Production CUDA dequant must also match the independent golden.
        std::vector<float> prod(static_cast<size_t>(n), 0.0f);
        {
            uint8_t* d_q = static_cast<uint8_t*>(dev_alloc(q_cuda.size()));
            float* d_out = static_cast<float*>(dev_alloc(prod.size() * sizeof(float)));
            cudaMemcpy(d_q, q_cuda.data(), q_cuda.size(), cudaMemcpyHostToDevice);
            cuda::launch_dequant_q4_k_matrix(d_q, d_out, 1, n, 0);
            cudaDeviceSynchronize();
            cudaMemcpy(prod.data(), d_out, prod.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaFree(d_q);
            cudaFree(d_out);
        }
        const Acc a_prod = accuracy(c.x, prod);
        report("CUDA encoder / production dequant", a_prod);
        std::snprintf(msg, sizeof(msg), "%s: production dequant bounded by 4-bit error",
                      c.name.c_str());
        CHECK(bounded(a_prod), msg);

        // Production CPU dequant (KVCache::dequantize_row) vs golden.
        std::vector<float> prod_cpu(static_cast<size_t>(n), 0.0f);
        KVCache::dequantize_row(KVCacheDType::Q4_K, q_cuda.data(), prod_cpu.data(), n);
        const Acc a_prod_cpu = accuracy(c.x, prod_cpu);
        report("CUDA encoder / CPU dequantize_row", a_prod_cpu);
        std::snprintf(msg, sizeof(msg), "%s: CPU dequant bounded by 4-bit error", c.name.c_str());
        CHECK(bounded(a_prod_cpu), msg);
    }

    // ---- End-to-end: fused Q4_K decode attention vs independent FP32 attention.
    // head_dim=256 means one Q4_K block per kv-head, so the row layout
    // [token][kv_head][144B] is identical whether we quantize one kv_dim-wide
    // row or num_kv_heads separate 256-element rows (same bytes). ----
    {
        const int head_dim = 256, num_kv_heads = 2, num_heads = 8, kv_len = 24;
        const int kv_dim = num_kv_heads * head_dim;
        Rng r(9127u);
        std::vector<float> Q(static_cast<size_t>(num_heads) * head_dim);
        std::vector<float> K(static_cast<size_t>(kv_len) * kv_dim);
        std::vector<float> V(static_cast<size_t>(kv_len) * kv_dim);
        for (auto& v : Q)
            v = r.next();
        for (auto& v : K)
            v = r.next();
        for (auto& v : V)
            v = r.next();

        const auto ref = reference_attend(Q, K, V, kv_len, num_heads, num_kv_heads, head_dim);
        const auto qK = cuda_quantize_rows(K, kv_len, kv_dim);
        const auto qV = cuda_quantize_rows(V, kv_len, kv_dim);
        const size_t q_row_size = static_cast<size_t>(num_kv_heads) * 144;

        std::vector<float> out(static_cast<size_t>(num_heads) * head_dim, 0.0f);
        float* d_Q = static_cast<float*>(dev_alloc(Q.size() * sizeof(float)));
        uint8_t* d_qK = static_cast<uint8_t*>(dev_alloc(qK.size()));
        uint8_t* d_qV = static_cast<uint8_t*>(dev_alloc(qV.size()));
        float* d_O = static_cast<float*>(dev_alloc(out.size() * sizeof(float)));
        cudaMemcpy(d_Q, Q.data(), Q.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_qK, qK.data(), qK.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_qV, qV.data(), qV.size(), cudaMemcpyHostToDevice);
        cuda::launch_fused_flash_attention_gqa_decode_q4_k(d_Q, d_qK, d_qV, d_O, kv_len, num_heads,
                                                           num_kv_heads, head_dim, q_row_size,
                                                           nullptr, 0);
        cudaDeviceSynchronize();
        cudaMemcpy(out.data(), d_O, out.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaFree(d_Q);
        cudaFree(d_qK);
        cudaFree(d_qV);
        cudaFree(d_O);

        float maxdiff = 0.0f, omax = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i) {
            maxdiff = std::max(maxdiff, std::fabs(ref[i] - out[i]));
            omax = std::max(omax, std::fabs(ref[i]));
        }
        const float wrel = maxdiff / (omax + 1e-3f);
        std::printf("-- end-to-end fused decode --\n");
        std::printf("     maxdiff=%.4e  weighted_rel=%.4e (omax=%.3f)\n", maxdiff, wrel, omax);
        CHECK(wrel < 0.12f, "fused Q4_K decode matches independent FP32 attention (4-bit tol)");
        CHECK(std::isfinite(maxdiff) && maxdiff < 1.0f, "fused Q4_K output finite and sane");
    }

    // ---- Detector-power self-check: the OLD "+8.5 zero point" encoding must
    // be rejected by this very criterion. Without this, a future regression
    // could make the test pass while the model outputs garbage again. ----
    {
        const int n = 256;
        std::vector<float> x(n);
        Rng r(4242u);
        float amax = 0.0f;
        for (int i = 0; i < n; ++i) {
            x[i] = r.next() * 2.0f;
            amax = std::max(amax, std::fabs(x[i]));
        }
        const float d = amax / 7.0f;
        std::vector<uint8_t> bad(144, 0);
        // d as fp16 (approximate is fine -- this block only needs to be WRONG).
        auto f2h = [](float f) -> uint16_t {
            uint32_t b;
            std::memcpy(&b, &f, 4);
            return static_cast<uint16_t>(((b >> 16) & 0x8000u) |
                                         ((((b >> 23) & 0xFFu) - 127 + 15) << 10) |
                                         ((b >> 13) & 0x3FFu));
        };
        const uint16_t d_bits = f2h(d);
        std::memcpy(bad.data(), &d_bits, 2);    // dmin = 0
        std::memset(bad.data() + 4, 0x01, 12);  // legacy scales fill
        for (int i = 0; i < 128; ++i) {         // legacy qs interleave + +8.5 zero point
            const float x0 = x[i] / d;
            const float x1 = x[i + 128] / d;
            const uint8_t q0 = static_cast<uint8_t>(std::min(15, std::max(0, (int)(x0 + 8.5f))));
            const uint8_t q1 = static_cast<uint8_t>(std::min(15, std::max(0, (int)(x1 + 8.5f))));
            bad[16 + i] = static_cast<uint8_t>(q0 | (q1 << 4));
        }
        const Acc a_bad = accuracy(x, standalone_decode_q4_k(bad.data(), n));
        report("LEGACY bad encoding (must FAIL)", a_bad);
        CHECK(!bounded(a_bad), "detector power: legacy +8.5 encoding is rejected");
        CHECK(std::fabs(a_bad.mean) > 0.1f * a_bad.range,
              "detector power: legacy encoding shows a large DC offset");
    }

    std::printf("\n%s (%d checks, %d failures)\n", g_fail == 0 ? "PASSED" : "FAILED", g_checks,
                g_fail);
    return g_fail == 0 ? 0 : 1;
}
