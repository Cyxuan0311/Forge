// Q4_K / Q5_K / Q6_K load-side requant: encode (CPU) -> GGUF block -> decode.
//
// Regression net for the mixed-precision `--quant-policy` requant path.
// A self-consistent but layout-wrong encoder (or a row-offset bug) passes any
// "encode then decode with the same code" test and produces garbage models.
// So this test:
//   * builds the requant input from an INDEPENDENT FP32 golden, quantized to Q4_K
//     with the already-trusted KVCache Q4_K encoder;
//   * dequantizes that source to get the EXACT FP32 the requant encoder sees
//     (the correct oracle for the requant step);
//   * requants Q4_K -> Q4_K / Q5_K / Q6_K through the PRODUCTION requant_tensor;
//   * decodes the resulting BYTES with STANDALONE GGUF block decoders written
//     from the format spec (no Forge dequant call) and compares to the oracle;
//   * cross-checks Forge's production decoder (get_dequant_row_fn) too;
//   * includes MULTI-ROW tensors to permanently catch the per-row dst offset bug;
//   * includes a detector-power self-check (scale-corrupted block must fail).
//
// Host-only (no CUDA). Runs on every PR runner.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "forge/kv_cache.h"
#include "forge/kv_cache_dtype.h"
#include "forge/quant_policy.h"
#include "forge/quant_traits.h"
#include "forge/tensor.h"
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

static float h2f(uint16_t h) {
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
            bits = sign | (static_cast<uint32_t>(127 - 14 - e) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | (static_cast<uint32_t>(exp - 15 + 127) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// K4 scale/min extraction (Q4_K/Q5_K share this 12-byte packed layout).
static void scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// ---- Standalone GGUF block_q4_K decoder (144 B / 256 elems) ----
static void decode_q4_k(const uint8_t* p, int n, std::vector<float>& out) {
    constexpr int QK = 256, BS = 144;
    for (int b = 0; b < (n + QK - 1) / QK; ++b) {
        const uint8_t* bp = p + static_cast<size_t>(b) * BS;
        uint16_t db, mb;
        std::memcpy(&db, bp, 2);
        std::memcpy(&mb, bp + 2, 2);
        const float d = h2f(db), dmin = h2f(mb);
        const uint8_t *scales = bp + 4, *qs = bp + 16;
        int is = 0;
        for (int j = 0; j < QK; j += 64) {
            uint8_t s1, m1, s2, m2;
            scale_min_k4(is, scales, &s1, &m1);
            scale_min_k4(is + 1, scales, &s2, &m2);
            const float d1 = d * s1, o1 = dmin * m1, d2 = d * s2, o2 = dmin * m2;
            for (int l = 0; l < 32; ++l) {
                const int a = b * QK + j + l, c = b * QK + j + 32 + l;
                if (a < n)
                    out[a] = d1 * float(qs[l] & 0xF) - o1;
                if (c < n)
                    out[c] = d2 * float(qs[l] >> 4) - o2;
            }
            qs += 32;
            is += 2;
        }
    }
}

// ---- Standalone GGUF block_q5_K decoder (176 B / 256 elems) ----
static void decode_q5_k(const uint8_t* p, int n, std::vector<float>& out) {
    constexpr int QK = 256, BS = 176;
    for (int b = 0; b < (n + QK - 1) / QK; ++b) {
        const uint8_t* bp = p + static_cast<size_t>(b) * BS;
        uint16_t db, mb;
        std::memcpy(&db, bp, 2);
        std::memcpy(&mb, bp + 2, 2);
        const float d = h2f(db), dmin = h2f(mb);
        const uint8_t *scales = bp + 4, *qh = bp + 16, *qs = bp + 48;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < QK; j += 64) {
            uint8_t s1, m1, s2, m2;
            scale_min_k4(is, scales, &s1, &m1);
            scale_min_k4(is + 1, scales, &s2, &m2);
            const float d1 = d * s1, o1 = dmin * m1, d2 = d * s2, o2 = dmin * m2;
            for (int l = 0; l < 32; ++l) {
                const int a = b * QK + j + l, c = b * QK + j + 32 + l;
                if (a < n)
                    out[a] = d1 * float((qs[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - o1;
                if (c < n)
                    out[c] = d2 * float((qs[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - o2;
            }
            qs += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

// ---- Standalone GGUF block_q6_K decoder (210 B / 256 elems) ----
static void decode_q6_k(const uint8_t* p, int n, std::vector<float>& out) {
    constexpr int QK = 256, BS = 210;
    for (int b = 0; b < (n + QK - 1) / QK; ++b) {
        const uint8_t* bp = p + static_cast<size_t>(b) * BS;
        const uint8_t *ql = bp, *qh = ql + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(qh + 64);
        uint16_t db;
        std::memcpy(&db, sc + 16, 2);
        const float d = h2f(db);
        for (int nblk = 0; nblk < QK; nblk += 128) {
            const uint8_t* qc = qh + (nblk / 128) * 32;
            const uint8_t* qb = ql + (nblk / 128) * 64;
            const int8_t* sb = sc + (nblk / 128) * 8;
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = int((qb[l] & 0xF) | (((qc[l] >> 0) & 3) << 4)) - 32;
                const int q2 = int((qb[l + 32] & 0xF) | (((qc[l] >> 2) & 3) << 4)) - 32;
                const int q3 = int((qb[l] >> 4) | (((qc[l] >> 4) & 3) << 4)) - 32;
                const int q4 = int((qb[l + 32] >> 4) | (((qc[l] >> 6) & 3) << 4)) - 32;
                const int base = b * QK + nblk;
                if (base + 0 + l < n)
                    out[base + 0 + l] = d * float(sb[is + 0]) * float(q1);
                if (base + 32 + l < n)
                    out[base + 32 + l] = d * float(sb[is + 2]) * float(q2);
                if (base + 64 + l < n)
                    out[base + 64 + l] = d * float(sb[is + 4]) * float(q3);
                if (base + 96 + l < n)
                    out[base + 96 + l] = d * float(sb[is + 6]) * float(q4);
            }
        }
    }
}

struct Acc {
    float max_abs = 0, mean = 0, range = 0;
};
static Acc accuracy(const std::vector<float>& g, const std::vector<float>& got) {
    Acc a;
    float lo = g.empty() ? 0 : g[0], hi = lo;
    double sum = 0;
    for (size_t i = 0; i < g.size(); ++i) {
        lo = std::min(lo, g[i]);
        hi = std::max(hi, g[i]);
        const float e = got[i] - g[i];
        a.max_abs = std::max(a.max_abs, std::fabs(e));
        sum += e;
    }
    a.mean = g.empty() ? 0 : float(sum / g.size());
    a.range = hi - lo;
    return a;
}
// Uniform b-bit quantizer: step = range/(2^b-1). Allow fp16-scale slack.
static bool bounded(const Acc& a, int bits) {
    const float step = a.range / float((1 << bits) - 1);
    const float tol = step * 2.0f + 2e-3f * a.range + 2e-3f;
    return a.max_abs <= tol && std::fabs(a.mean) <= tol * 0.5f;
}

struct Rng {
    uint32_t s;
    explicit Rng(uint32_t seed) : s(seed) {}
    float next() {
        s = s * 1664525u + 1013904223u;
        return (float((s >> 8) & 0xFFFF) / 32768.0f) - 1.0f;
    }
};

static std::vector<float> make_case(uint32_t seed, int n, int kind) {
    std::vector<float> x(static_cast<size_t>(n), 0.0f);
    Rng r(seed);
    if (kind == 0) {
        for (int i = 0; i < n; ++i)
            x[i] = r.next() * 2.5f;
    } else if (kind == 1) {
        for (int i = 0; i < n; ++i)
            x[i] = 0.01f + std::fabs(r.next()) * 3.0f;
    } else if (kind == 2) {
        for (int i = 0; i < n; ++i)
            x[i] = -0.01f - std::fabs(r.next()) * 3.0f;
    } else if (kind == 3) {
        for (int i = 0; i < n; ++i)
            x[i] = r.next() * 0.05f;
        x[n / 2] = 8.0f;
    } else if (kind == 4) { /* all zeros */
    } else {
        for (int i = 0; i < n; ++i)
            x[i] = r.next() * 1e-2f;
    }
    return x;
}

static int block_bytes(DataType dt) {
    switch (dt) {
    case DataType::Q4_K:
        return 144;
    case DataType::Q5_K:
        return 176;
    case DataType::Q6_K:
        return 210;
    default:
        return 0;
    }
}
static const char* dt_name(DataType dt) {
    switch (dt) {
    case DataType::Q4_K:
        return "Q4_K";
    case DataType::Q5_K:
        return "Q5_K";
    case DataType::Q6_K:
        return "Q6_K";
    default:
        return "?";
    }
}
static int dt_bits(DataType dt) {
    return dt == DataType::Q4_K ? 4 : dt == DataType::Q5_K ? 5 : 6;
}
static void standalone_decode(DataType dt, const uint8_t* p, int n, std::vector<float>& out) {
    if (dt == DataType::Q4_K)
        decode_q4_k(p, n, out);
    else if (dt == DataType::Q5_K)
        decode_q5_k(p, n, out);
    else
        decode_q6_k(p, n, out);
}

// Requant a source built from `golden` to `dt` through the PRODUCTION path,
// with `rows` rows of K elements each. Returns the spec-decoded reconstruction.
// `src_kind`: 0 = FP32 source (clean oracle == golden, isolates the ENCODER);
//             1 = Q4_K source (mirrors the real loader: Q4_K -> target).
static std::vector<float> run(const std::vector<float>& golden, DataType dt, int rows, int src_kind,
                              std::vector<uint8_t>& q_out, std::vector<float>& working) {
    const int n = static_cast<int>(golden.size());
    const int K = n / rows;
    TensorPtr src;

    if (src_kind == 0) {
        // FP32 source: requant_tensor memcpy's it verbatim -> exact oracle.
        src = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{rows, K},
                                       DeviceType::CPU);
        std::memcpy(src->data(), golden.data(), n * sizeof(float));
        working = golden;
    } else {
        const int nb4 = (n + 255) / 256;
        std::vector<uint8_t> q4(static_cast<size_t>(nb4) * 144, 0);
        KVCache::quantize_row(KVCacheDType::Q4_K, golden.data(), q4.data(), n);
        working.assign(static_cast<size_t>(n), 0.0f);
        auto dq4 = get_dequant_row_fn(DataType::Q4_K);
        for (int r = 0; r < rows; ++r)
            dq4(q4.data(), working.data() + r * K, K, r);
        src = std::make_shared<Tensor>(DataType::Q4_K, std::vector<int64_t>{rows, K},
                                       DeviceType::CPU);
        std::memcpy(src->data(), q4.data(), q4.size());
    }

    auto q = requant_tensor(src, dt);
    if (!q || q->dtype() != dt)
        return {};
    q_out.assign(reinterpret_cast<const uint8_t*>(q->data()),
                 reinterpret_cast<const uint8_t*>(q->data()) + q->nbytes());
    std::vector<float> back(static_cast<size_t>(n), 0.0f);
    standalone_decode(dt, q_out.data(), n, back);
    return back;
}

static void cases(DataType dt, int rows, int src_kind) {
    const int n = rows * 256 * 2;  // block-aligned K, >= 2 blocks/row
    const int bits = dt_bits(dt);
    const char* sk = src_kind == 0 ? "fp32" : "q4k";
    for (int kind = 0; kind < 6; ++kind) {
        auto golden = make_case(333000u + static_cast<uint32_t>(kind) * 17u + rows, n, kind);
        std::vector<uint8_t> q_out;
        std::vector<float> working;
        auto back = run(golden, dt, rows, src_kind, q_out, working);
        char msg[200];
        std::snprintf(msg, sizeof(msg), "%s src=%s rows=%d kind=%d: requant produced tensor",
                      dt_name(dt), sk, rows, kind);
        CHECK(!back.empty(), msg);
        if (back.empty())
            continue;
        Acc a = accuracy(working, back);
        std::snprintf(msg, sizeof(msg),
                      "%s src=%s rows=%d kind=%d: bounded by %d-bit spec (max=%.4e range=%.3f)",
                      dt_name(dt), sk, rows, kind, bits, a.max_abs, a.range);
        CHECK(bounded(a, bits), msg);
        // Forge's decoder must agree with the independent spec decoder.
        auto dforge = get_dequant_row_fn(dt);
        std::vector<float> bf(static_cast<size_t>(n), 0.0f);
        for (int r = 0; r < rows; ++r)
            dforge(q_out.data(), bf.data() + r * (n / rows), n / rows, r);
        Acc af = accuracy(back, bf);
        std::snprintf(msg, sizeof(msg), "%s src=%s rows=%d kind=%d: Forge decoder == standalone",
                      dt_name(dt), sk, rows, kind);
        CHECK(af.max_abs < 1e-4f, msg);
    }
    // Detector power: doubling the block scale must be rejected.
    if (dt == DataType::Q4_K || dt == DataType::Q5_K) {
        auto golden = make_case(4242u, n, 0);
        std::vector<uint8_t> q_out;
        std::vector<float> working;
        auto ok = run(golden, dt, rows, src_kind, q_out, working);
        if (!ok.empty()) {
            std::vector<uint8_t> bad = q_out;
            const int bs = block_bytes(dt);
            for (size_t off = 0; off + 2 <= bad.size(); off += bs) {
                uint16_t h;
                std::memcpy(&h, bad.data() + off, 2);
                float v = h2f(h) * 2.0f;
                // crude fp32->fp16 RTNE
                uint32_t x;
                std::memcpy(&x, &v, 4);
                uint16_t nh = static_cast<uint16_t>(((x >> 16) & 0x8000u) |
                                                    ((((x >> 23) & 0xFF) - 127 + 15) << 10) |
                                                    ((x >> 13) & 0x3FFu));
                std::memcpy(bad.data() + off, &nh, 2);
            }
            std::vector<float> bad_dec(static_cast<size_t>(n), 0.0f);
            standalone_decode(dt, bad.data(), n, bad_dec);
            Acc ab = accuracy(working, bad_dec);
            char msg[200];
            std::snprintf(msg, sizeof(msg), "%s rows=%d: detector rejects scale-corrupted block",
                          dt_name(dt), rows);
            CHECK(!bounded(ab, bits), msg);
        }
    }
}

// Sanity: the TRUSTED KVCache Q4_K encoder (already validated by
// test_q4k_quant_abs.cpp) must decode correctly with our standalone decoder.
// If this fails, the standalone decoder is wrong and every check below is void.
static void decoder_sanity() {
    const int n = 3 * 256;
    for (int kind = 0; kind < 6; ++kind) {
        auto golden = make_case(5150u + static_cast<uint32_t>(kind), n, kind);
        std::vector<uint8_t> q(n / 256 * 144, 0);
        KVCache::quantize_row(KVCacheDType::Q4_K, golden.data(), q.data(), n);
        std::vector<float> back(n, 0.0f);
        decode_q4_k(q.data(), n, back);
        Acc a = accuracy(golden, back);
        char msg[200];
        std::snprintf(
            msg, sizeof(msg),
            "sanity: trusted KVCache Q4_K encoder decodes with standalone (kind=%d max=%.4e)", kind,
            a.max_abs);
        CHECK(bounded(a, 4), msg);
    }
}

// Guard the per-sub-block scale fitting. A block whose sub-blocks have wildly
// different magnitudes must encode DIFFERENT sub-block scales (not the legacy
// all-ones), and the tiny sub-blocks must NOT be quantized at the coarse global
// scale. Under the all-ones encoder every sub-block shares the global range, so
// the tiny sub-blocks carry ~0.2 abs error; the fitted encoder must do far
// better (each sub-block gets its own near-optimal scale).
static void per_subblock_fitting() {
    for (DataType dt : {DataType::Q4_K, DataType::Q5_K, DataType::Q6_K}) {
        const int SUB = (dt == DataType::Q6_K) ? 16 : 32;
        const int QK = 256;
        const int rows = 4;
        const int n = rows * QK;
        const int bpb = (dt == DataType::Q4_K) ? 144 : (dt == DataType::Q5_K) ? 176 : 210;
        std::vector<float> golden(n);
        // Deterministic, RNG-free fill: even sub-blocks clearly large [4,8],
        // odd sub-blocks clearly small [0,0.2]. <random> is not needed and the
        // contrast guarantees the encoder must pick different sub-block scales.
        for (int b = 0; b < rows; ++b) {
            for (int j = 0; j < QK / SUB; ++j) {
                const bool large = (j % 2 == 0);
                for (int l = 0; l < SUB; ++l) {
                    const float h =
                        0.5f + 0.5f * std::sin(static_cast<float>(b * 1000 + j * 100 + l + 1));
                    golden[b * QK + j * SUB + l] = large ? (4.0f + 4.0f * h) : (0.2f * h);
                }
            }
        }
        auto src = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{rows, QK},
                                            DeviceType::CPU);
        std::memcpy(src->data(), golden.data(), n * sizeof(float));
        auto q = requant_tensor(src, dt);
        CHECK(q && q->dtype() == dt, "per-subblock: requant produced tensor");
        std::vector<uint8_t> q_out(reinterpret_cast<const uint8_t*>(q->data()),
                                   reinterpret_cast<const uint8_t*>(q->data()) + q->nbytes());

        // Sub-block scales must vary across the block (proves fitting, not all-ones).
        int minSc = 1000, maxSc = -1000;
        for (int b = 0; b < rows; ++b) {
            const uint8_t* blk = q_out.data() + b * bpb;
            if (dt == DataType::Q6_K) {
                const int8_t* sb = reinterpret_cast<const int8_t*>(blk + 128 + 64);
                for (int j = 0; j < 16; ++j) {
                    minSc = std::min(minSc, (int)sb[j]);
                    maxSc = std::max(maxSc, (int)sb[j]);
                }
            } else {
                uint8_t d_, m_;
                for (int j = 0; j < 8; ++j) {
                    scale_min_k4(j, blk + 4, &d_, &m_);
                    minSc = std::min(minSc, (int)d_);
                    maxSc = std::max(maxSc, (int)d_);
                }
            }
        }
        char msg[256];
        std::snprintf(msg, sizeof(msg), "%s: per-sub-block scales vary (min=%d max=%d)",
                      dt_name(dt), minSc, maxSc);
        CHECK(minSc < maxSc, msg);

        // Tiny sub-blocks must not be quantized at the global coarse scale.
        std::vector<float> back(n, 0.0f);
        standalone_decode(dt, q_out.data(), n, back);
        float maxSmall = 0.0f;
        for (int b = 0; b < rows; ++b)
            for (int j = 1; j < QK / SUB; j += 2)  // odd sub-blocks = small
                for (int l = 0; l < SUB; ++l) {
                    const int idx = b * QK + j * SUB + l;
                    maxSmall = std::max(maxSmall, std::fabs(back[idx] - golden[idx]));
                }
        std::snprintf(msg, sizeof(msg),
                      "%s: small sub-block abs error %.4e < 0.1 (not global coarse)", dt_name(dt),
                      maxSmall);
        CHECK(maxSmall < 0.1f, msg);
    }
}

int main() {
    std::printf("== Q4_K / Q5_K / Q6_K load-side requant: spec-decoder round-trip ==\n");
    decoder_sanity();
    per_subblock_fitting();
    for (int src_kind = 0; src_kind < 2; ++src_kind) {
        for (DataType dt : {DataType::Q4_K, DataType::Q5_K, DataType::Q6_K}) {
            cases(dt, 1, src_kind);  // single row (baseline)
            cases(dt, 5, src_kind);  // MULTI-ROW: per-row dst offset bug guard
        }
    }
    std::printf("\n%s (%d checks, %d failures)\n", g_fail == 0 ? "PASSED" : "FAILED", g_checks,
                g_fail);
    return g_fail == 0 ? 0 : 1;
}
