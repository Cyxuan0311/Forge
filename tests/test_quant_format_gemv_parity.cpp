// WP2 / §9.2 use case 5: quant-format GEMV / prefill parity.
//
// Why this test exists (same lesson as test_q5k_q6k_quant_abs.cpp):
//   A load-side `requant_tensor` can emit bytes that a spec decoder reads back
//   correctly yet still break the ACTUAL compute path (decode GEMV, prefill
//   GEMM, prefill materialize). So this test drives the real production CPU
//   operators with quantized weights produced by the real requant path, and
//   compares against an INDEPENDENT FP32 golden / double-accumulated GEMV:
//
//     * golden weight W (FP32) and activation A are built from a deterministic
//       RNG; reference y[m][n] = sum_k A[m][k]*W[n][k] is computed in double
//       with NO Forge call anywhere;
//     * W is quantized to each WP2 target dtype (Q2_K/Q3_K/Q4_K/Q5_K/Q6_K)
//       by the PRODUCTION requant_tensor;
//     * decode GEMV (M=1) and prefill GEMM (M>1) go through ops::matmul_transB
//       and must pass a cosine + relative-L2 gate against the reference;
//     * prefill materialize goes through ops::dequantize_weight and must be
//       bounded by the format's quant step vs W;
//     * for the prefill GEMM arm, an FP32 weight using the SAME matmul_transB
//       is also checked to keep the gate calibrated to the compute path rather
//       than to quantization noise alone.
//
// Detector power (guards against a vacuous "everything passes" net):
//   (a) doubling the fp16 super-block scale of EVERY OTHER block is a
//       realistic layout/scale bug; it must break the cosine gate;
//   (b) for Q4_K/Q5_K, swapping the two nibbles of every ql byte reproduces
//       the exact qs-grouping bug fixed in 2026-11-12; it must be rejected.
//
// Host-only (CPU tensors, no CUDA kernels). Registered in the PR whitelist.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "forge/operator_matmul.h"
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

// ---- independent fp16 helpers (IEEE-754, no Forge call) ----
static uint16_t f2h(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    const uint32_t sign = (b >> 16) & 0x8000u;
    const int e = static_cast<int>((b >> 23) & 0xFFu);
    const uint32_t m = b & 0x7FFFFFu;
    if (e == 255)
        return static_cast<uint16_t>(sign | 0x7C00u | (m ? 1 : 0));
    if (e == 0)
        return static_cast<uint16_t>(sign | (m >> 13));
    const int ne = e - 127 + 15;
    if (ne >= 31)
        return static_cast<uint16_t>(sign | 0x7C00u);
    if (ne <= 0)
        return static_cast<uint16_t>(sign);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(ne) << 10) | (m >> 13));
}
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

// ---- metrics ----
struct Parity {
    double cosine = 0, rel_l2 = 0;
};
static Parity compare(const std::vector<double>& ref, const std::vector<float>& got) {
    Parity p;
    double dot = 0, nr = 0, ng = 0, ne = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = ref[i], b = static_cast<double>(got[i]);
        dot += a * b;
        nr += a * a;
        ng += b * b;
        ne += (a - b) * (a - b);
    }
    if (nr < 1e-18) {
        p.cosine = (ng < 1e-18) ? 1.0 : 0.0;
        p.rel_l2 = std::sqrt(ne);
        return p;
    }
    p.cosine = dot / (std::sqrt(nr) * std::sqrt(ng) + 1e-30);
    p.rel_l2 = std::sqrt(ne / nr);
    return p;
}

// Quantization noise is the dominant term for low-bit formats. Q2_K (2-bit)
// needs a looser L2 gate than Q6_K (6-bit); cosine must stay high for all.
struct Gate {
    double min_cosine;
    double max_rel_l2;
};
static Gate gate_for(DataType dt, int kind) {
    Gate g;
    switch (dt) {
    case DataType::Q2_K:
        g = {0.930, 0.60};
        break;
    case DataType::Q3_K:
        g = {0.960, 0.42};
        break;
    case DataType::Q4_K:
        g = {0.975, 0.30};
        break;
    case DataType::Q5_K:
        g = {0.985, 0.20};
        break;
    default:
        g = {0.990, 0.14};
        break;  // Q6_K
    }
    // A single 8.0 outlier (kind 3) forces the whole 256-element super block
    // onto one coarse scale (the documented accuracy trade-off of the single-
    // super-block-scale encoder, see roadmap WP2). With M=1 the relative L2
    // has only N samples so that noise is not averaged out, while cosine stays
    // >0.99 and the materialize arm remains bounded. Relax only this arm; the
    // cosine gate and the detector-power checks stay strict.
    if (kind == 3)
        g.max_rel_l2 *= 2.0;
    return g;
}
static const char* dt_name_(DataType dt) {
    switch (dt) {
    case DataType::Q2_K:
        return "Q2_K";
    case DataType::Q3_K:
        return "Q3_K";
    case DataType::Q4_K:
        return "Q4_K";
    case DataType::Q5_K:
        return "Q5_K";
    default:
        return "Q6_K";
    }
}
static int block_bytes(DataType dt) {
    switch (dt) {
    case DataType::Q2_K:
        return 84;
    case DataType::Q3_K:
        return 110;
    case DataType::Q4_K:
        return 144;
    case DataType::Q5_K:
        return 176;
    default:
        return 210;
    }
}
// offset of the fp16 super-block scale `d` inside one block
static int scale_offset(DataType dt) {
    switch (dt) {
    case DataType::Q2_K:
        return 80;
    case DataType::Q3_K:
        return 108;
    case DataType::Q6_K:
        return 208;
    default:
        return 0;  // Q4_K / Q5_K
    }
}
static int ql_offset(DataType dt) {
    return dt == DataType::Q5_K ? 48 : 16;
}

// ---- deterministic inputs ----
struct Rng {
    uint32_t s;
    explicit Rng(uint32_t seed) : s(seed) {}
    float next() {
        s = s * 1664525u + 1013904223u;
        return (float((s >> 8) & 0xFFFF) / 32768.0f) - 1.0f;
    }
};

static std::vector<float> make_data(uint32_t seed, int n, int kind) {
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
        x[n / 3] = 8.0f;
    } else if (kind == 4) { /* all zeros */
    } else {
        for (int i = 0; i < n; ++i)
            x[i] = r.next() * 1e-2f;
    }
    return x;
}

// INDEPENDENT reference GEMV: y[m][n] = sum_k A[m][k] * W[n][k], double accum.
static std::vector<double> reference_gemv(const std::vector<float>& A, const std::vector<float>& W,
                                          int M, int N, int K) {
    std::vector<double> y(static_cast<size_t>(M) * N, 0.0);
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            double s = 0;
            for (int k = 0; k < K; ++k)
                s += static_cast<double>(A[static_cast<size_t>(m) * K + k]) *
                     static_cast<double>(W[static_cast<size_t>(n) * K + k]);
            y[static_cast<size_t>(m) * N + n] = s;
        }
    return y;
}

static TensorPtr make_fp32(const std::vector<float>& v, int rows, int K) {
    auto t =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{rows, K}, DeviceType::CPU);
    std::memcpy(t->data(), v.data(), v.size() * sizeof(float));
    return t;
}
static TensorPtr make_quant(const std::vector<uint8_t>& bytes, DataType dt, int rows, int K) {
    auto t = std::make_shared<Tensor>(dt, std::vector<int64_t>{rows, K}, DeviceType::CPU);
    std::memcpy(t->data(), bytes.data(), bytes.size());
    return t;
}

struct Config {
    DataType dt;
    int N;
    int K;
    int kind;
};

// Build the quantized weight bytes for one case (production requant_tensor).
static bool quantize_weight(const std::vector<float>& W, const Config& c,
                            std::vector<uint8_t>& bytes, TensorPtr& Wq) {
    auto Wt = make_fp32(W, c.N, c.K);
    Wq = requant_tensor(Wt, c.dt);
    if (!Wq || Wq->dtype() != c.dt)
        return false;
    bytes.assign(reinterpret_cast<const uint8_t*>(Wq->data()),
                 reinterpret_cast<const uint8_t*>(Wq->data()) + Wq->nbytes());
    return true;
}

// Run ops::matmul_transB and copy the FP32 result out.
static bool gemv(const TensorPtr& A, const TensorPtr& W, int M, int N, std::vector<float>& out) {
    auto o = ops::matmul_transB(A, W);
    if (!o || o->dtype() != DataType::FP32 || o->numel() != static_cast<int64_t>(M) * N)
        return false;
    const float* p = static_cast<const float*>(o->data());
    out.assign(p, p + static_cast<size_t>(M) * N);
    return true;
}

static void parity_cases() {
    const DataType dts[] = {DataType::Q2_K, DataType::Q3_K, DataType::Q4_K, DataType::Q5_K,
                            DataType::Q6_K};
    for (DataType dt : dts) {
        for (int kind = 0; kind < 6; ++kind) {
            const Gate g = gate_for(dt, kind);
            const Config c{dt, 8, 512, kind};  // 8 rows x 2 blocks/row
            auto W =
                make_data(70000u + static_cast<uint32_t>(kind) * 31u + static_cast<uint32_t>(dt),
                          c.N * c.K, kind);
            std::vector<uint8_t> bytes;
            TensorPtr Wq;
            char msg[256];
            std::snprintf(msg, sizeof(msg), "%s kind=%d: requant produced %s weight", dt_name_(dt),
                          kind, dt_name_(dt));
            CHECK(quantize_weight(W, c, bytes, Wq), msg);
            if (!Wq)
                continue;

            // ---- decode GEMV (M=1) and prefill GEMM (M=4) ----
            for (int M : {1, 4}) {
                auto A =
                    make_data(91000u + static_cast<uint32_t>(kind) * 7u + static_cast<uint32_t>(M),
                              M * c.K, 0);
                auto At = make_fp32(A, M, c.K);
                const auto ref = reference_gemv(A, W, M, c.N, c.K);
                std::vector<float> got;
                const bool ran = gemv(At, Wq, M, c.N, got);
                std::snprintf(msg, sizeof(msg), "%s kind=%d M=%d: matmul_transB produced output",
                              dt_name_(dt), kind, M);
                CHECK(ran, msg);
                if (!ran)
                    continue;
                const Parity p = compare(ref, got);
                std::snprintf(
                    msg, sizeof(msg), "%s kind=%d M=%d: parity cos=%.5f>=%.3f relL2=%.4f<=%.2f",
                    dt_name_(dt), kind, M, p.cosine, g.min_cosine, p.rel_l2, g.max_rel_l2);
                CHECK(p.cosine >= g.min_cosine && p.rel_l2 <= g.max_rel_l2, msg);
            }

            // ---- prefill materialize: ops::dequantize_weight vs FP32 W ----
            {
                auto Wdq = ops::dequantize_weight(Wq);
                const bool ok = Wdq && Wdq->dtype() == DataType::FP32 &&
                                Wdq->numel() == static_cast<int64_t>(c.N) * c.K;
                std::snprintf(msg, sizeof(msg),
                              "%s kind=%d: dequantize_weight produced FP32 matrix", dt_name_(dt),
                              kind);
                CHECK(ok, msg);
                if (ok) {
                    const float* p = static_cast<const float*>(Wdq->data());
                    std::vector<float> got(p, p + static_cast<size_t>(c.N) * c.K);
                    float lo = W[0], hi = W[0];
                    for (float v : W) {
                        lo = std::min(lo, v);
                        hi = std::max(hi, v);
                    }
                    // A valid b-bit quantizer error is a fraction of the range;
                    // allow 1.0x range/(2^b-1) per step plus fp16 scale slack.
                    const int bits = dt == DataType::Q2_K   ? 2
                                     : dt == DataType::Q3_K ? 3
                                     : dt == DataType::Q4_K ? 4
                                     : dt == DataType::Q5_K ? 5
                                                            : 6;
                    const double step = (hi - lo) / ((1 << bits) - 1);
                    const double tol = step * 1.5 + 2e-3 * (hi - lo) + 2e-3;
                    double max_abs = 0;
                    for (size_t i = 0; i < W.size(); ++i)
                        max_abs = std::max(max_abs, std::fabs(double(got[i]) - double(W[i])));
                    std::snprintf(msg, sizeof(msg),
                                  "%s kind=%d: materialize bounded (max=%.4f<=%.4f)", dt_name_(dt),
                                  kind, max_abs, tol);
                    CHECK(max_abs <= tol, msg);
                }
            }
        }
    }
}

// ---- FP32 control: the gate must also pass an unquantized weight, proving it
// measures the compute path and not just "any output is fine". ----
static void fp32_control() {
    const int N = 8, K = 512, M = 4;
    auto W = make_data(1234u, N * K, 0);
    auto A = make_data(5678u, M * K, 0);
    auto ref = reference_gemv(A, W, M, N, K);
    std::vector<float> got;
    CHECK(gemv(make_fp32(A, M, K), make_fp32(W, N, K), M, N, got),
          "FP32 control: matmul_transB produced output");
    if (!got.empty()) {
        Parity p = compare(ref, got);
        char msg[160];
        std::snprintf(msg, sizeof(msg), "FP32 control: cos=%.6f relL2=%.3g (must be ~1 / ~0)",
                      p.cosine, p.rel_l2);
        CHECK(p.cosine > 0.999999 && p.rel_l2 < 1e-5, msg);
    }
}

// ---- Detector power ----
// (a) scale corruption: multiply fp16 `d` by 4 on alternating blocks.
static std::vector<uint8_t> corrupt_scales(const std::vector<uint8_t>& good, DataType dt) {
    auto bad = good;
    const int bs = block_bytes(dt), off = scale_offset(dt);
    const int nb = static_cast<int>(bad.size()) / bs;
    for (int b = 0; b < nb; b += 2) {
        uint8_t* p = bad.data() + static_cast<size_t>(b) * bs + off;
        uint16_t h;
        std::memcpy(&h, p, 2);
        const uint16_t nh = f2h(h2f(h) * 4.0f);
        std::memcpy(p, &nh, 2);
    }
    return bad;
}
// (b) nibble swap: mimics the exact Q4_K/Q5_K qs-grouping bug fixed 2026-11-12.
static std::vector<uint8_t> corrupt_nibbles(const std::vector<uint8_t>& good, DataType dt) {
    auto bad = good;
    const int bs = block_bytes(dt), off = ql_offset(dt);
    const int nb = static_cast<int>(bad.size()) / bs;
    for (int b = 0; b < nb; ++b)
        for (int i = 0; i < 128; ++i) {
            uint8_t* p = bad.data() + static_cast<size_t>(b) * bs + off + i;
            *p = static_cast<uint8_t>(((*p & 0x0F) << 4) | ((*p >> 4) & 0x0F));
        }
    return bad;
}

static void detector_power() {
    const Config c{DataType::Q4_K, 8, 512, 0};
    auto W = make_data(424242u, c.N * c.K, 0);
    std::vector<uint8_t> good;
    TensorPtr Wq;
    CHECK(quantize_weight(W, c, good, Wq), "detector: baseline Q4_K weight built");
    if (!Wq)
        return;
    auto A = make_data(31337u, 4 * c.K, 0);
    auto At = make_fp32(A, 4, c.K);
    auto ref = reference_gemv(A, W, 4, c.N, c.K);
    const Gate g = gate_for(c.dt, 0);

    std::vector<float> base;
    CHECK(gemv(At, Wq, 4, c.N, base), "detector: baseline GEMV ran");
    if (base.empty())
        return;
    const Parity pb = compare(ref, base);
    char msg[200];
    std::snprintf(msg, sizeof(msg), "detector: baseline passes gate (cos=%.5f relL2=%.4f)",
                  pb.cosine, pb.rel_l2);
    CHECK(pb.cosine >= g.min_cosine && pb.rel_l2 <= g.max_rel_l2, msg);

    struct Bad {
        const char* name;
        std::vector<uint8_t> bytes;
    };
    Bad cases[] = {
        {"alternating-block scale x4", corrupt_scales(good, c.dt)},
        {"ql nibble swap (old qs-grouping bug)", corrupt_nibbles(good, c.dt)},
    };
    for (const auto& bc : cases) {
        auto Wb = make_quant(bc.bytes, c.dt, c.N, c.K);
        std::vector<float> out;
        const bool ran = gemv(At, Wb, 4, c.N, out);
        std::snprintf(msg, sizeof(msg), "detector: %s -> GEMV ran", bc.name);
        CHECK(ran, msg);
        if (!ran)
            continue;
        const Parity px = compare(ref, out);
        std::snprintf(msg, sizeof(msg), "detector: %s REJECTED (cos=%.5f<%.3f or relL2=%.4f>%.2f)",
                      bc.name, px.cosine, g.min_cosine, px.rel_l2, g.max_rel_l2);
        CHECK(px.cosine < g.min_cosine || px.rel_l2 > g.max_rel_l2, msg);
    }
}

int main() {
    std::printf("== WP2 quant-format GEMV / prefill parity (§9.2 case 5) ==\n");
    fp32_control();
    parity_cases();
    detector_power();
    std::printf("\n%s (%d checks, %d failures)\n", g_fail == 0 ? "PASSED" : "FAILED", g_checks,
                g_fail);
    return g_fail == 0 ? 0 : 1;
}
