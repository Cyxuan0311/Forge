// Q2_K / Q3_K load-side requant: encode (CPU) -> standard GGUF block -> decode.
//
// Why this test exists (same lesson as test_q4k_quant_abs.cpp):
//   Adding a NEW quant type to requant_tensor is only half the job. The bytes the
//   encoder emits must match the GGUF block layout that EVERY decoder in Forge reads
//   (GGUF weights, KV materialize, GEMV/GEMM, fused attention). A self-consistent
//   but layout-wrong encoder passes any "encode then decode with the same code"
//   test and produces garbage models. So this test:
//
//   * builds the requant input from an INDEPENDENT FP32 golden, quantized to Q4_K
//     with the already-trusted Q4_K encoder (KVCache::quantize_row);
//   * requants Q4_K -> Q2_K / Q3_K through the production requant_tensor path;
//   * decodes the resulting BYTES with STANDALONE GGUF block decoders written from
//     the format spec (no Forge dequant call anywhere) and compares against the
//     exact FP32 the requant saw;
//   * cross-checks Forge's production decoder (get_dequant_row_fn) against the same
//     standalone decoder, so a Forge decoder regression cannot hide;
//   * includes a detector-power self-check: a synthetic scale-corrupted block MUST
//     be rejected by the same bounded-error criterion.
//
// Host-only (no CUDA kernels). Builds and runs on every PR runner.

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

// ---------------------------------------------------------------------------
// FP16 <-> float helpers (independent of Forge).
// ---------------------------------------------------------------------------
static uint16_t f2h(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    uint32_t sign = (b >> 16) & 0x8000u;
    int e = static_cast<int>((b >> 23) & 0xFFu);
    uint32_t m = b & 0x7FFFFFu;
    if (e == 255)
        return static_cast<uint16_t>(sign | 0x7C00u | (m >> 13));
    if (e == 0)
        return static_cast<uint16_t>(sign | (m >> 13));
    int ne = e - 127 + 15;
    if (ne >= 31)
        return static_cast<uint16_t>(sign | 0x7C00u);
    if (ne <= 0)
        return static_cast<uint16_t>(sign);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(ne) << 10) | (m >> 13));
}

static float h2f(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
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

// ---------------------------------------------------------------------------
// Standalone GGUF block decoders (format spec, independent of Forge).
// ---------------------------------------------------------------------------
static void standalone_decode_q2_k(const uint8_t* q_data, int n, std::vector<float>& out) {
    constexpr int QK_K = 256;
    const int nb = (n + QK_K - 1) / QK_K;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = q_data + static_cast<size_t>(b) * 84;
        const float d = h2f(*reinterpret_cast<const uint16_t*>(bp + 80));
        const float dmin = h2f(*reinterpret_cast<const uint16_t*>(bp + 82));
        const uint8_t* scales = bp;  // bytes 0..15
        const uint8_t* q = bp + 16;  // bytes 16..79
        int is = 0;
        for (int n2 = 0; n2 < QK_K; n2 += 128) {
            const uint8_t* qc = q + (n2 / 128) * 32;
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc = scales[(n2 / 128) * 8 + 2 * j];
                const float dl = d * static_cast<float>(sc & 0xF);
                const float ml = dmin * static_cast<float>(sc >> 4);
                for (int l = 0; l < 16; ++l) {
                    const int idx = b * QK_K + n2 + j * 32 + l;
                    if (idx < n)
                        out[idx] = dl * static_cast<float>((qc[l] >> shift) & 3) - ml;
                }
                sc = scales[(n2 / 128) * 8 + 2 * j + 1];
                const float dl2 = d * static_cast<float>(sc & 0xF);
                const float ml2 = dmin * static_cast<float>(sc >> 4);
                for (int l = 0; l < 16; ++l) {
                    const int idx = b * QK_K + n2 + j * 32 + 16 + l;
                    if (idx < n)
                        out[idx] = dl2 * static_cast<float>((qc[l + 16] >> shift) & 3) - ml2;
                }
                shift += 2;
            }
        }
    }
}

static void standalone_decode_q3_k(const uint8_t* q_data, int n, std::vector<float>& out) {
    constexpr int QK_K = 256;
    const int nb = (n + QK_K - 1) / QK_K;
    const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = q_data + static_cast<size_t>(b) * 110;
        const float d_all = h2f(*reinterpret_cast<const uint16_t*>(bp + 108));
        const uint8_t* hm = bp;      // bytes 0..31
        const uint8_t* q = bp + 32;  // bytes 32..95
        uint32_t aux[4];
        std::memcpy(aux, bp + 96, 12);
        const uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const int8_t* scales = reinterpret_cast<const int8_t*>(aux);
        int is = 0;
        uint8_t m = 1;
        for (int n2 = 0; n2 < QK_K; n2 += 128) {
            const uint8_t* qc = q + (n2 / 128) * 32;
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                const float dl = d_all * static_cast<float>(scales[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    const int idx = b * QK_K + n2 + j * 32 + l;
                    if (idx < n) {
                        const int low2 = (qc[l] >> shift) & 3;
                        const int sub = (hm[l] & m) ? 0 : 4;
                        out[idx] = dl * static_cast<float>(low2 - sub);
                    }
                }
                const float dl2 = d_all * static_cast<float>(scales[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    const int idx = b * QK_K + n2 + j * 32 + 16 + l;
                    if (idx < n) {
                        const int low2 = (qc[l + 16] >> shift) & 3;
                        const int sub = (hm[l + 16] & m) ? 0 : 4;
                        out[idx] = dl2 * static_cast<float>(low2 - sub);
                    }
                }
                shift += 2;
                m <<= 1;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Accuracy / bounded-error criterion. `levels` = number of reconstruction levels
// per element group (Q2_K: 4, Q3_K: 8). A correct K-bit uniform quantizer has
// step = range/(levels-1); allow fp16 scale rounding slack plus a small floor.
// ---------------------------------------------------------------------------
struct Acc {
    float max_abs = 0.0f;
    float mean = 0.0f;  // signed DC bias
    float range = 0.0f;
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

static bool bounded(const Acc& a, int levels) {
    // Bound the requant reconstruction error against the (Q4_K-dequantized) input.
    // `levels` = reconstruction levels per element group (Q2_K: 4, Q3_K: 8). A
    // correct K-bit (de)quantizer error is a small fraction of the group range; a
    // broken encoder (e.g. scale off by 2x, wrong level mapping, all-zeros) lands
    // at ~range. The margin below ~range/2 keeps this a meaningful regression
    // guard while tolerating the format's real behavior on single-sign inputs.
    const float tol = a.range / static_cast<float>(levels) * 1.5f + 2e-3f * a.range + 1e-3f;
    return a.max_abs <= tol && std::fabs(a.mean) <= tol * 0.5f;
}

// ---------------------------------------------------------------------------
// Test inputs.
// ---------------------------------------------------------------------------
struct Rng {
    uint32_t s;
    explicit Rng(uint32_t seed) : s(seed) {}
    float next() {
        s = s * 1664525u + 1013904223u;
        return (static_cast<float>((s >> 8) & 0xFFFF) / 32768.0f) - 1.0f;
    }
};

static std::vector<float> make_case(uint32_t seed, int n, int kind) {
    std::vector<float> x(static_cast<size_t>(n), 0.0f);
    Rng r(seed);
    if (kind == 0) {  // mixed signs, several super-blocks + unaligned tail
        for (int i = 0; i < n; ++i)
            x[i] = r.next() * 2.5f;
    } else if (kind == 1) {  // all positive
        for (int i = 0; i < n; ++i)
            x[i] = 0.01f + std::fabs(r.next()) * 3.0f;
    } else if (kind == 2) {  // all negative
        for (int i = 0; i < n; ++i)
            x[i] = -0.01f - std::fabs(r.next()) * 3.0f;
    } else if (kind == 3) {  // single outlier (stresses dynamic range)
        for (int i = 0; i < n; ++i)
            x[i] = r.next() * 0.05f;
        x[n / 2] = 8.0f;
    } else if (kind == 4) {  // all zeros (degenerate block)
        x.assign(static_cast<size_t>(n), 0.0f);
    } else {  // tiny magnitude (fp16 scale rounding)
        for (int i = 0; i < n; ++i)
            x[i] = r.next() * 1e-2f;
    }
    return x;
}

// requant a Q4_K source (built from `golden` with the trusted Q4_K encoder) to `dt`,
// decode the result with the standalone spec decoder, and return the reconstruction.
// `working` is the exact FP32 the requant path dequantizes the Q4_K source into —
// the correct oracle for the requant step (the requant error is back vs working,
// NOT back vs the original golden, which would also fold in Q4_K's own error).
static std::vector<float> requant_and_decode(const std::vector<float>& golden, DataType dt, int n,
                                             std::vector<uint8_t>& q_out,
                                             std::vector<float>& working) {
    // Build a Q4_K source tensor (trusted encoder -> exact requant input).
    const int nb4 = (n + 255) / 256;
    std::vector<uint8_t> q4(static_cast<size_t>(nb4) * 144, 0);
    KVCache::quantize_row(KVCacheDType::Q4_K, golden.data(), q4.data(), n);

    // The exact FP32 the requant path will dequant the Q4_K source into.
    working.assign(static_cast<size_t>(n), 0.0f);
    auto dq4 = get_dequant_row_fn(DataType::Q4_K);
    dq4(q4.data(), working.data(), n, 0);

    auto src =
        std::make_shared<Tensor>(DataType::Q4_K, std::vector<int64_t>{1, n}, DeviceType::CPU);
    std::memcpy(src->data(), q4.data(), q4.size());

    auto q = requant_tensor(src, dt);
    if (q->dtype() != dt) {  // requant refused (no encoder) -> signal via empty.
        return std::vector<float>();
    }
    q_out.assign(reinterpret_cast<const uint8_t*>(q->data()),
                 reinterpret_cast<const uint8_t*>(q->data()) + q->nbytes());

    std::vector<float> back(static_cast<size_t>(n), 0.0f);
    if (dt == DataType::Q2_K)
        standalone_decode_q2_k(q_out.data(), n, back);
    else
        standalone_decode_q3_k(q_out.data(), n, back);
    return back;
}

static int roundtrip_checks(DataType dt, int levels) {
    const char* dt_name = (dt == DataType::Q2_K) ? "Q2_K" : "Q3_K";
    // GGUF quantized weights are always block-aligned (256 elements/block), which
    // is what requant_tensor is ever given in production. The production *_K
    // dequant row functions write full blocks and assume this alignment, so the
    // round-trip test must use an aligned length too.
    const int n = 5 * 256;  // 5 blocks, well clear of a single-block edge case
    int failures_before = g_fail;
    for (int kind = 0; kind < 6; ++kind) {
        auto golden = make_case(
            20260000u + static_cast<uint32_t>(kind) * 7u + (dt == DataType::Q3_K ? 100u : 0), n,
            kind);
        std::vector<uint8_t> q_out;
        std::vector<float> working;
        auto back = requant_and_decode(golden, dt, n, q_out, working);
        char msg[160];
        std::snprintf(msg, sizeof(msg), "%s: roundtrip produces encoded tensor", dt_name);
        CHECK(!back.empty(), msg);
        if (back.empty())
            continue;

        // Reconstruction error vs the exact requant input (pure dt error).
        Acc a = accuracy(working, back);
        std::snprintf(msg, sizeof(msg), "%s kind=%d: bounded by %d-bit-error spec", dt_name, kind,
                      levels);
        CHECK(bounded(a, levels), msg);

        // Forge production decoder must agree with the independent spec decoder
        // (guards against a Forge Q2_K/Q3_K decoder regression).
        auto dforge = get_dequant_row_fn(dt);
        std::vector<float> back_forge(static_cast<size_t>(n), 0.0f);
        dforge(q_out.data(), back_forge.data(), n, 0);
        Acc a_forge = accuracy(back, back_forge);
        std::snprintf(msg, sizeof(msg), "%s kind=%d: Forge decoder == standalone decoder", dt_name,
                      kind);
        CHECK(a_forge.max_abs < 1e-4f, msg);
    }

    // Detector power: a scale-corrupted block MUST be rejected by `bounded`.
    {
        auto golden = make_case(777u, n, 0);
        std::vector<uint8_t> q_out;
        std::vector<float> working;
        auto ok_back = requant_and_decode(golden, dt, n, q_out, working);
        if (!ok_back.empty()) {
            // Corrupt the block scale (double it) on a copy of the good bytes.
            std::vector<uint8_t> bad = q_out;
            const int nb = static_cast<int>(bad.size() / (dt == DataType::Q2_K ? 84 : 110));
            for (int b = 0; b < nb; ++b) {
                uint8_t* bp = bad.data() + b * (dt == DataType::Q2_K ? 84 : 110);
                const uint16_t d_off = (dt == DataType::Q2_K) ? 80 : 108;
                float dval = h2f(*reinterpret_cast<uint16_t*>(bp + d_off));
                const uint16_t nd = f2h(dval * 2.0f);
                std::memcpy(bp + d_off, &nd, 2);
            }
            std::vector<float> bad_dec(static_cast<size_t>(n), 0.0f);
            if (dt == DataType::Q2_K)
                standalone_decode_q2_k(bad.data(), n, bad_dec);
            else
                standalone_decode_q3_k(bad.data(), n, bad_dec);
            Acc ab = accuracy(working, bad_dec);
            char msg[160];
            std::snprintf(msg, sizeof(msg), "%s: detector rejects scale-corrupted block", dt_name);
            CHECK(!bounded(ab, levels), msg);
        }
    }
    return g_fail - failures_before;
}

// ---------------------------------------------------------------------------
// select_quant_type routing + QuantPolicy::enabled() unit tests.
// ---------------------------------------------------------------------------
static void policy_checks() {
    // Default-constructed policy: every slot == default_type (Q4_K) -> disabled.
    QuantPolicy def;
    CHECK(!def.enabled(), "default QuantPolicy is disabled");
    CHECK(select_quant_type(def, "blk.0.attn_q.weight") == DataType::Q4_K,
          "default: attn_q -> Q4_K");
    CHECK(select_quant_type(def, "blk.0.ffn_down.weight") == DataType::Q4_K,
          "default: ffn_down -> Q4_K");

    // q3_k_m preset: enabled, ffn_down -> Q2_K, output -> Q4_K, others -> Q3_K.
    QuantPolicy p = QuantPolicy::q3_k_m();
    CHECK(p.enabled(), "q3_k_m preset is enabled");
    CHECK(p.ffn_down_type == DataType::Q2_K, "q3_k_m: ffn_down = Q2_K");
    CHECK(p.output_type == DataType::Q4_K, "q3_k_m: output = Q4_K");
    CHECK(select_quant_type(p, "blk.0.attn_q.weight") == DataType::Q3_K, "q3_k_m: attn_q -> Q3_K");
    CHECK(select_quant_type(p, "blk.0.attn_k.weight") == DataType::Q3_K, "q3_k_m: attn_k -> Q3_K");
    CHECK(select_quant_type(p, "blk.0.attn_v.weight") == DataType::Q3_K, "q3_k_m: attn_v -> Q3_K");
    CHECK(select_quant_type(p, "blk.0.ffn_gate.weight") == DataType::Q3_K,
          "q3_k_m: ffn_gate -> Q3_K");
    CHECK(select_quant_type(p, "blk.0.ffn_up.weight") == DataType::Q3_K, "q3_k_m: ffn_up -> Q3_K");
    CHECK(select_quant_type(p, "blk.0.ffn_down.weight") == DataType::Q2_K,
          "q3_k_m: ffn_down -> Q2_K");
    CHECK(select_quant_type(p, "output.weight") == DataType::Q4_K, "q3_k_m: output -> Q4_K");
    CHECK(select_quant_type(p, "token_embd.weight") == DataType::Q3_K,
          "q3_k_m: token_embd -> Q3_K");
    CHECK(select_quant_type(p, "blk.0.ffn_gate_exps.weight") == DataType::Q3_K,
          "q3_k_m: moe expert -> Q3_K");

    // Norms must NOT be routed to a category-specific slot.
    CHECK(select_quant_type(p, "blk.0.attn_q_norm.weight") == DataType::Q3_K,
          "q3_k_m: attn_q_norm -> default (Q3_K), not attn_qk slot");

    // A policy where attn_qk differs from default but the projection/norm split is honored.
    QuantPolicy p2;
    p2.default_type = DataType::Q3_K;
    p2.attn_qk_type = DataType::Q2_K;
    CHECK(p2.enabled(), "policy with attn_qk != default is enabled");
    CHECK(select_quant_type(p2, "blk.0.attn_q.weight") == DataType::Q2_K,
          "attn_q routed to Q2_K slot");
    CHECK(select_quant_type(p2, "blk.0.attn_q_norm.weight") == DataType::Q3_K,
          "attn_q_norm stays default (not Q2_K slot)");
    CHECK(select_quant_type(p2, "blk.0.attn_k.weight") == DataType::Q2_K,
          "attn_k routed to Q2_K slot");

    // MoE experts must take priority over the generic ffn_* routing.
    QuantPolicy p3;
    p3.default_type = DataType::Q3_K;
    p3.ffn_down_type = DataType::Q2_K;
    p3.moe_expert_type = DataType::Q5_K;
    CHECK(select_quant_type(p3, "blk.0.ffn_gate_exps.weight") == DataType::Q5_K,
          "moe expert slot wins over generic");
    CHECK(select_quant_type(p3, "blk.0.ffn_down.weight") == DataType::Q2_K,
          "non-expert ffn_down -> Q2_K");

    // q4_all: 未命中的量化张量统一 Q4_K，attn_gate / ffn_latent_* / output 例外走 Q5_K。
    QuantPolicy p4 = QuantPolicy::q4_all();
    CHECK(p4.enabled(), "q4_all preset is enabled");
    CHECK(select_quant_type(p4, "blk.0.attn_q.weight") == DataType::Q4_K, "q4_all: attn_q -> Q4_K");
    CHECK(select_quant_type(p4, "blk.0.ffn_down.weight") == DataType::Q4_K,
          "q4_all: ffn_down -> Q4_K");
    CHECK(select_quant_type(p4, "blk.0.attn_gate.weight") == DataType::Q5_K,
          "q4_all: attn_gate -> Q5_K");
    CHECK(select_quant_type(p4, "blk.0.ffn_latent_down.weight") == DataType::Q5_K,
          "q4_all: ffn_latent_down -> Q5_K");
    CHECK(select_quant_type(p4, "blk.0.ffn_latent_up.weight") == DataType::Q5_K,
          "q4_all: ffn_latent_up -> Q5_K");
    CHECK(select_quant_type(p4, "output.weight") == DataType::Q5_K, "q4_all: output -> Q5_K");

    // q8_to_q4: 按源 dtype 规则，只把 Q8_0 转成 Q4_K（与名称槽位互斥）。
    QuantPolicy p5 = QuantPolicy::q8_to_q4();
    CHECK(p5.enabled(), "q8_to_q4 preset is enabled");
    CHECK(p5.requant_by_dtype, "q8_to_q4 uses the source-dtype rule");
    CHECK(p5.from_type == DataType::Q8_0 && p5.to_type == DataType::Q4_K, "q8_to_q4: Q8_0 -> Q4_K");
}

// ---------------------------------------------------------------------------
// Loader-path checks: mirror Model::load_from_loader's exact requant decision
// (src/model/model.cpp:488-491): pick target by tensor name via select_quant_type,
// then requant_tensor the GGUF Q4_K source to it. This is the model-free
// equivalent of loading a real Q4_K GGUF with `--quant-policy q3_k_m` — it proves
// the policy routing and the requant encoder/decoder agree at the loader level,
// without a multi-GB model file. The produced Q2_K/Q3_K bytes are verified by the
// same independent spec decoders used above, and cross-checked against Forge's
// production decoder.
// ---------------------------------------------------------------------------
struct LoaderRequant {
    DataType target;
    std::vector<uint8_t> q_out;  // requant result bytes (empty = refused)
    std::vector<float> back;     // spec decode of q_out
    std::vector<float> working;  // exact Q4_K-dequantized input (oracle)
};

static LoaderRequant loader_requant(const QuantPolicy& policy, const std::string& name,
                                    uint32_t seed, int n) {
    LoaderRequant r;
    auto golden = make_case(seed, n, 0);
    const int nb4 = (n + 255) / 256;
    std::vector<uint8_t> q4(static_cast<size_t>(nb4) * 144, 0);
    KVCache::quantize_row(KVCacheDType::Q4_K, golden.data(), q4.data(), n);

    r.working.assign(static_cast<size_t>(n), 0.0f);
    auto dq4 = get_dequant_row_fn(DataType::Q4_K);
    dq4(q4.data(), r.working.data(), n, 0);

    r.target = select_quant_type(policy, name);
    auto src =
        std::make_shared<Tensor>(DataType::Q4_K, std::vector<int64_t>{1, n}, DeviceType::CPU);
    std::memcpy(src->data(), q4.data(), q4.size());
    auto q = requant_tensor(src, r.target);
    if (!q || q->dtype() != r.target)
        return r;  // refused -> empty q_out signals failure
    r.q_out.assign(reinterpret_cast<const uint8_t*>(q->data()),
                   reinterpret_cast<const uint8_t*>(q->data()) + q->nbytes());
    r.back.assign(static_cast<size_t>(n), 0.0f);
    if (r.target == DataType::Q2_K)
        standalone_decode_q2_k(r.q_out.data(), n, r.back);
    else if (r.target == DataType::Q3_K)
        standalone_decode_q3_k(r.q_out.data(), n, r.back);
    else {  // Q4_K (output head / same-type pass-through): decode via Forge decoder
        auto df = get_dequant_row_fn(r.target);
        df(r.q_out.data(), r.back.data(), n, 0);
    }
    return r;
}

static const char* short_name(DataType dt) {
    switch (dt) {
    case DataType::Q2_K:
        return "Q2_K";
    case DataType::Q3_K:
        return "Q3_K";
    case DataType::Q4_K:
        return "Q4_K";
    default:
        return "?";
    }
}

static void loader_path_checks() {
    QuantPolicy p = QuantPolicy::q3_k_m();
    struct Case {
        const char* name;
        DataType expected;
        int levels;
    };
    Case cases[] = {
        {"blk.0.attn_q.weight", DataType::Q3_K, 8},
        {"blk.0.attn_k.weight", DataType::Q3_K, 8},
        {"blk.0.attn_v.weight", DataType::Q3_K, 8},
        {"blk.0.ffn_gate.weight", DataType::Q3_K, 8},
        {"blk.0.ffn_up.weight", DataType::Q3_K, 8},
        {"blk.0.ffn_down.weight", DataType::Q2_K, 4},
        {"output.weight", DataType::Q4_K, 15},
        {"token_embd.weight", DataType::Q3_K, 8},
        {"blk.0.ffn_gate_exps.weight", DataType::Q3_K, 8},
        {"blk.0.attn_q_norm.weight", DataType::Q3_K, 8},
    };
    const int n = 5 * 256;
    uint32_t seed = 99001u;
    for (const auto& c : cases) {
        auto r = loader_requant(p, c.name, seed++, n);
        char msg[200];
        std::snprintf(msg, sizeof(msg), "loader: %s target == %s", c.name, short_name(c.expected));
        CHECK(r.target == c.expected, msg);
        std::snprintf(msg, sizeof(msg), "loader: %s requant produced %s tensor", c.name,
                      short_name(r.target));
        CHECK(!r.q_out.empty(), msg);
        if (r.q_out.empty())
            continue;
        Acc a = accuracy(r.working, r.back);
        std::snprintf(msg, sizeof(msg), "loader: %s bounded by %d-bit spec", c.name, c.levels);
        CHECK(bounded(a, c.levels), msg);
        if (r.target != DataType::Q4_K) {
            auto dforge = get_dequant_row_fn(r.target);
            std::vector<float> bf(static_cast<size_t>(n), 0.0f);
            dforge(r.q_out.data(), bf.data(), n, 0);
            Acc af = accuracy(r.back, bf);
            std::snprintf(msg, sizeof(msg), "loader: %s Forge decoder == standalone", c.name);
            CHECK(af.max_abs < 1e-4f, msg);
        }
    }
}

int main() {
    std::printf("== Q2_K / Q3_K load-side requant: spec-decoder round-trip ==\n");
    roundtrip_checks(DataType::Q2_K, 4);
    roundtrip_checks(DataType::Q3_K, 8);
    policy_checks();
    loader_path_checks();
    std::printf("\n%s (%d checks, %d failures)\n", g_fail == 0 ? "PASSED" : "FAILED", g_checks,
                g_fail);
    return g_fail == 0 ? 0 : 1;
}
