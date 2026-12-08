// Prefill numerical reference sweep for the FP16 GQA prefill path.
//
// WHY THIS EXISTS
// ---------------
// The two M5 attention sweeps (test_attention_backends.cpp / test_attention_oracle.cpp)
// are DECODE-ONLY (single query row). The TensorCore (wmma) prefill kernel is
// gated to head_dim==64 today, so extending it to >64 has no prefill-shaped
// regression net. Per the roadmap's principle 2 ("build the net before touching
// inference code"), this file establishes that net FIRST.
//
// WHAT IT CHECKS (per shape x head_dim x GQA geometry)
//   1. CPU FP32 causal GQA prefill reference (independent, FP32 math).
//   2. The frozen vectorized FP16 prefill baseline vs that reference.
//   3. The production FP16 prefill entry vs that reference.
//   4. ROUTING: the production entry must be BITWISE identical to whichever
//      arm it is supposed to select:
//        - hd=64, causal, no mask   -> wmma (mma_cfg winner 64/16/4)
//        - everything else          -> vectorized baseline
//      A wrong gate therefore fails here instead of silently changing numbers.
//   5. stream A/B (legacy vs non-default stream) bitwise, for the production
//      entry. This is the CUDA-Graph capture-safety proxy.
//   6. Tail shapes: q/kv not multiples of the MMA tile (BR=64/BC=16), kv>q,
//      and non-causal / masked scope must stay on the vectorized arm.
//
// A/B for the hd>64 MMA extension:
//   FORGE_MMA_PREFILL_HD=0  (default)  hd>64 falls back to vectorized
//   FORGE_MMA_PREFILL_HD=1            hd>64 uses wmma (when implemented)
// Both arms must pass every numeric gate; the routing assertion switches with
// the env so a silently-ignored flag is caught (see EXPECT_MMA_HD below).
//
// Requires CUDA; skips gracefully without a GPU.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "forge/cuda_kernels.h"

namespace {

int g_fail = 0;
int g_checks = 0;

#define CHECK(cond, msg)                                              \
    do {                                                              \
        ++g_checks;                                                   \
        if (!(cond)) {                                                \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, msg); \
            ++g_fail;                                                 \
        }                                                             \
    } while (0)

uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    const uint32_t man = x & 0x7FFFFFu;
    if (exp <= 0)
        return static_cast<uint16_t>(sign);
    if (exp >= 31)
        return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (man >> 13));
}
float f16_to_f32(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1u;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    float s = sign ? -1.0f : 1.0f;
    if (exp == 0)
        return (mant == 0) ? 0.0f : std::ldexp(static_cast<float>(mant), -24) * s;
    if (exp == 31)
        return std::numeric_limits<float>::infinity() * s;
    return std::ldexp(static_cast<float>(mant + 1024), static_cast<int>(exp) - 25) * s;
}

// Independent CPU FP32 causal GQA prefill reference. q_pos is right-aligned
// (kv_len - q_len + qi), matching both CUDA prefill kernels. IMPORTANT: inputs
// are the FP16-ROUNDED values (the exact bytes the GPU reads), so the reference
// measures kernel math only, not input rounding. The vectorized kernel ignores
// `causal` when an additive mask is present (mask supersedes it) -- mirror that.
void ref_gqa_prefill_fp32(const float* Q, const float* K, const float* V, float* O, int q_len,
                          int kv_len, int nh, int nkv, int hd, bool causal, const float* mask) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const int kg = nh / nkv;
    for (int qi = 0; qi < q_len; ++qi) {
        const int q_pos = kv_len - q_len + qi;
        for (int h = 0; h < nh; ++h) {
            const int kvh = h / kg;
            const float* qr = Q + ((size_t)qi * nh + h) * hd;
            std::vector<double> scores(kv_len, -1e30);
            double mx = -1e30;
            for (int j = 0; j < kv_len; ++j) {
                if (mask == nullptr && causal && j > q_pos)
                    continue;
                const float m_val = mask ? mask[(size_t)qi * kv_len + j] : 0.0f;
                if (m_val < -1e20f)
                    continue;
                double dot = 0.0;
                for (int d = 0; d < hd; ++d) {
                    const float kv = K[(size_t)j * nkv * hd + kvh * hd + d];
                    dot += static_cast<double>(qr[d]) * static_cast<double>(kv);
                }
                double s = dot * static_cast<double>(scale) + static_cast<double>(m_val);
                scores[j] = s;
                mx = std::max(mx, s);
            }
            double sum = 0.0;
            for (int j = 0; j < kv_len; ++j) {
                scores[j] = std::exp(scores[j] - mx);
                sum += scores[j];
            }
            float* orow = O + ((size_t)qi * nh + h) * hd;
            for (int d = 0; d < hd; ++d) {
                double acc = 0.0;
                for (int j = 0; j < kv_len; ++j)
                    acc += scores[j] * static_cast<double>(V[(size_t)j * nkv * hd + kvh * hd + d]);
                orow[d] = static_cast<float>(acc / sum);
            }
        }
    }
}

struct DevBuf {
    void* p = nullptr;
    size_t bytes = 0;
    explicit DevBuf(size_t n) : bytes(n) {
        if (cudaMalloc(&p, n) != cudaSuccess) {
            std::printf("FAIL cudaMalloc(%zu)\n", n);
            ++g_fail;
            p = nullptr;
        }
    }
    ~DevBuf() {
        if (p)
            cudaFree(p);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
};

std::vector<uint16_t> to_host(const DevBuf& d, size_t count) {
    std::vector<uint16_t> out(count);
    if (d.p)
        cudaMemcpy(out.data(), d.p, count * 2, cudaMemcpyDeviceToHost);
    return out;
}

void to_host_f32(const DevBuf& d, std::vector<float>& out) {
    auto codes = to_host(d, out.size());
    for (size_t i = 0; i < out.size(); ++i)
        out[i] = f16_to_f32(codes[i]);
}

// Which arm the production entry is expected to pick. `extended` mirrors
// FORGE_MMA_PREFILL_HD; the extension is opt-in so the default stays bitwise.
bool expect_mma(int hd, bool causal, const void* mask, bool extended) {
    if (!causal || mask != nullptr)
        return false;
    if (hd == 64)
        return true;
    if (!extended)
        return false;
    return hd == 96 || hd == 128;
}

struct Shape {
    int q, kv, nh, nkv, hd;
    bool causal;
    bool masked;
};

void run_case(const Shape& s, bool extended, std::mt19937& rng, char* msg, size_t msgcap) {
    const size_t nq = (size_t)s.q * s.nh * s.hd;
    const size_t nkv = (size_t)s.kv * s.nkv * s.hd;
    const size_t no = (size_t)s.q * s.nh * s.hd;
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<uint16_t> qc(nq), kc(nkv), vc(nkv), mc(s.masked ? (size_t)s.q * s.kv : 0);
    std::vector<float> qf(nq), kf(nkv), vf(nkv), mf(mc.size());
    for (size_t i = 0; i < nq; ++i) {
        qf[i] = dist(rng);
        qc[i] = f32_to_f16(qf[i]);
    }
    for (size_t i = 0; i < nkv; ++i) {
        kf[i] = dist(rng);
        kc[i] = f32_to_f16(kf[i]);
        vf[i] = dist(rng);
        vc[i] = f32_to_f16(vf[i]);
    }
    for (size_t i = 0; i < mc.size(); ++i) {
        mf[i] = dist(rng) * 0.1f;
        mc[i] = f32_to_f16(mf[i]);
    }

    DevBuf dq(nq * 2), dk(nkv * 2), dv(nkv * 2), dm(mc.size() * 2 ? mc.size() * 2 : 2);
    DevBuf o_prod(no * 2), o_vec(no * 2), o_mma(no * 2), o_stream(no * 2);
    if (!dq.p || !dk.p || !dv.p || !dm.p)
        return;
    // Deterministic failure if a requested arm refuses to launch: an unwritten
    // output stays a known sentinel instead of whatever was in VRAM.
    cudaMemset(o_prod.p, 0, no * 2);
    cudaMemset(o_vec.p, 0, no * 2);
    cudaMemset(o_mma.p, 0, no * 2);
    cudaMemset(o_stream.p, 0, no * 2);
    cudaMemcpy(dq.p, qc.data(), nq * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk.p, kc.data(), nkv * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dv.p, vc.data(), nkv * 2, cudaMemcpyHostToDevice);
    if (!mc.empty())
        cudaMemcpy(dm.p, mc.data(), mc.size() * 2, cudaMemcpyHostToDevice);

    const __half* Q = static_cast<const __half*>(dq.p);
    const __half* K = static_cast<const __half*>(dk.p);
    const __half* V = static_cast<const __half*>(dv.p);
    const __half* MASK = mc.empty() ? nullptr : static_cast<const __half*>(dm.p);

    // CPU reference must see the SAME FP16-rounded bytes the GPU reads.
    for (size_t i = 0; i < nq; ++i)
        qf[i] = f16_to_f32(qc[i]);
    for (size_t i = 0; i < nkv; ++i) {
        kf[i] = f16_to_f32(kc[i]);
        vf[i] = f16_to_f32(vc[i]);
    }
    for (size_t i = 0; i < mc.size(); ++i)
        mf[i] = f16_to_f32(mc[i]);

    // Frozen vectorized baseline.
    forge::cuda::launch_flash_attention_gqa_prefill_fp16_vectorized(
        Q, K, V, static_cast<__half*>(o_vec.p), s.q, s.kv, s.nh, s.nkv, s.hd, MASK, s.causal, 0);
    // Production entry (routes to wmma or vectorized).
    forge::cuda::launch_flash_attention_gqa_prefill_fp16(
        Q, K, V, static_cast<__half*>(o_prod.p), s.q, s.kv, s.nh, s.nkv, s.hd, MASK, s.causal, 0);
    // Explicit wmma winner config, when the shape is in the wmma scope.
    const bool in_wmma_scope = expect_mma(s.hd, s.causal, MASK, extended);
    if (in_wmma_scope) {
        forge::cuda::launch_flash_attention_gqa_prefill_mma_cfg(
            Q, K, V, static_cast<__half*>(o_mma.p), s.q, s.kv, s.nh, s.nkv, s.hd, s.causal, 64, 16,
            4, 0);
    }
    // stream A/B on the production entry.
    cudaStream_t cs = nullptr;
    CHECK(cudaStreamCreate(&cs) == cudaSuccess, "cudaStreamCreate");
    forge::cuda::launch_flash_attention_gqa_prefill_fp16(Q, K, V, static_cast<__half*>(o_stream.p),
                                                         s.q, s.kv, s.nh, s.nkv, s.hd, MASK,
                                                         s.causal, cs);
    cudaStreamSynchronize(cs);
    cudaDeviceSynchronize();
    cudaStreamDestroy(cs);
    const cudaError_t ce = cudaGetLastError();
    std::snprintf(msg, msgcap, "q=%d kv=%d nh=%d nkv=%d hd=%d causal=%d mask=%d : cuda_err=%s", s.q,
                  s.kv, s.nh, s.nkv, s.hd, s.causal ? 1 : 0, s.masked ? 1 : 0,
                  cudaGetErrorString(ce));
    CHECK(ce == cudaSuccess, msg);

    std::vector<float> got_prod(no), got_vec(no), got_mma(no);
    std::vector<float> ref(no);
    to_host_f32(o_prod, got_prod);
    to_host_f32(o_vec, got_vec);
    if (in_wmma_scope)
        to_host_f32(o_mma, got_mma);
    // CPU reference works on the FP32 inputs (before f16 rounding).
    ref_gqa_prefill_fp32(qf.data(), kf.data(), vf.data(), ref.data(), s.q, s.kv, s.nh, s.nkv, s.hd,
                         s.causal, mf.empty() ? nullptr : mf.data());

    // Tolerance: FP16 I/O + FP32 math. Inputs are rounded to f16, so allow a
    // little more than the in-file reference used in test_attention_fp16.cpp.
    const float tol_ref = 2e-2f;
    float d_prod = 0.0f, d_vec = 0.0f, d_prod_vec = 0.0f, d_prod_mma = 0.0f;
    for (size_t i = 0; i < no; ++i) {
        d_prod = std::max(d_prod, std::fabs(got_prod[i] - ref[i]));
        d_vec = std::max(d_vec, std::fabs(got_vec[i] - ref[i]));
        d_prod_vec = std::max(d_prod_vec, std::fabs(got_prod[i] - got_vec[i]));
        if (in_wmma_scope)
            d_prod_mma = std::max(d_prod_mma, std::fabs(got_prod[i] - got_mma[i]));
    }
    std::snprintf(msg, msgcap,
                  "q=%d kv=%d nh=%d nkv=%d hd=%d causal=%d mask=%d : prod/ref=%.3e "
                  "vec/ref=%.3e prod-vs-vec=%.3e prod-vs-mma=%.3e",
                  s.q, s.kv, s.nh, s.nkv, s.hd, s.causal ? 1 : 0, s.masked ? 1 : 0, d_prod, d_vec,
                  d_prod_vec, d_prod_mma);
    CHECK(d_prod < tol_ref, msg);
    CHECK(d_vec < tol_ref, msg);

    // Routing assertion: production must be BITWISE identical to its expected
    // arm. This is what catches a gate that silently widens or narrows.
    auto cp = to_host(o_prod, no), cv = to_host(o_vec, no);
    if (in_wmma_scope) {
        auto cm = to_host(o_mma, no);
        std::snprintf(msg, msgcap, "routing q=%d hd=%d expected=wmma(64,16,4) bitwise", s.q, s.hd);
        CHECK(cp == cm, msg);
        CHECK(d_prod_vec < 5e-3f, msg);  // wmma is NOT bitwise vs vectorized
    } else {
        std::snprintf(msg, msgcap,
                      "routing q=%d hd=%d causal=%d mask=%d expected=vectorized "
                      "bitwise (prod-vs-vec=%.3e)",
                      s.q, s.hd, s.causal ? 1 : 0, s.masked ? 1 : 0, d_prod_vec);
        CHECK(cp == cv, msg);
    }

    // stream A/B must be bitwise.
    auto cstream = to_host(o_stream, no);
    std::snprintf(msg, msgcap, "stream A/B q=%d hd=%d bitwise", s.q, s.hd);
    CHECK(cp == cstream, msg);

    std::printf(
        "  q=%-3d kv=%-3d nh=%-2d nkv=%-2d hd=%-3d causal=%d mask=%d  "
        "prod/ref=%.2e vec/ref=%.2e prod-vec=%.2e  %s\n",
        s.q, s.kv, s.nh, s.nkv, s.hd, s.causal ? 1 : 0, s.masked ? 1 : 0, d_prod, d_vec, d_prod_vec,
        in_wmma_scope ? "wmma" : "vectorized");
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("SKIP: no CUDA device available (test_mma_prefill_ref)\n");
        return 0;
    }

    const char* env = std::getenv("FORGE_MMA_PREFILL_HD");
    const bool extended = env && env[0] == '1';
    std::printf("=== FP16 prefill reference sweep (FORGE_MMA_PREFILL_HD=%s) ===\n",
                extended ? "1 (hd>64 MMA enabled)" : "0 (default: hd=64 only)");

    // Tail shapes: q/kv not multiples of BR=64 / BC=16, kv > q, and small q.
    const int qs[] = {16, 48, 64};
    const int kvs[] = {64, 80, 128};
    const int hds[] = {64, 96, 128};
    const int geoms[][2] = {{8, 2}, {16, 4}, {4, 2}};
    std::mt19937 rng(0x5A17C0DEu);
    char msg[320];

    for (int hd : hds) {
        for (int q : qs) {
            for (int kv : kvs) {
                if (kv < q)
                    continue;
                const auto& gm = geoms[(q / 16 + kv / 16) % 3];
                run_case(Shape{q, kv, gm[0], gm[1], hd, true, false}, extended, rng, msg,
                         sizeof(msg));
            }
        }
    }
    // Out-of-wmma-scope shapes must stay on the vectorized arm, at every hd.
    for (int hd : hds) {
        run_case(Shape{16, 64, 8, 2, hd, false, false}, extended, rng, msg, sizeof(msg));
        run_case(Shape{16, 64, 8, 2, hd, true, true}, extended, rng, msg, sizeof(msg));
    }

    std::printf("\n=== %d/%d checks passed ===\n", g_checks - g_fail, g_checks);
    return g_fail == 0 ? 0 : 1;
}
