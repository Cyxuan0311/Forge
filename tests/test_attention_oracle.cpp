// Cross-validation of Forge's CUDA attention backends against an EXTERNAL
// oracle: FlashInfer's single_decode_with_kv_cache (an independent engine,
// FP16 precision). This is the "flashinfer oracle" track requested alongside
// the CPU-FP32 reference sweep in test_attention_backends.cpp.
//
// Methodology (golden-file cross-validation):
//   1. tests/oracle/gen_oracle.py (needs torch + flashinfer) writes, for each
//      (KV-dtype config, head_dim, GQA geometry), an attn_oracle_*.bin file
//      containing:
//         q          [nh, head_dim]            float32
//         K/V cache  [kv_len, nkv, head_dim]   float32  (the DEQUANTIZED baseline)
//         o_ref      [nh, head_dim]            float32  (FlashInfer FP16 decode)
//      FlashInfer only accepts FP16 I/O, so the reference is FP16-precision;
//      that is exactly the right yardstick for Forge's FP16 kernel, and the
//      quantized backends' deviation is then dominated by their own quant error.
//   2. This test loads each attn_oracle_*.bin and replays Forge's backends on
//      the SAME dequantized K/V -- re-quantizing for the quantized backends --
//      then asserts the output matches o_ref within a precision-appropriate tol.
//      Because the engine is independent, agreement cross-validates Forge.
//
// If no oracle files are present, the test SKIPs (returns 0) so CI stays green
// without torch/flashinfer installed. The oracle dir is argv[1], else
// $FORGE_ORACLE_DIR, else ./oracle. The ctest passes ${CMAKE_BINARY_DIR}/oracle.

#include <dirent.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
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

// ---------- oracle binary format (MUST match tests/oracle/gen_oracle.py) ----------
static const uint32_t kOracleMagic = 0x4F52434C;  // 'ORCL'
static const uint32_t kOracleVersion = 1;
// dtype codes (mirror Forge's KVCacheDType + a couple of future ones):
// 0 FP32, 1 F16, 2 Q8_0, 3 Q4_0, 4 Q4_K, 5 FP8_E4M3

static KVCacheDType code_to_dt(uint32_t c) {
    switch (c) {
    case 0:
        return KVCacheDType::FP32;
    case 1:
        return KVCacheDType::F16;
    case 2:
        return KVCacheDType::Q8_0;
    case 3:
        return KVCacheDType::Q4_0;
    case 4:
        return KVCacheDType::Q4_K;
    case 5:
        return KVCacheDType::FP8_E4M3;
    default:
        return KVCacheDType::FP32;
    }
}

struct OracleCase {
    KVCacheDType tk, tv;
    int head_dim, nkv, nh, kv_len;
    std::vector<float> q, k, v, o_ref;
};

static bool read_u32(const uint8_t*& p, size_t& rem, uint32_t& out) {
    if (rem < 4)
        return false;
    std::memcpy(&out, p, 4);
    p += 4;
    rem -= 4;
    return true;
}
static bool read_floats(const uint8_t*& p, size_t& rem, std::vector<float>& out, size_t n) {
    if (rem < n * 4)
        return false;
    out.resize(n);
    std::memcpy(out.data(), p, n * 4);
    p += n * 4;
    rem -= n * 4;
    return true;
}

static bool load_oracle(const std::string& path, OracleCase& oc) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f)
        return false;
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    size_t rd = std::fread(buf.data(), 1, static_cast<size_t>(sz), f);
    std::fclose(f);
    if (rd != static_cast<size_t>(sz))
        return false;
    const uint8_t* p = buf.data();
    size_t rem = buf.size();
    uint32_t magic, version, tk, tv, hd, nkv, nh, kvlen;
    if (!read_u32(p, rem, magic) || magic != kOracleMagic)
        return false;
    if (!read_u32(p, rem, version) || version != kOracleVersion)
        return false;
    if (!read_u32(p, rem, tk) || !read_u32(p, rem, tv) || !read_u32(p, rem, hd) ||
        !read_u32(p, rem, nkv) || !read_u32(p, rem, nh) || !read_u32(p, rem, kvlen))
        return false;
    oc.tk = code_to_dt(tk);
    oc.tv = code_to_dt(tv);
    oc.head_dim = static_cast<int>(hd);
    oc.nkv = static_cast<int>(nkv);
    oc.nh = static_cast<int>(nh);
    oc.kv_len = static_cast<int>(kvlen);
    const size_t kv_dim = static_cast<size_t>(nkv) * hd;
    if (!read_floats(p, rem, oc.q, static_cast<size_t>(nh) * hd))
        return false;
    // The golden K/V are stored token-major: [kv_len][nkv][head_dim] = kv_len*kv_dim.
    if (!read_floats(p, rem, oc.k, static_cast<size_t>(kvlen) * kv_dim))
        return false;
    if (!read_floats(p, rem, oc.v, static_cast<size_t>(kvlen) * kv_dim))
        return false;
    if (!read_floats(p, rem, oc.o_ref, static_cast<size_t>(nh) * hd))
        return false;
    return true;
}

#ifdef USE_CUDA
#    include <cuda_runtime.h>

#    include "forge/cuda_kernels.h"

// --- borrowed verbatim from test_attention_backends.cpp: quant + dispatch ---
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
    default:
        break;
    }
    KVCache::quantize_row(dt, src, dst, n);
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
    default:
        return "?";
    }
}

// Tolerances vs the FP16 oracle, which is computed on the UNQUANTIZED K/V.
// The oracle is an independent engine, so a quantized backend's deviation is
// dominated by its own quant error -- not by kernel error (kernel-level
// correctness is checked tightly in test_attention_backends.cpp against a
// CPU reference built from the DEQUANTIZED cache). Measured end-to-end quant
// error on these golden inputs: f16 ~3e-4, q8_0 ~1e-2, q4_0 ~0.12-0.20.
// Keep ~1.5x headroom over that floor; a real kernel fault produces O(1)
// garbage, far outside even the q4_0 tolerance.
static float tol_for(CudaAttnBackend b) {
    switch (b) {
    case CudaAttnBackend::FusedFp16:
        return 1.5e-3f;  // both engines FP16
    case CudaAttnBackend::Fp32Materialize:
        return 2e-2f;  // FP16 oracle vs FP32 kernel
    case CudaAttnBackend::FusedQ8_0:
        return 3e-2f;  // 8-bit quant floor
    case CudaAttnBackend::FusedQ4_0:
    case CudaAttnBackend::FusedMixed:
        return 3e-1f;  // 4-bit quant floor
    default:
        return 3e-2f;
    }
}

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
    case CudaAttnBackend::FusedMixed:
        return cuda::launch_fused_flash_attention_gqa_decode_mixed(d_q, d_kq, d_vq, d_o, kv_len, nh,
                                                                   nkv, head_dim, kstride, vstride,
                                                                   fmt_code(tk), fmt_code(tv));
    default:
        return false;
    }
}

static void run_oracle_case(const OracleCase& oc, const std::string& name) {
    cudaDeviceSynchronize();
    (void)cudaGetLastError();  // flush any pending async error from a previous file's kernel
    const int hd = oc.head_dim, nkv = oc.nkv, nh = oc.nh, kv_len = oc.kv_len;
    const size_t kv_dim = static_cast<size_t>(nkv) * hd;
    const size_t blocks = static_cast<size_t>(kv_len) * nkv;

    const size_t kstride = KVCache::block_nbytes(oc.tk, kv_dim);
    const size_t vstride = KVCache::block_nbytes(oc.tv, kv_dim);
    // fp32 dequantized cache in Forge decode layout (blocks rows of kv_dim); only
    // the first kv_len rows carry real token data, mirroring test_attention_backends.
    std::vector<float> kfp(blocks * kv_dim, 0.0f), vfp(blocks * kv_dim, 0.0f);
    std::memcpy(kfp.data(), oc.k.data(), static_cast<size_t>(kv_len) * kv_dim * sizeof(float));
    std::memcpy(vfp.data(), oc.v.data(), static_cast<size_t>(kv_len) * kv_dim * sizeof(float));
    uint8_t *d_kq = nullptr, *d_vq = nullptr;
    float *d_kf = nullptr, *d_vf = nullptr, *d_q = nullptr, *d_o = nullptr;
    float *d_kfp_src = nullptr, *d_vfp_src = nullptr;
    cudaMalloc(&d_kq, blocks * kstride);
    cudaMalloc(&d_vq, blocks * vstride);
    cudaMalloc(&d_kf, blocks * kv_dim * sizeof(float));
    cudaMalloc(&d_vf, blocks * kv_dim * sizeof(float));
    cudaMalloc(&d_kfp_src, blocks * kv_dim * sizeof(float));
    cudaMalloc(&d_vfp_src, blocks * kv_dim * sizeof(float));
    cudaMalloc(&d_q, oc.q.size() * sizeof(float));
    cudaMalloc(&d_o, static_cast<size_t>(nh) * hd * sizeof(float));
    cudaMemcpy(d_kf, kfp.data(), blocks * kv_dim * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_vf, vfp.data(), blocks * kv_dim * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_kfp_src, kfp.data(), blocks * kv_dim * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_vfp_src, vfp.data(), blocks * kv_dim * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_q, oc.q.data(), oc.q.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_o, 0, static_cast<size_t>(nh) * hd * sizeof(float));

    // Quantize on the device: launch_quantize_* kernels read DEVICE pointers (the
    // engine hands them d_k/d_v), so passing the host kfp/kq pointers is an illegal
    // memory access that surfaces as a sticky error on a later, unrelated kernel.
    // Skip FP32: it has no quantized buffer and the CPU quantize path (memcpy)
    // would dereference the device source pointer.
    for (size_t r = 0; r < blocks; ++r) {
        if (oc.tk != KVCacheDType::FP32)
            quantize_row_engine(oc.tk, d_kfp_src + r * kv_dim, d_kq + r * kstride,
                                static_cast<int>(kv_dim));
        if (oc.tv != KVCacheDType::FP32)
            quantize_row_engine(oc.tv, d_vfp_src + r * kv_dim, d_vq + r * vstride,
                                static_cast<int>(kv_dim));
    }

    const AttnProblem p{DeviceType::CUDA, DataType::FP32, oc.tk, oc.tv, hd, false, false, false};
    // Every backend the capability table admits is exercised, including
    // FusedMixed (asymmetric KV). The earlier "illegal access on q8_0/f16" was
    // a misattributed sticky error from the host-pointer quantize calls; now
    // that quantization runs on the device, FusedMixed launches cleanly.
    const CudaAttnBackend targets[] = {CudaAttnBackend::Fp32Materialize, CudaAttnBackend::FusedFp16,
                                       CudaAttnBackend::FusedQ4_0, CudaAttnBackend::FusedQ8_0,
                                       CudaAttnBackend::FusedMixed};
    char msg[320];
    for (auto backend : targets) {
        if (!backend_capable(backend, p))
            continue;  // table rejects -> not exercised
        setenv("FORGE_ATTN_BACKEND", attn_backend_name(backend), 1);
        const CudaAttnBackend chosen = choose_attention_backend(p);
        std::snprintf(msg, sizeof(msg), "%s oracle override %s -> %s", name.c_str(),
                      attn_backend_name(backend), attn_backend_name(chosen));
        CHECK(chosen == backend, msg);
        if (chosen != backend)
            continue;

        cudaDeviceSynchronize();
        (void)cudaGetLastError();  // flush pending async error before attributing to this dispatch
        const bool launched = dispatch_backend(backend, d_q, d_o, d_kq, d_vq, d_kf, d_vf, kstride,
                                               vstride, oc.tk, oc.tv, kv_len, nh, nkv, hd);
        std::snprintf(msg, sizeof(msg), "%s oracle %s launches", name.c_str(),
                      attn_backend_name(backend));
        CHECK(launched, msg);
        if (!launched)
            continue;
        cudaDeviceSynchronize();
        {
            cudaError_t ce = cudaGetLastError();
            if (ce != cudaSuccess)
                std::printf("CUDA-ERR %s for %s in %s\n", cudaGetErrorString(ce),
                            attn_backend_name(backend), name.c_str());
        }

        std::vector<float> got(static_cast<size_t>(nh) * hd);
        cudaMemcpy(got.data(), d_o, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
        float wabs = 0.0f, gmax = 0.0f, omax = 0.0f;
        for (size_t i = 0; i < got.size(); ++i) {
            const float d = std::fabs(got[i] - oc.o_ref[i]);
            wabs = std::max(wabs, d);
            gmax = std::max(gmax, std::fabs(got[i]));
            omax = std::max(omax, std::fabs(oc.o_ref[i]));
        }
        // Normalise by the OUTPUT magnitude, never by each element: dividing by
        // (|o_ref[i]| + eps) explodes on near-zero components even when the
        // absolute deviation is pure FP16 rounding noise (~4e-4).
        const float wrel = wabs / (omax + 1e-3f);
        const float tol = tol_for(backend);
        std::snprintf(
            msg, sizeof(msg),
            "%s oracle %s vs flashinfer (abs=%.2e rel=%.2e gotmax=%.2e orefmax=%.2e tol=%.2e)",
            name.c_str(), attn_backend_name(backend), wabs, wrel, gmax, omax, tol);
        CHECK(wabs < tol && wrel < tol, msg);
        cudaMemset(d_o, 0, static_cast<size_t>(nh) * hd * sizeof(float));
    }

    // AUTO pass: natural selection must also agree with the oracle.
    unsetenv("FORGE_ATTN_BACKEND");
    const CudaAttnBackend auto_b = choose_attention_backend(p);
    if (auto_b == CudaAttnBackend::Unsupported) {
        std::snprintf(msg, sizeof(msg), "%s oracle auto selects a backend", name.c_str());
        CHECK(false, msg);
    } else {
        cudaDeviceSynchronize();
        (void)cudaGetLastError();  // flush pending async error before auto dispatch
        const bool launched = dispatch_backend(auto_b, d_q, d_o, d_kq, d_vq, d_kf, d_vf, kstride,
                                               vstride, oc.tk, oc.tv, kv_len, nh, nkv, hd);
        std::snprintf(msg, sizeof(msg), "%s oracle auto %s launches", name.c_str(),
                      attn_backend_name(auto_b));
        CHECK(launched, msg);
        if (launched) {
            cudaDeviceSynchronize();
            std::vector<float> got(static_cast<size_t>(nh) * hd);
            cudaMemcpy(got.data(), d_o, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
            float wabs = 0.0f, omax = 0.0f;
            for (size_t i = 0; i < got.size(); ++i) {
                wabs = std::max(wabs, std::fabs(got[i] - oc.o_ref[i]));
                omax = std::max(omax, std::fabs(oc.o_ref[i]));
            }
            const float wrel = wabs / (omax + 1e-3f);
            const float tol = tol_for(auto_b);
            std::snprintf(msg, sizeof(msg),
                          "%s oracle auto %s vs flashinfer (abs=%.2e rel=%.2e tol=%.2e)",
                          name.c_str(), attn_backend_name(auto_b), wabs, wrel, tol);
            CHECK(wabs < tol && wrel < tol, msg);
        }
    }

    cudaFree(d_kq);
    cudaFree(d_vq);
    cudaFree(d_kf);
    cudaFree(d_vf);
    cudaFree(d_kfp_src);
    cudaFree(d_vfp_src);
    cudaFree(d_q);
    cudaFree(d_o);
}
#endif  // USE_CUDA

int main(int argc, char** argv) {
    std::printf("=== forge-attention-oracle-test (FlashInfer external oracle) ===\n");
    const char* dir = (argc > 1) ? argv[1] : std::getenv("FORGE_ORACLE_DIR");
    if (!dir)
        dir = "./oracle";

    std::vector<std::string> files;
#ifdef USE_CUDA
    DIR* d = opendir(dir);
    if (d) {
        struct dirent* e;
        while ((e = readdir(d)) != nullptr) {
            std::string nm = e->d_name;
            if (nm.rfind("attn_oracle_", 0) == 0 && nm.compare(nm.size() - 4, 4, ".bin") == 0)
                files.push_back(std::string(dir) + "/" + nm);
        }
        closedir(d);
    }
#endif

    if (files.empty()) {
        std::printf("SKIP: no oracle files in '%s'.\n", dir);
        std::printf("  Generate them with: python3 tests/oracle/gen_oracle.py --out %s\n", dir);
        std::printf("  (requires torch + flashinfer). CI without them stays green.\n");
        return 0;
    }
    std::printf("Found %zu oracle files in '%s'.\n", files.size(), dir);
    for (auto& fp : files) {
        OracleCase oc;
        if (!load_oracle(fp, oc)) {
            std::printf("FAIL cannot parse %s\n", fp.c_str());
            ++g_fail;
            ++g_checks;
            continue;
        }
        const std::string name = fp.substr(fp.find_last_of('/') + 1);
#ifdef USE_CUDA
        run_oracle_case(oc, name);
#else
        (void)oc;
        (void)name;
        std::printf("NOTE: built without CUDA; skipping %s\n", name.c_str());
#endif
    }
    std::printf("\n=== %d/%d checks passed ===\n", g_checks - g_fail, g_checks);
    return g_fail == 0 ? 0 : 1;
}
