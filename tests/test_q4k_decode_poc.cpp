// Q4_K fused decode attention — PoC.
//
// Validates that reading Q4_K-quantized KV blocks directly inside the attention
// kernel (online dequant) produces the SAME result as the production path:
//   materialize Q4_K -> FP32  then  FP32 attention.
// Both paths consume the identical Q4_K quantization, so any difference is purely
// the online-vs-offline dequant ordering / FP32 accumulation order, which must be
// tiny. If maxdiff is large, the online dequant logic is wrong.
//
// Also prints the KV storage saving of Q4_K vs FP32 (and vs Q8_0), confirming the
// memory motivation for the WP3 optimization item 5 expansion.
//
// head_dim is fixed at 256 (one Q4_K block per kv-head) — the only layout that
// aligns with the contiguous KV store. This is the real scenario (e.g. spark2_5).

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "forge/cuda_kernels.h"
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

// ---- CPU FP32 reference attention (single query token, GQA) ----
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
        for (int j = 0; j < kv_len; ++j) {
            logits[j] = std::exp(logits[j] - mx);
            sum += logits[j];
        }
        for (int j = 0; j < kv_len; ++j) {
            const float* vrow = v_rows[j].data() + static_cast<size_t>(kvh) * head_dim;
            float p = logits[j] / sum;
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

static void* dev_alloc(size_t bytes) {
    void* p = nullptr;
    cudaMalloc(&p, bytes);
    return p;
}

static float* dev_alloc_f(size_t n) {
    return static_cast<float*>(dev_alloc(n * sizeof(float)));
}

static void dev_free(void* p) {
    if (p)
        cudaFree(p);
}

int main() {
    // head_dim fixed at 256 (one Q4_K block per kv-head); per-token Q4_K row bytes.
    const int head_dim = 256;
    struct Cfg {
        int num_heads, num_kv_heads, kv_len;
    };
    std::vector<Cfg> cfgs = {
        {16, 4, 32}, {16, 4, 256}, {16, 4, 1024}, {32, 8, 256}, {32, 8, 1024}, {40, 8, 512},
    };

    for (size_t ci = 0; ci < cfgs.size(); ++ci) {
        const Cfg& c = cfgs[ci];
        const int num_heads = c.num_heads, num_kv_heads = c.num_kv_heads, kv_len = c.kv_len;
        const int kv_dim = num_kv_heads * head_dim;
        const int total_kv_rows = kv_len * num_kv_heads;
        const size_t q_row_size = static_cast<size_t>(num_kv_heads) * 144;  // Q4_K per token row

        std::vector<float> Q(static_cast<size_t>(num_heads) * head_dim);
        std::vector<float> K(static_cast<size_t>(total_kv_rows) * head_dim);
        std::vector<float> V(static_cast<size_t>(total_kv_rows) * head_dim);
        Rng rng(1234u + static_cast<uint32_t>(ci) * 7919u);
        for (auto& x : Q)
            x = rng.next();
        for (auto& x : K)
            x = rng.next();
        for (auto& x : V)
            x = rng.next();

        float* d_Q = dev_alloc_f(Q.size());
        float* d_K = dev_alloc_f(K.size());
        float* d_V = dev_alloc_f(V.size());
        cudaMemcpy(d_Q, Q.data(), Q.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_K, K.data(), K.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_V, V.data(), V.size() * sizeof(float), cudaMemcpyHostToDevice);

        const size_t qkv_bytes = static_cast<size_t>(total_kv_rows) * 144;  // 1 block/row
        uint8_t* d_qK = static_cast<uint8_t*>(dev_alloc(qkv_bytes));
        uint8_t* d_qV = static_cast<uint8_t*>(dev_alloc(qkv_bytes));
        cuda::launch_quantize_q4_k_matrix(d_K, d_qK, total_kv_rows, head_dim, 0);
        cuda::launch_quantize_q4_k_matrix(d_V, d_qV, total_kv_rows, head_dim, 0);

        // ---- Path A: materialize Q4_K -> FP32, then CPU reference attention ----
        float* d_Kfp32 = dev_alloc_f(static_cast<size_t>(total_kv_rows) * head_dim);
        float* d_Vfp32 = dev_alloc_f(static_cast<size_t>(total_kv_rows) * head_dim);
        cuda::launch_dequant_q4_k_matrix(d_qK, d_Kfp32, total_kv_rows, head_dim, 0);
        cuda::launch_dequant_q4_k_matrix(d_qV, d_Vfp32, total_kv_rows, head_dim, 0);
        std::vector<float> Kfp32(static_cast<size_t>(total_kv_rows) * head_dim);
        std::vector<float> Vfp32(static_cast<size_t>(total_kv_rows) * head_dim);
        cudaMemcpy(Kfp32.data(), d_Kfp32, Kfp32.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(Vfp32.data(), d_Vfp32, Vfp32.size() * sizeof(float), cudaMemcpyDeviceToHost);

        std::vector<std::vector<float>> k_rows(kv_len), v_rows(kv_len);
        for (int j = 0; j < kv_len; ++j) {
            k_rows[j].assign(Kfp32.begin() + static_cast<size_t>(j) * kv_dim,
                             Kfp32.begin() + static_cast<size_t>(j) * kv_dim + kv_dim);
            v_rows[j].assign(Vfp32.begin() + static_cast<size_t>(j) * kv_dim,
                             Vfp32.begin() + static_cast<size_t>(j) * kv_dim + kv_dim);
        }
        std::vector<float> ref_out = reference_attend(Q, k_rows, v_rows, num_kv_heads, head_dim);

        // ---- Path B: direct online-dequant Q4_K fused decode ----
        float* d_O = dev_alloc_f(static_cast<size_t>(num_heads) * head_dim);
        cuda::launch_fused_flash_attention_gqa_decode_q4_k(d_Q, d_qK, d_qV, d_O, kv_len, num_heads,
                                                           num_kv_heads, head_dim, q_row_size,
                                                           nullptr, 0);
        std::vector<float> poc_out(static_cast<size_t>(num_heads) * head_dim);
        cudaMemcpy(poc_out.data(), d_O, poc_out.size() * sizeof(float), cudaMemcpyDeviceToHost);

        float maxdiff = 0.0f;
        for (size_t i = 0; i < ref_out.size(); ++i)
            maxdiff = std::max(maxdiff, std::fabs(ref_out[i] - poc_out[i]));

        char msg[128];
        std::snprintf(msg, sizeof(msg), "cfg[%zu] nh=%d nkv=%d kvlen=%d maxdiff", ci, num_heads,
                      num_kv_heads, kv_len);
        CHECK(maxdiff < 2e-2f, msg);

        const size_t fp32_row = static_cast<size_t>(kv_dim) * 4;
        const size_t q8_row = static_cast<size_t>(kv_dim);  // 1 byte/elem
        std::printf(
            "  detail: maxdiff=%.3e  q4k_row=%zu B  fp32_row=%zu B (%.2f)  "
            "q8_row=%zu B (%.2f)\n",
            maxdiff, q_row_size, fp32_row, (double)q_row_size / fp32_row, q8_row,
            (double)q_row_size / q8_row);

        dev_free(d_Q);
        dev_free(d_K);
        dev_free(d_V);
        dev_free(d_qK);
        dev_free(d_qV);
        dev_free(d_Kfp32);
        dev_free(d_Vfp32);
        dev_free(d_O);
    }

    std::printf("\n%s (%d checks, %d failures)\n", g_fail == 0 ? "PASSED" : "FAILED", g_checks,
                g_fail);
    return g_fail == 0 ? 0 : 1;
}
