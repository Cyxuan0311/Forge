// =========================================================================
// test_gqa_prefill_prefix.cpp -- CPU GQA prefill regression for the
// prefix-reuse (q_len < kv_len) shape.
//
// Background: the CPU flash-attention prefill kernel (flash_attn_prefill_head)
// processes a block of query rows together over each KV tile. When a KV tile
// holds a MIX of fully-masked and valid query rows -- exactly the shape that
// arises when a multi-turn prompt reuses a cached prefix (q_len < kv_len, so
// the early query positions are fully masked in the final KV tile) -- the
// online-softmax path left the fully-masked row's scores at -1e30 and then let
// the P*V GEMM multiply those -1e30 entries by V and accumulate into that row's
// output, poisoning the correctly-accumulated state from earlier tiles with
// ~1e30-scale garbage. The fix zeroes the scores of a fully-masked row before
// the P*V GEMM so it contributes nothing.
//
// This test pins the kernel against a naive FP32 causal reference across the
// prefix-skip shape (q_len < kv_len, kv_len > BLOCK_KV) and several alignments.
// Host-only; builds and runs without a GPU.
// =========================================================================

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "forge/operator_attention.h"
#include "forge/tensor.h"

namespace {

using forge::DataType;
using forge::DeviceType;
using forge::Tensor;
using forge::TensorPtr;

// Naive FP32 causal GQA reference. Q layout [q_len, nh*hd] (head h at offset
// h*hd within a row); K/V layout [kv_len, nkv*hd] (kvh at offset kvh*hd).
void ref_gqa_prefill(const std::vector<float>& Q, const std::vector<float>& K,
                     const std::vector<float>& V, std::vector<float>& O, int q_len, int kv_len,
                     int nh, int nkv, int hd) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const int kg = nh / nkv;
    O.assign((size_t)q_len * nh * hd, 0.0f);
    for (int qi = 0; qi < q_len; ++qi) {
        const int q_pos = kv_len - q_len + qi;  // absolute key position
        for (int h = 0; h < nh; ++h) {
            const int kvh = h / kg;
            const float* qr = &Q[((size_t)qi * nh + h) * hd];
            std::vector<float> scores(kv_len, 0.0f);
            float mx = -1e30f;
            for (int j = 0; j < kv_len; ++j) {
                if (j > q_pos) {
                    scores[j] = -1e30f;
                    continue;
                }
                float dot = 0.0f;
                for (int d = 0; d < hd; ++d)
                    dot += qr[d] * K[((size_t)j * nkv + kvh) * hd + d];
                scores[j] = dot * scale;
                if (scores[j] > mx)
                    mx = scores[j];
            }
            float sum = 0.0f;
            for (int j = 0; j < kv_len; ++j) {
                scores[j] = std::exp(scores[j] - mx);
                sum += scores[j];
            }
            float* orow = &O[((size_t)qi * nh + h) * hd];
            for (int d = 0; d < hd; ++d) {
                float acc = 0.0f;
                for (int j = 0; j < kv_len; ++j)
                    acc += scores[j] * V[((size_t)j * nkv + kvh) * hd + d];
                orow[d] = sum > 0.0f ? acc / sum : 0.0f;
            }
        }
    }
}

float run_case(int q_len, int kv_len, int nh, int nkv, int hd, std::mt19937& g, int& fail) {
    const int q_dim = nh * hd;
    const int kv_dim = nkv * hd;
    std::vector<float> Q((size_t)q_len * q_dim), K((size_t)kv_len * kv_dim),
        V((size_t)kv_len * kv_dim);
    auto rnd = [&](float s) { return (g() % 1000) / 1000.0f * 2.0f * s - s; };
    for (auto& x : Q)
        x = rnd(1.0f);
    for (auto& x : K)
        x = rnd(1.0f);
    for (auto& x : V)
        x = rnd(1.0f);

    auto q = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{q_len, q_dim},
                                      DeviceType::CPU);
    auto k = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{kv_len, kv_dim},
                                      DeviceType::CPU);
    auto v = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{kv_len, kv_dim},
                                      DeviceType::CPU);
    std::memcpy(q->data(), Q.data(), Q.size() * sizeof(float));
    std::memcpy(k->data(), K.data(), K.size() * sizeof(float));
    std::memcpy(v->data(), V.data(), V.size() * sizeof(float));

    auto out = forge::ops::scaled_dot_product_attention_2d_gqa(q, k, v, q_len, kv_len, nh, nkv, hd,
                                                               nullptr, true, nullptr);

    std::vector<float> ref;
    ref_gqa_prefill(Q, K, V, ref, q_len, kv_len, nh, nkv, hd);

    const float* got = static_cast<const float*>(out->data());
    float max_abs = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i)
        max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
    const float tol = 1e-2f;
    if (max_abs >= tol) {
        ++fail;
        std::printf("  FAIL q=%d kv=%d nh=%d nkv=%d hd=%d : max_abs=%.3e\n", q_len, kv_len, nh, nkv,
                    hd, max_abs);
    }
    return max_abs;
}

}  // namespace

int main() {
    std::mt19937 g(0xC0FFEE);
    int fail = 0;

    // Targeted prefix-skip shapes: q_len < kv_len with kv_len > BLOCK_KV(64),
    // so the final KV tile mixes fully-masked and valid query rows.
    struct Case {
        int q, kv, nh, nkv, hd;
    };
    Case targeted[] = {
        {35, 67, 32, 8, 128},                        // exact production regression shape
        {35, 67, 8, 2, 64},    {33, 96, 32, 8, 64},  // q_len just over BLOCK_Q
        {3, 130, 16, 4, 64},    // tiny q, large kv -- early rows fully masked in last tile
        {40, 100, 32, 8, 128},  // non-multiple kv_len
        {20, 128, 16, 4, 128},  // kv_len multiple of 64
        {67, 67, 32, 8, 128},   // q_len == kv_len sanity
        {1, 70, 32, 8, 128},    // decode path sanity (q_len == 1)
    };
    for (const auto& c : targeted) {
        float m = run_case(c.q, c.kv, c.nh, c.nkv, c.hd, g, fail);
        std::printf("  q=%d kv=%d nh=%d nkv=%d hd=%d : max_abs=%.3e\n", c.q, c.kv, c.nh, c.nkv,
                    c.hd, m);
    }

    // Random sweep over prefix-skip shapes (q_len < kv_len, kv_len > 64).
    for (int t = 0; t < 40; ++t) {
        int kv_len = 65 + (g() % 70);  // 65..134
        int q_len = 2 + (g() % (kv_len - 2));
        int hd = (g() % 2 == 0) ? 64 : 128;
        int nh = (g() % 3 == 0) ? 8 : (g() % 3 == 1 ? 16 : 32);
        int nkv = nh / (1 << (g() % 3));
        if (nkv < 1)
            nkv = 1;
        int kg = nh / nkv;
        if (kg * nkv != nh)
            nkv = 1;  // keep GQA integral
        run_case(q_len, kv_len, nh, nkv, hd, g, fail);
    }

    if (fail == 0) {
        std::printf("gqa-prefill-prefix: ALL PASSED\n");
        return 0;
    }
    std::printf("gqa-prefill-prefix: %d FAILED\n", fail);
    return 1;
}
