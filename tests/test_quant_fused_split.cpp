// Verify quantized fused-weight row splitting is byte-exact: slicing rows
// [0,split) and [split,N) of a K-quant tensor must yield tensors whose
// dequantized values match the corresponding rows of the original tensor.
// This is the invariant relied on by split_fused_cols for SenseNova GDN
// weights (qkv_gate / beta_alpha) to avoid expanding them to FP32.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "forge/quant_traits.h"
#include "forge/tensor.h"
#include "forge/types.h"
using namespace forge;

static int g_fail = 0;
static void check(bool ok, const char* what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok)
        ++g_fail;
}

static void test_dtype(DataType dt, int N, int K, int split) {
    const int64_t bel = dtype_block_elements(dt);
    if (bel <= 0 || K % bel != 0) {
        std::printf("skip dtype %u\n", (unsigned)dt);
        return;
    }
    const size_t row_bytes = compute_quantized_bytes(K, dt);

    // Build a tensor whose per-row bytes are valid quant blocks. Initialize
    // scales to sane fp16 values so dequant produces finite floats.
    std::vector<uint8_t> raw((size_t)N * row_bytes, 0);
    for (size_t i = 0; i < raw.size(); ++i)
        raw[i] = (uint8_t)((i * 37 + 11) & 0xFF);
    // For all K-quants the first 2 bytes of each block are an fp16 scale.
    // 0x3800 = 1.0 in fp16.
    for (int r = 0; r < N; ++r) {
        for (int b = 0; b < K / bel; ++b) {
            uint16_t one = 0x3800;
            std::memcpy(&raw[(size_t)r * row_bytes + (size_t)b * dtype_block_size(dt)], &one, 2);
        }
    }
    auto full =
        std::make_shared<Tensor>(Tensor::from_buffer(raw.data(), dt, std::vector<int64_t>{N, K}));
    check(full->nbytes() == (size_t)N * row_bytes, "full tensor byte size matches slice math");

    auto da = std::make_shared<Tensor>(dt, std::vector<int64_t>{split, K}, DeviceType::CPU);
    auto db = std::make_shared<Tensor>(dt, std::vector<int64_t>{N - split, K}, DeviceType::CPU);
    const uint8_t* s = static_cast<const uint8_t*>(full->data());
    std::memcpy(da->data(), s, (size_t)split * row_bytes);
    std::memcpy(db->data(), s + (size_t)split * row_bytes, (size_t)(N - split) * row_bytes);

    auto deq = get_dequant_row_fn(dt);
    check(deq != nullptr, "dequant row fn available");
    if (!deq)
        return;

    std::vector<float> f0(K), f1(K), s0(K), s1(K);
    bool ok_a = true, ok_b = true;
    for (int r = 0; r < split; ++r) {
        deq(s, f0.data(), K, 0);
        deq(static_cast<const uint8_t*>(da->data()) + (size_t)r * row_bytes, s0.data(), K, 0);
        for (int i = 0; i < K; ++i)
            if (f0[i] != s0[i])
                ok_a = false;
        s += row_bytes;
    }
    for (int r = 0; r < N - split; ++r) {
        deq(s, f1.data(), K, 0);
        deq(static_cast<const uint8_t*>(db->data()) + (size_t)r * row_bytes, s1.data(), K, 0);
        for (int i = 0; i < K; ++i)
            if (f1[i] != s1[i])
                ok_b = false;
        s += row_bytes;
    }
    char msg[128];
    std::snprintf(msg, sizeof(msg), "dtype %u: first-part rows dequant bit-exact", (unsigned)dt);
    check(ok_a, msg);
    std::snprintf(msg, sizeof(msg), "dtype %u: second-part rows dequant bit-exact", (unsigned)dt);
    check(ok_b, msg);
}

int main() {
    // SenseNova GDN shapes: qkv_gate [12288,4096] split at 8192 (Q4_K/Q6_K),
    // beta_alpha [64,4096] split at 32. Use smaller N for a fast test but
    // the same K=4096 (16 K-quant blocks per row).
    test_dtype(DataType::Q4_K, 64, 4096, 32);
    test_dtype(DataType::Q6_K, 128, 4096, 64);
    std::printf("%s\n", g_fail ? "FAILED" : "ALL PASSED");
    return g_fail ? 1 : 0;
}
