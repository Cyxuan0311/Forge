// M5 (WP3) Attention backend selector — capability-table regression net.
//
// Host-only, model-free: it exercises the pure selection/capability logic in
// src/inference/layers/attention_backend.cpp (roadmap §9.2 用例 6). It does NOT
// launch any kernel, so it is safe on every PR runner. When M5 is wired into
// choose_attention_path(), this test becomes the parity baseline that proves the
// table and the legacy switch agree.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "forge/attention_backend.h"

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

// Build a contiguous (non-paged) decode problem.
static AttnProblem mk_contig(KVCacheDType k, KVCacheDType v, int hd, bool prefill = false) {
    AttnProblem p;
    p.device = DeviceType::CUDA;
    p.kv_type_k = k;
    p.kv_type_v = v;
    p.head_dim = hd;
    p.is_prefill = prefill;
    p.paged = false;
    return p;
}

static AttnProblem mk_paged(KVCacheDType k, KVCacheDType v, int hd, bool prefill = false) {
    AttnProblem p = mk_contig(k, v, hd, prefill);
    p.paged = true;
    return p;
}

static void test_capability_table() {
    std::printf("\n--- capability table ---\n");

    // Symmetric fused: capable only for the matching symmetric type, contiguous.
    CHECK(backend_capable(CudaAttnBackend::FusedQ8_0,
                          mk_contig(KVCacheDType::Q8_0, KVCacheDType::Q8_0, 128)),
          "FusedQ8_0 capable: q8_0/q8_0 hd128 contig");
    CHECK(!backend_capable(CudaAttnBackend::FusedQ8_0,
                           mk_contig(KVCacheDType::Q8_0, KVCacheDType::F16, 128)),
          "FusedQ8_0 not capable: mixed q8_0/f16");
    CHECK(!backend_capable(CudaAttnBackend::FusedQ8_0,
                           mk_paged(KVCacheDType::Q8_0, KVCacheDType::Q8_0, 128)),
          "FusedQ8_0 not capable: paged (needs PagedQ8_0)");
    CHECK(!backend_capable(CudaAttnBackend::FusedQ8_0,
                           mk_contig(KVCacheDType::Q8_0, KVCacheDType::Q8_0, 8)),
          "FusedQ8_0 not capable: head_dim 8 off the decode set");

    // FP32 materialize is the contiguous catch-all.
    CHECK(backend_capable(CudaAttnBackend::Fp32Materialize,
                          mk_contig(KVCacheDType::FP32, KVCacheDType::FP32, 128)),
          "Fp32Materialize capable: fp32/fp32 hd128 contig");
    CHECK(backend_capable(CudaAttnBackend::Fp32Materialize,
                          mk_contig(KVCacheDType::Q4_K, KVCacheDType::Q4_K, 128)),
          "Fp32Materialize capable: q4_k/q4_k hd128 contig (fused misaligned -> materialize)");
    CHECK(backend_capable(CudaAttnBackend::FusedQ4_K,
                          mk_contig(KVCacheDType::Q4_K, KVCacheDType::Q4_K, 256)),
          "FusedQ4_K capable: q4_k/q4_k hd256 contig (aligned super-block)");
    CHECK(!backend_capable(CudaAttnBackend::FusedQ4_K,
                           mk_contig(KVCacheDType::Q4_K, KVCacheDType::Q4_K, 128)),
          "FusedQ4_K not capable: hd128 misaligned (falls to materialize)");
    CHECK(!backend_capable(CudaAttnBackend::FusedQ4_K,
                           mk_paged(KVCacheDType::Q4_K, KVCacheDType::Q4_K, 256)),
          "FusedQ4_K not capable: paged (no paged q4_k policy)");
    CHECK(!backend_capable(CudaAttnBackend::Fp32Materialize,
                           mk_paged(KVCacheDType::FP32, KVCacheDType::FP32, 128)),
          "Fp32Materialize not capable: paged (needs PagedFp32)");

    // Paged FP32 materialize.
    CHECK(backend_capable(CudaAttnBackend::PagedFp32,
                          mk_paged(KVCacheDType::FP32, KVCacheDType::FP32, 128)),
          "PagedFp32 capable: paged fp32/fp32 hd128");
    CHECK(!backend_capable(CudaAttnBackend::PagedFp32,
                           mk_contig(KVCacheDType::FP32, KVCacheDType::FP32, 128)),
          "PagedFp32 not capable: contiguous");
    CHECK(!backend_capable(CudaAttnBackend::PagedFp32,
                           mk_paged(KVCacheDType::Q4_K, KVCacheDType::Q4_K, 128)),
          "PagedFp32 not capable: paged q4_k (only paged fp32)");

    // Paged Q4_K decode: head_dim==256 only (aligned super-block), paged storage.
    CHECK(backend_capable(CudaAttnBackend::PagedQ4_K,
                          mk_paged(KVCacheDType::Q4_K, KVCacheDType::Q4_K, 256)),
          "PagedQ4_K capable: paged q4_k/q4_k hd256 (aligned super-block)");
    CHECK(!backend_capable(CudaAttnBackend::PagedQ4_K,
                           mk_paged(KVCacheDType::Q4_K, KVCacheDType::Q4_K, 128)),
          "PagedQ4_K not capable: hd128 misaligned (falls to materialize)");
    CHECK(!backend_capable(CudaAttnBackend::PagedQ4_K,
                           mk_contig(KVCacheDType::Q4_K, KVCacheDType::Q4_K, 256)),
          "PagedQ4_K not capable: contiguous (use FusedQ4_K)");

    // Mixed (asymmetric K/V): only hd 64/96/128 over {q8_0,q4_0,f16}, contiguous.
    CHECK(backend_capable(CudaAttnBackend::FusedMixed,
                          mk_contig(KVCacheDType::Q8_0, KVCacheDType::F16, 128)),
          "FusedMixed capable: q8_0/f16 hd128 contig");
    CHECK(!backend_capable(CudaAttnBackend::FusedMixed,
                           mk_contig(KVCacheDType::Q8_0, KVCacheDType::F16, 256)),
          "FusedMixed not capable: hd256 outside {64,96,128}");
    CHECK(!backend_capable(CudaAttnBackend::FusedMixed,
                           mk_contig(KVCacheDType::Q8_0, KVCacheDType::FP32, 128)),
          "FusedMixed not capable: fp32 not a mixed-format");
    CHECK(!backend_capable(CudaAttnBackend::FusedMixed,
                           mk_paged(KVCacheDType::Q8_0, KVCacheDType::F16, 128)),
          "FusedMixed not capable: paged (needs PagedMixed)");

    // PagedMixed.
    CHECK(backend_capable(CudaAttnBackend::PagedMixed,
                          mk_paged(KVCacheDType::Q8_0, KVCacheDType::F16, 128)),
          "PagedMixed capable: paged q8_0/f16 hd128");
    CHECK(!backend_capable(CudaAttnBackend::PagedMixed,
                           mk_contig(KVCacheDType::Q8_0, KVCacheDType::F16, 128)),
          "PagedMixed not capable: contiguous");
}

static void test_selection() {
    std::printf("\n--- selection priority ---\n");

    CHECK(choose_attention_backend(mk_contig(KVCacheDType::Q8_0, KVCacheDType::Q8_0, 128)) ==
              CudaAttnBackend::FusedQ8_0,
          "select q8_0/q8_0 -> FusedQ8_0");
    CHECK(choose_attention_backend(mk_contig(KVCacheDType::F16, KVCacheDType::F16, 128)) ==
              CudaAttnBackend::FusedFp16,
          "select f16/f16 -> FusedFp16");
    CHECK(choose_attention_backend(mk_contig(KVCacheDType::FP32, KVCacheDType::FP32, 128)) ==
              CudaAttnBackend::Fp32Materialize,
          "select fp32/fp32 -> Fp32Materialize");
    CHECK(choose_attention_backend(mk_contig(KVCacheDType::Q4_K, KVCacheDType::Q4_K, 128)) ==
              CudaAttnBackend::Fp32Materialize,
          "select q4_k/q4_k hd128 -> Fp32Materialize (fused misaligned)");
    CHECK(choose_attention_backend(mk_contig(KVCacheDType::Q4_K, KVCacheDType::Q4_K, 256)) ==
              CudaAttnBackend::FusedQ4_K,
          "select q4_k/q4_k hd256 -> FusedQ4_K (fused decode)");
    CHECK(choose_attention_backend(mk_contig(KVCacheDType::Q8_0, KVCacheDType::F16, 128)) ==
              CudaAttnBackend::FusedMixed,
          "select mixed q8_0/f16 hd128 -> FusedMixed");
    CHECK(choose_attention_backend(mk_contig(KVCacheDType::Q8_0, KVCacheDType::F16, 256)) ==
              CudaAttnBackend::Fp32Materialize,
          "select mixed q8_0/f16 hd256 -> Fp32Materialize (mixed unsupported at 256)");

    CHECK(choose_attention_backend(mk_paged(KVCacheDType::Q8_0, KVCacheDType::Q8_0, 128)) ==
              CudaAttnBackend::PagedQ8_0,
          "select paged q8_0/q8_0 -> PagedQ8_0");
    CHECK(choose_attention_backend(mk_paged(KVCacheDType::FP32, KVCacheDType::FP32, 128)) ==
              CudaAttnBackend::PagedFp32,
          "select paged fp32/fp32 -> PagedFp32");
    CHECK(choose_attention_backend(mk_paged(KVCacheDType::Q4_K, KVCacheDType::Q4_K, 128)) ==
              CudaAttnBackend::Fp32Materialize,
          "select paged q4_k -> Fp32Materialize (legacy CUDA_FP32_* fall-through)");
    CHECK(choose_attention_backend(mk_paged(KVCacheDType::Q8_0, KVCacheDType::F16, 128)) ==
              CudaAttnBackend::PagedMixed,
          "select paged mixed q8_0/f16 -> PagedMixed");
}

static void test_override() {
    std::printf("\n--- FORGE_ATTN_BACKEND override ---\n");

    AttnProblem q8 = mk_contig(KVCacheDType::Q8_0, KVCacheDType::Q8_0, 128);

    // Capable override is honored.
    setenv("FORGE_ATTN_BACKEND", "fused_q8_0", 1);
    CHECK(choose_attention_backend(q8) == CudaAttnBackend::FusedQ8_0,
          "override fused_q8_0 honored (capable)");
    unsetenv("FORGE_ATTN_BACKEND");

    // Incapable override is ignored, default selection wins.
    setenv("FORGE_ATTN_BACKEND", "fused_fp16", 1);  // q8_0 problem: fp16 not capable
    CHECK(choose_attention_backend(q8) == CudaAttnBackend::FusedQ8_0,
          "override fused_fp16 ignored (incapable) -> default FusedQ8_0");
    unsetenv("FORGE_ATTN_BACKEND");

    // Unknown override token is ignored.
    setenv("FORGE_ATTN_BACKEND", "bogus", 1);
    CHECK(choose_attention_backend(q8) == CudaAttnBackend::FusedQ8_0,
          "override bogus ignored -> default FusedQ8_0");
    unsetenv("FORGE_ATTN_BACKEND");
}

static void test_backend_to_path() {
    std::printf("\n--- backend_to_path (migration mapping) ---\n");

    // Decode mappings must be the legacy paths the selector would have picked.
    CHECK(backend_to_path(CudaAttnBackend::FusedQ8_0, false, false) ==
              AttentionPath::CUDA_FUSED_Q8_0_DECODE,
          "FusedQ8_0 -> CUDA_FUSED_Q8_0_DECODE");
    CHECK(backend_to_path(CudaAttnBackend::FusedFp16, false, false) ==
              AttentionPath::CUDA_FUSED_F16_DECODE,
          "FusedFp16 -> CUDA_FUSED_F16_DECODE");
    CHECK(backend_to_path(CudaAttnBackend::Fp32Materialize, false, false) ==
              AttentionPath::CUDA_FP32_DECODE,
          "Fp32Materialize -> CUDA_FP32_DECODE");
    CHECK(backend_to_path(CudaAttnBackend::PagedQ8_0, false, true) ==
              AttentionPath::CUDA_PAGED_Q8_0_DECODE,
          "PagedQ8_0 -> CUDA_PAGED_Q8_0_DECODE");
    CHECK(backend_to_path(CudaAttnBackend::PagedFp32, false, true) ==
              AttentionPath::CUDA_PAGED_FP32_DECODE,
          "PagedFp32 -> CUDA_PAGED_FP32_DECODE");
    CHECK(backend_to_path(CudaAttnBackend::Fp32Materialize, false, true) ==
              AttentionPath::CUDA_FP32_DECODE,
          "Fp32Materialize paged -> CUDA_FP32_DECODE (unrecognized paged type quirk)");
}

static void test_names() {
    std::printf("\n--- names ---\n");
    const CudaAttnBackend all[] = {CudaAttnBackend::Fp32Materialize, CudaAttnBackend::FusedFp16,
                                   CudaAttnBackend::FusedQ4_0,       CudaAttnBackend::FusedQ8_0,
                                   CudaAttnBackend::FusedFp8E4M3,    CudaAttnBackend::FusedFp8E5M2,
                                   CudaAttnBackend::FusedMixed,      CudaAttnBackend::PagedFp32,
                                   CudaAttnBackend::PagedFp16,       CudaAttnBackend::PagedQ4_0,
                                   CudaAttnBackend::PagedQ8_0,       CudaAttnBackend::PagedFp8E4M3,
                                   CudaAttnBackend::PagedFp8E5M2,    CudaAttnBackend::PagedQ4_K,
                                   CudaAttnBackend::PagedMixed,      CudaAttnBackend::Unsupported};
    for (auto b : all)
        CHECK(attn_backend_name(b) != nullptr && std::strlen(attn_backend_name(b)) > 0,
              "name non-empty for every backend");
}

// Guard the M5 wiring: drive the REAL choose_attention_path() (the production
// entry point) through the legacy KV-type / paged / head_dim matrix and assert
// it returns the exact AttentionPath the hand-written switch used to return.
// This is the automated A/B that proves the single capability table reproduces
// every legacy branch, including the paged-asymmetric hard-error and the
// asymmetric-materialize warning.
static void test_selector_parity() {
    std::printf("\n--- choose_attention_path parity (wiring guard) ---\n");
    auto mk = [](int seq_len, KVCacheDType k, KVCacheDType v, bool paged, bool has_quant,
                 int hd = 128) {
        AttentionProblem p;
        p.device = DeviceType::CUDA;
        p.seq_len = seq_len;
        p.num_heads = 16;
        p.num_kv_heads = 4;  // GQA so we reach the KV-selection block
        p.head_dim = hd;
        p.has_quantized_kv = has_quant;
        p.kv_type_k = k;
        p.kv_type_v = v;
        p.paged = paged;
        p.q_dtype = DataType::FP32;
        return p;
    };
    auto expect = [&](const char* label, AttentionPath got, AttentionPath want) {
        ++g_checks;
        if (got != want) {
            std::printf("FAIL %s:%d  %s  (got %d want %d)\n", __FILE__, __LINE__, label,
                        static_cast<int>(got), static_cast<int>(want));
            ++g_fail;
        } else {
            std::printf("ok   %s\n", label);
        }
    };
    auto expect_throw = [&](const char* label, const AttentionProblem& p) {
        ++g_checks;
        bool threw = false;
        try {
            choose_attention_path(p);
        } catch (...) {
            threw = true;
        }
        if (!threw) {
            std::printf("FAIL %s:%d  %s  (expected throw, returned)\n", __FILE__, __LINE__, label);
            ++g_fail;
        } else {
            std::printf("ok   %s\n", label);
        }
    };

    // Decode (seq_len == 1): GQA, q FP32.
    expect("sel contig f16/f16 decode",
           choose_attention_path(mk(1, KVCacheDType::F16, KVCacheDType::F16, false, true)),
           AttentionPath::CUDA_FUSED_F16_DECODE);
    expect("sel contig q8_0/q8_0 decode",
           choose_attention_path(mk(1, KVCacheDType::Q8_0, KVCacheDType::Q8_0, false, true)),
           AttentionPath::CUDA_FUSED_Q8_0_DECODE);
    expect("sel contig fp32/fp32 decode",
           choose_attention_path(mk(1, KVCacheDType::FP32, KVCacheDType::FP32, false, false)),
           AttentionPath::CUDA_FP32_DECODE);
    expect("sel contig q4_k/q4_k decode",
           choose_attention_path(mk(1, KVCacheDType::Q4_K, KVCacheDType::Q4_K, false, true)),
           AttentionPath::CUDA_FP32_DECODE);
    expect("sel contig mixed q8_0/f16 hd128 decode",
           choose_attention_path(mk(1, KVCacheDType::Q8_0, KVCacheDType::F16, false, true)),
           AttentionPath::CUDA_FUSED_MIXED_DECODE);
    expect("sel contig mixed q8_0/f16 hd256 decode",
           choose_attention_path(mk(1, KVCacheDType::Q8_0, KVCacheDType::F16, false, true, 256)),
           AttentionPath::CUDA_FP32_DECODE);
    expect("sel contig mixed q8_0/fp32 hd128 decode",
           choose_attention_path(mk(1, KVCacheDType::Q8_0, KVCacheDType::FP32, false, true)),
           AttentionPath::CUDA_FP32_DECODE);
    expect("sel paged fp32/fp32 decode",
           choose_attention_path(mk(1, KVCacheDType::FP32, KVCacheDType::FP32, true, true)),
           AttentionPath::CUDA_PAGED_FP32_DECODE);
    expect("sel paged q8_0/q8_0 decode",
           choose_attention_path(mk(1, KVCacheDType::Q8_0, KVCacheDType::Q8_0, true, true)),
           AttentionPath::CUDA_PAGED_Q8_0_DECODE);
    expect("sel paged q4_k/q4_k decode",
           choose_attention_path(mk(1, KVCacheDType::Q4_K, KVCacheDType::Q4_K, true, true)),
           AttentionPath::CUDA_FP32_DECODE);
    expect("sel paged mixed q8_0/f16 hd128 decode",
           choose_attention_path(mk(1, KVCacheDType::Q8_0, KVCacheDType::F16, true, true)),
           AttentionPath::CUDA_PAGED_MIXED_DECODE);
    expect_throw("sel paged mixed q8_0/f16 hd256 decode throws",
                 mk(1, KVCacheDType::Q8_0, KVCacheDType::F16, true, true, 256));
    expect_throw("sel paged mixed q8_0/fp32 hd128 decode throws",
                 mk(1, KVCacheDType::Q8_0, KVCacheDType::FP32, true, true));

    // Prefill (seq_len > 1).
    expect("sel contig f16/f16 prefill",
           choose_attention_path(mk(2, KVCacheDType::F16, KVCacheDType::F16, false, true)),
           AttentionPath::CUDA_FUSED_F16_PREFILL);
    expect("sel contig fp32/fp32 prefill",
           choose_attention_path(mk(2, KVCacheDType::FP32, KVCacheDType::FP32, false, false)),
           AttentionPath::CUDA_FP32_PREFILL);
    expect("sel paged fp32/fp32 prefill",
           choose_attention_path(mk(2, KVCacheDType::FP32, KVCacheDType::FP32, true, true)),
           AttentionPath::CUDA_PAGED_FP32_PREFILL);
    expect("sel paged q4_k/q4_k prefill",
           choose_attention_path(mk(2, KVCacheDType::Q4_K, KVCacheDType::Q4_K, true, true)),
           AttentionPath::CUDA_FP32_PREFILL);
    expect("sel paged mixed q8_0/f16 hd128 prefill",
           choose_attention_path(mk(2, KVCacheDType::Q8_0, KVCacheDType::F16, true, true)),
           AttentionPath::CUDA_PAGED_MIXED_PREFILL);

    // Structural decisions preserved by the wiring (not part of the KV table).
    AttentionProblem cpu;
    cpu.device = DeviceType::CPU;
    cpu.num_heads = 16;
    cpu.num_kv_heads = 4;
    cpu.seq_len = 1;
    expect("sel cpu gqa", choose_attention_path(cpu), AttentionPath::CPU_GQA);
    AttentionProblem fp16q;
    fp16q.device = DeviceType::CUDA;
    fp16q.num_heads = 16;
    fp16q.num_kv_heads = 4;
    fp16q.seq_len = 1;
    fp16q.q_dtype = DataType::FP16;
    expect("sel fp16 q decode", choose_attention_path(fp16q), AttentionPath::CUDA_F16_DECODE);
    AttentionProblem bf16q;
    bf16q.device = DeviceType::CUDA;
    bf16q.num_heads = 16;
    bf16q.num_kv_heads = 4;
    bf16q.seq_len = 1;
    bf16q.q_dtype = DataType::BF16;
    expect("sel bf16 q decode", choose_attention_path(bf16q), AttentionPath::CUDA_BF16_DECODE);
}

// The graph-side capture gate (query_layer_capture_capability) now delegates to
// graph_attention_capture_capable — the single source of truth shared with the
// command-side choose_attention_backend(). Lock its contract.
static void test_graph_capture_capable() {
    std::printf("\n--- graph_attention_capture_capable (graph gate source of truth) ---\n");
    auto mk = [](DeviceType dev, KVCacheDType k, KVCacheDType v, bool prefill) {
        AttnProblem p;
        p.device = dev;
        p.kv_type_k = k;
        p.kv_type_v = v;
        p.head_dim = 128;  // not part of today's gate; keep non-zero & valid
        p.is_prefill = prefill;
        p.paged = false;
        return p;
    };
    auto expect_bool = [&](const char* label, bool got, bool want) {
        ++g_checks;
        if (got != want) {
            std::printf("FAIL %s:%d  %s  (got %d want %d)\n", __FILE__, __LINE__, label,
                        static_cast<int>(got), static_cast<int>(want));
            ++g_fail;
        } else {
            std::printf("ok   %s\n", label);
        }
    };
    expect_bool("graph capture: cuda fp32/fp32 decode",
                graph_attention_capture_capable(
                    mk(DeviceType::CUDA, KVCacheDType::FP32, KVCacheDType::FP32, false)),
                true);
    expect_bool("graph capture: cuda f16/f16 decode",
                graph_attention_capture_capable(
                    mk(DeviceType::CUDA, KVCacheDType::F16, KVCacheDType::F16, false)),
                true);
    expect_bool("graph capture: cuda q8_0/q8_0 decode (quantized, no dst injection)",
                graph_attention_capture_capable(
                    mk(DeviceType::CUDA, KVCacheDType::Q8_0, KVCacheDType::Q8_0, false)),
                false);
    expect_bool("graph capture: cuda q4_k/q4_k decode",
                graph_attention_capture_capable(
                    mk(DeviceType::CUDA, KVCacheDType::Q4_K, KVCacheDType::Q4_K, false)),
                false);
    expect_bool("graph capture: cuda fp8_e4m3/fp8_e4m3 decode",
                graph_attention_capture_capable(
                    mk(DeviceType::CUDA, KVCacheDType::FP8_E4M3, KVCacheDType::FP8_E4M3, false)),
                false);
    expect_bool("graph capture: cpu fp32 (no cuda graph)",
                graph_attention_capture_capable(
                    mk(DeviceType::CPU, KVCacheDType::FP32, KVCacheDType::FP32, false)),
                false);
    expect_bool("graph capture: cuda fp32 prefill (capture is decode-only)",
                graph_attention_capture_capable(
                    mk(DeviceType::CUDA, KVCacheDType::FP32, KVCacheDType::FP32, true)),
                false);
    expect_bool("graph capture: cuda asymmetric fp32/q8_0 (not capture-safe)",
                graph_attention_capture_capable(
                    mk(DeviceType::CUDA, KVCacheDType::FP32, KVCacheDType::Q8_0, false)),
                false);
}

int main() {
    std::printf("=== test_attention_backend_selector ===\n");
    test_capability_table();
    test_selection();
    test_graph_capture_capable();
    test_override();
    test_backend_to_path();
    test_selector_parity();
    test_names();

    std::printf("\n%d checks, %d failures\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
