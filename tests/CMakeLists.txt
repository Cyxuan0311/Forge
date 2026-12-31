# Forge test suite.
#
# Responsibilities of THIS file:
#   * Compile the C++ test/bench sources under tests/ and register them with
#     CTest.
#   * Cross-compile architecture-specific kernel tests (ARM64 NEON, PPC64 VSX)
#     and run them under QEMU so they verify on x86 CI hosts.
#
# Responsibilities of the PARENT (top-level) CMakeLists.txt:
#   * Own the master on/off switch: option(FORGE_BUILD_TESTS ...) -- default OFF.
#   * Call enable_testing() and add_subdirectory(tests) only when enabled.
# This file assumes it is only ever included when FORGE_BUILD_TESTS is ON.
#
# Run everything with CTest:
#   cmake -B build -DFORGE_BUILD_TESTS=ON && cmake --build build -j
#   ctest --test-dir build --output-on-failure
#
# Benchmarks are long-running and gated by a separate switch
# (FORGE_BUILD_BENCHMARKS, default OFF) so they stay out of the default run.

option(FORGE_BUILD_BENCHMARKS "Build the micro-benchmark executables" OFF)

# Tests include src/operators headers through repo-relative paths such as
# "cpu/common/thread_pool.h"; make sure that base directory is on the include
# search path for every test target defined in this directory.
include_directories(${PROJECT_SOURCE_DIR}/src/operators)

# Libraries shared by the native (host-compiled) test executables.
set(FORGE_TEST_LIBS forge_infer forge_model forge_ops forge_core
                    forge_tokenizer forge_agent)

# -----------------------------------------------------------------------------
# Helper: link a native test like a regular executable (libs + optional
# CUDA/OpenMP). Libraries are wrapped in --start-group/--no-whole-group (GNU ld)
# because the arch-registration objects inside forge_model reference engine
# classes defined in forge_infer and vice versa, so plain left-to-right
# scanning can fail to resolve symbols.
# -----------------------------------------------------------------------------
function(forge_link_native target)
  target_include_directories(
    ${target}
    PRIVATE ${PROJECT_SOURCE_DIR}/include
            ${PROJECT_SOURCE_DIR}/src
            ${PROJECT_SOURCE_DIR}/src/operators/cpu
            ${PROJECT_SOURCE_DIR}/src/operators/cpu/common
            ${CUDAToolkit_INCLUDE_DIRS})
  if(APPLE)
    set(group_open "")
    set(group_close "")
  else()
    set(group_open "-Wl,--start-group")
    set(group_close "-Wl,--end-group")
  endif()
  target_link_libraries(
    ${target} PRIVATE ${group_open} ${ARGN} ${FORGE_TEST_LIBS} ${group_close}
                      $<$<BOOL:${USE_OPENBLAS}>:${OPENBLAS_LIBRARIES}>)
  if(CUDAToolkit_FOUND)
    target_compile_definitions(${target} PRIVATE USE_CUDA)
    target_link_libraries(
      ${target} PRIVATE CUDA::cudart $<$<BOOL:${USE_CUBLAS}>:CUDA::cublas>)
  endif()
endfunction()

# -----------------------------------------------------------------------------
# Native unit tests (compiled on the host).
#
# New host tests are added by listing their .cpp here. Cross-architecture
# sources (test_arm64_*, test_ppc64_*, tests/arch/**) MUST NOT be listed here
# -- they are handled by the QEMU cross section below.
# -----------------------------------------------------------------------------

# Shared argument layer (forge-cli / forge-server): KV dtype parsing and
# validation, the common flag parser, and the speculative flag parser. Host-only
# and model-free -- it is the regression net that keeps the two binaries from
# drifting apart again.
add_executable(forge-args-test test_args.cpp)
forge_link_native(forge-args-test)
add_test(NAME args COMMAND forge-args-test)

# SenseNova-Loop mHC router: bit-exact CPU parity vs the llama.cpp reference
# math. Host-only (no model / no GPU required).
add_executable(forge-mhc-test test_mhc.cpp)
forge_link_native(forge-mhc-test)
add_test(NAME mhc COMMAND forge-mhc-test)

# WP1 phase 0: an injected InferenceContext must be reused verbatim (no second
# engine / KV pool). Host-only and model-free.
add_executable(forge-scheduler-context-test test_scheduler_context.cpp)
forge_link_native(forge-scheduler-context-test)
add_test(NAME scheduler-context COMMAND forge-scheduler-context-test)

# M3: pure tier/env/reserve helpers of the batch-decode CUDA Graph runner.
# Host-only (no CUDA kernels, no model), safe on every PR runner.
add_executable(forge-batch-graph-tiers-test test_batch_graph_tiers.cpp)
forge_link_native(forge-batch-graph-tiers-test)
add_test(NAME batch-graph-tiers COMMAND forge-batch-graph-tiers-test)

# GraphReuse: llama.cpp-style layered compute-graph reuse decision (host-only).
add_executable(forge-graph-reuse-test test_graph_reuse.cpp)
forge_link_native(forge-graph-reuse-test)
add_test(NAME graph-reuse COMMAND forge-graph-reuse-test)

# Server-side per-session state: seq allocation, per-session token mirrors and
# LRU eviction, so two conversations cannot clobber each other's KV prefix.
# Host-only.
add_executable(forge-server-session-test test_server_session_state.cpp)
forge_link_native(forge-server-session-test)
add_test(NAME server-session COMMAND forge-server-session-test)

# WP1 continuous-batching hang regression: request_id is recyclable and was
# reclaimed inside RequestScheduler::step(), so a late HTTP-worker cleanup could
# erase a NEW request's BatchRequest entry and its completion notification was
# silently dropped (worker stuck in cv.wait forever). Host-only, model-free.
add_executable(forge-batch-request-lifecycle-test
               test_batch_request_lifecycle.cpp)
forge_link_native(forge-batch-request-lifecycle-test)
add_test(NAME batch-request-lifecycle
         COMMAND forge-batch-request-lifecycle-test)

# Dashboard metrics registry: percentile math, ring bounds, TTFT/queue semantics
# (including the backdated-arrival path the HTTP handlers use), the RAII
# destructor that records requests which never reached finish(), and a
# publisher/poller race. Model-free and host-only -- these are the checks that
# catch a dashboard rendering plausible-but-wrong numbers.
add_executable(forge-metrics-test test_metrics.cpp)
forge_link_native(forge-metrics-test)
add_test(NAME metrics COMMAND forge-metrics-test)

# WP1 phase 2b-1: continuous-batching fallback observability. The seven gates
# are classified by a pure function, so all reasons, their gate order, the
# routing truth table, per-reason metrics, /api/metrics JSON keys and the
# opt-in INFO log are pinned here WITHOUT a model or a running server.
add_executable(forge-batch-fallback-test test_batch_fallback.cpp)
forge_link_native(forge-batch-fallback-test)
target_link_libraries(forge-batch-fallback-test PRIVATE forge_dashboard)
add_test(NAME batch-fallback COMMAND forge-batch-fallback-test)

# WP1 2b-2: shared finish_reason semantics for tool-call tails (pure header,
# no model / no link deps). Exhaustive truth table + detector-power check.
add_executable(forge-chat-tools-tail-test test_chat_tools_tail.cpp)
target_include_directories(forge-chat-tools-tail-test
                           PRIVATE ${PROJECT_SOURCE_DIR}/include)
add_test(NAME chat-tools-tail COMMAND forge-chat-tools-tail-test)

# Mixed-dtype fused attention (-ctk/-ctv): every (K,V) format pair the selector
# can route to the mixed kernel, checked against a CPU FP32 reference computed
# from the dequantized rows. Guards the per-head byte offsets (the two sides
# have different block geometries) and the q4_0 nibble convention. Needs CUDA.
add_executable(forge-mixed-attn-test test_mixed_attn.cpp)
forge_link_native(forge-mixed-attn-test)
add_test(NAME mixed-attn COMMAND forge-mixed-attn-test)

# Paged KV device write/read agreement. Splits the paged q4_0 wrong-answer bug
# between the writer and the reader by driving the real device code.
add_executable(forge-paged-kv-numerics-test test_paged_kv_numerics.cpp)
forge_link_native(forge-paged-kv-numerics-test)
add_test(NAME paged-kv-numerics COMMAND forge-paged-kv-numerics-test)

# q4_0 encoding agreement between the CPU and CUDA KV paths. These were two
# different encodings differing by 8 per element, and the bad commit that
# "unified" them the wrong way passed a CPU-only test.
add_executable(forge-q4-0-encoding-test test_q4_0_encoding.cpp)
forge_link_native(forge-q4-0-encoding-test)
add_test(NAME q4-0-encoding COMMAND forge-q4-0-encoding-test)

# CPU/GPU parity gates for TTS-specific kernels before any further move.
add_executable(forge-tts-kernel-parity-test test_tts_kernel_parity.cpp)
forge_link_native(forge-tts-kernel-parity-test forge_tts)
add_test(NAME tts-kernel-parity COMMAND forge-tts-kernel-parity-test)

# Shared TTS weight_norm folding helper.
add_executable(forge-tts-weight-norm-test test_tts_weight_norm.cpp)
forge_link_native(forge-tts-weight-norm-test forge_tts)
add_test(NAME tts-weight-norm COMMAND forge-tts-weight-norm-test)

# Opt-in fused IQ2_S FFN gate+up correctness.
add_executable(forge-fused-iq2s-ffn-test test_fused_ffn_up_iq2_s.cpp)
forge_link_native(forge-fused-iq2s-ffn-test)
add_test(NAME fused-iq2s-ffn COMMAND forge-fused-iq2s-ffn-test)

# IQ3_XXS fused FFN down + residual, including sandwich-norm ordering.
add_executable(forge-fused-iq3xxs-ffn-test test_fused_ffn_down_iq3_xxs.cpp)
forge_link_native(forge-fused-iq3xxs-ffn-test)
add_test(NAME fused-iq3xxs-ffn COMMAND forge-fused-iq3xxs-ffn-test)

# IQ2_XXS fused attention Q + output-gate projection.
add_executable(forge-fused-q-gate-test test_fused_q_gate_iq2_xxs.cpp)
forge_link_native(forge-fused-q-gate-test)
add_test(NAME fused-q-gate COMMAND forge-fused-q-gate-test)

# AVX2 logit scale + softcap numerical parity.
add_executable(forge-logit-softcap-test test_logit_softcap.cpp)
forge_link_native(forge-logit-softcap-test)
add_test(NAME logit-softcap COMMAND forge-logit-softcap-test)

# Paired Q/K RMSNorm numerical parity.
add_executable(forge-qk-norm-pair-test test_qk_norm_pair.cpp)
forge_link_native(forge-qk-norm-pair-test)
add_test(NAME qk-norm-pair COMMAND forge-qk-norm-pair-test)

# IQ4_XS K + Q5_K V fused projection parity.
add_executable(forge-fused-kv-test test_fused_kv.cpp)
forge_link_native(forge-fused-kv-test)
add_test(NAME fused-kv COMMAND forge-fused-kv-test)

# IQ3_S fused attention output + postnorm + residual parity.
add_executable(forge-fused-attn-postnorm-test
               test_fused_attn_postnorm_iq3_s.cpp)
forge_link_native(forge-fused-attn-postnorm-test)
add_test(NAME fused-attn-postnorm COMMAND forge-fused-attn-postnorm-test)

# MiniCPM5-MoE architecture registration.
add_executable(forge-minicpm5-reg-test test_minicpm5_registration.cpp)
forge_link_native(forge-minicpm5-reg-test)
add_test(NAME minicpm5-registration COMMAND forge-minicpm5-reg-test)

# Pre-repacked Q4_K/Q6_K expert GEMV parity.
add_executable(forge-prepacked-gemv-test test_prepacked_gemv.cpp)
forge_link_native(forge-prepacked-gemv-test)
add_test(NAME prepacked-gemv COMMAND forge-prepacked-gemv-test)

# IQ4_XS fused FFN gate+up parity (dynamic chunks + AVX2 SiLU).
add_executable(forge-fused-iq4xs-ffn-test test_fused_ffn_up_iq4_xs.cpp)
forge_link_native(forge-fused-iq4xs-ffn-test)
add_test(NAME fused-iq4xs-ffn COMMAND forge-fused-iq4xs-ffn-test)

# Native FP16/BF16 weight GEMV on CPU. The F16/BF16 models used to be expanded
# to FP32 at load, doubling per-token memory traffic; this pins the in-register
# widening that replaces it, including the K tail and the bf16-is-a-shift rule.
add_executable(forge-f16-gemv-test test_f16_gemv.cpp)
forge_link_native(forge-f16-gemv-test)
target_include_directories(forge-f16-gemv-test PRIVATE ${PROJECT_SOURCE_DIR})
add_test(NAME f16-gemv COMMAND forge-f16-gemv-test)

# Fused TQ1_0 (Maple ternary) x FP32 GEMV on CPU. Pins the level-major byte
# mapping and the 54-byte block tail against a scalar dequant reference, both
# through the raw kernel and matmul_transB. Run with FORGE_NO_TQ1_FUSED=1 to
# check the generic fallback against the same reference.
add_executable(forge-tq1-0-gemv-test test_tq1_0_gemv.cpp)
forge_link_native(forge-tq1-0-gemv-test)
target_include_directories(forge-tq1-0-gemv-test PRIVATE ${PROJECT_SOURCE_DIR})
add_test(NAME tq1-0-gemv COMMAND forge-tq1-0-gemv-test)

# Hadamard activation rotation (Phase 5): orthonormality, self-inverse,
# dot-product preservation, and the full attention identity on CPU and CUDA.
add_executable(forge-attn-rot-test test_attn_rot.cpp)
forge_link_native(forge-attn-rot-test)
add_test(NAME attn-rot COMMAND forge-attn-rot-test)

# CPU GQA prefill regression for the prefix-reuse (q_len < kv_len) shape. Guards
# the fully-masked-row fix in flash_attn_prefill_head: a KV tile with a mix of
# fully-masked and valid query rows must not let -1e30 scores leak into the
# P*V accumulation. Host-only; builds and runs without a GPU.
add_executable(forge-gqa-prefill-prefix-test test_gqa_prefill_prefix.cpp)
forge_link_native(forge-gqa-prefill-prefix-test)
add_test(NAME gqa-prefill-prefix COMMAND forge-gqa-prefill-prefix-test)

# Speculative decoding (Phase 1): draft-token verification, batched forward
# parity, and greedy end-to-end parity. Needs tinyllama gguf; skipped gracefully
# when the fixture is absent.
add_executable(forge-spec-test test_spec_verify.cpp)
forge_link_native(forge-spec-test)
add_test(NAME spec-verify COMMAND forge-spec-test)

# DFlash / DSPark (Phase 2): iSWA routing + config parse. Part 1 loads the real
# dflash GGUF to verify parse_dflash_config populates the sliding-window
# metadata; Part 2 is a self-contained KVCache ring-buffer test proving the
# iSWA routing. Engine integration (Part 3) needs a matched drafter+target pair
# and is skipped unless FORGE_TEST_DFLASH_MODEL + FORGE_TEST_TARGET_MODEL are set.
add_executable(forge-dflash-test test_dflash.cpp)
forge_link_native(forge-dflash-test)
add_test(NAME dflash COMMAND forge-dflash-test)

# KVMem tiered working set: window-planning policy, including the pinned
# attention sink that survives budget pressure. Host-only (pure policy).
add_executable(forge-kvmem-working-set-test test_kvmem_working_set.cpp)
forge_link_native(forge-kvmem-working-set-test)
add_test(NAME kvmem-working-set COMMAND forge-kvmem-working-set-test)

# KV auto-capacity sizing (roadmap 1.2): per-sequence footprint arithmetic and
# the max_num_seqs derivation from a device memory budget. Host-only.
add_executable(forge-kv-sizing-test test_kv_sizing.cpp)
forge_link_native(forge-kv-sizing-test)
add_test(NAME kv-sizing COMMAND forge-kv-sizing-test)

# KV page offload (roadmap 1.1): whole-sequence host swap (evict/bring back)
# with bit-exact restore, so swapped-out requests resume with identical
# attention results. Host-only; exercised end-to-end through PagedKVStorage.
add_executable(forge-kv-offload-test test_kv_offload.cpp)
forge_link_native(forge-kv-offload-test)
add_test(NAME kv-offload COMMAND forge-kv-offload-test)

# Roadmap WP1 2b-3 (B.2): acceptance for the single shared radix tree and the
# unified KVStorage SeqIdAllocator. Host-only; exercises only the public
# PrefixCache / KVStorage API. Covers allocator uniqueness (H3 long tail),
# serial <-> batched cross-path prefix sharing, dst_seq bookkeeping isolation
# (H2), and clear() not restarting the id namespace.
add_executable(forge-prefix-cache-seq-collision-test
               test_prefix_cache_seq_collision.cpp)
forge_link_native(forge-prefix-cache-seq-collision-test)
add_test(NAME prefix-cache-seq-collision
         COMMAND forge-prefix-cache-seq-collision-test)

# Roadmap 2.2: contiguous KV cache defragmentation (host-only).
add_executable(forge-kv-defrag-test test_kv_defrag.cpp)
forge_link_native(forge-kv-defrag-test)
add_test(NAME kv-defrag COMMAND forge-kv-defrag-test)

# Roadmap 2.3 Phase B: Qwen35 recurrent-memory per-sequence state and
# speculative snapshot/rollback contract (host-only; GPU mirror optional).
add_executable(forge-qwen35-recurrent-test test_qwen35_recurrent.cpp)
forge_link_native(forge-qwen35-recurrent-test)
add_test(NAME qwen35-recurrent COMMAND forge-qwen35-recurrent-test)

# GDN (KDA gated delta net) reference cross-check: compares forge's
# gdn_recurrence() against hand-computed values derived from llama.cpp's
# ggml_compute_forward_gated_delta_net (KDA branch), and pins down that the
# recurrent state is carried correctly across step-by-step decode calls.
add_executable(forge-gdn-reference-test test_gdn_reference.cpp)
forge_link_native(forge-gdn-reference-test)
target_include_directories(
  forge-gdn-reference-test PRIVATE ${PROJECT_SOURCE_DIR}/include
                                   ${PROJECT_SOURCE_DIR}/src)
add_test(NAME gdn-reference COMMAND forge-gdn-reference-test)

# Depthwise causal conv1d reference cross-check (sliding-window tap order + the
# requirement that the conv state keeps the RAW pre-conv projection, matching
# llama.cpp's conv_x snapshot of x_proj).
add_executable(forge-conv1d-reference-test test_conv1d_reference.cpp)
forge_link_native(forge-conv1d-reference-test)
target_include_directories(
  forge-conv1d-reference-test PRIVATE ${PROJECT_SOURCE_DIR}/include
                                      ${PROJECT_SOURCE_DIR}/src)
add_test(NAME conv1d-reference COMMAND forge-conv1d-reference-test)

# IQ-family dequant row functions vs llama.cpp scalar reference: pins the
# IQ1_M qh pointer advance (must NOT double-step) and the IQ2_XXS group-scale
# formula d*(0.5+s)*0.25, plus the IQ4_NL 32-element block path.
add_executable(forge-dequant-reference-test test_dequant_reference.cpp)
forge_link_native(forge-dequant-reference-test)
target_include_directories(
  forge-dequant-reference-test PRIVATE ${PROJECT_SOURCE_DIR}/include
                                       ${PROJECT_SOURCE_DIR}/src)
add_test(NAME dequant-reference COMMAND forge-dequant-reference-test)

# CPU scalar FP16 encode/decode at the subnormal boundary. The paged f16 KV
# writer uses CUDA __float2half, while forge_infer (no USE_AVX2) uses the
# scalar path; an off-by-one there made device/CPU bytes differ only for tiny
# KV values. Deterministic IEEE-754 goldens, no CUDA required (host-only).
add_executable(forge-f16-subnormal-test test_f16_subnormal.cpp)
forge_link_native(forge-f16-subnormal-test)
add_test(NAME f16-subnormal COMMAND forge-f16-subnormal-test)

# Roadmap 2.5: prefill whole-segment quantized write (requires CUDA).
add_executable(forge-kv-quant-segment-test test_kv_quant_segment.cpp)
forge_link_native(forge-kv-quant-segment-test)
add_test(NAME kv-quant-segment COMMAND forge-kv-quant-segment-test)

# Parallel GGUF scanner (inspect).
add_executable(forge-inspect-scanner-test test_inspect_scanner.cpp)
target_include_directories(
  forge-inspect-scanner-test
  PRIVATE ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src
          ${CUDAToolkit_INCLUDE_DIRS})
if(APPLE)
  set(group_open "")
  set(group_close "")
else()
  set(group_open "-Wl,--start-group")
  set(group_close "-Wl,--end-group")
endif()
target_link_libraries(
  forge-inspect-scanner-test PRIVATE ${group_open} forge_inspect
                                     ${FORGE_TEST_LIBS} ${group_close})
if(CUDAToolkit_FOUND)
  target_compile_definitions(forge-inspect-scanner-test PRIVATE USE_CUDA)
  target_link_libraries(forge-inspect-scanner-test PRIVATE CUDA::cudart)
endif()
add_test(NAME inspect-scanner COMMAND forge-inspect-scanner-test)

# Generic scalar fallback kernels (standalone, no libs).
add_executable(forge-generic-kernels-test test_generic_scalar_kernels.cpp)
target_compile_definitions(forge-generic-kernels-test
                           PRIVATE FORGE_ARCH_GENERIC)
target_include_directories(
  forge-generic-kernels-test PRIVATE ${PROJECT_SOURCE_DIR}
                                     ${PROJECT_SOURCE_DIR}/src/operators)
add_test(NAME generic-kernels COMMAND forge-generic-kernels-test)

# Phase 6-A-1: ComputeDTypePolicy + dtype contract (explicit reject instead of
# silently reinterpreting FP16/BF16 as float). Host logic only, no kernels.
# Compiles the small quant_traits support sources directly so the executable
# stays fast to build instead of linking the full library set.
add_executable(
  forge-dtype-contract-test
  test_dtype_contract.cpp
  ${PROJECT_SOURCE_DIR}/src/operators/cpu/quant_traits.cpp
  ${PROJECT_SOURCE_DIR}/src/operators/cpu/common/dequant.cpp
  ${PROJECT_SOURCE_DIR}/src/operators/cpu/common/quant_tables.cpp)
target_include_directories(forge-dtype-contract-test
                           PRIVATE ${PROJECT_SOURCE_DIR}/include)
add_test(NAME dtype-contract COMMAND forge-dtype-contract-test)

# WP2 load-side format conversion: Q2_K / Q3_K requant round-trip (spec decoder as
# oracle) + select_quant_type routing. Host-only (CPU quantizers + Forge decoders,
# no CUDA). The Q2_K/Q3_K CPU encoders are new and must match the GGUF block layout
# every decoder reads, so this is the regression net for that addition.
add_executable(forge-q2k-q3k-requant-test test_q2k_q3k_requant.cpp)
forge_link_native(forge-q2k-q3k-requant-test)
target_include_directories(
  forge-q2k-q3k-requant-test PRIVATE ${PROJECT_SOURCE_DIR}/include
                                     ${PROJECT_SOURCE_DIR})
add_test(NAME q2k-q3k-requant COMMAND forge-q2k-q3k-requant-test)

# Q4_K / Q5_K / Q6_K load-side requant round-trip (spec decoder as oracle).
# Guards the CPU K-type encoders used by --quant-policy q4_k_m, including the
# MULTI-ROW case that catches the per-row dst offset bug. Host-only.
add_executable(forge-q5k-q6k-quant-abs-test test_q5k_q6k_quant_abs.cpp)
forge_link_native(forge-q5k-q6k-quant-abs-test)
target_include_directories(
  forge-q5k-q6k-quant-abs-test PRIVATE ${PROJECT_SOURCE_DIR}/include
                                       ${PROJECT_SOURCE_DIR})
add_test(NAME q5k-q6k-quant-abs COMMAND forge-q5k-q6k-quant-abs-test)

# WP2 / §9.2 case 5: quant-format GEMV & prefill parity against an independent
# FP32 golden. Drives the production requant_tensor + CPU matmul_transB /
# dequantize_weight, with detector-power self-checks. Host-only.
add_executable(forge-quant-format-gemv-parity-test
               test_quant_format_gemv_parity.cpp)
forge_link_native(forge-quant-format-gemv-parity-test)
target_include_directories(
  forge-quant-format-gemv-parity-test PRIVATE ${PROJECT_SOURCE_DIR}/include
                                              ${PROJECT_SOURCE_DIR})
add_test(NAME quant-format-gemv-parity
         COMMAND forge-quant-format-gemv-parity-test)

# Agent module: tool-call dialect parsing (forge_text / xml_function /
# qwen_json + auto-detect) and <think> reasoning separation. Pure host logic —
# compiles the forge_agent sources directly so the executable stays fast to
# build (same pattern as dtype-contract above).
add_executable(
  forge-tool-dialects-test
  test_tool_dialects.cpp ${PROJECT_SOURCE_DIR}/src/agent/tool_dialect.cpp
  ${PROJECT_SOURCE_DIR}/src/agent/reasoning_filter.cpp
  ${PROJECT_SOURCE_DIR}/src/agent/agent_pipeline.cpp)
target_include_directories(
  forge-tool-dialects-test PRIVATE ${PROJECT_SOURCE_DIR}/include
                                   ${PROJECT_SOURCE_DIR}/third_party)
add_test(NAME tool-dialects COMMAND forge-tool-dialects-test)

# Tool executor registry (src/agent/tools/): argument schema validation, the
# never-throw executor contract, output clamping, and run_python's timeout.
add_executable(
  forge-tool-registry-test
  test_tool_registry.cpp ${PROJECT_SOURCE_DIR}/src/agent/tool_registry.cpp
  ${PROJECT_SOURCE_DIR}/src/agent/tools/python_exec.cpp
  ${PROJECT_SOURCE_DIR}/src/agent/tools/web_search.cpp)
target_include_directories(
  forge-tool-registry-test PRIVATE ${PROJECT_SOURCE_DIR}/include
                                   ${PROJECT_SOURCE_DIR}/third_party)
add_test(NAME tool-registry COMMAND forge-tool-registry-test)

# Q3_K MMQ decode bisect -- a host-only mechanical debugging tool (not a
# normal ctest assertion suite). Built on demand, not registered with CTest.
add_executable(
  forge-q3k-decode-bisect
  q3k_decode_bisect.cpp
  ${PROJECT_SOURCE_DIR}/src/operators/cpu/common/dequant.cpp
  ${PROJECT_SOURCE_DIR}/src/operators/cpu/common/quant_tables.cpp)
target_include_directories(
  forge-q3k-decode-bisect PRIVATE ${PROJECT_SOURCE_DIR}/include
                                  ${PROJECT_SOURCE_DIR})

# -----------------------------------------------------------------------------
# CUDA MMQ kernels vs CPU-dequant golden (built only when CUDA is present).
# The binary skips gracefully at runtime when no GPU is available.
# -----------------------------------------------------------------------------
if(CUDAToolkit_FOUND)
  add_executable(
    forge-mmq-ref-test
    test_mmq_reference.cpp
    ${PROJECT_SOURCE_DIR}/src/operators/cpu/common/dequant.cpp)
  forge_link_native(forge-mmq-ref-test)
  add_test(NAME mmq-ref COMMAND forge-mmq-ref-test)

  # Phase 4: unified kernel selector policy + measured-dispatch cache. Host
  # logic only (links the CUDA libraries for the dispatch-table lookups).
  add_executable(forge-kernel-selector-test test_kernel_selector.cpp)
  forge_link_native(forge-kernel-selector-test)
  add_test(NAME kernel-selector COMMAND forge-kernel-selector-test)

  # Phase 6-A-2: native FP16 RMSNorm correctness (FP32 reference parity) +
  # micro-bench (FP16 vs FP32 kernel). Skips gracefully when no GPU present.
  add_executable(forge-rms-norm-fp16-test test_rms_norm_fp16.cpp)
  forge_link_native(forge-rms-norm-fp16-test)
  add_test(NAME rms-norm-fp16 COMMAND forge-rms-norm-fp16-test)

  # Device LayerNorm (FP32): correctness against a double-precision reference
  # (including the host gamma/beta staging path) + kernel throughput. Skips
  # gracefully when no GPU present.
  add_executable(forge-layer-norm-fp32-test test_layer_norm_fp32.cpp)
  forge_link_native(forge-layer-norm-fp32-test)
  add_test(NAME layer-norm-fp32 COMMAND forge-layer-norm-fp32-test)

  # Phase 6-B-2: native BF16 RMSNorm correctness (FP32 reference parity) +
  # micro-bench (BF16 vs FP32 + FP16 byte-parity sanity, two workload
  # regimes) + single-node graph smoke. Skips gracefully when no GPU present.
  add_executable(forge-rms-norm-bf16-test test_rms_norm_bf16.cpp)
  forge_link_native(forge-rms-norm-bf16-test)
  add_test(NAME rms-norm-bf16 COMMAND forge-rms-norm-bf16-test)

  # Phase 6-C-2: native FP8 E4M3 RMSNorm correctness (decoded-input FP32
  # reference, cosine primary gate) + 2-hop chain validation + stream A/B
  # determinism + graph smoke + micro-bench (FP8 vs BF16 vs FP32). Skips
  # gracefully when no GPU present.
  add_executable(forge-rms-norm-fp8-test test_rms_norm_fp8.cpp)
  forge_link_native(forge-rms-norm-fp8-test)
  add_test(NAME rms-norm-fp8 COMMAND forge-rms-norm-fp8-test)

  # Phase 6-C-3: native FP8 E4M3 activation family (silu / gelu / gelu_tanh +
  # gated silu_multiply / gelu_multiply) correctness (FP32 reference parity,
  # cosine primary gate) + micro-bench (FP8 vs FP32 + FP16 byte-parity sanity,
  # two workload regimes) + single-node FP8 SILU graph smoke + mixed-dtype loud
  # reject. Skips gracefully when no GPU present.
  add_executable(forge-activation-fp8-test test_activation_fp8.cpp)
  forge_link_native(forge-activation-fp8-test)
  add_test(NAME activation-fp8 COMMAND forge-activation-fp8-test)

  # Phase 6-A-3: native FP16 SiLU correctness (FP32 reference parity) +
  # micro-bench (FP16 vs FP32 kernel, two workload regimes). Skips gracefully
  # when no GPU present.
  add_executable(forge-silu-fp16-test test_silu_fp16.cpp)
  forge_link_native(forge-silu-fp16-test)
  add_test(NAME silu-fp16 COMMAND forge-silu-fp16-test)

  # Phase 6-A-4: native FP16 activation family (GELU / GELU-tanh / gated SiLU-GeGLU)
  # correctness (FP32 reference parity) + micro-bench (FP16 vs FP32, two regimes).
  # Skips gracefully when no GPU present.
  add_executable(forge-activation-fp16-test test_activation_fp16.cpp)
  forge_link_native(forge-activation-fp16-test)
  add_test(NAME activation-fp16 COMMAND forge-activation-fp16-test)

  # Phase 6-B-3: native BF16 activation family correctness (FP32 reference
  # parity) + micro-bench (BF16 vs FP32 + FP16 byte-parity sanity, two workload
  # regimes) + single-node SILU graph smoke. Skips gracefully w/o GPU.
  add_executable(forge-activation-bf16-test test_activation_bf16.cpp)
  forge_link_native(forge-activation-bf16-test)
  add_test(NAME activation-bf16 COMMAND forge-activation-bf16-test)

  # Phase 6-A-5: native FP16 Matmul (6-A-5.1 direct launch + 6-A-5.2 ops route +
  # 6-A-5.3 real FP16 compute chain RMSNorm->Matmul->SiLU). FP16 storage in/out,
  # FP32 accumulate; checks the no-implicit-FP32 dtype invariant end-to-end.
  add_executable(forge-matmul-fp16-test test_matmul_fp16.cpp)
  forge_link_native(forge-matmul-fp16-test)
  add_test(NAME matmul-fp16 COMMAND forge-matmul-fp16-test)

  add_executable(forge-matmul-fp16-chain-test test_matmul_fp16_chain.cpp)
  forge_link_native(forge-matmul-fp16-chain-test)
  add_test(NAME matmul-fp16-chain COMMAND forge-matmul-fp16-chain-test)

  # Phase 6-B-4.1/4.2/4.4: native BF16 matmul (CUDA_R_16BF, FP32 accumulate).
  # Direct launch + ops::matmul_transB route (BF16 in -> BF16 out, mixed loud)
  # + M-sweep bench (best-of-3 alternating arms). Skips gracefully w/o GPU.
  add_executable(forge-matmul-bf16-test test_matmul_bf16.cpp)
  forge_link_native(forge-matmul-bf16-test)
  add_test(NAME matmul-bf16 COMMAND forge-matmul-bf16-test)

  # Phase 6-B-4.3: native BF16 chain (RMSNorm -> Matmul -> silu_multiply).
  # Dtype invariant (all BF16) + FP32 reference parity. Skips gracefully w/o GPU.
  add_executable(forge-matmul-bf16-chain-test test_matmul_bf16_chain.cpp)
  forge_link_native(forge-matmul-bf16-chain-test)
  add_test(NAME matmul-bf16-chain COMMAND forge-matmul-bf16-chain-test)

  # Phase 6-A-6: native FP16 Graph / Binding integration. Runs the SAME operator
  # chain (RMSNorm -> Matmul -> SiLU) through ComputeGraph instead of standalone
  # calls: graph builder / planner / dst injection must not promote FP16 to FP32
  # (checked with the dtype trace), and CUDA Graph capture/replay must keep the
  # FP16 buffer address/size stable. Skips gracefully when no GPU present.
  add_executable(forge-graph-fp16-test test_graph_fp16.cpp)
  forge_link_native(forge-graph-fp16-test)
  add_test(NAME graph-fp16 COMMAND forge-graph-fp16-test)

  # Phase 6-B-5: native BF16 graph integration (RMSNorm -> Matmul -> SiLU ->
  # Add -> Mul). Dtype propagation + planner sizing + dst injection + dtype
  # trace + CUDA Graph capture/replay, all BF16. Skips gracefully w/o GPU.
  add_executable(forge-graph-bf16-test test_graph_bf16.cpp)
  forge_link_native(forge-graph-bf16-test)
  add_test(NAME graph-bf16 COMMAND forge-graph-bf16-test)

  # Phase 6-A-7.1: native FP16 attention decode (FP16 QKV storage, FP32 QK^T /
  # online-softmax / PV, FP16 out). Direct-launch parity vs CPU FP32 ref +
  # FP32-kernel self-consistency, dtype hard asserts, ordinary-vs-capture
  # stream bitwise equality, ComputeGraph node capture/replay, selector unit
  # test, loud failure on unsupported head_dim. Skips gracefully when no GPU.
  add_executable(forge-attn-fp16-test test_attention_fp16.cpp)
  forge_link_native(forge-attn-fp16-test)
  add_test(NAME attn-fp16 COMMAND forge-attn-fp16-test)

  # WP3 optimization 3: FP16 PREFILL numerical reference sweep. The two M5
  # sweeps above are decode-only (single query row); this net covers prefill
  # shapes (q>1, causal right-aligned, GQA, tail lengths) x head_dim{64,96,128}
  # against an independent CPU FP32 reference, and asserts the production
  # entry's ROUTING bitwise (wmma vs vectorized fallback). Built BEFORE the
  # TensorCore prefill kernel is widened past head_dim=64, per roadmap
  # principle 2. FORGE_MMA_PREFILL_HD=1 exercises the extended arm (A/B).
  # Skips gracefully without a GPU.
  add_executable(forge-mma-prefill-ref-test test_mma_prefill_ref.cpp)
  forge_link_native(forge-mma-prefill-ref-test)
  add_test(NAME mma-prefill-ref COMMAND forge-mma-prefill-ref-test)

  # Timing-only A/B for the hd>64 wmma widening (vectorized vs winner cfg),
  # best-of-N interleaved CUDA events. Deliberately NOT an add_test: timing is
  # noisy and correctness is already gated by mma-prefill-ref / attn-fp16.
  add_executable(forge-bench-mma-prefill-hd bench_mma_prefill_hd.cpp)
  forge_link_native(forge-bench-mma-prefill-hd)

  # Phase 6-B-6: native BF16-Q decode (BF16 Q + FP32 KV, FP32 math, BF16 out).
  # Correctness + stream A/B + selector/loud surface + graph node + kv-sweep
  # bench. Skips gracefully w/o GPU.
  add_executable(forge-attn-bf16-test test_attention_bf16.cpp)
  forge_link_native(forge-attn-bf16-test)
  add_test(NAME attn-bf16 COMMAND forge-attn-bf16-test)

  # M5 (WP3) attention backend selector — capability-table regression net
  # (roadmap §9.2 用例 6). Host-only, model-free: exercises the pure
  # selection/capability logic so it pins the table before M5 rewires
  # choose_attention_path(). No kernels launched.
  add_executable(forge-attn-backend-selector-test
                 test_attention_backend_selector.cpp)
  forge_link_native(forge-attn-backend-selector-test)
  add_test(NAME attn-backend-selector COMMAND forge-attn-backend-selector-test)

  # M5 (WP3) multi-backend attention sweep: drives the unified selector
  # (choose_attention_backend) with FORGE_ATTN_BACKEND isolation and checks every
  # capable CUDA backend (fp32 materialize, fused fp16/q4_0/q8_0, fused mixed)
  # against a CPU FP32 reference, plus the override-guard guarantees. Reuses the
  # dequant-convention-correct cache build from test_mixed_attn.cpp. CUDA-only.
  add_executable(forge-attention-backends-test test_attention_backends.cpp)
  forge_link_native(forge-attention-backends-test)
  add_test(NAME attention-backends COMMAND forge-attention-backends-test)

  # WP3 (optimization item 5) Q4_K fused decode PoC: validates that reading Q4_K
  # KV blocks directly (online dequant) matches the materialize-to-FP32 path, and
  # reports the KV storage saving vs FP32 / Q8_0. CUDA-only. head_dim=256 only.
  add_executable(forge-q4k-decode-poc-test test_q4k_decode_poc.cpp)
  forge_link_native(forge-q4k-decode-poc-test)
  add_test(NAME q4k-decode-poc COMMAND forge-q4k-decode-poc-test)

  # Q4_K ABSOLUTE-accuracy net. The tests above build their reference by
  # dequantizing the SAME bytes, so a quantizer whose format matches no decoder
  # is still "self-consistent" and passes. This one decodes the bytes with a
  # standalone GGUF block_q4_K decoder and compares to an independent FP32
  # golden (plus an end-to-end fused-attention check and a detector-power
  # self-check). CUDA-only.
  add_executable(forge-q4k-quant-abs-test test_q4k_quant_abs.cpp)
  forge_link_native(forge-q4k-quant-abs-test)
  add_test(NAME q4k-quant-abs COMMAND forge-q4k-quant-abs-test)

  # M5 (WP3) FlashInfer external-oracle cross-validation: replays Forge's CUDA
  # attention backends against golden files produced by tests/oracle/gen_oracle.py
  # (independent engine). SKIPs cleanly when no oracle files exist, so CI without
  # torch/flashinfer stays green. The oracle dir is passed explicitly.
  add_executable(forge-attention-oracle-test test_attention_oracle.cpp)
  forge_link_native(forge-attention-oracle-test)
  add_test(NAME attention-oracle COMMAND forge-attention-oracle-test
                                         ${CMAKE_BINARY_DIR}/oracle)

  # Phase 6-A-8: end-to-end native FP16 validation. Minimal 2-layer llama-style
  # closed loop (RMSNorm -> QKV -> FP16 attention -> o_proj -> residual ->
  # RMSNorm -> gate/up -> SiLU -> gate*up -> residual -> next layer -> final
  # norm -> logits), all-FP16 storage through the real ComputeGraph machinery.
  # Gates: (1) dtype trace -- no implicit FP16->FP32->FP16 on the main chain,
  # (2) FP16 vs FP32 logits parity (max_abs/max_rel/cosine/top-k, fixed
  # thresholds), (3) CUDA Graph ordinary -> capture -> replay x N bitwise
  # stable on the whole graph. Prefill and decode dispatch modes both covered.
  # 8.0 section chain-validates the new native FP16 ADD / MUL kernels.
  # Skips gracefully when no GPU present.
  add_executable(forge-e2e-fp16-test test_e2e_fp16.cpp)
  forge_link_native(forge-e2e-fp16-test)
  add_test(NAME e2e-fp16 COMMAND forge-e2e-fp16-test)

  # Phase 6-B-7: end-to-end BF16 validation. 2-layer closed loop (RMSNorm ->
  # QKV proj -> BF16 attention + BF16 KV -> residual -> gated FFN -> logits),
  # prefill + decode; decode consumes KV produced by the real prefill write
  # path. Skips gracefully w/o GPU.
  add_executable(forge-e2e-bf16-test test_e2e_bf16.cpp)
  forge_link_native(forge-e2e-bf16-test)
  add_test(NAME e2e-bf16 COMMAND forge-e2e-bf16-test)

  # Q8_0 quantize/dequantize round-trip + per-block scale validation.
  add_executable(forge-q8-roundtrip-test test_q8_roundtrip.cu)
  forge_link_native(forge-q8-roundtrip-test)
  add_test(NAME q8-roundtrip COMMAND forge-q8-roundtrip-test)

  # Phase 1-A: MoE expert GEMV (Q8_1 + dp4a) must match the main-path 2D
  # batch GEMV (shared vec_dot primitives) for Q4_0/Q8_0/Q4_K/Q6_K.
  add_executable(forge-moe-dp4a-ref-test test_moe_dp4a_reference.cpp)
  forge_link_native(forge-moe-dp4a-ref-test)
  add_test(NAME moe-dp4a-ref COMMAND forge-moe-dp4a-ref-test)

  # Slot-indexed fused MoE GEMV: the per-expert activation composition
  # Σ_k w_k·down_{e_k}(silu(gate_{e_k}(x))⊙up_{e_k}(x)) must match a per-expert
  # 2D GEMV reference for n_expert_used > 1 (the atomicAdd accumulation variant
  # silently applies the nonlinearity to the cross-expert sum).
  add_executable(forge-moe-slot-ref-test test_moe_slot_reference.cpp)
  forge_link_native(forge-moe-slot-ref-test)
  add_test(NAME moe-slot-ref COMMAND forge-moe-slot-ref-test)

  # Mellum routed-MoE layer: the fused CUDA path must match the CPU path on the
  # same synthetic weights (router layout, per-expert activation, weight applied
  # once at the down step). Needs no GGUF.
  add_executable(forge-mellum-moe-parity-test test_mellum_moe_parity.cpp)
  forge_link_native(forge-mellum-moe-parity-test)
  add_test(NAME mellum-moe-parity COMMAND forge-mellum-moe-parity-test)

  # Phase 1-B + 1-C: dual matmul (M==1 slice write) and output_proj cooperative
  # reduction vs FP32 CPU reference; output_proj also checked for run-to-run
  # bit-exactness (no atomicAdd).
  add_executable(
    forge-phase1-bc-ref-test
    test_phase1_bc_reference.cpp
    ${PROJECT_SOURCE_DIR}/src/operators/cpu/common/dequant.cpp)
  forge_link_native(forge-phase1-bc-ref-test)
  add_test(NAME phase1-bc-ref COMMAND forge-phase1-bc-ref-test)

  # Phase 2-C: Vectorized FP32 prefill vs Scalar prefill parity (bit-exact
  # reformat) and both vs a CPU naive GQA reference.
  add_executable(forge-attn-backend-parity-test
                 test_attention_backend_parity.cpp)
  forge_link_native(forge-attn-backend-parity-test)
  add_test(NAME attn-backend-parity COMMAND forge-attn-backend-parity-test)

  # Phase 2-B: FP8 (E4M3/E5M2) fused prefill vs FP32 prefill over the same
  # dequantized KV (bit-exact, isolates kernel correctness from FP8 error).
  add_executable(forge-attn-fp8-prefill-test test_attention_fp8_prefill.cpp)
  forge_link_native(forge-attn-fp8-prefill-test)
  add_test(NAME attn-fp8-prefill COMMAND forge-attn-fp8-prefill-test)

  # Phase 6-C-4.1d: W8A8 FP8 E4M3 GEMM production backend (CUTLASS). Parity vs
  # FP32 reference + FP8-output ULP + KernelSelector wiring. Skips gracefully when
  # no Ada GPU is present (launchers return false pre-sm_89).
  add_executable(forge-fp8-gemm-test test_fp8_gemm_cuda.cu)
  forge_link_native(forge-fp8-gemm-test)
  add_test(NAME fp8-gemm COMMAND forge-fp8-gemm-test)

  # Phase 6-C-4.2: M==1 FP8 E4M3 GEMV — standalone benchmark + correctness audit.
  # Hand-written kernel (independent of the 6-C-4.1 CUTLASS GEMM path). Correctness
  # (golden = decode(A)xdecode(W)), scale fusion equivalence, FP8 vs FP16/FP32
  # latency/bandwidth at decode model shapes. No KernelSelector wiring yet. Skips
  # gracefully when no Ada GPU is present.
  add_executable(forge-fp8-gemv-bench test_fp8_gemv_cuda.cu)
  forge_link_native(forge-fp8-gemv-bench)
  add_test(NAME fp8-gemv-bench COMMAND forge-fp8-gemv-bench)

  # Q3_K / Q2_K decode (M==1) GEMV — bandwidth + correctness audit. Exercises the
  # production CUDA GEMV kernels (launch_gemv_q3_k_smem / launch_gemv_q2_k_q8_1)
  # against a CPU dequant golden. Used to measure the effect of bandwidth tuning
  # (e.g. the __ldg change in cuda_gemv_common.cuh). Skips without an Ada GPU.
  # BF16 matmul bandwidth guard. BF16 has no GEMV dispatch entry, so a drafter's
  # BF16 matmuls go through cuBLAS, and profiling made that look like an
  # opportunity (a hand-written GEMV turned out 1.4x SLOWER -- cuBLAS already runs
  # at ~96% of the read roof). This pins that finding so the next person who spots
  # the nullptr entry does not spend a day rediscovering it.
  add_executable(forge-bf16-gemv-test test_bf16_gemv_cuda.cu)
  forge_link_native(forge-bf16-gemv-test)
  add_test(NAME bf16-matmul-bandwidth COMMAND forge-bf16-gemv-test)

  add_executable(forge-q3k-gemv-bench test_q3k_gemv_cuda.cu)
  forge_link_native(forge-q3k-gemv-bench)
  add_test(NAME q3k-gemv-bench COMMAND forge-q3k-gemv-bench)

  # IQ1_S decode/batch GEMV vs CPU-dequant golden. Pins the 50-byte/256-element
  # block layout (8 x 32-element sub-blocks, qh[iqs] scale/delta) that the fused
  # MoE kernels previously mis-addressed as 8 x 50-byte blocks, which faulted the
  # GPU on the first IQ1_S expert layer. Skips without an Ada+ GPU.
  add_executable(forge-iq1s-gemv-test test_iq1s_gemv_cuda.cu)
  forge_link_native(forge-iq1s-gemv-test)
  add_test(NAME iq1s-gemv COMMAND forge-iq1s-gemv-test)

  # KVBlockSwapper device round-trip. offload() used to std::memcpy unconditionally
  # while its only callers hand it *device* pointers, so eviction faulted (or read
  # garbage). tests/test_kv_offload.cpp is host-only, so nothing covered the CUDA
  # path; this does. Skips gracefully without a CUDA device.
  add_executable(forge-kv-block-swapper-test test_kv_block_swapper_cuda.cu)
  forge_link_native(forge-kv-block-swapper-test)
  add_test(NAME kv-block-swapper COMMAND forge-kv-block-swapper-test)

  # Phase 5-D: Q3_K FP16 whole-matrix dequant (launch_dequant_q3_k_matrix_fp16)
  # + the Q3_K -> FP16 -> cuBLAS TensorCore prefill route it unlocks. Parity
  # against the existing FP32 dequant and a host FP32 GEMM golden. Skips
  # gracefully without a CUDA device or cuBLAS.
  add_executable(forge-q3k-dequant-fp16-test test_q3k_dequant_fp16.cu)
  forge_link_native(forge-q3k-dequant-fp16-test)
  add_test(NAME q3k-dequant-fp16 COMMAND forge-q3k-dequant-fp16-test)

  # Inkling2 Q2_0 / NVFP4 CUDA whole-matrix dequant parity vs CPU reference.
  add_executable(forge-inkling-dequant-test test_inkling_dequant_cuda.cu)
  forge_link_native(forge-inkling-dequant-test)
  add_test(NAME inkling-dequant COMMAND forge-inkling-dequant-test)
  add_executable(forge-inkling-kernels-test test_inkling_kernels.cu)
  add_executable(forge-thread-probe-test test_thread_probe.cpp)
  add_executable(forge-fused-fp32-gdn-test test_fused_fp32_gdn.cpp)
  add_executable(forge-quant-fused-split-test test_quant_fused_split.cpp)
  add_executable(forge-fused-q4k-ffn-up-test test_fused_q4k_ffn_up_repack.cpp)
  forge_link_native(forge-fused-q4k-ffn-up-test)
  add_test(NAME fused-q4k-ffn-up COMMAND forge-fused-q4k-ffn-up-test)
  forge_link_native(forge-quant-fused-split-test)
  add_test(NAME quant-fused-split COMMAND forge-quant-fused-split-test)
  forge_link_native(forge-fused-fp32-gdn-test)
  add_test(NAME fused-fp32-gdn COMMAND forge-fused-fp32-gdn-test)
  forge_link_native(forge-thread-probe-test)
  add_test(NAME thread-probe COMMAND forge-thread-probe-test)
  forge_link_native(forge-inkling-kernels-test)
  add_test(NAME inkling-kernels COMMAND forge-inkling-kernels-test)

  # Phase 6-C-5.6: minimal deterministic W8A8 FP8 E2E chain (producer -> FP8
  # GEMM/GEMV -> FP32) driven through the ops boundary. Gates: FP32-out parity vs
  # decode golden, bitwise determinism, scale source counters (registry == 0,
  # sidecar > 0), device-authoritative sidecars, fused-ReLU activation producer
  # (5.6a). Skips gracefully when no Ada GPU is present.
  add_executable(forge-fp8-w8a8-e2e-test test_fp8_w8a8_e2e.cu)
  forge_link_native(forge-fp8-w8a8-e2e-test)
  add_test(NAME fp8-w8a8-e2e COMMAND forge-fp8-w8a8-e2e-test)

  # Phase 2-B + 2-C: KV-tiled prefill across every KV format policy
  # (FP32/F16/Q8_0/FP8-E4M3/FP8-E5M2), contiguous and paged.
  # Phase 2-B + 2-C: KV-tiled prefill AND decode across every KV format policy
  # (FP32/F16/Q4_0/Q8_0/FP8-E4M3/FP8-E5M2), contiguous and paged. Decode reuses
  # the same tiled kernel (q_len == 1) and is checked against the legacy decode.
  add_executable(forge-tiled-attn-formats-test test_tiled_prefill_formats.cpp)
  forge_link_native(forge-tiled-attn-formats-test)
  add_test(NAME tiled-attn-formats COMMAND forge-tiled-attn-formats-test)

  # Phase 2-D: persistent per-(seq, layer) device page-table mirror
  # (incremental upload + multi-sequence isolation + dirty re-upload).
  add_executable(forge-kv-paged-mirror-test test_kv_paged_mirror.cpp)
  forge_link_native(forge-kv-paged-mirror-test)
  add_test(NAME kv-paged-mirror COMMAND forge-kv-paged-mirror-test)

  # KVMem stage 2: Mean-K semantic recall query side on a real CUDA-backed
  # paged pool (capture via synchronous D2H host copies, query reduction,
  # end-to-end activation, perf). Skips gracefully with no CUDA device.
  add_executable(forge-kvmem-cuda-query-test test_kvmem_cuda_query.cpp)
  forge_link_native(forge-kvmem-cuda-query-test)
  add_test(NAME kvmem-cuda-query COMMAND forge-kvmem-cuda-query-test)

  # Phase 2-B + 2-C: throughput micro-benchmark (tiled vs legacy decode/prefill).
  # Built like a test but NOT registered with CTest (long-running; run manually):
  #   ./build/tests/forge-bench-tiled-attn
  add_executable(forge-bench-tiled-attn bench_tiled_attn.cpp)
  forge_link_native(forge-bench-tiled-attn)

  # Phase 2 round 1 (6-A-7 Phase 2): FP16 baseline vs FP32 path, real kernel
  # timing, Decode/Prefill separate. NOT registered with CTest:
  #   ./build/tests/forge-bench-fp16-baseline
  add_executable(forge-bench-fp16-baseline bench_fp16_baseline.cpp)
  forge_link_native(forge-bench-fp16-baseline)
endif()

# -----------------------------------------------------------------------------
# Quantized dot-kernel comparisons (x86 AVX2 hosts only).
# -----------------------------------------------------------------------------
if(FORGE_CPU_HAS_AVX2)
  foreach(iq_test IN ITEMS iq2xs iq23s iq13xxs)
    add_executable(
      forge-${iq_test}-compare-test
      test_${iq_test}_compare.cpp
      ${PROJECT_SOURCE_DIR}/src/operators/cpu/common/quant_tables.cpp)
    target_link_libraries(forge-${iq_test}-compare-test
                          PRIVATE forge_cpu_features)
    target_include_directories(
      forge-${iq_test}-compare-test
      PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include
              ${PROJECT_SOURCE_DIR}/src/operators/cpu
              ${PROJECT_SOURCE_DIR}/src/operators/cpu/common)
    add_test(NAME ${iq_test}-compare COMMAND forge-${iq_test}-compare-test)
  endforeach()
else()
  message(STATUS "tests: skipping IQ2XS/IQ23S compare tests (no AVX2 host)")
endif()

# -----------------------------------------------------------------------------
# Cross-architecture kernel tests (ARM64 NEON, PPC64 VSX) are OPT-IN.
#
# They require a cross toolchain + QEMU and pull in arch-specific headers that
# do not build on every host, so they are gated behind FORGE_BUILD_CROSS_TESTS
# (default OFF). Enable explicitly with -DFORGE_BUILD_CROSS_TESTS=ON.
#
# The actual cross-build logic lives in cmake/cross_tests.cmake.
# -----------------------------------------------------------------------------
option(FORGE_BUILD_CROSS_TESTS
       "Build cross-architecture (ARM64/PPC64) kernel tests under QEMU" OFF)
if(FORGE_BUILD_CROSS_TESTS)
  include(${PROJECT_SOURCE_DIR}/cmake/cross_tests.cmake)
endif()

# -----------------------------------------------------------------------------
# Micro-benchmarks (gated by FORGE_BUILD_BENCHMARKS, default OFF; not
# registered with CTest -- run the binaries manually).
# -----------------------------------------------------------------------------
if(FORGE_BUILD_BENCHMARKS)
  # Several benchmarks control threads and do their own timing directly through
  # OpenMP (omp_set_num_threads / omp_get_wtime), so the OpenMP runtime must be
  # linked in -- it is not part of the ordinary test link interface.
  find_package(OpenMP)
  foreach(
    bench IN
    ITEMS ffn_q2k
          moe_multigemv
          moe_real
          output_proj_q6k
          prefill_gemm
          cpu_decode
          dspark_gemm)
    add_executable(forge-bench-${bench} bench_${bench}.cpp)
    # bench_cpu_decode.cpp includes arch headers by repo-relative path
    # ("src/operators/cpu/arch/x86/fused.h"); give it the source root.
    if(bench STREQUAL "cpu_decode")
      target_include_directories(forge-bench-cpu_decode
                                 PRIVATE ${PROJECT_SOURCE_DIR})
    endif()
    forge_link_native(forge-bench-${bench})
    if(OpenMP_CXX_FOUND)
      target_link_libraries(forge-bench-${bench} PRIVATE OpenMP::OpenMP_CXX)
    endif()
  endforeach()

  # gpu_bandwidth: Phase 0 gate for the FP16/BF16 optimisation. Measures the
  # achievable HBM read roof so "is decode already memory-bound?" stops being a
  # guess. A .cu because it needs its own streaming kernels; no OpenMP.
  add_executable(forge-bench-gpu_bandwidth bench_gpu_bandwidth.cu)
  forge_link_native(forge-bench-gpu_bandwidth)
endif()

# ---- S2 Pro codec alignment tool (manual, requires GGUF + golden dumps) ----
# Not registered with ctest: needs model weights and reference dumps under /tmp.
if(TARGET forge_tts)
  add_executable(forge-s2pro-codec-test test_s2pro_codec.cpp)
  target_include_directories(forge-s2pro-codec-test
                             PRIVATE ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries(forge-s2pro-codec-test PRIVATE forge_tts
                                                       ${FORGE_TEST_LIBS})
endif()

if(TARGET forge_tts)
  add_executable(forge-s2pro-tokenizer-test test_s2pro_tokenizer.cpp)
  target_include_directories(forge-s2pro-tokenizer-test
                             PRIVATE ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries(forge-s2pro-tokenizer-test PRIVATE forge_tts
                                                           ${FORGE_TEST_LIBS})
endif()
