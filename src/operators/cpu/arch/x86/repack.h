#pragma once
// Q4_0 Weight Repack Cache (x86 / AVX2).
// Repacked weights are keyed by the original Tensor data pointer.
// This ensures each weight matrix is repacked at most once.

#include <cstddef>
#include <cstdint>

namespace forge {
namespace ops {

#ifdef USE_AVX2

// Get or create repacked Q4_0 weights for decode.
// Returns nullptr if repack is not applicable (e.g., N < 4).
const uint8_t* get_repacked_q4_0(const void* orig_data, int64_t K, int64_t N);

// Get or create 8-row-interleaved Q4_K weights for decode (block_q4_Kx8).
// Returns nullptr if repack is not applicable (N % 8 != 0 or K % 256 != 0).
const uint8_t* get_repacked_q4_K(const void* orig_data, int64_t K, int64_t N);

// Get or create 8-row-interleaved Q6_K weights for decode (block_q6_Kx8).
// Returns nullptr if repack is not applicable (N % 8 != 0 or K % 256 != 0).
const uint8_t* get_repacked_q6_K(const void* orig_data, int64_t K, int64_t N);

// Get or create 8-row-interleaved Q4_0 weights for decode (block_q4_0x8,
// llama-style LUT layout). Returns nullptr if N % 8 != 0 or K % 32 != 0.
const uint8_t* get_repacked_q4_0_8x8(const void* orig_data, int64_t K, int64_t N);

// Get or create the 2-bit TQ1_0 repack used by the fused ternary GEMV:
// per 256-element block, 64 code bytes (4 trits per byte, element order,
// code = trit + 1) followed by the fp16 scale. Returns nullptr if the shape
// cannot be repacked (K % 256 != 0), in which case the caller must use the
// native 54-byte TQ1_0 kernel.
const uint8_t* get_repacked_tq1_0(const void* orig_data, int64_t K, int64_t N);

// Serial build variant for load-time prewarm: the caller is expected to
// parallelize across tensors/experts, so this does not spawn pool work.
const uint8_t* get_repacked_tq1_0_serial(const void* orig_data, int64_t K, int64_t N);

#endif  // USE_AVX2

}  // namespace ops
}  // namespace forge