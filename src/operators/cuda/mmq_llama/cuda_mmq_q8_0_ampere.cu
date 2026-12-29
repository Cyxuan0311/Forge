// Ampere/Ada Q8_0 INT8 TensorCore GEMM (dequant-on-the-fly) — Q8_0 format
// launchers. Shares mmq_llama/ampere_mmq_kernel.cuh with the Q4_0 TU.
// Superseded for prefill GEMMs by the stream-k mul_mat_q kernel in
// cuda_mmq_llama_q8_0.cu; retained as an A/B fallback (FORGE_NO_LLAMA_MMQ)
// and for fused FFN-up gate+up+SiLU.
#include "forge/cuda_kernels.h"
#include "ampere_mmq_kernel.cuh"

namespace forge {
namespace cuda {

bool mmq_q8_0_ampere_supported(int K) {
    return ampere_arch_ok() && K > 0 && K % 128 == 0;
}

bool launch_mmq_q8_0_ampere(const float* A, const void* W, float* C, int M, int K, int N,
                            cudaStream_t stream) {
    if (!mmq_q8_0_ampere_supported(K) || M <= 0 || N <= 0 ||
        std::getenv("FORGE_NO_AMPERE_Q8_0_MMQ"))
        return false;
    float* d8 = nullptr;
    int8_t* q8 = ampere_act_scratch(M, K, &d8);
    if (!q8)
        return false;
    ampere_quantize_launch(A, nullptr, 0.0f, q8, d8, M, K, stream);
    return ampere_launch_gemm<true>(q8, d8, W, C, M, K, N, stream);
}

// Fused Q8_0 FFN gate+up for prefill: quantize A once, run gate (w1) into a
// scratch buffer, then up (w3) with silu(gate)*up in the epilogue -> out.
// Saves one activation quantization and one silu_multiply launch.
bool launch_ffn_up_fused_q8_0_ampere(const float* A, const void* W1, const void* W3, float* out,
                                     int M, int K, int N, cudaStream_t stream) {
    if (!mmq_q8_0_ampere_supported(K) || M <= 0 || N <= 0 ||
        std::getenv("FORGE_NO_AMPERE_Q8_0_MMQ"))
        return false;
    float* d8 = nullptr;
    int8_t* q8 = ampere_act_scratch(M, K, &d8);
    if (!q8)
        return false;
    float* gate = static_cast<float*>(ampere_out_pool().ensure((size_t)M * N * sizeof(float)));
    if (!gate)
        return false;
    ampere_quantize_launch(A, nullptr, 0.0f, q8, d8, M, K, stream);
    if (!ampere_launch_gemm<true>(q8, d8, W1, gate, M, K, N, stream))
        return false;
    return ampere_launch_gemm<true>(q8, d8, W3, out, M, K, N, stream, gate);
}

}  // namespace cuda
}  // namespace forge
