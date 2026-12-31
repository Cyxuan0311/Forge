// Host launcher for the llama.cpp-style stream-k mul_mat_q Q8_0 kernel.
// Kept in its own translation unit (per-format), mirroring the mmq/
// header split: mmq_mma.cuh + mmq_quant_q8_1.cuh + mmq_format_q8_0.cuh + mmq_stream_k.cuh.

#include "mmq_stream_k.cuh"
#include "forge/cuda_kernels.h"
#include "../cuda_common.h"

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <cstring>

namespace forge {
namespace cuda {
namespace mmq {
namespace {

int sm_count() {
    static int nsm = [] {
        int v = 0;
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, 0);
        return v > 0 ? v : 1;
    }();
    return nsm;
}

bool ampere_ok() {
    static bool ok = [] {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0) != cudaSuccess)
            return false;
        return major >= 8;
    }();
    return ok;
}

template <int J>
size_t smem_bytes() {
    return (size_t)(MMQ_PAD(J * MMQ_TILE_Y_K, MMQ_NWARPS * MMQ_WARP_SIZE) +
                    MMQ_I * MMQ_SRAM_STRIDE) * sizeof(int);
}

template <int J>
bool set_smem_attr() {
    static bool done = false;
    if (!done) {
        if (cudaFuncSetAttribute(mul_mat_q_kernel<J>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int)smem_bytes<J>()) != cudaSuccess)
            return false;
        done = true;
    }
    return true;
}

template <int J>
bool set_smem_attr_fused() {
    static bool done = false;
    if (!done) {
        if (cudaFuncSetAttribute(mul_mat_q_kernel<J, true>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int)smem_bytes<J>()) != cudaSuccess)
            return false;
        done = true;
    }
    return true;
}

template <int J>
void run_kernel(const uint8_t* W, const void* y, float* C, float* tmp_fixup, int N, int M, int K,
                int stride_row_x, int stride_col_dst, int G, bool tiled, cudaStream_t stream) {
    if (!set_smem_attr<J>())
        return;
    constexpr int blocks_per_iter = MMQ_ITER_K / 32;
    const int ntiles = ((N + MMQ_I - 1) / MMQ_I) * ((M + J - 1) / J);
    const int total = ntiles * (K / 32);
    int effective_G = tiled ? ntiles
                            : (G < 1 ? 1
                                     : (G > total / blocks_per_iter + 1 ? total / blocks_per_iter + 1
                                                                       : G));
    if (effective_G < 1)
        effective_G = 1;
    mul_mat_q_kernel<J><<<effective_G, dim3(MMQ_WARP_SIZE, MMQ_NWARPS), smem_bytes<J>(), stream>>>(
        W, nullptr, reinterpret_cast<const int*>(y), C, tmp_fixup, N, M, K, stride_row_x,
        stride_col_dst, effective_G);
    // Tiled mode launches one block per full-K tile, so stream_k_bounds never
    // splits a tile across CTAs and no fixup kernel is needed (llama.cpp
    // launch_mul_mat_q: tiles_efficiency_percent >= 90 -> ntiles blocks).
    if (!tiled && effective_G > 1)
        mul_mat_q_fixup_kernel<J><<<dim3(effective_G, MMQ_I / MMQ_WARP_SIZE),
                                    dim3(MMQ_WARP_SIZE, 4), 0, stream>>>(
            C, tmp_fixup, N, M, K, stride_col_dst, effective_G);
}

CudaScratchPool& llama_q8_0_pool() {
    static thread_local CudaScratchPool pool;
    return pool;
}

template <int J>
void dispatch_j(const float* A, const uint8_t* W, float* C, int M, int K, int N, int G,
                bool tiled, cudaStream_t stream) {
    const int M_pad = ((M + J - 1) / J) * J;
    const int k_blocks = K / 32;
    const size_t y_bytes = (size_t)M_pad * (k_blocks / 4) * sizeof(block_q8_1_mmq);
    const size_t fixup_bytes = tiled ? 0 : (size_t)G * J * MMQ_I * sizeof(float);
    uint8_t* scratch = static_cast<uint8_t*>(llama_q8_0_pool().ensure(y_bytes + fixup_bytes));
    if (!scratch)
        return;
    void* y = scratch;
    float* tmp_fixup = tiled ? nullptr : reinterpret_cast<float*>(scratch + y_bytes);

    launch_quantize_mmq_q8_1_d4(A, y, K, M, M_pad, stream);
    run_kernel<J>(W, y, C, tmp_fixup, N, M, K, (K / 32) * (int)sizeof(block_q8_0), N, G, tiled,
                  stream);
}

// Fused gate+up+GLU (up * silu(gate)) for prefill: one activation quantize,
// one tiled MMQ launch (one block per full-K tile), no gate scratch and no
// separate silu kernel. Mirrors llama.cpp mul_mat_q<..., has_fusion>.
template <int J>
bool dispatch_fused_j(const float* A, const uint8_t* W_up, const uint8_t* W_gate, float* C, int M,
                      int K, int N, cudaStream_t stream) {
    if (!set_smem_attr_fused<J>())
        return false;
    const int M_pad = ((M + J - 1) / J) * J;
    const int k_blocks = K / 32;
    const size_t y_bytes = (size_t)M_pad * (k_blocks / 4) * sizeof(block_q8_1_mmq);
    uint8_t* scratch = static_cast<uint8_t*>(llama_q8_0_pool().ensure(y_bytes));
    if (!scratch)
        return false;
    void* y = scratch;
    const int ntx = (N + (MMQ_I / 2) - 1) / (MMQ_I / 2);
    const int nty = (M + J - 1) / J;
    const int ntiles = ntx * nty;
    launch_quantize_mmq_q8_1_d4(A, y, K, M, M_pad, stream);
    mul_mat_q_kernel<J, true><<<ntiles, dim3(MMQ_WARP_SIZE, MMQ_NWARPS), smem_bytes<J>(), stream>>>(
        W_up, W_gate, reinterpret_cast<const int*>(y), C, nullptr, N, M, K,
        (K / 32) * (int)sizeof(block_q8_0), N, ntiles);
    return true;
}

// Optional M (tokens) cap per Q8_0 stream-k GEMM launch. Disabled by default:
// splitting M into <=512 chunks does not reduce total weight re-reads (sum of
// ceil(len/J) over chunks >= ceil(M/J)) while adding activation-quantize and
// GEMM launches; measured ~3% slower at pp1024 (193 vs 188 ms). Per-chunk
// J_best (pick_j below) already removes the coarse-J padding without splitting.
// FORGE_MMQ_MCAP=<N> enables chunking for experimentation (0 disables).
int m_cap() {
    static int cap = [] {
        if (const char* e = std::getenv("FORGE_MMQ_MCAP")) {
            int v = std::atoi(e);
            return v > 0 ? v : 0;
        }
        return 0;
    }();
    return cap;
}

// Choose J in {8,16,...,128} mirroring llama.cpp ggml_cuda_mmq_get_J_best:
// minimize nty = ceil(M/J), since each (it, jt) tile reloads I x K_vram of
// weights (total weight traffic is proportional to nty). Strict '<' keeps the
// smallest J on ties, which reduces M_pad (MMA work) at equal weight traffic.
// FORGE_MMQ_JMODE=pad selects minimum M_pad for A/B (usually worse: smaller J
// increases nty and thus weight re-reads).
int pick_j(int M) {
    const char* mode = std::getenv("FORGE_MMQ_JMODE");
    if (mode && std::strcmp(mode, "legacy") == 0) {
        return M <= 8 ? 8 : M <= 16 ? 16 : M <= 32 ? 32 : M <= 48 ? 48
             : M <= 64 ? 64 : M <= 96 ? 96 : 128;
    }
    const bool min_pad = mode && std::strcmp(mode, "pad") == 0;
    int best_j = 128;
    int best_score = INT_MAX;
    for (int J = 8; J <= 128; J += 8) {
        const int nty = (M + J - 1) / J;
        const int score = min_pad ? nty * J : nty;
        if (score < best_score) {
            best_score = score;
            best_j = J;
            if (!min_pad && nty <= 1)
                break;
        }
    }
    return best_j;
}

void dispatch_j_dyn(const float* A, const uint8_t* W, float* C, int M, int K, int N, int G,
                    bool tiled, cudaStream_t stream) {
    switch (pick_j(M)) {
    case 8:   dispatch_j<8>(A, W, C, M, K, N, G, tiled, stream); break;
    case 16:  dispatch_j<16>(A, W, C, M, K, N, G, tiled, stream); break;
    case 24:  dispatch_j<24>(A, W, C, M, K, N, G, tiled, stream); break;
    case 32:  dispatch_j<32>(A, W, C, M, K, N, G, tiled, stream); break;
    case 40:  dispatch_j<40>(A, W, C, M, K, N, G, tiled, stream); break;
    case 48:  dispatch_j<48>(A, W, C, M, K, N, G, tiled, stream); break;
    case 56:  dispatch_j<56>(A, W, C, M, K, N, G, tiled, stream); break;
    case 64:  dispatch_j<64>(A, W, C, M, K, N, G, tiled, stream); break;
    case 72:  dispatch_j<72>(A, W, C, M, K, N, G, tiled, stream); break;
    case 80:  dispatch_j<80>(A, W, C, M, K, N, G, tiled, stream); break;
    case 88:  dispatch_j<88>(A, W, C, M, K, N, G, tiled, stream); break;
    case 96:  dispatch_j<96>(A, W, C, M, K, N, G, tiled, stream); break;
    case 104: dispatch_j<104>(A, W, C, M, K, N, G, tiled, stream); break;
    case 112: dispatch_j<112>(A, W, C, M, K, N, G, tiled, stream); break;
    case 120: dispatch_j<120>(A, W, C, M, K, N, G, tiled, stream); break;
    default:  dispatch_j<128>(A, W, C, M, K, N, G, tiled, stream); break;
    }
}

bool dispatch_fused_j_dyn(const float* A, const uint8_t* W_up, const uint8_t* W_gate, float* C,
                          int M, int K, int N, cudaStream_t stream) {
    switch (pick_j(M)) {
    case 8:   return dispatch_fused_j<8>(A, W_up, W_gate, C, M, K, N, stream);
    case 16:  return dispatch_fused_j<16>(A, W_up, W_gate, C, M, K, N, stream);
    case 24:  return dispatch_fused_j<24>(A, W_up, W_gate, C, M, K, N, stream);
    case 32:  return dispatch_fused_j<32>(A, W_up, W_gate, C, M, K, N, stream);
    case 40:  return dispatch_fused_j<40>(A, W_up, W_gate, C, M, K, N, stream);
    case 48:  return dispatch_fused_j<48>(A, W_up, W_gate, C, M, K, N, stream);
    case 56:  return dispatch_fused_j<56>(A, W_up, W_gate, C, M, K, N, stream);
    case 64:  return dispatch_fused_j<64>(A, W_up, W_gate, C, M, K, N, stream);
    case 72:  return dispatch_fused_j<72>(A, W_up, W_gate, C, M, K, N, stream);
    case 80:  return dispatch_fused_j<80>(A, W_up, W_gate, C, M, K, N, stream);
    case 88:  return dispatch_fused_j<88>(A, W_up, W_gate, C, M, K, N, stream);
    case 96:  return dispatch_fused_j<96>(A, W_up, W_gate, C, M, K, N, stream);
    case 104: return dispatch_fused_j<104>(A, W_up, W_gate, C, M, K, N, stream);
    case 112: return dispatch_fused_j<112>(A, W_up, W_gate, C, M, K, N, stream);
    case 120: return dispatch_fused_j<120>(A, W_up, W_gate, C, M, K, N, stream);
    default:  return dispatch_fused_j<128>(A, W_up, W_gate, C, M, K, N, stream);
    }
}

}  // namespace

bool supported(int K) {
    return ampere_ok() && K > 0 && K % MMQ_ITER_K == 0 &&
           std::getenv("FORGE_NO_LLAMA_MMQ") == nullptr;
}

struct GemmPlan {
    bool tiled;
    int G;
};

GemmPlan plan_gemm(int N, int M, int K, int J) {
    const int nsm = sm_count();
    const int ntx = (N + MMQ_I - 1) / MMQ_I;
    const int nty = (M + J - 1) / J;
    const int ntiles = ntx * nty;
    const int waves = (ntiles + nsm - 1) / nsm;
    const int efficiency = 100 * ntiles / (nsm * waves);

    // llama.cpp launch_mul_mat_q: when the tile grid fills SM waves at >=90%
    // efficiency, launch one block per tile and skip the stream-k fixup pass.
    GemmPlan p;
    p.tiled = efficiency >= 90 && std::getenv("FORGE_NO_MMQ_TILED") == nullptr;
    if (p.tiled) {
        p.G = ntiles;
    } else {
        constexpr int blocks_per_iter = MMQ_ITER_K / 32;
        const int total = ntiles * (K / 32);
        const int max_g = total / blocks_per_iter + 1;
        p.G = nsm < max_g ? nsm : max_g;
        if (p.G < 1)
            p.G = 1;
    }
    return p;
}

template <int J>
void dispatch_preq_j(const uint8_t* W, float* C, const void* y, float* tmp_fixup, int M, int K,
                     int N, int G, bool tiled, cudaStream_t stream) {
    run_kernel<J>(W, y, C, tmp_fixup, N, M, K, (K / 32) * (int)sizeof(block_q8_0), N, G, tiled,
                  stream);
}

void dispatch_preq_j_dyn(int J, const uint8_t* W, float* C, const void* y, float* tmp_fixup,
                         int M, int K, int N, int G, bool tiled, cudaStream_t stream) {
    switch (J) {
    case 8:   dispatch_preq_j<8>(W, C, y, tmp_fixup, M, K, N, G, tiled, stream); break;
    case 16:  dispatch_preq_j<16>(W, C, y, tmp_fixup, M, K, N, G, tiled, stream); break;
    case 24:  dispatch_preq_j<24>(W, C, y, tmp_fixup, M, K, N, G, tiled, stream); break;
    case 32:  dispatch_preq_j<32>(W, C, y, tmp_fixup, M, K, N, G, tiled, stream); break;
    case 40:  dispatch_preq_j<40>(W, C, y, tmp_fixup, M, K, N, G, tiled, stream); break;
    case 48:  dispatch_preq_j<48>(W, C, y, tmp_fixup, M, K, N, G, tiled, stream); break;
    case 56:  dispatch_preq_j<56>(W, C, y, tmp_fixup, M, K, N, G, tiled, stream); break;
    case 64:  dispatch_preq_j<64>(W, C, y, tmp_fixup, M, K, N, G, tiled, stream); break;
    case 72:  dispatch_preq_j<72>(W, C, y, tmp_fixup, M, K, N, G, tiled, stream); break;
    case 80:  dispatch_preq_j<80>(W, C, y, tmp_fixup, M, K, N, G, tiled, stream); break;
    case 88:  dispatch_preq_j<88>(W, C, y, tmp_fixup, M, K, N, G, tiled, stream); break;
    case 96:  dispatch_preq_j<96>(W, C, y, tmp_fixup, M, K, N, G, tiled, stream); break;
    case 104: dispatch_preq_j<104>(W, C, y, tmp_fixup, M, K, N, G, tiled, stream); break;
    case 112: dispatch_preq_j<112>(W, C, y, tmp_fixup, M, K, N, G, tiled, stream); break;
    case 120: dispatch_preq_j<120>(W, C, y, tmp_fixup, M, K, N, G, tiled, stream); break;
    default:  dispatch_preq_j<128>(W, C, y, tmp_fixup, M, K, N, G, tiled, stream); break;
    }
}

bool launch_qkv_impl(const float* A, const void* Wq, const void* Wk, const void* Wv, float* Cq,
                     float* Ck, float* Cv, int Nq, int Nk, int Nv, int M, int K,
                     cudaStream_t stream) {
    if (!supported(K) || M <= 0 || Nq <= 0 || Nk <= 0 || Nv <= 0)
        return false;
    if (m_cap() > 0)
        return false;  // chunked path handles splitting in the single-GEMM launcher
    const int J = pick_j(M);
    const int M_pad = ((M + J - 1) / J) * J;
    const int k_blocks = K / 32;
    const size_t y_bytes = (size_t)M_pad * (k_blocks / 4) * sizeof(block_q8_1_mmq);
    const GemmPlan pq = plan_gemm(Nq, M, K, J);
    const GemmPlan pk = plan_gemm(Nk, M, K, J);
    const GemmPlan pv = plan_gemm(Nv, M, K, J);
    size_t max_fixup = 0;
    if (!pq.tiled)
        max_fixup = std::max(max_fixup, (size_t)pq.G * J * MMQ_I * sizeof(float));
    if (!pk.tiled)
        max_fixup = std::max(max_fixup, (size_t)pk.G * J * MMQ_I * sizeof(float));
    if (!pv.tiled)
        max_fixup = std::max(max_fixup, (size_t)pv.G * J * MMQ_I * sizeof(float));
    uint8_t* scratch = static_cast<uint8_t*>(llama_q8_0_pool().ensure(y_bytes + max_fixup));
    if (!scratch)
        return false;
    void* y = scratch;
    float* tmp_fixup = max_fixup ? reinterpret_cast<float*>(scratch + y_bytes) : nullptr;
    // One activation quantization serves all three projections: the D4 layout
    // depends only on (M, K, M_pad) and J = pick_j(M), identical for Q/K/V.
    launch_quantize_mmq_q8_1_d4(A, y, K, M, M_pad, stream);
    // Same stream, sequential launches: reusing tmp_fixup across the three
    // GEMMs is safe (each GEMM's fixup kernel completes before the next starts).
    dispatch_preq_j_dyn(J, static_cast<const uint8_t*>(Wq), Cq, y, tmp_fixup, M, K, Nq, pq.G,
                        pq.tiled, stream);
    dispatch_preq_j_dyn(J, static_cast<const uint8_t*>(Wk), Ck, y, tmp_fixup, M, K, Nk, pk.G,
                        pk.tiled, stream);
    dispatch_preq_j_dyn(J, static_cast<const uint8_t*>(Wv), Cv, y, tmp_fixup, M, K, Nv, pv.G,
                        pv.tiled, stream);
    return true;
}

void launch_one(const float* A, const uint8_t* W, float* C, int M, int K, int N,
                cudaStream_t stream) {
    const int J = pick_j(M);
    const GemmPlan p = plan_gemm(N, M, K, J);
    dispatch_j_dyn(A, W, C, M, K, N, p.G, p.tiled, stream);
}

bool launch(const float* A, const void* W, float* C, int M, int K, int N, cudaStream_t stream) {
    if (!supported(K) || M <= 0 || N <= 0)
        return false;
    const int cap = m_cap();
    const int step = cap > 0 ? cap : M;
    const uint8_t* w = static_cast<const uint8_t*>(W);
    for (int off = 0; off < M; off += step) {
        const int len = std::min(step, M - off);
        // C has stride_col_dst = N (row-major [M, N]); A is [M, K].
        launch_one(A + (int64_t)off * K, w, C + (int64_t)off * N, len, K, N, stream);
    }
    return true;
}

}  // namespace mmq

bool launch_mmq_q8_0_llama(const float* A, const void* W, float* C, int M, int K, int N,
                           cudaStream_t stream) {
    return mmq::launch(A, W, C, M, K, N, stream);
}

bool launch_mmq_q8_0_llama_qkv(const float* A, const void* Wq, const void* Wk, const void* Wv,
                               float* Cq, float* Ck, float* Cv, int Nq, int Nk, int Nv, int M,
                               int K, cudaStream_t stream) {
    return mmq::launch_qkv_impl(A, Wq, Wk, Wv, Cq, Ck, Cv, Nq, Nk, Nv, M, K, stream);
}

bool launch_ffn_up_fused_q8_0_llama(const float* A, const void* W_gate, const void* W_up,
                                    float* out, int M, int K, int N, cudaStream_t stream) {
    if (std::getenv("FORGE_NO_Q8_FUSED_FFN_LLAMA"))
        return false;
    constexpr int I_dst = mmq::MMQ_I / 2;
    if (!mmq::supported(K) || M <= 1 || N <= 0 || (N % I_dst) != 0)
        return false;
    const uint8_t* wu = static_cast<const uint8_t*>(W_up);
    const uint8_t* wg = static_cast<const uint8_t*>(W_gate);
    const int nsm = mmq::sm_count();
    const int ntx = N / I_dst;
    const int cap = mmq::m_cap();
    const int step = cap > 0 ? cap : M;
    // Validate wave efficiency for every chunk before launching any, so a
    // rejected fused path leaves the caller's output untouched (it falls back
    // to the separate GEMMs).
    for (int off = 0; off < M; off += step) {
        const int len = std::min(step, M - off);
        const int J = mmq::pick_j(len);
        const int ntiles = ntx * ((len + J - 1) / J);
        const int waves = (ntiles + nsm - 1) / nsm;
        if (100 * ntiles / (nsm * waves) < 90)
            return false;
    }
    for (int off = 0; off < M; off += step) {
        const int len = std::min(step, M - off);
        // out is row-major [M, N]; A is [M, K].
        if (!mmq::dispatch_fused_j_dyn(A + (int64_t)off * K, wu, wg,
                                       out + (int64_t)off * N, len, K, N, stream))
            return false;
    }
    return true;
}

}  // namespace cuda
}  // namespace forge
