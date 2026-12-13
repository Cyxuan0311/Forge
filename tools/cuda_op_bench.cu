// Standalone CUDA-event microbenchmark for the qwen35 PTQ1_0 decode/prefill
// hot paths. It calls the exact device launchers used by the engine with the
// real tensor shapes, bypassing PERF_SCOPE (whose SSM scopes double-count).
//
// Build: cmake --build build --target cuda-op-bench
// Run:   ./build/cuda-op-bench

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

#include "forge/cuda_kernels.h"

namespace {

float* dev_floats(size_t n) {
    float* p = nullptr;
    cudaMalloc(&p, n * sizeof(float));
    std::vector<float> h(n);
    uint32_t s = 0x12345678u;
    for (auto& v : h) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        v = static_cast<float>(static_cast<int32_t>(s)) / 2147483648.0f;
    }
    cudaMemcpy(p, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice);
    return p;
}

uint8_t* dev_bytes(size_t n) {
    uint8_t* p = nullptr;
    cudaMalloc(&p, n);
    std::vector<uint8_t> h(n);
    uint32_t s = 0x9e3779b9u;
    for (auto& v : h) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        v = static_cast<uint8_t>(s >> 24);
    }
    cudaMemcpy(p, h.data(), h.size(), cudaMemcpyHostToDevice);
    return p;
}

float time_launch(const char* name, int reps, const std::function<void()>& fn, double bytes = 0.0) {
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    fn();  // warmup
    cudaDeviceSynchronize();
    float best = 1e30f;
    for (int i = 0; i < 3; ++i) {
        cudaEventRecord(t0, 0);
        for (int r = 0; r < reps; ++r)
            fn();
        cudaEventRecord(t1, 0);
        cudaEventSynchronize(t1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, t0, t1);
        best = std::min(best, ms / reps);
    }
    if (bytes > 0.0)
        std::printf("  %-42s %8.3f ms  %6.1f GB/s\n", name, best, bytes / (best * 1e-3) / 1e9);
    else
        std::printf("  %-42s %8.3f ms\n", name, best);
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    return best;
}

// ---------------------------------------------------------------------------
// Diagnostics: is the PTQ1_0 GEMV limited by memory or by trit-decode ALU?
//
// Both kernels below read exactly the PTQ1_0 weight bytes. `bench_stream_kernel`
// is the best-case memory ceiling (contiguous 16B per thread); `bench_raw_dot`
// mirrors the real decode kernel's 2-rows-per-warp / 28B-block access pattern
// but replaces the base-3 trit extraction with plain int adds. Comparing the
// three rates separates access-pattern cost from decode ALU cost.
// ---------------------------------------------------------------------------

__global__ void bench_stream_kernel(const uint4* __restrict__ w, size_t total_u4,
                                    unsigned* __restrict__ sink) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    uint4 acc = make_uint4(0u, 0u, 0u, 0u);
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total_u4; i += stride) {
        const uint4 v = w[i];
        acc.x ^= v.x;
        acc.y ^= v.y;
        acc.z ^= v.z;
        acc.w ^= v.w;
    }
    if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0xdeadbeefu)
        atomicAdd(sink, 1u);
}

__global__ void bench_raw_dot_kernel(const uint8_t* __restrict__ w, float* __restrict__ out, int K,
                                     int N) {
    constexpr int BLK_B = 28;
    constexpr int WARPS_PER_BLOCK = 8;
    constexpr int RPW = 2;
    const int num_wblocks = K / 128;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * WARPS_PER_BLOCK + warp) * RPW;
    if (n0 >= N)
        return;
    const int nr = (N - n0 < RPW) ? (N - n0) : RPW;
    const uint8_t* row0 = w + (size_t)n0 * num_wblocks * BLK_B;
    const uint8_t* row1 = row0 + (size_t)num_wblocks * BLK_B;
    int s0 = 0, s1 = 0;
    for (int bi = lane; bi < num_wblocks; bi += 32) {
        const int* p0 = reinterpret_cast<const int*>(row0 + bi * BLK_B);
        s0 += p0[0] + p0[1] + p0[2] + p0[3] + p0[4] + p0[5] + p0[6];
        if (nr > 1) {
            const int* p1 = reinterpret_cast<const int*>(row1 + bi * BLK_B);
            s1 += p1[0] + p1[1] + p1[2] + p1[3] + p1[4] + p1[5] + p1[6];
        }
    }
    s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 16);
    s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 8);
    s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 4);
    s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 2);
    s0 += __shfl_down_sync(0xFFFFFFFFu, s0, 1);
    if (lane == 0)
        out[n0] = (float)s0;
    if (nr > 1) {
        s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 16);
        s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 8);
        s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 4);
        s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 2);
        s1 += __shfl_down_sync(0xFFFFFFFFu, s1, 1);
        if (lane == 0)
            out[n0 + 1] = (float)s1;
    }
}

}  // namespace

int main() {
    constexpr int K = 5120;
    constexpr int N_FFN = 17408;
    constexpr int N_HEAD = 248320;

    constexpr int num_v_heads = 48;
    constexpr int num_k_heads = 16;
    constexpr int head_dim = 128;
    constexpr int key_dim = num_k_heads * head_dim;    // 2048
    constexpr int value_dim = num_v_heads * head_dim;  // 6144
    constexpr int conv_channels = 2 * key_dim + value_dim;
    constexpr int d_conv = 4;

    std::printf("PTQ1_0 CUDA op bench (RTX 4050 / %d SMs expected)\n", 0);

    // Optional VRAM ballast: the 27B model runs at 5893/6141 MiB, and near-full
    // VRAM may make the driver migrate pages. Fill the same amount here to see
    // whether the GEMV rates measured below survive that occupancy.
    {
        const char* e = std::getenv("FORGE_BENCH_FILL_MB");
        if (e && e[0]) {
            size_t mb = static_cast<size_t>(std::atoll(e));
            void* ballast = nullptr;
            if (cudaMalloc(&ballast, mb << 20) == cudaSuccess) {
                cudaMemset(ballast, 0, mb << 20);
                std::printf("[fill] reserved %zu MB ballast\n", mb);
            } else {
                std::printf("[fill] cudaMalloc %zu MB FAILED (out of memory)\n", mb);
            }
        }
    }

    auto* x1 = dev_floats(K);
    auto* x8 = dev_floats(8 * K);
    auto* x141 = dev_floats(141 * K);
    auto* y1 = dev_floats(N_FFN);
    auto* y8 = dev_floats(8 * N_FFN);
    auto* w_ffn = dev_bytes((size_t)N_FFN * K * 28 / 128);
    auto* w_head = dev_bytes((size_t)N_HEAD * K * 28 / 128);

    std::printf("\n[matmul_transB PTQ1_0]\n");
    time_launch(
        "gemv decode M=1 N=17408 (FFN gate/up)", 20,
        [&] { forge::cuda::launch_gemv_ptq1_0(x1, w_ffn, y1, K, N_FFN, 0); },
        (double)N_FFN * K * 28 / 128);
    time_launch("batch gemv M=8 N=17408", 10,
                [&] { forge::cuda::launch_gemv_ptq1_0_batch(x8, w_ffn, y8, 8, K, N_FFN, 0); });
    time_launch("mmq M=8 N=17408", 10,
                [&] { forge::cuda::launch_mmq_ptq1_0(x8, w_ffn, y8, 8, K, N_FFN, 0); });
    time_launch("mmq M=141 N=17408", 5,
                [&] { forge::cuda::launch_mmq_ptq1_0(x141, w_ffn, y8, 141, K, N_FFN, 0); });
    auto* y_head = dev_floats(N_HEAD);
    time_launch(
        "output head gemv M=1 N=248320", 10,
        [&] { forge::cuda::launch_gemv_ptq1_0(x1, w_head, y_head, K, N_HEAD, 0); },
        (double)N_HEAD * K * 28 / 128);

    // FFN up (gate+up) is the largest single weight read per layer. Compare the
    // fused gate+up kernel against two back-to-back generic GEMVs on the real
    // shape, and report effective weight bandwidth.
    const double ffn_w_bytes = (double)N_FFN * K * 28 / 128;
    auto* w_up2 = dev_bytes((size_t)N_FFN * K * 28 / 128);
    auto* y_gate = dev_floats(N_FFN);
    auto* y_up = dev_floats(N_FFN);
    auto* y_fused = dev_floats(N_FFN);
    time_launch(
        "ffn_up_fused N=17408 (2 weights)", 20,
        [&] { forge::cuda::launch_ffn_up_fused_ptq1_0(x1, w_ffn, w_up2, y_fused, K, N_FFN, 0); },
        2.0 * ffn_w_bytes);
    time_launch(
        "2x gemv N=17408 (gate+up)", 20,
        [&] {
            forge::cuda::launch_gemv_ptq1_0(x1, w_ffn, y_gate, K, N_FFN, 0);
            forge::cuda::launch_gemv_ptq1_0(x1, w_up2, y_up, K, N_FFN, 0);
        },
        2.0 * ffn_w_bytes);

    // DRAM-scale variant: the N=17408 numbers above re-read a 19.5 MB weight
    // set that partly stays resident in L2, so they overstate sustained
    // bandwidth. At N=69632 the two gate/up weights are 156 MB and every rep
    // streams them from DRAM -- the rate the in-situ decode actually gets.
    {
        constexpr int N_BIG = 69632;
        const double big_w = (double)N_BIG * K * 28 / 128;
        auto* w_big_a = dev_bytes((size_t)N_BIG * K * 28 / 128);
        auto* w_big_b = dev_bytes((size_t)N_BIG * K * 28 / 128);
        auto* y_big = dev_floats(N_BIG);
        time_launch(
            "ffn_up_fused N=69632 (2x78MB, DRAM)", 8,
            [&] {
                forge::cuda::launch_ffn_up_fused_ptq1_0(x1, w_big_a, w_big_b, y_big, K, N_BIG, 0);
            },
            2.0 * big_w);
        time_launch(
            "gemv N=69632 (78MB, DRAM)", 8,
            [&] { forge::cuda::launch_gemv_ptq1_0(x1, w_big_a, y_big, K, N_BIG, 0); }, big_w);
        cudaFree(w_big_a);
        cudaFree(w_big_b);
        cudaFree(y_big);
    }

    // A/B: two-rows-per-warp decode GEMV, shared-staged vs direct-global loads.
    std::printf("\n[gemv A/B: smem-staged vs direct-global, RPW=2]\n");
    {
        constexpr int N_BIG = 69632;
        const double big_w = (double)N_BIG * K * 28 / 128;
        auto* wb = dev_bytes((size_t)N_BIG * K * 28 / 128);
        auto* yb2 = dev_floats(N_BIG);
        auto run = [&](const char* nm, int reps, const void* w, float* y, int n, double bytes) {
            setenv("FORGE_PTQ1_SMEM_STAGE", "1", 1);
            time_launch((std::string("smem   ") + nm).c_str(), reps,
                        [&] { forge::cuda::launch_gemv_ptq1_0(x1, w, y, K, n, 0); }, bytes);
            unsetenv("FORGE_PTQ1_SMEM_STAGE");
            time_launch((std::string("direct ") + nm).c_str(), reps,
                        [&] { forge::cuda::launch_gemv_ptq1_0(x1, w, y, K, n, 0); }, bytes);
        };
        run("N=17408", 20, w_ffn, y1, N_FFN, ffn_w_bytes);
        run("N=69632 (DRAM)", 8, wb, yb2, N_BIG, big_w);
        run("head N=248320", 10, w_head, y_head, N_HEAD, (double)N_HEAD * K * 28 / 128);
        cudaFree(wb);
        cudaFree(yb2);
    }

    // Memory ceiling vs trit-decode ALU, at DRAM scale (78 MB weight stream).
    std::printf("\n[PTQ1_0 GEMV: memory ceiling vs trit-decode ALU, N=69632]\n");
    {
        constexpr int N_BIG = 69632;
        const double big_w = (double)N_BIG * K * 28 / 128;
        auto* wb = dev_bytes((size_t)N_BIG * K * 28 / 128);
        auto* yb2 = dev_floats(N_BIG);
        unsigned* sink = nullptr;
        cudaMalloc(&sink, sizeof(unsigned));
        cudaMemset(sink, 0, sizeof(unsigned));
        time_launch(
            "stream uint4 (contiguous)", 8,
            [&] {
                bench_stream_kernel<<<1024, 256, 0, 0>>>(reinterpret_cast<const uint4*>(wb),
                                                         (size_t)N_BIG * K * 28 / 128 / 16, sink);
            },
            big_w);
        time_launch(
            "raw dot (same pattern, no trits)", 8,
            [&] {
                bench_raw_dot_kernel<<<(N_BIG + 8 * 2 - 1) / (8 * 2), 256, 0, 0>>>(wb, yb2, K,
                                                                                   N_BIG);
            },
            big_w);
        time_launch(
            "real gemv (trit decode)", 8,
            [&] { forge::cuda::launch_gemv_ptq1_0(x1, wb, yb2, K, N_BIG, 0); }, big_w);
        cudaFree(sink);
        cudaFree(wb);
        cudaFree(yb2);
    }

    // Working-set scaling: identical kernel and access pattern, only the weight
    // footprint grows. In-situ decode streams ~5.98 GB of PTQ1_0 weights per
    // token at ~26 GB/s while every isolated case above (<= 156 MB) reaches
    // >100 GB/s. If the rate collapses as the footprint grows past L2/TLB reach,
    // the in-situ gap is a working-set property of the machine, not something a
    // kernel change can recover.
    std::printf("\n[working-set scaling, K=5120, same kernel]\n");
    {
        const size_t ws_bytes = (size_t)5000 << 20;  // 5.0 GB
        const int bytes_per_row = K / 128 * 28;      // 1120 B
        uint8_t* wws = nullptr;
        if (cudaMalloc(&wws, ws_bytes) == cudaSuccess) {
            cudaMemset(wws, 0x5A, ws_bytes);
            const int max_rows = static_cast<int>(ws_bytes / bytes_per_row);
            auto* yws = dev_floats(max_rows);
            for (double gb : {0.078, 0.5, 1.0, 2.0, 3.0, 4.0, 4.9}) {
                int n = static_cast<int>(gb * 1e9 / bytes_per_row);
                if (n > max_rows)
                    n = max_rows;
                char nm[80];
                std::snprintf(nm, sizeof(nm), "gemv ws=%.3f GB (N=%d)", gb, n);
                time_launch(
                    nm, 4, [&] { forge::cuda::launch_gemv_ptq1_0(x1, wws, yws, K, n, 0); },
                    static_cast<double>(n) * bytes_per_row);
            }
            cudaFree(yws);
            cudaFree(wws);
        } else {
            std::printf("  (cudaMalloc 5000 MB failed; skipping)\n");
            cudaGetLastError();
        }
    }

    // Per-call cost by output width: in-situ decode issues many small-N GEMVs
    // (qkv ~10k, gate ~6k, alpha/beta ~48). This shows how much is fixed cost.
    std::printf("\n[per-call cost by N, K=5120]\n");
    {
        for (int n : {48, 6144, 10240, 17408}) {
            auto* wn = dev_bytes((size_t)n * K * 28 / 128);
            auto* yn = dev_floats(n);
            char nm[64];
            std::snprintf(nm, sizeof(nm), "gemv N=%d", n);
            time_launch(
                nm, 50, [&] { forge::cuda::launch_gemv_ptq1_0(x1, wn, yn, K, n, 0); },
                (double)n * K * 28 / 128);
            cudaFree(wn);
            cudaFree(yn);
        }
    }

    // FFN down: same weight bytes, but K=17408 (136 blocks/row) instead of 40.
    constexpr int K_DOWN = N_FFN;  // 17408
    constexpr int N_DOWN = K;      // 5120
    auto* x_down = dev_floats(K_DOWN);
    auto* w_down = dev_bytes((size_t)N_DOWN * K_DOWN * 28 / 128);
    auto* y_down = dev_floats(N_DOWN);
    time_launch(
        "ffn_down gemv N=5120 K=17408", 20,
        [&] { forge::cuda::launch_gemv_ptq1_0(x_down, w_down, y_down, K_DOWN, N_DOWN, 0); },
        (double)N_DOWN * K_DOWN * 28 / 128);
    auto* resid = dev_floats(N_DOWN);
    auto* y_dn_fused = dev_floats(N_DOWN);
    time_launch(
        "ffn_down_fused N=5120 K=17408 (default)", 20,
        [&] {
            forge::cuda::launch_ffn_down_fused_ptq1_0(x_down, w_down, resid, y_dn_fused, K_DOWN,
                                                      N_DOWN, 0);
        },
        (double)N_DOWN * K_DOWN * 28 / 128);

    auto* y_down2 = dev_floats(N_DOWN);
    time_launch(
        "ffn_down generic+add N=5120 K=17408", 20,
        [&] {
            forge::cuda::launch_gemv_ptq1_0(x_down, w_down, y_down2, K_DOWN, N_DOWN, 0);
            forge::cuda::launch_add_inplace(y_down2, resid, N_DOWN, 0);
        },
        (double)N_DOWN * K_DOWN * 28 / 128);

    // Correctness: generic GEMV + residual must match the fused kernel. If the
    // generic path were skipping rows, its 2x bandwidth would be an illusion.
    {
        std::vector<float> h_gen(N_DOWN), h_fused(N_DOWN), h_res(N_DOWN);
        cudaMemcpy(h_gen.data(), y_down, N_DOWN * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_fused.data(), y_dn_fused, N_DOWN * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_res.data(), resid, N_DOWN * sizeof(float), cudaMemcpyDeviceToHost);
        double maxd = 0.0, maxa = 0.0, rel = 0.0;
        for (int i = 0; i < N_DOWN; ++i) {
            const double a = static_cast<double>(h_gen[i]) + h_res[i];
            const double d = std::fabs(a - h_fused[i]);
            if (d > maxd)
                maxd = d;
            maxa = std::max(maxa, std::fabs(a));
            rel = std::max(rel, std::fabs(a) > 1e-9 ? d / std::fabs(a) : 0.0);
        }
        std::printf("[parity] ffn_down generic+residual vs fused: max|diff| = %.3e  max|val| = %.3e  "
                    "max rel = %.3e\n",
                    maxd, maxa, rel);
    }

    // RPW/WPB sweep: the launcher reads the env on every call, so setenv is
    // enough to select a variant without restarting the process.
    // Force the fused kernel so the sweep is not masked by the generic default.
    ::setenv("FORGE_NO_PTQ1_DOWN_GENERIC", "1", 1);
    std::printf("\n[ffn_down_fused RPW/WPB sweep, N=5120 K=17408]\n");
    for (int rpw : {1, 2, 4, 8}) {
        for (int wpb : {4, 8, 16}) {
            char rp[8], wp[8], nm[64];
            std::snprintf(rp, sizeof(rp), "%d", rpw);
            std::snprintf(wp, sizeof(wp), "%d", wpb);
            ::setenv("FORGE_PTQ1_DOWN_RPW", rp, 1);
            ::setenv("FORGE_PTQ1_DOWN_WPB", wp, 1);
            std::snprintf(nm, sizeof(nm), "ffn_down rpw=%d wpb=%d", rpw, wpb);
            time_launch(
                nm, 20,
                [&] {
                    forge::cuda::launch_ffn_down_fused_ptq1_0(x_down, w_down, resid, y_dn_fused,
                                                              K_DOWN, N_DOWN, 0);
                },
                (double)N_DOWN * K_DOWN * 28 / 128);
        }
    }
    // The 19.5 MB weight above partly lives in L2. At model scale the same
    // kernel streams from DRAM, where the old comment measured ~26 GB/s. Sweep
    // a 512 MB weight set so the recommendation reflects in-situ decode.
    std::printf("\n[ffn_down_fused working-set sweep (rpw 1 vs 2, wpb=8)]\n");
    {
        const int row_bytes = K_DOWN / 128 * 28;  // 3808 B
        for (size_t mb : {size_t{512}, size_t{1024}, size_t{2048}}) {
            const size_t dram_bytes = mb << 20;
            const int n_dram = static_cast<int>(dram_bytes / row_bytes);
            uint8_t* w_dram = dev_bytes((size_t)n_dram * row_bytes);
            auto* resid_dram = dev_floats(n_dram);
            auto* y_dram = dev_floats(n_dram);
            {
                char nm[64];
                std::snprintf(nm, sizeof(nm), "ffn_down ws=%zuMB generic", mb);
                time_launch(
                    nm, 3,
                    [&] {
                        forge::cuda::launch_gemv_ptq1_0(x_down, w_dram, y_dram, K_DOWN, n_dram,
                                                         0);
                    },
                    (double)n_dram * row_bytes);
            }
            {
                char nm[64];
                std::snprintf(nm, sizeof(nm), "ffn_down ws=%zuMB generic+add", mb);
                time_launch(
                    nm, 3,
                    [&] {
                        forge::cuda::launch_gemv_ptq1_0(x_down, w_dram, y_dram, K_DOWN, n_dram,
                                                         0);
                        forge::cuda::launch_add_inplace(y_dram, resid_dram, n_dram, 0);
                    },
                    (double)n_dram * row_bytes + 2.0 * n_dram * sizeof(float));
            }
            for (int rpw : {1, 2}) {
                char rp[8], nm[64];
                std::snprintf(rp, sizeof(rp), "%d", rpw);
                ::setenv("FORGE_PTQ1_DOWN_RPW", rp, 1);
                ::setenv("FORGE_PTQ1_DOWN_WPB", "8", 1);
                std::snprintf(nm, sizeof(nm), "ffn_down ws=%zuMB rpw=%d", mb, rpw);
                time_launch(
                    nm, 3,
                    [&] {
                        forge::cuda::launch_ffn_down_fused_ptq1_0(
                            x_down, w_dram, resid_dram, y_dram, K_DOWN, n_dram, 0);
                    },
                    (double)n_dram * row_bytes);
            }
            cudaFree(w_dram);
            cudaFree(resid_dram);
            cudaFree(y_dram);
        }
    }
    ::unsetenv("FORGE_PTQ1_DOWN_RPW");
    ::unsetenv("FORGE_PTQ1_DOWN_WPB");
    ::unsetenv("FORGE_NO_PTQ1_DOWN_GENERIC");

    std::printf("\n[SSM kernels, seq_len=1]\n");
    auto* alpha = dev_floats(num_v_heads);
    auto* beta = dev_floats(num_v_heads);
    auto* dt_bias = dev_floats(num_v_heads);
    auto* ssm_a = dev_floats(num_v_heads);
    auto* gate = dev_floats(num_v_heads);
    auto* beta_out = dev_floats(num_v_heads);
    auto* qkv = dev_floats(conv_channels);
    auto* conv_w = dev_floats(conv_channels * d_conv);
    auto* conv_state = dev_floats((d_conv - 1) * conv_channels);
    auto* conv_out = dev_floats(conv_channels);
    auto* q_conv = dev_floats(key_dim);
    auto* k_conv = dev_floats(key_dim);
    auto* v_conv = dev_floats(value_dim);
    auto* ssm_state = dev_floats((size_t)num_v_heads * head_dim * head_dim);
    auto* dn_out = dev_floats(value_dim);

    time_launch("ssm/preprocess", 100, [&] {
        forge::cuda::launch_ssm_preprocess(alpha, beta, dt_bias, ssm_a, gate, beta_out, 1,
                                           num_v_heads, 0);
    });
    time_launch("ssm/conv1d", 100, [&] {
        forge::cuda::launch_ssm_conv1d(qkv, conv_w, conv_state, conv_out, 1, conv_channels, d_conv,
                                       0);
    });
    time_launch("ssm/silu_split", 100, [&] {
        forge::cuda::launch_ssm_silu_split(conv_out, q_conv, k_conv, v_conv, 1, key_dim, value_dim,
                                           0);
    });
    time_launch("ssm/l2norm (q + k)", 100, [&] {
        forge::cuda::launch_ssm_per_head_l2norm(q_conv, 1, num_k_heads, head_dim, 1e-6f, 0);
        forge::cuda::launch_ssm_per_head_l2norm(k_conv, 1, num_k_heads, head_dim, 1e-6f, 0);
    });
    time_launch("ssm/gdn", 100, [&] {
        forge::cuda::launch_ssm_gated_delta_net(q_conv, k_conv, v_conv, gate, beta_out, ssm_state,
                                                dn_out, 1, head_dim, head_dim, num_k_heads,
                                                num_v_heads, 0);
    });
    // Same kernel but with the prefill token count. The 3 MB state stays hot
    // across the 81 steps, isolating the pure recurrence cost from the DRAM /
    // host-memory state traffic that dominates in-situ prefill.
    {
        constexpr int SL = 81;
        auto* q81 = dev_floats((size_t)key_dim * SL);
        auto* k81 = dev_floats((size_t)key_dim * SL);
        auto* v81 = dev_floats((size_t)value_dim * SL);
        auto* gate81 = dev_floats((size_t)num_v_heads * SL);
        auto* beta81 = dev_floats((size_t)num_v_heads * SL);
        auto* dn81 = dev_floats((size_t)value_dim * SL);
        time_launch(
            "ssm/gdn seq=81 (1 layer)", 5,
            [&] {
                forge::cuda::launch_ssm_gated_delta_net(q81, k81, v81, gate81, beta81, ssm_state,
                                                        dn81, SL, head_dim, head_dim, num_k_heads,
                                                        num_v_heads, 0);
            },
            (double)num_v_heads * head_dim * head_dim * sizeof(float) * 4.0 * SL);
        cudaFree(q81);
        cudaFree(k81);
        cudaFree(v81);
        cudaFree(gate81);
        cudaFree(beta81);
        cudaFree(dn81);
    }

    // In-situ, the 48 linear layers' states (48 x 3 MB = 144 MB) are evicted
    // between tokens, so the recurrence streams from DRAM. The single
    // L2-resident state above hides that (0.04 ms vs 2.2 ms in-situ), so cycle
    // through all 48 layer states to reproduce the decode reality.
    {
        constexpr int kLayers = 48;
        const size_t per_layer = (size_t)num_v_heads * head_dim * head_dim;
        auto* cold_states = dev_floats(per_layer * kLayers);
        int layer = 0;
        time_launch(
            "ssm/gdn cold (48 layer states)", kLayers,
            [&] {
                float* st = cold_states + per_layer * (layer++ % kLayers);
                forge::cuda::launch_ssm_gated_delta_net(q_conv, k_conv, v_conv, gate, beta_out, st,
                                                        dn_out, 1, head_dim, head_dim, num_k_heads,
                                                        num_v_heads, 0);
            },
            // 2 decay/update passes read+write S, 2 dot passes read it: ~4x state.
            (double)per_layer * kLayers * sizeof(float) * 4.0 / kLayers);
        cudaFree(cold_states);
    }
    auto* norm_w = dev_floats(head_dim);
    auto* z = dev_floats(value_dim);
    time_launch("ssm/gated_norm", 100, [&] {
        forge::cuda::launch_ssm_gated_norm(dn_out, z, norm_w, 1, head_dim, num_v_heads, 1e-6f, 0);
    });

    // Numerical parity: the vectorized (default) and legacy scalar-load decode
    // kernels run the same dp4a dot with the same per-lane block order, so the
    // outputs must be bit-identical. Any drift means a mis-staged shared block.
    std::printf("\n[parity: vectorized vs legacy M=1 N=17408]\n");
    {
        // Random weight bytes put arbitrary fp16 bit patterns in the block
        // scale, so a plain comparison can be inf/nan on both sides. Patch every
        // block's fp16 scale to 1.0 to make the parity meaningful.
        const size_t wbytes = (size_t)N_FFN * K * 28 / 128;
        auto* wp = dev_bytes(wbytes);
        std::vector<uint8_t> h(wbytes);
        cudaMemcpy(h.data(), wp, wbytes, cudaMemcpyDeviceToHost);
        for (size_t off = 0; off + 28 <= wbytes; off += 28) {
            h[off + 26] = 0x00;
            h[off + 27] = 0x3C;  // __float2half(1.0f)
        }
        cudaMemcpy(wp, h.data(), wbytes, cudaMemcpyHostToDevice);
        auto* ya = dev_floats(N_FFN);
        auto* yb = dev_floats(N_FFN);
        unsetenv("FORGE_NO_PTQ1_VECLOAD");
        forge::cuda::launch_gemv_ptq1_0(x1, wp, ya, K, N_FFN, 0);
        setenv("FORGE_NO_PTQ1_VECLOAD", "1", 1);
        forge::cuda::launch_gemv_ptq1_0(x1, wp, yb, K, N_FFN, 0);
        unsetenv("FORGE_NO_PTQ1_VECLOAD");
        cudaDeviceSynchronize();
        std::vector<float> ha(N_FFN), hb(N_FFN);
        cudaMemcpy(ha.data(), ya, N_FFN * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(hb.data(), yb, N_FFN * sizeof(float), cudaMemcpyDeviceToHost);
        double maxd = 0.0;
        for (int i = 0; i < N_FFN; ++i)
            maxd = std::max(maxd, static_cast<double>(std::fabs(ha[i] - hb[i])));
        std::printf("  max |vec - legacy| = %.3e  (%s)\n", maxd,
                    maxd == 0.0 ? "bit-identical" : "MISMATCH");
        cudaFree(wp);
        cudaFree(ya);
        cudaFree(yb);
    }

    // Decode-attention scaling: the FP32 GQA decode kernel for head_dim=256
    // keeps local_acc[256] per thread (large-online variant). Confirm whether
    // its cost grows with kv_len (register spill -> local-memory traffic).
    std::printf("\n[decode-attn scaling: hd=256 H=24 KVH=4]\n");
    {
        const int H = 24, KVH = 4, HD = 256;
        auto* Qa = dev_floats(static_cast<size_t>(H) * HD);
        auto* Oa = dev_floats(static_cast<size_t>(H) * HD);
        for (int len : {16, 128, 512, 1024}) {
            auto* Ka = dev_floats(static_cast<size_t>(len) * KVH * HD);
            auto* Va = dev_floats(static_cast<size_t>(len) * KVH * HD);
            char nm[64];
            std::snprintf(nm, sizeof(nm), "decode kv_len=%d", len);
            time_launch(nm, 200, [&] {
                forge::cuda::launch_flash_attention_gqa_decode(
                    Qa, Ka, Va, Oa, len, H, KVH, HD, static_cast<const float*>(nullptr), 0,
                    static_cast<const int64_t*>(nullptr), static_cast<const float*>(nullptr));
            });
            cudaFree(Ka);
            cudaFree(Va);
        }
        cudaFree(Qa);
        cudaFree(Oa);
    }

    std::printf("\n[sampler]\n");
    int32_t* argmax = nullptr;
    cudaMalloc(&argmax, sizeof(int32_t));
    time_launch("argmax N=248320", 100,
                [&] { forge::cuda::launch_argmax(y_head, argmax, N_HEAD, 0); });

    std::printf("\nDone.\n");
    return 0;
}
