// Standalone CUDA-event microbenchmark for the qwen35 PTQ1_0 decode/prefill
// hot paths. It calls the exact device launchers used by the engine with the
// real tensor shapes, bypassing PERF_SCOPE (whose SSM scopes double-count).
//
// Build: cmake --build build --target cuda-op-bench
// Run:   ./build/cuda-op-bench

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <vector>

#include <cuda_runtime.h>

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

float time_launch(const char* name, int reps, const std::function<void()>& fn) {
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    fn();  // warmup
    cudaDeviceSynchronize();
    float best = 1e30f;
    for (int i = 0; i < 3; ++i) {
        cudaEventRecord(t0, 0);
        for (int r = 0; r < reps; ++r) fn();
        cudaEventRecord(t1, 0);
        cudaEventSynchronize(t1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, t0, t1);
        best = std::min(best, ms / reps);
    }
    std::printf("  %-42s %8.3f ms\n", name, best);
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    return best;
}

}  // namespace

int main() {
    constexpr int K = 5120;
    constexpr int N_FFN = 17408;
    constexpr int N_HEAD = 248320;

    constexpr int num_v_heads = 48;
    constexpr int num_k_heads = 16;
    constexpr int head_dim = 128;
    constexpr int key_dim = num_k_heads * head_dim;   // 2048
    constexpr int value_dim = num_v_heads * head_dim; // 6144
    constexpr int conv_channels = 2 * key_dim + value_dim;
    constexpr int d_conv = 4;

    std::printf("PTQ1_0 CUDA op bench (RTX 4050 / %d SMs expected)\n", 0);

    auto* x1 = dev_floats(K);
    auto* x8 = dev_floats(8 * K);
    auto* x141 = dev_floats(141 * K);
    auto* y1 = dev_floats(N_FFN);
    auto* y8 = dev_floats(8 * N_FFN);
    auto* w_ffn = dev_bytes((size_t)N_FFN * K * 28 / 128);
    auto* w_head = dev_bytes((size_t)N_HEAD * K * 28 / 128);

    std::printf("\n[matmul_transB PTQ1_0]\n");
    time_launch("gemv decode M=1 N=17408 (FFN gate/up)", 20, [&] {
        forge::cuda::launch_gemv_ptq1_0(x1, w_ffn, y1, K, N_FFN, 0);
    });
    time_launch("batch gemv M=8 N=17408", 10, [&] {
        forge::cuda::launch_gemv_ptq1_0_batch(x8, w_ffn, y8, 8, K, N_FFN, 0);
    });
    time_launch("mmq M=8 N=17408", 10, [&] {
        forge::cuda::launch_mmq_ptq1_0(x8, w_ffn, y8, 8, K, N_FFN, 0);
    });
    time_launch("mmq M=141 N=17408", 5, [&] {
        forge::cuda::launch_mmq_ptq1_0(x141, w_ffn, y8, 141, K, N_FFN, 0);
    });
    auto* y_head = dev_floats(N_HEAD);
    time_launch("output head gemv M=1 N=248320", 10, [&] {
        forge::cuda::launch_gemv_ptq1_0(x1, w_head, y_head, K, N_HEAD, 0);
    });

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
        forge::cuda::launch_ssm_preprocess(alpha, beta, dt_bias, ssm_a, gate, beta_out,
                                           1, num_v_heads, 0);
    });
    time_launch("ssm/conv1d", 100, [&] {
        forge::cuda::launch_ssm_conv1d(qkv, conv_w, conv_state, conv_out,
                                       1, conv_channels, d_conv, 0);
    });
    time_launch("ssm/silu_split", 100, [&] {
        forge::cuda::launch_ssm_silu_split(conv_out, q_conv, k_conv, v_conv,
                                           1, key_dim, value_dim, 0);
    });
    time_launch("ssm/l2norm (q + k)", 100, [&] {
        forge::cuda::launch_ssm_per_head_l2norm(q_conv, 1, num_k_heads, head_dim, 1e-6f, 0);
        forge::cuda::launch_ssm_per_head_l2norm(k_conv, 1, num_k_heads, head_dim, 1e-6f, 0);
    });
    time_launch("ssm/gdn", 100, [&] {
        forge::cuda::launch_ssm_gated_delta_net(q_conv, k_conv, v_conv, gate, beta_out,
                                                ssm_state, dn_out, 1, head_dim, head_dim,
                                                num_k_heads, num_v_heads, 0);
    });
    auto* norm_w = dev_floats(head_dim);
    auto* z = dev_floats(value_dim);
    time_launch("ssm/gated_norm", 100, [&] {
        forge::cuda::launch_ssm_gated_norm(dn_out, z, norm_w, 1, head_dim, num_v_heads, 1e-6f, 0);
    });

    std::printf("\n[sampler]\n");
    int32_t* argmax = nullptr;
    cudaMalloc(&argmax, sizeof(int32_t));
    time_launch("argmax N=248320", 100, [&] {
        forge::cuda::launch_argmax(y_head, argmax, N_HEAD, 0);
    });

    std::printf("\nDone.\n");
    return 0;
}
