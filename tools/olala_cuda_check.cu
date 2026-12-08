// Focused numerical check for Olala softcap attention CUDA kernel.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

#include "forge/cuda_olala.h"

static std::vector<float> read_raw(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::fprintf(stderr, "cannot open %s\n", path);
        return {};
    }
    size_t n = (size_t)f.tellg() / sizeof(float);
    f.seekg(0);
    std::vector<float> v(n);
    f.read((char*)v.data(), (std::streamsize)(n * sizeof(float)));
    std::fprintf(stderr, "read %s: %zu floats\n", path, n);
    return v;
}
static std::vector<float> read_dump(const char* path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "cannot open %s\n", path);
        return {};
    }
    int32_t h[4];
    f.read((char*)h, sizeof(h));
    std::vector<float> v((size_t)h[0] * h[1] * h[2] * h[3]);
    f.read((char*)v.data(), (std::streamsize)(v.size() * sizeof(float)));
    std::fprintf(stderr, "read %s: hdr=[%d,%d,%d,%d] %zu floats\n", path, h[0], h[1], h[2], h[3],
                 v.size());
    return v;
}

int main() {
    auto Q = read_raw("/tmp/ol_q_scaled.bin");
    auto K = read_raw("/tmp/ol_k_normed.bin");
    auto V = read_raw("/tmp/ol_v_shifted.bin");
    auto gold = read_dump("/tmp/ol_attdump/v_04_06_attn_out.bin");
    const int qlen = 5, nh = 48, nkv = 12, hd = 128;
    if (Q.size() != (size_t)qlen * nh * hd || gold.size() != Q.size()) {
        std::fprintf(stderr, "size mismatch Q=%zu gold=%zu expected=%d\n", Q.size(), gold.size(),
                     qlen * nh * hd);
        return 1;
    }
    float *dQ, *dK, *dV, *dO;
    cudaMalloc(&dQ, Q.size() * sizeof(float));
    cudaMalloc(&dK, K.size() * sizeof(float));
    cudaMalloc(&dV, V.size() * sizeof(float));
    cudaMalloc(&dO, Q.size() * sizeof(float));
    cudaMemcpy(dQ, Q.data(), Q.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dK, K.data(), K.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dV, V.data(), V.size() * sizeof(float), cudaMemcpyHostToDevice);
    forge::cuda::launch_olala_softcap_attention(dQ, dK, dV, dO, qlen, qlen, nh, nkv, hd, 150.0f);
    cudaDeviceSynchronize();
    std::vector<float> o(Q.size());
    cudaMemcpy(o.data(), dO, o.size() * sizeof(float), cudaMemcpyDeviceToHost);
    {
        FILE* f = fopen("/tmp/ol_cuda_attn.bin", "wb");
        if (f) {
            fwrite(o.data(), 4, o.size(), f);
            fclose(f);
        }
    }
    double s1 = 0, s2 = 0, s12 = 0;
    for (size_t i = 0; i < o.size(); i++) {
        s1 += o[i] * o[i];
        s2 += gold[i] * gold[i];
        s12 += o[i] * gold[i];
    }
    std::printf("softcap attn CUDA seq vs golden corr=%.6f rms=%.6f/%.6f\n",
                s12 / std::sqrt(s1 * s2), std::sqrt(s1 / o.size()), std::sqrt(s2 / gold.size()));
    cudaFree(dQ);
    cudaFree(dK);
    cudaFree(dV);
    cudaFree(dO);
    return 0;
}
