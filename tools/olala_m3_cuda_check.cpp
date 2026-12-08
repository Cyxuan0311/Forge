// Numerical check for Olala Mamba3-MIMO CUDA kernels.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

#include "forge/cuda_olala.h"

static std::vector<float> read_raw(const char* p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    size_t n = (size_t)f.tellg() / sizeof(float);
    f.seekg(0);
    std::vector<float> v(n);
    f.read((char*)v.data(), n * sizeof(float));
    return v;
}
static std::vector<float> read_dump(const char* p) {
    std::ifstream f(p, std::ios::binary);
    int32_t h[4];
    f.read((char*)h, sizeof(h));
    std::vector<float> v((size_t)h[0] * h[1] * h[2] * h[3]);
    f.read((char*)v.data(), v.size() * sizeof(float));
    return v;
}
static float* upload(const std::vector<float>& v) {
    float* d;
    cudaMalloc(&d, v.size() * sizeof(float));
    cudaMemcpy(d, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice);
    return d;
}

int main() {
    auto ps = read_raw("/tmp/ol_psd.bin"), pd = read_raw("/tmp/ol_pdd.bin");
    auto bn = read_raw("/tmp/ol_m3_ssm_b_norm_w.bin"), cn = read_raw("/tmp/ol_m3_ssm_c_norm_w.bin");
    auto bb = read_raw("/tmp/ol_m3_ssm_b_bias.bin"), cb = read_raw("/tmp/ol_m3_ssm_c_bias.bin");
    auto mx = read_raw("/tmp/ol_m3_ssm_mimo_x.bin"), mz = read_raw("/tmp/ol_m3_ssm_mimo_z.bin");
    auto mo = read_raw("/tmp/ol_m3_ssm_mimo_o.bin"), dtb = read_raw("/tmp/ol_m3_ssm_dt_bias.bin");
    auto ds = read_raw("/tmp/ol_m3_ssm_d.bin");
    auto gold = read_dump("/tmp/ol_dump2/m_00_06_kernel_out.bin");  // [L,H,Dv]
    const int L = 5, H = 48, R = 4, Dqk = 128, Dv = 64, A = 32;
    std::printf("sizes ps=%zu pd=%zu gold=%zu\n", ps.size(), pd.size(), gold.size());

    // device allocs
    float *dps = upload(ps), *dpd = upload(pd), *dbn = upload(bn), *dcn = upload(cn);
    float *dbb = upload(bb), *dcb = upload(cb), *dmx = upload(mx), *dmz = upload(mz),
          *dmo = upload(mo);
    float *ddtb = upload(dtb), *dds = upload(ds);
    float *dqf, *dkf, *dvf, *dwf, *dalpha, *dbeta, *dgamma, *dang, *dS, *dKst, *dVst, *dy;
    size_t qk_sz = (size_t)L * H * R * Dqk * sizeof(float),
           vw_sz = (size_t)L * H * R * Dv * sizeof(float);
    cudaMalloc(&dqf, qk_sz);
    cudaMalloc(&dkf, qk_sz);
    cudaMalloc(&dvf, vw_sz);
    cudaMalloc(&dwf, vw_sz);
    cudaMalloc(&dalpha, (size_t)L * H * sizeof(float));
    cudaMalloc(&dbeta, (size_t)L * H * sizeof(float));
    cudaMalloc(&dgamma, (size_t)L * H * sizeof(float));
    cudaMalloc(&dang, (size_t)L * H * A * sizeof(float));
    cudaMemset(dang, 0, (size_t)L * H * A * sizeof(float));
    cudaMalloc(&dS, (size_t)H * Dv * Dqk * sizeof(float));
    cudaMemset(dS, 0, (size_t)H * Dv * Dqk * sizeof(float));
    cudaMalloc(&dKst, (size_t)H * R * Dqk * sizeof(float));
    cudaMemset(dKst, 0, (size_t)H * R * Dqk * sizeof(float));
    cudaMalloc(&dVst, (size_t)H * R * Dv * sizeof(float));
    cudaMemset(dVst, 0, (size_t)H * R * Dv * sizeof(float));
    cudaMalloc(&dy, (size_t)L * Dv * H * sizeof(float));
    cudaMemset(dy, 0, (size_t)L * Dv * H * sizeof(float));

    forge::cuda::launch_olala_m3_prep(dps, dpd, dbn, dcn, dbb, dcb, dmx, dmz, dmo, ddtb, dds, dang,
                                      dqf, dkf, dvf, dwf, dalpha, dbeta, dgamma, L, H, R, Dqk, Dv,
                                      A, 1e-6f);
    forge::cuda::launch_olala_m3_sweep(dqf, dkf, dvf, dwf, dalpha, dbeta, dgamma, dds, dS, dKst,
                                       dVst, dy, L, H, R, Dqk, Dv);
    cudaDeviceSynchronize();
    auto dumpd = [&](float* d, size_t n, const char* f) {
        std::vector<float> h(n);
        cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost);
        FILE* fp = fopen(f, "wb");
        if (fp) {
            fwrite(h.data(), 4, n, fp);
            fclose(fp);
        }
    };
    dumpd(dalpha, (size_t)L * H, "/tmp/ol_m3cuda_alpha.bin");
    dumpd(dbeta, (size_t)L * H, "/tmp/ol_m3cuda_beta.bin");
    dumpd(dgamma, (size_t)L * H, "/tmp/ol_m3cuda_gamma.bin");
    dumpd(dqf, qk_sz / sizeof(float), "/tmp/ol_m3cuda_qf.bin");
    dumpd(dkf, qk_sz / sizeof(float), "/tmp/ol_m3cuda_kf.bin");
    dumpd(dang, (size_t)L * H * A, "/tmp/ol_m3cuda_ang.bin");
    dumpd(dvf, vw_sz / sizeof(float), "/tmp/ol_m3cuda_vf.bin");
    dumpd(dwf, vw_sz / sizeof(float), "/tmp/ol_m3cuda_wf.bin");
    std::vector<float> y(gold.size());
    cudaMemcpy(y.data(), dy, y.size() * sizeof(float), cudaMemcpyDeviceToHost);
    // y layout [L,Dv,H]; gold [L,H,Dv]
    double s1 = 0, s2 = 0, s12 = 0;
    for (int t = 0; t < L; t++)
        for (int h = 0; h < H; h++)
            for (int p = 0; p < Dv; p++) {
                float a = y[((size_t)t * Dv + p) * H + h];
                float b = gold[((size_t)t * H + h) * Dv + p];
                s1 += a * a;
                s2 += b * b;
                s12 += a * b;
            }
    std::printf("Mamba3 CUDA vs golden corr=%.6f rms=%.6f/%.6f\n", s12 / std::sqrt(s1 * s2),
                std::sqrt(s1 / y.size()), std::sqrt(s2 / gold.size()));
    return 0;
}
