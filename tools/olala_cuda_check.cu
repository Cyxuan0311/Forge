// Numerical check for Olala CUDA kernels against CPU reference and golden dumps.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

#include <cuda_runtime.h>

#include "forge/cuda_olala.h"

static std::vector<float> read_dump(const char* path, int& ne0, int& ne1) {
    std::ifstream f(path, std::ios::binary);
    int32_t h[4]; f.read((char*)h, sizeof(h));
    ne0=h[0]; ne1=h[1];
    std::vector<float> v((size_t)ne0*ne1);
    f.read((char*)v.data(), v.size()*sizeof(float));
    return v;
}

int main() {
    int a,b;
    auto xin = read_dump("/tmp/ol_blocks/block_00_in.bin", a, b);      // residual
    auto gout = read_dump("/tmp/ol_geodump2/mixer_out_00.bin", a, b);   // mixer output g
    int rows=b, dim=a;
    float scale=1.546875f, bias=0.80078125f; int il=0;
    std::printf("geodesic rows=%d dim=%d\n", rows, dim);

    float *dx,*dg,*dout;
    cudaMalloc(&dx, xin.size()*sizeof(float));
    cudaMalloc(&dg, gout.size()*sizeof(float));
    cudaMalloc(&dout, xin.size()*sizeof(float));
    cudaMemcpy(dx, xin.data(), xin.size()*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dg, gout.data(), gout.size()*sizeof(float), cudaMemcpyHostToDevice);
    forge::cuda::launch_olala_geodesic(dx, dg, scale, bias, il, dout, rows, dim);
    cudaDeviceSynchronize();
    std::vector<float> out(xin.size());
    cudaMemcpy(out.data(), dout, out.size()*sizeof(float), cudaMemcpyDeviceToHost);

    // CPU reference on identical inputs
    std::vector<float> cpu(xin.size());
    const float PI4=0.785398163f;
    for (int r=0;r<rows;r++) {
        const float* x=xin.data()+(size_t)r*dim;
        const float* g=gout.data()+(size_t)r*dim;
        float* c=cpu.data()+(size_t)r*dim;
        double xx=0,xg=0;
        for(int i=0;i<dim;i++){xx+=(double)x[i]*x[i];xg+=(double)x[i]*g[i];}
        float xns=fmaxf((float)xx,1e-12f), pc=(float)(xg/xx);
        float tn2=0;
        for(int i=0;i<dim;i++){float d=g[i]-pc*x[i];c[i]=d;tn2+=d*d;}
        float tn=fmaxf(sqrtf(tn2),1e-8f), R=sqrtf(xns), Rm=fmaxf(R,1e-6f);
        float th=fminf(tn/Rm,PI4);
        th=fminf((th*scale+bias)/(float)(il+1),PI4);
        float cs=cosf(th), sn=sinf(th)*R/tn;
        for(int i=0;i<dim;i++) c[i]=x[i]*cs+c[i]*sn;
    }
    double sa=0,sb=0,sab=0;
    for(size_t i=0;i<out.size();i++){sa+=out[i]*out[i];sb+=cpu[i]*cpu[i];sab+=out[i]*cpu[i];}
    std::printf("CUDA vs CPU geodesic corr=%.6f\n", sab/std::sqrt(sa*sb));

    // golden
    int ga,gb;
    auto gold=read_dump("/tmp/ol_geodump/geo_00_out.bin",ga,gb);
    sa=0;sb=0;sab=0;
    for(size_t i=0;i<out.size();i++){sa+=out[i]*out[i];sb+=gold[i]*gold[i];sab+=out[i]*gold[i];}
    std::printf("CUDA vs golden corr=%.6f rms=%.6f/%.6f\n", sab/std::sqrt(sa*sb),
                std::sqrt(sa/out.size()), std::sqrt(sb/gold.size()));

    cudaFree(dx); cudaFree(dg); cudaFree(dout);
    return 0;
}
