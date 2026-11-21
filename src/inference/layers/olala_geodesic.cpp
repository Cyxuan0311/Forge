#include "forge/inference/layers/olala_geodesic.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "cpu/common/thread_pool.h"
#include "forge/inference/tensor_device_utils.h"

#ifdef USE_CUDA
#include <cuda_runtime.h>
#include "forge/cuda_olala.h"
#endif

namespace forge {

TensorPtr olala_geodesic(const TensorPtr& x_in, const TensorPtr& g_in,
                         const TensorPtr& scale_in, const TensorPtr& bias_in, int il) {
#ifdef USE_CUDA
    if (x_in->device() == DeviceType::CUDA && g_in->device() == DeviceType::CUDA) {
        // scale/bias are 1-element scalars; read their value on host (scalars
        // are tiny, and the kernel takes them by value).
        float scale = 0.0f, bias = 0.0f;
        if (scale_in && scale_in->device()==DeviceType::CUDA)
            cudaMemcpy(&scale, scale_in->data(), 4, cudaMemcpyDeviceToHost);
        else if (scale_in) scale = static_cast<const float*>(scale_in->data())[0];
        if (bias_in && bias_in->device()==DeviceType::CUDA)
            cudaMemcpy(&bias, bias_in->data(), 4, cudaMemcpyDeviceToHost);
        else if (bias_in) bias = static_cast<const float*>(bias_in->data())[0];
        auto out = std::make_shared<Tensor>(DataType::FP32, x_in->shape(), DeviceType::CUDA);
        int rows = static_cast<int>(x_in->shape()[0]), dim = static_cast<int>(x_in->numel()/rows);
        cuda::launch_olala_geodesic((const float*)x_in->data(), (const float*)g_in->data(),
            scale, bias, il, (float*)out->data(), rows, dim);
        return out;
    }
#endif
    auto x = ensure_cpu(x_in), g = ensure_cpu(g_in);
    auto sc = ensure_cpu(scale_in), bi = ensure_cpu(bias_in);
    if (!x || !g || !sc || !bi) return nullptr;
    const int rows = static_cast<int>(x->shape()[0]);
    const int dim = static_cast<int>(x->shape()[1]);
    const float* xd = static_cast<const float*>(x->data());
    const float* gd = static_cast<const float*>(g->data());
    const float scale = static_cast<const float*>(sc->data())[0];
    const float bias = static_cast<const float*>(bi->data())[0];
    constexpr float kPi4 = 0.785398163f;
    const float il_div = 1.0f / static_cast<float>(il + 1);

    auto out = std::make_shared<Tensor>(DataType::FP32,
                                        std::vector<int64_t>{rows, dim}, DeviceType::CPU);
    float* od = static_cast<float*>(out->data());

    cpu::parallel_for(rows, [&](int r) {
        const float* xr = xd + (size_t)r * dim;
        const float* gr = gd + (size_t)r * dim;
        float* yr = od + (size_t)r * dim;
        double xx = 0.0, xg = 0.0;
        for (int i = 0; i < dim; ++i) { xx += (double)xr[i]*xr[i]; xg += (double)xr[i]*gr[i]; }
        const float x_norm_sq = std::max((float)xx, 1e-12f);
        const float proj_coeff = (float)(xg / xx);
        double tn2 = 0.0;
        for (int i = 0; i < dim; ++i) {
            float d = gr[i] - proj_coeff*xr[i];
            yr[i] = d;
            tn2 += (double)d*d;
        }
        const float tan_norm = std::max(std::sqrt((float)tn2), 1e-8f);
        const float R = std::sqrt(x_norm_sq);
        const float R_min = std::max(R, 1e-6f);
        float theta = std::min(tan_norm / R_min, kPi4);
        theta = std::min((theta*scale + bias) * il_div, kPi4);
        const float c = std::cos(theta);
        const float s = std::sin(theta) * R / tan_norm;
        for (int i = 0; i < dim; ++i)
            yr[i] = xr[i]*c + yr[i]*s;
    });
    return out;
}

}  // namespace forge
