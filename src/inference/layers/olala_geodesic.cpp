#include "forge/inference/layers/olala_geodesic.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <vector>

#include "cpu/common/thread_pool.h"
#include "forge/inference/tensor_device_utils.h"

#ifdef USE_CUDA
#    include <cuda_runtime.h>

#    include "forge/cuda_olala.h"
#endif

namespace forge {

TensorPtr olala_geodesic(const TensorPtr& x_in, const TensorPtr& g_in, const TensorPtr& scale_in,
                         const TensorPtr& bias_in, int il) {
#ifdef USE_CUDA
    if (x_in->device() == DeviceType::CUDA && g_in->device() == DeviceType::CUDA) {
        // Scale/bias are immutable 1-element weights. Read each once and cache
        // by data pointer: doing a D2H copy here on every layer/token forces a
        // full device sync (2 per geodesic x 72 geodesics/token).
        static std::unordered_map<const void*, float> scalar_cache;
        auto cached_scalar = [&](const TensorPtr& t) -> float {
            if (!t)
                return 0.0f;
            const void* key = t->data();
            auto it = scalar_cache.find(key);
            if (it != scalar_cache.end())
                return it->second;
            float v = 0.0f;
            if (t->device() == DeviceType::CUDA)
                cudaMemcpy(&v, key, 4, cudaMemcpyDeviceToHost);
            else
                v = static_cast<const float*>(key)[0];
            scalar_cache.emplace(key, v);
            return v;
        };
        const float scale = cached_scalar(scale_in);
        const float bias = cached_scalar(bias_in);
        auto out = std::make_shared<Tensor>(DataType::FP32, x_in->shape(), DeviceType::CUDA);
        int rows = static_cast<int>(x_in->shape()[0]), dim = static_cast<int>(x_in->numel() / rows);
        cuda::launch_olala_geodesic((const float*)x_in->data(), (const float*)g_in->data(), scale,
                                    bias, il, (float*)out->data(), rows, dim);
        return out;
    }
#endif
    auto x = ensure_cpu(x_in), g = ensure_cpu(g_in);
    auto sc = ensure_cpu(scale_in), bi = ensure_cpu(bias_in);
    if (!x || !g || !sc || !bi)
        return nullptr;
    const int rows = static_cast<int>(x->shape()[0]);
    const int dim = static_cast<int>(x->shape()[1]);
    const float* xd = static_cast<const float*>(x->data());
    const float* gd = static_cast<const float*>(g->data());
    const float scale = static_cast<const float*>(sc->data())[0];
    const float bias = static_cast<const float*>(bi->data())[0];
    constexpr float kPi4 = 0.785398163f;
    const float il_div = 1.0f / static_cast<float>(il + 1);

    auto out =
        std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{rows, dim}, DeviceType::CPU);
    float* od = static_cast<float*>(out->data());

    cpu::parallel_for(rows, [&](int r) {
        const float* xr = xd + (size_t)r * dim;
        const float* gr = gd + (size_t)r * dim;
        float* yr = od + (size_t)r * dim;
        double xx = 0.0, xg = 0.0;
        for (int i = 0; i < dim; ++i) {
            xx += (double)xr[i] * xr[i];
            xg += (double)xr[i] * gr[i];
        }
        const float x_norm_sq = std::max((float)xx, 1e-12f);
        const float proj_coeff = (float)(xg / xx);
        double tn2 = 0.0;
        for (int i = 0; i < dim; ++i) {
            float d = gr[i] - proj_coeff * xr[i];
            yr[i] = d;
            tn2 += (double)d * d;
        }
        const float tan_norm = std::max(std::sqrt((float)tn2), 1e-8f);
        const float R = std::sqrt(x_norm_sq);
        const float R_min = std::max(R, 1e-6f);
        float theta = std::min(tan_norm / R_min, kPi4);
        theta = std::min((theta * scale + bias) * il_div, kPi4);
        const float c = std::cos(theta);
        const float s = std::sin(theta) * R / tan_norm;
        for (int i = 0; i < dim; ++i)
            yr[i] = xr[i] * c + yr[i] * s;
    });
    return out;
}

}  // namespace forge
