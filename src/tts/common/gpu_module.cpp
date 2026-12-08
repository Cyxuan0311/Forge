#include "forge/tts/common/gpu_module.h"

#ifdef USE_CUDA
#    include <cuda_runtime.h>
#endif

namespace forge {
namespace tts {

GpuModule::~GpuModule() {
    release();
}

void GpuModule::release() {
#ifdef USE_CUDA
    for (auto& kv : bufs_) {
        if (kv.second.p)
            cudaFree(kv.second.p);
    }
#endif
    bufs_.clear();
    wdev_.clear();
}

float* GpuModule::buf(const std::string& name, size_t n) {
#ifdef USE_CUDA
    auto& b = bufs_[name];
    if (b.n < n) {
        if (b.p)
            cudaFree(b.p);
        b.p = nullptr;
        b.n = 0;
        if (cudaMalloc(&b.p, n * sizeof(float)) != cudaSuccess)
            return nullptr;
        b.n = n;
    }
    return b.p;
#else
    (void)name;
    (void)n;
    return nullptr;
#endif
}

const float* GpuModule::weight(const std::string& name) const {
    auto it = wdev_.find(name);
    return it == wdev_.end() ? nullptr : it->second;
}

bool GpuModule::upload_weights(const std::unordered_map<std::string, std::vector<float>>& w,
                               GpuGemm* gemm) {
#ifdef USE_CUDA
    gemm_ = gemm;
    if (!gemm_ || !gemm_->ready())
        return false;
    gemm_->register_all(w);
    for (const auto& kv : w)
        wdev_[kv.first] = gemm_->device_weight(kv.first);
    ok_ = !wdev_.empty();
    return ok_;
#else
    (void)w;
    (void)gemm;
    return false;
#endif
}

bool GpuModule::upload_weights(const std::unordered_map<std::string, std::vector<float>>& w,
                               const std::unordered_map<std::string, std::vector<float>>& extra,
                               GpuGemm* gemm) {
#ifdef USE_CUDA
    gemm_ = gemm;
    if (!gemm_ || !gemm_->ready())
        return false;
    gemm_->register_all(w);
    gemm_->register_all(extra);
    for (const auto& kv : w)
        wdev_[kv.first] = gemm_->device_weight(kv.first);
    for (const auto& kv : extra)
        wdev_[kv.first] = gemm_->device_weight(kv.first);
    ok_ = !wdev_.empty();
    return ok_;
#else
    (void)w;
    (void)extra;
    (void)gemm;
    return false;
#endif
}

}  // namespace tts
}  // namespace forge
