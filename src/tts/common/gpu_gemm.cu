#include <cstring>

#include "forge/cuda_kernels.h"
#include "forge/tts/common/gpu_gemm.h"
#include "forge/tts/common/nn_utils.h"

#ifdef USE_CUDA
#    include <cublas_v2.h>
#    include <cuda_runtime.h>
#endif

namespace forge {
namespace tts {

#ifdef USE_CUDA

#endif  // USE_CUDA

GpuGemm::GpuGemm(bool enabled) : enabled_(enabled) {
#ifdef USE_CUDA
    if (!enabled_)
        return;
    if (cublasCreate(&handle_) != CUBLAS_STATUS_SUCCESS) {
        handle_ = nullptr;
        return;
    }
#endif
}

GpuGemm::GpuGemm(GpuGemm&& o) noexcept
    : handle_(o.handle_),
      weights_(std::move(o.weights_)),
      by_name_(std::move(o.by_name_)),
      xbuf_(o.xbuf_),
      ybuf_(o.ybuf_),
      bbuf_(o.bbuf_),
      pinned_y_(o.pinned_y_),
      enabled_(o.enabled_) {
    o.handle_ = nullptr;
    o.xbuf_ = o.ybuf_ = o.bbuf_ = o.pinned_y_ = {};
}
GpuGemm& GpuGemm::operator=(GpuGemm&& o) noexcept {
    if (this == &o)
        return *this;
#ifdef USE_CUDA
    for (auto& kv : weights_)
        if (kv.second.ptr)
            cudaFree(kv.second.ptr);
    if (xbuf_.ptr)
        cudaFree(xbuf_.ptr);
    if (ybuf_.ptr)
        cudaFree(ybuf_.ptr);
    if (bbuf_.ptr)
        cudaFree(bbuf_.ptr);
    if (pinned_y_.ptr)
        cudaFreeHost(pinned_y_.ptr);
    if (handle_)
        cublasDestroy(handle_);
#endif
    handle_ = o.handle_;
    weights_ = std::move(o.weights_);
    by_name_ = std::move(o.by_name_);
    xbuf_ = o.xbuf_;
    ybuf_ = o.ybuf_;
    bbuf_ = o.bbuf_;
    pinned_y_ = o.pinned_y_;
    enabled_ = o.enabled_;
    o.handle_ = nullptr;
    o.xbuf_ = o.ybuf_ = o.bbuf_ = o.pinned_y_ = {};
    return *this;
}

GpuGemm::~GpuGemm() {
#ifdef USE_CUDA
    std::lock_guard<std::mutex> lock(mu_);
    for (auto& kv : weights_)
        if (kv.second.ptr)
            cudaFree(kv.second.ptr);
    if (xbuf_.ptr)
        cudaFree(xbuf_.ptr);
    if (ybuf_.ptr)
        cudaFree(ybuf_.ptr);
    if (bbuf_.ptr)
        cudaFree(bbuf_.ptr);
    if (pinned_y_.ptr)
        cudaFreeHost(pinned_y_.ptr);
    if (handle_)
        cublasDestroy(handle_);
#endif
}

bool GpuGemm::ready() const {
#ifdef USE_CUDA
    return enabled_ && handle_ != nullptr;
#else
    (void)enabled_;
    return false;
#endif
}

const float* GpuGemm::ensure_uploaded_locked(const float* host, size_t count) {
#ifdef USE_CUDA
    if (!enabled_ || !handle_ || !host || count == 0)
        return nullptr;
    const size_t bytes = count * sizeof(float);
    auto it = weights_.find(host);
    if (it != weights_.end()) {
        // A previously-freed module's vector was reallocated at this address:
        // refresh the device data instead of keeping stale weights.
        if (it->second.bytes < bytes) {
            cudaFree(it->second.ptr);
            it->second.ptr = nullptr;
            if (cudaMalloc(&it->second.ptr, bytes) != cudaSuccess) {
                it->second.bytes = 0;
                return nullptr;
            }
            it->second.bytes = bytes;
        }
        if (cudaMemcpy(it->second.ptr, host, bytes, cudaMemcpyHostToDevice) != cudaSuccess)
            return nullptr;
        return static_cast<const float*>(it->second.ptr);
    }
    DevBuf buf;
    buf.bytes = bytes;
    if (cudaMalloc(&buf.ptr, buf.bytes) != cudaSuccess)
        return nullptr;
    if (cudaMemcpy(buf.ptr, host, buf.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(buf.ptr);
        return nullptr;
    }
    auto res = weights_.emplace(host, buf);
    return static_cast<const float*>(res.first->second.ptr);
#else
    (void)host;
    (void)count;
    return nullptr;
#endif
}

void GpuGemm::register_weight(const std::string& name, const std::vector<float>& host) {
#ifdef USE_CUDA
    if (host.empty())
        return;
    std::lock_guard<std::mutex> lock(mu_);
    if (ensure_uploaded_locked(host.data(), host.size()))
        by_name_[name] = host.data();
#else
    (void)name;
    (void)host;
#endif
}

const float* GpuGemm::upload_raw(const float* host, size_t count) {
#ifdef USE_CUDA
    std::lock_guard<std::mutex> lock(mu_);
    return ensure_uploaded_locked(host, count);
#else
    (void)host;
    (void)count;
    return nullptr;
#endif
}

void GpuGemm::register_all(const std::unordered_map<std::string, std::vector<float>>& w) {
    for (const auto& kv : w)
        register_weight(kv.first, kv.second);
}

const float* GpuGemm::device_weight(const std::string& name) const {
#ifdef USE_CUDA
    std::lock_guard<std::mutex> lock(mu_);
    auto it = by_name_.find(name);
    if (it == by_name_.end())
        return nullptr;
    auto wi = weights_.find(it->second);
    return wi == weights_.end() ? nullptr : static_cast<const float*>(wi->second.ptr);
#else
    (void)name;
    return nullptr;
#endif
}

const float* GpuGemm::upload(const std::string& name, const std::vector<float>& host) {
    register_weight(name, host);
    return device_weight(name);
}

void GpuGemm::linear(const float* x, int rows, int in, const float* W, const float* b, int out,
                     float* y) {
#ifdef USE_CUDA
    if (!enabled_ || !handle_) {
        ::forge::tts::linear_rows(x, rows, in, W, b, out, y);
        return;
    }
    std::lock_guard<std::mutex> lock(mu_);
    auto wi = weights_.find(W);
    if (wi == weights_.end()) {
        // Unregistered (e.g. a folded weight_norm tensor): upload on first use.
        DevBuf tmp;
        tmp.bytes = static_cast<size_t>(in) * out * sizeof(float);
        if (cudaMalloc(&tmp.ptr, tmp.bytes) != cudaSuccess ||
            cudaMemcpy(tmp.ptr, W, tmp.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            if (tmp.ptr)
                cudaFree(tmp.ptr);
            ::forge::tts::linear_rows(x, rows, in, W, b, out, y);
            return;
        }
        weights_.emplace(W, tmp);
        wi = weights_.find(W);
    }
    const float* dW = static_cast<const float*>(wi->second.ptr);

    const size_t xb = static_cast<size_t>(rows) * in * sizeof(float);
    const size_t yb = static_cast<size_t>(rows) * out * sizeof(float);
    if (xbuf_.bytes < xb) {
        if (xbuf_.ptr)
            cudaFree(xbuf_.ptr);
        cudaMalloc(&xbuf_.ptr, xb);
        xbuf_.bytes = xb;
    }
    if (ybuf_.bytes < yb) {
        if (ybuf_.ptr)
            cudaFree(ybuf_.ptr);
        cudaMalloc(&ybuf_.ptr, yb);
        ybuf_.bytes = yb;
    }
    float* dx = static_cast<float*>(xbuf_.ptr);
    float* dy = static_cast<float*>(ybuf_.ptr);
    cudaMemcpy(dx, x, xb, cudaMemcpyHostToDevice);

    const float alpha = 1.0f, beta = 0.0f;
    cublasSgemm(handle_, CUBLAS_OP_T, CUBLAS_OP_N, out, rows, in, &alpha, dW, in, dx, in, &beta, dy,
                out);

    if (b) {
        const float* db = nullptr;
        auto bi = weights_.find(b);
        if (bi != weights_.end()) {
            db = static_cast<const float*>(bi->second.ptr);
        } else {
            const size_t bb = static_cast<size_t>(out) * sizeof(float);
            if (bbuf_.bytes < bb) {
                if (bbuf_.ptr)
                    cudaFree(bbuf_.ptr);
                cudaMalloc(&bbuf_.ptr, bb);
                bbuf_.bytes = bb;
            }
            cudaMemcpy(bbuf_.ptr, b, bb, cudaMemcpyHostToDevice);
            db = static_cast<const float*>(bbuf_.ptr);
        }
        ::forge::cuda::launch_add_bias_rows_inplace(dy, db, rows, out, 0);
    }

    // Stage D2H through pinned memory: pageable transfers are ~10x slower.
    if (pinned_y_.bytes < yb) {
        if (pinned_y_.ptr)
            cudaFreeHost(pinned_y_.ptr);
        cudaHostAlloc(&pinned_y_.ptr, yb, cudaHostAllocDefault);
        pinned_y_.bytes = yb;
    }
    cudaMemcpy(pinned_y_.ptr, dy, yb, cudaMemcpyDeviceToHost);
    std::memcpy(y, pinned_y_.ptr, yb);
#else
    ::forge::tts::linear_rows(x, rows, in, W, b, out, y);
#endif
}

}  // namespace tts
}  // namespace forge
