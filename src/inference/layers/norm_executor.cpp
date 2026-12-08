#include "forge/inference/layers/norm_executor.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "cpu/common/thread_pool.h"
#include "forge/cuda_kernels.h"
#include "forge/operators.h"

namespace forge {

TensorPtr NormExecutor::apply(const TensorPtr& x, const TensorPtr& weight, const TensorPtr& bias,
                              NormType type, float eps) {
    if (type == NormType::LayerNorm) {
        return ops::layer_norm(x, weight, bias, eps);
    }
    return ops::rms_norm(x, weight, eps);
}

TensorPtr NormExecutor::apply_qk_norm(const TensorPtr& x, const TensorPtr& norm_weight,
                                      int num_heads, int head_dim, float eps, DeviceType dev) {
    int seq_len = static_cast<int>(x->shape()[0]);
    int rows = seq_len * num_heads;

    if (dev == DeviceType::CUDA && x->device() == DeviceType::CUDA) {
#ifdef USE_CUDA
        const float* w_ptr = nullptr;
        TensorPtr w_cuda_tmp;
        if (norm_weight->dtype() == DataType::FP32) {
            if (norm_weight->device() == DeviceType::CUDA) {
                w_ptr = static_cast<const float*>(norm_weight->data());
            } else {
                w_cuda_tmp = std::make_shared<Tensor>(DataType::FP32, norm_weight->shape(),
                                                      DeviceType::CUDA);
                w_cuda_tmp->copy_from(*norm_weight);
                w_ptr = static_cast<const float*>(w_cuda_tmp->data());
            }
        }
        if (w_ptr) {
            auto x_out = std::make_shared<Tensor>(DataType::FP32, x->shape(), DeviceType::CUDA);
            cuda::launch_rms_norm(static_cast<const float*>(x->data()), w_ptr,
                                  static_cast<float*>(x_out->data()), rows, head_dim, eps);
            return x_out;
        }
#endif
    }

    // CPU path
    auto x_cpu = x;
    if (x_cpu->device() != DeviceType::CPU) {
        x_cpu = std::make_shared<Tensor>(DataType::FP32, x->shape(), DeviceType::CPU);
        x_cpu->copy_from(*x);
    }

    // Create mutable copy for in-place norm
    auto result = std::make_shared<Tensor>(DataType::FP32, x_cpu->shape(), DeviceType::CPU);
    std::memcpy(result->data(), x_cpu->data(), result->nbytes());

    float* data = static_cast<float*>(result->data());
    std::vector<float> nw(head_dim);
    if (norm_weight->dtype() == DataType::FP32) {
        if (norm_weight->device() == DeviceType::CUDA) {
            auto tmp =
                std::make_shared<Tensor>(DataType::FP32, norm_weight->shape(), DeviceType::CPU);
            tmp->copy_from(*norm_weight);
            std::memcpy(nw.data(), tmp->data(), head_dim * sizeof(float));
        } else {
            std::memcpy(nw.data(), norm_weight->data(), head_dim * sizeof(float));
        }
    } else {
        std::fill(nw.begin(), nw.end(), 1.0f);
    }

    cpu::parallel_for2(seq_len, num_heads, [&](int s, int h) {
        float* head_ptr = data + s * num_heads * head_dim + h * head_dim;
        float norm_sq = 0.0f;
        for (int d = 0; d < head_dim; ++d)
            norm_sq += head_ptr[d] * head_ptr[d];
        float inv_rms = 1.0f / std::sqrt(norm_sq / head_dim + eps);
        for (int d = 0; d < head_dim; ++d)
            head_ptr[d] *= inv_rms * nw[d];
    });

    return result;
}

NormExecutor::QKNormResult NormExecutor::apply_qk_norm_pair(
    const TensorPtr& q, const TensorPtr& k, const TensorPtr& q_norm, const TensorPtr& k_norm,
    int num_q_heads, int num_kv_heads, int head_dim, float eps, DeviceType dev) {
    QKNormResult out;
    if (!q && !k)
        return out;
    if (!q) {
        out.k = apply_qk_norm(k, k_norm, num_kv_heads, head_dim, eps, dev);
        return out;
    }
    if (!k) {
        out.q = apply_qk_norm(q, q_norm, num_q_heads, head_dim, eps, dev);
        return out;
    }

#ifdef USE_CUDA
    if (dev == DeviceType::CUDA && q->device() == DeviceType::CUDA &&
        k->device() == DeviceType::CUDA) {
        out.q = apply_qk_norm(q, q_norm, num_q_heads, head_dim, eps, dev);
        out.k = apply_qk_norm(k, k_norm, num_kv_heads, head_dim, eps, dev);
        return out;
    }
#endif

    if (q->ndim() != 2 || k->ndim() != 2 ||
        q->shape()[1] != static_cast<int64_t>(num_q_heads) * head_dim ||
        k->shape()[1] != static_cast<int64_t>(num_kv_heads) * head_dim)
        throw std::runtime_error("apply_qk_norm_pair: unexpected q/k shape");

    auto copy_norm_weight = [&](const TensorPtr& nw, std::vector<float>& dst) {
        dst.assign(head_dim, 1.0f);
        if (!nw || nw->dtype() != DataType::FP32)
            return;
        const float* src = nullptr;
        TensorPtr tmp;
        if (nw->device() == DeviceType::CUDA) {
            tmp = std::make_shared<Tensor>(DataType::FP32, nw->shape(), DeviceType::CPU);
            tmp->copy_from(*nw);
            src = static_cast<const float*>(tmp->data());
        } else {
            src = static_cast<const float*>(nw->data());
        }
        std::memcpy(dst.data(), src, static_cast<size_t>(head_dim) * sizeof(float));
    };
    std::vector<float> qw, kw;
    copy_norm_weight(q_norm, qw);
    copy_norm_weight(k_norm, kw);

    TensorPtr q_cpu = q, k_cpu = k;
    if (q_cpu->device() != DeviceType::CPU) {
        q_cpu = std::make_shared<Tensor>(DataType::FP32, q->shape(), DeviceType::CPU);
        q_cpu->copy_from(*q);
    }
    if (k_cpu->device() != DeviceType::CPU) {
        k_cpu = std::make_shared<Tensor>(DataType::FP32, k->shape(), DeviceType::CPU);
        k_cpu->copy_from(*k);
    }

    out.q = std::make_shared<Tensor>(DataType::FP32, q_cpu->shape(), DeviceType::CPU);
    out.k = std::make_shared<Tensor>(DataType::FP32, k_cpu->shape(), DeviceType::CPU);
    std::memcpy(out.q->data(), q_cpu->data(), out.q->nbytes());
    std::memcpy(out.k->data(), k_cpu->data(), out.k->nbytes());

    float* qo = static_cast<float*>(out.q->data());
    float* ko = static_cast<float*>(out.k->data());
    const int seq_len = static_cast<int>(q->shape()[0]);
    const int total_heads = num_q_heads + num_kv_heads;
    cpu::parallel_for_chunks(seq_len * total_heads, 1, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const int s = r / total_heads;
            const int h = r % total_heads;
            const bool is_q = h < num_q_heads;
            float* head =
                is_q ? qo + (static_cast<size_t>(s) * num_q_heads + h) * head_dim
                     : ko + (static_cast<size_t>(s) * num_kv_heads + (h - num_q_heads)) * head_dim;
            const float* w = is_q ? qw.data() : kw.data();
            float norm_sq = 0.0f;
            for (int d = 0; d < head_dim; ++d)
                norm_sq += head[d] * head[d];
            const float inv_rms = 1.0f / std::sqrt(norm_sq / head_dim + eps);
            for (int d = 0; d < head_dim; ++d)
                head[d] *= inv_rms * w[d];
        }
    });
    return out;
}

}  // namespace forge
