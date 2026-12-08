// BailingMoE3 depthwise causal conv1d kernel (internal CPU op).
// See conv.h for the state-layout convention.

#include "conv.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include "forge/inference/tensor_device_utils.h"
#include "forge/operator_conv.h"

namespace forge {
namespace ops {

namespace {

void require_fp32_cpu(const TensorPtr& t, const char* name) {
    if (!t || t->dtype() != DataType::FP32 || t->device() != DeviceType::CPU)
        throw std::runtime_error(std::string(name) + " must be a CPU FP32 tensor");
}

}  // namespace

TensorPtr load_conv_weight(const TensorPtr& w, int k_size, int dim) {
    auto cpu = ensure_cpu(w);
    const float* p = static_cast<const float*>(cpu->data());
    auto out = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{dim, k_size},
                                        DeviceType::CPU);
    float* o = static_cast<float*>(out->data());
    const auto& sh = cpu->shape();
    if (sh.size() == 3 && sh[1] == 1) {
        for (int i = 0; i < dim; ++i)
            for (int j = 0; j < k_size; ++j)
                o[i * k_size + j] = p[i * k_size + j];
    } else {
        std::memcpy(o, p, static_cast<size_t>(dim) * k_size * sizeof(float));
    }
    return out;
}

void conv1d_depthwise_silu(TensorPtr& x, const TensorPtr& weight, float* state, int seq_len,
                           int dim, int k_size) {
    auto xc = ensure_cpu(x);
    const float* w = static_cast<const float*>(ensure_cpu(weight)->data());
    float* d = static_cast<float*>(xc->data());
    const int state_len = k_size - 1;

    for (int s = 0; s < seq_len; ++s) {
        const float* xr = d + static_cast<int64_t>(s) * dim;
        for (int c = 0; c < dim; ++c) {
            // Capture the raw pre-conv projection BEFORE the SiLU overwrite
            // below: the state snapshot must store x_proj (llama.cpp snapshots
            // conv_x, whose tail is the raw projection), otherwise every token
            // after the first convolves SiLU'd history.
            const float raw = xr[c];
            float val = 0.0f;
            for (int k = 0; k < k_size; ++k) {
                float xv;
                if (k < state_len)
                    xv = state[static_cast<int64_t>(k) * dim + c];
                else
                    xv = raw;
                val += xv * w[static_cast<int64_t>(c) * k_size + k];
            }
            // SiLU(x) = x * sigmoid(x)
            val = val / (1.0f + std::exp(-val));
            d[static_cast<int64_t>(s) * dim + c] = val;

            for (int k = 0; k < state_len - 1; ++k)
                state[static_cast<int64_t>(k) * dim + c] =
                    state[static_cast<int64_t>(k + 1) * dim + c];
            state[static_cast<int64_t>(state_len - 1) * dim + c] = raw;
        }
    }
}

TensorPtr conv1d(const TensorPtr& x, const TensorPtr& w, const TensorPtr& b, int stride, int pad,
                 int dilation, int groups) {
    if (!x || !w || stride <= 0 || groups <= 0)
        throw std::runtime_error("ops::conv1d: invalid arguments");
    auto xc = ensure_cpu(x);
    auto wc = ensure_cpu(w);
    require_fp32_cpu(xc, "ops::conv1d/x");
    require_fp32_cpu(wc, "ops::conv1d/w");
    if (b) {
        auto bc = ensure_cpu(b);
        require_fp32_cpu(bc, "ops::conv1d/b");
    }
    if (xc->ndim() != 2 || wc->ndim() != 3)
        throw std::runtime_error("ops::conv1d: x must be [C_in,T_in], w [C_out,C_in/groups,K]");

    const int C_in = static_cast<int>(xc->shape()[0]);
    const int T_in = static_cast<int>(xc->shape()[1]);
    const int C_out = static_cast<int>(wc->shape()[0]);
    const int cin_g = static_cast<int>(wc->shape()[1]);
    const int K = static_cast<int>(wc->shape()[2]);
    if (C_in != cin_g * groups || K <= 0)
        throw std::runtime_error("ops::conv1d: weight shape inconsistent with groups");

    const int T_out = (T_in + 2 * pad - dilation * (K - 1) - 1) / stride + 1;
    if (T_out <= 0)
        throw std::runtime_error("ops::conv1d: non-positive output length");
    auto out = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{C_out, T_out},
                                        DeviceType::CPU);
    const float* xp = static_cast<const float*>(xc->data());
    const float* wp = static_cast<const float*>(wc->data());
    const float* bp = b ? static_cast<const float*>(ensure_cpu(b)->data()) : nullptr;
    float* op = static_cast<float*>(out->data());
    std::fill(op, op + static_cast<size_t>(C_out) * T_out, 0.0f);

    const int cout_g = C_out / groups;
    for (int g = 0; g < groups; ++g) {
        for (int oc = 0; oc < cout_g; ++oc) {
            const int ochan = g * cout_g + oc;
            const float* ow = wp + static_cast<size_t>(ochan) * cin_g * K;
            for (int ic = 0; ic < cin_g; ++ic) {
                const float* in = xp + static_cast<size_t>(g * cin_g + ic) * T_in;
                const float* kw = ow + static_cast<size_t>(ic) * K;
                for (int t = 0; t < T_out; ++t) {
                    const int t0 = t * stride - pad;
                    float s = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        const int ti = t0 + k * dilation;
                        if (ti >= 0 && ti < T_in)
                            s += kw[k] * in[ti];
                    }
                    op[static_cast<size_t>(ochan) * T_out + t] += s;
                }
            }
            if (bp) {
                for (int t = 0; t < T_out; ++t)
                    op[static_cast<size_t>(ochan) * T_out + t] += bp[ochan];
            }
        }
    }
    return out;
}

TensorPtr conv1d_transpose(const TensorPtr& x, const TensorPtr& w, const TensorPtr& b, int stride,
                           int pad, int output_pad, int dilation, int groups) {
    if (!x || !w || stride <= 0 || groups <= 0)
        throw std::runtime_error("ops::conv1d_transpose: invalid arguments");
    auto xc = ensure_cpu(x);
    auto wc = ensure_cpu(w);
    require_fp32_cpu(xc, "ops::conv1d_transpose/x");
    require_fp32_cpu(wc, "ops::conv1d_transpose/w");
    if (b) {
        auto bc = ensure_cpu(b);
        require_fp32_cpu(bc, "ops::conv1d_transpose/b");
    }
    if (xc->ndim() != 2 || wc->ndim() != 3)
        throw std::runtime_error(
            "ops::conv1d_transpose: x must be [C_in,T_in], w [C_in,C_out/groups,K]");

    const int C_in = static_cast<int>(xc->shape()[0]);
    const int T_in = static_cast<int>(xc->shape()[1]);
    const int w_cin = static_cast<int>(wc->shape()[0]);
    const int cout_g = static_cast<int>(wc->shape()[1]);
    const int K = static_cast<int>(wc->shape()[2]);
    const int C_out = cout_g * groups;
    if (C_in != w_cin || K <= 0)
        throw std::runtime_error("ops::conv1d_transpose: weight shape inconsistent with x");

    const int T_out = (T_in - 1) * stride - 2 * pad + dilation * (K - 1) + output_pad + 1;
    if (T_out <= 0)
        throw std::runtime_error("ops::conv1d_transpose: non-positive output length");
    auto out = std::make_shared<Tensor>(DataType::FP32, std::vector<int64_t>{C_out, T_out},
                                        DeviceType::CPU);
    const float* xp = static_cast<const float*>(xc->data());
    const float* wp = static_cast<const float*>(wc->data());
    const float* bp = b ? static_cast<const float*>(ensure_cpu(b)->data()) : nullptr;
    float* op = static_cast<float*>(out->data());
    std::fill(op, op + static_cast<size_t>(C_out) * T_out, 0.0f);

    for (int g = 0; g < groups; ++g) {
        for (int ic = 0; ic < C_in / groups; ++ic) {
            const int ichan = g * (C_in / groups) + ic;
            const float* in = xp + static_cast<size_t>(ichan) * T_in;
            for (int oc = 0; oc < cout_g; ++oc) {
                const int ochan = g * cout_g + oc;
                // PyTorch ConvTranspose1d weight layout: [C_in, C_out/groups, K]
                const float* kw = wp + (static_cast<size_t>(ichan) * cout_g + oc) * K;
                float* o = op + static_cast<size_t>(ochan) * T_out;
                for (int t = 0; t < T_in; ++t) {
                    for (int k = 0; k < K; ++k) {
                        const int ti = t * stride - pad + k * dilation;
                        if (ti >= 0 && ti < T_out)
                            o[ti] += in[t] * kw[k];
                    }
                }
            }
        }
    }
    if (bp) {
        for (int oc = 0; oc < C_out; ++oc)
            for (int t = 0; t < T_out; ++t)
                op[static_cast<size_t>(oc) * T_out + t] += bp[oc];
    }
    return out;
}

}  // namespace ops
}  // namespace forge
