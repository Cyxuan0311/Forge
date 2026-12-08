#include "forge/tts/common/nn_utils.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

#include "forge/gguf_model.h"
#include "forge/operator_activation.h"
#include "forge/operator_conv.h"
#include "forge/operator_elementwise.h"
#include "forge/operator_norm.h"
#include "forge/quant_traits.h"
#include "forge/tts/common/tensor_view.h"

namespace forge {
namespace tts {

namespace {

inline float half_to_float_shared(uint16_t h) {
    const uint32_t sign = (h >> 15) & 1;
    const uint32_t exp = (h >> 10) & 0x1f;
    const uint32_t mant = h & 0x3ff;
    float f;
    if (exp == 0)
        f = mant == 0 ? 0.0f : std::ldexp(static_cast<float>(mant), -24);
    else if (exp == 31)
        f = std::numeric_limits<float>::infinity();
    else
        f = std::ldexp(static_cast<float>(mant + 1024), static_cast<int>(exp) - 25);
    return sign ? -f : f;
}

}  // namespace

std::vector<float> load_weight_f32(const TensorPtr& t) {
    if (!t)
        return {};
    if (t->dtype() == DataType::FP32) {
        const float* p = static_cast<const float*>(t->data());
        return std::vector<float>(p, p + t->numel());
    }
    if (t->dtype() == DataType::FP16) {
        const uint16_t* p = static_cast<const uint16_t*>(t->data());
        std::vector<float> out(t->numel());
        for (size_t i = 0; i < out.size(); ++i)
            out[i] = half_to_float_shared(p[i]);
        return out;
    }
    if (t->dtype() == DataType::BF16) {
        // BF16 = top 16 bits of an FP32. Converting it through the FP16 path
        // produces garbage; reinterpret the bits directly instead.
        const uint16_t* p = static_cast<const uint16_t*>(t->data());
        std::vector<float> out(t->numel());
        for (size_t i = 0; i < out.size(); ++i) {
            uint32_t bits = static_cast<uint32_t>(p[i]) << 16;
            std::memcpy(&out[i], &bits, sizeof(float));
        }
        return out;
    }
    // All quantized types (Q8_0, Q5_K, Q6_K, ...): dequantize row by row.
    // The last tensor dimension is the row width in elements; K-quant
    // super-blocks (256 elements) divide it exactly for MoE expert tensors.
    auto deq = get_dequant_row_fn(t->dtype());
    if (!deq || t->shape().empty())
        return {};
    const int64_t in = t->shape()[t->shape().size() - 1];
    const int64_t out_n = t->numel() / in;
    const uint8_t* data = static_cast<const uint8_t*>(t->data());
    std::vector<float> result(static_cast<size_t>(in) * out_n);
    for (int64_t n = 0; n < out_n; ++n)
        deq(data, &result[static_cast<size_t>(n) * in], static_cast<int>(in), static_cast<int>(n));
    return result;
}

void linear_rows(const float* x, int rows, int in, const float* w, const float* b, int out,
                 float* y) {
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<size_t>(r) * in;
        float* yr = y + static_cast<size_t>(r) * out;
        for (int o = 0; o < out; ++o) {
            const float* wr = w + static_cast<size_t>(o) * in;
            float s = 0.0f;
            for (int i = 0; i < in; ++i)
                s += xr[i] * wr[i];
            yr[o] = s + (b ? b[o] : 0.0f);
        }
    }
}

void linear_rows_unrolled(const float* x, int rows, int in, const float* w, const float* b, int out,
                          float* y) {
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<size_t>(r) * in;
        float* yr = y + static_cast<size_t>(r) * out;
        for (int o = 0; o < out; ++o) {
            const float* wr = w + static_cast<size_t>(o) * in;
            float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            float a4 = 0, a5 = 0, a6 = 0, a7 = 0;
            int i = 0;
            for (; i + 8 <= in; i += 8) {
                a0 += xr[i] * wr[i];
                a1 += xr[i + 1] * wr[i + 1];
                a2 += xr[i + 2] * wr[i + 2];
                a3 += xr[i + 3] * wr[i + 3];
                a4 += xr[i + 4] * wr[i + 4];
                a5 += xr[i + 5] * wr[i + 5];
                a6 += xr[i + 6] * wr[i + 6];
                a7 += xr[i + 7] * wr[i + 7];
            }
            for (; i < in; ++i)
                a0 += xr[i] * wr[i];
            const float s = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
            yr[o] = s + (b ? b[o] : 0.0f);
        }
    }
}

bool load_prefix_weights(forge::GgufModel& gguf, const std::string& prefix,
                         std::unordered_map<std::string, std::vector<float>>& out,
                         std::string* err) {
    const size_t before = out.size();
    for (const auto& name : gguf.tensor_names()) {
        if (name.compare(0, prefix.size(), prefix) != 0)
            continue;
        auto t = gguf.get_tensor(name, DeviceType::CPU);
        if (!t) {
            if (err)
                *err = "failed to load " + name;
            return false;
        }
        out[name.substr(prefix.size())] = load_weight_f32(t);
    }
    if (out.size() == before) {
        if (err)
            *err = "no tensors with prefix " + prefix;
        return false;
    }
    return true;
}

void relu_inplace(float* x, size_t n) {
    for (size_t i = 0; i < n; ++i)
        x[i] = std::max(0.0f, x[i]);
}

void scale_bias_inplace(float* x, size_t n, float scale, const float* bias) {
    if (bias) {
        for (size_t i = 0; i < n; ++i)
            x[i] = x[i] * scale + bias[i];
    } else {
        for (size_t i = 0; i < n; ++i)
            x[i] *= scale;
    }
}

void batch_norm_1d(float* x, int C, int T, const float* mean, const float* var, const float* gamma,
                   const float* beta, float eps) {
    for (int c = 0; c < C; ++c) {
        const float inv = 1.0f / std::sqrt(var[c] + eps);
        const float g = gamma ? gamma[c] : 1.0f;
        const float be = beta ? beta[c] : 0.0f;
        float* row = x + static_cast<size_t>(c) * T;
        for (int t = 0; t < T; ++t)
            row[t] = (row[t] - mean[c]) * inv * g + be;
    }
}

void batch_norm_2d(float* x, int N, int C, int H, int W, const float* mean, const float* var,
                   const float* gamma, const float* beta, float eps) {
    const int HW = H * W;
    for (int n = 0; n < N; ++n) {
        for (int c = 0; c < C; ++c) {
            const float inv = 1.0f / std::sqrt(var[c] + eps);
            const float g = gamma ? gamma[c] : 1.0f;
            const float be = beta ? beta[c] : 0.0f;
            float* plane = x + (static_cast<size_t>(n) * C + c) * HW;
            for (int i = 0; i < HW; ++i)
                plane[i] = (plane[i] - mean[c]) * inv * g + be;
        }
    }
}

void conv1d(const float* x, int C_in, int T_in, const float* w, const float* b, int C_out, int K,
            int stride, int pad, int dilation, int groups, float* out, int& T_out) {
    auto xt = as_f32(x, {C_in, T_in});
    auto wt = as_f32(w, {C_out, C_in / groups, K});
    TensorPtr bt = b ? as_f32(b, {C_out}) : nullptr;
    auto yt = ops::conv1d(xt, wt, bt, stride, pad, dilation, groups);
    T_out = static_cast<int>(yt->shape()[1]);
    std::memcpy(out, yt->data(), static_cast<size_t>(C_out) * T_out * sizeof(float));
}

void conv1d_transpose(const float* x, int C_in, int T_in, const float* w, const float* b, int C_out,
                      int K, int stride, int pad, int output_pad, int dilation, int groups,
                      float* out, int& T_out) {
    auto xt = as_f32(x, {C_in, T_in});
    auto wt = as_f32(w, {C_in, C_out / groups, K});
    TensorPtr bt = b ? as_f32(b, {C_out}) : nullptr;
    auto yt = ops::conv1d_transpose(xt, wt, bt, stride, pad, output_pad, dilation, groups);
    T_out = static_cast<int>(yt->shape()[1]);
    std::memcpy(out, yt->data(), static_cast<size_t>(C_out) * T_out * sizeof(float));
}

void conv2d(const float* x, int C_in, int H, int W, const float* w, const float* b, int C_out,
            int kh, int kw, int stride_h, int stride_w, int pad_h, int pad_w, float* out,
            int& H_out, int& W_out) {
    H_out = (H + 2 * pad_h - kh) / stride_h + 1;
    W_out = (W + 2 * pad_w - kw) / stride_w + 1;
    const int in_plane = H * W;
    const int out_plane = H_out * W_out;
    std::fill(out, out + static_cast<size_t>(C_out) * out_plane, 0.0f);
    for (int oc = 0; oc < C_out; ++oc) {
        const float* ow = w + static_cast<size_t>(oc) * C_in * kh * kw;
        float* o = out + static_cast<size_t>(oc) * out_plane;
        for (int ic = 0; ic < C_in; ++ic) {
            const float* in = x + static_cast<size_t>(ic) * in_plane;
            const float* iw = ow + static_cast<size_t>(ic) * kh * kw;
            for (int y = 0; y < H_out; ++y) {
                for (int xx = 0; xx < W_out; ++xx) {
                    float s = 0.0f;
                    for (int ky = 0; ky < kh; ++ky) {
                        const int iy = y * stride_h + ky - pad_h;
                        if (iy < 0 || iy >= H)
                            continue;
                        for (int kx = 0; kx < kw; ++kx) {
                            const int ix = xx * stride_w + kx - pad_w;
                            if (ix < 0 || ix >= W)
                                continue;
                            s += iw[ky * kw + kx] * in[iy * W + ix];
                        }
                    }
                    o[y * W_out + xx] += s;
                }
            }
        }
        if (b) {
            for (int i = 0; i < out_plane; ++i)
                o[i] += b[oc];
        }
    }
}

void conv2d_valid(const float* x, int C_in, int H, int W, const float* w, const float* b, int C_out,
                  int kh, int kw, float* out, int& H_out, int& W_out) {
    conv2d(x, C_in, H, W, w, b, C_out, kh, kw, 1, 1, 0, 0, out, H_out, W_out);
}

void conv2d_transpose(const float* x, int C_in, int H, int W, const float* w, const float* b,
                      int C_out, int kh, int kw, int stride, int pad, int output_pad, float* out,
                      int& H_out, int& W_out) {
    H_out = (H - 1) * stride - 2 * pad + kh + output_pad;
    W_out = (W - 1) * stride - 2 * pad + kw + output_pad;
    const int in_plane = H * W;
    const int out_plane = H_out * W_out;
    std::fill(out, out + static_cast<size_t>(C_out) * out_plane, 0.0f);
    for (int ic = 0; ic < C_in; ++ic) {
        const float* in = x + static_cast<size_t>(ic) * in_plane;
        for (int oc = 0; oc < C_out; ++oc) {
            // PyTorch ConvTranspose2d weight: [C_in, C_out, kh, kw]
            const float* kwp = w + (static_cast<size_t>(ic) * C_out + oc) * kh * kw;
            float* o = out + static_cast<size_t>(oc) * out_plane;
            for (int y = 0; y < H; ++y) {
                for (int xx = 0; xx < W; ++xx) {
                    const float v = in[y * W + xx];
                    if (v == 0.0f)
                        continue;
                    for (int ky = 0; ky < kh; ++ky) {
                        int oy = y * stride + ky - pad;
                        if (oy < 0 || oy >= H_out)
                            continue;
                        for (int kx = 0; kx < kw; ++kx) {
                            int ox = xx * stride + kx - pad;
                            if (ox < 0 || ox >= W_out)
                                continue;
                            o[oy * W_out + ox] += v * kwp[ky * kw + kx];
                        }
                    }
                }
            }
        }
    }
    if (b) {
        for (int oc = 0; oc < C_out; ++oc)
            for (int i = 0; i < out_plane; ++i)
                out[static_cast<size_t>(oc) * out_plane + i] += b[oc];
    }
}

void global_avg_pool1d(const float* x, int C, int T, float* out) {
    for (int c = 0; c < C; ++c) {
        const float* row = x + static_cast<size_t>(c) * T;
        float s = 0.0f;
        for (int t = 0; t < T; ++t)
            s += row[t];
        out[c] = T > 0 ? s / T : 0.0f;
    }
}

void global_avg_pool2d(const float* x, int C, int H, int W, float* out) {
    const int HW = H * W;
    for (int c = 0; c < C; ++c) {
        const float* p = x + static_cast<size_t>(c) * HW;
        float s = 0.0f;
        for (int i = 0; i < HW; ++i)
            s += p[i];
        out[c] = HW > 0 ? s / HW : 0.0f;
    }
}

void softmax_rows(const float* x, float* out, int rows, int dim) {
    if (rows <= 0 || dim <= 0)
        return;
    auto xt = as_f32(x, {rows, dim});
    auto yt = ops::softmax(xt, 1.0f);
    std::memcpy(out, yt->data(), static_cast<size_t>(rows) * dim * sizeof(float));
}

void layer_norm_rows(const float* x, float* out, int rows, int dim, const float* gamma,
                     const float* beta, float eps) {
    if (rows <= 0 || dim <= 0)
        return;
    auto xt = as_f32(x, {rows, dim});
    TensorPtr wt = gamma ? as_f32(gamma, {dim}) : nullptr;
    TensorPtr bt = beta ? as_f32(beta, {dim}) : nullptr;
    auto yt = ops::layer_norm(xt, wt, bt, eps);
    std::memcpy(out, yt->data(), static_cast<size_t>(rows) * dim * sizeof(float));
}

void gelu_inplace(float* x, size_t n) {
    if (n == 0)
        return;
    auto xt = as_f32(x, {static_cast<int64_t>(n)});
    auto yt = ops::gelu(xt);
    std::memcpy(x, yt->data(), n * sizeof(float));
}

void silu_inplace(float* x, size_t n) {
    if (n == 0)
        return;
    auto xt = as_f32(x, {static_cast<int64_t>(n)});
    auto yt = ops::silu(xt);
    std::memcpy(x, yt->data(), n * sizeof(float));
}

void layer_norm_rows_ref(const float* x, float* out, int rows, int dim, const float* gamma,
                         const float* beta, float eps) {
    if (rows <= 0 || dim <= 0)
        return;
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<size_t>(r) * dim;
        float* yr = out + static_cast<size_t>(r) * dim;
        double s = 0.0, s2 = 0.0;
        for (int i = 0; i < dim; ++i) {
            s += xr[i];
            s2 += static_cast<double>(xr[i]) * xr[i];
        }
        const float mean = static_cast<float>(s / dim);
        const float var = static_cast<float>(s2 / dim) - mean * mean;
        const float inv = 1.0f / std::sqrt(var + eps);
        for (int i = 0; i < dim; ++i) {
            const float g = gamma ? gamma[i] : 1.0f;
            const float b = beta ? beta[i] : 0.0f;
            yr[i] = (xr[i] - mean) * inv * g + b;
        }
    }
}

void gelu_erf_inplace(float* x, size_t n) {
    for (size_t i = 0; i < n; ++i)
        x[i] = x[i] * 0.5f * (1.0f + std::erf(x[i] * 0.7071067811865476f));
}

void silu_mul_inplace(float* gate, const float* up, size_t n) {
    for (size_t i = 0; i < n; ++i)
        gate[i] = (gate[i] / (1.0f + std::exp(-gate[i]))) * up[i];
}

void mish_inplace(float* x, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const float v = x[i];
        // softplus(v) = log(1+exp(v)), stable form
        const float sp = v > 20.0f ? v : std::log(1.0f + std::exp(v));
        x[i] = v * std::tanh(sp);
    }
}

void transpose_2d(const float* in, float* out, int rows, int cols) {
    if (!in || !out || rows <= 0 || cols <= 0 || in == out)
        return;
    constexpr int kTile = 32;
    for (int r0 = 0; r0 < rows; r0 += kTile) {
        const int r1 = std::min(rows, r0 + kTile);
        for (int c0 = 0; c0 < cols; c0 += kTile) {
            const int c1 = std::min(cols, c0 + kTile);
            for (int r = r0; r < r1; ++r) {
                const float* src = in + static_cast<size_t>(r) * cols + c0;
                for (int c = c0; c < c1; ++c)
                    out[static_cast<size_t>(c) * rows + r] = src[c - c0];
            }
        }
    }
}

void glu_1d(const float* x, int C, int T, float* out) {
    // x layout [2C, T]: first C rows are gates a, next C rows are b.
    for (int c = 0; c < C; ++c) {
        const float* a = x + static_cast<size_t>(c) * T;
        const float* b = x + static_cast<size_t>(C + c) * T;
        float* o = out + static_cast<size_t>(c) * T;
        for (int t = 0; t < T; ++t)
            o[t] = a[t] / (1.0f + std::exp(-b[t]));
    }
}

}  // namespace tts
}  // namespace forge
